"""End-to-end OLMoE streaming runtime supporting Whole-Expert O_DIRECT and SubExpert-SSD v2."""
import ctypes
import resource
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, OlmoeForCausalLM, Qwen3MoeForCausalLM
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding

from .calibrate import solve_adaptive_budgets
from .format import SmoeLayout
from .native import LIB


def read_proc_io() -> dict[str, int]:
    out = {}
    with open("/proc/self/io") as f:
        for line in f:
            k, v = line.strip().split(":")
            out[k.strip()] = int(v.strip())
    return out


def get_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class SmoeStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ssd_bytes = 0
        self.tokens_processed = 0
        self.blocks_read = 0
        self.blocks_total = 0


class SubExpertMoELayer(nn.Module):
    """Drop-in replacement for OlmoeSparseMoeBlock backed by O_DIRECT .smoe streaming."""

    def __init__(
        self,
        layer_idx: int,
        router_weight: torch.Tensor,
        gate_q4: np.ndarray,
        alpha_f32: np.ndarray | None,
        fd: int,
        layout: SmoeLayout,
        scratch_ptr: int,
        stats: SmoeStats,
        mode: Literal["whole_expert", "subexpert"] = "subexpert",
        keep_ratio: float = 0.50,
        norm_topk_prob: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.gate = nn.Linear(layout.hidden_size, layout.num_experts, bias=False)
        with torch.no_grad():
            self.gate.weight.copy_(router_weight.float())
        self.gate_q4 = np.ascontiguousarray(gate_q4)
        self.alpha_f32 = np.ascontiguousarray(alpha_f32, dtype=np.float32) if alpha_f32 is not None else None
        self.fd = fd
        self.layout = layout
        self.scratch_ptr = scratch_ptr
        self.stats = stats
        self.mode = mode
        self.keep_ratio = keep_ratio
        self.norm_topk_prob = norm_topk_prob

        K = layout.top_k
        I = layout.intermediate_size
        B = layout.blocks_per_expert
        self._g_buf = np.empty((K, I), dtype=np.float32)
        self._blk_scores = np.empty((K, B), dtype=np.float32)
        self._y_buf = np.empty((layout.hidden_size,), dtype=np.float32)

        max_sel = K * B
        self._sel_slot = np.empty((max_sel,), dtype=np.int32)
        self._sel_offset = np.empty((max_sel,), dtype=np.int64)
        self._sel_n0 = np.empty((max_sel,), dtype=np.int32)
        self._sel_count = np.empty((max_sel,), dtype=np.int32)
        self._exp_offsets = np.empty((K,), dtype=np.int64)

        self._gate_ptr = self.gate_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._alpha_ptr = (
            self.alpha_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if self.alpha_f32 is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        self._scratch_c = ctypes.cast(self.scratch_ptr, ctypes.POINTER(ctypes.c_uint8))

    def forward(self, hidden_states: torch.Tensor):
        orig_dtype = hidden_states.dtype
        batch_size, seq_len, H = hidden_states.shape
        flat_x = hidden_states.reshape(-1, H).float()
        router_logits = self.gate(flat_x)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_probs, top_indices = torch.topk(routing_weights, self.layout.top_k, dim=-1)
        if self.norm_topk_prob:
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)

        T = flat_x.shape[0]
        K = self.layout.top_k
        I = self.layout.intermediate_size
        B = self.layout.blocks_per_expert
        n_per_blk = self.layout.neurons_per_block

        x_np = np.ascontiguousarray(flat_x.detach().cpu().numpy(), dtype=np.float32)
        idx_np = np.ascontiguousarray(top_indices.detach().cpu().numpy(), dtype=np.int32)
        prob_np = np.ascontiguousarray(top_probs.detach().cpu().numpy(), dtype=np.float32)
        out_np = np.empty((T, H), dtype=np.float32)

        use_whole = (self.mode == "whole_expert") or (self.keep_ratio >= 0.999)
        total_blks = K * B
        k_keep = max(1, min(total_blks, int(round(total_blks * self.keep_ratio))))

        for t in range(T):
            xt = x_np[t]
            eids = idx_np[t]
            probs = prob_np[t]

            LIB.q4_gate_score_batch(
                self._gate_ptr,
                self._alpha_ptr,
                I,
                H,
                K,
                eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_per_blk,
                B,
                self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._blk_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )

            if use_whole:
                for k in range(K):
                    self._exp_offsets[k] = self.layout.expert_offset(self.layer_idx, int(eids[k]))
                nbytes = LIB.whole_expert_ssd_forward(
                    self.fd,
                    H,
                    I,
                    K,
                    self.layout.block_bytes,
                    n_per_blk,
                    B,
                    self._exp_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._scratch_c,
                    self._y_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                self.stats.blocks_read += total_blks
            else:
                flat_scores = self._blk_scores.reshape(-1)
                top_flat = np.argpartition(flat_scores, total_blks - k_keep)[total_blks - k_keep :]
                slots = top_flat // B
                blks = top_flat % B
                offs = np.empty((k_keep,), dtype=np.int64)
                for i in range(k_keep):
                    offs[i] = self.layout.block_offset(self.layer_idx, int(eids[int(slots[i])]), int(blks[i]))
                order = np.argsort(offs)
                for idx_out, idx_in in enumerate(order):
                    s = int(slots[idx_in])
                    b = int(blks[idx_in])
                    n0 = b * n_per_blk
                    cnt = min(n_per_blk, I - n0)
                    self._sel_slot[idx_out] = s
                    self._sel_offset[idx_out] = offs[idx_in]
                    self._sel_n0[idx_out] = n0
                    self._sel_count[idx_out] = cnt

                nbytes = LIB.subexpert_ssd_forward(
                    self.fd,
                    H,
                    I,
                    K,
                    self.layout.block_bytes,
                    k_keep,
                    self._sel_slot.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._sel_offset.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    self._sel_n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._sel_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._scratch_c,
                    self._y_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                self.stats.blocks_read += k_keep

            if nbytes < 0:
                raise RuntimeError(f"O_DIRECT SSD read failed (code={nbytes}) at layer {self.layer_idx}")
            self.stats.ssd_bytes += int(nbytes)
            self.stats.blocks_total += total_blks
            out_np[t] = self._y_buf

        if self.layer_idx == 0:
            self.stats.tokens_processed += T

        return torch.from_numpy(out_np).reshape(batch_size, seq_len, H).to(orig_dtype)


class SubExpertEngine:
    """Loads an .smoe converted OLMoE model with strict O_DIRECT SSD expert streaming."""

    def __init__(
        self,
        smoe_dir: str,
        mode: Literal["whole_expert", "subexpert"] = "subexpert",
        keep_ratio: float = 0.50,
        use_direct: bool = True,
    ):
        self.smoe_dir = Path(smoe_dir)
        self.layout, self.meta = SmoeLayout.from_file(str(self.smoe_dir / "experts.smoe"))
        self.fd = LIB.smoe_open_direct(str(self.smoe_dir / "experts.smoe").encode("utf-8"), 1 if use_direct else 0)
        if self.fd < 0:
            raise OSError(f"Failed to open {self.smoe_dir / 'experts.smoe'} with O_DIRECT={use_direct}")

        self.stats = SmoeStats()
        scratch_bytes = self.layout.top_k * self.layout.expert_bytes
        self.scratch_ptr = LIB.smoe_alloc_aligned(scratch_bytes)
        if not self.scratch_ptr:
            raise MemoryError("Failed to allocate aligned scratch buffer")

        gates_flat = np.fromfile(str(self.smoe_dir / "gates_q4.bin"), dtype=np.uint8)
        gates_per_layer = gates_flat.reshape(
            self.layout.num_layers, self.layout.num_experts, self.layout.intermediate_size * self.layout.row_bytes
        )

        alpha_path = self.smoe_dir / "alpha_f32.bin"
        if alpha_path.exists():
            alphas_per_layer = np.fromfile(str(alpha_path), dtype=np.float32).reshape(
                self.layout.num_layers, self.layout.num_experts, self.layout.intermediate_size
            )
        else:
            alphas_per_layer = None

        cfg = AutoConfig.from_pretrained(str(self.smoe_dir))
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.smoe_dir))
        non_expert_sd = load_file(str(self.smoe_dir / "non_expert.safetensors"))

        is_qwen3 = (cfg.model_type == "qwen3_moe")
        norm_topk = bool(getattr(cfg, "norm_topk_prob", False))
        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(cfg) if is_qwen3 else OlmoeForCausalLM(cfg)

        self.moe_layers: list[SubExpertMoELayer] = []
        for L in range(self.layout.num_layers):
            rw = non_expert_sd.pop(f"model.layers.{L}.mlp.gate.weight")
            moe = SubExpertMoELayer(
                layer_idx=L,
                router_weight=rw,
                gate_q4=gates_per_layer[L],
                alpha_f32=alphas_per_layer[L] if alphas_per_layer is not None else None,
                fd=self.fd,
                layout=self.layout,
                scratch_ptr=self.scratch_ptr,
                stats=self.stats,
                mode=mode,
                keep_ratio=keep_ratio,
                norm_topk_prob=norm_topk,
            )
            model.model.layers[L].mlp = moe
            self.moe_layers.append(moe)

        model.load_state_dict(non_expert_sd, strict=False, assign=True)
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config=cfg) if is_qwen3 else OlmoeRotaryEmbedding(config=cfg)
        model.eval()
        self.model = model

    def set_uniform(self, mode: Literal["whole_expert", "subexpert"], keep_ratio: float):
        for m in self.moe_layers:
            m.mode = mode
            m.keep_ratio = keep_ratio

    def set_adaptive(self, target_avg_keep: float) -> list[float]:
        assert "eval_ratios" in self.meta and "layer_errs" in self.meta, "Model .smoe header lacks calibration curves"
        ratios = solve_adaptive_budgets(
            np.array(self.meta["eval_ratios"], dtype=np.float32),
            np.array(self.meta["layer_errs"], dtype=np.float32),
            target_avg_keep=target_avg_keep,
        )
        for m, r in zip(self.moe_layers, ratios):
            m.mode = "subexpert"
            m.keep_ratio = r
        return ratios

    def close(self):
        if getattr(self, "fd", -1) >= 0:
            LIB.smoe_close(self.fd)
            self.fd = -1
        if getattr(self, "scratch_ptr", None):
            LIB.smoe_free_aligned(self.scratch_ptr)
            self.scratch_ptr = None

    def __del__(self):
        self.close()
