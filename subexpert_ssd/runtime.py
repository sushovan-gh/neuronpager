"""End-to-end OLMoE / Qwen3-MoE streaming runtime with AVX-512 Q4_0 kernels, bounded Hot-Block Cache, and I/O overlap."""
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
from .quant import quantize_q4_0_rows


def read_proc_io() -> dict[str, int]:
    out = {}
    with open("/proc/self/io") as f:
        for line in f:
            k, v = line.strip().split(":")
            out[k.strip()] = int(v.strip())
    return out


def get_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Q4Linear(nn.Module):
    """Fast AVX-512 C Q4_0 Linear layer for attention projections and LM head (cuts RAM 4x and speeds up decode ~3x)."""

    def __init__(self, weight_tensor: torch.Tensor):
        super().__init__()
        self.out_features, self.in_features = weight_tensor.shape
        w_np = weight_tensor.detach().float().cpu().numpy()
        self.w_q4 = quantize_q4_0_rows(w_np)
        self._w_ptr = self.w_q4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x_np = np.ascontiguousarray(x.detach().float().cpu().numpy().reshape(-1, self.in_features), dtype=np.float32)
        T = x_np.shape[0]
        y_np = np.empty((T, self.out_features), dtype=np.float32)
        LIB.q4_0_matvec(
            self._w_ptr,
            self.out_features,
            self.in_features,
            T,
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return torch.from_numpy(y_np).reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


class SmoeStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ssd_bytes = 0
        self.tokens_processed = 0
        self.blocks_read = 0
        self.blocks_total = 0


class SubExpertMoELayer(nn.Module):
    """Drop-in MoE block backed by AVX-512 Q4_0 gate screening, bounded C Hot-Block Cache, and overlapped O_DIRECT reads."""

    def __init__(
        self,
        layer_idx: int,
        router_weight: torch.Tensor,
        gate_q4: np.ndarray,
        alpha_f32: np.ndarray | None,
        fd: int,
        cache_ptr: int,
        layout: SmoeLayout,
        scratch_ptr: int,
        stats: SmoeStats,
        mode: Literal["whole_expert", "subexpert"] = "subexpert",
        keep_ratio: float = 0.35,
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
        self.cache_ptr = cache_ptr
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

        use_whole_uncached = (self.mode == "whole_expert") and (not self.cache_ptr)
        total_blks = K * B
        k_keep = total_blks if (self.mode == "whole_expert" or self.keep_ratio >= 0.999) else max(1, min(total_blks, int(round(total_blks * self.keep_ratio))))

        for t in range(T):
            xt = x_np[t]
            eids = idx_np[t]
            probs = prob_np[t]

            LIB.q4_gate_score_batch(
                self._gate_ptr,
                self._alpha_ptr,
                I, H, K,
                eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_per_blk, B,
                self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._blk_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )

            if use_whole_uncached:
                for k in range(K):
                    self._exp_offsets[k] = self.layout.expert_offset(self.layer_idx, int(eids[k]))
                nbytes = LIB.whole_expert_ssd_forward(
                    self.fd, H, I, K, self.layout.block_bytes, n_per_blk, B,
                    self._exp_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._scratch_c,
                    self._y_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            else:
                nbytes = LIB.subexpert_cached_forward(
                    self.fd,
                    ctypes.c_void_p(self.cache_ptr),
                    self.layout.header_bytes,
                    self.layer_idx,
                    self.layout.num_experts,
                    H, I, K,
                    self.layout.block_bytes,
                    n_per_blk,
                    B,
                    k_keep,
                    eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._blk_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._scratch_c,
                    self._y_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

            if nbytes < 0:
                raise RuntimeError(f"O_DIRECT SSD read failed (code={nbytes}) at layer {self.layer_idx}")
            self.stats.ssd_bytes += int(nbytes)
            self.stats.blocks_read += k_keep
            self.stats.blocks_total += total_blks
            out_np[t] = self._y_buf

        if self.layer_idx == 0:
            self.stats.tokens_processed += T

        return torch.from_numpy(out_np).reshape(batch_size, seq_len, H).to(orig_dtype)


class SubExpertEngine:
    """Loads an .smoe converted OLMoE or Qwen3-MoE model with optional Q4 attention/LM + bounded Hot-Block RAM Cache."""

    def __init__(
        self,
        smoe_dir: str,
        mode: Literal["whole_expert", "subexpert"] = "subexpert",
        keep_ratio: float = 0.35,
        use_direct: bool = True,
        cache_mb: int = 0,
        cache_policy: Literal["lru", "lfu"] = "lru",
        prewarm: bool = False,
        quantize_non_expert: bool = False,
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

        self.cache_ptr = 0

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
                cache_ptr=self.cache_ptr,
                layout=self.layout,
                scratch_ptr=self.scratch_ptr,
                stats=self.stats,
                mode=mode,
                keep_ratio=keep_ratio,
                norm_topk_prob=norm_topk,
            )
            model.model.layers[L].mlp = moe
            self.moe_layers.append(moe)

            if quantize_non_expert:
                attn = model.model.layers[L].self_attn
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w = non_expert_sd.pop(f"model.layers.{L}.self_attn.{proj}.weight")
                    setattr(attn, proj, Q4Linear(w))

        # Keep lm_head in BF16 (high precision, matching llama.cpp Q6_K) while q/k/v/o use fast AVX-512 Q4Linear

        model.load_state_dict(non_expert_sd, strict=False, assign=True)
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config=cfg) if is_qwen3 else OlmoeRotaryEmbedding(config=cfg)
        model.eval()
        self.model = model
        # Allocate bounded C Hot-Block RAM Cache AFTER non_expert quantization to avoid transient RSS spikes
        import gc
        gc.collect()
        total_disk_blks = self.layout.num_layers * self.layout.num_experts * self.layout.blocks_per_expert
        cap_blks = (cache_mb * 1024 * 1024) // self.layout.block_bytes if cache_mb > 0 else 0
        pol_id = 1 if cache_policy == "lfu" else 0
        self.cache_ptr = LIB.smoe_cache_create(cap_blks, self.layout.block_bytes, total_disk_blks, pol_id) if cap_blks > 0 else 0
        for m in self.moe_layers:
            m.cache_ptr = self.cache_ptr

        if prewarm and self.cache_ptr and cap_blks > 0:
            n_hot = max(1, cap_blks // (self.layout.num_layers * self.layout.num_experts))
            LIB.smoe_cache_prewarm(
                ctypes.c_void_p(self.cache_ptr),
                self.fd,
                self.layout.header_bytes,
                self.layout.num_layers,
                self.layout.num_experts,
                self.layout.blocks_per_expert,
                n_hot,
            )

    def reset_cache_stats(self):
        if self.cache_ptr:
            LIB.smoe_cache_reset_stats(ctypes.c_void_p(self.cache_ptr))

    def get_cache_stats(self) -> tuple[int, int, int]:
        if not self.cache_ptr:
            return 0, 0, 0
        h, m, u = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
        LIB.smoe_cache_get_stats(ctypes.c_void_p(self.cache_ptr), ctypes.byref(h), ctypes.byref(m), ctypes.byref(u))
        return int(h.value), int(m.value), int(u.value)

    def set_uniform(self, mode: Literal["whole_expert", "subexpert"], keep_ratio: float):
        for m in self.moe_layers:
            m.mode = mode
            m.keep_ratio = keep_ratio

    def set_adaptive(self, target_avg_keep: float) -> list[float]:
        assert "eval_ratios" in self.meta and "layer_errs" in self.meta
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
        if getattr(self, "cache_ptr", 0):
            LIB.smoe_cache_destroy(ctypes.c_void_p(self.cache_ptr))
            self.cache_ptr = 0
        if getattr(self, "fd", -1) >= 0:
            LIB.smoe_close(self.fd)
            self.fd = -1
        if getattr(self, "scratch_ptr", None):
            LIB.smoe_free_aligned(self.scratch_ptr)
            self.scratch_ptr = None

    def __del__(self):
        self.close()
