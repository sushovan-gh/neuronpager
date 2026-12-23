"""Binary layout for .smoe v1 (4 KB aligned header + 32 KB aligned neuron-bundle blocks)."""
import json
import struct
from dataclasses import dataclass

MAGIC = b"NPG10001"
LEGACY_MAGICS = (b"NPG10001", b"SMOE0001")
HEADER_BYTES = 4096
BLOCK_BYTES = 32768
Q4_GROUP = 32
Q4_GROUP_BYTES = 18  # 2-byte fp16 scale + 16-byte packed int4 nibbles


@dataclass(frozen=True)
class SmoeLayout:
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    block_bytes: int = BLOCK_BYTES
    header_bytes: int = HEADER_BYTES

    @property
    def row_bytes(self) -> int:
        assert self.hidden_size % Q4_GROUP == 0
        return (self.hidden_size // Q4_GROUP) * Q4_GROUP_BYTES

    @property
    def neuron_bytes(self) -> int:
        # Bundled (W_up[j], W_down[:, j]) contiguous per neuron
        return self.row_bytes * 2

    @property
    def neurons_per_block(self) -> int:
        n = self.block_bytes // self.neuron_bytes
        assert n >= 1, f"neuron_bytes={self.neuron_bytes} exceeds block_bytes={self.block_bytes}"
        return n

    @property
    def blocks_per_expert(self) -> int:
        n = self.neurons_per_block
        return (self.intermediate_size + n - 1) // n

    @property
    def expert_bytes(self) -> int:
        return self.blocks_per_expert * self.block_bytes

    def expert_offset(self, layer_idx: int, expert_idx: int) -> int:
        idx = layer_idx * self.num_experts + expert_idx
        return self.header_bytes + idx * self.expert_bytes

    def block_offset(self, layer_idx: int, expert_idx: int, block_idx: int) -> int:
        return self.expert_offset(layer_idx, expert_idx) + block_idx * self.block_bytes

    def encode_header(self, extra: dict | None = None) -> bytes:
        meta = {
            "version": 1,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "top_k": self.top_k,
            "block_bytes": self.block_bytes,
            "header_bytes": self.header_bytes,
            "neurons_per_block": self.neurons_per_block,
            "blocks_per_expert": self.blocks_per_expert,
        }
        if extra:
            meta.update(extra)
        payload = json.dumps(meta).encode("utf-8")
        assert len(MAGIC) + 4 + len(payload) <= self.header_bytes
        hdr = bytearray(self.header_bytes)
        hdr[0:8] = MAGIC
        struct.pack_into("<I", hdr, 8, len(payload))
        hdr[12 : 12 + len(payload)] = payload
        return bytes(hdr)

    @classmethod
    def from_file(cls, path: str) -> tuple["SmoeLayout", dict]:
        with open(path, "rb") as f:
            hdr = f.read(HEADER_BYTES)
        if hdr[0:8] != MAGIC:
            raise ValueError(f"Invalid .smoe magic in {path}")
        plen = struct.unpack_from("<I", hdr, 8)[0]
        meta = json.loads(hdr[12 : 12 + plen].decode("utf-8"))
        layout = cls(
            num_layers=meta["num_layers"],
            num_experts=meta["num_experts"],
            hidden_size=meta["hidden_size"],
            intermediate_size=meta["intermediate_size"],
            top_k=meta["top_k"],
            block_bytes=meta["block_bytes"],
            header_bytes=meta["header_bytes"],
        )
        return layout, meta
