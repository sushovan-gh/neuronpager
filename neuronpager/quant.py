"""Vectorized Q4_0 (group=32, fp16 scale + packed int4) quantization matching csrc/neuronpager_core.c."""
import numpy as np


def quantize_q4_0_rows(mat: np.ndarray) -> np.ndarray:
    """Quantize 2D float32 array of shape [R, H] (H % 32 == 0) into uint8 array [R, (H//32)*18]."""
    assert mat.ndim == 2
    R, H = mat.shape
    assert H % 32 == 0
    n_groups = H // 32
    g = mat.astype(np.float32, copy=False).reshape(R, n_groups, 32)
    absmax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(absmax > 0, absmax / 7.0, 1.0).astype(np.float16)
    scale_f32 = np.where(scale.astype(np.float32) == 0, 1.0, scale.astype(np.float32))
    q = np.clip(np.round(g / scale_f32), -8, 7).astype(np.int16) + 8  # [0..15]
    q_u8 = q.astype(np.uint8)
    packed = (q_u8[:, :, 0:16] & 0x0F) | ((q_u8[:, :, 16:32] & 0x0F) << 4)  # [R, n_groups, 16]
    scale_bytes = scale.view(np.uint8).reshape(R, n_groups, 2)
    out = np.concatenate([scale_bytes, packed], axis=-1)  # [R, n_groups, 18]
    return np.ascontiguousarray(out.reshape(R, n_groups * 18))
