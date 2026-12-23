"""ctypes wrapper for libsubexpert.so (C99 + OpenMP + O_DIRECT)."""
import ctypes
import os
import subprocess
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_SO_PATH = _PKG_DIR / "libsubexpert.so"
_CSRC_PATH = _PKG_DIR.parent / "csrc" / "subexpert_core.c"


def _load_lib() -> ctypes.CDLL:
    if not _SO_PATH.exists():
        subprocess.run(
            [
                "gcc", "-O3", "-march=native", "-fopenmp",
                "-shared", "-fPIC", str(_CSRC_PATH), "-lm", "-o", str(_SO_PATH),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO_PATH))

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.q4_gate_score_batch.argtypes = [
        c_u8_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p,
    ]
    lib.q4_gate_score_batch.restype = None

    lib.smoe_open_direct.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.smoe_open_direct.restype = ctypes.c_int

    lib.smoe_close.argtypes = [ctypes.c_int]
    lib.smoe_close.restype = None

    lib.subexpert_ssd_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i64_p, c_i32_p, c_i32_p,
        c_f32_p, c_f32_p, c_f32_p,
        c_u8_p, c_f32_p,
    ]
    lib.subexpert_ssd_forward.restype = ctypes.c_int64

    lib.whole_expert_ssd_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_f32_p, c_f32_p, c_f32_p,
        c_u8_p, c_f32_p,
    ]
    lib.whole_expert_ssd_forward.restype = ctypes.c_int64

    lib.smoe_alloc_aligned.argtypes = [ctypes.c_size_t]
    lib.smoe_alloc_aligned.restype = ctypes.c_void_p

    lib.smoe_free_aligned.argtypes = [ctypes.c_void_p]
    lib.smoe_free_aligned.restype = None

    return lib


LIB = _load_lib()
