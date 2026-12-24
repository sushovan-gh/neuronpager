"""ctypes wrappers for NeuronPager native C99/AVX-512/OpenMP shared libraries."""
from __future__ import annotations

import ctypes
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _PKG_DIR.parent / "csrc"


def _ensure_so(so_name: str, csrc_name: str) -> Path:
    so_path = _PKG_DIR / so_name
    if so_path.exists():
        return so_path

    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            f"NeuronPager native library {so_name} requires Linux (O_DIRECT/pread). "
            f"Detected platform: {sys.platform}"
        )

    csrc_path = _CSRC_DIR / csrc_name
    if not csrc_path.exists():
        raise FileNotFoundError(
            f"Compiled library {so_path} was not found and C source {csrc_path} is unavailable. "
            "Reinstall neuronpager from source on Linux with gcc/OpenMP installed."
        )

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError(
            f"Cannot compile {csrc_name}: no C compiler (gcc/cc) found on PATH. "
            "Install gcc with OpenMP support (e.g. apt install build-essential)."
        )

    extra_cflags = shlex.split(os.environ.get("NEURONPAGER_CFLAGS", ""))
    base_cmd = [cc, "-O3", "-fopenmp", "-shared", "-fPIC", f"-I{_CSRC_DIR}"]
    cmd = (
        base_cmd + extra_cflags + [str(csrc_path), "-lm", "-o", str(so_path)]
        if extra_cflags
        else base_cmd + ["-march=native", str(csrc_path), "-lm", "-o", str(so_path)]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile {csrc_name} (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    return so_path


def load_core_lib() -> ctypes.CDLL:
    so_path = _ensure_so("libneuronpager.so", "neuronpager_core.c")
    lib = ctypes.CDLL(str(so_path))

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.q4_0_matvec.argtypes = [c_u8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p]
    lib.q4_0_matvec.restype = None

    lib.q4_gate_score_batch.argtypes = [
        c_u8_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p,
    ]
    lib.q4_gate_score_batch.restype = None

    lib.smoe_open_direct.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.smoe_open_direct.restype = ctypes.c_int

    lib.smoe_close.argtypes = [ctypes.c_int]
    lib.smoe_close.restype = None

    lib.smoe_alloc_aligned.argtypes = [ctypes.c_size_t]
    lib.smoe_alloc_aligned.restype = ctypes.c_void_p

    lib.smoe_free_aligned.argtypes = [ctypes.c_void_p]
    lib.smoe_free_aligned.restype = None

    lib.smoe_cache_create.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    lib.smoe_cache_create.restype = ctypes.c_void_p

    lib.smoe_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.smoe_cache_destroy.restype = None

    lib.smoe_cache_reset_stats.argtypes = [ctypes.c_void_p]
    lib.smoe_cache_reset_stats.restype = None

    lib.smoe_cache_get_stats.argtypes = [ctypes.c_void_p, c_i64_p, c_i64_p, c_i64_p]
    lib.smoe_cache_get_stats.restype = None

    lib.smoe_cache_prewarm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.smoe_cache_prewarm.restype = ctypes.c_int64

    lib.subexpert_cached_forward.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_u8_p, c_f32_p,
    ]
    lib.subexpert_cached_forward.restype = ctypes.c_int64

    lib.subexpert_ssd_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i64_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p, c_u8_p, c_f32_p,
    ]
    lib.subexpert_ssd_forward.restype = ctypes.c_int64

    lib.whole_expert_ssd_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_f32_p, c_f32_p, c_f32_p, c_u8_p, c_f32_p,
    ]
    lib.whole_expert_ssd_forward.restype = ctypes.c_int64

    return lib


def load_qwen3_lib() -> ctypes.CDLL:
    """Load the standalone Qwen3-30B-A3B C99/AVX-512 engine (libneuronpager_qwen3.so)."""
    so_path = _ensure_so("libneuronpager_qwen3.so", "neuronpager_qwen3.c")
    return ctypes.CDLL(str(so_path))


def load_deepseek2_lib() -> ctypes.CDLL:
    """Load the standalone DeepSeek-V2-Lite C99/AVX-512 engine (libneuronpager_deepseek2.so)."""
    so_path = _ensure_so("libneuronpager_deepseek2.so", "neuronpager_deepseek2.c")
    return ctypes.CDLL(str(so_path))


LIB = load_core_lib()
