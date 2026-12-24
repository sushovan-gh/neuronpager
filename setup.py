"""Build script for NeuronPager native C99/AVX-512/OpenMP shared libraries."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


NATIVE_LIBS = [
    ("neuronpager.libneuronpager", "csrc/neuronpager_core.c"),
    ("neuronpager.libneuronpager_qwen3", "csrc/neuronpager_qwen3.c"),
    ("neuronpager.libneuronpager_deepseek2", "csrc/neuronpager_deepseek2.c"),
]


class BuildNativeLibs(build_ext):
    """Compile standalone C99 shared libraries loaded via ctypes."""

    def get_ext_filename(self, ext_name: str) -> str:
        return os.path.join(*ext_name.split(".")) + ".so"

    def build_extension(self, ext: Extension) -> None:
        if not sys.platform.startswith("linux"):
            raise RuntimeError(
                "NeuronPager requires Linux (uses O_DIRECT, pread, and posix_memalign). "
                f"Detected platform: {sys.platform}"
            )

        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
        if not cc:
            raise RuntimeError(
                "NeuronPager requires a C99 compiler with OpenMP support (e.g. gcc) "
                "to compile its native shared libraries at install time. "
                "Install gcc (for example: apt install build-essential) and retry."
            )

        out_path = Path(self.get_ext_fullpath(ext.name))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        src_path = Path(ext.sources[0]).resolve()
        csrc_dir = src_path.parent

        extra_cflags = shlex.split(os.environ.get("NEURONPAGER_CFLAGS", ""))
        base_cmd = [cc, "-O3", "-fopenmp", "-shared", "-fPIC", f"-I{csrc_dir}"]

        attempts = []
        if extra_cflags:
            attempts.append(base_cmd + extra_cflags + [str(src_path), "-lm", "-o", str(out_path)])
        else:
            attempts.append(base_cmd + ["-march=native", str(src_path), "-lm", "-o", str(out_path)])
            attempts.append(base_cmd + [str(src_path), "-lm", "-o", str(out_path)])

        last_err = None
        for cmd in attempts:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                return
            last_err = (cmd, proc.returncode, proc.stderr.strip())

        assert last_err is not None
        cmd, rc, stderr = last_err
        raise RuntimeError(
            f"Failed to compile {src_path.name} -> {out_path.name} (exit {rc}).\n"
            f"Command: {' '.join(cmd)}\n"
            f"Compiler output:\n{stderr}\n"
            "NeuronPager requires Linux with a C99 compiler and OpenMP (libgomp). "
            "For best performance use an x86-64 CPU with AVX-512F + F16C (or AVX2)."
        )


setup(
    ext_modules=[Extension(name, sources=[src]) for name, src in NATIVE_LIBS],
    cmdclass={"build_ext": BuildNativeLibs},
)
