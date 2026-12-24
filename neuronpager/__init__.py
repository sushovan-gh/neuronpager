"""NeuronPager: Sub-expert 32 KB SSD paging (.npg) and C99/AVX-512 runtime for SwiGLU MoE models."""

__version__ = "0.6.0"

from .format import SmoeLayout
from .native import LIB, load_core_lib, load_deepseek2_lib, load_qwen3_lib
from .quant import quantize_q4_0_rows

__all__ = [
    "__version__",
    "LIB",
    "SmoeLayout",
    "load_core_lib",
    "load_qwen3_lib",
    "load_deepseek2_lib",
    "quantize_q4_0_rows",
]
