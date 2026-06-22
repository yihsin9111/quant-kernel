"""Uniform int4 (Tier A + Tier B). Honest GEMV baseline. STUB — implement in Stage 2 prep."""
from .base import Quantizer
from .registry import register

@register
class UniformInt4(Quantizer):
    name = "uniform_int4"
    kernel_eligible = True
    def quantize(self, A): raise NotImplementedError("Stage 2 prep")
    def dequantize(self, rep): raise NotImplementedError("Stage 2 prep")
