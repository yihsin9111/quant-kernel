"""Scalar uniform quantizer (Tier A only, reference baseline). STUB."""
from .base import Quantizer
from .registry import register

@register
class Scalar(Quantizer):
    name = "scalar"
    kernel_eligible = False
    def quantize(self, A): raise NotImplementedError
    def dequantize(self, rep): raise NotImplementedError
