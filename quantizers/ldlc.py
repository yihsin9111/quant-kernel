"""LDLC / LDPC-lattice quantizer (Tier A ONLY).

Kernel-ineligible by design: decoding is iterative belief propagation — expensive,
serial, GPU-hostile — so it cannot meet the Tier B contract. Lives here purely as an
accuracy experiment; "no efficient kernel" is the intended finding. STUB.
"""
from .base import Quantizer
from .registry import register

@register
class LDLC(Quantizer):
    name = "ldlc"
    kernel_eligible = False
    def quantize(self, A): raise NotImplementedError("Stage 4a accuracy experiment")
    def dequantize(self, rep): raise NotImplementedError("Stage 4a accuracy experiment")
