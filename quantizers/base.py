"""
Tier A quantizer interface (FROZEN boundary).

Every quantization scheme — E8 nested, uniform int4, scalar, LDLC/LDPC — implements
this. It is deliberately minimal (quantize / dequantize over a row-major matrix) so that
accuracy/MSE experiments treat all schemes identically.

`kernel_eligible` advertises whether the scheme can ALSO satisfy the Tier B kernel
contract (kernels/contract.md). Tier-A-only schemes (e.g. LDPC-BP) simply return False;
that is a valid, informative experimental outcome, not a defect.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class Quantizer(ABC):
    name: str = "base"
    kernel_eligible: bool = False  # can it meet the Tier B contract?

    @abstractmethod
    def quantize(self, A: np.ndarray) -> dict:
        """Row-major matrix A -> opaque packed representation (a dict)."""

    @abstractmethod
    def dequantize(self, rep: dict) -> np.ndarray:
        """Packed representation -> reconstructed matrix (same shape as input A)."""

    def mse(self, A: np.ndarray) -> float:
        Ah = self.dequantize(self.quantize(A))
        return float(((Ah - A) ** 2).mean())
