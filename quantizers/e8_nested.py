"""E8 nested-lattice quantizer (Tier A) — also Tier B kernel-eligible.

Thin matrix-level wrapper over reference/voronoi.py. Single beta + no dither here
(the union-of-betas, dither and QA-LDLQ live in later stages); this is enough to run
accuracy experiments and to be the ground truth the kernel is validated against.
"""
from __future__ import annotations
import numpy as np
from .base import Quantizer
from .registry import register
from reference import voronoi, lattice_e8 as e8

@register
class E8Nested(Quantizer):
    name = "e8_nested"
    kernel_eligible = True

    def __init__(self, q: int = 14, beta: float = 1.0):
        self.q, self.beta = q, beta

    def quantize(self, A: np.ndarray) -> dict:
        m, n = A.shape
        assert n % e8.DIM == 0, "row length must be a multiple of 8"
        blocks = A.reshape(-1, e8.DIM)
        code, _ = voronoi.encode(blocks, self.q, self.beta)
        return {"shape": (m, n), "q": self.q, "beta": self.beta, "code": code}

    def dequantize(self, rep: dict) -> np.ndarray:
        xhat = voronoi.decode(rep["code"], rep["q"], rep["beta"])
        return xhat.reshape(rep["shape"])
