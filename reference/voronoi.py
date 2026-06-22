"""
Voronoi (nested-lattice) code — paper Algorithm 1 (Encode) / Algorithm 2 (Decode),
plus the int-domain dot product (Algorithm 4 core) that the Tier-B kernel needs.

Codebook C = Lambda ∩ (q · V_Lambda), |C| = q^d. A codeword is stored as its coset
representative v mod q in Z_q^d. Encoding/decoding cost is independent of the rate R = log2(q).

This is lattice-agnostic: pass any object exposing
    closest_point, to_coords, from_coords, ALPHA, DIM
(see reference/lattice_e8.py). That is how D4 / Leech / future lattices plug in.

Validated bit-exact against cookiedoth/nestquant `coder.encode` / `coder.decode`
on the deterministic (no-dither) path; see tests/test_reference.py.
"""
from __future__ import annotations
import numpy as np
from . import lattice_e8 as e8


def encode(x, q, beta, z=None, lat=e8):
    """Algorithm 1. x: (...,8) reals -> coset coords in {0..q-1}, plus overload mask.

    beta: scaling coefficient actually applied (caller owns the q-division convention).
    z:    optional dither, same shape as x, added before quantization.
    """
    x = np.asarray(x, dtype=np.float64)
    xs = x / beta
    if z is not None:
        xs = xs + z
    p = lat.closest_point(xs)                 # p = Q_Lambda(x/beta + z)
    v = lat.to_coords(p)                      # integer coordinates of p
    code = np.mod(v, q).astype(np.int64)      # send only the coset v mod q
    # overload: p left the base Voronoi cell q·V  <=>  Q(p/q) != 0
    overload = np.abs(lat.from_coords(lat.to_coords(p)) - p).sum(-1) > 1e-6  # p must be a lattice pt
    lam = q * lat.closest_point((p - (z if z is not None else 0.0)) / q)
    overload = (lam ** 2).sum(axis=-1) > 1e-9
    return code, overload


def decode(code, q, beta, z=None, lat=e8):
    """Algorithm 2. coset coords -> reconstruction x_hat (reals)."""
    code = np.asarray(code, dtype=np.float64)
    p = lat.from_coords(code)                 # p <- G c  (equivalent to answer mod qLambda)
    if z is not None:
        p = p - z
    xhat = beta * (p - q * lat.closest_point(p / q))   # fold back into q·V, then rescale
    return xhat


def decode_to_int_point(code, q, z=None, lat=e8):
    """Reconstruction as an INTEGER lattice point (× ALPHA), pre-beta.

    Returns alpha * (p - q Q(p/q)) which is in Z^8. This is what the kernel decodes
    into registers; the dot product then runs on int cores (Algorithm 4).
    """
    code = np.asarray(code, dtype=np.float64)
    p = lat.from_coords(code)
    if z is not None:
        p = p - z
    lp = p - q * lat.closest_point(p / q)     # in-Voronoi representative, in (1/2)Z^8 for E8
    ip = np.rint(lp * lat.ALPHA).astype(np.int64)
    return ip                                  # exact integers


def dot_int_domain(code1, b1, code2, b2, q, betas, z1=None, z2=None, lat=e8):
    """Algorithm 4: inner product of two quantized vectors via integer lattice points.

    code*: (n/8, 8) coset coords; b*: (n/8,) beta indices; betas: 1-D array of scales.
    Returns a scalar that equals the float dot product of the dequantized vectors.
    """
    ip1 = decode_to_int_point(code1, q, z1, lat)        # (nb,8) int
    ip2 = decode_to_int_point(code2, q, z2, lat)        # (nb,8) int
    block_dot = (ip1 * ip2).sum(axis=-1)                # int per 8-block
    scale = betas[b1] * betas[b2] / (lat.ALPHA ** 2)    # undo the alpha^2 and apply betas
    return float((block_dot * scale).sum())
