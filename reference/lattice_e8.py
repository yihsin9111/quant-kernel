"""
E8 (Gosset) lattice — clean numpy reference.

This is the *math* reference (Stage 0): correctness over speed, no torch, no GPU.
It is the example implementation of the `Lattice` shape that other lattices
(D4, Leech, LDLC, ...) should copy to plug into the Tier-A quantizer interface.

E8 = D8 ∪ (D8 + 1/2), where D8 = { x in Z^8 : sum(x) even }.
The closest-point algorithm is Conway & Sloane (1982): round to nearest in each
coset, fix parity for D8, take the closer of the two cosets.

Validated bit-exact against cookiedoth/nestquant `encode_e8_fast` (see tests/).
"""
from __future__ import annotations
import numpy as np

# E8 generator matrix (columns span the lattice): same convention as upstream.
G = np.array([
    [2, -1,  0,  0,  0,  0,  0, 0.5],
    [0,  1, -1,  0,  0,  0,  0, 0.5],
    [0,  0,  1, -1,  0,  0,  0, 0.5],
    [0,  0,  0,  1, -1,  0,  0, 0.5],
    [0,  0,  0,  0,  1, -1,  0, 0.5],
    [0,  0,  0,  0,  0,  1, -1, 0.5],
    [0,  0,  0,  0,  0,  0,  1, 0.5],
    [0,  0,  0,  0,  0,  0,  0, 0.5],
], dtype=np.float64)
G_INV = np.linalg.inv(G)

# alpha * E8 ⊂ Z^8 with alpha = 2  (E8 ⊂ (1/2)Z^8). Needed for the int-domain dot product.
ALPHA = 2
DIM = 8


def _closest_d8(x: np.ndarray) -> np.ndarray:
    """Closest point of D8 (even-sum integer lattice) to each row of x. x: (..., 8)."""
    r = np.round(x)                                   # nearest integer per coord
    s = np.rint(r.sum(axis=-1)).astype(np.int64)
    odd = (s % 2) != 0
    if np.any(odd):
        # For odd-sum rows, flip the single coord whose rounding was least decisive
        # (smallest |distance_down - distance_up|), to the other integer. This
        # changes the coordinate sum by ±1, restoring even parity at minimal cost.
        d_down = (x - np.floor(x)) ** 2
        d_up = (x - (np.floor(x) + 1)) ** 2
        fix_cost = np.abs(d_down - d_up)              # how cheap it is to flip coord
        j = np.argmin(fix_cost, axis=-1)
        rows = np.nonzero(odd)[0]
        fl = np.floor(x[rows, j[rows]])
        # current r is either fl or fl+1; map to the opposite one:
        r[rows, j[rows]] = (2 * fl + 1) - r[rows, j[rows]]
    return r


def closest_point(x: np.ndarray) -> np.ndarray:
    """Closest E8 lattice point to each row of x. x: (..., 8) -> (..., 8) float."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, DIM)
    c1 = _closest_d8(flat)                            # D8 coset
    c2 = _closest_d8(flat - 0.5) + 0.5                # D8 + 1/2 coset
    d1 = ((flat - c1) ** 2).sum(axis=-1)
    d2 = ((flat - c2) ** 2).sum(axis=-1)
    out = np.where((d1 < d2)[:, None], c1, c2)        # ties -> c2 (matches upstream mse<mse2)
    return out.reshape(x.shape)


def to_coords(p: np.ndarray) -> np.ndarray:
    """Integer coordinates v of a lattice point p = G v  (v = G^{-1} p)."""
    return np.rint(np.asarray(p, dtype=np.float64) @ G_INV.T).astype(np.int64)


def from_coords(v: np.ndarray) -> np.ndarray:
    """Lattice point p = G v from integer coordinates v.  (This is the p <- Gc step.)"""
    return np.asarray(v, dtype=np.float64) @ G.T
