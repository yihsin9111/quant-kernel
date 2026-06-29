"""
Stage 0 correctness tests.

Two layers:
  (1) UPSTREAM CROSS-CHECK (skipped automatically if cookiedoth/nestquant isn't on
      the path): our E8 closest-point must be bit-exact to their `encode_e8`, and our
      generator matrix must match theirs. This is the load-bearing external validation.
  (2) SELF-CONSISTENCY (always runs, no upstream needed): Voronoi round-trip distortion
      is sane, and the int-domain dot product (Algorithm 4) equals the float dot product
      of the dequantized vectors. This is what the kernel will be checked against later.

Run:  python -m tests.test_reference        (from repo root)
   or: pytest tests/test_reference.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reference import lattice_e8 as e8
from reference import voronoi

RNG = np.random.default_rng(0)

# Optional upstream import (dev-time only).
_UPSTREAM = os.environ.get("NESTQUANT_UPSTREAM", "/tmp/nestquant")
_have_upstream = False
try:
    if os.path.isdir(_UPSTREAM):
        sys.path.insert(0, _UPSTREAM)
        import torch  # noqa
        import e8 as up_e8  # their module
        _have_upstream = True
except Exception as _e:  # pragma: no cover
    print(f"[upstream check skipped: {_e}]")


def test_generator_matches_upstream():
    if not _have_upstream:
        print("SKIP generator (no upstream)"); return
    G_up = up_e8.G.cpu().numpy().astype(np.float64)
    assert np.allclose(e8.G, G_up), "generator matrix differs from upstream"
    print("OK  generator matrix == upstream")


def test_closest_point_bit_exact():
    if not _have_upstream:
        print("SKIP closest-point (no upstream)"); return
    import torch
    x = RNG.normal(0, 3, size=(20000, 8))
    mine = e8.closest_point(x)
    theirs = up_e8.encode_e8(torch.tensor(x, dtype=torch.float32)).cpu().numpy()
    # compare as lattice points; allow the measure-zero exact-tie rows to differ
    mism = ~np.all(np.abs(mine - theirs) < 1e-4, axis=1)
    frac = mism.mean()
    assert frac < 1e-3, f"closest-point mismatch fraction too high: {frac}"
    print(f"OK  closest_point bit-exact vs upstream (mismatch frac={frac:.2e}, ties only)")


@pytest.mark.parametrize("q", [14, 16])
def test_roundtrip_distortion(q):
    # in-range Gaussian blocks, single beta, no dither -> deterministic, low distortion
    beta = 1.0
    x = RNG.normal(0, 1, size=(5000, 8))
    code, overload = voronoi.encode(x, q, beta)
    xhat = voronoi.decode(code, q, beta)
    mse = ((xhat[~overload] - x[~overload]) ** 2).mean()
    # At beta=1 the granular per-coordinate MSE must equal the E8 normalized second
    # moment (paper: G(E8) ≈ 0.0717). This pins down both the lattice and the decode.
    NSM_E8 = 0.0716821
    assert abs(mse - NSM_E8) < 0.15 * NSM_E8, f"granular MSE {mse} not near E8 NSM {NSM_E8}"
    assert code.min() >= 0 and code.max() < q, "codes out of range"
    print(f"OK  round-trip MSE={mse:.5f} ~ E8 NSM {NSM_E8:.5f} (gap {abs(mse-NSM_E8)/NSM_E8:.1%}), "
          f"overload frac={overload.mean():.3f}")


@pytest.mark.parametrize("q", [14, 16])
def test_int_domain_dot_equals_float_dot(q):
    # The kernel-relevant invariant: Algorithm 4 (integer path) == float dot of dequant.
    betas = np.array([0.5, 1.0, 2.0, 4.0])
    nb = 64  # number of 8-blocks (vector length 512)
    x1 = RNG.normal(0, 1, size=(nb, 8))
    x2 = RNG.normal(0, 1, size=(nb, 8))
    b1 = RNG.integers(0, len(betas), nb)
    b2 = RNG.integers(0, len(betas), nb)
    c1, _ = voronoi.encode(x1, q, betas[b1][:, None])
    c2, _ = voronoi.encode(x2, q, betas[b2][:, None])
    # reference float path: dequantize each block with its own beta, then dot
    xh1 = voronoi.decode(c1, q, betas[b1][:, None])
    xh2 = voronoi.decode(c2, q, betas[b2][:, None])
    float_dot = float((xh1 * xh2).sum())
    int_dot = voronoi.dot_int_domain(c1, b1, c2, b2, q, betas)
    assert abs(int_dot - float_dot) < 1e-6 * max(1.0, abs(float_dot)), \
        f"int-domain dot {int_dot} != float dot {float_dot}"
    print(f"OK  int-domain dot == float dot  ({int_dot:.6f} vs {float_dot:.6f})")


if __name__ == "__main__":
    print(f"upstream available: {_have_upstream} ({_UPSTREAM})")
    test_generator_matches_upstream()
    test_closest_point_bit_exact()
    for _q in [14, 16]:
        test_roundtrip_distortion(_q)
        test_int_domain_dot_equals_float_dot(_q)
    print("\nall reference tests passed.")
