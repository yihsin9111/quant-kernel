# Tier B kernel contract
A quantizer is kernel-eligible only if it provides:
1. a packed byte layout (defined in reference/pack.py — single source of truth),
2. a cheap __device__ decode to INTEGER lattice coordinates,
3. embedding in Z^d (alpha * Lambda subset Z^d) so the dot product runs on int cores
   WITHOUT full dequantization (paper Algorithm 4).
E8-NestQuantM: yes.  uniform-int4: yes.  LDPC-BP: NO (iterative, serial, GPU-hostile).
