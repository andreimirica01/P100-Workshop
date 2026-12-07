#!/usr/bin/env python3
"""sm60-exact-signs: mode-8 DotG (SG == 1) sign step with 2 emulated dp4a per 8 weights instead of 4.

Old:  acc = dp4a(g0 ^ m0, u0, acc); acc = dp4a(g1 ^ m1, u1, acc); acc -= dp4a(m1, u1, dp4a(m0, u0, 0));
New:  acc = dp4a((g0 ^ m0) + b0, u0, acc); acc = dp4a((g1 ^ m1) + b1, u1, acc);
with b = one 0x01 per negative byte and m = (b << 8) - b (0xff per negative byte).  Per byte: g ^ 0xff = 255 - g, +1 =
256 - g = -g as a signed byte; with g >= 1 the byte never reaches 0x100, so nothing carries into the next byte.  Every
byte of iq2xxs_grid / iq2s_grid / iq3xxs_grid / iq3s_grid is in 1..62 (tools check: grid_byte_range.cpp).  The
integer sum is identical, so the float result is bitwise identical.

usage: sm60-exact-signs.py <strata tree>      (rewrites src/kernels/cuda/iq_kernels.cu in place, once)
"""
import re, sys
from pathlib import Path

p = Path(sys.argv[1]) / "src/kernels/cuda/iq_kernels.cu"
s = p.read_text()
if "nib_bits(" in s:
    sys.exit("already applied")

old_fn = """__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = __umul24(n & 0xFu, 0x204081u) & 0x01010101u;
    return (int) ((b << 8) - b);
}
"""
new_fn = old_fn + """// sm60-exact-signs: b = 0x01 per negative byte; (g ^ ((b << 8) - b)) + b is the signed codebook word when every
// byte of g is >= 1 (no carry between bytes) - true of all four grids (bytes 1..62).  Two dp4a per 8 weights.
__device__ __forceinline__ uint32_t nib_bits(uint32_t n) { return __umul24(n & 0xFu, 0x204081u) & 0x01010101u; }
__device__ __forceinline__ int nib_apply(int g, uint32_t b) { return (int) (((uint32_t) g ^ ((b << 8) - b)) + b); }
"""
assert s.count(old_fn) == 1
s = s.replace(old_fn, new_fn)

# the four SG == 1 bodies: "const int m0 = nib_mask(A), m1 = nib_mask(B);  X = dp4a(G0 ^ m0, u0, X);
#  X = dp4a(G1 ^ m1, u1, X);  X -= dp4a(m1, u1, dp4a(m0, u0, 0));"
pat = re.compile(
    r"const int m0 = nib_mask\((?P<a>[^;]*?)\), m1 = nib_mask\((?P<b>[^;]*?)\);\n"
    r"(?P<i>\s*)(?P<x>\w+) = ggml_cuda_dp4a\((?P<g0>[^;]*?) \^ m0, u0, (?P=x)\);\n"
    r"\s*(?P=x) = ggml_cuda_dp4a\((?P<g1>[^;]*?) \^ m1, u1, (?P=x)\);\n"
    r"\s*(?P=x) -= ggml_cuda_dp4a\(m1, u1, ggml_cuda_dp4a\(m0, u0, 0\)\);")
def rep(m):
    i, x = m["i"], m["x"]
    return (f"const uint32_t b0 = nib_bits({m['a']}), b1 = nib_bits({m['b']});\n"
            f"{i}{x} = ggml_cuda_dp4a(nib_apply({m['g0']}, b0), u0, {x});\n"
            f"{i}{x} = ggml_cuda_dp4a(nib_apply({m['g1']}, b1), u1, {x});")
s, n = pat.subn(rep, s)
assert n == 4, n
p.write_text(s)
print("sm60-exact-signs: applied to", n, "DotG bodies")
