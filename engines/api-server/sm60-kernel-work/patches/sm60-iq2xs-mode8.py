#!/usr/bin/env python3
"""sm60-iq2xs-mode8: IQ2_XS gate/up joins mode 8 (native_gu_fused_kernel) on the P100.

Upstream's mode 8 covers IQ2_XXS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS; an IQ2_XS layer (10 of this model's 48) falls
back to the CUDA layout: codebook in global memory, emulated __vcmpne4 / __vsub4 signs, separate SwiGLU + q8_1
launches.  This adds GridOf<17> (iq2xs_grid, 512 x 8 B = 4 KB of LDS) and DotG<17> = vec_dot_iq2_xs_q8_1 with the
grid in LDS and the exact sign step of sm60-exact-signs.  Same integers, same per-(row, entry) float order as the other
mode-8 formats, so it must hash equal to the CUDA layout (native_expert_bench verifies).
Switch: STRATA_SM60_XS8=0 keeps the CUDA layout for IQ2_XS.  Needs sm60-exact-signs.py applied first.

usage: sm60-iq2xs-mode8.py <strata tree>
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "src/kernels/cuda/iq_kernels.cu"
s = p.read_text()
if "STRATA_SM60_XS8" in s:
    sys.exit("already applied")
if "nib_apply(" not in s:
    sys.exit("apply sm60-exact-signs.py first")

def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old))
    s = s.replace(old, new)

sub("template<> struct GridOf<16> {",
    "template<> struct GridOf<17> { using T = uint64_t; static constexpr int N = 512; __device__ static const T* src() { return iq2xs_grid; } };   // sm60-iq2xs-mode8\n"
    "template<> struct GridOf<16> {")

sub("// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats\n",
    """// sm60-iq2xs-mode8: vec_dot_iq2_xs_q8_1 with the grid in LDS - the same integers, the same floats
template<int SG> struct DotG<17, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + (q2[l0 / 2] & 0x1FF));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const uint32_t v = (uint32_t) (q2[l0 / 2] >> 9), sg = v | ((__popc(v) & 1) << 7);   // unpack_ksigns' byte
            const uint32_t b0 = nib_bits(sg), b1 = nib_bits(sg >> 4);
            acc = ggml_cuda_dp4a(nib_apply((int) grid_pos.x, b0), u0, acc);
            acc = ggml_cuda_dp4a(nib_apply((int) grid_pos.y, b1), u1, acc);
        } else {
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, acc);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats
""")

# the switch: compute capability 6.0 only, STRATA_SM60_XS8=0 turns it off
sub("int g_exp_mode = -1;   // native_expert_set_mode",
    """// sm60-iq2xs-mode8: IQ2_XS gate/up in mode 8 on compute capability 6.0 (STRATA_SM60_XS8=0: the CUDA layout, as upstream)
bool sm60_xs8() {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        const char* v = std::getenv("STRATA_SM60_XS8");
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = (major == 6 && minor == 0 && !(v != nullptr && v[0] == '0')) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode""")

sub("const bool fused_gu = !nib_layout(L) && em0 == 8 && ((kExpLds16 && L.gu_type == 16) || L.gu_type == 18 ||",
    "const bool fused_gu = !nib_layout(L) && em0 == 8 && ((kExpLds16 && L.gu_type == 16) || (L.gu_type == 17 && sm60_xs8()) || L.gu_type == 18 ||")
sub("            case 16: native_gu_fused_kernel<16><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;\n",
    "            case 16: native_gu_fused_kernel<16><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;\n"
    "            case 17: native_gu_fused_kernel<17><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;   // sm60-iq2xs-mode8\n")
p.write_text(s)
print("sm60-iq2xs-mode8: applied")
