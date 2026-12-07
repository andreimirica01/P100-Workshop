#!/usr/bin/env python3
"""sm60-sign-tables: mode 8's sign masks come from a small LDS table instead of POPC + two 22-bit multiplies.

After sm60-exact-signs the inner loop of native_gu_fused_kernel holds more XMAD (100-126 per two-row pass) than VMAD
(64): nib_bits' __umul24(n, 0x204081) has a 22-bit constant, which sm_60 builds from ~5 XMAD, twice per 8 weights,
and the ksigns formats add a POPC (1.7 ns per warp on GP100, the slowest simple op measured).  The masks depend only
on the 7 sign bits (IQ2_XXS / IQ2_XS / IQ3_XXS) or on a sign nibble (IQ2_S / IQ3_S), so a block stages them once:
  ksigns formats: 128 x {m_lo, m_hi}  (1 KB of LDS; the blocks per SM do not change: 4 / 3 / 4)
  nibble formats: 16 x m              (64 B)
and DotG<TY, 2> applies (g ^ m) + (m & 0x01010101).  The table holds exactly the values the arithmetic produced, so the
integers and floats are the same.  Switch: STRATA_SM60_SIGNTAB=0 keeps the arithmetic (SG = 1); cc 6.0 only.
Needs sm60-exact-signs.py and sm60-iq2xs-mode8.py applied first.

usage: sm60-sign-tables.py <strata tree>
"""
import re, sys
from pathlib import Path

p = Path(sys.argv[1]) / "src/kernels/cuda/iq_kernels.cu"
s = p.read_text()
if "STRATA_SM60_SIGNTAB" in s:
    sys.exit("already applied")
if "STRATA_SM60_XS8" not in s:
    sys.exit("apply sm60-exact-signs.py and sm60-iq2xs-mode8.py first")

def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)

# 1. helpers after nib_apply
sub("__device__ __forceinline__ int nib_apply(int g, uint32_t b) { return (int) (((uint32_t) g ^ ((b << 8) - b)) + b); }\n",
    """__device__ __forceinline__ int nib_apply(int g, uint32_t b) { return (int) (((uint32_t) g ^ ((b << 8) - b)) + b); }
// sm60-sign-tables: the same word from a staged mask m (0xff per negative byte): b = m & 0x01010101
__device__ __forceinline__ int mask_apply(int g, uint32_t m) { return (int) (((uint32_t) g ^ m) + (m & 0x01010101u)); }
template<int TY> struct SignTab { static constexpr int N = (TY == 16 || TY == 17 || TY == 18) ? 256 : (TY == 21 || TY == 22) ? 16 : 1; };
// ksigns formats: entry v (7 sign bits) = {mask of signs 0-3, mask of signs 4-7} of unpack_ksigns' byte; nibble formats: entry n = its mask
template<int TY> __device__ __forceinline__ void stage_sign_tab(uint32_t* t, int tid, int nthreads) {
    if constexpr (SignTab<TY>::N == 256) {
        for (int v = tid; v < 128; v += nthreads) {
            const uint32_t sg = (uint32_t) v | ((__popc(v) & 1) << 7);
            t[2 * v] = (uint32_t) nib_mask(sg);
            t[2 * v + 1] = (uint32_t) nib_mask(sg >> 4);
        }
    } else if constexpr (SignTab<TY>::N == 16) {
        for (int n = tid; n < 16; n += nthreads) t[n] = (uint32_t) nib_mask((uint32_t) n);
    }
}
""")

# 2. every DotG::f gets the table pointer (defaulted, so native_gu_lds_kernel's calls are unchanged)
n_sig = 0
def sig(m):
    global n_sig; n_sig += 1
    return m.group(0)[:-1].rstrip() + ", const uint32_t* st = nullptr)"
s = re.sub(r"(template<int SG> struct DotG<(?:16|17|18|21|22), SG> \{ __device__ static __forceinline__ float f\(const void\* vbq, const block_q8_1\* bq8_1, int kbx, int iqs,\n\s*const uint(?:32|64)_t\* grid\))", sig, s)
assert n_sig == 5, n_sig
sub("const uint32_t*) { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); } };",
    "const uint32_t*, const uint32_t* = nullptr) { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); } };")

# 3. the SG == 2 branch in front of each SG == 1 branch
def branch(idx_expr, kind, acc, g0, g1):
    if kind == "k":   # ksigns: one 64-bit entry
        return (f"if constexpr (SG == 2) {{\n"
                f"            const uint2 mm = *(const uint2*) (st + 2 * ({idx_expr}));\n"
                f"            {acc} = ggml_cuda_dp4a(mask_apply({g0}, mm.x), u0, {acc});\n"
                f"            {acc} = ggml_cuda_dp4a(mask_apply({g1}, mm.y), u1, {acc});\n"
                f"        }} else ")
    return (f"if constexpr (SG == 2) {{\n"
            f"            const uint32_t sp = {idx_expr};\n"
            f"            {acc} = ggml_cuda_dp4a(mask_apply({g0}, st[sp & 0xFu]), u0, {acc});\n"
            f"            {acc} = ggml_cuda_dp4a(mask_apply({g1}, st[sp >> 4]), u1, {acc});\n"
            f"        }} else ")

# IQ2_S (22)
sub("""        if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs_packed_8[l0 / 2]), b1 = nib_bits(signs_packed_8[l0 / 2] >> 4);
            acc = ggml_cuda_dp4a(nib_apply(grid_pos[0], b0), u0, acc);""",
    "        " + branch("signs_packed_8[l0 / 2]", "n", "acc", "grid_pos[0]", "grid_pos[1]") + """if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs_packed_8[l0 / 2]), b1 = nib_bits(signs_packed_8[l0 / 2] >> 4);
            acc = ggml_cuda_dp4a(nib_apply(grid_pos[0], b0), u0, acc);""")
# IQ3_XXS (18)
sub("""        if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs), b1 = nib_bits(signs >> 4);""",
    "        " + branch("(aux32 >> (7 * l0 / 2)) & 0x7Fu", "k", "sumi", "grid_pos.x", "grid_pos.y") + """if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs), b1 = nib_bits(signs >> 4);""")
# IQ3_S (21)
sub("""        if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs_packed_8[l0 / 2]), b1 = nib_bits(signs_packed_8[l0 / 2] >> 4);
            sumi = ggml_cuda_dp4a(nib_apply(grid_pos.x, b0), u0, sumi);""",
    "        " + branch("signs_packed_8[l0 / 2]", "n", "sumi", "grid_pos.x", "grid_pos.y") + """if constexpr (SG == 1) {
            const uint32_t b0 = nib_bits(signs_packed_8[l0 / 2]), b1 = nib_bits(signs_packed_8[l0 / 2] >> 4);
            sumi = ggml_cuda_dp4a(nib_apply(grid_pos.x, b0), u0, sumi);""")
# IQ2_XS (17)
sub("""        if constexpr (SG == 1) {
            const uint32_t v = (uint32_t) (q2[l0 / 2] >> 9), sg = v | ((__popc(v) & 1) << 7);   // unpack_ksigns' byte""",
    "        " + branch("(uint32_t) (q2[l0 / 2] >> 9)", "k", "acc", "(int) grid_pos.x", "(int) grid_pos.y") + """if constexpr (SG == 1) {
            const uint32_t v = (uint32_t) (q2[l0 / 2] >> 9), sg = v | ((__popc(v) & 1) << 7);   // unpack_ksigns' byte""")
# IQ2_XXS (16)
sub("""        if constexpr (SG == 1) {
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7F, sg = v | ((__popc(v) & 1) << 7);""",
    "        " + branch("(aux32 >> (7 * k0 / 2)) & 0x7Fu", "k", "sumi", "(int) grid_pos.x", "(int) grid_pos.y") + """if constexpr (SG == 1) {
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7F, sg = v | ((__popc(v) & 1) << 7);""")

# IQ3_XXS computes `signs` (unpack_ksigns) before the branch: harmless (dead in SG == 2, the compiler drops it)

# 4. the fused kernel: SG template parameter, the table, the call
sub("""template<int TG>
__global__ void __launch_bounds__(256) native_gu_fused_kernel(""",
    """template<int TG, int SG = 1>   // sm60-sign-tables: SG = 2 reads the sign masks from a staged LDS table
__global__ void __launch_bounds__(256) native_gu_fused_kernel(""")
i = s.index("__global__ void __launch_bounds__(256) native_gu_fused_kernel(")
j = s.index("// dflash2-kern: Strix Halo (gfx1151) takes mode 8", i)
body = s[i:j]
old = """    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
"""
new = """    __shared__ float res[LDS_NT][64];
    __shared__ uint32_t ssign[SG == 2 ? SignTab<TG>::N : 1];
    extern __shared__ int sx_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    if constexpr (SG == 2) stage_sign_tab<TG>(ssign, tid, 256);   // visible after the chunk loop's first __syncthreads
"""
assert body.count(old) == 1
body = body.replace(old, new)
for r in ("w0", "w1"):
    o = f"DotG<TG, 1>::f({r}, xk, kbx, iqs, sgrid);"
    assert body.count(o) == 1
    body = body.replace(o, f"DotG<TG, SG>::f({r}, xk, kbx, iqs, sgrid, ssign);")
s = s[:i] + body + s[j:]

# 5. the switch and the launches
sub("int g_exp_mode = -1;   // native_expert_set_mode",
    """// sm60-sign-tables: on by default on compute capability 6.0 (STRATA_SM60_SIGNTAB=0: the arithmetic masks)
bool sm60_signtab() {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        const char* v = std::getenv("STRATA_SM60_SIGNTAB");
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = (major == 6 && minor == 0 && !(v != nullptr && v[0] == '0')) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode""")
for t in ("16", "17", "18", "21"):
    pat = re.compile(r"            case %s: native_gu_fused_kernel<%s><<<gl, 256, sh, s>>>\(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq\); break;[^\n]*\n" % (t, t))
    assert len(pat.findall(s)) == 1, t
    s = pat.sub("            case %s: if (sm60_signtab()) native_gu_fused_kernel<%s, 2><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);\n"
                "                     else native_gu_fused_kernel<%s><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);\n"
                "                     break;\n" % (t, t, t), s)
sub("            default: native_gu_fused_kernel<22><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;\n",
    "            default: if (sm60_signtab()) native_gu_fused_kernel<22, 2><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);\n"
    "                     else native_gu_fused_kernel<22><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);\n"
    "                     break;\n")
p.write_text(s)
print("sm60-sign-tables: applied")
