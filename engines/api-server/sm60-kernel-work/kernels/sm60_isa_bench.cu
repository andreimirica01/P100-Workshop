// sm60_isa_bench: what one GP100 SM can issue per second, per instruction class, with every SM busy.
// (Re-created on the server 2026-11-13; the Mac copy in ai-server-config/kernels/ was not reachable from here.)
//
// Each test runs BLOCKS x 256 threads; a thread executes ITERS iterations of a loop body that holds CH independent
// chains of the op under test (CH = 8: throughput, the issue limit; CH = 1: latency chain).  Reported:
//   Gops/s  = ops executed per second over the whole card
//   ns/op   = per warp-instruction time on one SM (lower bound of the issue interval when CH = 8)
// The dp4a rows give the cost of one emulated dp4a (4 VMAD) and of the alternatives for a 4-value dot product.
//   /usr/bin/nvcc -O3 -arch=sm_60 -o sm60_isa_bench sm60_isa_bench.cu && ./sm60_isa_bench [device] [iters]
//   cuobjdump -sass sm60_isa_bench | less        (check that each body is the instruction it claims)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

enum { OP_IADD, OP_LOP, OP_SHL, OP_XMAD, OP_IMUL32, OP_VMAD, OP_DP4A, OP_DP4A_XMAD2, OP_PRMT, OP_FFMA, OP_FMUL_FADD,
       OP_HFMA2, OP_I2F, OP_I2F_FFMA4, OP_LDS, OP_LDS_RAND, OP_POPC, OP_SHFL, OP_VSUB4, OP_VCMPNE4, OP_COUNT };
static const char* kName[] = {"IADD", "LOP (xor)", "SHL", "XMAD (16x16+32)", "IMUL 32x32", "VMAD.S8.S8 (1 byte pair)",
                              "dp4a emulated (4 VMAD)", "dp4 via 2 packed IMUL", "PRMT (__byte_perm)", "FFMA",
                              "FMUL+FADD (no contraction)", "HFMA2 (2 fp16 fma)", "I2F (int->float)",
                              "4x(byte extract+I2F+FFMA)", "LDS sequential", "LDS random (4 KB table)", "POPC",
                              "SHFL (xor 16)", "__vsub4", "__vcmpne4"};
static const int kOpsPerBody[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

__device__ __forceinline__ int vmad1(int a, int b, int c) {
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;" : "+&r"(c) : "r"(a), "r"(b));
    return c;
}
__device__ __forceinline__ int dp4a_emu(int a, int b, int c) {
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;" : "+&r"(c) : "r"(a), "r"(b));
    return c;
}

template<int OP, int CH>
__global__ void __launch_bounds__(256) bench_kernel(const int* __restrict__ seed, int iters, int* __restrict__ out) {
    __shared__ int tab[1024];
    for (int i = threadIdx.x; i < 1024; i += 256) tab[i] = seed[i];
    __syncthreads();
    int a[CH], b[CH];
    float f[CH];
    __half2 h[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        a[c] = seed[(threadIdx.x + 17 * c) & 1023];
        b[c] = seed[(threadIdx.x + 31 * c + 5) & 1023] | 1;
        f[c] = (float) (a[c] & 255) * 1e-3f;
        h[c] = __floats2half2_rn(f[c], f[c] + 0.5f);
    }
    const float fk = (float) (seed[3] & 7) * 1e-4f + 0.999f;
    const __half2 hk = __floats2half2_rn(fk, fk);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            if constexpr (OP == OP_IADD) a[c] += b[c];
            else if constexpr (OP == OP_LOP) a[c] ^= b[c];
            else if constexpr (OP == OP_SHL) a[c] = (a[c] << (b[c] & 3)) | 1;
            else if constexpr (OP == OP_XMAD) a[c] = (int) ((unsigned) (a[c] & 0xffff) * (unsigned) (b[c] & 0xffff)) + b[c];
            else if constexpr (OP == OP_IMUL32) a[c] = a[c] * b[c];
            else if constexpr (OP == OP_VMAD) a[c] = vmad1(b[c], a[c], a[c]);
            else if constexpr (OP == OP_DP4A) a[c] = dp4a_emu(b[c], a[c], a[c]);
            else if constexpr (OP == OP_DP4A_XMAD2) {
                // g bytes 1..62 (unsigned), u bytes offset to 0..255: two 32-bit multiplies, each a 2-term dot product
                const unsigned g = (unsigned) b[c] & 0x3f3f3f3fu, u = (unsigned) a[c];
                const unsigned p0 = ((g & 0xffu) | ((g << 8) & 0xff0000u)) * (((u >> 8) & 0xffu) | ((u << 16) & 0xff0000u));
                const unsigned p1 = (((g >> 16) & 0xffu) | ((g >> 8) & 0xff0000u)) * ((u >> 24) | (u & 0xff0000u));
                a[c] += (int) ((p0 >> 16) + (p1 >> 16));
            }
            else if constexpr (OP == OP_PRMT) a[c] = (int) __byte_perm((unsigned) a[c], (unsigned) b[c], 0x5140u + (unsigned) (it & 1));
            else if constexpr (OP == OP_FFMA) f[c] = fmaf(f[c], fk, 1e-7f);
            else if constexpr (OP == OP_FMUL_FADD) f[c] = __fadd_rn(__fmul_rn(f[c], fk), 1e-7f);
            else if constexpr (OP == OP_HFMA2) h[c] = __hfma2(h[c], hk, hk);
            else if constexpr (OP == OP_I2F) f[c] += (float) (a[c] ^= b[c]);   // 1 LOP + 1 I2F + 1 FADD: subtract LOP and FADD rows
            else if constexpr (OP == OP_I2F_FFMA4) {
                const int u = a[c];
                a[c] ^= b[c];
#pragma unroll
                for (int k = 0; k < 4; ++k) f[c] = fmaf((float) (int) (signed char) (u >> (8 * k)), fk, f[c]);
            }
            else if constexpr (OP == OP_LDS) a[c] += tab[(it + c) & 1023];
            else if constexpr (OP == OP_LDS_RAND) a[c] = tab[(a[c] ^ b[c]) & 1023] + it;
            else if constexpr (OP == OP_POPC) a[c] = __popc(a[c]) + b[c];
            else if constexpr (OP == OP_SHFL) a[c] = __shfl_xor_sync(0xffffffffu, a[c], 16) + 1;
            else if constexpr (OP == OP_VSUB4) a[c] = (int) __vsub4((unsigned) a[c], (unsigned) b[c]);
            else if constexpr (OP == OP_VCMPNE4) a[c] = (int) __vcmpne4((unsigned) a[c], (unsigned) b[c]) ^ it;
        }
    }
    int r = 0;
    float fr = 0.0f;
#pragma unroll
    for (int c = 0; c < CH; ++c) { r ^= a[c]; fr += f[c] + __low2float(h[c]); }
    if (threadIdx.x == 0) out[blockIdx.x] = r ^ (int) fr;
}

template<int OP, int CH> static double run(const int* seed, int iters, int* out, int blocks) {
    bench_kernel<OP, CH><<<blocks, 256>>>(seed, 64, out);   // warm-up
    cudaDeviceSynchronize();
    double best = 1e30;
    for (int t = 0; t < 5; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        bench_kernel<OP, CH><<<blocks, 256>>>(seed, iters, out);
        cudaDeviceSynchronize();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = s < best ? s : best;
    }
    return best;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0, iters = argc > 2 ? std::atoi(argv[2]) : 200000;
    if (cudaSetDevice(dev) != cudaSuccess) { std::fprintf(stderr, "no device %d\n", dev); return 1; }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);
    const int sms = p.multiProcessorCount, blocks = sms * 8;   // 2048 threads = 64 warps per SM: the SM's limit
    std::vector<int> hs(1024);
    unsigned x = 0x9e3779b9u;
    for (int& v : hs) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = (int) x; }
    int *seed, *out;
    cudaMalloc(&seed, 1024 * sizeof(int));
    cudaMalloc(&out, blocks * sizeof(int));
    cudaMemcpy(seed, hs.data(), 1024 * sizeof(int), cudaMemcpyHostToDevice);
    std::printf("%s  sm_%d%d  %d SMs  %d blocks x 256 threads  %d iters\n", p.name, p.major, p.minor, sms, blocks, iters);
    std::printf("%-30s %12s %12s %12s %12s\n", "op", "Gops/s CH=8", "ns/warp-op", "Gops/s CH=1", "latency ns");
    const double thr = (double) blocks * 256.0, warps_sm = 64.0;
#define ROW(OP) { \
        const double s8 = run<OP, 8>(seed, iters, out, blocks), s1 = run<OP, 1>(seed, iters, out, blocks); \
        const double o8 = thr * 8.0 * iters * kOpsPerBody[OP] / s8, o1 = thr * iters * kOpsPerBody[OP] / s1; \
        std::printf("%-30s %12.2f %12.3f %12.2f %12.2f\n", kName[OP], o8 / 1e9, s8 * 1e9 / (warps_sm * 8.0 * iters), o1 / 1e9, \
                    s1 * 1e9 / iters); }
    ROW(OP_IADD) ROW(OP_LOP) ROW(OP_SHL) ROW(OP_XMAD) ROW(OP_IMUL32) ROW(OP_VMAD) ROW(OP_DP4A) ROW(OP_DP4A_XMAD2)
    ROW(OP_PRMT) ROW(OP_FFMA) ROW(OP_FMUL_FADD) ROW(OP_HFMA2) ROW(OP_I2F) ROW(OP_I2F_FFMA4) ROW(OP_LDS) ROW(OP_LDS_RAND)
    ROW(OP_POPC) ROW(OP_SHFL) ROW(OP_VSUB4) ROW(OP_VCMPNE4)
    std::printf("ns/warp-op: wall time x 1 SM / (64 warps x 8 chains x iters): the SM's issue interval for that op.\n"
                "latency ns: one dependent chain per thread, 64 warps per SM, so it is latency only if > 64 x ns/warp-op.\n");
    return 0;
}
