// membw_bench: what the card's memory can deliver to a kernel, as the ceiling the engine's stages are compared with.
//   read : every thread sums 16-byte words of a buffer (coalesced, grid-stride)          -> GB/s read
//   copy : dst[i] = src[i]                                                                -> GB/s read + GB/s written
//   /usr/bin/nvcc -O3 -arch=sm_60 -o membw_bench membw_bench.cu && ./membw_bench [device] [MiB=256]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
__global__ void read_k(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned s = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) { const uint4 v = p[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345u) out[0] = s;
}
__global__ void copy_k(const uint4* __restrict__ p, uint4* __restrict__ q, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) q[i] = p[i];
}
int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const size_t mib = argc > 2 ? std::atoi(argv[2]) : 256, bytes = mib << 20, n = bytes / 16;
    cudaSetDevice(dev);
    uint4 *a, *b; unsigned* o;
    if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess) { std::printf("not enough free VRAM for 2 x %zu MiB\n", mib); return 1; }
    cudaMalloc(&o, 4); cudaMemset(a, 1, bytes); cudaMemset(b, 0, bytes);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int blocks : {56 * 2, 56 * 4, 56 * 8, 56 * 16}) {
        float best_r = 1e9f, best_c = 1e9f, ms;
        for (int t = 0; t < 6; ++t) {
            cudaEventRecord(e0); for (int i = 0; i < 8; ++i) read_k<<<blocks, 256>>>(a, n, o); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1); if (t && ms < best_r) best_r = ms;
            cudaEventRecord(e0); for (int i = 0; i < 8; ++i) copy_k<<<blocks, 256>>>(a, b, n); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1); if (t && ms < best_c) best_c = ms;
        }
        std::printf("device %d, %4zu MiB, %4d blocks x 256: read %6.1f GB/s   copy %6.1f GB/s read + %6.1f GB/s write\n", dev, mib, blocks,
                    8.0 * bytes / best_r / 1e6, 8.0 * bytes / best_c / 1e6, 8.0 * bytes / best_c / 1e6);
    }
    return 0;
}
