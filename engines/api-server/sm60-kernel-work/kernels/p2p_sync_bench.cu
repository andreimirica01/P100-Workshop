// p2p_sync_bench: what one cross-card exchange costs, to judge "both cards compute the same layer" designs.
// Per round: card A sends `out_bytes` (a window's q8_1 activations) to card B, B runs a trivial kernel, B sends
// `back_bytes` (the experts' outputs) to A, A waits.  That is the minimum sync of expert parallelism per layer.
//   /usr/bin/nvcc -O3 -arch=sm_60 -o p2p_sync_bench p2p_sync_bench.cu && ./p2p_sync_bench [rounds=2000]
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
__global__ void touch(float* p, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1.0f; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 2000;
    int n = 0; cudaGetDeviceCount(&n);
    if (n < 2) { std::printf("needs 2 devices\n"); return 1; }
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1); cudaDeviceCanAccessPeer(&can10, 1, 0);
    cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0);
    cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0);
    std::printf("peer access 0->1 %d, 1->0 %d\n", can01, can10);
    const size_t sizes[][2] = {{9216, 30720}, {9216 * 2, 30720 * 2}, {1 << 20, 1 << 20}, {64 << 20, 64 << 20}};
    for (auto& sz : sizes) {
        const size_t ob = sz[0], bb = sz[1], mx = std::max(ob, bb);
        float *a, *b; cudaStream_t sa, sb;
        cudaSetDevice(0); cudaMalloc(&a, mx); cudaStreamCreate(&sa); cudaMemset(a, 0, mx);
        cudaSetDevice(1); cudaMalloc(&b, mx); cudaStreamCreate(&sb); cudaMemset(b, 0, mx);
        const int r = mx > (8u << 20) ? 20 : rounds;
        std::vector<double> t(r);
        for (int i = -20; i < r; ++i) {
            const double t0 = now();
            cudaSetDevice(0);
            cudaMemcpyPeerAsync(b, 1, a, 0, ob, sa);            // A -> B: the activations
            cudaStreamSynchronize(sa);
            cudaSetDevice(1);
            touch<<<(unsigned) ((bb / 4 + 255) / 256), 256, 0, sb>>>(b, (int) (bb / 4));   // B's share of the work (trivial here)
            cudaMemcpyPeerAsync(a, 0, b, 1, bb, sb);            // B -> A: the outputs
            cudaStreamSynchronize(sb);
            if (i >= 0) t[i] = now() - t0;
        }
        std::sort(t.begin(), t.end());
        std::printf("out %8zu B, back %8zu B: round trip median %8.1f us, p10 %8.1f, p90 %8.1f%s\n", ob, bb, 1e6 * t[r / 2],
                    1e6 * t[r / 10], 1e6 * t[r * 9 / 10],
                    mx >= (1u << 20) ? "" : "   <- one layer's exchange for a 3-token window (x2 row: 6 tokens)");
        if (mx >= (64u << 20)) std::printf("   bulk: %.2f GB/s each way (the slower link sets it)\n", (double) (ob + bb) / t[r / 2] / 1e9);
        cudaFree(b); cudaSetDevice(0); cudaFree(a);
    }
    return 0;
}
