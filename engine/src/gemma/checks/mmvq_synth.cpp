// usage: mmvq_synth OUTDIR  -- synthetic weights of every quantized type, products at 5..16 columns (run with and without GEMMA_MMVQ_OLD=1 and compare the files)
#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <random>
using namespace strata::gemma;
static uint16_t f16bits(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
int main(int argc, char** argv) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st; cudaStreamCreate(&st);
    struct T { int type; int elems, bytes; std::vector<int> scale_off; const char* name; };
    std::vector<T> ts = {{T_Q8_0, 32, 34, {0}, "q8_0"}, {T_Q4_0, 32, 18, {0}, "q4_0"}, {T_Q4_K, 256, 144, {0, 2}, "q4_k"}, {T_Q5_K, 256, 176, {0, 2}, "q5_k"}, {T_Q6_K, 256, 210, {208}, "q6_k"}};
    for (const auto& t : ts) for (int N : {300, 1664, 6656}) {
        const int K = 3 * 2048;   // multiple of 256
        const size_t rowb = (size_t)K / t.elems * t.bytes, total = rowb * N;
        std::vector<uint8_t> w(total);
        for (auto& b : w) b = (uint8_t)(rng() & 0xFF);
        for (size_t blk = 0; blk < total / t.bytes; ++blk) for (int so : t.scale_off) { const uint16_t u = f16bits(0.002f + 0.01f * (rng() % 100) / 100.f); memcpy(&w[blk * t.bytes + so], &u, 2); }
        void* W; cudaMalloc(&W, total); cudaMemcpy(W, w.data(), total, cudaMemcpyHostToDevice);
        for (int nc : {5, 8, 9, 13, 16}) {
            std::vector<float> hx((size_t)nc * K); for (auto& v : hx) v = nd(rng);
            float *dx, *dout; cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dout, (size_t)nc * N * 4);
            cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            launch_mmvq(t.type, W, N, K, nullptr, dx, dout, nc, st); cudaStreamSynchronize(st);
            std::vector<float> ho((size_t)nc * N); cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost);
            char fn[256]; snprintf(fn, sizeof fn, "%s/%s_%d_%d.bin", argv[1], t.name, N, nc);
            FILE* fo = fopen(fn, "wb"); fwrite(ho.data(), 4, ho.size(), fo); fclose(fo);
            cudaFree(dx); cudaFree(dout);
        }
        cudaFree(W);
    }
    printf("done\n");
    return 0;
}
