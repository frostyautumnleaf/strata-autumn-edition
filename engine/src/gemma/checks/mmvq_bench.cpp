// usage: mmvq_bench TARGET.gguf DRAFTER.gguf OUTDIR   (GEMMA_MMVQ_OLD=1 for the one-row kernels)
#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <random>
using namespace strata::gemma;
int main(int argc, char** argv) {
    std::string err;
    auto tg = GgufFile::open(argv[1], err), dr = GgufFile::open(argv[2], err);
    if (!tg || !dr) { fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    struct Case { const GgufFile* f; const char* name; };
    std::vector<Case> cases = {{tg.get(), "output.weight"}, {tg.get(), "blk.0.ffn_gate.weight"}, {tg.get(), "blk.0.attn_k.weight"}, {tg.get(), "blk.0.attn_output.weight"},
                               {dr.get(), "blk.0.ffn_gate.weight"}, {dr.get(), "blk.0.attn_k.weight"}, {dr.get(), "blk.0.attn_output.weight"}, {dr.get(), "blk.0.ffn_down.weight"}};
    if (argc > 4) { for (int i = 4; i + 1 < argc; i += 2) cases.push_back({std::string(argv[i]) == "t" ? tg.get() : dr.get(), argv[i + 1]}); }
    cudaStream_t st; cudaStreamCreate(&st);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const auto& cs : cases) {
        const TensorInfo* t = cs.f->tensor(cs.name);
        if (!t) { printf("%s: missing\n", cs.name); continue; }
        void* W; cudaMalloc(&W, t->bytes);
        const size_t step = 256u << 20;
        for (size_t off = 0; off < t->bytes; off += step) cudaMemcpy((char*)W + off, t->data + off, std::min<size_t>(step, t->bytes - off), cudaMemcpyHostToDevice);
        const int K = (int)t->ne[0], N = (int)t->rows();
        for (int nc : {1, 4, 5, 8, 12, 16}) {
            std::vector<float> hx((size_t)nc * K);
            for (auto& v : hx) v = nd(rng);
            float *dx, *dout; cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dout, (size_t)nc * N * 4);
            cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            launch_mmvq(t->type, W, N, K, nullptr, dx, dout, nc, st);
            cudaStreamSynchronize(st);
            std::vector<float> ho((size_t)nc * N);
            cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost);
            char fn[512]; snprintf(fn, sizeof fn, "%s/%s_%d.bin", argv[3], std::string(cs.name).c_str(), nc);
            FILE* fo = fopen(fn, "wb"); fwrite(ho.data(), 4, ho.size(), fo); fclose(fo);
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            const int it = 30;
            cudaEventRecord(a, st);
            for (int i = 0; i < it; ++i) launch_mmvq(t->type, W, N, K, nullptr, dx, dout, nc, st);
            cudaEventRecord(b, st); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); ms /= it;
            printf("%-26s type %2d N %6d K %5d cols %2d: %7.3f ms  %6.1f GB/s of weights\n", cs.name, t->type, N, K, nc, ms, t->bytes / 1e9 / (ms / 1e3));
            cudaFree(dx); cudaFree(dout);
        }
        cudaFree(W);
    }
    return 0;
}
