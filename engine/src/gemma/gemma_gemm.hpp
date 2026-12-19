// src/gemma/gemma_gemm.hpp - tensor-core matrix products for big batches (see gemma_gemm.cu)
#pragma once
#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::gemma {

constexpr int GEMM_MIN_COLS = 32;                          // fewer columns: the quantized mat-vec kernels are as fast
constexpr size_t GEMM_MAX_WEIGHT_ELEMS = size_t(144) << 20;  // the half-precision copy of one weight matrix (Muse-Glimmer's 6656 x 19968 feed-forward matrices fit; the 262144-row head of Gemma is left to the mat-vec kernels)

// out[c * N + row] = sum_k W[row][k] * x[c][k] for c < ncols; false when this path does not take the call (the caller then uses launch_mmvq's kernels).
// Set GEMMA_NO_GEMM=1 to turn it off.
struct LoraRef { const float* A; const float* B; int r; float scale; };   // y += scale * B (A x), A: [r][K], B: [N][r]
// lora (may be null): merged into the dense copy of the weight on the way, so it costs next to nothing
struct ClipRef { float imin, imax, omin, omax; };   // the picture tower clamps the input and the output of its linears
bool launch_gemm(int type, const void* W, int N, int K, const float* xf, float* out, int ncols, cudaStream_t s, const LoraRef* lora = nullptr, const ClipRef* clip = nullptr);
bool gemm_available();
// y[n][N] += scale * B (A x) in fp32 on cuBLAS (A: [r][K], B: [N][r]; t: scratch of n * r floats); false: use the plain kernels
bool launch_lora_gemm(const float* A, const float* B, int r, float scale, const float* x, float* t, float* y, int n, int K, int N, cudaStream_t s);
// attention of an n-token prompt chunk on the tensor cores: q [n][heads][hd] fp32 (normed and rotated), the half caches [kvh][cap][hd] (slot = position % cap), out [n][heads][hd];
// the chunk holds positions pos0 .. pos0 + n - 1.  Queries go in blocks against the keys they can see (causal, and the sliding window when window > 0).
// false: not taken (small chunk, unsupported shape, no memory) - the caller uses the plain kernel.  GEMMA_ATT_OLD=1 turns it off.
bool launch_attention_tc(const float* q, const __half* kc, const __half* vc, float* out, int n, int heads, int kvh, int hd, int cap, int window, float scale, int pos0, cudaStream_t s);
// the cuBLAS handle (a cublasHandle_t) bound to this stream, created on first use; nullptr when cuBLAS cannot start
void* gemm_handle(cudaStream_t s);

}  // namespace strata::gemma
