#include "gemma_kernels.cuh"
#include "gemma_gemm.hpp"
#include <vector>
#include <map>
#include <mutex>
#include <cstdlib>
#include <cmath>
#include "gemma_gguf.hpp"

#include <cuda_fp16.h>
#include <cstdio>

namespace strata::gemma {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ unsigned ld16(const uint8_t* p) { return *reinterpret_cast<const unsigned short*>(p); }
__device__ __forceinline__ int ld32(const uint8_t* p) { return static_cast<int>(ld16(p) | (ld16(p + 2) << 16)); }   // 2-byte aligned

// ---- activation quantization (one warp per 32-element block) ----
__global__ void k_quant(const float* __restrict__ x, Q81* __restrict__ y, int K, int n) {
    const int b = blockIdx.x, c = blockIdx.y, lane = threadIdx.x;
    const float v = x[static_cast<size_t>(c) * K + b * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = d > 0.f ? __float2int_rn(v / d) : 0;
    const float sum = warp_sum(static_cast<float>(q));
    Q81& o = y[static_cast<size_t>(c) * (K / 32) + b];
    o.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        o.ds = __floats2half2_rn(d, d * sum);
    }
}

__device__ __forceinline__ void unpack_ds(const Q81& y, float& d, float& s) {
    float2 f = __half22float2(y.ds);
    d = f.x; s = f.y;
}
__device__ __forceinline__ int yq(const Q81& y, int w) { return reinterpret_cast<const int*>(y.qs)[w]; }

// ---- block dot products: acc[c] += W-block . x-block(c) ----
template <int NC> __device__ __forceinline__ void dot_q8_0(const uint8_t* wb, const Q81* xb, int kb, float* acc) {
    const float dw = h2f(ld16(wb));
    int w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = ld32(wb + 2 + 4 * i);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const Q81& y = xb[static_cast<size_t>(c) * kb];
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __dp4a(w[i], yq(y, i), s);
        float dy, sy; unpack_ds(y, dy, sy);
        acc[c] += dw * dy * static_cast<float>(s);
    }
}

__device__ __forceinline__ void k4_sm(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Q4_K (hi5 = false) and Q5_K (hi5 = true): 256 elements = 8 sub-blocks of 32 = 8 activation blocks
template <int NC, bool HI5> __device__ __forceinline__ void dot_q45_k(const uint8_t* wb, const Q81* xb, int kb, float* acc) {
    const float d = h2f(ld16(wb)), dmin = h2f(ld16(wb + 2));
    const uint8_t* sc = wb + 4;
    const uint8_t* qh = wb + 16;
    const uint8_t* qs = wb + (HI5 ? 48 : 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int sd, sm; k4_sm(j, sc, sd, sm);
        int w[8];
        const int base = (j >> 1) * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int raw = *reinterpret_cast<const int*>(qs + base + 4 * i);
            int nib = (raw >> (4 * (j & 1))) & 0x0F0F0F0F;
            if (HI5) nib |= ((*reinterpret_cast<const int*>(qh + 4 * i) >> j) & 0x01010101) << 4;
            w[i] = nib;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81& y = xb[static_cast<size_t>(c) * kb + j];
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __dp4a(w[i], yq(y, i), s);
            float dy, sy; unpack_ds(y, dy, sy);
            acc[c] += d * sd * dy * static_cast<float>(s) - dmin * sm * sy;
        }
    }
}

template <int NC> __device__ __forceinline__ void dot_q6_k(const uint8_t* wb, const Q81* xb, int kb, float* acc) {
    const uint8_t* ql = wb; const uint8_t* qh = wb + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(wb + 192);
    const float d = h2f(ld16(wb + 208));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int h = j >> 2, qd = j & 3;
        int w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lo = ld32(ql + 64 * h + 32 * (qd & 1) + 4 * i);
            const int hb = ld32(qh + 32 * h + 4 * i);
            int v = ((lo >> (4 * (qd >> 1))) & 0x0F0F0F0F) | (((hb >> (2 * qd)) & 0x03030303) << 4);
            w[i] = __vsubss4(v, 0x20202020);
        }
        const int a = 8 * h + 2 * qd;
        const float s0 = static_cast<float>(sc[a]), s1 = static_cast<float>(sc[a + 1]);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81& y = xb[static_cast<size_t>(c) * kb + j];
            int p0 = 0, p1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { p0 = __dp4a(w[i], yq(y, i), p0); p1 = __dp4a(w[i + 4], yq(y, i + 4), p1); }
            float dy, sy; unpack_ds(y, dy, sy);
            acc[c] += d * dy * (s0 * static_cast<float>(p0) + s1 * static_cast<float>(p1));
        }
    }
}

template <int NC> __device__ __forceinline__ void dot_q4_0(const uint8_t* wb, const Q81* xb, int kb, float* acc) {
    const float dw = h2f(ld16(wb));
    int lo[4], hi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int raw = ld32(wb + 2 + 4 * i); lo[i] = raw & 0x0F0F0F0F; hi[i] = (raw >> 4) & 0x0F0F0F0F; }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const Q81& y = xb[static_cast<size_t>(c) * kb];
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s = __dp4a(lo[i], yq(y, i), s); s = __dp4a(hi[i], yq(y, i + 4), s); }
        float dy, sy; unpack_ds(y, dy, sy);
        acc[c] += dw * (dy * static_cast<float>(s) - 8.f * sy);
    }
}

constexpr int ROWS_PER_BLOCK = 4;

template <int TYPE, int NC> __global__ void k_mmvq(const uint8_t* __restrict__ W, int N, int K, const Q81* __restrict__ xq, const float* __restrict__ xf, float* __restrict__ out, int ncols) {
    const int lane = threadIdx.x, row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= N) return;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    const int kb = K / 32;
    if constexpr (TYPE == T_Q8_0) {
        const uint8_t* wr = W + static_cast<size_t>(row) * (K / 32) * 34;
        for (int b = lane; b < kb; b += 32) dot_q8_0<NC>(wr + static_cast<size_t>(b) * 34, xq + b, kb, acc);
    } else if constexpr (TYPE == T_Q4_0) {
        const uint8_t* wr = W + static_cast<size_t>(row) * (K / 32) * 18;
        for (int b = lane; b < kb; b += 32) dot_q4_0<NC>(wr + static_cast<size_t>(b) * 18, xq + b, kb, acc);
    } else if constexpr (TYPE == T_Q4_K) {
        const uint8_t* wr = W + static_cast<size_t>(row) * (K / 256) * 144;
        for (int b = lane; b < K / 256; b += 32) dot_q45_k<NC, false>(wr + static_cast<size_t>(b) * 144, xq + b * 8, kb, acc);
    } else if constexpr (TYPE == T_Q5_K) {
        const uint8_t* wr = W + static_cast<size_t>(row) * (K / 256) * 176;
        for (int b = lane; b < K / 256; b += 32) dot_q45_k<NC, true>(wr + static_cast<size_t>(b) * 176, xq + b * 8, kb, acc);
    } else if constexpr (TYPE == T_Q6_K) {
        const uint8_t* wr = W + static_cast<size_t>(row) * (K / 256) * 210;
        for (int b = lane; b < K / 256; b += 32) dot_q6_k<NC>(wr + static_cast<size_t>(b) * 210, xq + b * 8, kb, acc);
    } else if constexpr (TYPE == T_F32) {
        const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(row) * K;
        for (int i = lane * 2; i < K; i += 64) {
            const float2 w = *reinterpret_cast<const float2*>(wr + i);
#pragma unroll
            for (int c = 0; c < NC; ++c) { const float2 x = *reinterpret_cast<const float2*>(xf + static_cast<size_t>(c) * K + i); acc[c] += w.x * x.x + w.y * x.y; }
        }
    } else if constexpr (TYPE == T_F16) {
        const __half2* wr = reinterpret_cast<const __half2*>(W) + static_cast<size_t>(row) * (K / 2);
        for (int i = lane; i < K / 2; i += 32) {
            const float2 w = __half22float2(wr[i]);
#pragma unroll
            for (int c = 0; c < NC; ++c) { const float2 x = *reinterpret_cast<const float2*>(xf + static_cast<size_t>(c) * K + 2 * i); acc[c] += w.x * x.x + w.y * x.y; }
        }
    } else {   // BF16
        const unsigned* wr = reinterpret_cast<const unsigned*>(W) + static_cast<size_t>(row) * (K / 2);
        for (int i = lane; i < K / 2; i += 32) {
            const unsigned u = wr[i];
            const float w0 = __uint_as_float(u << 16), w1 = __uint_as_float(u & 0xFFFF0000u);
#pragma unroll
            for (int c = 0; c < NC; ++c) { const float2 x = *reinterpret_cast<const float2*>(xf + static_cast<size_t>(c) * K + 2 * i); acc[c] += w0 * x.x + w1 * x.y; }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0 && c < ncols) out[static_cast<size_t>(c) * N + row] = v;
    }
}

template <int TYPE, int NC> void run_mmvq(const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s) {
    dim3 blk(32, ROWS_PER_BLOCK), grid((N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    k_mmvq<TYPE, NC><<<grid, blk, 0, s>>>(static_cast<const uint8_t*>(W), N, K, xq, xf, out, ncols);
}
template <int TYPE> void dispatch_nc(const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s) {
    if (ncols <= 1) run_mmvq<TYPE, 1>(W, N, K, xq, xf, out, ncols, s);
    else if (ncols <= 2) run_mmvq<TYPE, 2>(W, N, K, xq, xf, out, ncols, s);
    else if (ncols <= 4) run_mmvq<TYPE, 4>(W, N, K, xq, xf, out, ncols, s);
    else if (ncols <= 8) run_mmvq<TYPE, 8>(W, N, K, xq, xf, out, ncols, s);
    else run_mmvq<TYPE, 16>(W, N, K, xq, xf, out, ncols, s);
}


// ---- several columns: one warp serves R weight rows, so a block of activations read for a column is used R times (the one-row kernel above re-reads every column's
// activations from L1 for every row, about 17 bytes of them per byte of weight at 16 columns, and that read, not the weights, sets its speed)
// a sub-block of 32 weights as 8 packed ints with its scales (a0, a1, bm: what each type needs) and `combine`, which turns the two partial dots (w[0..3].y[0..3], w[4..7].y[4..7])
// into the sub-block's term, written exactly like the one-row kernels' expressions (so that both kernels give the same bits)
template <int TYPE> struct SubBlock;
template <> struct SubBlock<T_Q8_0> {
    static constexpr int PER = 1, BYTES = 34, ELEMS = 32;
    __device__ static void get(const uint8_t* wb, int, int (&w)[8], float& a0, float& a1, float& bm) {
        a0 = a1 = h2f(ld16(wb)); bm = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = ld32(wb + 2 + 4 * i);
    }
    __device__ static float combine(float a0, float, float, float dy, float, int p0, int p1) { return a0 * dy * static_cast<float>(p0 + p1); }
};
template <> struct SubBlock<T_Q4_0> {
    static constexpr int PER = 1, BYTES = 18, ELEMS = 32;
    __device__ static void get(const uint8_t* wb, int, int (&w)[8], float& a0, float& a1, float& bm) {
        const float dw = h2f(ld16(wb)); a0 = a1 = dw; bm = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int raw = ld32(wb + 2 + 4 * i); w[i] = raw & 0x0F0F0F0F; w[i + 4] = (raw >> 4) & 0x0F0F0F0F; }
    }
    __device__ static float combine(float a0, float, float, float dy, float sy, int p0, int p1) { return a0 * (dy * static_cast<float>(p0 + p1) - 8.f * sy); }
};
template <bool HI5> struct SubBlockK {
    static constexpr int PER = 8, BYTES = HI5 ? 176 : 144, ELEMS = 256;
    __device__ static void get(const uint8_t* wb, int j, int (&w)[8], float& a0, float& a1, float& bm) {
        const float d = h2f(ld16(wb)), dmin = h2f(ld16(wb + 2));
        int sd, sm; k4_sm(j, wb + 4, sd, sm);
        a0 = a1 = d * sd; bm = dmin * sm;
        const uint8_t* qh = wb + 16;
        const uint8_t* qs = wb + (HI5 ? 48 : 16);
        const int base = (j >> 1) * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int raw = *reinterpret_cast<const int*>(qs + base + 4 * i);
            int nib = (raw >> (4 * (j & 1))) & 0x0F0F0F0F;
            if (HI5) nib |= ((*reinterpret_cast<const int*>(qh + 4 * i) >> j) & 0x01010101) << 4;
            w[i] = nib;
        }
    }
    __device__ static float combine(float a0, float, float bm, float dy, float sy, int p0, int p1) { return a0 * dy * static_cast<float>(p0 + p1) - bm * sy; }
};
template <> struct SubBlock<T_Q4_K> : SubBlockK<false> {};
template <> struct SubBlock<T_Q5_K> : SubBlockK<true> {};
template <> struct SubBlock<T_Q6_K> {
    static constexpr int PER = 8, BYTES = 210, ELEMS = 256;
    __device__ static void get(const uint8_t* wb, int j, int (&w)[8], float& a0, float& a1, float& bm) {
        const uint8_t* ql = wb; const uint8_t* qh = wb + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(wb + 192);
        const float d = h2f(ld16(wb + 208));
        const int h = j >> 2, qd = j & 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lo = ld32(ql + 64 * h + 32 * (qd & 1) + 4 * i);
            const int hb = ld32(qh + 32 * h + 4 * i);
            const int v = ((lo >> (4 * (qd >> 1))) & 0x0F0F0F0F) | (((hb >> (2 * qd)) & 0x03030303) << 4);
            w[i] = __vsubss4(v, 0x20202020);
        }
        const int a = 8 * h + 2 * qd;
        a0 = static_cast<float>(sc[a]); a1 = static_cast<float>(sc[a + 1]); bm = d;   // bm carries the block scale
    }
    __device__ static float combine(float a0, float a1, float d, float dy, float, int p0, int p1) { return d * dy * (a0 * static_cast<float>(p0) + a1 * static_cast<float>(p1)); }
};

template <int TYPE, int NC, int R> __global__ void k_mmvq_mr(const uint8_t* __restrict__ W, int N, int K, const Q81* __restrict__ xq, float* __restrict__ out, int ncols) {
    using SB = SubBlock<TYPE>;
    const int lane = threadIdx.x, row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.y) * R;
    if (row0 >= N) return;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    const int kb = K / 32, nb = K / SB::ELEMS;
    const size_t rowbytes = static_cast<size_t>(nb) * SB::BYTES;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = W + static_cast<size_t>(min(row0 + r, N - 1)) * rowbytes;
    for (int b = lane; b < nb; b += 32) {
#pragma unroll
        for (int j = 0; j < SB::PER; ++j) {
            int w[R][8];
            float a0[R], a1[R], bm[R];
#pragma unroll
            for (int r = 0; r < R; ++r) SB::get(wr[r] + static_cast<size_t>(b) * SB::BYTES, j, w[r], a0[r], a1[r], bm[r]);
            const Q81* xb = xq + b * SB::PER + j;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81& y = xb[static_cast<size_t>(c) * kb];
                int yv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) yv[i] = yq(y, i);
                float dy, sy; unpack_ds(y, dy, sy);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int p0 = 0, p1 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) { p0 = __dp4a(w[r][i], yv[i], p0); p1 = __dp4a(w[r][i + 4], yv[i + 4], p1); }
                    acc[r][c] += SB::combine(a0[r], a1[r], bm[r], dy, sy, p0, p1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(acc[r][c]);
            if (lane == 0 && c < ncols && row0 + r < N) out[static_cast<size_t>(c) * N + row0 + r] = v;
        }
}

template <int TYPE, int NC, int R> void run_mmvq_mr(const void* W, int N, int K, const Q81* xq, float* out, int ncols, cudaStream_t s) {
    dim3 blk(32, ROWS_PER_BLOCK), grid((N + ROWS_PER_BLOCK * R - 1) / (ROWS_PER_BLOCK * R));
    k_mmvq_mr<TYPE, NC, R><<<grid, blk, 0, s>>>(static_cast<const uint8_t*>(W), N, K, xq, out, ncols);
}
template <int TYPE, int NC> void run_mr(const void* W, int N, int K, const Q81* xq, float* out, int ncols, cudaStream_t s) {
    if (N >= 4096) run_mmvq_mr<TYPE, NC, 4>(W, N, K, xq, out, ncols, s);
    else if (N >= 1024) run_mmvq_mr<TYPE, NC, 2>(W, N, K, xq, out, ncols, s);
    else run_mmvq_mr<TYPE, NC, 1>(W, N, K, xq, out, ncols, s);
}
static bool g_mmvq_legacy = std::getenv("GEMMA_MMVQ_OLD") != nullptr;
template <int TYPE> bool dispatch_mr(const void* W, int N, int K, const Q81* xq, float* out, int ncols, cudaStream_t s) {
    if (g_mmvq_legacy || ncols <= 4 || !xq) return false;
    if (ncols <= 8) run_mr<TYPE, 8>(W, N, K, xq, out, ncols, s);
    else run_mr<TYPE, 16>(W, N, K, xq, out, ncols, s);
    return true;
}

// ---- norms and elementwise ----
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ add, float* __restrict__ y, int dim, float eps) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i] * r;
        if (w) v *= w[i];
        if (add) v += add[static_cast<size_t>(blockIdx.x) * dim + i];
        y[static_cast<size_t>(blockIdx.x) * dim + i] = v;
    }
}
__device__ __forceinline__ float gelu_t(float x) { return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
__global__ void k_geglu(const float* g, const float* u, float* o, size_t n, bool gelu) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float a = g[i];
        o[i] = (gelu ? gelu_t(a) : a / (1.f + __expf(-a))) * u[i];
    }
}
__global__ void k_add(float* x, const float* y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] += y[i];
}
__global__ void k_scale(float* x, float v, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] *= v;
}
__global__ void k_sigmul(float* x, const float* g, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] *= 1.f / (1.f + __expf(-g[i]));
}
__global__ void k_softcap(float* x, size_t n, float scale, float cap) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float v = x[i] * scale;
        if (cap > 0.f) v = cap * tanhf(v / cap);
        x[i] = v;
    }
}
__global__ void k_plegate(const float* g, const float* pli, float* o, int n, int pd, int stride, int il) {
    const size_t total = static_cast<size_t>(n) * pd;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(i / pd), j = static_cast<int>(i % pd);
        o[i] = gelu_t(g[i]) * pli[static_cast<size_t>(t) * stride + il * pd + j];
    }
}

// ---- per-head norm + rope ----
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float red[32];
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = (threadIdx.x & 31) < (blockDim.x >> 5) ? red[threadIdx.x & 31] : 0.f;
    r = warp_sum(r);
    return r;   // every warp holds the total (warp 0's value broadcast by the xor reduction)
}

// rope on one head held in shared memory `h`, hd elements; mode 1 neox (i, i+hd/2), 2 adjacent (2i, 2i+1)
__device__ __forceinline__ void rope_head(float* h, int hd, float p, const float* freqs, int mode) {
    const int half = hd / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float th = p * freqs[i];
        const float sn = sinf(th), cs = cosf(th);
        const int a = mode == 1 ? i : 2 * i, b = mode == 1 ? i + half : 2 * i + 1;
        const float x0 = h[a], x1 = h[b];
        h[a] = x0 * cs - x1 * sn;
        h[b] = x0 * sn + x1 * cs;
    }
}

__global__ void k_qprep(float* q, int heads, int hd, const float* w, float eps, const int* pos, const float* freqs, int mode) {
    extern __shared__ float sh[];
    const int t = blockIdx.x, hh = blockIdx.y;
    float* qh = q + (static_cast<size_t>(t) * heads + hh) * hd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { sh[i] = qh[i]; ss += sh[i] * sh[i]; }
    const float tot = block_sum(ss);
    const float r = rsqrtf(tot / hd + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) sh[i] = sh[i] * r * (w ? w[i] : 1.f);
    __syncthreads();
    if (mode) rope_head(sh, hd, static_cast<float>(pos[t]), freqs, mode);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qh[i] = sh[i];
}

__global__ void k_kvstore(const float* k, const float* v, int kvh, int hd, const float* kw, bool vnorm, float eps, const int* pos, const float* freqs, int mode, __half* kc, __half* vc, int cap) {
    extern __shared__ float sh[];
    const int t = blockIdx.x, hh = blockIdx.y;
    const float* kp = k + (static_cast<size_t>(t) * kvh + hh) * hd;
    const float* vp = v + (static_cast<size_t>(t) * kvh + hh) * hd;
    const size_t slot = (static_cast<size_t>(hh) * cap + static_cast<size_t>(pos[t]) % cap) * hd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { sh[i] = kp[i]; ss += sh[i] * sh[i]; }
    const float tot = block_sum(ss);
    const float r = rsqrtf(tot / hd + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) sh[i] = sh[i] * r * (kw ? kw[i] : 1.f);
    __syncthreads();
    if (mode) rope_head(sh, hd, static_cast<float>(pos[t]), freqs, mode);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) kc[slot + i] = __float2half(sh[i]);
    // values
    ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += vp[i] * vp[i];
    const float tv = block_sum(ss);
    const float rv = vnorm ? rsqrtf(tv / hd + eps) : 1.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) vc[slot + i] = __float2half(vp[i] * rv);
}

// ---- attention: split-KV online softmax ----
constexpr int ATT_WARPS = 4;

template <int EPL> __global__ void k_att_part(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, float* __restrict__ part, int heads, int kvh, int hd, int cap,
                                              int window, float scale, const int* __restrict__ pos, int nsplit) {
    const int sp = blockIdx.x, hh = blockIdx.y, t = blockIdx.z;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int p = pos[t];
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    const int nk = p - lo + 1;
    const int per = (nk + nsplit - 1) / nsplit;
    const int k0 = lo + sp * per, k1 = min(p + 1, k0 + per);
    const int kvh_i = hh / (heads / kvh);
    const __half* kb = kc + static_cast<size_t>(kvh_i) * cap * hd;
    const __half* vb = vc + static_cast<size_t>(kvh_i) * cap * hd;
    float qv[EPL], acc[EPL];
    const float* qp = q + (static_cast<size_t>(t) * heads + hh) * hd + lane * EPL;
#pragma unroll
    for (int e = 0; e < EPL; ++e) { qv[e] = qp[e] * scale; acc[e] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int j = k0 + warp; j < k1; j += ATT_WARPS) {
        const size_t off = static_cast<size_t>(j % cap) * hd + lane * EPL;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; e += 2) {
            const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(kb + off + e));
            s += qv[e] * kk.x + qv[e + 1] * kk.y;
        }
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float a = __expf(m - mn), pe = __expf(s - mn);
        l = l * a + pe;
#pragma unroll
        for (int e = 0; e < EPL; e += 2) {
            const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(vb + off + e));
            acc[e] = acc[e] * a + pe * vv.x;
            acc[e + 1] = acc[e + 1] * a + pe * vv.y;
        }
        m = mn;
    }
    __shared__ float sm[ATT_WARPS], sl[ATT_WARPS];
    extern __shared__ float sacc[];   // [warps][hd]
#pragma unroll
    for (int e = 0; e < EPL; ++e) sacc[warp * hd + lane * EPL + e] = acc[e];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) M = fmaxf(M, sm[w]);
    float* o = part + (((static_cast<size_t>(t) * heads + hh) * nsplit) + sp) * (hd + 2);
    const int tid = warp * 32 + lane;
    for (int d = tid; d < hd; d += ATT_WARPS * 32) {
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w) a += (sm[w] == -INFINITY ? 0.f : __expf(sm[w] - M)) * sacc[w * hd + d];
        o[2 + d] = a;
    }
    if (tid == 0) {
        float L = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w) L += (sm[w] == -INFINITY ? 0.f : __expf(sm[w] - M)) * sl[w];
        o[0] = M; o[1] = L;
    }
}

__global__ void k_att_comb(const float* __restrict__ part, float* __restrict__ out, int heads, int hd, int nsplit) {
    const int hh = blockIdx.x, t = blockIdx.y;
    const float* base = part + ((static_cast<size_t>(t) * heads + hh) * nsplit) * (hd + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, base[s * (hd + 2)]);
    float L = 0.f;
    for (int s = 0; s < nsplit; ++s) { const float m = base[s * (hd + 2)]; if (m != -INFINITY) L += __expf(m - M) * base[s * (hd + 2) + 1]; }
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < nsplit; ++s) { const float m = base[s * (hd + 2)]; if (m != -INFINITY) a += __expf(m - M) * base[s * (hd + 2) + 2 + d]; }
        out[(static_cast<size_t>(t) * heads + hh) * hd + d] = L > 0.f ? a / L : 0.f;
    }
}

}  // namespace

void launch_quant(const float* x, Q81* y, int K, int n, cudaStream_t s) { k_quant<<<dim3(K / 32, n), 32, 0, s>>>(x, y, K, n); }

static void mmvq_kernels(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s);

// a quantized weight needs the Q8_1 activations: made here, in a scratch kept per stream, when the caller skipped them (it expected the tensor-core path)
static const Q81* ensure_q81(int type, const Q81* xq, const float* xf, int K, int ncols, cudaStream_t s) {
    if (xq || !xf || type == T_F32 || type == T_F16 || type == T_BF16) return xq;
    static std::map<cudaStream_t, std::pair<Q81*, size_t>> scratch;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    auto& e = scratch[s];
    const size_t need = static_cast<size_t>(ncols) * (K / 32);
    if (e.second < need) {
        if (e.first) cudaFree(e.first);
        e.first = nullptr; e.second = 0;
        if (cudaMalloc(&e.first, need * sizeof(Q81)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        e.second = need;
    }
    launch_quant(xf, e.first, K, ncols, s);
    return e.first;
}

void launch_mmvq_lora(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s, const float* la, const float* lb, int r, float ls, float* lt) {
    const LoraRef ref{la, lb, r, ls};
    if (launch_gemm(type, W, N, K, xf, out, ncols, s, la ? &ref : nullptr)) return;
    if (la && launch_gemm(type, W, N, K, xf, out, ncols, s, nullptr)) { launch_lora(la, lb, r, ls, xf, lt, out, ncols, K, N, s); return; }   // an adapter too big to merge
    mmvq_kernels(type, W, N, K, ensure_q81(type, xq, xf, K, ncols, s), xf, out, ncols, s);
    if (la) launch_lora(la, lb, r, ls, xf, lt, out, ncols, K, N, s);
}

void launch_mmvq(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s) {
    if (launch_gemm(type, W, N, K, xf, out, ncols, s)) {
        static const bool check = std::getenv("GEMMA_GEMM_CHECK") != nullptr;
        static int shown = 0;
        if (check && shown < 4000) {   // debugging: the same product through the quantized kernels, relative difference
            float* ref = nullptr;
            const size_t cnt = static_cast<size_t>(ncols) * N;
            if (cudaMalloc(&ref, cnt * 4) == cudaSuccess) {
                // the quantized kernels want the Q8_1 activations; make them here when the caller has none
                Q81* q = nullptr;
                if (!xq && cudaMalloc(&q, static_cast<size_t>(ncols) * (K / 32) * sizeof(Q81)) == cudaSuccess) { launch_quant(xf, q, K, ncols, s); xq = q; }
                mmvq_kernels(type, W, N, K, xq, xf, ref, ncols, s);
                std::vector<float> a(cnt), b(cnt);
                cudaStreamSynchronize(s);
                cudaMemcpy(a.data(), out, cnt * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), ref, cnt * 4, cudaMemcpyDeviceToHost);
                double d = 0, r = 0;
                for (size_t i = 0; i < cnt; ++i) { d += (a[i] - b[i]) * double(a[i] - b[i]); r += double(b[i]) * b[i]; }
                fprintf(stderr, "gemm-check type=%d N=%d K=%d cols=%d rel_diff=%.3e\n", type, N, K, ncols, std::sqrt(d / std::max(r, 1e-30)));
                ++shown;
                cudaFree(ref);
                if (q) cudaFree(q);
            }
        }
        return;
    }
    mmvq_kernels(type, W, N, K, ensure_q81(type, xq, xf, K, ncols, s), xf, out, ncols, s);
}

static void mmvq_kernels(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s) {
    for (int c0 = 0; c0 < ncols; c0 += MAX_COLS) {
        const int nc = ncols - c0 < MAX_COLS ? ncols - c0 : MAX_COLS;
        const Q81* q = xq ? xq + static_cast<size_t>(c0) * (K / 32) : nullptr;
        const float* f = xf ? xf + static_cast<size_t>(c0) * K : nullptr;
        float* o = out + static_cast<size_t>(c0) * N;
        switch (type) {
            case T_Q8_0: if (!dispatch_mr<T_Q8_0>(W, N, K, q, o, nc, s)) dispatch_nc<T_Q8_0>(W, N, K, q, f, o, nc, s); break;
            case T_Q4_0: if (!dispatch_mr<T_Q4_0>(W, N, K, q, o, nc, s)) dispatch_nc<T_Q4_0>(W, N, K, q, f, o, nc, s); break;
            case T_Q4_K: if (!dispatch_mr<T_Q4_K>(W, N, K, q, o, nc, s)) dispatch_nc<T_Q4_K>(W, N, K, q, f, o, nc, s); break;
            case T_Q5_K: if (!dispatch_mr<T_Q5_K>(W, N, K, q, o, nc, s)) dispatch_nc<T_Q5_K>(W, N, K, q, f, o, nc, s); break;
            case T_Q6_K: if (!dispatch_mr<T_Q6_K>(W, N, K, q, o, nc, s)) dispatch_nc<T_Q6_K>(W, N, K, q, f, o, nc, s); break;
            case T_F32: dispatch_nc<T_F32>(W, N, K, q, f, o, nc, s); break;
            case T_F16: dispatch_nc<T_F16>(W, N, K, q, f, o, nc, s); break;
            case T_BF16: dispatch_nc<T_BF16>(W, N, K, q, f, o, nc, s); break;
            default: fprintf(stderr, "strata-gemma: unsupported weight type %d\n", type);
        }
    }
}

void launch_rms(const float* x, const float* w, const float* add, float* y, int rows, int dim, float eps, cudaStream_t s) {
    int th = dim >= 1024 ? 256 : dim >= 256 ? 128 : 64;
    if (th > dim) th = ((dim + 31) / 32) * 32;
    k_rms<<<rows, th, 0, s>>>(x, w, add, y, dim, eps);
}
static int blocks_for(size_t n) { size_t b = (n + 255) / 256; return static_cast<int>(b > 4096 ? 4096 : b); }
// ---- loop: low-rank adapters and the gate of a repeated layer
__global__ void k_lora_down(const float* A, const float* x, float* t, int K, int r) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * K;
    const float* ar = A + static_cast<size_t>(blockIdx.y) * K;
    float acc = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc += xr[k] * ar[k];
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.f;
        for (int i = 0; i < (blockDim.x + 31) / 32; ++i) v += red[i];
        t[static_cast<size_t>(blockIdx.x) * r + blockIdx.y] = v;
    }
}
__global__ void k_lora_up(const float* B, const float* t, float* y, int N, int r, float scale) {
    __shared__ float ts[64];
    const float* tr = t + static_cast<size_t>(blockIdx.x) * r;
    if (threadIdx.x < r) ts[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int o = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= N) return;
    const float* br = B + static_cast<size_t>(o) * r;
    float acc = 0.f;
    for (int j = 0; j < r; ++j) acc += br[j] * ts[j];
    y[static_cast<size_t>(blockIdx.x) * N + o] += scale * acc;
}
__global__ void k_gate_mix(float* x, const float* xin, const float* g, size_t n, int E) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] = xin[i] + g[i % E] * (x[i] - xin[i]);
}
void launch_lora(const float* A, const float* B, int r, float scale, const float* x, float* t, float* y, int n, int K, int N, cudaStream_t s) {
    if (launch_lora_gemm(A, B, r, scale, x, t, y, n, K, N, s)) return;
    k_lora_down<<<dim3(n, r), 128, 0, s>>>(A, x, t, K, r);
    k_lora_up<<<dim3(n, (N + 127) / 128), 128, 0, s>>>(B, t, y, N, r, scale);
}
void launch_gate_mix(float* x, const float* xin, const float* g, int n, int E, cudaStream_t s) {
    const size_t cnt = static_cast<size_t>(n) * E;
    k_gate_mix<<<static_cast<int>(std::min<size_t>((cnt + 255) / 256, 4096)), 256, 0, s>>>(x, xin, g, cnt, E);
}

void launch_geglu(const float* g, const float* u, float* out, size_t n, bool gelu, cudaStream_t s) { k_geglu<<<blocks_for(n), 256, 0, s>>>(g, u, out, n, gelu); }
void launch_add(float* x, const float* y, size_t n, cudaStream_t s) { k_add<<<blocks_for(n), 256, 0, s>>>(x, y, n); }
void launch_scale(float* x, float v, size_t n, cudaStream_t s) { k_scale<<<blocks_for(n), 256, 0, s>>>(x, v, n); }
void launch_sigmoid_mul(float* x, const float* g, size_t n, cudaStream_t s) { k_sigmul<<<blocks_for(n), 256, 0, s>>>(x, g, n); }
void launch_softcap(float* x, size_t n, float scale, float cap, cudaStream_t s) { k_softcap<<<blocks_for(n), 256, 0, s>>>(x, n, scale, cap); }
void launch_ple_gate(const float* g, const float* pli, float* out, int n, int pd, int stride, int il, cudaStream_t s) {
    k_plegate<<<blocks_for(static_cast<size_t>(n) * pd), 256, 0, s>>>(g, pli, out, n, pd, stride, il);
}

void launch_qprep(float* q, int n, int heads, int hd, const float* w, float eps, const int* pos, const float* freqs, int rope_mode, cudaStream_t s) {
    k_qprep<<<dim3(n, heads), 128, hd * sizeof(float), s>>>(q, heads, hd, w, eps, pos, freqs, rope_mode);
}
void launch_kvstore(const float* k, const float* v, int n, int kvh, int hd, const float* kw, bool vnorm, float eps, const int* pos, const float* freqs, int rope_mode, __half* kc, __half* vc, int cap,
                    cudaStream_t s) {
    k_kvstore<<<dim3(n, kvh), 128, hd * sizeof(float), s>>>(k, v, kvh, hd, kw, vnorm, eps, pos, freqs, rope_mode, kc, vc, cap);
}

void launch_attention(const float* q, const __half* kc, const __half* vc, float* out, float* part, int n, int heads, int kvh, int hd, int cap, int window, float scale, const int* pos, int nsplit,
                      cudaStream_t s) {
    dim3 grid(nsplit, heads, n), blk(32, ATT_WARPS);
    const size_t sm = static_cast<size_t>(ATT_WARPS) * hd * sizeof(float);
    const __half* k = kc;
    const __half* v = vc;
    if (hd == 128) k_att_part<4><<<grid, blk, sm, s>>>(q, k, v, part, heads, kvh, hd, cap, window, scale, pos, nsplit);
    else if (hd == 256) k_att_part<8><<<grid, blk, sm, s>>>(q, k, v, part, heads, kvh, hd, cap, window, scale, pos, nsplit);
    else if (hd == 512) k_att_part<16><<<grid, blk, sm, s>>>(q, k, v, part, heads, kvh, hd, cap, window, scale, pos, nsplit);
    else if (hd == 64) k_att_part<2><<<grid, blk, sm, s>>>(q, k, v, part, heads, kvh, hd, cap, window, scale, pos, nsplit);
    else { fprintf(stderr, "strata-gemma: unsupported head size %d\n", hd); return; }
    k_att_comb<<<dim3(heads, n), 128, 0, s>>>(part, out, heads, hd, nsplit);
}

}  // namespace strata::gemma
