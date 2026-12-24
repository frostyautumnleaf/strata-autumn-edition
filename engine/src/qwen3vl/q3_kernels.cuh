// q3_kernels.cuh - the kernels of strata-qwen3vl.
//
// Weights stay int8 (one scale a row); activations and sums are f32.  A weight tile is 128 rows x K columns, laid out so that one warp load (512 bytes) is four
// columns of the whole tile: lane l holds rows 4l .. 4l+3, 16 bytes = 4 columns x 4 rows, column first.  Every lane then multiplies the same four activations, so a
// product needs no reduction over lanes, and a row's sum always runs in the same order: the bits of a row do not depend on how many tokens are read together (T).
#pragma once

#include "q3_model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::qwen3vl {

constexpr int GEMV_WARPS = 16;      // column ranges of a tile, one a warp (fixed: it is part of the order of summation)
constexpr int SEG = 256;            // positions of one attention segment (fixed for the same reason)
constexpr int MAX_T = 8;            // tokens of one decode window

__device__ __forceinline__ float i8f(uint32_t w, int i) { return (float) (int8_t) (w >> (8 * i)); }

// y[t][row] = scale[row] * sum_k W[row][k] x[t][k], written to `out` and, when it is not null, to `out2` (page-locked host memory the other cards read)
template <int T>
__global__ void gemv_k(const uint4* __restrict__ W, const float* __restrict__ scale, const float4* __restrict__ X, int K, int ldx, float* __restrict__ out, int ldo,
                       float* __restrict__ out2, int ld2) {
    constexpr int R = T > 4 ? 4 : T;      // rows of the window reduced at a time (the shared memory of a block)
    __shared__ float part[GEMV_WARPS][R * 128];
    const int tile = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int G = K >> 2, g0 = (int) ((long long) G * w / GEMV_WARPS), g1 = (int) ((long long) G * (w + 1) / GEMV_WARPS);
    const uint4* p = W + (size_t) tile * (size_t) G * 32 + lane;
    const int l4 = ldx >> 2;
    float a[T][4];
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < 4; ++r) a[t][r] = 0.f;
    for (int g = g0; g < g1; ++g) {
        const uint4 v = p[(size_t) g * 32];
        float c[4][4];
        for (int r = 0; r < 4; ++r) {
            c[0][r] = i8f(v.x, r);
            c[1][r] = i8f(v.y, r);
            c[2][r] = i8f(v.z, r);
            c[3][r] = i8f(v.w, r);
        }
        for (int t = 0; t < T; ++t) {
            const float4 x = X[t * l4 + g];
            for (int r = 0; r < 4; ++r) {
                a[t][r] = fmaf(c[0][r], x.x, a[t][r]);
                a[t][r] = fmaf(c[1][r], x.y, a[t][r]);
                a[t][r] = fmaf(c[2][r], x.z, a[t][r]);
                a[t][r] = fmaf(c[3][r], x.w, a[t][r]);
            }
        }
    }
    for (int t0 = 0; t0 < T; t0 += R) {
        for (int t = 0; t < R; ++t)
            for (int r = 0; r < 4; ++r) part[w][t * 128 + lane * 4 + r] = a[t0 + t][r];
        __syncthreads();
        for (int i = threadIdx.x; i < R * 128; i += blockDim.x) {
            float s = part[0][i];
            for (int j = 1; j < GEMV_WARPS; ++j) s += part[j][i];
            const int row = tile * 128 + (i & 127), t = t0 + (i >> 7);
            s *= scale[row];
            out[(size_t) t * ldo + row] = s;
            if (out2) out2[(size_t) t * ld2 + row] = s;
        }
        __syncthreads();
    }
}

// row-major int8 [rows][K] (rows = 128 x tiles) -> tiles
__global__ void tile_k(const uint32_t* __restrict__ src, uint4* __restrict__ W, int K) {
    const int tile = blockIdx.x, G = K >> 2;
    for (int i = threadIdx.x; i < G * 32; i += blockDim.x) {
        const int g = i >> 5, l = i & 31;
        const uint32_t* s = src + ((size_t) tile * 128 + l * 4) * G + g;
        const uint32_t r0 = s[0], r1 = s[G], r2 = s[2 * G], r3 = s[3 * G];
        uint32_t c[4];
        for (int k = 0; k < 4; ++k)
            c[k] = ((r0 >> (8 * k)) & 255u) | (((r1 >> (8 * k)) & 255u) << 8) | (((r2 >> (8 * k)) & 255u) << 16) | (((r3 >> (8 * k)) & 255u) << 24);
        W[(size_t) tile * G * 32 + i] = make_uint4(c[0], c[1], c[2], c[3]);
    }
}

// tiles -> row-major f16 [rows][K], for the prompt's matrix products
struct __align__(8) half4_t { __half h[4]; };
__global__ void expand_k(const uint4* __restrict__ W, half4_t* __restrict__ dst, int K) {
    const int tile = blockIdx.x, G = K >> 2;
    for (int i = threadIdx.x; i < G * 32; i += blockDim.x) {
        const int g = i >> 5, l = i & 31;
        const uint4 v = W[(size_t) tile * G * 32 + i];
        for (int r = 0; r < 4; ++r) {
            half4_t o;
            o.h[0] = __float2half(i8f(v.x, r));
            o.h[1] = __float2half(i8f(v.y, r));
            o.h[2] = __float2half(i8f(v.z, r));
            o.h[3] = __float2half(i8f(v.w, r));
            dst[((size_t) tile * 128 + l * 4 + r) * G + g] = o;
        }
    }
}

// the regular Hadamard transform (normalized) of `groups` runs of 256 in shared memory: four levels of h4, each y_i = (sum - 2 x_{3-i}) / 2
__device__ __forceinline__ void rot256(float* s, int groups) {
    __syncthreads();
    for (int st = 1; st < ROT; st *= 4) {
        for (int j = threadIdx.x; j < groups * 64; j += blockDim.x) {
            const int b = (j / st) * st * 4 + (j % st);
            const float x0 = s[b], x1 = s[b + st], x2 = s[b + 2 * st], x3 = s[b + 3 * st];
            const float h = 0.5f * (x0 + x1 + x2 + x3);
            s[b] = h - x3;
            s[b + st] = h - x2;
            s[b + 2 * st] = h - x1;
            s[b + 3 * st] = h - x0;
        }
        __syncthreads();
    }
}

// the cards' shares of a layer's sum, in the order of the cards on every card, so that all hold the same residual
struct Parts {
    const float* p[MAX_CARDS];
    int n;                          // 0: nothing to add
    int own;                        // which one is this card's, always float
    bool half;                      // the others' are f16 in units of SHARE_UNIT (the prompt's: they are large, and the way over the host is slow)
};
constexpr float SHARE_UNIT = 16.f;      // f16 then holds sums up to a million, and steps of a millionth near zero

// R[t] += sum of the shares; X[t] = rotate(rmsnorm(R[t]) * w).  One block a row.
__global__ void norm_k(float* __restrict__ R, Parts parts, const float* __restrict__ w, float* __restrict__ X, int N, float eps, bool rot) {
    __shared__ float s[8192];
    __shared__ float red[32];
    const int t = blockIdx.x;
    float4* r4 = reinterpret_cast<float4*>(R + (size_t) t * N);
    float ss = 0.f;
    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) {
        float4 r = r4[i];
        if (parts.n > 0) {
            auto part = [&](int c) {
                if (!parts.half || c == parts.own) return reinterpret_cast<const float4*>(parts.p[c] + (size_t) t * N)[i];
                const half4_t h = reinterpret_cast<const half4_t*>(reinterpret_cast<const __half*>(parts.p[c]) + (size_t) t * N)[i];
                return make_float4(__half2float(h.h[0]) * SHARE_UNIT, __half2float(h.h[1]) * SHARE_UNIT, __half2float(h.h[2]) * SHARE_UNIT, __half2float(h.h[3]) * SHARE_UNIT);
            };
            const float4 a = part(0);
            float sx = a.x, sy = a.y, sz = a.z, sw = a.w;
            for (int c = 1; c < parts.n; ++c) {
                const float4 b = part(c);
                sx += b.x; sy += b.y; sz += b.z; sw += b.w;
            }
            r.x += sx; r.y += sy; r.z += sz; r.w += sw;
            r4[i] = r;
        }
        s[i * 4] = r.x; s[i * 4 + 1] = r.y; s[i * 4 + 2] = r.z; s[i * 4 + 3] = r.w;
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) tot += red[i];
    const float f = rsqrtf(tot / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) s[i] = s[i] * f * w[i];
    if (rot) rot256(s, N / ROT);
    else __syncthreads();
    float4* x4 = reinterpret_cast<float4*>(X + (size_t) t * N);
    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) x4[i] = make_float4(s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]);
}

// X[t] = rotate(silu(gate) * up), gate = Y[t][0..F), up = Y[t][F..2F).  Blocks of 2048 values.  `scale` (with S): Y still lacks its factors scale[row] * S[t].
constexpr int SW = 2048;
__global__ void swiglu_k(const float* __restrict__ Y, float* __restrict__ X, int F, bool rot, const float* __restrict__ scale, const float* __restrict__ S) {
    __shared__ float s[SW];
    const int t = blockIdx.y, lo = blockIdx.x * SW, n = min(SW, F - lo);
    const float4* g = reinterpret_cast<const float4*>(Y + (size_t) t * 2 * F + lo);
    const float4* u = reinterpret_cast<const float4*>(Y + (size_t) t * 2 * F + F + lo);
    auto act = [](float a, float b) { return a / (1.f + expf(-a)) * b; };
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
        float4 a = g[i], b = u[i];
        if (scale) {
            const float4 p = reinterpret_cast<const float4*>(scale + lo)[i], q = reinterpret_cast<const float4*>(scale + F + lo)[i];
            const float f = S[t];
            a = make_float4(a.x * p.x * f, a.y * p.y * f, a.z * p.z * f, a.w * p.w * f);
            b = make_float4(b.x * q.x * f, b.y * q.y * f, b.z * q.z * f, b.w * q.w * f);
        }
        s[i * 4] = act(a.x, b.x);
        s[i * 4 + 1] = act(a.y, b.y);
        s[i * 4 + 2] = act(a.z, b.z);
        s[i * 4 + 3] = act(a.w, b.w);
    }
    if (rot) rot256(s, n / ROT);
    else __syncthreads();
    float4* x = reinterpret_cast<float4*>(X + (size_t) t * F + lo);
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) x[i] = make_float4(s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]);
}

template <class Q> __device__ __forceinline__ Q to_q(float x);
template <> __device__ __forceinline__ float to_q<float>(float x) { return x; }
template <> __device__ __forceinline__ __half to_q<__half>(float x) { return __float2half(x); }

// Y[t] = the card's q rows [H*8][128], k rows [H][128], v rows [H][128].  q and k: rmsnorm of the head, its weights, rope; q goes to Q[h][t][8][128], k and v to the
// cache K[h][pos][128], V[h][pos][128] in f16.  `scale` (with S): as in swiglu_k.  One block of 128 threads for each (head group, token) and part (0-7: a q head, 8: k and v).
template <class Q>
__global__ void qkv_k(const float* __restrict__ Y, int H, int ldq, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ rc,
                      const float* __restrict__ rs, float eps, Q* __restrict__ out, __half* __restrict__ Kc, __half* __restrict__ Vc, int cap, int pos0,
                      const float* __restrict__ scale, const float* __restrict__ S) {
    __shared__ float s[HEAD_DIM];
    const int part = blockIdx.x % 9, h = blockIdx.x / 9, t = blockIdx.y, i = threadIdx.x;
    const float* y = Y + (size_t) t * H * 10 * HEAD_DIM;
    auto at_row = [&](int r) { return scale ? y[r] * scale[r] * S[t] : y[r]; };
    const float x = at_row(part < 8 ? (h * 8 + part) * HEAD_DIM + i : (H * 8 + h) * HEAD_DIM + i);
    float ss = x * x;
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((i & 31) == 0) s[i >> 5] = ss;
    __syncthreads();
    const float f = rsqrtf((s[0] + s[1] + s[2] + s[3]) / (float) HEAD_DIM + eps);
    __syncthreads();
    s[i] = x * f * (part < 8 ? qn[i] : kn[i]);
    __syncthreads();
    const int j = i & 63;
    const float c = rc[t * 64 + j], n = rs[t * 64 + j];
    const float r = i < 64 ? s[i] * c - s[i + 64] * n : s[i] * c + s[i - 64] * n;
    if (part < 8) {
        out[(((size_t) h * ldq + t) * 8 + part) * HEAD_DIM + i] = to_q<Q>(r);
    } else {
        const size_t at = ((size_t) h * cap + pos0 + t) * HEAD_DIM + i;
        Kc[at] = __float2half(r);
        Vc[at] = __float2half(at_row((H * 9 + h) * HEAD_DIM + i));
    }
}

// one segment of 256 positions of one key/value head for the window's tokens: softmax over the segment alone, P[h][seg][t][8][128] = its weighted sum of the values,
// M[h][seg][t][8] = {largest score, sum of exp(score - largest)}.  256 threads.
__global__ void attn_k(const float* __restrict__ Q, int ldq, const __half* __restrict__ Kc, const __half* __restrict__ Vc, int cap, int pos0, int T, int nseg,
                       float* __restrict__ P, float2* __restrict__ M) {
    __shared__ float q[8][HEAD_DIM];
    __shared__ float s[8][SEG];
    const int h = blockIdx.x / nseg, seg = blockIdx.x % nseg, id = threadIdx.x, w = id >> 5, lane = id & 31;
    const half4_t* k = reinterpret_cast<const half4_t*>(Kc + ((size_t) h * cap + seg * SEG) * HEAD_DIM);
    const half4_t* v = reinterpret_cast<const half4_t*>(Vc + ((size_t) h * cap + seg * SEG) * HEAD_DIM);
    for (int t = 0; t < T; ++t) {
        const int n = min(SEG, pos0 + t + 1 - seg * SEG);     // positions of the segment this token sees
        const size_t at = ((size_t) h * nseg + seg) * T + t;
        if (n <= 0) {
            if (id < 8) M[at * 8 + id] = make_float2(-1e30f, 0.f);
            for (int i = id; i < 8 * HEAD_DIM; i += blockDim.x) P[at * 8 * HEAD_DIM + i] = 0.f;
            continue;
        }
        __syncthreads();
        for (int i = id; i < 8 * HEAD_DIM; i += blockDim.x) q[i / HEAD_DIM][i % HEAD_DIM] = Q[((size_t) h * ldq + t) * 8 * HEAD_DIM + i];
        __syncthreads();
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (id < n) {
            for (int c = 0; c < HEAD_DIM / 4; ++c) {
                const half4_t x = k[id * (HEAD_DIM / 4) + c];
                const float x0 = __half2float(x.h[0]), x1 = __half2float(x.h[1]), x2 = __half2float(x.h[2]), x3 = __half2float(x.h[3]);
                for (int r = 0; r < 8; ++r) {
                    const float4 y = *reinterpret_cast<const float4*>(&q[r][c * 4]);
                    a[r] = fmaf(x3, y.w, fmaf(x2, y.z, fmaf(x1, y.y, fmaf(x0, y.x, a[r]))));
                }
            }
        }
        for (int r = 0; r < 8; ++r) s[r][id] = id < n ? a[r] * 0.08838834764831845f : -1e30f;     // 1 / sqrt(128)
        __syncthreads();
        float e[SEG / 32], m = -1e30f, z = 0.f;       // warp w: query head w, 8 scores a lane
        for (int i = 0; i < SEG / 32; ++i) {
            e[i] = s[w][lane + i * 32];
            m = fmaxf(m, e[i]);
        }
        for (int j = 16; j > 0; j >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, j));
        for (int i = 0; i < SEG / 32; ++i) {
            const float x = lane + i * 32 < n ? expf(e[i] - m) : 0.f;
            s[w][lane + i * 32] = x;
            z += x;
        }
        for (int j = 16; j > 0; j >>= 1) z += __shfl_xor_sync(0xffffffffu, z, j);
        if (lane == 0) M[at * 8 + w] = make_float2(m, z);
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < n; ++p) {
            const half4_t x = v[p * (HEAD_DIM / 4) + lane];
            const float y = s[w][p];
            o.x = fmaf(__half2float(x.h[0]), y, o.x);
            o.y = fmaf(__half2float(x.h[1]), y, o.y);
            o.z = fmaf(__half2float(x.h[2]), y, o.z);
            o.w = fmaf(__half2float(x.h[3]), y, o.w);
        }
        *reinterpret_cast<float4*>(P + (at * 8 + w) * HEAD_DIM + lane * 4) = o;
        __syncthreads();
    }
}

// joins the segments and rotates: X[t][h*1024 ..] for the output projection.  256 threads: warp = query head, 4 values a lane.
__global__ void join_k(const float* __restrict__ P, const float2* __restrict__ M, int H, int T, int nseg, float* __restrict__ X, bool rot) {
    __shared__ float s[8 * HEAD_DIM];
    const int h = blockIdx.x, t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float m = -1e30f, z = 0.f;
    for (int g = 0; g < nseg; ++g) m = fmaxf(m, M[(((size_t) h * nseg + g) * T + t) * 8 + w].x);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int g = 0; g < nseg; ++g) {
        const size_t at = (((size_t) h * nseg + g) * T + t) * 8 + w;
        const float2 a = M[at];
        if (a.y == 0.f) continue;
        const float f = expf(a.x - m);
        const float4 x = *reinterpret_cast<const float4*>(P + at * HEAD_DIM + lane * 4);
        z += f * a.y;
        o.x += f * x.x; o.y += f * x.y; o.z += f * x.z; o.w += f * x.w;
    }
    const float f = 1.f / z;
    float* d = s + w * HEAD_DIM + lane * 4;
    d[0] = o.x * f; d[1] = o.y * f; d[2] = o.z * f; d[3] = o.w * f;
    if (rot) rot256(s, 4);
    else __syncthreads();
    *reinterpret_cast<float4*>(X + ((size_t) t * H + h) * 8 * HEAD_DIM + threadIdx.x * 4) = *reinterpret_cast<float4*>(s + threadIdx.x * 4);
}

// ---- the prompt path (whole chunks through cuBLAS) ----

// X[t][K] f32 -> f16 with the row's largest value at 256, S[t] = what to multiply back
__global__ void half_k(const float* __restrict__ X, __half* __restrict__ H, float* __restrict__ S, int K) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* x = X + (size_t) t * K;
    float m = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(x[i]));
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) m = fmaxf(m, red[i]);
    const float f = m > 0.f ? 256.f / m : 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) H[(size_t) t * K + i] = __float2half(x[i] * f);
    if (threadIdx.x == 0) S[t] = m / 256.f;
}

// Y[t][row] *= scale[row] * S[t].  With `host` the share also goes there in f16, and Y keeps the rounded value, so that every card adds up the same numbers
__global__ void scale_k(float* __restrict__ Y, const float* __restrict__ scale, const float* __restrict__ S, int rows, __half* __restrict__ host) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < min(rows, (int) (blockIdx.x + 1) * 1024); i += blockDim.x) {
        float y = Y[(size_t) t * rows + i] * scale[i] * S[t];
        if (host) {
            const __half h = __float2half(fminf(fmaxf(y / SHARE_UNIT, -65504.f), 65504.f));
            host[(size_t) t * rows + i] = h;
            y = __half2float(h) * SHARE_UNIT;
        }
        Y[(size_t) t * rows + i] = y;
    }
}

// scores of one query over all positions -> f16 probabilities; row r of the chunk belongs to token t0 + r / 8 at position pos0 + t0 + r / 8
__global__ void softmax_k(const float* __restrict__ S, __half* __restrict__ P, int L, int pos) {
    __shared__ float red[32];
    const int r = blockIdx.x, n = min(L, pos + r / 8 + 1);
    const float* s = S + (size_t) r * L;
    __half* p = P + (size_t) r * L;
    float m = -1e30f, z = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, s[i]);
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = -1e30f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) z += expf(s[i] - m);
    for (int k = 16; k > 0; k >>= 1) z += __shfl_xor_sync(0xffffffffu, z, k);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = z;
    __syncthreads();
    z = 0.f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) z += red[i];
    z = 1.f / z;
    for (int i = threadIdx.x; i < L; i += blockDim.x) p[i] = __float2half(i < n ? expf(s[i] - m) * z : 0.f);
}

// O[h][t][8][128] -> X[t][h*1024 ..], rotated
__global__ void gather_k(const float* __restrict__ O, int H, int ldq, float* __restrict__ X, bool rot) {
    __shared__ float s[8 * HEAD_DIM];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    *reinterpret_cast<float4*>(s + i * 4) = *reinterpret_cast<const float4*>(O + ((size_t) h * ldq + t) * 8 * HEAD_DIM + i * 4);
    if (rot) rot256(s, 4);
    else __syncthreads();
    *reinterpret_cast<float4*>(X + ((size_t) t * H + h) * 8 * HEAD_DIM + i * 4) = *reinterpret_cast<float4*>(s + i * 4);
}

// R[row[i]] += D[i]: the vision tower's features of a layer, at the picture's tokens
__global__ void add_rows_k(float* __restrict__ R, const float* __restrict__ D, const int* __restrict__ row, int N) {
    const int b = blockIdx.x;
    float* r = R + (size_t) row[b] * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) r[i] += D[(size_t) b * N + i];
}

}  // namespace strata::qwen3vl
