#include "gemma_vision.hpp"

#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"
#include "gemma_gemm.hpp"
#include <cublas_v2.h>

#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <map>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#include "../../third_party/stb/stb_image.h"

namespace strata::gemma {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x; return false; } } while (0)

namespace {

__global__ void k_clamp(float* x, size_t n, float lo, float hi) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] = fminf(fmaxf(x[i], lo), hi);
}
// 2-D rope of the tower: dims [0, hd/2) turn with the column, [hd/2, hd) with the row; inside each half the pair is (i, i + hd/4)
__global__ void k_vrope(float* x, int heads, int hd, const int* px, const int* py, const float* freqs) {
    const int t = blockIdx.x, h = blockIdx.y;
    float* v = x + (static_cast<size_t>(t) * heads + h) * hd;
    const int half = hd / 2, quarter = hd / 4;
    for (int i = threadIdx.x; i < quarter; i += blockDim.x) {
        for (int hf = 0; hf < 2; ++hf) {
            const float th = static_cast<float>(hf == 0 ? px[t] : py[t]) * freqs[i];
            const float sn = sinf(th), cs = cosf(th);
            float* b = v + hf * half;
            const float a0 = b[i], a1 = b[i + quarter];
            b[i] = a0 * cs - a1 * sn;
            b[i + quarter] = a0 * sn + a1 * cs;
        }
    }
}
// k, v [N][heads][hd] f32 -> half caches [heads][N][hd]
__global__ void k_tocache(const float* k, const float* v, int N, int heads, int hd, __half* kc, __half* vc) {
    const size_t total = static_cast<size_t>(N) * heads * hd;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int d = static_cast<int>(i % hd);
        const int h = static_cast<int>((i / hd) % heads);
        const int t = static_cast<int>(i / (static_cast<size_t>(hd) * heads));
        const size_t o = (static_cast<size_t>(h) * N + t) * hd + d;
        kc[o] = __float2half(k[i]);
        vc[o] = __float2half(v[i]);
    }
}
__global__ void k_pool(const float* x, float* o, int groups, int dim, float scale) {
    const size_t total = static_cast<size_t>(groups) * dim;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int g = static_cast<int>(i / dim), d = static_cast<int>(i % dim);
        float s = 0.f;
        for (int j = 0; j < 9; ++j) s += x[(static_cast<size_t>(g) * 9 + j) * dim + d];
        o[i] = s * scale;
    }
}

// ---- Muse-Glimmer tower kernels
// y = layer_norm(x) * w + b, rows of `dim` (fp32)
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int dim, float eps) {
    const size_t row = blockIdx.x;
    const float* xr = x + row * dim;
    float* yr = y + row * dim;
    float s = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { const float v = xr[i]; s += v; ss += v * v; }
    __shared__ float r1[32], r2[32];
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); ss += __shfl_xor_sync(0xffffffffu, ss, o); }
    if ((threadIdx.x & 31) == 0) { r1[threadIdx.x >> 5] = s; r2[threadIdx.x >> 5] = ss; }
    __syncthreads();
    float S = 0.f, SS = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) { S += r1[i]; SS += r2[i]; }
    const float mean = S / dim, var = fmaxf(SS / dim - mean * mean, 0.f), inv = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}
__global__ void k_bias(float* x, const float* b, size_t rows, int dim) {
    const size_t total = rows * dim;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] += b[i % dim];
}
__global__ void k_gelu_erf(float* x, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) { const float v = x[i]; x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }
}
// 2-D rope of the Muse tower: dims [0, hd/2) turn with the column position, [hd/2, hd) with the row position; adjacent pairs (2i, 2i + 1) inside each half, base 10000
__global__ void k_muse_rope(float* x, int heads, int hd, const int* pw, const int* ph, float base) {
    const int t = blockIdx.x, h = blockIdx.y;
    float* v = x + (static_cast<size_t>(t) * heads + h) * hd;
    const int half = hd / 2, pairs = half / 2;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        for (int hf = 0; hf < 2; ++hf) {
            const float th = static_cast<float>(hf == 0 ? pw[t] : ph[t]) * powf(base, -2.f * i / half);
            const float sn = sinf(th), cs = cosf(th);
            float* b = v + hf * half;
            const float a0 = b[2 * i], a1 = b[2 * i + 1];
            b[2 * i] = a0 * cs - a1 * sn;
            b[2 * i + 1] = a0 * sn + a1 * cs;
        }
    }
}
// pixel shuffle: out[o][c * 4 + s] = x[idx[o * 4 + s]][c]
__global__ void k_shuffle(const float* x, const int* idx, float* out, int n_out, int dim) {
    const size_t total = static_cast<size_t>(n_out) * dim * 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(i / (static_cast<size_t>(dim) * 4));
        const int r = static_cast<int>(i % (static_cast<size_t>(dim) * 4));
        const int c = r / 4, sx = r % 4;
        out[i] = x[static_cast<size_t>(idx[o * 4 + sx]) * dim + c];
    }
}

struct W { void* p = nullptr; int type = 0, N = 0, K = 0; };
struct MBlock {
    W q, k, v, o, up, down;
    float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bo = nullptr, *bu = nullptr, *bd = nullptr, *l1w = nullptr, *l1b = nullptr, *l2w = nullptr, *l2b = nullptr;
};

// Pillow's resampling (the reference's: fixed point with 22 fractional bits, a horizontal pass, then a vertical one, both rounded to 8 bits), Lanczos with support 3
void resize_lanczos(const std::vector<uint8_t>& src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
    const int PB = 22;
    auto sinc = [](double v) { if (v == 0.0) return 1.0; const double pv = v * 3.141592653589793238462643383279502884; return std::sin(pv) / pv; };
    auto filt = [&](double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; };
    auto coeffs = [&](int in, int out, std::vector<int>& bounds, std::vector<int32_t>& wt) {
        const double scale = static_cast<double>(in) / out, fscale = std::max(scale, 1.0), support = 3.0 * fscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        std::vector<double> pre(static_cast<size_t>(out) * ksize, 0.0);
        bounds.assign(static_cast<size_t>(out) * 2, 0);
        for (int xx = 0; xx < out; ++xx) {
            const double center = (xx + 0.5) * scale, ss = 1.0 / fscale;
            int xmin = static_cast<int>(center - support + 0.5); if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5); if (xmax > in) xmax = in;
            xmax -= xmin;
            double ww = 0.0;
            for (int x = 0; x < xmax; ++x) { const double w = filt((x + xmin - center + 0.5) * ss); pre[static_cast<size_t>(xx) * ksize + x] = w; ww += w; }
            for (int x = 0; x < xmax; ++x) if (ww != 0.0) pre[static_cast<size_t>(xx) * ksize + x] /= ww;
            bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
        }
        wt.resize(pre.size());
        const double fx = std::ldexp(1.0, PB);
        for (size_t i = 0; i < pre.size(); ++i) wt[i] = static_cast<int32_t>(pre[i] * fx + (pre[i] < 0 ? -0.5 : 0.5));
        return ksize;
    };
    auto clip8 = [](int v) -> uint8_t { return v < 0 ? 0 : v > 255 ? 255 : static_cast<uint8_t>(v); };
    std::vector<int> bx, by; std::vector<int32_t> wx, wy;
    const int kx = coeffs(sw, dw, bx, wx), ky = coeffs(sh, dh, by, wy);
    std::vector<uint8_t> mid(static_cast<size_t>(dw) * sh * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x) {
            const int xmin = bx[x * 2], xcnt = bx[x * 2 + 1];
            const int32_t* k = &wx[static_cast<size_t>(x) * kx];
            int32_t a0 = 1 << (PB - 1), a1 = a0, a2 = a0;
            const uint8_t* p = &src[(static_cast<size_t>(y) * sw + xmin) * 3];
            for (int i = 0; i < xcnt; ++i) { a0 += p[i * 3] * k[i]; a1 += p[i * 3 + 1] * k[i]; a2 += p[i * 3 + 2] * k[i]; }
            uint8_t* o = &mid[(static_cast<size_t>(y) * dw + x) * 3];
            o[0] = clip8(a0 >> PB); o[1] = clip8(a1 >> PB); o[2] = clip8(a2 >> PB);
        }
    dst.assign(static_cast<size_t>(dw) * dh * 3, 0);
    for (int y = 0; y < dh; ++y) {
        const int ymin = by[y * 2], ycnt = by[y * 2 + 1];
        const int32_t* k = &wy[static_cast<size_t>(y) * ky];
        for (int x = 0; x < dw; ++x) {
            int32_t a0 = 1 << (PB - 1), a1 = a0, a2 = a0;
            for (int i = 0; i < ycnt; ++i) { const uint8_t* p = &mid[(static_cast<size_t>(ymin + i) * dw + x) * 3]; a0 += p[0] * k[i]; a1 += p[1] * k[i]; a2 += p[2] * k[i]; }
            uint8_t* o = &dst[(static_cast<size_t>(y) * dw + x) * 3];
            o[0] = clip8(a0 >> PB); o[1] = clip8(a1 >> PB); o[2] = clip8(a2 >> PB);
        }
    }
}
// the grid of patches the reference picks for a picture (transformers' aspect-ratio-preserving size): -> pixels
void muse_target(int w, int h, int patch_hw, int max_tokens, int& tw, int& th) {
    double nph = static_cast<double>(h) / patch_hw, npw = static_cast<double>(w) / patch_hw;
    const double ratio = nph > 0.0 ? npw / nph : 1.0;
    if (nph * npw > max_tokens) { nph = std::sqrt(max_tokens / ratio); npw = nph * ratio; }
    const int hs[2] = {static_cast<int>(std::floor(nph)), static_cast<int>(std::ceil(nph))};
    const int ws[2] = {static_cast<int>(std::floor(npw)), static_cast<int>(std::ceil(npw))};
    const double target_ar = static_cast<double>(h) / w;
    int bh = -1, bw = -1;
    double bd = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int ph = hs[a], pw = ws[b];
            if (ph < 1 || pw < 1 || ph * pw > max_tokens) continue;
            const double d = std::fabs(static_cast<double>(ph) / pw - target_ar);
            if (bh < 0 || d < bd || (d == bd && ph * pw > bh * bw)) { bh = ph; bw = pw; bd = d; }
        }
    if (bh < 0) { bh = std::max(1, static_cast<int>(std::lround(nph))); bw = std::max(1, static_cast<int>(std::lround(npw))); }
    tw = bw * patch_hw; th = bh * patch_hw;
}
struct Clip { float imin = -3.4e38f, imax = 3.4e38f, omin = -3.4e38f, omax = 3.4e38f; };
struct Block {
    W q, k, v, o, gate, up, down;
    Clip cq, ck, cv, co, cg, cu, cd;
    float *ln1 = nullptr, *ln2 = nullptr, *qn = nullptr, *kn = nullptr, *apn = nullptr, *fpn = nullptr;
};

float cubic(float x) {   // Catmull-Rom
    x = std::fabs(x);
    if (x < 1.f) return 1.5f * x * x * x - 2.5f * x * x + 1.f;
    if (x < 2.f) return -0.5f * x * x * x + 2.5f * x * x - 4.f * x + 2.f;
    return 0.f;
}
// attention on the tensor cores: q/k/v fp32 [N][E] -> fp16
__global__ void k_to_half3(const float* a, const float* b, const float* c, __half* ha, __half* hb, __half* hc, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        ha[i] = __float2half(a[i]); hb[i] = __float2half(b[i]); hc[i] = __float2half(c[i]);
    }
}
// rows of S (fp32, length N): P = exp(S - max) as fp16 (largest entry 1), rs = the row sum
__global__ void k_softmax_rows(const float* __restrict__ S, __half* __restrict__ P, float* __restrict__ rs, int N) {
    const size_t row = blockIdx.x;
    const float* sr = S + row * N;
    __half* pr = P + row * N;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, sr[j]);
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float M = -INFINITY;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) M = fmaxf(M, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { const float e = expf(sr[j] - M); sum += e; pr[j] = __float2half(e); }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) t += red[i]; rs[row] = t; }
}
// o[(i0 + i) * E + h * hd + d] /= rs[h * bq + i]
__global__ void k_div_rows(float* o, const float* rs, int bq, int heads, int hd, int E) {
    const int i = blockIdx.x, h = blockIdx.y;
    const float r = 1.f / rs[static_cast<size_t>(h) * bq + i];
    float* p = o + static_cast<size_t>(i) * E + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) p[d] *= r;
}

// separable bicubic resize with the filter widened when shrinking
void resize_rgb(const std::vector<uint8_t>& src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
    auto axis = [](int in, int out, std::vector<std::vector<std::pair<int, float>>>& taps) {
        taps.assign(static_cast<size_t>(out), {});
        const float scale = static_cast<float>(in) / out, f = std::max(scale, 1.f);
        for (int o = 0; o < out; ++o) {
            const float center = (o + 0.5f) * scale;
            const int lo = std::max(0, static_cast<int>(std::floor(center - 2.f * f + 0.5f))), hi = std::min(in, static_cast<int>(std::floor(center + 2.f * f + 0.5f)));
            float sum = 0.f;
            for (int i = lo; i < hi; ++i) { const float w = cubic((i + 0.5f - center) / f); if (w != 0.f) { taps[o].push_back({i, w}); sum += w; } }
            if (sum == 0.f) taps[o] = {{std::min(in - 1, static_cast<int>(center)), 1.f}}; else for (auto& t : taps[o]) t.second /= sum;
        }
    };
    std::vector<std::vector<std::pair<int, float>>> tx, ty;
    axis(sw, dw, tx);
    axis(sh, dh, ty);
    std::vector<float> mid(static_cast<size_t>(dw) * sh * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.f;
                for (const auto& t : tx[x]) s += t.second * src[(static_cast<size_t>(y) * sw + t.first) * 3 + c];
                mid[(static_cast<size_t>(y) * dw + x) * 3 + c] = s;
            }
    dst.assign(static_cast<size_t>(dw) * dh * 3, 0);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.f;
                for (const auto& t : ty[y]) s += t.second * mid[(static_cast<size_t>(t.first) * dw + x) * 3 + c];
                dst[(static_cast<size_t>(y) * dw + x) * 3 + c] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, std::nearbyint(s))));
            }
}

}  // namespace

struct VisionEncoder::Impl {
    std::unique_ptr<GgufFile> f;
    int device = 0, depth = 16, embd = 768, heads = 12, hd = 64, patch = 16, merge = 3, out_dim = 2560, ffn = 3072;
    int min_tokens = 70, max_tokens = 1120;
    float eps = 1e-6f;
    std::vector<void*> allocs;
    W patch_w, proj;
    bool meta_only = false;            // a primary tower that has helper cards: reads the file's numbers, holds no weights (a Muse tower is 3.9 GB)
    bool muse = false;                 // the tower is Muse-Glimmer's (50 layer-normed blocks, 2-D rope, sparse windows), not Gemma 4's
    std::vector<MBlock> mblk;
    W mm0, mm1, mm2;
    float *pre_w = nullptr, *pre_b = nullptr, *post_w = nullptr, *post_b = nullptr;
    std::vector<Block> blk;
    std::vector<float> pos_table;      // [2][table][embd]
    int table = 0;
    float* freqs = nullptr;
    std::vector<float> rows;           // encoded rows of the current prompt, row-major n_embd(LM) each
    // the pictures of the current prompt are encoded by worker threads while the prompt is being read
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<char> pic_done;        // per picture
    std::vector<int> row_pic;          // per row: its picture
    double avg_ms = 0;                 // how long this card takes for a picture (last measure); 0: not known yet
    std::string werr;                  // first encoding error
    bool wfail = false;
    void join_workers() { for (auto& t : workers) if (t.joinable()) t.join(); workers.clear(); }
    cudaStream_t st = nullptr;

    bool up(const TensorInfo* t, W& w, std::string& err) {
        if (!t) { err = "mmproj tensor missing"; return false; }
        if (!type_supported(t->type)) { err = "mmproj tensor " + t->name + " has an unsupported type"; return false; }
        w.type = t->type; w.K = static_cast<int>(t->ne[0]); w.N = static_cast<int>(t->rows());
        if (t->type == T_BF16 && gemm_available()) {   // the tensor-core product wants half precision: convert once instead of on every picture
            std::vector<float> fl(t->elements());
            dequant_row(t->type, t->data, t->elements(), fl.data());
            std::vector<__half> hh(fl.size());
            for (size_t i = 0; i < fl.size(); ++i) hh[i] = __float2half(fl[i]);
            w.type = T_F16;
            CK(cudaMalloc(&w.p, hh.size() * 2));
            allocs.push_back(w.p);
            CK(cudaMemcpy(w.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }
        CK(cudaMalloc(&w.p, t->bytes));
        allocs.push_back(w.p);
        CK(cudaMemcpy(w.p, t->data, t->bytes, cudaMemcpyHostToDevice));
        return true;
    }
    bool upf(const std::string& name, float*& out, std::string& err) {
        const TensorInfo* t = f->tensor(name);
        if (!t) { err = "mmproj tensor " + name + " missing"; return false; }
        std::vector<float> h(t->elements());
        dequant_row(t->type, t->data, t->elements(), h.data());
        CK(cudaMalloc(&out, h.size() * 4));
        allocs.push_back(out);
        CK(cudaMemcpy(out, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }
    float scalar(const std::string& name, float dflt) {
        const TensorInfo* t = f->tensor(name);
        if (!t) return dflt;
        float v = dflt;
        dequant_row(t->type, t->data, 1, &v);
        return v;
    }
    Clip clip(const std::string& base) { Clip c; c.imin = scalar(base + ".input_min", c.imin); c.imax = scalar(base + ".input_max", c.imax); c.omin = scalar(base + ".output_min", c.omin); c.omax = scalar(base + ".output_max", c.omax); return c; }

    bool load(const std::string& path, std::string& err) {
        f = GgufFile::open(path, err);
        if (!f) return false;
        const std::string pt = f->str("clip.vision.projector_type", f->str("clip.projector_type"));
        if (pt == "muse-glimmer-1.5" || pt == "muse-glimmer") return load_muse(err);
        if (pt != "gemma4v") { err = "the projector file is '" + pt + "', strata-gemma reads gemma4v and muse-glimmer"; return false; }
        depth = static_cast<int>(f->inum("clip.vision.block_count", 16));
        embd = static_cast<int>(f->inum("clip.vision.embedding_length", 768));
        heads = static_cast<int>(f->inum("clip.vision.attention.head_count", 12));
        hd = embd / heads;
        patch = static_cast<int>(f->inum("clip.vision.patch_size", 16));
        merge = static_cast<int>(f->inum("clip.vision.projector.scale_factor", 3));
        out_dim = static_cast<int>(f->inum("clip.vision.projection_dim", 2560));
        ffn = static_cast<int>(f->inum("clip.vision.feed_forward_length", 3072));
        eps = static_cast<float>(f->num("clip.vision.attention.layer_norm_epsilon", 1e-6));
        if (merge != 3 || hd != 64) { err = "unsupported tower geometry"; return false; }
        CK(cudaSetDevice(device));
        CK(cudaStreamCreate(&st));
        if (!up(f->tensor("v.patch_embd.weight"), patch_w, err) || !up(f->tensor("mm.input_projection.weight"), proj, err)) return false;
        const TensorInfo* pt2 = f->tensor("v.position_embd.weight");
        if (!pt2) { err = "v.position_embd.weight missing"; return false; }
        pos_table.resize(pt2->elements());
        dequant_row(pt2->type, pt2->data, pt2->elements(), pos_table.data());
        table = static_cast<int>(pt2->ne[1]);
        blk.resize(static_cast<size_t>(depth));
        for (int i = 0; i < depth; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Block& b = blk[i];
            if (!up(f->tensor(p + "attn_q.weight"), b.q, err) || !up(f->tensor(p + "attn_k.weight"), b.k, err) || !up(f->tensor(p + "attn_v.weight"), b.v, err) || !up(f->tensor(p + "attn_out.weight"), b.o, err) ||
                !up(f->tensor(p + "ffn_gate.weight"), b.gate, err) || !up(f->tensor(p + "ffn_up.weight"), b.up, err) || !up(f->tensor(p + "ffn_down.weight"), b.down, err)) return false;
            if (!upf(p + "ln1.weight", b.ln1, err) || !upf(p + "ln2.weight", b.ln2, err) || !upf(p + "attn_q_norm.weight", b.qn, err) || !upf(p + "attn_k_norm.weight", b.kn, err) ||
                !upf(p + "attn_post_norm.weight", b.apn, err) || !upf(p + "ffn_post_norm.weight", b.fpn, err)) return false;
            b.cq = clip(p + "attn_q"); b.ck = clip(p + "attn_k"); b.cv = clip(p + "attn_v"); b.co = clip(p + "attn_out");
            b.cg = clip(p + "ffn_gate"); b.cu = clip(p + "ffn_up"); b.cd = clip(p + "ffn_down");
        }
        std::vector<float> fr(static_cast<size_t>(hd / 4));
        for (int i = 0; i < hd / 4; ++i) fr[i] = std::pow(100.f, -2.f * i / (hd / 2));
        CK(cudaMalloc(&freqs, fr.size() * 4));
        allocs.push_back(freqs);
        CK(cudaMemcpy(freqs, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }

    bool upf_half(const std::string& name, W& w, int N, int K, std::string& err) {
        const TensorInfo* t = f->tensor(name);
        if (!t) { err = "mmproj tensor " + name + " missing"; return false; }
        std::vector<float> fl(t->elements());
        dequant_row(t->type, t->data, t->elements(), fl.data());
        std::vector<__half> hh(fl.size());
        for (size_t i = 0; i < fl.size(); ++i) hh[i] = __float2half(fl[i]);
        w.type = T_F16; w.N = N; w.K = K;
        CK(cudaMalloc(&w.p, hh.size() * 2));
        allocs.push_back(w.p);
        CK(cudaMemcpy(w.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool load_muse(std::string& err) {
        muse = true;
        depth = static_cast<int>(f->inum("clip.vision.block_count", 50));
        embd = static_cast<int>(f->inum("clip.vision.embedding_length", 1536));
        heads = static_cast<int>(f->inum("clip.vision.attention.head_count", 16));
        hd = embd / heads;
        patch = static_cast<int>(f->inum("clip.vision.patch_size", 14));
        merge = static_cast<int>(f->inum("clip.vision.spatial_merge_size", 2));
        out_dim = static_cast<int>(f->inum("clip.vision.projection_dim", 6656));
        ffn = static_cast<int>(f->inum("clip.vision.feed_forward_length", 8960));
        eps = static_cast<float>(f->num("clip.vision.attention.layer_norm_epsilon", 1e-5));
        if (merge != 2 || hd % 8 != 0 || hd % 4 != 0) { err = "unsupported Muse tower geometry"; return false; }
        if (max_tokens == 1120) max_tokens = 1024;     // Gemma's default is not Muse's
        max_tokens = std::min(max_tokens, 4096);
        if (meta_only) return true;
        CK(cudaSetDevice(device));
        CK(cudaStreamCreate(&st));
        if (!upf_half("v.patch_embd.weight", patch_w, embd, 3 * patch * patch, err)) return false;
        if (!upf("v.pre_ln.weight", pre_w, err) || !upf("v.pre_ln.bias", pre_b, err) || !upf("v.post_ln.weight", post_w, err) || !upf("v.post_ln.bias", post_b, err)) return false;
        if (!up(f->tensor("mm.0.weight"), mm0, err) || !up(f->tensor("mm.1.weight"), mm1, err) || !up(f->tensor("mm.2.weight"), mm2, err)) return false;
        const TensorInfo* pt2 = f->tensor("v.position_embd.weight");
        if (!pt2) { err = "v.position_embd.weight missing"; return false; }
        pos_table.resize(pt2->elements());
        dequant_row(pt2->type, pt2->data, pt2->elements(), pos_table.data());
        table = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pt2->ne[1]))));
        mblk.resize(static_cast<size_t>(depth));
        for (int i = 0; i < depth; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            MBlock& b = mblk[i];
            if (!up(f->tensor(p + "attn_q.weight"), b.q, err) || !up(f->tensor(p + "attn_k.weight"), b.k, err) || !up(f->tensor(p + "attn_v.weight"), b.v, err) || !up(f->tensor(p + "attn_out.weight"), b.o, err) ||
                !up(f->tensor(p + "ffn_up.weight"), b.up, err) || !up(f->tensor(p + "ffn_down.weight"), b.down, err)) return false;
            if (!upf(p + "attn_q.bias", b.bq, err) || !upf(p + "attn_k.bias", b.bk, err) || !upf(p + "attn_v.bias", b.bv, err) || !upf(p + "attn_out.bias", b.bo, err) ||
                !upf(p + "ffn_up.bias", b.bu, err) || !upf(p + "ffn_down.bias", b.bd, err) || !upf(p + "ln1.weight", b.l1w, err) || !upf(p + "ln1.bias", b.l1b, err) ||
                !upf(p + "ln2.weight", b.l2w, err) || !upf(p + "ln2.bias", b.l2b, err)) return false;
        }
        return true;
    }

    void target_size(int w, int h, int& tw, int& th) const {
        if (muse) { muse_target(w, h, patch * merge, max_tokens, tw, th); return; }
        const int align = patch * merge;
        const double area = static_cast<double>(align) * align;
        const double min_px = min_tokens * area, max_px = std::max(min_tokens, max_tokens) * area;
        auto round_al = [&](double x) { return static_cast<int>(std::nearbyint(x / align)) * align; };
        int wb = round_al(w), hb = round_al(h);
        if (static_cast<double>(wb) * hb > max_px) {
            const double beta = std::sqrt(static_cast<double>(w) * h / max_px);
            wb = static_cast<int>(std::floor(w / beta / align)) * align;
            hb = static_cast<int>(std::floor(h / beta / align)) * align;
        } else if (static_cast<double>(wb) * hb < min_px) {
            const double beta = std::sqrt(min_px / (static_cast<double>(w) * h));
            wb = static_cast<int>(std::ceil(w * beta / align)) * align;
            hb = static_cast<int>(std::ceil(h * beta / align)) * align;
        }
        tw = std::max(wb, align); th = std::max(hb, align);
    }

    bool linear(const W& w, const Clip& c, const float* in, float* out, int n, float* scratch, std::string& err) {
        const ClipRef cr{c.imin, c.imax, c.omin, c.omax};
        if (launch_gemm(w.type, w.p, w.N, w.K, in, out, n, st, nullptr, &cr)) return true;   // the clamps are part of the tensor-core product
        const float* src = in;
        const bool cin = c.imin > -1e38f || c.imax < 1e38f;
        if (cin) {
            CK(cudaMemcpyAsync(scratch, in, static_cast<size_t>(n) * w.K * 4, cudaMemcpyDeviceToDevice, st));
            k_clamp<<<4096, 256, 0, st>>>(scratch, static_cast<size_t>(n) * w.K, c.imin, c.imax);
            src = scratch;
        }
        launch_mmvq(w.type, w.p, w.N, w.K, nullptr, src, out, n, st);
        if (c.omin > -1e38f || c.omax < 1e38f) k_clamp<<<4096, 256, 0, st>>>(out, static_cast<size_t>(n) * w.N, c.omin, c.omax);
        return true;
    }

    void release() {
        cudaSetDevice(device);
        for (void* a : allocs) cudaFree(a);
        allocs.clear();
        if (tc_buf) cudaFree(tc_buf);
        tc_buf = nullptr;
        if (st) cudaStreamDestroy(st);
        st = nullptr;
    }
    // scratch of the tensor-core attention, kept between pictures
    void* tc_buf = nullptr; size_t tc_cap = 0;
    // bidirectional attention of one picture (no mask, scale 1) with batched half-precision products and a fp32 softmax; false: use the scalar kernel
    bool attention_tc(const float* q, const float* k, const float* v, float* o, int N, float scale = 1.f, int row_stride = 0) {
        static const bool off = std::getenv("GEMMA_VIS_OLD") != nullptr;
        if (off || !gemm_available() || (!muse && hd != 64)) return false;
        cublasHandle_t h = static_cast<cublasHandle_t>(gemm_handle(st));
        if (!h) return false;
        const size_t E = static_cast<size_t>(embd), NE = static_cast<size_t>(N) * E;
        const size_t budget = size_t(64) << 20;                                          // score elements per chunk
        const int bq = static_cast<int>(std::max<size_t>(32, std::min<size_t>(N, budget / (static_cast<size_t>(heads) * N))));
        const size_t selems = static_cast<size_t>(heads) * bq * N;
        const size_t need = 3 * NE * 2 + selems * 4 + selems * 2 + static_cast<size_t>(heads) * bq * 4;
        if (need > tc_cap) {
            if (tc_buf) cudaFree(tc_buf);
            tc_buf = nullptr; tc_cap = 0;
            if (cudaMalloc(&tc_buf, need) != cudaSuccess) { cudaGetLastError(); return false; }
            tc_cap = need;
        }
        char* b = static_cast<char*>(tc_buf);
        __half *qh = reinterpret_cast<__half*>(b), *kh = qh + NE, *vh = kh + NE;
        float* S = reinterpret_cast<float*>(vh + NE);
        __half* P = reinterpret_cast<__half*>(S + selems);
        float* rs = reinterpret_cast<float*>(P + selems);
        k_to_half3<<<4096, 256, 0, st>>>(q, k, v, qh, kh, vh, NE);
        const float one = 1.f, zero = 0.f;
        for (int i0 = 0; i0 < N; i0 += bq) {
            const int nb = std::min(bq, N - i0);
            // S_h[i][j] = sum_d q[i0 + i][h*hd + d] * k[j][h*hd + d]   (column-major N x nb, ldc N)
            if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nb, hd, &scale, kh, CUDA_R_16F, static_cast<int>(E), hd, qh + static_cast<size_t>(i0) * E, CUDA_R_16F, static_cast<int>(E), hd,
                                           &zero, S, CUDA_R_32F, N, static_cast<long long>(nb) * N, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
            k_softmax_rows<<<static_cast<unsigned>(heads) * nb, 256, 0, st>>>(S, P, rs, N);
            // O_h[i][d] = sum_j P[i][j] * v[j][h*hd + d]   (column-major hd x nb, ldc E)
            if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nb, N, &one, vh, CUDA_R_16F, static_cast<int>(E), hd, P, CUDA_R_16F, N, static_cast<long long>(nb) * N, &zero,
                                           o + static_cast<size_t>(i0) * E, CUDA_R_32F, static_cast<int>(E), hd, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
            k_div_rows<<<dim3(nb, heads), 64, 0, st>>>(o + static_cast<size_t>(i0) * E, rs, nb, heads, hd, static_cast<int>(E));
        }
        return true;
    }

    // rgb: w x h (multiples of 48) -> rows [tokens x out_dim]
    bool encode(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
        if (muse) return encode_muse(rgb, w, h, out, err);
        const int align = patch * merge;
        if (w % align || h % align || w <= 0 || h <= 0) { err = "picture size is not a multiple of " + std::to_string(align); return false; }
        const int gw = w / patch, gh = h / patch;
        const int N = gw * gh, E = embd, T = N / (merge * merge);
        if (gw > table || gh > table) { err = "picture larger than the position tables"; return false; }
        // host: patches in merge-group order, the positions and the patch coordinates
        std::vector<float> patches(static_cast<size_t>(N) * 3 * patch * patch), pos(static_cast<size_t>(N) * E);
        std::vector<int> px(static_cast<size_t>(N)), py(static_cast<size_t>(N));
        int row = 0;
        for (int by = 0; by < gh / merge; ++by)
            for (int bx = 0; bx < gw / merge; ++bx)
                for (int dy = 0; dy < merge; ++dy)
                    for (int dx = 0; dx < merge; ++dx, ++row) {
                        const int y0 = by * merge + dy, x0 = bx * merge + dx;
                        px[row] = x0; py[row] = y0;
                        float* d = &patches[static_cast<size_t>(row) * 3 * patch * patch];
                        for (int c = 0; c < 3; ++c)
                            for (int y = 0; y < patch; ++y)
                                for (int x = 0; x < patch; ++x) d[c * patch * patch + y * patch + x] = rgb[((static_cast<size_t>(y0) * patch + y) * w + static_cast<size_t>(x0) * patch + x) * 3 + c] / 255.f * 2.f - 1.f;
                        const float* ax = &pos_table[static_cast<size_t>(x0) * E];
                        const float* ay = &pos_table[(static_cast<size_t>(table) + y0) * E];
                        float* dp = &pos[static_cast<size_t>(row) * E];
                        for (int i = 0; i < E; ++i) dp[i] = ax[i] + ay[i];
                    }
        CK(cudaSetDevice(device));
        std::vector<void*> tmp;
        auto A = [&](size_t bytes) -> void* { void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr; tmp.push_back(p); return p; };
        float *x = (float*)A(size_t(N) * E * 4), *xn = (float*)A(size_t(N) * E * 4), *q = (float*)A(size_t(N) * E * 4), *k = (float*)A(size_t(N) * E * 4), *v = (float*)A(size_t(N) * E * 4);
        float *o = (float*)A(size_t(N) * E * 4), *g = (float*)A(size_t(N) * ffn * 4), *u = (float*)A(size_t(N) * ffn * 4), *sc = (float*)A(size_t(N) * ffn * 4), *dp = (float*)A(size_t(N) * E * 4);
        __half *kc = (__half*)A(size_t(N) * E * 2), *vc = (__half*)A(size_t(N) * E * 2);
        float* part = (float*)A(size_t(N) * heads * (hd + 2) * 4);
        int *dpx = (int*)A(size_t(N) * 4), *dpy = (int*)A(size_t(N) * 4), *dpos = (int*)A(size_t(N) * 4);
        float* pooled = (float*)A(size_t(T) * E * 4);
        float* feat = (float*)A(size_t(T) * out_dim * 4);
        bool ok = x && xn && q && k && v && o && g && u && sc && dp && kc && vc && part && dpx && dpy && dpos && pooled && feat;
        if (!ok) { for (void* p : tmp) cudaFree(p); err = "out of memory for the picture tower"; return false; }
        auto done = [&](bool r) { cudaStreamSynchronize(st); for (void* p : tmp) cudaFree(p); return r; };
        cudaMemcpyAsync(dpx, px.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dpy, py.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        std::vector<int> all(static_cast<size_t>(N), N - 1);
        cudaMemcpyAsync(dpos, all.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(xn, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(o, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, st);
        launch_mmvq(patch_w.type, patch_w.p, E, 3 * patch * patch, nullptr, xn, x, N, st);
        launch_add(x, o, size_t(N) * E, st);
        Clip none;
        for (int i = 0; i < depth; ++i) {
            Block& b = blk[i];
            launch_rms(x, b.ln1, nullptr, xn, N, E, eps, st);
            linear(b.q, b.cq, xn, q, N, sc, err); linear(b.k, b.ck, xn, k, N, sc, err); linear(b.v, b.cv, xn, v, N, sc, err);
            launch_rms(q, b.qn, nullptr, q, N * heads, hd, eps, st);
            launch_rms(k, b.kn, nullptr, k, N * heads, hd, eps, st);
            launch_rms(v, nullptr, nullptr, v, N * heads, hd, eps, st);
            k_vrope<<<dim3(N, heads), 32, 0, st>>>(q, heads, hd, dpx, dpy, freqs);
            k_vrope<<<dim3(N, heads), 32, 0, st>>>(k, heads, hd, dpx, dpy, freqs);
            if (!attention_tc(q, k, v, o, N)) {
                k_tocache<<<4096, 256, 0, st>>>(k, v, N, heads, hd, kc, vc);
                launch_attention(q, kc, vc, o, part, N, heads, heads, hd, N, 0, 1.0f, dpos, 1, st);
            }
            linear(b.o, b.co, o, dp, N, sc, err);
            launch_rms(dp, b.apn, x, x, N, E, eps, st);
            launch_rms(x, b.ln2, nullptr, xn, N, E, eps, st);
            linear(b.gate, b.cg, xn, g, N, sc, err); linear(b.up, b.cu, xn, u, N, sc, err);
            launch_geglu(g, u, g, size_t(N) * ffn, true, st);
            linear(b.down, b.cd, g, dp, N, sc, err);
            launch_rms(dp, b.fpn, x, x, N, E, eps, st);
        }
        k_pool<<<4096, 256, 0, st>>>(x, pooled, T, E, std::sqrt(static_cast<float>(E)) / 9.f);
        launch_rms(pooled, nullptr, nullptr, pooled, T, E, eps, st);
        launch_mmvq(proj.type, proj.p, out_dim, E, nullptr, pooled, feat, T, st);
        out.resize(static_cast<size_t>(T) * out_dim);
        cudaMemcpyAsync(out.data(), feat, out.size() * 4, cudaMemcpyDeviceToHost, st);
        const cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e); return done(false); }
        return done(true);
    }

    // Muse-Glimmer's tower: rgb is w x h (multiples of 28) already resized; -> rows [tokens x out_dim].  Same arithmetic as the reference (llama.cpp's mtmd graph):
    // 14-pixel patches, a learned position table resized bilinearly (in the reference's token order), 50 layer-normed blocks with 2-D rope where 3 of 4 layers
    // only look inside their 32 x 32 patch window, a 2x2 pixel shuffle and a three-linear adapter.
    bool encode_muse(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
        const int ps = patch, ds = merge, align = ps * ds;
        if (w % align || h % align || w <= 0 || h <= 0) { err = "picture size is not a multiple of " + std::to_string(align); return false; }
        const int gw = w / ps, gh = h / ps, N = gw * gh, E = embd, T = N / (ds * ds), P = table;
        if (N > 4 * 4096) { err = "picture too large for the Muse tower"; return false; }
        const int win = P;
        std::vector<int> perm, inv(static_cast<size_t>(N)), wlen;
        perm.reserve(static_cast<size_t>(N));
        for (int wy = 0; wy * win < gh; ++wy)
            for (int wx = 0; wx * win < gw; ++wx) {
                int cnt = 0;
                for (int hh = 0; hh < win; ++hh)
                    for (int ww = 0; ww < win; ++ww) {
                        const int gy = wy * win + hh, gx = wx * win + ww;
                        if (gy < gh && gx < gw) { perm.push_back(gy * gw + gx); ++cnt; }
                    }
                if (cnt > 0) wlen.push_back(cnt);
            }
        for (int j = 0; j < N; ++j) inv[perm[j]] = j;
        // position embedding of every token, in the reference's order: the table is resized to (gh along its fast axis, gw along its slow one) and read back at the
        // raster index of the token (u = t % gh, v = t / gh; the same as the plain raster order only for a square grid)
        static const bool raster = std::getenv("MUSE_POS_RASTER") != nullptr;
        std::vector<float> pe(static_cast<size_t>(N) * E), patches(static_cast<size_t>(N) * 3 * ps * ps);
        std::vector<int> pw(static_cast<size_t>(N)), ph(static_cast<size_t>(N)), sidx(static_cast<size_t>(T) * 4);
        const float sf0 = static_cast<float>(gh) / P, sf1 = static_cast<float>(gw) / P;
        for (int j = 0; j < N; ++j) {
            const int t = perm[j], gy = t / gw, gx = t % gw;
            pw[j] = gx + 1; ph[j] = gy + 1;
            float xs, ys;
            if (raster) { xs = (static_cast<float>(gx) + 0.5f) * P / gw - 0.5f; ys = (static_cast<float>(gy) + 0.5f) * P / gh - 0.5f; }
            else { const int u = t % gh, v = t / gh; xs = (static_cast<float>(u) + 0.5f) / sf0 - 0.5f; ys = (static_cast<float>(v) + 0.5f) / sf1 - 0.5f; }
            int x0 = static_cast<int>(std::floor(xs)), x1 = x0 + 1, y0 = static_cast<int>(std::floor(ys)), y1 = y0 + 1;
            x0 = std::max(0, std::min(x0, P - 1)); x1 = std::max(0, std::min(x1, P - 1));
            y0 = std::max(0, std::min(y0, P - 1)); y1 = std::max(0, std::min(y1, P - 1));
            const float dx = std::max(0.f, std::min(xs - static_cast<float>(x0), 1.f)), dy = std::max(0.f, std::min(ys - static_cast<float>(y0), 1.f));
            const float* a = &pos_table[(static_cast<size_t>(y0) * P + x0) * E];
            const float* b = &pos_table[(static_cast<size_t>(y0) * P + x1) * E];
            const float* c = &pos_table[(static_cast<size_t>(y1) * P + x0) * E];
            const float* d = &pos_table[(static_cast<size_t>(y1) * P + x1) * E];
            float* dp = &pe[static_cast<size_t>(j) * E];
            for (int i = 0; i < E; ++i) dp[i] = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
            float* dq = &patches[static_cast<size_t>(j) * 3 * ps * ps];
            for (int ch = 0; ch < 3; ++ch)
                for (int y = 0; y < ps; ++y)
                    for (int x = 0; x < ps; ++x) dq[ch * ps * ps + y * ps + x] = (static_cast<float>(rgb[((static_cast<size_t>(gy) * ps + y) * w + static_cast<size_t>(gx) * ps + x) * 3 + ch]) - 127.5f) / 127.5f;
        }
        for (int oy = 0; oy < gh / ds; ++oy)
            for (int ox = 0; ox < gw / ds; ++ox)
                for (int ry = 0; ry < ds; ++ry)
                    for (int rx = 0; rx < ds; ++rx) sidx[(static_cast<size_t>(oy) * (gw / ds) + ox) * 4 + ry * ds + rx] = inv[(oy * ds + ry) * gw + (ox * ds + rx)];
        CK(cudaSetDevice(device));
        std::vector<void*> tmp;
        auto A = [&](size_t bytes) -> void* { void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; } tmp.push_back(p); return p; };
        const size_t NE = static_cast<size_t>(N) * E;
        float *x = (float*)A(NE * 4), *xn = (float*)A(NE * 4), *q = (float*)A(NE * 4), *k = (float*)A(NE * 4), *v = (float*)A(NE * 4), *o = (float*)A(NE * 4), *dpb = (float*)A(NE * 4);
        float* u = (float*)A(static_cast<size_t>(N) * ffn * 4);
        float* f6 = (float*)A(static_cast<size_t>(T) * E * 4 * 4);
        float* a1 = (float*)A(static_cast<size_t>(T) * mm0.N * 4);
        float* a2 = (float*)A(static_cast<size_t>(T) * mm1.N * 4);
        float* feat = (float*)A(static_cast<size_t>(T) * out_dim * 4);
        int *dpw = (int*)A(static_cast<size_t>(N) * 4), *dph = (int*)A(static_cast<size_t>(N) * 4), *dsi = (int*)A(static_cast<size_t>(T) * 16);
        if (!(x && xn && q && k && v && o && dpb && u && f6 && a1 && a2 && feat && dpw && dph && dsi)) { for (void* p : tmp) cudaFree(p); err = "out of memory for the picture tower"; return false; }
        auto done = [&](bool r) { cudaStreamSynchronize(st); for (void* p : tmp) cudaFree(p); return r; };
        cudaMemcpyAsync(dpw, pw.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dph, ph.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dsi, sidx.data(), static_cast<size_t>(T) * 16, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(xn, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(o, pe.data(), pe.size() * 4, cudaMemcpyHostToDevice, st);
        Clip none;
        linear(patch_w, none, xn, x, N, u, err);
        launch_add(x, o, NE, st);
        k_layernorm<<<N, 256, 0, st>>>(x, pre_w, pre_b, x, E, eps);
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        auto lin = [&](const W& wt, const float* bias, const float* in, float* dst, int cols) {
            linear(wt, none, in, dst, cols, u, err);
            if (bias) k_bias<<<4096, 256, 0, st>>>(dst, bias, static_cast<size_t>(cols), wt.N);
        };
        for (int i = 0; i < depth; ++i) {
            MBlock& b = mblk[i];
            const bool global = i == depth - 1 || (i + 1) % 4 == 0;
            k_layernorm<<<N, 256, 0, st>>>(x, b.l1w, b.l1b, xn, E, eps);
            lin(b.q, b.bq, xn, q, N); lin(b.k, b.bk, xn, k, N); lin(b.v, b.bv, xn, v, N);
            k_muse_rope<<<dim3(N, heads), 32, 0, st>>>(q, heads, hd, dpw, dph, 10000.f);
            k_muse_rope<<<dim3(N, heads), 32, 0, st>>>(k, heads, hd, dpw, dph, 10000.f);
            if (global) {
                if (!attention_tc(q, k, v, o, N, scale)) { err = "the Muse tower needs cuBLAS"; return done(false); }
            } else {
                size_t off = 0;
                for (const int len : wlen) {
                    if (!attention_tc(q + off * E, k + off * E, v + off * E, o + off * E, len, scale)) { err = "the Muse tower needs cuBLAS"; return done(false); }
                    off += static_cast<size_t>(len);
                }
            }
            lin(b.o, b.bo, o, dpb, N);
            launch_add(x, dpb, NE, st);
            k_layernorm<<<N, 256, 0, st>>>(x, b.l2w, b.l2b, xn, E, eps);
            lin(b.up, b.bu, xn, u, N);
            k_gelu_erf<<<4096, 256, 0, st>>>(u, static_cast<size_t>(N) * ffn);
            { const ClipRef cr{-3.4e38f, 3.4e38f, -3.4e38f, 3.4e38f}; (void)cr; }
            linear(b.down, none, u, dpb, N, xn, err);
            k_bias<<<4096, 256, 0, st>>>(dpb, b.bd, static_cast<size_t>(N), E);
            launch_add(x, dpb, NE, st);
        }
        k_layernorm<<<N, 256, 0, st>>>(x, post_w, post_b, x, E, eps);
        k_shuffle<<<4096, 256, 0, st>>>(x, dsi, f6, T, E);
        linear(mm0, none, f6, a1, T, u, err);
        k_gelu_erf<<<4096, 256, 0, st>>>(a1, static_cast<size_t>(T) * mm0.N);
        linear(mm1, none, a1, a2, T, u, err);
        k_gelu_erf<<<4096, 256, 0, st>>>(a2, static_cast<size_t>(T) * mm1.N);
        linear(mm2, none, a2, feat, T, u, err);
        out.resize(static_cast<size_t>(T) * out_dim);
        cudaMemcpyAsync(out.data(), feat, out.size() * 4, cudaMemcpyDeviceToHost, st);
        const cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e); return done(false); }
        return done(true);
    }

    bool decode(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
        int n = 0;
        bool jpeg = false;
        if (FILE* fm = std::fopen(path.c_str(), "rb")) { unsigned char m[3] = {0, 0, 0}; jpeg = std::fread(m, 1, 3, fm) == 3 && m[0] == 0xFF && m[1] == 0xD8 && m[2] == 0xFF; std::fclose(fm); }
        if (jpeg) {   // a JPEG has no alpha channel: the decoder hands over RGB directly
            uint8_t* d3 = stbi_load(path.c_str(), &w, &h, &n, 3);
            if (!d3) { err = "cannot decode " + path; return false; }
            rgb.assign(d3, d3 + static_cast<size_t>(w) * h * 3);
            stbi_image_free(d3);
            return true;
        }
        uint8_t* d = stbi_load(path.c_str(), &w, &h, &n, 4);
        if (!d) { err = "cannot decode " + path; return false; }
        rgb.resize(static_cast<size_t>(w) * h * 3);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {   // transparent pixels become white
            const int a = d[4 * i + 3];
            for (int c = 0; c < 3; ++c) rgb[3 * i + c] = static_cast<uint8_t>((d[4 * i + c] * a + 255 * (255 - a) + 127) / 255);
        }
        stbi_image_free(d);
        return true;
    }
};

VisionEncoder::VisionEncoder() : p_(new Impl) {}
VisionEncoder::~VisionEncoder() {
    if (p_) p_->join_workers();
    if (p_) p_->release();
    for (auto& e : extra_) e->release();
}
int VisionEncoder::n_embd() const { return p_->out_dim; }

std::unique_ptr<VisionEncoder> VisionEncoder::create(const std::string& mmproj, int device, int min_tokens, int max_tokens, const std::vector<int>& helpers, std::string& err) {
    std::unique_ptr<VisionEncoder> v(new VisionEncoder());
    v->p_->device = device;
    v->p_->meta_only = !helpers.empty() && std::any_of(helpers.begin(), helpers.end(), [&](int d) { return d != device; });
    if (min_tokens > 0) v->p_->min_tokens = min_tokens;
    if (max_tokens > 0) v->p_->max_tokens = max_tokens;
    if (!v->p_->load(mmproj, err)) return nullptr;
    for (const int d : helpers) {
        if (d == device) continue;
        auto h = std::make_unique<Impl>();
        h->device = d;
        if (min_tokens > 0) h->min_tokens = min_tokens;
        if (max_tokens > 0) h->max_tokens = max_tokens;
        std::string herr;
        if (!h->load(mmproj, herr)) { fprintf(stderr, "[vision] card %d cannot hold the picture tower (%s); it is left out\n", d, herr.c_str()); h->release(); continue; }
        v->extra_.push_back(std::move(h));
    }
    if (v->p_->meta_only && v->extra_.empty()) { err = "no card named in --vision-gpus could hold the picture tower"; return nullptr; }
    return v;
}
bool VisionEncoder::encode_rgb(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) { return p_->encode(rgb, w, h, out, err); }
bool VisionEncoder::wait_row(int row, std::string& err) {
    Impl& s = *p_;
    std::unique_lock<std::mutex> lk(s.mu);
    const int k = row >= 0 && static_cast<size_t>(row) < s.row_pic.size() ? s.row_pic[row] : -1;
    if (k < 0) { err = "no such picture row"; return false; }
    s.cv.wait(lk, [&] { return s.pic_done[k] || s.wfail; });
    if (s.wfail) { err = s.werr; return false; }
    return true;
}
bool VisionEncoder::wait_all(std::string& err) {
    Impl& s = *p_;
    std::unique_lock<std::mutex> lk(s.mu);
    s.cv.wait(lk, [&] { return s.wfail || std::all_of(s.pic_done.begin(), s.pic_done.end(), [](char c) { return c != 0; }); });
    if (s.wfail) { err = s.werr; return false; }
    return true;
}
void VisionEncoder::copy_row(int row, float* dst) const { std::memcpy(dst, &p_->rows[static_cast<size_t>(row) * p_->out_dim], static_cast<size_t>(p_->out_dim) * 4); }

bool VisionEncoder::build_prompt(const std::vector<int>& ids, const std::vector<std::string>& files, int image_token, int begin_token, int end_token, PromptRows& out, std::string& err) {
    Impl& s = *p_;
    s.join_workers();   // the pictures of the last prompt, if their encoding was still going
    out.ids.clear(); out.counts.clear(); out.row_of.clear();
    const size_t pads = static_cast<size_t>(std::count(ids.begin(), ids.end(), image_token));
    if (pads > files.size()) { err = "more image placeholders than files"; return false; }
    // decoding and resizing run on the CPU, one thread per picture
    struct Prep { std::vector<uint8_t> small; int tw = 0, th = 0; std::string err; bool ok = false; double ms = 0; };
    std::vector<std::shared_future<Prep>> preps;
    preps.reserve(pads);
    for (size_t k = 0; k < pads; ++k) {
        const std::string path = files[k];
        Impl* sp = &s;
        preps.push_back(std::async(std::launch::async, [sp, path]() {
            Prep r;
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            if (!sp->decode(path, rgb, w, h, r.err)) return r;
            if (std::max(w, h) > 200 * std::min(w, h)) { r.err = "picture aspect ratio is too extreme"; return r; }
            sp->target_size(w, h, r.tw, r.th);
            if (r.tw != w || r.th != h) { if (sp->muse) resize_lanczos(rgb, w, h, r.small, r.tw, r.th); else resize_rgb(rgb, w, h, r.small, r.tw, r.th); } else r.small = std::move(rgb);
            r.ok = true;
            r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return r;
        }).share());
    }
    // the size of every picture gives its number of rows, so the prompt can be laid out before any of them is encoded
    std::vector<int> counts(pads);
    for (size_t k = 0; k < pads; ++k) {
        const Prep& pr = preps[k].get();
        if (!pr.ok) { err = pr.err; for (auto& f : preps) f.wait(); return false; }
        counts[k] = (pr.tw / s.patch / s.merge) * (pr.th / s.patch / s.merge);
    }
    size_t total = 0;
    for (const int c : counts) total += static_cast<size_t>(c);
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.rows.assign(total * static_cast<size_t>(s.out_dim), 0.f);
        s.pic_done.assign(pads, 0);
        s.row_pic.assign(total, -1);
        s.wfail = false;
        s.werr.clear();
    }
    size_t next = 0, base = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) { out.ids.push_back(ids[i]); out.row_of.push_back(-1); continue; }
        const int n = counts[next];
        if (begin_token >= 0) { out.ids.push_back(begin_token); out.row_of.push_back(-1); }
        for (int r = 0; r < n; ++r) { out.ids.push_back(image_token); out.row_of.push_back(static_cast<int>(base) + r); s.row_pic[base + r] = static_cast<int>(next); }
        if (end_token >= 0) { out.ids.push_back(end_token); out.row_of.push_back(-1); }
        out.counts.push_back(n);
        base += static_cast<size_t>(n);
        ++next;
    }
    std::vector<size_t> row0(pads);
    { size_t b = 0; for (size_t k = 0; k < pads; ++k) { row0[k] = b; b += static_cast<size_t>(counts[k]); } }
    // the cards encode the pictures in order, each taking the next one when it is free: the helper cards if there are any (the card that reads the prompt
    // keeps its time for that), else this card
    static const bool trace = std::getenv("GEMMA_TRACE") != nullptr;
    std::vector<Impl*> cards;
    for (auto& e : extra_) cards.push_back(e.get());
    if (cards.empty()) cards.push_back(p_.get());
    // a card takes the next picture unless another card would finish it sooner (a card that is clocked down or busy is left out of the rest)
    struct Sched { std::mutex m; size_t next = 0; std::vector<double> busy_until; std::vector<char> alive; };
    auto sched = std::make_shared<Sched>();
    sched->busy_until.assign(cards.size(), 0.0);
    sched->alive.assign(cards.size(), 1);
    auto shared_preps = std::make_shared<std::vector<std::shared_future<Prep>>>(preps);
    auto shared_counts = std::make_shared<std::vector<int>>(counts);
    auto shared_row0 = std::make_shared<std::vector<size_t>>(row0);
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        Impl* card = cards[ci];
        s.workers.emplace_back([&s, card, ci, cards, sched, shared_preps, shared_counts, shared_row0, pads, now_ms]() {
            for (;;) {
                size_t k;
                {
                    std::lock_guard<std::mutex> lk(sched->m);
                    if (sched->next >= pads) return;
                    const double now = now_ms();
                    if (card->avg_ms > 0) {
                        const double mine = std::max(now, sched->busy_until[ci]) + card->avg_ms;
                        for (size_t o = 0; o < cards.size(); ++o)
                            if (o != ci && sched->alive[o] && cards[o]->avg_ms > 0 && std::max(now, sched->busy_until[o]) + cards[o]->avg_ms + 20.0 < mine) { sched->alive[ci] = 0; return; }   // another card is done with it sooner
                    }
                    k = sched->next++;
                    sched->busy_until[ci] = now + card->avg_ms;
                }
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    if (s.wfail) return;
                }
                const Prep& pr = (*shared_preps)[k].get();
                std::vector<float> feat;
                std::string e;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = card->encode(pr.small.data(), pr.tw, pr.th, feat, e);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                { std::lock_guard<std::mutex> lk(sched->m); card->avg_ms = ms; sched->busy_until[ci] = now_ms(); }
                if (ok && static_cast<int>(feat.size() / s.out_dim) != (*shared_counts)[k]) { e = "the picture tower returned an unexpected number of rows"; }
                std::lock_guard<std::mutex> lk(s.mu);
                if (!ok || !e.empty()) { if (!s.wfail) { s.wfail = true; s.werr = e; } s.cv.notify_all(); return; }
                std::memcpy(&s.rows[(*shared_row0)[k] * s.out_dim], feat.data(), feat.size() * sizeof(float));
                s.pic_done[k] = 1;
                if (trace) fprintf(stderr, "[vision] picture %zu on card %d: %dx%d, decode+resize %.0f ms (own thread), encode %.0f ms\n", k + 1, card->device, pr.tw, pr.th, pr.ms, ms);
                s.cv.notify_all();
            }
        });
    }
    return true;
}

}  // namespace strata::gemma
