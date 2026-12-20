// src/gemma/gemma_dflash.cu - the DFlash2 drafter (see gemma_dflash.hpp).  One drafter pass is five layers over a block of 16 rows; the cost that matters is reading its
// weights (about 3 GB at Q8_0), so a round is a few milliseconds on a card of its own.
#include "gemma_dflash.hpp"
#include "gemma_gemm.hpp"
#include "gemma_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::gemma {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x; return false; } } while (0)

namespace {

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// out[t][c] = sum over taps of (coef[t][side][tap][c / group] + base[side][tap][c]) * in[t - tap][c]   (rows before the block's first row read as zero)
// coef: the `dyn` rows of the conv projection, [G][tap][side] per row; base: [side][tap][E]
__global__ void k_dfl_conv(const float* __restrict__ in, const float* __restrict__ dyn, const float* __restrict__ base, float* __restrict__ out, int E, int gs, int G, int ksz, int dstride, int side) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int g = c / gs;
    float acc = 0.f;
    for (int tap = 0; tap < ksz; ++tap) {
        if (t < tap) break;
        const float w = dyn[static_cast<size_t>(t) * dstride + (static_cast<size_t>(side) * ksz + tap) * G + g] + base[(static_cast<size_t>(side) * ksz + tap) * E + c];
        acc += w * in[static_cast<size_t>(t - tap) * E + c];
    }
    out[static_cast<size_t>(t) * E + c] = acc;
}

template <int EPL>
__device__ __forceinline__ void att_key(const float (&qv)[EPL], float (&acc)[EPL], float& m, float& l, const __half* kp, const __half* vp) {
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < EPL; e += 2) {
        const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(kp + e));
        s += qv[e] * kk.x + qv[e + 1] * kk.y;
    }
    s = wsum(s);
    const float mn = fmaxf(m, s);
    const float a = __expf(m - mn), pe = __expf(s - mn);
    l = l * a + pe;
#pragma unroll
    for (int e = 0; e < EPL; e += 2) {
        const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(vp + e));
        acc[e] = acc[e] * a + pe * vv.x;
        acc[e + 1] = acc[e + 1] * a + pe * vv.y;
    }
    m = mn;
}

// Block attention: every query row of the block sees the context cache positions [max(ctx_lo, qpos - window + 1), ctx_end) and ALL rows of the block (no causal mask).
// grid (kv heads, block rows), block (32 lanes, query heads per kv head); hd = 128.  The block's own keys sit in (bk, bv) [kvh][blk][hd] at slot position % blk.
__global__ void k_dfl_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, int cap, const __half* __restrict__ bk, const __half* __restrict__ bv, int blk,
                           float* __restrict__ out, int H, int KVH, int hd, int ctx_lo, int ctx_end, int window, int pos0, float scale) {
    constexpr int EPL = 4;
    const int kvh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x, hh = kvh * (H / KVH) + threadIdx.y;
    const int qpos = pos0 + t;
    const float* qp = q + (static_cast<size_t>(t) * H + hh) * hd + lane * EPL;
    float qv[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) { qv[e] = qp[e] * scale; acc[e] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int lo = max(ctx_lo, window > 0 ? qpos - window + 1 : 0);
    const __half* kb = kc + static_cast<size_t>(kvh) * cap * hd + lane * EPL;
    const __half* vb = vc + static_cast<size_t>(kvh) * cap * hd + lane * EPL;
    for (int p = lo; p < ctx_end; ++p) {
        const size_t off = static_cast<size_t>(p % cap) * hd;
        att_key<EPL>(qv, acc, m, l, kb + off, vb + off);
    }
    const __half* bkb = bk + static_cast<size_t>(kvh) * blk * hd + lane * EPL;
    const __half* bvb = bv + static_cast<size_t>(kvh) * blk * hd + lane * EPL;
    for (int j = 0; j < blk; ++j) {
        const size_t off = static_cast<size_t>((pos0 + j) % blk) * hd;
        att_key<EPL>(qv, acc, m, l, bkb + off, bvb + off);
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    float* o = out + (static_cast<size_t>(t) * H + hh) * hd + lane * EPL;
#pragma unroll
    for (int e = 0; e < EPL; ++e) o[e] = acc[e] * inv;
}

// the K best logits of every row, best first (ties: lower id first): K rounds of "the best one below the previous pick"
__global__ void k_dfl_topk(const float* __restrict__ lg, int V, int K, int* __restrict__ ids, float* __restrict__ vals) {
    const float* x = lg + static_cast<size_t>(blockIdx.x) * V;
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float pv = INFINITY;
    int pi = -1;
    for (int r = 0; r < K; ++r) {
        float bv = -INFINITY;
        int bi = -1;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            const float v = x[i];
            if ((v < pv || (v == pv && i > pi)) && v > bv) { bv = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wp] = bv; si[wp] = bi; }
        __syncthreads();
        if (threadIdx.x < 32) {
            bv = lane < nw ? sv[lane] : -INFINITY;
            bi = lane < nw ? si[lane] : -1;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sv[0] = bv; si[0] = bi; ids[blockIdx.x * K + r] = bi < 0 ? 0 : bi; vals[blockIdx.x * K + r] = bv; }
        }
        __syncthreads();
        pv = sv[0];
        pi = si[0];
        __syncthreads();
    }
}

__device__ __forceinline__ float q80_at(const uint8_t* row, int d) {
    const uint8_t* b = row + (d >> 5) * 34;
    const unsigned short h = *reinterpret_cast<const unsigned short*>(b);
    return __half2float(__ushort_as_half(h)) * static_cast<float>(reinterpret_cast<const int8_t*>(b + 2)[d & 31]);
}

// lattice[r][pred][k] = <next[cand[r][k]], prev[pred id] * gate[r]> + logit of candidate k of row r.   Row r is block position r + 1; its predecessor ids are the anchor (r = 0)
// or the candidates of row r - 1.  grid (rows, K predecessors), block 16 * 16: thread = (successor k, lane l) sums every 16th element of the rank.
__global__ void k_dfl_select(const uint8_t* __restrict__ prev, const uint8_t* __restrict__ next, const float* __restrict__ gate, const int* __restrict__ cand, const float* __restrict__ val,
                             int anchor, int K, int rank, float* __restrict__ lat) {
    const int r = blockIdx.x, pj = blockIdx.y;
    extern __shared__ float pg[];   // rank floats
    const size_t rowb = static_cast<size_t>(rank / 32) * 34;
    const int pid = r == 0 ? anchor : cand[(r - 1) * K + pj];
    for (int d = threadIdx.x; d < rank; d += blockDim.x) pg[d] = q80_at(prev + static_cast<size_t>(pid) * rowb, d) * gate[static_cast<size_t>(r) * rank + d];
    __syncthreads();
    const int k = threadIdx.x >> 4, lane = threadIdx.x & 15;
    if (k >= K) return;
    const uint8_t* nrow = next + static_cast<size_t>(cand[r * K + k]) * rowb;
    float s = 0.f;
    for (int d = lane; d < rank; d += 16) s += q80_at(nrow, d) * pg[d];
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, 16);
    if (lane == 0) lat[(static_cast<size_t>(r) * K + pj) * K + k] = s + val[r * K + k];
}

struct DW { void* p = nullptr; int type = 0, N = 0, K = 0; };
struct DL {
    DW q, k, v, o, gate, up, down, aconv, fconv;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *ffn_norm = nullptr, *abase = nullptr, *fbase = nullptr;
    __half *kc = nullptr, *vc = nullptr, *bk = nullptr, *bv = nullptr;
};

}  // namespace

struct DFlash::Impl {
    std::unique_ptr<GgufFile> f;
    const GgufFile* tgt = nullptr;
    int dev = 0, E = 0, V = 0, nl = 0, FF = 0, H = 0, KVH = 0, hd = 0, blk = 0, ksz = 0, gs = 0, G = 0, rank = 0, topk = 0, win = 0, cap = 0, mask_id = 0, CH = 256;
    float eps = 1e-5f, logit_scale = 0.f, softcap = 0.f;
    std::vector<int> taps;
    std::vector<DL> L;
    std::vector<DW> fc;   // one E x E matrix per tap (fc.weight cut along its input)
    DW sel_hidden, head;
    uint8_t *sel_prev = nullptr, *sel_next = nullptr;
    float *enc_norm = nullptr, *out_norm = nullptr, *freqs = nullptr;
    std::vector<void*> allocs;
    cudaStream_t st = nullptr;
    const TensorInfo* tok = nullptr;
    std::vector<float> mask_row, host_x;
    // device scratch
    float *x = nullptr, *xn = nullptr, *tmp = nullptr, *cin = nullptr, *dyn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *ffg = nullptr, *ffu = nullptr;
    float *tapbuf = nullptr, *acc = nullptr, *part = nullptr, *hh = nullptr, *kbuf = nullptr, *vbuf = nullptr;
    float *logits = nullptr, *gate = nullptr, *cval = nullptr, *lat = nullptr;
    int *pos = nullptr, *cid = nullptr;
    int end_ = 0, lo_ = 0;
    double inject_ms = 0, draft_ms = 0;
    bool dump = false;
    std::string dump_dir;
    // DFLASH_PROF=1: wall time per kind of work in draft() (the stream is synchronised at every mark), printed when the drafter is closed
    bool prof = std::getenv("DFLASH_PROF") != nullptr;
    std::map<std::string, double> pt;
    std::chrono::steady_clock::time_point plast;
    int pcalls = 0;
    void pm(const char* what) {
        if (!prof) return;
        cudaStreamSynchronize(st);
        const auto now = std::chrono::steady_clock::now();
        pt[what] += std::chrono::duration<double, std::milli>(now - plast).count();
        plast = now;
    }

    ~Impl() {
        if (prof && pcalls) for (auto& kv : pt) std::fprintf(stderr, "[dflash prof] %-10s %7.3f ms per round\n", kv.first.c_str(), kv.second / pcalls);
        for (void* a : allocs) cudaFree(a);
        if (st) cudaStreamDestroy(st);
    }
    template <class T> bool alloc(T*& p, size_t n, std::string& err) {
        CK(cudaMalloc(&p, n * sizeof(T)));
        allocs.push_back(p);
        return true;
    }
    bool upload(const TensorInfo* t, DW& w, std::string& err) {
        if (!t) { err = "a tensor is missing"; return false; }
        if (!type_supported(t->type)) { err = "tensor " + t->name + " has the unsupported type " + std::to_string(t->type); return false; }
        w.type = t->type; w.K = static_cast<int>(t->ne[0]); w.N = static_cast<int>(t->rows());
        CK(cudaMalloc(&w.p, t->bytes));
        allocs.push_back(w.p);
        const size_t step = 256u << 20;
        for (size_t off = 0; off < t->bytes; off += step) CK(cudaMemcpy(static_cast<uint8_t*>(w.p) + off, t->data + off, std::min<size_t>(step, t->bytes - off), cudaMemcpyHostToDevice));
        return true;
    }
    bool upload_f32(const TensorInfo* t, float*& out, std::string& err) {
        if (!t) { err = "a norm tensor is missing"; return false; }
        std::vector<float> h(t->elements());
        dequant_row(t->type, t->data, t->elements(), h.data());
        CK(cudaMalloc(&out, h.size() * 4));
        allocs.push_back(out);
        CK(cudaMemcpy(out, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }
    const TensorInfo* T(const std::string& n) const { return f->tensor(n); }

    bool load(const std::string& path, std::string& err) {
        f = GgufFile::open(path, err);
        if (!f) return false;
        if (f->str("general.architecture") != "dflash") { err = path + " is not a DFlash drafter (general.architecture = " + f->str("general.architecture") + ")"; return false; }
        const std::string a = "dflash.";
        nl = static_cast<int>(f->inum(a + "block_count", 0));
        FF = static_cast<int>(f->inum(a + "feed_forward_length", 0));
        H = static_cast<int>(f->inum(a + "attention.head_count", 0));
        KVH = static_cast<int>(f->inum(a + "attention.head_count_kv", 0));
        hd = static_cast<int>(f->inum(a + "attention.key_length", 0));
        blk = static_cast<int>(f->inum(a + "block_size", 0));
        ksz = static_cast<int>(f->inum(a + "conv_kernel_size", 0));
        gs = static_cast<int>(f->inum(a + "conv_group_size", 0));
        rank = static_cast<int>(f->inum(a + "selector_rank", 0));
        topk = static_cast<int>(f->inum(a + "selector_top_k", 0));
        win = static_cast<int>(f->inum(a + "attention.sliding_window", 0));
        eps = static_cast<float>(f->num(a + "attention.layer_norm_rms_epsilon", 1e-5));
        const float base = static_cast<float>(f->num(a + "rope.freq_base", 1e4));
        mask_id = static_cast<int>(f->inum("tokenizer.ggml.mask_token_id", -1));
        const std::vector<double>* tl = f->arr(a + "target_layers");
        const std::vector<double>* pat = f->arr(a + "attention.sliding_window_pattern");
        if (f->inum(a + "embedding_length", 0) != E) { err = "this drafter is " + std::to_string(f->inum(a + "embedding_length", 0)) + " wide, the model " + std::to_string(E); return false; }
        if (nl <= 0 || FF <= 0 || H <= 0 || KVH <= 0 || hd != 128 || blk < 2 || blk > MAX_COLS || rank <= 0 || topk != 16 || rank % 32 != 0 || !tl || tl->empty() || mask_id < 0 || ksz <= 0 || gs <= 0 || E % gs != 0) {
            err = "the drafter file lacks its shape (this build takes head size 128, a block of up to 16 rows, selector top-k 16)";
            return false;
        }
        if (H % KVH != 0 || H / KVH > 32) { err = "unsupported head counts"; return false; }
        if (f->str(a + "attention.causal") == "true" || (f->has(a + "attention.causal") && f->num(a + "attention.causal", 0) != 0)) { err = "a causal drafter is not supported"; return false; }
        if (f->has(a + "hyper_connection.count") || f->has("lilicorr.hidden_size") || T("markov_w1.weight")) { err = "only the plain DFlash2 drafter (selector) is supported"; return false; }
        if (!T("selector_hidden.weight")) { err = "this is not a DFlash2 drafter (no selector_hidden.weight)"; return false; }
        if (win <= 0 || !pat) { err = "the drafter has no sliding window (full attention is not supported)"; return false; }
        for (double p : *pat) if (p == 0.0) { err = "a drafter layer with full attention is not supported"; return false; }
        for (double t : *tl) taps.push_back(static_cast<int>(t));
        G = E / gs;
        cap = win + 2 * blk + 64;
        tok = tgt->tensor("token_embd.weight");
        if (!tok) { err = "the target has no token_embd.weight"; return false; }
        if (static_cast<int>(tok->ne[1]) != V || static_cast<int>(tok->ne[0]) != E) { err = "the target's embedding table does not match the drafter's vocabulary"; return false; }

        CK(cudaSetDevice(dev));
        CK(cudaStreamCreate(&st));
        // weights
        L.resize(static_cast<size_t>(nl));
        for (int i = 0; i < nl; ++i) {
            DL& l = L[static_cast<size_t>(i)];
            const std::string b = "blk." + std::to_string(i) + ".";
            if (!upload(T(b + "attn_q.weight"), l.q, err) || !upload(T(b + "attn_k.weight"), l.k, err) || !upload(T(b + "attn_v.weight"), l.v, err) || !upload(T(b + "attn_output.weight"), l.o, err) ||
                !upload(T(b + "ffn_gate.weight"), l.gate, err) || !upload(T(b + "ffn_up.weight"), l.up, err) || !upload(T(b + "ffn_down.weight"), l.down, err) ||
                !upload(T(b + "attn_conv_proj.weight"), l.aconv, err) || !upload(T(b + "ffn_conv_proj.weight"), l.fconv, err) ||
                !upload_f32(T(b + "attn_norm.weight"), l.attn_norm, err) || !upload_f32(T(b + "attn_q_norm.weight"), l.q_norm, err) || !upload_f32(T(b + "attn_k_norm.weight"), l.k_norm, err) ||
                !upload_f32(T(b + "ffn_norm.weight"), l.ffn_norm, err) || !upload_f32(T(b + "attn_conv_base"), l.abase, err) || !upload_f32(T(b + "ffn_conv_base"), l.fbase, err)) { err = "layer " + std::to_string(i) + ": " + err; return false; }
            if (l.q.K != E || l.q.N != H * hd || l.k.N != KVH * hd || l.v.N != KVH * hd || l.o.K != H * hd || l.o.N != E || l.gate.N != FF || l.down.K != FF || l.aconv.N != 2 * ksz * G || l.aconv.K != E || l.fconv.N != 2 * ksz * G) {
                err = "layer " + std::to_string(i) + ": the weights do not have the expected shape";
                return false;
            }
            if (static_cast<int>(T(b + "attn_conv_base")->elements()) != 2 * ksz * E) { err = "layer " + std::to_string(i) + ": conv base shape"; return false; }
            const size_t n = static_cast<size_t>(KVH) * cap * hd, nb = static_cast<size_t>(KVH) * blk * hd;
            if (!alloc(l.kc, n, err) || !alloc(l.vc, n, err) || !alloc(l.bk, nb, err) || !alloc(l.bv, nb, err)) return false;
            CK(cudaMemset(l.kc, 0, n * 2)); CK(cudaMemset(l.vc, 0, n * 2));
        }
        // fc: [taps * E -> E] cut into one E x E matrix per tap (rows stay contiguous: a tap's part of a row is a run of whole quantization blocks)
        {
            const TensorInfo* t = T("fc.weight");
            if (!t || !type_supported(t->type) || static_cast<int>(t->ne[0]) != static_cast<int>(taps.size()) * E || static_cast<int>(t->ne[1]) != E) { err = "fc.weight does not have the expected shape"; return false; }
            const size_t rb = type_row_bytes(t->type, static_cast<uint64_t>(E)), full = type_row_bytes(t->type, t->ne[0]);
            std::vector<uint8_t> h(rb * static_cast<size_t>(E));
            fc.resize(taps.size());
            for (size_t k = 0; k < taps.size(); ++k) {
                for (int r = 0; r < E; ++r) std::memcpy(h.data() + static_cast<size_t>(r) * rb, t->data + static_cast<size_t>(r) * full + k * rb, rb);
                fc[k].type = t->type; fc[k].K = E; fc[k].N = E;
                CK(cudaMalloc(&fc[k].p, h.size()));
                allocs.push_back(fc[k].p);
                CK(cudaMemcpy(fc[k].p, h.data(), h.size(), cudaMemcpyHostToDevice));
            }
        }
        if (!upload_f32(T("enc.output_norm.weight"), enc_norm, err) || !upload_f32(T("output_norm.weight"), out_norm, err) || !upload(T("selector_hidden.weight"), sel_hidden, err)) return false;
        for (const char* nm : {"selector_predecessor.weight", "selector_successor.weight"}) {
            const TensorInfo* t = T(nm);
            if (!t || t->type != T_Q8_0 || static_cast<int>(t->ne[0]) != rank || static_cast<int>(t->ne[1]) != V) { err = std::string(nm) + " is missing, not Q8_0 or not rank x vocabulary"; return false; }
            uint8_t*& dst = std::strcmp(nm, "selector_predecessor.weight") == 0 ? sel_prev : sel_next;
            CK(cudaMalloc(&dst, t->bytes));
            allocs.push_back(dst);
            const size_t step = 256u << 20;
            for (size_t off = 0; off < t->bytes; off += step) CK(cudaMemcpy(dst + off, t->data + off, std::min<size_t>(step, t->bytes - off), cudaMemcpyHostToDevice));
        }
        if (sel_hidden.K != E || sel_hidden.N != rank) { err = "selector_hidden.weight shape"; return false; }
        // the target's output matrix: the drafter's logits come from it
        const TensorInfo* ht = tgt->tensor("output.weight") ? tgt->tensor("output.weight") : tgt->tensor("token_embd.weight");
        if (!upload(ht, head, err)) { err = "the target's output matrix: " + err; return false; }
        if (head.K != E || head.N != V) { err = "the target's output matrix does not match the vocabulary"; return false; }
        // llama.cpp feeds the drafter's raw head logits to the selector (its GGUF has no logit_scale / softcap keys); DFLASH_LOGIT_SCALE=1 puts the target's own output transform on them
        if (const char* ls = std::getenv("DFLASH_LOGIT_SCALE")) {
            if (std::atoi(ls) != 0) {
                logit_scale = static_cast<float>(tgt->num("muse-glimmer.logit_scale", 1.0));
                softcap = static_cast<float>(tgt->num("muse-glimmer.final_logit_softcapping", 0.0));
            }
        }
        // rope table (NEOX): freqs[i] = base^(-2i/hd)
        {
            std::vector<float> fr(static_cast<size_t>(hd / 2));
            for (int i = 0; i < hd / 2; ++i) fr[i] = std::pow(base, -2.0f * i / hd);
            CK(cudaMalloc(&freqs, fr.size() * 4));
            allocs.push_back(freqs);
            CK(cudaMemcpy(freqs, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
        }
        // scratch
        const size_t R = static_cast<size_t>(blk), C = static_cast<size_t>(CH);
        if (!alloc(x, R * E, err) || !alloc(xn, R * E, err) || !alloc(tmp, R * E, err) || !alloc(cin, R * E, err) || !alloc(dyn, R * 2 * ksz * G, err) || !alloc(q, R * H * hd, err) || !alloc(k, R * KVH * hd, err) ||
            !alloc(v, R * KVH * hd, err) || !alloc(att, R * H * hd, err) || !alloc(ffg, R * FF, err) || !alloc(ffu, R * FF, err)) return false;
        if (!alloc(tapbuf, C * E, err) || !alloc(acc, C * E, err) || !alloc(part, C * E, err) || !alloc(hh, C * E, err) || !alloc(kbuf, C * KVH * hd, err) || !alloc(vbuf, C * KVH * hd, err)) return false;
        const size_t rows = R - 1;
        if (!alloc(logits, rows * V, err) || !alloc(gate, rows * rank, err) || !alloc(cval, rows * topk, err) || !alloc(lat, rows * topk * topk, err) || !alloc(cid, rows * topk, err) || !alloc(pos, std::max(C, R), err)) return false;
        mask_row.resize(static_cast<size_t>(E));
        embed_row(mask_id, mask_row.data());
        host_x.resize(R * E);
        if (const char* d = std::getenv("DFLASH_DUMP")) { dump = true; dump_dir = d; }
        return true;
    }

    // the target's raw embedding row (Muse's own input norm is NOT applied: the drafter was made for the plain table); DFLASH_EMBED_NORM=1 applies it
    void embed_row(int id, float* out) const {
        dequant_row(tok->type, tok->data + static_cast<size_t>(id) * tok->row_bytes(), static_cast<uint64_t>(E), out);
        static const bool nrm = std::getenv("DFLASH_EMBED_NORM") != nullptr && std::atoi(std::getenv("DFLASH_EMBED_NORM")) != 0;
        if (nrm) {
            double ss = 0;
            for (int j = 0; j < E; ++j) ss += static_cast<double>(out[j]) * out[j];
            const float r = 1.f / std::sqrt(static_cast<float>(ss / E) + 1e-5f);
            for (int j = 0; j < E; ++j) out[j] *= r;
        }
    }

    void dump_f(const char* name, const float* d, size_t n) {
        if (!dump) return;
        cudaStreamSynchronize(st);
        std::vector<float> h(n);
        cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
        FILE* fo = std::fopen((dump_dir + "/" + name).c_str(), "wb");
        if (fo) { std::fwrite(h.data(), 4, n, fo); std::fclose(fo); }
    }
    void dump_i(const char* name, const int* d, size_t n) {
        if (!dump) return;
        cudaStreamSynchronize(st);
        std::vector<int> h(n);
        cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost);
        FILE* fo = std::fopen((dump_dir + "/" + name).c_str(), "wb");
        if (fo) { std::fwrite(h.data(), 4, n, fo); std::fclose(fo); }
    }

    void conv(const float* in, const float* dy, const float* base, float* out, int rows, int side) {
        k_dfl_conv<<<dim3((E + 255) / 256, rows), 256, 0, st>>>(in, dy, base, out, E, gs, G, ksz, 2 * ksz * G, side);
    }
    void mm(const DW& w, const float* in, float* out, int cols) { launch_mmvq(w.type, w.p, w.N, w.K, nullptr, in, out, cols, st); }

    bool inject(const float* const* rows, int n, int pos0, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaSetDevice(dev));
        std::vector<int> ph;
        for (int c0 = 0; c0 < n; c0 += CH) {
            const int m = std::min(CH, n - c0);
            ph.resize(static_cast<size_t>(m));
            for (int i = 0; i < m; ++i) ph[i] = pos0 + c0 + i;
            CK(cudaMemcpyAsync(pos, ph.data(), static_cast<size_t>(m) * 4, cudaMemcpyHostToDevice, st));
            for (size_t k = 0; k < taps.size(); ++k) {
                CK(cudaMemcpyAsync(tapbuf, rows[k] + static_cast<size_t>(c0) * E, static_cast<size_t>(m) * E * 4, cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));   // tapbuf is reused by the next tap
                mm(fc[k], tapbuf, k == 0 ? acc : part, m);
                if (k > 0) launch_add(acc, part, static_cast<size_t>(m) * E, st);
            }
            launch_rms(acc, enc_norm, nullptr, hh, m, E, eps, st);
            if (c0 == 0) dump_f("inject_h", hh, static_cast<size_t>(std::min(m, 8)) * E);
            for (int il = 0; il < nl; ++il) {
                DL& l = L[static_cast<size_t>(il)];
                mm(l.k, hh, kbuf, m);
                mm(l.v, hh, vbuf, m);
                launch_kvstore(kbuf, vbuf, m, KVH, hd, l.k_norm, false, eps, pos, freqs, 1, l.kc, l.vc, cap, st);
            }
            CK(cudaStreamSynchronize(st));
        }
        CK(cudaGetLastError());
        if (pos0 != end_) lo_ = pos0 > end_ ? pos0 : std::min(lo_, pos0);
        if (end_ == 0 && pos0 == 0) lo_ = 0;
        end_ = pos0 + n;
        inject_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool draft(int id_last, int want, float min_p, std::vector<int>& out, std::vector<float>* conf, std::string& err) {
        out.clear();
        if (conf) conf->clear();
        want = std::min(want, blk - 1);
        if (want <= 0 || end_ <= 0 || id_last < 0 || id_last >= V) return true;
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaSetDevice(dev));
        const int pos0 = end_, rows = blk - 1;
        embed_row(id_last, host_x.data());
        for (int j = 1; j < blk; ++j) std::memcpy(host_x.data() + static_cast<size_t>(j) * E, mask_row.data(), static_cast<size_t>(E) * 4);
        std::vector<int> ph(static_cast<size_t>(blk));
        for (int j = 0; j < blk; ++j) ph[j] = pos0 + j;
        CK(cudaMemcpyAsync(x, host_x.data(), static_cast<size_t>(blk) * E * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos, ph.data(), static_cast<size_t>(blk) * 4, cudaMemcpyHostToDevice, st));
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        if (prof) { cudaStreamSynchronize(st); plast = std::chrono::steady_clock::now(); ++pcalls; }
        for (int il = 0; il < nl; ++il) {
            DL& l = L[static_cast<size_t>(il)];
            launch_rms(x, l.attn_norm, nullptr, xn, blk, E, eps, st);
            mm(l.aconv, xn, dyn, blk);
            pm("convproj");
            conv(xn, dyn, l.abase, cin, blk, 0);
            pm("elementwise");
            mm(l.q, cin, q, blk);
            mm(l.k, cin, k, blk);
            mm(l.v, cin, v, blk);
            pm("qkv");
            if (dump && il == 0) {
                dump_f("l0_xn", xn, static_cast<size_t>(blk) * E); dump_f("l0_dyn", dyn, static_cast<size_t>(blk) * 2 * ksz * G); dump_f("l0_cin", cin, static_cast<size_t>(blk) * E);
                dump_f("l0_q_raw", q, static_cast<size_t>(blk) * H * hd); dump_f("l0_k_raw", k, static_cast<size_t>(blk) * KVH * hd); dump_f("l0_v", v, static_cast<size_t>(blk) * KVH * hd);
            }
            launch_qprep(q, blk, H, hd, l.q_norm, eps, pos, freqs, 1, st);
            launch_kvstore(k, v, blk, KVH, hd, l.k_norm, false, eps, pos, freqs, 1, l.bk, l.bv, blk, st);
            pm("rope");
            k_dfl_attn<<<dim3(KVH, blk), dim3(32, H / KVH), 0, st>>>(q, l.kc, l.vc, cap, l.bk, l.bv, blk, att, H, KVH, hd, lo_, end_, win, pos0, scale);
            pm("attention");
            if (dump && il == 0) { dump_f("l0_q", q, static_cast<size_t>(blk) * H * hd); dump_f("l0_att", att, static_cast<size_t>(blk) * H * hd); }
            mm(l.o, att, tmp, blk);
            pm("o");
            if (dump && il == 0) dump_f("l0_o", tmp, static_cast<size_t>(blk) * E);
            conv(tmp, dyn, l.abase, cin, blk, 1);
            launch_add(x, cin, static_cast<size_t>(blk) * E, st);
            pm("elementwise");
            if (dump && il == 0) dump_f("l0_xa", x, static_cast<size_t>(blk) * E);
            launch_rms(x, l.ffn_norm, nullptr, xn, blk, E, eps, st);
            mm(l.fconv, xn, dyn, blk);
            pm("convproj");
            conv(xn, dyn, l.fbase, cin, blk, 0);
            pm("elementwise");
            mm(l.gate, cin, ffg, blk);
            mm(l.up, cin, ffu, blk);
            pm("gateup");
            if (dump && il == 0) { dump_f("l0_fdyn", dyn, static_cast<size_t>(blk) * 2 * ksz * G); dump_f("l0_fcin", cin, static_cast<size_t>(blk) * E); dump_f("l0_g", ffg, static_cast<size_t>(blk) * FF); dump_f("l0_u", ffu, static_cast<size_t>(blk) * FF); }
            launch_geglu(ffg, ffu, ffg, static_cast<size_t>(blk) * FF, false, st);
            pm("elementwise");
            mm(l.down, ffg, tmp, blk);
            pm("down");
            if (dump && il == 0) dump_f("l0_down", tmp, static_cast<size_t>(blk) * E);
            conv(tmp, dyn, l.fbase, cin, blk, 1);
            launch_add(x, cin, static_cast<size_t>(blk) * E, st);
            pm("elementwise");
            if (dump) { char nm[32]; std::snprintf(nm, sizeof nm, "x_l%d", il); dump_f(nm, x, static_cast<size_t>(blk) * E); }
        }
        launch_rms(x, out_norm, nullptr, xn, blk, E, eps, st);
        dump_f("hn", xn, static_cast<size_t>(blk) * E);
        // block rows 1.. : logits through the target's head, the 16 best candidates, the gate, the lattice
        pm("elementwise");
        mm(head, xn + E, logits, rows);
        pm("head");
        if (logit_scale != 0.f || softcap != 0.f) launch_softcap(logits, static_cast<size_t>(rows) * V, logit_scale != 0.f ? logit_scale : 1.f, softcap, st);
        k_dfl_topk<<<rows, 1024, 0, st>>>(logits, V, topk, cid, cval);
        pm("topk");
        mm(sel_hidden, xn + E, gate, rows);
        k_dfl_select<<<dim3(rows, topk), 256, static_cast<size_t>(rank) * 4, st>>>(sel_prev, sel_next, gate, cid, cval, id_last, topk, rank, lat);
        pm("select");
        std::vector<int> hc(static_cast<size_t>(rows) * topk);
        std::vector<float> hl(static_cast<size_t>(rows) * topk * topk);
        CK(cudaMemcpyAsync(hc.data(), cid, hc.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hl.data(), lat, hl.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        dump_f("lat", lat, hl.size());
        dump_i("cand", cid, hc.size());
        dump_f("cval", cval, static_cast<size_t>(rows) * topk);
        int pred = 0;
        for (int i = 1; i <= want; ++i) {
            const int r = i - 1;
            const float* sc = hl.data() + (static_cast<size_t>(r) * topk + pred) * topk;
            int best = 0;
            for (int j = 1; j < topk; ++j) if (sc[j] > sc[best]) best = j;
            double z = 0;
            for (int j = 0; j < topk; ++j) z += std::exp(static_cast<double>(sc[j]) - sc[best]);
            const float p = static_cast<float>(1.0 / z);
            if (p < min_p) break;
            out.push_back(hc[static_cast<size_t>(r) * topk + best]);
            if (conf) conf->push_back(p);
            pred = best;
        }
        draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
};

DFlash::DFlash() : p_(new Impl) {}
DFlash::~DFlash() = default;

std::unique_ptr<DFlash> DFlash::create(const std::string& path, const GgufFile& target, int n_embd, int n_vocab, int gpu, std::string& err) {
    std::unique_ptr<DFlash> d(new DFlash);
    d->p_->tgt = &target;
    d->p_->dev = gpu;
    d->p_->E = n_embd;
    d->p_->V = n_vocab;
    if (!d->p_->load(path, err)) return nullptr;
    return d;
}
const std::vector<int>& DFlash::taps() const { return p_->taps; }
int DFlash::block() const { return p_->blk; }
int DFlash::window() const { return p_->win; }
int DFlash::device() const { return p_->dev; }
int DFlash::end() const { return p_->end_; }
void DFlash::rollback(int end) { if (end < p_->end_) p_->end_ = std::max(0, end); if (p_->lo_ > p_->end_) p_->lo_ = p_->end_; }
double DFlash::last_inject_ms() const { return p_->inject_ms; }
double DFlash::last_draft_ms() const { return p_->draft_ms; }
bool DFlash::inject(const float* const* rows, int n, int pos0, std::string& err) { return p_->inject(rows, n, pos0, err); }
bool DFlash::draft(int id_last, int want, float min_p, std::vector<int>& out, std::vector<float>* conf, std::string& err) { return p_->draft(id_last, want, min_p, out, conf, err); }
std::string DFlash::describe() const {
    std::string s = "dflash2 " + std::to_string(p_->nl) + " layers, block " + std::to_string(p_->blk) + ", window " + std::to_string(p_->win) + ", taps";
    for (int t : p_->taps) s += " " + std::to_string(t);
    return s + ", GPU " + std::to_string(p_->dev);
}

}  // namespace strata::gemma
