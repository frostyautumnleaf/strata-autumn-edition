// q3_engine.cu - see q3_engine.hpp
#include "q3_engine.hpp"
#include "q3_kernels.cuh"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

namespace strata::qwen3vl {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void cud(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(e, &s);
        throw std::runtime_error(std::string(what) + ": " + (s ? s : "driver error"));
    }
}
void ckb(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) e));
}
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// hands out 256-byte aligned pieces of one allocation; a first pass with no memory only counts
struct Arena {
    char* base = nullptr;
    size_t used = 0;
    template <class T> T* take(size_t n) {
        T* p = reinterpret_cast<T*>(base + used);
        used += align_up(n * sizeof(T), 256);
        return base ? p : nullptr;
    }
};

struct LayerW {
    uint4 *qkv = nullptr, *o = nullptr, *gu = nullptr, *down = nullptr;
    float *s_qkv = nullptr, *s_o = nullptr, *s_gu = nullptr, *s_down = nullptr;
    float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

constexpr size_t STAGE = size_t(16) << 20;          // one upload
constexpr size_t SCALES = size_t(256) << 10;        // and the row scales made for it
constexpr unsigned RELEASE = 0x3fffffffu;           // a flag value no wait is beyond: lets every card run out after an error

struct Card {
    int i = 0, dev = 0, sms = 0;
    Share sh;
    int H = 0, F = 0, head_rows = 0;
    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;

    char* w_mem = nullptr;
    char* c_mem = nullptr;
    size_t w_bytes = 0, c_bytes = 0;
    std::vector<LayerW> L;
    uint4* head = nullptr;
    float *s_head = nullptr, *norm = nullptr;

    std::vector<__half*> K, V;
    float *R = nullptr, *X = nullptr, *Y = nullptr, *own = nullptr, *Q = nullptr, *P = nullptr, *S = nullptr, *rc = nullptr, *rs = nullptr, *ds = nullptr;
    float2* M = nullptr;
    __half *X16 = nullptr, *Q16 = nullptr;
    int* ds_row = nullptr;
    char* scratch = nullptr;                        // the prompt path's f16 weights, or its scores and probabilities
    size_t scratch_bytes = 0;

    float* share[2] = {nullptr, nullptr};           // page-locked: this card's part of a sum [chunk][hidden], two in turn
    unsigned seq = 0;

    std::thread th;
    std::exception_ptr err;
    std::map<std::string, double> prof;
    double t0 = 0;
};

}  // namespace

struct EngineState {
    const Model& m;
    Options o;
    std::vector<std::unique_ptr<Card>> cards;
    int cap = 0;                                    // positions of the cache
    bool loaded = false;
    // A dry run of one layer in which every card keeps to itself.  CUDA and cuBLAS load a kernel at its first launch, and that waits for all work of the card (and
    // holds a lock of the whole process): met while a card waits for another one's share, it would never return.  So each shape runs once like this first.
    bool solo = false;
    std::vector<std::pair<int, int>> warm;           // (tokens, positions) of the prompt chunks that did; tokens 0: the decode windows

    unsigned* flags = nullptr;                      // page-locked, one cache line a card
    float* emb = nullptr;                           // page-locked [chunk][hidden]
    float *rc = nullptr, *rs = nullptr;             // page-locked [chunk][64]
    float* logits = nullptr;                        // page-locked [MAX_T][vocab]
    int next_rope = 0, prompt_n = 0;
    std::vector<double> freq;

    // one job for all card threads
    std::function<void(Card&)> job;
    std::atomic<unsigned> gen{0};
    std::atomic<int> left{0};
    bool stop = false;

    EngineState(const Model& m_, const Options& o_) : m(m_), o(o_) {}

    void loop(Card& c) {
        unsigned seen = 0;
        while (true) {
            gen.wait(seen);
            seen = gen.load();
            if (stop) return;
            try {
                ck(cudaSetDevice(c.dev), "select card");
                job(c);
            } catch (...) {
                c.err = std::current_exception();
                if (flags)
                    for (size_t k = 0; k < cards.size(); ++k) __atomic_store_n(&flags[k * 32], RELEASE, __ATOMIC_SEQ_CST);
            }
            if (left.fetch_sub(1) == 1) left.notify_all();
        }
    }

    void all(std::function<void(Card&)> f) {
        job = std::move(f);
        left = (int) cards.size();
        gen.fetch_add(1);
        gen.notify_all();
        for (int l = left.load(); l != 0; l = left.load()) left.wait(l);
        for (auto& c : cards)
            if (c->err) std::rethrow_exception(c->err);
    }

    void tick(Card& c, const char* what) {
        if (!o.profile) return;
        cudaStreamSynchronize(c.st);
        const double t = now_ms();
        c.prof[what] += t - c.t0;
        c.t0 = now_ms();
    }

    // ---- the sum over the cards ----
    float* host_share(Card& c) { return cards.size() > 1 ? c.share[(c.seq + 1) & 1] : nullptr; }
    void publish(Card& c) {
        if (solo) return;
        ++c.seq;
        if (cards.size() > 1) cud(cuStreamWriteValue32((CUstream) c.st, (CUdeviceptr) &flags[c.i * 32], c.seq, 0), "share flag");
    }
    size_t layers() const { return solo ? 1 : m.layers.size(); }
    Parts gather(Card& c, bool half = false) {
        Parts p{};
        p.own = solo ? 0 : c.i;
        p.half = half;
        if (solo) {
            p.n = 1;
            p.p[0] = c.own;
            return p;
        }
        p.n = (int) cards.size();
        for (auto& d : cards) {
            if (d->i != c.i) cud(cuStreamWaitValue32((CUstream) c.st, (CUdeviceptr) &flags[d->i * 32], c.seq, CU_STREAM_WAIT_VALUE_GEQ), "share wait");
            p.p[d->i] = d->i == c.i ? c.own : d->share[c.seq & 1];
        }
        return p;
    }

    // ---- steps ----
    void gemv(Card& c, const uint4* W, const float* scale, const float* X, int K, int rows, float* out, int ldo, float* out2, int ld2, int T) {
        const dim3 g(rows / TILE), b(GEMV_WARPS * 32);
        const float4* x = reinterpret_cast<const float4*>(X);
        switch (T) {
            case 1: gemv_k<1><<<g, b, 0, c.st>>>(W, scale, x, K, K, out, ldo, out2, ld2); break;
            case 2: gemv_k<2><<<g, b, 0, c.st>>>(W, scale, x, K, K, out, ldo, out2, ld2); break;
            case 3: gemv_k<3><<<g, b, 0, c.st>>>(W, scale, x, K, K, out, ldo, out2, ld2); break;
            case 4: gemv_k<4><<<g, b, 0, c.st>>>(W, scale, x, K, K, out, ldo, out2, ld2); break;
            case 8: gemv_k<8><<<g, b, 0, c.st>>>(W, scale, x, K, K, out, ldo, out2, ld2); break;
            default: throw std::runtime_error("gemv: window size");
        }
    }
    void norm(Card& c, float* R, const Parts& p, const float* w, float* X, int T) {
        norm_k<<<T, 512, 0, c.st>>>(R, p, w, X, m.hidden, m.eps, m.rot);
    }

    // out[T][rows] = X . W^T through cuBLAS.  With `scale` the result is finished as this card's share of a sum; without, the next kernel applies the row scales and c.S
    void gemm(Card& c, const uint4* W, const float* scale, int K, int rows, int T, float* out) {
        half_k<<<T, 512, 0, c.st>>>(c.X, c.X16, c.S, K);
        const int step = std::max(1, (int) (c.scratch_bytes / ((size_t) K * 2) / TILE)) * TILE;
        const float one = 1.f, zero = 0.f;
        for (int r = 0; r < rows; r += step) {
            const int n = std::min(step, rows - r);
            expand_k<<<n / TILE, 256, 0, c.st>>>(W + (size_t) r * K / 16, reinterpret_cast<half4_t*>(c.scratch), K);
            ckb(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, T, K, &one, c.scratch, CUDA_R_16F, K, c.X16, CUDA_R_16F, K, &zero, out + r, CUDA_R_32F, rows,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "prompt product");
        }
        if (scale) scale_k<<<dim3((rows + 1023) / 1024, T), 256, 0, c.st>>>(out, scale, c.S, rows, reinterpret_cast<__half*>(host_share(c)));
    }

    void logits_of(Card& c, float* R, const Parts& p, int T) {
        norm(c, R, p, c.norm, c.X, T);
        gemv(c, c.head, c.s_head, c.X, m.hidden, c.head_rows, c.Y, c.head_rows, logits + (size_t) c.sh.t0 * TILE, m.vocab, T);
        tick(c, "head");
    }

    // T is 1, 2, 3, 4 or 8
    void run_window(Card& c, int T, int pos) {
        const int N = m.hidden, H = c.H, F = c.F, nseg = (pos + T + SEG - 1) / SEG;
        c.t0 = now_ms();
        ck(cudaMemcpyAsync(c.R, emb, (size_t) T * N * 4, cudaMemcpyHostToDevice, c.st), "embeddings");
        ck(cudaMemcpyAsync(c.rc, rc, (size_t) T * 64 * 4, cudaMemcpyHostToDevice, c.st), "rope");
        ck(cudaMemcpyAsync(c.rs, rs, (size_t) T * 64 * 4, cudaMemcpyHostToDevice, c.st), "rope");
        Parts parts{};
        for (size_t l = 0; l < layers(); ++l) {
            const LayerW& W = c.L[l];
            norm(c, c.R, parts, W.in_norm, c.X, T);
            tick(c, "norm");
            gemv(c, W.qkv, W.s_qkv, c.X, N, H * 10 * HEAD_DIM, c.Y, H * 10 * HEAD_DIM, nullptr, 0, T);
            tick(c, "qkv");
            qkv_k<float><<<dim3(H * 9, T), HEAD_DIM, 0, c.st>>>(c.Y, H, T, W.q_norm, W.k_norm, c.rc, c.rs, m.eps, c.Q, c.K[l], c.V[l], cap, pos, nullptr, nullptr);
            attn_k<<<H * nseg, SEG, 0, c.st>>>(c.Q, T, c.K[l], c.V[l], cap, pos, T, nseg, c.P, c.M);
            join_k<<<dim3(H, T), SEG, 0, c.st>>>(c.P, c.M, H, T, nseg, c.X, m.rot);
            tick(c, "attention");
            gemv(c, W.o, W.s_o, c.X, H * 8 * HEAD_DIM, N, c.own, N, host_share(c), N, T);
            tick(c, "o");
            publish(c);
            parts = gather(c);
            tick(c, "wait");
            norm(c, c.R, parts, W.post_norm, c.X, T);
            tick(c, "norm");
            gemv(c, W.gu, W.s_gu, c.X, N, 2 * F, c.Y, 2 * F, nullptr, 0, T);
            tick(c, "gate/up");
            swiglu_k<<<dim3((F + SW - 1) / SW, T), 256, 0, c.st>>>(c.Y, c.X, F, m.rot, nullptr, nullptr);
            tick(c, "swiglu");
            gemv(c, W.down, W.s_down, c.X, F, N, c.own, N, host_share(c), N, T);
            tick(c, "down");
            publish(c);
            parts = gather(c);
            tick(c, "wait");
        }
        logits_of(c, c.R, parts, T);
        ck(cudaStreamSynchronize(c.st), "decode");
    }

    // visual rows [v0, v1) of the prompt are in this chunk
    void run_chunk(Card& c, const Prompt& p, int pos, int T, int v0, int v1, bool last) {
        const int N = m.hidden, H = c.H, F = c.F;
        c.t0 = now_ms();
        ck(cudaMemcpyAsync(c.R, emb, (size_t) T * N * 4, cudaMemcpyHostToDevice, c.st), "embeddings");
        ck(cudaMemcpyAsync(c.rc, rc, (size_t) T * 64 * 4, cudaMemcpyHostToDevice, c.st), "rope");
        ck(cudaMemcpyAsync(c.rs, rs, (size_t) T * 64 * 4, cudaMemcpyHostToDevice, c.st), "rope");
        std::vector<int> rows;
        for (int v = v0; v < v1; ++v) rows.push_back(p.visual_row[v] - pos);
        if (!rows.empty() && p.deepstack > 0) ck(cudaMemcpy(c.ds_row, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "picture rows");
        const float root = 0.08838834764831845f, one = 1.f, zero = 0.f;
        const int qmax = std::max(1, std::min(T, (int) (c.scratch_bytes / ((size_t) 8 * (pos + T) * 6))));     // tokens whose scores and probabilities fit
        Parts parts{};
        for (size_t l = 0; l < layers(); ++l) {
            const LayerW& W = c.L[l];
            norm(c, c.R, parts, W.in_norm, c.X, T);
            tick(c, "prompt norm");
            gemm(c, W.qkv, nullptr, N, H * 10 * HEAD_DIM, T, c.Y);
            tick(c, "prompt qkv");
            qkv_k<__half><<<dim3(H * 9, T), HEAD_DIM, 0, c.st>>>(c.Y, H, T, W.q_norm, W.k_norm, c.rc, c.rs, m.eps, c.Q16, c.K[l], c.V[l], cap, pos, W.s_qkv, c.S);
            for (int h = 0; h < H; ++h) {
                const __half* K = c.K[l] + (size_t) h * cap * HEAD_DIM;
                const __half* V = c.V[l] + (size_t) h * cap * HEAD_DIM;
                for (int t = 0; t < T; t += qmax) {
                    const int n = std::min(qmax, T - t) * 8, end = pos + t + n / 8;        // nothing after the last of these tokens is seen
                    float* S = reinterpret_cast<float*>(c.scratch);
                    __half* P = reinterpret_cast<__half*>(S + (size_t) n * end);
                    const size_t at = ((size_t) h * T + t) * 8 * HEAD_DIM;
                    ckb(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, end, n, HEAD_DIM, &root, K, CUDA_R_16F, HEAD_DIM, c.Q16 + at, CUDA_R_16F, HEAD_DIM, &zero, S,
                                     CUDA_R_32F, end, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "prompt scores");
                    softmax_k<<<n, 256, 0, c.st>>>(S, P, end, pos + t);
                    ckb(cublasGemmEx(c.blas, CUBLAS_OP_N, CUBLAS_OP_N, HEAD_DIM, n, end, &one, V, CUDA_R_16F, HEAD_DIM, P, CUDA_R_16F, end, &zero, c.Q + at,
                                     CUDA_R_32F, HEAD_DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "prompt values");
                }
            }
            gather_k<<<dim3(H, T), 256, 0, c.st>>>(c.Q, H, T, c.X, m.rot);
            tick(c, "prompt attention");
            gemm(c, W.o, W.s_o, H * 8 * HEAD_DIM, N, T, c.own);
            tick(c, "prompt o");
            publish(c);
            parts = gather(c, true);
            tick(c, "prompt wait");
            norm(c, c.R, parts, W.post_norm, c.X, T);
            tick(c, "prompt norm");
            gemm(c, W.gu, nullptr, N, 2 * F, T, c.Y);
            tick(c, "prompt gate/up");
            swiglu_k<<<dim3((F + SW - 1) / SW, T), 256, 0, c.st>>>(c.Y, c.X, F, m.rot, W.s_gu, c.S);
            gemm(c, W.down, W.s_down, F, N, T, c.own);
            tick(c, "prompt down");
            publish(c);
            parts = gather(c, true);
            tick(c, "prompt wait");
            if ((int) l < p.deepstack && !rows.empty()) {
                ck(cudaMemcpyAsync(c.ds, p.deepstack_embed + ((size_t) l * p.visual + v0) * N, rows.size() * N * 4, cudaMemcpyHostToDevice, c.st), "picture features");
                add_rows_k<<<(int) rows.size(), 256, 0, c.st>>>(c.R, c.ds, c.ds_row, N);
            }
        }
        if (last) {
            const size_t skip = (size_t) (T - 1) * N;
            for (int i = 0; i < parts.n; ++i)
                parts.p[i] = i == parts.own ? parts.p[i] + skip : reinterpret_cast<const float*>(reinterpret_cast<const __half*>(parts.p[i]) + skip);
            logits_of(c, c.R + skip, parts, 1);
        }
        ck(cudaStreamSynchronize(c.st), "prompt");
    }

    void rope_row(int t, const int pos[3]) {
        for (int i = 0; i < 64; ++i) {
            const int axis = i % 3 == 1 && i < m.mrope_h * 3 ? 1 : (i % 3 == 2 && i < m.mrope_w * 3 ? 2 : 0);
            const double a = (double) pos[axis] * freq[(size_t) i];
            rc[t * 64 + i] = (float) std::cos(a);
            rs[t * 64 + i] = (float) std::sin(a);
        }
    }

    // ---- memory ----
    void weights_of(Card& c, Arena& a) {
        const int N = m.hidden;
        c.L.resize(m.layers.size());
        for (LayerW& W : c.L) {
            W.qkv = a.take<uint4>((size_t) c.H * 10 * HEAD_DIM * N / 16);
            W.o = a.take<uint4>((size_t) c.H * 8 * HEAD_DIM * N / 16);
            W.gu = a.take<uint4>((size_t) 2 * c.F * N / 16);
            W.down = a.take<uint4>((size_t) c.F * N / 16);
            W.s_qkv = a.take<float>((size_t) c.H * 10 * HEAD_DIM);
            W.s_o = a.take<float>((size_t) N);
            W.s_gu = a.take<float>((size_t) 2 * c.F);
            W.s_down = a.take<float>((size_t) N);
            W.in_norm = a.take<float>((size_t) N);
            W.post_norm = a.take<float>((size_t) N);
            W.q_norm = a.take<float>(HEAD_DIM);
            W.k_norm = a.take<float>(HEAD_DIM);
        }
        c.head = a.take<uint4>((size_t) c.head_rows * N / 16);
        c.s_head = a.take<float>((size_t) c.head_rows);
        c.norm = a.take<float>((size_t) N);
    }
    void work_of(Card& c, Arena& a, int ctx) {
        const size_t N = (size_t) m.hidden, C = (size_t) o.chunk, H = (size_t) c.H, F = (size_t) c.F;
        const size_t nseg = (size_t) ctx / SEG;
        c.K.resize(m.layers.size());
        c.V.resize(m.layers.size());
        for (size_t l = 0; l < m.layers.size(); ++l) {
            c.K[l] = a.take<__half>(H * (size_t) ctx * HEAD_DIM);
            c.V[l] = a.take<__half>(H * (size_t) ctx * HEAD_DIM);
        }
        const size_t in = std::max({N, F, H * 8 * HEAD_DIM});
        c.R = a.take<float>(C * N);
        c.X = a.take<float>(C * in);
        c.X16 = a.take<__half>(C * in);
        c.Y = a.take<float>(std::max({C * 2 * F, C * H * 10 * HEAD_DIM, (size_t) MAX_T * (size_t) c.head_rows}));
        c.own = a.take<float>(C * N);
        c.Q = a.take<float>(C * H * 8 * HEAD_DIM);
        c.Q16 = a.take<__half>(C * H * 8 * HEAD_DIM);
        c.P = a.take<float>(H * nseg * MAX_T * 8 * HEAD_DIM);
        c.M = a.take<float2>(H * nseg * MAX_T * 8);
        c.S = a.take<float>(C);
        c.rc = a.take<float>(C * 64);
        c.rs = a.take<float>(C * 64);
        c.ds = a.take<float>(C * N);
        c.ds_row = a.take<int>(C);
        c.scratch_bytes = std::max(size_t(48) << 20, (size_t) o.readers * STAGE);
        c.scratch = a.take<char>(c.scratch_bytes);
    }

    // ---- loading ----
    struct Piece {
        const Mat* mat;
        int r0, rows;                 // rows of the file's matrix (whole tiles)
        int c0, cols;                 // and its columns
        uint4* dst;
        float* scale;                 // where a Q8_0 matrix's row scales go
    };
    void add(std::vector<Piece>& v, const Mat& a, int r0, int rows, int c0, int cols, uint4* dst, float* scale) const {
        const int step = std::max(1, (int) (STAGE / (size_t) cols / TILE)) * TILE;
        for (int r = 0; r < rows; r += step) v.push_back(Piece{&a, r0 + r, std::min(step, rows - r), c0, cols, dst + (size_t) r * cols / 16, scale + r});
    }

    void load_card(Card& c) {
        const int N = m.hidden, D = HEAD_DIM, h0 = c.sh.h0, H = c.H, f0 = c.sh.u0 * ROT, F = c.F;
        std::vector<Piece> pieces;
        for (size_t l = 0; l < m.layers.size(); ++l) {
            const Layer& A = m.layers[l];
            const LayerW& W = c.L[l];
            const size_t row = (size_t) N / 16;       // uint4 a row
            add(pieces, A.q, h0 * 8 * D, H * 8 * D, 0, N, W.qkv, W.s_qkv);
            add(pieces, A.k, h0 * D, H * D, 0, N, W.qkv + (size_t) H * 8 * D * row, W.s_qkv + H * 8 * D);
            add(pieces, A.v, h0 * D, H * D, 0, N, W.qkv + (size_t) H * 9 * D * row, W.s_qkv + H * 9 * D);
            add(pieces, A.o, 0, N, h0 * 8 * D, H * 8 * D, W.o, W.s_o);
            add(pieces, A.gate, f0, F, 0, N, W.gu, W.s_gu);
            add(pieces, A.up, f0, F, 0, N, W.gu + (size_t) F * row, W.s_gu + F);
            add(pieces, A.down, 0, N, f0, F, W.down, W.s_down);
        }
        add(pieces, m.head, c.sh.t0 * TILE, c.head_rows, 0, N, c.head, c.s_head);
        auto put = [&](float* dst, const float* src, size_t n) { ck(cudaMemcpy(dst, src, n * 4, cudaMemcpyHostToDevice), "scales"); };
        for (size_t l = 0; l < m.layers.size(); ++l) {
            const Layer& A = m.layers[l];
            const LayerW& W = c.L[l];
            if (!A.q.q8) {
                put(W.s_qkv, A.q.scale.data() + h0 * 8 * D, (size_t) H * 8 * D);
                put(W.s_qkv + H * 8 * D, A.k.scale.data() + h0 * D, (size_t) H * D);
                put(W.s_qkv + H * 9 * D, A.v.scale.data() + h0 * D, (size_t) H * D);
                put(W.s_o, A.o.scale.data(), (size_t) N);
                put(W.s_gu, A.gate.scale.data() + f0, (size_t) F);
                put(W.s_gu + F, A.up.scale.data() + f0, (size_t) F);
                put(W.s_down, A.down.scale.data(), (size_t) N);
            }
            put(W.in_norm, A.in_norm.data(), (size_t) N);
            put(W.post_norm, A.post_norm.data(), (size_t) N);
            put(W.q_norm, A.q_norm.data(), HEAD_DIM);
            put(W.k_norm, A.k_norm.data(), HEAD_DIM);
        }
        if (!m.head.q8) put(c.s_head, m.head.scale.data() + c.sh.t0 * TILE, (size_t) c.head_rows);
        put(c.norm, m.norm.data(), (size_t) N);

        std::atomic<size_t> next{0};
        std::vector<std::thread> ts;
        std::vector<std::exception_ptr> errs((size_t) o.readers);
        for (int k = 0; k < o.readers; ++k) {
            ts.emplace_back([&, k] {
                char* buf[2] = {nullptr, nullptr};
                std::vector<unsigned char> raw;
                cudaStream_t s = nullptr;
                cudaEvent_t ev[2] = {nullptr, nullptr};
                try {
                    ck(cudaSetDevice(c.dev), "select card");
                    ck(cudaStreamCreate(&s), "stream");
                    for (int b = 0; b < 2; ++b) {
                        ck(cudaHostAlloc(&buf[b], STAGE + SCALES, cudaHostAllocDefault), "upload buffer");
                        ck(cudaEventCreate(&ev[b]), "event");
                    }
                    uint32_t* stage = reinterpret_cast<uint32_t*>(c.scratch + (size_t) k * STAGE);
                    for (int b = 0;; b ^= 1) {
                        const size_t i = next.fetch_add(1);
                        if (i >= pieces.size()) break;
                        const Piece& p = pieces[i];
                        ck(cudaEventSynchronize(ev[b]), "upload");
                        const uint64_t w = (uint64_t) p.mat->cols;
                        if (p.mat->q8) {
                            float* sc = reinterpret_cast<float*>(buf[b] + STAGE);
                            if ((size_t) p.rows * 4 > SCALES) throw std::runtime_error("too many rows in one upload");
                            read_rotated(*p.mat, p.r0, p.rows, p.c0, p.cols, reinterpret_cast<int8_t*>(buf[b]), sc, raw);
                            ck(cudaMemcpyAsync(p.scale, sc, (size_t) p.rows * 4, cudaMemcpyHostToDevice, s), "scales");
                        } else if (p.cols == p.mat->cols) {
                            read_at(p.mat->q.fd, buf[b], (size_t) p.rows * w, p.mat->q.off + (uint64_t) p.r0 * w);
                        } else {
                            for (int r = 0; r < p.rows; ++r)
                                read_at(p.mat->q.fd, buf[b] + (size_t) r * p.cols, (size_t) p.cols, p.mat->q.off + (uint64_t) (p.r0 + r) * w + (uint64_t) p.c0);
                        }
                        ck(cudaMemcpyAsync(stage, buf[b], (size_t) p.rows * p.cols, cudaMemcpyHostToDevice, s), "upload");
                        tile_k<<<p.rows / TILE, 256, 0, s>>>(stage, p.dst, p.cols);
                        ck(cudaEventRecord(ev[b], s), "event");
                    }
                    ck(cudaStreamSynchronize(s), "upload");
                } catch (...) {
                    errs[(size_t) k] = std::current_exception();
                    next = pieces.size();
                }
                for (int b = 0; b < 2; ++b) {
                    if (ev[b]) cudaEventDestroy(ev[b]);
                    if (buf[b]) cudaFreeHost(buf[b]);
                }
                if (s) cudaStreamDestroy(s);
            });
        }
        for (auto& t : ts) t.join();
        for (auto& e : errs)
            if (e) std::rethrow_exception(e);
    }
};

Engine::Engine(const Model& m, const Options& opt) : s(new EngineState(m, opt)) {
    EngineState& e = *s;
    if (e.o.cards.empty()) throw std::runtime_error("no card given");
    if (e.o.chunk != 0) e.o.chunk = std::max(MAX_T, std::min(4096, e.o.chunk));
    e.o.readers = e.o.readers == 0 ? (m.head.q8 ? 8 : 3) : std::max(1, std::min(8, e.o.readers));
    const std::vector<Share> sh = split_model(m, (int) e.o.cards.size(), e.o.shares);
    for (int i = 0; i < 64; ++i) e.freq.push_back(1.0 / std::pow(m.theta, 2.0 * i / HEAD_DIM));
    for (size_t i = 0; i < sh.size(); ++i) {
        auto c = std::make_unique<Card>();
        c->i = (int) i;
        c->dev = e.o.cards[i];
        c->sh = sh[i];
        c->H = sh[i].kvh();
        c->F = sh[i].ff();
        c->head_rows = (sh[i].t1 - sh[i].t0) * TILE;
        e.cards.push_back(std::move(c));
    }
    for (auto& c : e.cards) c->th = std::thread([&e, p = c.get()] { e.loop(*p); });
    e.all([](Card& c) {
        cudaDeviceProp p;
        ck(cudaGetDeviceProperties(&p, c.dev), "card");
        c.sms = p.multiProcessorCount;
        ck(cudaStreamCreate(&c.st), "stream");
        ckb(cublasCreate(&c.blas), "cuBLAS");
        ckb(cublasSetStream(c.blas, c.st), "cuBLAS stream");
    });
}

Engine::~Engine() {
    EngineState& e = *s;
    e.stop = true;
    e.gen.fetch_add(1);
    e.gen.notify_all();
    for (auto& c : e.cards)
        if (c->th.joinable()) c->th.join();
    // the process ends right after: the driver frees the cards' memory
}

int Engine::vocab() const { return s->m.vocab; }

void Engine::reserve(int ctx) {
    EngineState& e = *s;
    ctx = (int) align_up((size_t) std::max(ctx, SEG), SEG);
    if (e.o.chunk == 0) {
        // the most tokens at once that leave room for everything on every card
        for (e.o.chunk = std::min(2048, ctx); e.o.chunk > 256; e.o.chunk = std::max(256, e.o.chunk / 2)) {
            std::atomic<bool> fits{true};
            e.all([&](Card& c) {
                size_t free_b = 0, total = 0;
                ck(cudaMemGetInfo(&free_b, &total), "free memory");
                Arena w, a;
                e.weights_of(c, w);
                e.work_of(c, a, ctx);
                if (w.used + a.used + (e.o.reserve_mib << 20) > free_b) fits = false;
            });
            if (fits) break;
        }
    }
    const size_t N = (size_t) e.m.hidden, C = (size_t) e.o.chunk;
    if (!e.flags) {
        auto host = [](auto** p, size_t n) { ck(cudaHostAlloc((void**) p, n * sizeof(**p), cudaHostAllocPortable | cudaHostAllocMapped), "page-locked memory"); };
        ck(cudaSetDevice(e.o.cards[0]), "select card");
        host(&e.flags, (size_t) MAX_CARDS * 32);
        std::memset(e.flags, 0, (size_t) MAX_CARDS * 32 * 4);
        host(&e.emb, C * N);
        host(&e.rc, C * 64);
        host(&e.rs, C * 64);
        host(&e.logits, (size_t) MAX_T * (size_t) e.m.vocab);
        if (e.cards.size() > 1)
            for (auto& c : e.cards)
                for (float*& p : c->share) host(&p, C * N);
    }
    if (ctx <= e.cap) return;
    e.all([&](Card& c) {
        auto take = [&](char*& mem, size_t& have, size_t bytes, const char* what) {
            if (mem) ck(cudaFree(mem), "free");
            mem = nullptr;
            size_t free_b = 0, total = 0;
            ck(cudaMemGetInfo(&free_b, &total), "free memory");
            if (bytes + (e.o.reserve_mib << 20) > free_b)
                throw std::runtime_error("not enough video memory on card " + std::to_string(c.dev) + " for the " + what + ": " + std::to_string(bytes >> 20) + " MiB needed, " +
                                         std::to_string(free_b >> 20) + " MiB free");
            ck(cudaMalloc((void**) &mem, bytes), what);
            have = bytes;
        };
        if (!c.w_mem) {
            Arena a;
            e.weights_of(c, a);
            take(c.w_mem, c.w_bytes, a.used, "weights");
            a = Arena{c.w_mem, 0};
            e.weights_of(c, a);
        }
        Arena a;
        e.work_of(c, a, ctx);
        take(c.c_mem, c.c_bytes, a.used, "text");
        a = Arena{c.c_mem, 0};
        e.work_of(c, a, ctx);
    });
    e.cap = ctx;
}

int Engine::fit(int want) {
    EngineState& e = *s;
    const int asked = e.o.chunk;
    e.o.chunk = asked ? asked : 512;
    int ctx = (int) align_up((size_t) std::max(want, SEG), SEG);
    for (;; ctx -= SEG) {
        std::atomic<bool> fits{true};
        e.all([&](Card& c) {
            size_t free_b = 0, total = 0;
            ck(cudaMemGetInfo(&free_b, &total), "free memory");
            Arena w, a;
            e.weights_of(c, w);
            e.work_of(c, a, ctx);
            if (w.used + a.used + (e.o.reserve_mib << 20) > free_b) fits = false;
        });
        if (fits || ctx <= SEG) break;
    }
    e.o.chunk = asked;
    return ctx;
}

void Engine::load() {
    if (s->loaded) return;
    if (s->cap == 0) throw std::runtime_error("load before reserve");
    s->all([this](Card& c) { s->load_card(c); });
    s->loaded = true;
}

const float* Engine::prompt(const Prompt& p) {
    EngineState& e = *s;
    const int N = e.m.hidden;
    if (!e.loaded) throw std::runtime_error("prompt before load");
    if (p.n < 1 || p.n > e.cap) throw std::runtime_error("the prompt has " + std::to_string(p.n) + " tokens, room for " + std::to_string(e.cap));
    if (p.deepstack > (int) e.m.layers.size()) throw std::runtime_error("more picture feature layers than layers");
    e.solo = true;
    for (int at = 0; at < p.n; at += e.o.chunk) {
        const int T = std::min(e.o.chunk, p.n - at);
        const std::pair<int, int> shape(T, at + T);
        if (std::find(e.warm.begin(), e.warm.end(), shape) != e.warm.end()) continue;
        e.all([&, at, T](Card& c) { e.run_chunk(c, Prompt{}, at, T, 0, 0, true); });
        e.warm.push_back(shape);
    }
    if (std::find(e.warm.begin(), e.warm.end(), std::pair<int, int>(0, 0)) == e.warm.end()) {
        for (int T : {1, 2, 3, 4, 8}) e.all([&, T](Card& c) { e.run_window(c, T, 0); });
        e.warm.emplace_back(0, 0);
    }
    e.solo = false;
    int v = 0;
    for (int at = 0; at < p.n; at += e.o.chunk) {
        const int T = std::min(e.o.chunk, p.n - at), v0 = v;
        for (int t = 0; t < T; ++t) {
            if (v < p.visual && p.visual_row[v] == at + t) {
                std::memcpy(e.emb + (size_t) t * N, p.visual_embed + (size_t) v * N, (size_t) N * 4);
                ++v;
            } else {
                e.m.embed_row(p.ids[at + t], e.emb + (size_t) t * N);
            }
            const int j = at + t;
            const int pos[3] = {p.pos ? p.pos[j] : j, p.pos ? p.pos[p.n + j] : j, p.pos ? p.pos[2 * p.n + j] : j};
            e.rope_row(t, pos);
        }
        const bool last = at + T == p.n;
        e.all([&, at, T, v0, last](Card& c) { e.run_chunk(c, p, at, T, v0, v, last); });
    }
    if (v != p.visual) throw std::runtime_error("picture rows are not ascending places of the prompt");
    e.prompt_n = p.n;
    // what follows the prompt counts on from the largest position of its last token, as ComfyUI does
    e.next_rope = p.pos ? std::max({p.pos[p.n - 1], p.pos[2 * p.n - 1], p.pos[3 * p.n - 1]}) + 1 : p.n;
    return e.logits;
}

const float* Engine::decode(const int* ids, int T, int at) {
    EngineState& e = *s;
    const int W = T <= 4 ? T : 8;     // windows of 5 to 7 tokens run as 8: the rows after them are not read
    if (T < 1 || T > MAX_T) throw std::runtime_error("a window has 1 to 8 tokens");
    if (at < e.prompt_n || at + W > e.cap) throw std::runtime_error("the text is longer than the room reserved for it");
    for (int t = 0; t < W; ++t) {
        e.m.embed_row(ids[std::min(t, T - 1)], e.emb + (size_t) t * e.m.hidden);
        const int p = e.next_rope + at + t - e.prompt_n, pos[3] = {p, p, p};
        e.rope_row(t, pos);
    }
    e.all([&, W, at](Card& c) { e.run_window(c, W, at); });
    return e.logits;
}

std::string Engine::plan() const {
    std::string r;
    for (auto& c : s->cards) {
        char b[256];
        std::snprintf(b, sizeof b, "card %d: heads %d-%d, MLP %d of %d, head rows %d, weights %.2f GiB, text %.2f GiB\n", c->dev, c->sh.h0 * 8, c->sh.h1 * 8 - 1, c->F, s->m.ff,
                      c->head_rows, (double) c->w_bytes / (1 << 30), (double) c->c_bytes / (1 << 30));
        r += b;
    }
    return r + "prompt: up to " + std::to_string(s->o.chunk) + " tokens at once\n";
}

std::string Engine::profile() const {
    std::string r;
    for (auto& c : s->cards) {
        r += "card " + std::to_string(c->dev) + ":";
        for (auto& kv : c->prof) {
            char b[96];
            std::snprintf(b, sizeof b, " %s %.0f", kv.first.c_str(), kv.second);
            r += b;
        }
        r += " (ms)\n";
        c->prof.clear();
    }
    return r;
}

}  // namespace strata::qwen3vl
