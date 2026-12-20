#include "gemma_engine.hpp"
#include "gemma_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <cstring>
#include <cuda_runtime.h>
#include <set>

namespace strata::gemma {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x; return false; } } while (0)
#define CKV(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "strata-gemma: CUDA: %s at %s\n", cudaGetErrorString(e_), #x); } } while (0)

bool read_config(const GgufFile& f, ModelCfg& c, std::string& err) {
    const std::string a = f.str("general.architecture");
    if (a == "gemma4") c.arch = Arch::Gemma4;
    else if (a == "muse-glimmer") c.arch = Arch::Muse;
    else { err = "strata-gemma runs gemma4 and muse-glimmer files; this one is '" + a + "'"; return false; }
    const std::string p = a + ".";
    c.n_layers = static_cast<int>(f.inum(p + "block_count", 0));
    c.n_embd = static_cast<int>(f.inum(p + "embedding_length", 0));
    c.n_head = static_cast<int>(f.inum(p + "attention.head_count", 0));
    if (const auto* v = f.arr(p + "attention.head_count_kv")) c.n_kv = static_cast<int>((*v)[0]);
    else c.n_kv = static_cast<int>(f.inum(p + "attention.head_count_kv", c.n_head));
    c.eps = static_cast<float>(f.num(p + "attention.layer_norm_rms_epsilon", 1e-6));
    c.window = static_cast<int>(f.inum(p + "attention.sliding_window", 0));
    c.softcap = static_cast<float>(f.num(p + "final_logit_softcapping", 0.0));
    const auto* pat = f.arr(p + "attention.sliding_window_pattern");
    if (!pat || static_cast<int>(pat->size()) < c.n_layers) { err = "the file has no sliding_window_pattern"; return false; }
    c.swa.assign(static_cast<size_t>(c.n_layers), 0);
    for (int i = 0; i < c.n_layers; ++i) c.swa[i] = (*pat)[i] != 0.0;
    const TensorInfo* te = f.tensor("token_embd.weight");
    if (!te) { err = "token_embd.weight missing"; return false; }
    c.n_vocab = static_cast<int>(te->ne[1]);
    c.head_dim.assign(static_cast<size_t>(c.n_layers), 0);
    c.n_ff.assign(static_cast<size_t>(c.n_layers), 0);
    c.kv_src.assign(static_cast<size_t>(c.n_layers), -1);
    for (int i = 0; i < c.n_layers; ++i) {
        const TensorInfo* qn = f.tensor("blk." + std::to_string(i) + ".attn_q_norm.weight");
        const TensorInfo* g = f.tensor("blk." + std::to_string(i) + ".ffn_gate.weight");
        if (!qn || !g) { err = "layer " + std::to_string(i) + " lacks attn_q_norm or ffn_gate"; return false; }
        c.head_dim[i] = static_cast<int>(qn->ne[0]);
        c.n_ff[i] = static_cast<int>(g->ne[1]);
    }
    if (c.arch == Arch::Gemma4) {
        c.ple_dim = static_cast<int>(f.inum(p + "embedding_length_per_layer_input", 0));
        c.attn_scale = 1.f;
        c.embed_scale = std::sqrt(static_cast<float>(c.n_embd));
        c.gelu = true; c.v_norm = true;
        c.base_full = static_cast<float>(f.num(p + "rope.freq_base", 1e6));
        c.base_swa = static_cast<float>(f.num(p + "rope.freq_base_swa", 1e4));
        c.post_eps = c.eps;
        const int shared = static_cast<int>(f.inum(p + "attention.shared_kv_layers", 0));
        for (int i = c.n_layers - shared; i < c.n_layers; ++i) {
            int src = -1;
            for (int j = c.n_layers - shared - 1; j >= 0; --j) if (c.swa[j] == c.swa[i]) { src = j; break; }
            if (src < 0) { err = "no layer to share the KV cache of layer " + std::to_string(i); return false; }
            c.kv_src[i] = src;
        }
    } else {
        c.logit_scale = static_cast<float>(f.num(p + "logit_scale", 1.0));
        c.attn_scale = 1.f / std::sqrt(static_cast<float>(c.head_dim[0]));
        c.gelu = false; c.embed_norm = true; c.attn_gate = true; c.v_norm = false;
        c.base_full = c.base_swa = static_cast<float>(f.num(p + "rope.freq_base", 1e4));
        c.post_eps = 1e-8f;
    }
    return true;
}

namespace {

struct W { void* p = nullptr; int type = 0, N = 0, K = 0; size_t bytes = 0; };

struct Lo { float *A = nullptr, *B = nullptr; int r = 0; float scale = 0.f; };

struct LayerW {
    W q, k, v, o, gate, up, down, agate, inp_gate, proj;
    Lo lq, lk, lv, lo, lg, lu, ld;       // looped model: adapters
    float* gate_mix = nullptr;           // looped model: the gate of a repeated layer
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffn = nullptr, *post_norm = nullptr;
    float out_scale = 1.f;
};

struct KV { __half *k = nullptr, *v = nullptr; int cap = 0; };

// the MTP drafter (gemma4-assistant): 4 layers of width 256 that have no keys and values of their own, they read the main model's caches
struct DLayer { W q, o, gate, up, down; float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffn = nullptr; float out_scale = 1.f; bool swa = false; };
struct Drafter {
    int E = 0, Eb = 0, nl = 0, H = 0, KVH = 0, FF = 0, V = 0, hd_swa = 0, hd_full = 0, window = 0, src_swa = -1, src_full = -1;
    std::vector<DLayer> L;
    W pre, post, emb;
    float *out_norm = nullptr, *f_full = nullptr, *f_swa = nullptr;
    float *xh = nullptr, *x = nullptr, *xn = nullptr, *tmp = nullptr, *q = nullptr, *att = nullptr, *ffg = nullptr, *ffu = nullptr, *logits = nullptr, *hn = nullptr, *part = nullptr;
    Q81* xq = nullptr;
    int *pos_q = nullptr, *pos_a = nullptr;
    std::vector<float> host_logits;
};

struct Gpu {
    int dev = 0, l0 = 0, l1 = 0;
    cudaStream_t st = nullptr;
    std::vector<LayerW> L;
    std::vector<KV> kv;                 // indexed by global layer; empty entries for layers that borrow
    std::vector<void*> allocs;
    float *xin = nullptr, *lt = nullptr;
    float *x = nullptr, *xn = nullptr, *tmp = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *gate = nullptr, *ffg = nullptr, *ffu = nullptr, *pg = nullptr;
    float *pli = nullptr, *tmpw = nullptr, *part = nullptr, *logits = nullptr, *ple_norm = nullptr, *out_norm = nullptr, *f_full = nullptr, *f_swa = nullptr;
    Q81* xq = nullptr; int* pos = nullptr;
    W ple_proj, head;
    bool first = false, last = false;
};

}  // namespace

struct Engine::Impl {
    std::unique_ptr<GgufFile> f;
    ModelCfg c;
    Options o;
    std::vector<Gpu> g;
    std::vector<std::vector<float>>* trace = nullptr;
    std::vector<int> taps;               // DFlash: target layers whose input rows are captured
    std::vector<float*> tap_host;        // pinned, chunk x n_embd floats each
    bool tap_on = false;
    double last_ms = 0;
    std::string info;
    const TensorInfo *tok = nullptr, *ple_tab = nullptr;
    std::vector<float> rope_factors;
    // host scratch
    std::vector<float> ple_host;
    std::vector<int> pos_host;
    // looped model
    std::unique_ptr<GgufFile> lf;
    std::unique_ptr<GgufFile> af;        // an ordinary LoRA adapter (--lora)
    std::unique_ptr<GgufFile> mf;        // the MTP drafter (--mtp)
    std::unique_ptr<Drafter> dr;
    std::set<std::string> lora_left;     // the adapter's tensors nobody has taken yet (all must be applied)
    int core0 = 0, core1 = 0, loop_T = 1, run_T = 1;
    std::vector<char> is_copy;           // virtual layers that only the second pass uses
    int P(int il) const { return c.phys.empty() ? il : c.phys[il]; }

    bool upload(Gpu& gp, const TensorInfo* t, W& w, std::string& err) {
        if (!t) { err = "tensor missing"; return false; }
        if (!type_supported(t->type)) { err = "tensor " + t->name + " has the unsupported type " + std::to_string(t->type); return false; }
        w.type = t->type; w.K = static_cast<int>(t->ne[0]); w.N = static_cast<int>(t->rows()); w.bytes = t->bytes;
        CK(cudaMalloc(&w.p, t->bytes));
        gp.allocs.push_back(w.p);
        // copy in slices so that the page cache is not asked for the whole file at once
        const size_t step = 256u << 20;
        for (size_t off = 0; off < t->bytes; off += step) CK(cudaMemcpy(static_cast<uint8_t*>(w.p) + off, t->data + off, std::min(step, t->bytes - off), cudaMemcpyHostToDevice));
        return true;
    }
    bool upload_f32(Gpu& gp, const TensorInfo* t, float*& out, std::string& err) {
        if (!t) { err = "norm tensor missing"; return false; }
        std::vector<float> h(t->elements());
        dequant_row(t->type, t->data, t->elements(), h.data());
        CK(cudaMalloc(&out, h.size() * 4));
        gp.allocs.push_back(out);
        CK(cudaMemcpy(out, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }
    template <class T> bool alloc(Gpu& gp, T*& p, size_t n, std::string& err) {
        CK(cudaMalloc(&p, n * sizeof(T)));
        gp.allocs.push_back(p);
        return true;
    }
    const TensorInfo* t(const std::string& n) const { return f->tensor(n); }
    const TensorInfo* tl(int il, const char* n) const { return f->tensor("blk." + std::to_string(P(il)) + "." + n); }

    // expand the physical layer table into the virtual one: layers [core0, core1) are visited loop_T times
    bool build_virtual(std::string& err) {
        if (c.arch != Arch::Gemma4) { err = "looped models are supported for Gemma 4 only"; return false; }
        lf = GgufFile::open(o.loop_file, err);
        if (!lf) return false;
        core0 = static_cast<int>(lf->inum("loop.core_start", -1)); core1 = static_cast<int>(lf->inum("loop.core_end", -1));
        loop_T = static_cast<int>(lf->inum("loop.passes", 2));
        const int P0 = c.n_layers, w = core1 - core0;
        if (core0 < 0 || w <= 0 || core1 > P0 || loop_T < 2) { err = "the loop file's core layers are invalid"; return false; }
        for (int s = 0; s < P0; ++s) if (c.kv_src[s] >= 0 && c.kv_src[s] < core1) { err = "the loop core reaches the layers whose keys are shared"; return false; }
        std::vector<int> ph;
        for (int l = 0; l < core1; ++l) ph.push_back(l);
        for (int r = 1; r < loop_T; ++r) for (int l = core0; l < core1; ++l) ph.push_back(l);
        for (int l = core1; l < P0; ++l) ph.push_back(l);
        const ModelCfg b = c;
        const int V = static_cast<int>(ph.size());
        c.n_phys = P0; c.phys = ph; c.n_layers = V;
        c.swa.assign(V, 0); c.head_dim.assign(V, 0); c.n_ff.assign(V, 0); c.kv_src.assign(V, -1);
        is_copy.assign(V, 0);
        for (int v = 0; v < V; ++v) {
            const int p = ph[v];
            c.swa[v] = b.swa[p]; c.head_dim[v] = b.head_dim[p]; c.n_ff[v] = b.n_ff[p];
            if (v >= core1 && v < core1 + (loop_T - 1) * w) is_copy[v] = 1;
            if (b.kv_src[p] >= 0) { for (int u = 0; u < V; ++u) if (ph[u] == b.kv_src[p]) { c.kv_src[v] = u; break; } }
        }
        run_T = o.loop_passes > 0 ? std::min(o.loop_passes, loop_T) : loop_T;
        return true;
    }
    // The adapters of one module of virtual layer `il`: the loop file's (keyed by the virtual layer) and the plain LoRA's (keyed by the physical layer, so it
    // acts on every pass).  Both present: their ranks are stacked into one adapter, (B1*s1 | B2*s2) (A1 ; A2), which is the sum of the two.
    bool load_lo(Gpu& gp, int il, const char* mod, int K, int N, Lo& lo, std::string& err) {
        struct Part { std::vector<float> a, b; int r = 0; float scale = 1.f; };
        std::vector<Part> parts;
        auto take = [&](const GgufFile* g, const char* what, int layer, double alpha, float mul, bool mark) -> bool {
            const std::string base = "blk." + std::to_string(layer) + "." + mod + ".weight";
            const TensorInfo *ta = g->tensor(base + ".lora_a"), *tb = g->tensor(base + ".lora_b");
            if (!ta && !tb) return true;
            if (!ta || !tb) { err = std::string(what) + ": " + base + " has one half of an adapter only"; return false; }
            const int r = static_cast<int>(ta->ne[1]);
            if (static_cast<int>(ta->ne[0]) != K || static_cast<int>(tb->ne[1]) != N || static_cast<int>(tb->ne[0]) != r || r > 64) {
                err = std::string(what) + ": adapter shape mismatch on " + base + " (is it made for this model?)";
                return false;
            }
            Part p;
            p.r = r;
            p.a.resize(static_cast<size_t>(r) * K); p.b.resize(static_cast<size_t>(N) * r);
            dequant_row(ta->type, ta->data, p.a.size(), p.a.data());
            dequant_row(tb->type, tb->data, p.b.size(), p.b.data());
            p.scale = static_cast<float>(alpha > 0 ? alpha : r) / r * mul;
            parts.push_back(std::move(p));
            if (mark) { lora_left.erase(base + ".lora_a"); lora_left.erase(base + ".lora_b"); }
            return true;
        };
        if (lf && !take(lf.get(), "loop file", il, lf->num("loop.alpha", -1), 1.f, false)) return false;
        if (af && !take(af.get(), "LoRA", P(il), af->num("adapter.lora.alpha", -1), o.lora_scale, true)) return false;
        if (parts.empty()) return true;
        int R = 0;
        for (const auto& p : parts) R += p.r;
        if (R > 64) { err = "the adapters together have rank " + std::to_string(R) + " (the engine takes 64 at most)"; return false; }
        std::vector<float> A, B;
        float scale = 1.f;
        if (parts.size() == 1) { A = std::move(parts[0].a); B = std::move(parts[0].b); scale = parts[0].scale; }
        else {
            B.assign(static_cast<size_t>(N) * R, 0.f);
            int off = 0;
            for (const auto& p : parts) {
                A.insert(A.end(), p.a.begin(), p.a.end());
                for (int n = 0; n < N; ++n) for (int j = 0; j < p.r; ++j) B[static_cast<size_t>(n) * R + off + j] = p.b[static_cast<size_t>(n) * p.r + j] * p.scale;
                off += p.r;
            }
        }
        CK(cudaMalloc(&lo.A, A.size() * 4)); CK(cudaMalloc(&lo.B, B.size() * 4));
        gp.allocs.push_back(lo.A); gp.allocs.push_back(lo.B);
        CK(cudaMemcpy(lo.A, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lo.B, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
        lo.r = R;
        lo.scale = scale;
        return true;
    }

    size_t layer_bytes(int il) const {
        size_t b = 0;
        if (!is_copy.empty() && is_copy[il]) return 0;
        for (const auto& ti : f->tensors()) {
            const std::string pre = "blk." + std::to_string(P(il)) + ".";
            if (ti.name.compare(0, pre.size(), pre) == 0) b += ti.bytes;
        }
        return b;
    }
    size_t kv_bytes(int il) const {
        if (c.kv_src[il] >= 0) return 0;
        const int cap = c.swa[il] ? std::min(o.ctx, c.window + std::max(o.chunk, 4096)) : o.ctx;
        return static_cast<size_t>(2) * c.n_kv * cap * c.head_dim[il] * 2;
    }

    bool plan(std::string& err) {
        const int ng = static_cast<int>(o.gpus.size());
        std::vector<int> split = o.split;
        if (c.arch == Arch::Gemma4 && ng > 1 && split.empty()) { /* the shared KV cache keeps a Gemma 4 on one card unless asked */ split.assign(1, c.n_layers); }
        if (split.empty()) {
            std::vector<double> room(static_cast<size_t>(ng));
            for (int i = 0; i < ng; ++i) {
                CK(cudaSetDevice(o.gpus[i]));
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
                room[i] = static_cast<double>(fr) - static_cast<double>(o.reserve_mib << 20) - 700e6;
            }
            const size_t head_bytes = (t("output.weight") ? t("output.weight") : t("token_embd.weight"))->bytes;
            room[ng - 1] -= static_cast<double>(head_bytes) + 600e6;
            int il = 0;
            for (int i = 0; i < ng && il < c.n_layers; ++i) {
                int n = 0;
                double used = 0;
                while (il + n < c.n_layers) {
                    const double need = static_cast<double>(layer_bytes(il + n) + kv_bytes(il + n));
                    if (used + need > room[i] && !(n == 0 && false)) break;
                    used += need; ++n;
                }
                if (i == ng - 1) { n = c.n_layers - il; if (used > room[i]) { /* does not fit: reported below */ } }
                split.push_back(n);
                il += n;
            }
            if (il < c.n_layers) {
                err = "the model does not fit the VRAM of the " + std::to_string(ng) + " GPU(s) named (" + std::to_string(c.n_layers - il) + " layers over); name more GPUs or a smaller --ctx";
                return false;
            }
        }
        int tot = 0;
        for (int s : split) tot += s;
        if (tot != c.n_layers || static_cast<int>(split.size()) > ng) { err = "the layer split does not add up to the model's " + std::to_string(c.n_layers) + " layers"; return false; }
        g.resize(split.size());
        int il = 0;
        for (size_t i = 0; i < split.size(); ++i) { g[i].dev = o.gpus[i]; g[i].l0 = il; il += split[i]; g[i].l1 = il; g[i].first = i == 0; g[i].last = i + 1 == split.size(); }
        // a shared KV cache must live on the card of its consumers
        for (int l = 0; l < c.n_layers; ++l) if (c.kv_src[l] >= 0) {
            for (auto& gp : g) if (l >= gp.l0 && l < gp.l1 && !(c.kv_src[l] >= gp.l0 && c.kv_src[l] < gp.l1)) { err = "layer " + std::to_string(l) + " borrows the KV cache of layer " + std::to_string(c.kv_src[l]) + " on another GPU: use one GPU for this model"; return false; }
        }
        return true;
    }

    bool load_gpu(Gpu& gp, std::string& err) {
        CK(cudaSetDevice(gp.dev));
        CK(cudaStreamCreate(&gp.st));
        gp.L.resize(static_cast<size_t>(gp.l1 - gp.l0));
        gp.kv.assign(static_cast<size_t>(c.n_layers), KV{});
        for (int il = gp.l0; il < gp.l1; ++il) {
            LayerW& L = gp.L[il - gp.l0];
            const bool own = c.kv_src[il] < 0;
            bool shared_w = false;
            if (!c.phys.empty()) {
                for (int u = gp.l0; u < il; ++u) if (c.phys[u] == c.phys[il]) { L = gp.L[u - gp.l0]; L.lq = L.lk = L.lv = L.lo = L.lg = L.lu = L.ld = Lo{}; L.gate_mix = nullptr; shared_w = true; break; }
            }
            if (!shared_w) {
            if (!upload(gp, tl(il, "attn_q.weight"), L.q, err) || !upload(gp, tl(il, "attn_output.weight"), L.o, err) || !upload(gp, tl(il, "ffn_gate.weight"), L.gate, err) ||
                !upload(gp, tl(il, "ffn_up.weight"), L.up, err) || !upload(gp, tl(il, "ffn_down.weight"), L.down, err)) { err = "layer " + std::to_string(il) + ": " + err; return false; }
            if (own) {
                if (!upload(gp, tl(il, "attn_k.weight"), L.k, err)) return false;
                if (tl(il, "attn_v.weight")) { if (!upload(gp, tl(il, "attn_v.weight"), L.v, err)) return false; }
            }
            if (c.attn_gate && !upload(gp, tl(il, "attn_gate.weight"), L.agate, err)) return false;
            if (!upload_f32(gp, tl(il, "attn_norm.weight"), L.attn_norm, err) || !upload_f32(gp, tl(il, "attn_q_norm.weight"), L.q_norm, err) ||
                !upload_f32(gp, tl(il, "post_attention_norm.weight"), L.post_attn, err) || !upload_f32(gp, tl(il, "ffn_norm.weight"), L.ffn_norm, err) ||
                !upload_f32(gp, tl(il, "post_ffw_norm.weight"), L.post_ffn, err)) return false;
            if (own && !upload_f32(gp, tl(il, "attn_k_norm.weight"), L.k_norm, err)) return false;
            if (c.ple_dim) {
                if (!upload(gp, tl(il, "inp_gate.weight"), L.inp_gate, err) || !upload(gp, tl(il, "proj.weight"), L.proj, err) || !upload_f32(gp, tl(il, "post_norm.weight"), L.post_norm, err)) return false;
                const TensorInfo* s = tl(il, "layer_output_scale.weight");
                if (s) { float v; dequant_row(s->type, s->data, 1, &v); L.out_scale = v; }
            }
            }
            if (lf || af) {
                const int E_ = c.n_embd, QD = c.n_head * c.head_dim[il], KD = c.n_kv * c.head_dim[il], FF = c.n_ff[il];
                if (!load_lo(gp, il, "attn_q", E_, QD, L.lq, err) || !load_lo(gp, il, "attn_output", QD, E_, L.lo, err) || !load_lo(gp, il, "ffn_gate", E_, FF, L.lg, err) ||
                    !load_lo(gp, il, "ffn_up", E_, FF, L.lu, err) || !load_lo(gp, il, "ffn_down", FF, E_, L.ld, err)) return false;
                if (own && (!load_lo(gp, il, "attn_k", E_, KD, L.lk, err) || !load_lo(gp, il, "attn_v", E_, KD, L.lv, err))) return false;
                if (const TensorInfo* gt = lf ? lf->tensor("blk." + std::to_string(il) + ".loop_gate.weight") : nullptr) {
                    std::vector<float> h(gt->elements());
                    dequant_row(gt->type, gt->data, h.size(), h.data());
                    if (static_cast<int>(h.size()) != E_) { err = "loop gate size"; return false; }
                    CK(cudaMalloc(&L.gate_mix, h.size() * 4)); gp.allocs.push_back(L.gate_mix);
                    CK(cudaMemcpy(L.gate_mix, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                }
            }
            if (own) {
                KV& k = gp.kv[il];
                k.cap = c.swa[il] ? std::min(o.ctx, c.window + std::max(o.chunk, 4096)) : o.ctx;
                const size_t n = static_cast<size_t>(c.n_kv) * k.cap * c.head_dim[il];
                CK(cudaMalloc(&k.k, n * 2)); CK(cudaMalloc(&k.v, n * 2));
                gp.allocs.push_back(k.k); gp.allocs.push_back(k.v);
            }
        }
        const size_t N = static_cast<size_t>(o.chunk);
        const size_t E = static_cast<size_t>(c.n_embd), QH = static_cast<size_t>(c.n_head) * c.max_hd(), KH = static_cast<size_t>(c.n_kv) * c.max_hd(), FF = static_cast<size_t>(c.max_ff());
        const size_t kmax = std::max({E, QH, FF});
        const size_t PLw = static_cast<size_t>(c.ple_dim) * (c.phys.empty() ? c.n_layers : c.n_phys);
        if (lf && !alloc(gp, gp.xin, N * E, err)) return false;
        if ((lf || af) && !alloc(gp, gp.lt, N * 64, err)) return false;
        if (!alloc(gp, gp.x, N * E, err) || !alloc(gp, gp.xn, N * E, err) || !alloc(gp, gp.tmp, N * E, err) || !alloc(gp, gp.q, N * QH, err) || !alloc(gp, gp.k, N * KH, err) ||
            !alloc(gp, gp.v, N * KH, err) || !alloc(gp, gp.att, N * QH, err) || !alloc(gp, gp.ffg, N * FF, err) || !alloc(gp, gp.ffu, N * FF, err) ||
            !alloc(gp, gp.xq, N * kmax / 32, err) || !alloc(gp, gp.pos, N, err) || !alloc(gp, gp.part, static_cast<size_t>(c.n_head) * (c.max_hd() + 2) * std::max<size_t>(512, N), err)) return false;   // n * nsplit <= max(512, chunk)
        if (c.attn_gate && !alloc(gp, gp.gate, N * QH, err)) return false;
        if (c.ple_dim) {
            if (!alloc(gp, gp.pg, N * c.ple_dim, err) || !alloc(gp, gp.pli, N * PLw, err)) return false;
        }
        // rope frequency tables
        auto table = [&](float base, int hd, const std::vector<float>* factors, float*& dst) -> bool {
            std::vector<float> h(static_cast<size_t>(hd / 2));
            for (int i = 0; i < hd / 2; ++i) {
                h[i] = std::pow(base, -2.0f * i / hd);
                if (factors && i < static_cast<int>(factors->size()) && (*factors)[i] != 0.f) h[i] /= (*factors)[i];
            }
            CK(cudaMalloc(&dst, h.size() * 4));
            gp.allocs.push_back(dst);
            CK(cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            return true;
        };
        int hd_full = 0, hd_swa = 0;
        for (int il = 0; il < c.n_layers; ++il) (c.swa[il] ? hd_swa : hd_full) = c.head_dim[il];
        if (hd_full && !table(c.base_full, hd_full, rope_factors.empty() ? nullptr : &rope_factors, gp.f_full)) return false;
        if (hd_swa && !table(c.base_swa, hd_swa, nullptr, gp.f_swa)) return false;
        if (gp.first && c.ple_dim) {
            if (!upload(gp, t("per_layer_model_proj.weight"), gp.ple_proj, err) || !upload_f32(gp, t("per_layer_proj_norm.weight"), gp.ple_norm, err)) return false;
            if (!alloc(gp, gp.tmpw, N * PLw, err)) return false;
        }
        if (gp.last) {
            if (!upload(gp, t("output.weight") ? t("output.weight") : t("token_embd.weight"), gp.head, err) || !upload_f32(gp, t("output_norm.weight"), gp.out_norm, err)) return false;
            if (!alloc(gp, gp.logits, static_cast<size_t>(MAX_COLS) * c.n_vocab, err)) return false;
        }
        return true;
    }

    // ---- MTP drafter
    bool load_drafter(std::string& err) {
        mf = GgufFile::open(o.mtp_file, err);
        if (!mf) { err = "--mtp " + o.mtp_file + ": " + err; return false; }
        const std::string a = "gemma4-assistant.";
        if (mf->str("general.architecture") != "gemma4-assistant") { err = "--mtp " + o.mtp_file + " is not a Gemma 4 assistant (drafter) GGUF"; return false; }
        if (c.arch != Arch::Gemma4) { err = "--mtp is for Gemma 4 models"; return false; }
        if (!c.phys.empty()) { err = "--mtp cannot be used with a looped model (--loop-adapter)"; return false; }
        if (g.size() != 1) { err = "--mtp needs the whole model on one card (the drafter reads its caches)"; return false; }
        auto d = std::make_unique<Drafter>();
        Gpu& gp = g[0];
        CK(cudaSetDevice(gp.dev));
        d->E = static_cast<int>(mf->inum(a + "embedding_length", 0));
        d->Eb = static_cast<int>(mf->inum(a + "embedding_length_out", 0));
        d->nl = static_cast<int>(mf->inum(a + "block_count", 0));
        d->H = static_cast<int>(mf->inum(a + "attention.head_count", 0));
        d->KVH = static_cast<int>(mf->inum(a + "attention.head_count_kv", 0));
        d->FF = static_cast<int>(mf->inum(a + "feed_forward_length", 0));
        d->hd_full = static_cast<int>(mf->inum(a + "attention.key_length", 0));
        d->hd_swa = static_cast<int>(mf->inum(a + "attention.key_length_swa", 0));
        d->window = static_cast<int>(mf->inum(a + "attention.sliding_window", 0));
        const std::vector<double>* pat = mf->arr(a + "attention.sliding_window_pattern");
        if (d->E <= 0 || d->nl <= 0 || d->H <= 0 || d->KVH <= 0 || d->FF <= 0 || d->hd_full <= 0 || d->hd_swa <= 0 || !pat || static_cast<int>(pat->size()) != d->nl) { err = "--mtp: the drafter file lacks its shape"; return false; }
        const int NL = c.n_layers;
        d->V = c.n_vocab;
        if (d->Eb != c.n_embd || d->KVH != c.n_kv || d->window != c.window) { err = "--mtp: this drafter was made for another model (widths or cache shape differ)"; return false; }
        const int s_swa = NL - 2, s_full = NL - 1;
        if (!c.swa[s_swa] || c.swa[s_full] || c.head_dim[s_swa] != d->hd_swa || c.head_dim[s_full] != d->hd_full) { err = "--mtp: the model's last layers do not have the cache shapes the drafter reads"; return false; }
        d->src_swa = c.kv_src[s_swa] >= 0 ? c.kv_src[s_swa] : s_swa;
        d->src_full = c.kv_src[s_full] >= 0 ? c.kv_src[s_full] : s_full;
        auto T = [&](const std::string& n) -> const TensorInfo* { return mf->tensor(n); };
        d->L.resize(static_cast<size_t>(d->nl));
        for (int i = 0; i < d->nl; ++i) {
            DLayer& l = d->L[static_cast<size_t>(i)];
            const std::string b = "blk." + std::to_string(i) + ".";
            l.swa = (*pat)[static_cast<size_t>(i)] != 0;
            if (!upload(gp, T(b + "attn_q.weight"), l.q, err) || !upload(gp, T(b + "attn_output.weight"), l.o, err) || !upload(gp, T(b + "ffn_gate.weight"), l.gate, err) ||
                !upload(gp, T(b + "ffn_up.weight"), l.up, err) || !upload(gp, T(b + "ffn_down.weight"), l.down, err)) { err = "--mtp layer " + std::to_string(i) + ": " + err; return false; }
            if (!upload_f32(gp, T(b + "attn_norm.weight"), l.attn_norm, err) || !upload_f32(gp, T(b + "attn_q_norm.weight"), l.q_norm, err) || !upload_f32(gp, T(b + "post_attention_norm.weight"), l.post_attn, err) ||
                !upload_f32(gp, T(b + "ffn_norm.weight"), l.ffn_norm, err) || !upload_f32(gp, T(b + "post_ffw_norm.weight"), l.post_ffn, err)) { err = "--mtp layer " + std::to_string(i) + ": " + err; return false; }
            if (const TensorInfo* sc = T(b + "layer_output_scale.weight")) { float v; dequant_row(sc->type, sc->data, 1, &v); l.out_scale = v; }
            const int hd = l.swa ? d->hd_swa : d->hd_full;
            if (l.q.N != d->H * hd || l.q.K != d->E || l.o.K != d->H * hd || l.o.N != d->E || l.gate.N != d->FF) { err = "--mtp layer " + std::to_string(i) + ": the weights do not have the expected shape"; return false; }
        }
        if (!upload(gp, T("nextn.pre_projection.weight"), d->pre, err) || !upload(gp, T("nextn.post_projection.weight"), d->post, err) || !upload(gp, T("token_embd.weight"), d->emb, err) ||
            !upload_f32(gp, T("output_norm.weight"), d->out_norm, err)) { err = std::string("--mtp: ") + err; return false; }
        if (d->pre.K != 2 * d->Eb || d->pre.N != d->E || d->post.K != d->E || d->post.N != d->Eb || d->emb.K != d->E || d->emb.N != d->V) { err = "--mtp: the projections do not have the expected shape"; return false; }
        // rope tables: full layers use the drafter's own factors, sliding ones none
        std::vector<float> fac;
        if (const TensorInfo* rf = T("rope_freqs.weight")) { fac.resize(rf->elements()); dequant_row(rf->type, rf->data, rf->elements(), fac.data()); }
        auto table = [&](float base, int hd, const std::vector<float>* factors, float*& dst) {
            std::vector<float> h(static_cast<size_t>(hd / 2));
            for (int i = 0; i < hd / 2; ++i) {
                h[i] = std::pow(base, -2.0f * i / hd);
                if (factors && i < static_cast<int>(factors->size()) && (*factors)[i] != 0.f) h[i] /= (*factors)[i];
            }
            CK(cudaMalloc(&dst, h.size() * 4));
            gp.allocs.push_back(dst);
            CK(cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            return true;
        };
        if (!table(static_cast<float>(mf->num(a + "rope.freq_base", c.base_full)), d->hd_full, fac.empty() ? nullptr : &fac, d->f_full)) return false;
        if (!table(static_cast<float>(mf->num(a + "rope.freq_base_swa", c.base_swa)), d->hd_swa, nullptr, d->f_swa)) return false;
        const size_t QH = static_cast<size_t>(d->H) * std::max(d->hd_swa, d->hd_full);
        if (!alloc(gp, d->xh, 2 * static_cast<size_t>(d->Eb), err) || !alloc(gp, d->x, d->E, err) || !alloc(gp, d->xn, std::max(d->E, 1), err) || !alloc(gp, d->tmp, d->E, err) ||
            !alloc(gp, d->q, QH, err) || !alloc(gp, d->att, QH, err) || !alloc(gp, d->ffg, d->FF, err) || !alloc(gp, d->ffu, d->FF, err) || !alloc(gp, d->logits, d->V, err) ||
            !alloc(gp, d->hn, d->Eb, err) || !alloc(gp, d->part, static_cast<size_t>(d->H) * (std::max(d->hd_swa, d->hd_full) + 2) * 512, err) ||
            !alloc(gp, d->xq, static_cast<size_t>(2 * d->Eb / 32 + 8), err) || !alloc(gp, d->pos_q, 1, err) || !alloc(gp, d->pos_a, 1, err)) return false;
        d->host_logits.resize(static_cast<size_t>(d->V));
        dr = std::move(d);
        return true;
    }
    bool mtp_run(const float* xh, int pos, int* next, float* prob, float* h_next, std::string& err) {
        Drafter& d = *dr;
        Gpu& gp = g[0];
        cudaStream_t s = gp.st;
        CK(cudaSetDevice(gp.dev));
        const int E = d.E;
        int ps[2] = {pos, pos - 1};   // rope at the position the token will have; attention over what the cache holds, which is everything before it
        CK(cudaMemcpyAsync(d.xh, xh, 2 * static_cast<size_t>(d.Eb) * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(d.pos_q, &ps[0], 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(d.pos_a, &ps[1], 4, cudaMemcpyHostToDevice, s));
        launch_quant(d.xh, d.xq, 2 * d.Eb, 1, s);
        launch_mmvq(d.pre.type, d.pre.p, E, 2 * d.Eb, d.xq, d.xh, d.x, 1, s);
        for (int i = 0; i < d.nl; ++i) {
            const DLayer& l = d.L[static_cast<size_t>(i)];
            const int hd = l.swa ? d.hd_swa : d.hd_full, QD = d.H * hd;
            launch_rms(d.x, l.attn_norm, nullptr, d.xn, 1, E, c.eps, s);
            launch_quant(d.xn, d.xq, E, 1, s);
            launch_mmvq(l.q.type, l.q.p, QD, E, d.xq, d.xn, d.q, 1, s);
            launch_qprep(d.q, 1, d.H, hd, l.q_norm, c.eps, d.pos_q, l.swa ? d.f_swa : d.f_full, 1, s);
            const KV& kv = gp.kv[l.swa ? d.src_swa : d.src_full];
            const int keys = l.swa ? std::min(d.window, pos) : pos;
            const int nsplit = std::max(1, std::min(32, (keys + 127) / 128));
            launch_attention(d.q, kv.k, kv.v, d.att, d.part, 1, d.H, d.KVH, hd, kv.cap, l.swa ? d.window - 1 : 0, 1.0f, d.pos_a, nsplit, s);
            launch_quant(d.att, d.xq, QD, 1, s);
            launch_mmvq(l.o.type, l.o.p, E, QD, d.xq, d.att, d.tmp, 1, s);
            launch_rms(d.tmp, l.post_attn, d.x, d.x, 1, E, c.eps, s);
            launch_rms(d.x, l.ffn_norm, nullptr, d.xn, 1, E, c.eps, s);
            launch_quant(d.xn, d.xq, E, 1, s);
            launch_mmvq(l.gate.type, l.gate.p, d.FF, E, d.xq, d.xn, d.ffg, 1, s);
            launch_mmvq(l.up.type, l.up.p, d.FF, E, d.xq, d.xn, d.ffu, 1, s);
            launch_geglu(d.ffg, d.ffu, d.ffg, static_cast<size_t>(d.FF), c.gelu, s);
            launch_quant(d.ffg, d.xq, d.FF, 1, s);
            launch_mmvq(l.down.type, l.down.p, E, d.FF, d.xq, d.ffg, d.tmp, 1, s);
            launch_rms(d.tmp, l.post_ffn, d.x, d.x, 1, E, c.eps, s);
            launch_scale(d.x, l.out_scale, static_cast<size_t>(E), s);
        }
        launch_rms(d.x, d.out_norm, nullptr, d.xn, 1, E, c.eps, s);
        launch_quant(d.xn, d.xq, E, 1, s);
        launch_mmvq(d.emb.type, d.emb.p, d.V, E, d.xq, d.xn, d.logits, 1, s);
        launch_mmvq(d.post.type, d.post.p, d.Eb, E, d.xq, d.xn, d.hn, 1, s);
        CK(cudaMemcpyAsync(d.host_logits.data(), d.logits, static_cast<size_t>(d.V) * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(h_next, d.hn, static_cast<size_t>(d.Eb) * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        int best = 0;
        for (int i = 1; i < d.V; ++i) if (d.host_logits[i] > d.host_logits[best]) best = i;
        double z = 0;
        const float m = d.host_logits[best];
        for (int i = 0; i < d.V; ++i) z += std::exp(static_cast<double>(d.host_logits[i]) - m);
        *next = best;
        *prob = static_cast<float>(1.0 / z);
        return true;
    }

    void dbg(Gpu& gp, const char* what, const float* p, size_t cnt, int il) {
        static const bool on = getenv("GEMMA_DEBUG") != nullptr;
        if (!on || il != 0) return;
        cudaStreamSynchronize(gp.st);
        if (const char* dd = getenv("GEMMA_DUMP")) { std::vector<float> hh(cnt); cudaMemcpy(hh.data(), p, cnt * 4, cudaMemcpyDeviceToHost); FILE* fo = fopen((std::string(dd) + "/" + what).c_str(), "wb"); fwrite(hh.data(), 4, cnt, fo); fclose(fo); }
        std::vector<float> h(cnt);
        cudaMemcpy(h.data(), p, cnt * 4, cudaMemcpyDeviceToHost);
        size_t nan = 0; double ss = 0;
        for (float v : h) { if (std::isnan(v) || std::isinf(v)) ++nan; else ss += double(v) * v; }
        size_t mi = 0; for (size_t i = 0; i < cnt; ++i) if (std::fabs(h[i]) > std::fabs(h[mi])) mi = i;
        fprintf(stderr, "dbg L%d %-10s nan=%zu norm=%.4f first=%.5f max=%.3f@%zu\n", il, what, nan, std::sqrt(ss), h[0], h[mi], mi);
    }
    // GEMMA_PROF=1: wall time per kind of operation (the stream is synchronised at every mark), printed on exit - for finding where a prompt's time goes
    struct Prof { std::map<std::string, double> t; std::chrono::steady_clock::time_point last; bool on = std::getenv("GEMMA_PROF") != nullptr; int calls = 0;
        ~Prof() { if (!on || t.empty()) return; double tot = 0; for (auto& kv : t) tot += kv.second; fprintf(stderr, "[prof] total %.0f ms\n", tot * 1000); for (auto& kv : t) fprintf(stderr, "[prof] %-10s %8.1f ms %5.1f%%\n", kv.first.c_str(), kv.second * 1000, 100 * kv.second / tot); } } prof;
    void pm(cudaStream_t s, const char* what) {
        if (!prof.on) return;
        cudaStreamSynchronize(s);
        const auto now = std::chrono::steady_clock::now();
        prof.t[what] += std::chrono::duration<double>(now - prof.last).count();
        prof.last = now;
    }
    bool run_layers(Gpu& gp, int n, int pos0, std::string& err) {
        const int E = c.n_embd, H = c.n_head, KVH = c.n_kv;
        cudaStream_t s = gp.st;
        const int nl_ple = c.phys.empty() ? c.n_layers : c.n_phys;
        auto lora = [&](const Lo& lo, const float* x, float* y, int K, int N) { if (lo.A) { launch_lora(lo.A, lo.B, lo.r, lo.scale, x, gp.lt, y, n, K, N, s); pm(s, "lora"); } };
        if (prof.on) { cudaStreamSynchronize(s); prof.last = std::chrono::steady_clock::now(); }
        // a big batch goes to the tensor-core products, which take the activations as floats and merge the adapter into the weight they build
        const bool big = n >= GEMM_MIN_COLS && gemm_available();
        const Q81* xqp = big ? nullptr : gp.xq;
        auto mml = [&](const W& w, const Lo& lo, const float* x, float* y, int K, int N) {
            launch_mmvq_lora(w.type, w.p, N, K, xqp, x, y, n, s, lo.A, lo.B, lo.r, lo.scale, gp.lt);
            pm(s, "gemm");
        };
        for (int il = gp.l0; il < gp.l1; ++il) {
            if (run_T < loop_T && !is_copy.empty() && is_copy[il]) continue;
            if (tap_on) for (size_t k = 0; k < taps.size(); ++k) if (taps[k] == il) CKV(cudaMemcpyAsync(tap_host[k], gp.x, static_cast<size_t>(n) * E * 4, cudaMemcpyDeviceToHost, s));
            const LayerW& L = gp.L[il - gp.l0];
            if (L.gate_mix) CKV(cudaMemcpyAsync(gp.xin, gp.x, static_cast<size_t>(n) * E * 4, cudaMemcpyDeviceToDevice, s));
            const int hd = c.head_dim[il], QD = H * hd, KD = KVH * hd, FF = c.n_ff[il];
            const bool own = c.kv_src[il] < 0;
            const int src = own ? il : c.kv_src[il];
            const int mode = c.rope_mode(il);
            const float* fr = c.swa[il] ? gp.f_swa : gp.f_full;
            launch_rms(gp.x, L.attn_norm, nullptr, gp.xn, n, E, c.eps, s);
            pm(s, "norm");
            dbg(gp, "attn_norm", gp.xn, size_t(n) * E, il);
            if (!big) launch_quant(gp.xn, gp.xq, E, n, s);
            pm(s, "quant");
            mml(L.q, L.lq, gp.xn, gp.q, E, QD);
            dbg(gp, "q", gp.q, size_t(n) * QD, il);
            if (c.attn_gate) mml(L.agate, Lo{}, gp.xn, gp.gate, E, QD);
            launch_qprep(gp.q, n, H, hd, L.q_norm, c.eps, gp.pos, fr, mode, s);
            pm(s, "rope/kv");
            dbg(gp, "qprep", gp.q, size_t(n) * QD, il);
            if (own) {
                mml(L.k, L.lk, gp.xn, gp.k, E, KD);
                if (L.v.p) mml(L.v, L.lv, gp.xn, gp.v, E, KD);
                const float* vsrc = L.v.p ? gp.v : gp.k;
                // keys are normed and rotated, values only normed (Gemma 4); a layer without attn_v uses the raw keys as values
                launch_kvstore(gp.k, vsrc, n, KVH, hd, L.k_norm, c.v_norm, c.eps, gp.pos, fr, mode, gp.kv[il].k, gp.kv[il].v, gp.kv[il].cap, s);
            pm(s, "rope/kv");
            }
            const KV& kv = gp.kv[src];
            const int keys = c.swa[il] ? std::min(c.window, pos0 + n) : pos0 + n;
            int nsplit = std::max(1, std::min(32, (keys + 127) / 128));
            nsplit = std::max(1, std::min(nsplit, 512 / n));
            if (!(big && launch_attention_tc(gp.q, kv.k, kv.v, gp.att, n, H, KVH, hd, kv.cap, c.swa[il] ? c.window : 0, c.attn_scale, pos0, s)))
                launch_attention(gp.q, kv.k, kv.v, gp.att, gp.part, n, H, KVH, hd, kv.cap, c.swa[il] ? c.window : 0, c.attn_scale, gp.pos, nsplit, s);
            pm(s, "attention");
            dbg(gp, "attn", gp.att, size_t(n) * QD, il);
            if (c.attn_gate) launch_sigmoid_mul(gp.att, gp.gate, static_cast<size_t>(n) * QD, s);
            if (!big) launch_quant(gp.att, gp.xq, QD, n, s);
            pm(s, "quant");
            mml(L.o, L.lo, gp.att, gp.tmp, QD, E);
            dbg(gp, "o", gp.tmp, size_t(n) * E, il);
            launch_rms(gp.tmp, L.post_attn, gp.x, gp.x, n, E, c.post_eps, s);
            pm(s, "norm");
            dbg(gp, "x_attn", gp.x, size_t(n) * E, il);
            launch_rms(gp.x, L.ffn_norm, nullptr, gp.xn, n, E, c.eps, s);
            pm(s, "norm");
            if (!big) launch_quant(gp.xn, gp.xq, E, n, s);
            pm(s, "quant");
            mml(L.gate, L.lg, gp.xn, gp.ffg, E, FF);
            mml(L.up, L.lu, gp.xn, gp.ffu, E, FF);
            launch_geglu(gp.ffg, gp.ffu, gp.ffg, static_cast<size_t>(n) * FF, c.gelu, s);
            pm(s, "elementwise");
            if (!big) launch_quant(gp.ffg, gp.xq, FF, n, s);
            pm(s, "quant");
            mml(L.down, L.ld, gp.ffg, gp.tmp, FF, E);
            dbg(gp, "ffn", gp.tmp, size_t(n) * E, il);
            launch_rms(gp.tmp, L.post_ffn, gp.x, gp.x, n, E, c.post_eps, s);
            pm(s, "norm");
            dbg(gp, "x_ffn", gp.x, size_t(n) * E, il);
            if (c.ple_dim) {
                const int pd = c.ple_dim;
                launch_mmvq(L.inp_gate.type, L.inp_gate.p, pd, E, nullptr, gp.x, gp.pg, n, s);
            pm(s, "gemm");
                launch_ple_gate(gp.pg, gp.pli, gp.pg, n, pd, pd * nl_ple, P(il), s);
            pm(s, "elementwise");
                launch_mmvq(L.proj.type, L.proj.p, E, pd, nullptr, gp.pg, gp.tmp, n, s);
            pm(s, "gemm");
                launch_rms(gp.tmp, L.post_norm, gp.x, gp.x, n, E, c.eps, s);
            pm(s, "norm");
                launch_scale(gp.x, L.out_scale, static_cast<size_t>(n) * E, s);
            pm(s, "elementwise");
            }
            if (L.gate_mix) launch_gate_mix(gp.x, gp.xin, L.gate_mix, n, E, s);
            if (trace) {
                CK(cudaStreamSynchronize(s));
                std::vector<float> h(static_cast<size_t>(n) * E);
                CK(cudaMemcpy(h.data(), gp.x, h.size() * 4, cudaMemcpyDeviceToHost));
                if (static_cast<int>(trace->size()) <= il) trace->resize(static_cast<size_t>(il) + 1);
                (*trace)[il] = std::move(h);
            }
        }
        return true;
    }

    bool head(Gpu& gp, int n, bool all, float* out, float* h_out, std::string& err) {
        cudaStream_t s = gp.st;
        const int E = c.n_embd, V = c.n_vocab;
        const int first = all ? 0 : n - 1;
        for (int r0 = first; r0 < n; r0 += MAX_COLS) {
            const int m = std::min(MAX_COLS, n - r0);
            launch_rms(gp.x + static_cast<size_t>(r0) * E, gp.out_norm, nullptr, gp.xn, m, E, c.eps, s);
            if (h_out) CK(cudaMemcpyAsync(h_out + static_cast<size_t>(r0 - first) * E, gp.xn, static_cast<size_t>(m) * E * 4, cudaMemcpyDeviceToHost, s));
            launch_quant(gp.xn, gp.xq, E, m, s);
            launch_mmvq(gp.head.type, gp.head.p, V, E, gp.xq, gp.xn, gp.logits, m, s);
            launch_softcap(gp.logits, static_cast<size_t>(m) * V, c.logit_scale, c.softcap, s);
            CK(cudaMemcpyAsync(out + static_cast<size_t>(r0 - first) * V, gp.logits, static_cast<size_t>(m) * V * 4, cudaMemcpyDeviceToHost, s));
        }
        CK(cudaStreamSynchronize(s));
        return true;
    }

    bool fwd(const float* emb, const int* ple_ids, int n, int pos0, float* logits, bool all, float* h_out, std::string& err) {
        if (n <= 0 || n > o.chunk) { err = "a forward pass takes 1.." + std::to_string(o.chunk) + " tokens"; return false; }
        if (pos0 + n > o.ctx) { err = "the context (" + std::to_string(o.ctx) + " tokens) is full"; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        const int E = c.n_embd;
        pos_host.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) pos_host[i] = pos0 + i;
        for (size_t gi = 0; gi < g.size(); ++gi) {
            Gpu& gp = g[gi];
            CK(cudaSetDevice(gp.dev));
            CK(cudaMemcpyAsync(gp.pos, pos_host.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, gp.st));
            if (gp.first) {
                CK(cudaMemcpyAsync(gp.x, emb, static_cast<size_t>(n) * E * 4, cudaMemcpyHostToDevice, gp.st));
                if (c.ple_dim) {
                    const int pd = c.ple_dim, nl = c.phys.empty() ? c.n_layers : c.n_phys, W = pd * nl;
                    ple_host.resize(static_cast<size_t>(n) * W);
                    const float k = std::sqrt(static_cast<float>(pd));
                    for (int i = 0; i < n; ++i) {
                        const int id = ple_ids ? ple_ids[i] : 0;
                        dequant_row(ple_tab->type, ple_tab->data + static_cast<size_t>(id) * ple_tab->row_bytes(), static_cast<uint64_t>(W), ple_host.data() + static_cast<size_t>(i) * W);
                    }
                    for (auto& v : ple_host) v *= k;
                    CK(cudaMemcpyAsync(gp.pli, ple_host.data(), ple_host.size() * 4, cudaMemcpyHostToDevice, gp.st));
                    launch_mmvq(gp.ple_proj.type, gp.ple_proj.p, W, E, nullptr, gp.x, gp.tmpw, n, gp.st);
                    launch_scale(gp.tmpw, 1.f / std::sqrt(static_cast<float>(E)), static_cast<size_t>(n) * W, gp.st);
                    launch_rms(gp.tmpw, gp.ple_norm, nullptr, gp.tmpw, n * nl, pd, c.eps, gp.st);
                    launch_add(gp.pli, gp.tmpw, static_cast<size_t>(n) * W, gp.st);
                    launch_scale(gp.pli, 0.70710678f, static_cast<size_t>(n) * W, gp.st);
                    CK(cudaStreamSynchronize(gp.st));   // ple_host is reused by the next call
                }
            } else {
                Gpu& pv = g[gi - 1];
                CK(cudaStreamSynchronize(pv.st));
                CK(cudaMemcpyPeerAsync(gp.x, gp.dev, pv.x, pv.dev, static_cast<size_t>(n) * E * 4, gp.st));
            }
            if (!run_layers(gp, n, pos0, err)) return false;
            if (gp.last && logits) { if (!head(gp, n, all, logits, h_out, err)) return false; }
        }
        for (auto& gp : g) { CK(cudaSetDevice(gp.dev)); CK(cudaStreamSynchronize(gp.st)); }
        CK(cudaGetLastError());
        last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
};

Engine::Engine() : p_(new Impl) {}
Engine::~Engine() {
    if (!p_) return;
    for (float* h : p_->tap_host) cudaFreeHost(h);
    for (auto& gp : p_->g) {
        cudaSetDevice(gp.dev);
        for (void* a : gp.allocs) cudaFree(a);
        if (gp.st) cudaStreamDestroy(gp.st);
    }
}
const ModelCfg& Engine::cfg() const { return p_->c; }
int Engine::ctx() const { return p_->o.ctx; }
int Engine::chunk() const { return p_->o.chunk; }
double Engine::last_ms() const { return p_->last_ms; }
int Engine::device() const { return p_->g.empty() ? 0 : p_->g[0].dev; }
int Engine::rollback_slack() const { return std::max(p_->o.chunk, 4096) - 0; }
std::string Engine::describe() const { return p_->info; }
void Engine::set_trace(std::vector<std::vector<float>>* t) { p_->trace = t; }
bool Engine::set_taps(const std::vector<int>& layers, std::string& err) {
    for (float* h : p_->tap_host) cudaFreeHost(h);
    p_->tap_host.clear();
    p_->taps.clear();
    for (int il : layers) if (il < 0 || il >= p_->c.n_layers) { err = "tap layer " + std::to_string(il) + " is outside the model's " + std::to_string(p_->c.n_layers) + " layers"; return false; }
    for (size_t k = 0; k < layers.size(); ++k) {
        float* h = nullptr;
        CK(cudaHostAlloc(&h, static_cast<size_t>(p_->o.chunk) * p_->c.n_embd * 4, cudaHostAllocPortable));
        p_->tap_host.push_back(h);
    }
    p_->taps = layers;
    return true;
}
void Engine::capture_taps(bool on) { p_->tap_on = on && !p_->taps.empty(); }
const float* Engine::tap_rows(int k) const { return k >= 0 && k < static_cast<int>(p_->tap_host.size()) ? p_->tap_host[static_cast<size_t>(k)] : nullptr; }
const GgufFile& Engine::gguf() const { return *p_->f; }
bool Engine::set_passes(int n) {
    Impl& p = *p_;
    if (!p.lf) return false;
    const int t = std::max(1, std::min(n > 0 ? n : (p.o.loop_passes > 0 ? p.o.loop_passes : p.loop_T), p.loop_T));
    if (t == p.run_T) return false;
    p.run_T = t;
    return true;
}
int Engine::passes() const { return p_->lf ? p_->run_T : 1; }
int Engine::max_passes() const { return p_->lf ? p_->loop_T : 1; }
std::string Engine::loop_info() const {
    std::string out;
    if (p_->lf) {
        char b[96];
        snprintf(b, sizeof b, " loop_passes=%d loop_max_passes=%d loop_core=%d-%d", p_->run_T, p_->loop_T, p_->core0, p_->core1 - 1);
        out = b;
    }
    if (p_->af) out += " lora=1";
    if (p_->dr) out += " mtp=1 mtp_draft=" + std::to_string(p_->o.mtp_draft);
    return out;
}
bool Engine::forward(const float* emb, const int* ple_ids, int n, int pos0, float* logits, bool all, std::string& err) { return p_->fwd(emb, ple_ids, n, pos0, logits, all, nullptr, err); }
bool Engine::forward_h(const float* emb, const int* ple_ids, int n, int pos0, float* logits, bool all, float* h_out, std::string& err) { return p_->fwd(emb, ple_ids, n, pos0, logits, all, h_out, err); }
bool Engine::has_mtp() const { return p_->dr != nullptr; }
int Engine::mtp_draft() const { return p_->o.mtp_draft; }
bool Engine::mtp_step(int token, const float* h_in, int pos, int* next, float* prob, float* h_next, std::string& err) {
    if (!p_->dr) { err = "no MTP drafter loaded (--mtp)"; return false; }
    if (pos < 1) { err = "mtp_step: nothing in the cache to read yet"; return false; }
    const int Eb = p_->dr->Eb;
    std::vector<float> xh(2 * static_cast<size_t>(Eb));
    if (!embed(&token, 1, xh.data(), err)) return false;
    std::memcpy(xh.data() + Eb, h_in, static_cast<size_t>(Eb) * 4);
    return p_->mtp_run(xh.data(), pos, next, prob, h_next, err);
}

bool Engine::embed(const int* ids, int n, float* out, std::string& err) const {
    const ModelCfg& c = p_->c;
    const TensorInfo* t = p_->tok;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= c.n_vocab) { err = "token id " + std::to_string(ids[i]) + " is outside the vocabulary"; return false; }
        float* row = out + static_cast<size_t>(i) * c.n_embd;
        dequant_row(t->type, t->data + static_cast<size_t>(ids[i]) * t->row_bytes(), static_cast<uint64_t>(c.n_embd), row);
        if (c.arch == Arch::Gemma4) { for (int j = 0; j < c.n_embd; ++j) row[j] *= c.embed_scale; }
        else if (c.embed_norm) {
            double ss = 0;
            for (int j = 0; j < c.n_embd; ++j) ss += static_cast<double>(row[j]) * row[j];
            const float r = 1.f / std::sqrt(static_cast<float>(ss / c.n_embd) + c.eps);
            for (int j = 0; j < c.n_embd; ++j) row[j] *= r;
        }
    }
    return true;
}

std::unique_ptr<Engine> Engine::create(const std::string& path, const Options& o, std::string& err) {
    std::unique_ptr<Engine> e(new Engine());
    Impl& p = *e->p_;
    p.o = o;
    p.f = GgufFile::open(path, err);
    if (!p.f) return nullptr;
    if (!read_config(*p.f, p.c, err)) return nullptr;
    p.c.n_phys = p.c.n_layers;
    if (!o.loop_file.empty() && !p.build_virtual(err)) return nullptr;
    if (!o.lora_file.empty()) {
        p.af = GgufFile::open(o.lora_file, err);
        if (!p.af) { err = "--lora " + o.lora_file + ": " + err; return nullptr; }
        if (p.af->str("general.type") != "adapter" || p.af->str("adapter.type", "lora") != "lora") { err = "--lora " + o.lora_file + " is not a LoRA adapter GGUF"; return nullptr; }
        if (p.af->str("general.architecture") != p.f->str("general.architecture")) {
            err = "--lora " + o.lora_file + " is made for '" + p.af->str("general.architecture") + "', this model is '" + p.f->str("general.architecture") + "'";
            return nullptr;
        }
        for (const auto& ti : p.af->tensors()) p.lora_left.insert(ti.name);
    }
    p.tok = p.f->tensor("token_embd.weight");
    if (p.c.ple_dim) {
        p.ple_tab = p.f->tensor("per_layer_token_embd.weight");
        if (!p.ple_tab) { err = "per_layer_token_embd.weight missing"; return nullptr; }
        if (const TensorInfo* rf = p.f->tensor("rope_freqs.weight")) {
            p.rope_factors.resize(rf->elements());
            dequant_row(rf->type, rf->data, rf->elements(), p.rope_factors.data());
        }
    }
    if (!p.plan(err)) return nullptr;
    for (auto& gp : p.g) {
        if (!p.load_gpu(gp, err)) return nullptr;
        char b[160];
        snprintf(b, sizeof b, "%sgpu%d:layers_%d-%d", p.info.empty() ? "" : ",", gp.dev, gp.l0, gp.l1 - 1);
        p.info += b;
    }
    if (!o.mtp_file.empty() && !p.load_drafter(err)) return nullptr;
    if (!p.lora_left.empty()) {
        err = "--lora: " + std::to_string(p.lora_left.size()) + " tensor(s) of the adapter fit nothing in this model (first: " + *p.lora_left.begin() + "); the engine applies attention and feed-forward adapters only";
        return nullptr;
    }
    return e;
}

}  // namespace strata::gemma
