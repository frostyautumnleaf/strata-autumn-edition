// src/gemma/gemma_engine.hpp - the strata-gemma engine: Gemma 4 (E2B/E4B style: per-layer embeddings, shared KV, sliding and full layers, logit softcap) and
// Muse-Glimmer (dense, sliding 3:1, attention output gate, adjacent-pair rope on the sliding layers only, logit scale and softcap), straight from a GGUF.
#pragma once
#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"

#include <memory>
#include <string>
#include <vector>

namespace strata::gemma {

enum class Arch { Gemma4, Muse };

struct ModelCfg {
    Arch arch = Arch::Gemma4;
    int n_layers = 0, n_phys = 0, n_embd = 0, n_head = 0, n_kv = 0, n_vocab = 0, window = 0, ple_dim = 0;
    float eps = 1e-6f, post_eps = 1e-6f, softcap = 0.f, logit_scale = 1.f, attn_scale = 1.f, embed_scale = 1.f;
    bool gelu = true, embed_norm = false, attn_gate = false, v_norm = false;
    float base_full = 1e6f, base_swa = 1e4f;
    std::vector<int> head_dim, n_ff, kv_src;   // kv_src: -1 = the layer owns its cache
    std::vector<char> swa;
    std::vector<int> phys;                     // looped model: the physical layer behind each virtual layer (empty: identity)
    int max_hd() const { int m = 0; for (int h : head_dim) if (h > m) m = h; return m; }
    int max_ff() const { int m = 0; for (int h : n_ff) if (h > m) m = h; return m; }
    int rope_mode(int il) const { return arch == Arch::Muse ? (swa[il] ? 2 : 0) : 1; }
};

bool read_config(const GgufFile& f, ModelCfg& c, std::string& err);

struct Options {
    std::vector<int> gpus{0};
    std::vector<int> split;      // layers per GPU (empty: by free memory)
    int ctx = 8192;
    int chunk = 256;             // tokens per forward pass
    size_t reserve_mib = 1024;   // VRAM kept free per GPU
    std::string loop_file;       // looped model: the adapter + gates GGUF made by tools/gemma_loop_pack.py (empty: the plain model)
    int loop_passes = 0;         // passes to run by default (0: the file's)
    std::string lora_file;       // an ordinary LoRA adapter GGUF (llama.cpp's format, e.g. an Autumn Conditioning adapter.gguf), applied on every pass of every layer
    float lora_scale = 1.f;      // multiplies the adapter's own alpha/rank
    std::string mtp_file;        // Gemma 4's multi-token-prediction drafter (a `gemma4-assistant` GGUF): a small model that guesses the next tokens from the main model's last hidden state
    int mtp_draft = 3;           // tokens it guesses per round (the main model then checks them all in one pass)
};

class Engine {
public:
    static std::unique_ptr<Engine> create(const std::string& path, const Options& o, std::string& err);
    ~Engine();
    const ModelCfg& cfg() const;
    int ctx() const;
    int chunk() const;
    // Run n tokens whose input rows are `emb` (n x n_embd, already scaled as the model wants) at positions pos0.. ; `ple_ids` are the per-layer-embedding
    // token ids (Gemma 4; null for Muse).  When `logits` is not null it receives the logits of the LAST row (n_vocab floats), or of every row when all is true.
    bool forward(const float* emb, const int* ple_ids, int n, int pos0, float* logits, bool all, std::string& err);
    // forward() that also returns the hidden state after the final norm (what the head reads) of the rows that logits are made for: n x n_embd when `all`, else 1 x n_embd; h_out may be null
    bool forward_h(const float* emb, const int* ple_ids, int n, int pos0, float* logits, bool all, float* h_out, std::string& err);
    // multi-token prediction (--mtp): the drafter's guess for the token after `token` (which will be fed at `pos`), given the main model's hidden state `h_in` (n_embd floats) of the row before it.
    // It reads the main model's KV cache, so every position < pos must be in it.  Gives the guessed token, its probability and the hidden state for the next guess.
    bool has_mtp() const;
    int mtp_draft() const;
    bool mtp_step(int token, const float* h_in, int pos, int* next, float* prob, float* h_next, std::string& err);
    // rows of the embedding table, scaled like the model's input (token ids -> n x n_embd), on the host
    bool embed(const int* ids, int n, float* out, std::string& err) const;
    // timing of the last forward calls, for the self test
    double last_ms() const;
    int device() const;                 // the first card (pictures are encoded there)
    int rollback_slack() const;         // how many positions the sliding caches can be wound back
    // looped model: passes 1..max_passes() (1 skips the repeated layers); true when the setting changed (the caches then no longer match)
    bool set_passes(int n);
    int passes() const;
    int max_passes() const;
    std::string loop_info() const;
    std::string describe() const;
    // dump hook: copy the hidden state after each layer of the next forward (host buffers n x n_embd), for debugging against a reference
    void set_trace(std::vector<std::vector<float>>* t);
    // DFlash: the residual stream that ENTERS the named layers (what a drafter was trained on) of every forward call while capture is on, in host buffers: tap_rows(k) points at
    // n x n_embd floats of layers[k] (n = the rows of the last forward call), valid until the next call
    bool set_taps(const std::vector<int>& layers, std::string& err);
    void capture_taps(bool on);
    const float* tap_rows(int k) const;
    const GgufFile& gguf() const;
private:
    Engine();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::gemma
