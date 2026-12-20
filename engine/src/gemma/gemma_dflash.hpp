// src/gemma/gemma_dflash.hpp - the DFlash2 drafter for Muse-Glimmer (`dflash-*.gguf`, general.architecture = dflash).
//
// A DFlash drafter guesses a whole block of tokens in ONE pass: its input is the last token followed by mask tokens, it reads the target's hidden states
// (the input rows of a few target layers, `dflash.target_layers`) through a cache of its own, and it attends over that cache and over the block (no causal mask).
// DFlash2 then picks the block's tokens from a lattice: for every block position the 16 best candidates (by the drafter's logits through the TARGET's output head),
// and a pairwise score between the candidates of neighbouring positions (selector_* tensors); the walk takes the best successor position by position.
//
// The drafter has no embeddings and no head of its own: it takes the target's token_embd rows (raw, without Muse's input norm) and output matrix.
// Everything is read from the GGUFs the way llama.cpp's src/models/dflash.cpp, dflash2.cpp and common/speculative.cpp do it; see docs/GEMMA_DFLASH.md.
#pragma once
#include "gemma_gguf.hpp"

#include <memory>
#include <string>
#include <vector>

namespace strata::gemma {

class DFlash {
public:
    // `target`: the target model's GGUF (its token_embd and output rows are used; it must outlive the drafter).  n_embd and n_vocab are the target's.
    static std::unique_ptr<DFlash> create(const std::string& path, const GgufFile& target, int n_embd, int n_vocab, int gpu, std::string& err);
    ~DFlash();
    const std::vector<int>& taps() const;      // target layers whose input rows the drafter reads, in the order of its `fc`
    int block() const;                         // tokens per block (the anchor included): it drafts block() - 1 at most
    int window() const;                        // keys the drafter's attention reaches back to (the cache holds this many positions)
    int device() const;
    std::string describe() const;
    // context features: rows[k] points at n x n_embd floats (the input rows of target layer taps()[k] for positions pos0 .. pos0 + n - 1)
    bool inject(const float* const* rows, int n, int pos0, std::string& err);
    int end() const;                           // context is complete up to (not including) this position
    void rollback(int end);                    // positions from `end` on are to be written again
    // draft the block after `id_last`, which sits at position end() (the target has not run it yet).  At most `want` ids; the walk stops at a step whose confidence
    // (softmax of the selector's scores at the best successor) is below min_p.  conf[i] is the confidence of id i.
    bool draft(int id_last, int want, float min_p, std::vector<int>& out, std::vector<float>* conf, std::string& err);
    // timing of the last calls, milliseconds
    double last_inject_ms() const;
    double last_draft_ms() const;
private:
    DFlash();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::gemma
