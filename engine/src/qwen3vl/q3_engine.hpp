// q3_engine.hpp - runs a Qwen3 / Qwen3-VL language model with every layer split over the cards.
//
// Each card holds a share of every layer: whole key/value heads with their eight query heads, a slice of the MLP's width and a slice of the head's rows.  All cards
// work on the same layer at the same time and add up their shares twice a layer (after the attention and after the MLP).  The shares travel through page-locked host
// memory: a card writes its own there and waits, on the GPU, for the others' (stream memory operations).  No card writes into another card's memory, so plain GeForce
// cards without peer access work, and the processor takes no part in a layer.
#pragma once

#include "q3_model.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::qwen3vl {

struct Options {
    std::vector<int> cards;           // CUDA device numbers
    std::vector<double> shares;       // relative size of each card's share, empty: equal
    int chunk = 0;                    // prompt tokens read together; 0: up to 2048, as many as the video memory allows
    int readers = 0;                  // threads that read the model files, for each card; 0: 3, or 8 for a GGUF, whose weights are turned while they are read
    size_t reserve_mib = 64;          // video memory left free on each card
    bool profile = false;             // time every step (slower)
};

struct Prompt {
    int n = 0;
    const int* ids = nullptr;         // n token ids; the ones at picture rows are not used
    const int* pos = nullptr;         // [3][n] rope positions (time, height, width), or null: 0, 1, 2 ...
    int visual = 0;                   // picture tokens
    const int* visual_row = nullptr;  // where each of them is in the prompt, ascending
    const float* visual_embed = nullptr;   // [visual][hidden]
    int deepstack = 0;                // how many of the first layers get features of the vision tower added
    const float* deepstack_embed = nullptr;   // [deepstack][visual][hidden]
};

struct EngineState;

class Engine {
public:
    Engine(const Model& m, const Options& o);
    ~Engine();

    // The most tokens, up to `want`, that fit in the free video memory beside the weights (at least 256; reserve() says if even that is too much).
    int fit(int want);
    // Takes the video memory for the weights and for `ctx` tokens.  Throws when a card is too small.
    void reserve(int ctx);
    // Reads the weights onto the cards (once).
    void load();
    // Starts a new text.  Returns the logits after its last token, vocab floats, valid until the next call.
    const float* prompt(const Prompt& p);
    // Reads T (1..8) tokens at cache position `at` (what is there or after it is forgotten).  Returns [T][vocab] logits.
    const float* decode(const int* ids, int T, int at);

    std::string plan() const;         // what each card holds, for the log
    std::string profile() const;      // the time by step (Options::profile)
    int vocab() const;

private:
    std::unique_ptr<EngineState> s;
};

}  // namespace strata::qwen3vl
