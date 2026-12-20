// src/gemma/gemma_serve.hpp - `strata-gemma --serve`: Strata's engine line protocol (the one of strata-ling32 and Hy4) over the Gemma 4 / Muse-Glimmer engine.
//
//   stdout, at start:     INFO engine=strata-gemma-serve-0 arch=gemma4|muse-glimmer backend=cuda model=F layers=N vocab=V chunk=N session_reuse=1 images=0|1 ...    then   READY <max_ctx> stop
//   stdin, per request:   GEN <max_new> [temperature=F top_p=F top_k=N seed=N] [image=<path> ...] [mtp=0|1] id,id,...
//   stdout, per request:  [RESUME n]  [IMG i n]  PP <done> <total> <ms> <tok/s>  T <id> ...  STAT ...  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin, any time:      STOP  (end the running request at the next token / chunk boundary)      QUIT (or EOF)
//   errors:               ERR <text>
// Only protocol lines go to stdout; everything else goes to stderr.  The tokenizer and the chat template stay in Python (ids in, ids out).
#pragma once
#include "gemma_dflash.hpp"
#include "gemma_engine.hpp"

#include <string>
#include <vector>

namespace strata::gemma {

struct ServeOpts {
    std::vector<int> eos;            // ids that end a reply (the dialect's end-of-turn ids)
    std::string mmproj;              // the multimodal projector GGUF (pictures), empty: text only
    std::vector<int> vision_gpus;     // more cards that encode pictures in parallel (each holds a copy of the picture tower)
    int image_min_tokens = 0, image_max_tokens = 1120;
    int image_token = 258880, image_begin = 255999, image_end = 258882;   // Gemma 4: <|image|>, <|image>, <image|>
    float mtp_min_p = 0.f;           // MTP: a drafted token whose probability (by the drafter) is below this ends the round's drafting
    DFlash* dflash = nullptr;        // Muse-Glimmer's DFlash2 drafter (--dflash): guesses a block of tokens per round, the model checks them in one pass
    int dflash_draft = 15;           // tokens it may guess per round (block size - 1 at most)
    float dflash_min_p = 0.f;        // the walk stops at a step whose confidence is below this
};

int run_serve(Engine& e, const std::string& model, const ServeOpts& so);

}  // namespace strata::gemma
