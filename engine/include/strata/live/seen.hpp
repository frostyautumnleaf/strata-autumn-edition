// include/strata/live/seen.hpp - what a window leaves behind for a trace (docs/LIVE_WEIGHTS.md): the first row's state after
// every layer, its routed experts, and what the output matrix was multiplied with.
//
// Off (all null) unless the engine was started with STRATA_LIVE=1: the window then records no copy.  On, the copies are a
// part of the captured graph; each is one row of a few KB on the card.
#pragma once

#include <cstdint>

namespace strata::live {

struct WindowTrace {
    float* states = nullptr;    ///< device [n_layers][hc * n_embd]
    int32_t* experts = nullptr; ///< device [n_layers][k]
    float* mixed = nullptr;     ///< device [n_embd]
};

inline WindowTrace& window_trace() { static WindowTrace t; return t; }

}  // namespace strata::live
