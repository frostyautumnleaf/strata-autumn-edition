// q3_sampler.hpp - picks the next token from a row of logits, and guesses the ones after it from the text so far (host only).
//
// The filters run in ComfyUI's order (comfy/text_encoders/llama.py, sample_token): penalties on the tokens written so far, temperature, top-k, min-p, top-p.  The random
// numbers are this program's own, so a seed gives the same text on every run here, but not the text ComfyUI's generator would give.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

namespace strata::qwen3vl {

struct Sampling {
    bool sample = true;
    double temperature = 1.0, top_p = 1.0, min_p = 0.0, repetition_penalty = 1.0, presence_penalty = 0.0;
    int top_k = 0;
    uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(const Sampling& o) : opt(o), rng(o.seed) {}

    // the next token; `seen` = the tokens written so far
    int pick(const float* logits, int vocab, const std::unordered_set<int>& seen) {
        row.assign(logits, logits + vocab);
        if (opt.repetition_penalty != 1.0 || opt.presence_penalty != 0.0) {
            for (int t : seen) {
                float& x = row[(size_t) t];
                x = (float) ((x < 0 ? x * opt.repetition_penalty : x / opt.repetition_penalty) - opt.presence_penalty);
            }
        }
        if (!opt.sample || opt.temperature == 0.0) return (int) (std::max_element(row.begin(), row.end()) - row.begin());
        idx.resize((size_t) vocab);
        std::iota(idx.begin(), idx.end(), 0);
        const size_t k = opt.top_k > 0 ? std::min((size_t) opt.top_k, (size_t) vocab) : (size_t) vocab;
        auto more = [&](int a, int b) { return row[(size_t) a] != row[(size_t) b] ? row[(size_t) a] > row[(size_t) b] : a < b; };
        if (k < (size_t) vocab) {
            std::nth_element(idx.begin(), idx.begin() + (long) k, idx.end(), more);
            idx.resize(k);
        }
        std::sort(idx.begin(), idx.end(), more);
        const double best = row[(size_t) idx[0]];
        prob.resize(k);
        double sum = 0;
        for (size_t i = 0; i < k; ++i) sum += prob[i] = std::exp((row[(size_t) idx[i]] - best) / opt.temperature);
        size_t keep = k;
        if (opt.min_p > 0)          // descending: everything from the first one below the bar goes
            while (keep > 1 && prob[keep - 1] < opt.min_p * prob[0]) sum -= prob[--keep];
        if (opt.top_p < 1.0) {
            double run = 0;
            size_t n = 0;
            while (n < keep) {
                run += prob[n++];
                if (run >= opt.top_p * sum) break;
            }
            keep = std::max<size_t>(1, n);
            sum = run;
        }
        double u = (double) (rng() >> 11) * 0x1.0p-53 * sum;
        for (size_t i = 0; i < keep; ++i) {
            u -= prob[i];
            if (u < 0) return idx[i];
        }
        return idx[keep - 1];
    }

private:
    Sampling opt;
    std::mt19937_64 rng;
    std::vector<float> row;
    std::vector<int> idx;
    std::vector<double> prob;
};

// Guesses what comes next by finding the last place the end of the text already appeared (prompt included) and copying what followed there.  The model checks every
// guess in the same pass that reads it, so a wrong one costs a little time and never changes the text.
struct Lookup {
    int longest = 8, shortest = 1;

    // up to `most` tokens; ids below 0 (pictures) match nothing.  *match = how many tokens agreed
    std::vector<int> guess(const std::vector<int>& text, int most, int* match) const {
        const int n = (int) text.size();
        int best = 0, at = -1;
        for (int e = n - 2; e >= shortest - 1 && best < longest; --e) {       // e: the last token of the earlier place
            int k = 0;
            while (k < longest && e - k >= 0 && text[(size_t) (e - k)] >= 0 && text[(size_t) (e - k)] == text[(size_t) (n - 1 - k)]) ++k;
            if (k >= shortest && k > best) {
                best = k;
                at = e;
            }
        }
        *match = best;
        std::vector<int> g;
        for (int i = at + 1; at >= 0 && i < n && (int) g.size() < most && text[(size_t) i] >= 0; ++i) g.push_back(text[(size_t) i]);
        return g;
    }
};

}  // namespace strata::qwen3vl
