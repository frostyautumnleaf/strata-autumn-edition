// include/strata/live/model.hpp - the running model as strata/live/weights.hpp looks at it (docs/LIVE_WEIGHTS.md).
//
// The tensors are the GGUF's, by the names this engine shows them under (a merged matrix is shown as its parts).  For each
// one this knows every place the engine computes from: the pack's arena or the native copy on the card for a dense
// matrix, the arena in main memory and the cache slot on the card for a routed expert.  A write goes to all of them.
//
// A tensor whose engine form is not the file's own (the pack's canonical planes, a repacked expert) is listed with the
// reason it cannot be changed, and read from the file.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/live/weights.hpp"

#include <functional>
#include <memory>

namespace strata::core {
class WeightTable;
class NativeHead;
class NativeEmbed;
class ExpertCache;
}

namespace strata::live {

class Model : public View {
public:
    struct Parts {
        const core::WeightTable* dense = nullptr;
        const core::NativeHead* head = nullptr;
        const core::NativeEmbed* embed = nullptr;
        core::ExpertCache* cache = nullptr;                               ///< the experts on the card; may be null
        const std::vector<int32_t>* slots = nullptr;                      ///< by layer * n_expert + expert: the slot, or -1
        std::function<uint8_t*(int64_t layer, int64_t expert)> expert;    ///< the arena's own bytes of an expert, or null
        std::string expert_why;                                           ///< why the experts cannot be changed (empty: they can)
        int64_t n_layers = 0, n_expert = 0;
    };

    /// `shards`: the files given with --native.  Throws std::runtime_error when they cannot be read.
    Model(const std::vector<std::string>& shards, Parts parts);

    size_t row_bytes(int t) const override { return at_[(size_t) t].row; }
    std::pair<int, size_t> block(int t) const override { return {at_[(size_t) t].per, (size_t) at_[(size_t) t].block}; }
    void get(int t, int64_t r0, int64_t n, uint8_t* raw) override;
    void put(int t, int64_t r0, int64_t n, const uint8_t* raw) override;
    void file(int t, int64_t r0, int64_t n, uint8_t* raw) override;
    void decode(int t, const uint8_t* raw, int64_t n, float* out) const override;
    bool encode(int t, const float* in, int64_t n, uint8_t* raw) const override;
    bool scaled(int t, const uint8_t* raw, int64_t n, double x, uint8_t* out) const override;

private:
    struct At {
        uint32_t type = 0;
        size_t row = 0;               ///< bytes of one row, as in the file
        int per = 0;                  ///< the numbers of one block, and its bytes
        int block = 0;
        const uint8_t* file = nullptr;
        uint8_t* card = nullptr;      ///< a dense matrix on the card, in the file's own form
        int layer = -1, role = -1;    ///< a routed expert's matrix: 0 gate, 1 up, 2 down
        int64_t rows = 0;             ///< of one expert
    };
    std::vector<At> at_;
    std::unique_ptr<GgufModel> model_;
    std::vector<std::unique_ptr<uint8_t[]>> kept_;   ///< tensors the engine holds in another form, as they were loaded
    Parts p_;

    template <class F> void experts(const At& a, int64_t r0, int64_t n, F f) const;   ///< f(expert, its first row, rows, done before)
};

}  // namespace strata::live
