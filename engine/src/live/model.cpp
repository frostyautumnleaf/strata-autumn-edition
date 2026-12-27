// src/live/model.cpp - see include/strata/live/model.hpp.
#include "strata/live/model.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/live/quant.hpp"
#include "strata/quant/dequant.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>

namespace strata::live {
namespace {

void copy(void* to, const void* from, size_t bytes) {
    if (cudaMemcpy(to, from, bytes, cudaMemcpyDefault) != cudaSuccess) {
        const std::string why = cudaGetErrorString(cudaGetLastError());
        throw Error{500, "a copy to or from the card failed: " + why};
    }
}

// the layer of blk.<n>.<rest>, or -1
int layer_of(const std::string& name) { return name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1; }

int role_of(const std::string& name) {
    static const char* const ends[] = {".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight"};
    for (int i = 0; i < 3; ++i) if (name.ends_with(ends[i])) return i;
    return -1;
}

}  // namespace

Model::Model(const std::vector<std::string>& shards, Parts parts) : model_(std::make_unique<GgufModel>(shards)), p_(std::move(parts)) {
    const auto& layout = kernels::cpu::expert_layout();
    for (size_t s = 0; s < model_->size(); ++s) {
        const GgufFile& file = model_->shard(s);
        for (const TensorInfo& t : file.tensors()) {
            At a;
            Info i;
            const uint64_t bytes = tensor_payload_bytes(t);
            if (bytes == 0 || t.shape[0] == 0) continue;
            i.name = t.name;
            i.type = i.stored = gguf_type_name(t.type);
            i.cols = (int64_t) t.shape[0];
            for (size_t d = 1; d < t.shape.size(); ++d) i.rows = (d == 1 ? 1 : i.rows) * (int64_t) t.shape[d];
            i.rows = std::max<int64_t>(i.rows, 1);
            i.mats = t.shape.size() > 2 ? (int64_t) t.shape[2] : 1;
            i.layer = layer_of(t.name);
            a.type = t.type;
            a.row = (size_t) (bytes / (uint64_t) i.rows);
            a.file = file.tensor_data(t);
            block_geometry(t.type, a.per, a.block);
            const int role = role_of(t.name);
            const core::WeightRef* w = p_.dense ? p_.dense->find(t.name) : nullptr;
            // a dense matrix the engine holds in another form than the file's: what it holds now, before any change, is
            // what "as loaded" means for it
            const auto snapshot = [&](uint32_t type, uint8_t* card) {
                a.type = type;
                block_geometry(type, a.per, a.block);
                a.row = (size_t) (i.cols / a.per) * (size_t) a.block;
                a.card = card;
                auto kept = std::make_unique<uint8_t[]>(a.row * (size_t) i.rows);
                copy(kept.get(), card, a.row * (size_t) i.rows);
                a.file = kept.get();
                kept_.push_back(std::move(kept));
                i.stored = gguf_type_name(type);
            };
            if (i.layer >= p_.n_layers) i.why = "it belongs to the drafter, which only guesses words ahead and keeps its own copy";
            else if (t.name == "per_layer_token_embd.weight") i.why = "its rows are read from the drive when a word needs them";
            else if (role >= 0) {
                i.where = "main memory, the most used experts also on the card";
                a.layer = i.layer;
                a.role = role;
                a.rows = i.rows / std::max<int64_t>(1, i.mats);
                i.why = p_.expert_why;
                if (i.why.empty()) {
                    const auto& f = layout.fmt[(size_t) i.layer];
                    if (!layout.native || layout.bytes.empty() || i.mats != p_.n_expert || (uint32_t) (role == 2 ? f.d_type : f.gu_type) != t.type ||
                        (role == 2 ? f.d_row : f.gu_row) != a.row || f.had_block != 0)
                        i.why = "the experts of this layer are kept in another form than the file's";
                }
            } else if (t.name == "output.weight") {
                i.where = "the card";
                if (p_.head == nullptr || !p_.head->loaded() || (uint32_t) p_.head->type() != t.type) i.why = "the output matrix is kept in Strata's own form";
                else if (p_.head->bitplane() != nullptr || p_.head->is_split()) i.why = "the output matrix is kept in more than one form";
                else a.card = (uint8_t*) const_cast<void*>(p_.head->weights());
                if (p_.head != nullptr && p_.head->on_host()) i.where = "main memory";
            } else if (t.name == "token_embd.weight") {
                i.where = p_.embed != nullptr && p_.embed->in_vram() ? "the card" : "main memory";
                if (p_.embed == nullptr || p_.embed->data() == nullptr || (uint32_t) p_.embed->type() != t.type) i.why = "the word table is kept in Strata's own form";
                else a.card = (uint8_t*) const_cast<void*>(p_.embed->data());
            } else if (w == nullptr) i.why = "the engine does not use it";
            else {
                i.where = "the card";
                const int8_t* q = nullptr;
                const void* half = nullptr;
                int in = 0, out = 0;
                if (w->hc_q8 != nullptr || w->q8_scale != nullptr) i.why = "it is kept in more than one form";
                else if (w->native_data != nullptr) {
                    if (kernels::native_q8_0_packed_lookup(w->native_data, &q, &half, &in, &out) || (w->native_type == 14 && kernels::native_q6_k_packed_enabled()) ||
                        (w->data != nullptr && w->resident)) i.why = "it is kept in more than one form";
                    else if ((uint32_t) w->native_type == t.type) a.card = (uint8_t*) const_cast<void*>(w->native_data);
                    else snapshot((uint32_t) w->native_type, (uint8_t*) const_cast<void*>(w->native_data));
                } else if (w->data == nullptr || !w->resident) i.why = "the engine holds no copy of it";
                else if (w->quantized()) i.why = "it is kept in Strata's own form";
                else {
                    const uint32_t held = w->kind == core::WeightKind::F32 ? 0u : w->kind == core::WeightKind::Bf16InF32 ? 30u : 1u;
                    int per = 0, size = 0;
                    block_geometry(held, per, size);
                    if (w->elements != i.cols * i.rows || w->bytes != (uint64_t) w->elements * (uint64_t) size) i.why = "it is kept in Strata's own form";
                    else if (held == t.type) a.card = (uint8_t*) const_cast<void*>(w->data);
                    else snapshot(held, (uint8_t*) const_cast<void*>(w->data));
                }
            }
            int per = 0, size = 0;
            if (i.why.empty() && !writable(a.type, per, size)) i.why = std::string("numbers cannot be written as ") + gguf_type_name(a.type) + " yet";
            if (i.where.empty()) i.where = "the drive";
            at_.push_back(a);
            add(std::move(i));
        }
    }
    if (at_.empty()) throw std::runtime_error("the model's files name no tensors");
}

template <class F> void Model::experts(const At& a, int64_t r0, int64_t n, F f) const {
    for (int64_t done = 0; done < n;) {
        const int64_t e = (r0 + done) / a.rows, r = (r0 + done) % a.rows, k = std::min(n - done, a.rows - r);
        f(e, r, k, done);
        done += k;
    }
}

// where a role's rows begin inside an expert
static size_t role_offset(int layer, int role) {
    const auto& f = kernels::cpu::expert_layout().fmt[(size_t) layer];
    return role == 0 ? 0 : role == 1 ? f.up_off : f.down_off;
}

void Model::get(int t, int64_t r0, int64_t n, uint8_t* raw) {
    const At& a = at_[(size_t) t];
    if (a.card != nullptr) { copy(raw, a.card + (size_t) r0 * a.row, (size_t) n * a.row); return; }
    if (a.role < 0 || !list[(size_t) t].why.empty()) { file(t, r0, n, raw); return; }
    const size_t off = role_offset(a.layer, a.role);
    experts(a, r0, n, [&](int64_t e, int64_t r, int64_t k, int64_t done) {
        uint8_t* const to = raw + (size_t) done * a.row;
        const size_t at = off + (size_t) r * a.row, bytes = (size_t) k * a.row;
        std::memcpy(to, p_.expert(a.layer, e) + at, bytes);
        const int32_t slot = p_.slots != nullptr && !p_.slots->empty() ? (*p_.slots)[(size_t) (a.layer * p_.n_expert + e)] : -1;
        if (slot < 0 || p_.cache == nullptr) return;
        std::vector<uint8_t> card(bytes);   // the two copies must agree, or an answer depends on where the expert runs
        copy(card.data(), p_.cache->device_slot(slot) + at, bytes);
        if (std::memcmp(card.data(), to, bytes) != 0)
            throw Error{500, list[(size_t) t].name + ": expert " + std::to_string(e) + " differs between main memory and the card"};
    });
}

void Model::put(int t, int64_t r0, int64_t n, const uint8_t* raw) {
    const At& a = at_[(size_t) t];
    if (a.card != nullptr) {
        copy(a.card + (size_t) r0 * a.row, raw, (size_t) n * a.row);
        if (cudaDeviceSynchronize() != cudaSuccess) throw Error{500, "the card did not finish the change"};
        return;
    }
    const size_t off = role_offset(a.layer, a.role);
    experts(a, r0, n, [&](int64_t e, int64_t r, int64_t k, int64_t done) {
        const uint8_t* const from = raw + (size_t) done * a.row;
        const size_t at = off + (size_t) r * a.row, bytes = (size_t) k * a.row;
        std::memcpy(p_.expert(a.layer, e) + at, from, bytes);
        const int32_t slot = p_.slots != nullptr && !p_.slots->empty() ? (*p_.slots)[(size_t) (a.layer * p_.n_expert + e)] : -1;
        if (slot >= 0 && p_.cache != nullptr) copy(p_.cache->device_slot(slot) + at, from, bytes);
    });
    if (cudaDeviceSynchronize() != cudaSuccess) throw Error{500, "the card did not finish the change"};
}

void Model::file(int t, int64_t r0, int64_t n, uint8_t* raw) {
    const At& a = at_[(size_t) t];
    std::memcpy(raw, a.file + (size_t) r0 * a.row, (size_t) n * a.row);
}

void Model::decode(int t, const uint8_t* raw, int64_t n, float* out) const {
    const At& a = at_[(size_t) t];
    const int64_t cols = list[(size_t) t].cols;
    for (int64_t r = 0; r < n; ++r) {
        const uint8_t* const from = raw + (size_t) r * a.row;
        float* const to = out + r * cols;
        switch ((quant::Type) a.type) {
            case quant::Type::F32: std::memcpy(to, from, (size_t) cols * 4); break;
            case quant::Type::F16:
            case quant::Type::BF16:
                for (int64_t c = 0; c < cols; ++c) {
                    uint16_t half;
                    std::memcpy(&half, from + c * 2, 2);
                    if (a.type == (uint32_t) quant::Type::F16) { to[c] = from_f16(half); continue; }
                    const uint32_t whole = (uint32_t) half << 16;
                    std::memcpy(to + c, &whole, 4);
                }
                break;
            default:
                if (!quant::dequant_row((quant::Type) a.type, from, to, cols)) throw Error{501, "numbers stored as " + list[(size_t) t].stored + " cannot be read yet"};
        }
    }
}

bool Model::scaled(int t, const uint8_t* raw, int64_t n, double x, uint8_t* out) const {
    return strata::live::scaled(at_[(size_t) t].type, raw, n * list[(size_t) t].cols, x, out);
}

bool Model::encode(int t, const float* in, int64_t n, uint8_t* raw) const {
    return strata::live::encode(at_[(size_t) t].type, in, n * list[(size_t) t].cols, raw);
}

}  // namespace strata::live
