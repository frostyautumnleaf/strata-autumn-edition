// q3_model.hpp - a Qwen3 / Qwen3-VL language model read in place from ComfyUI's int8 safetensors files or from a Q8_0 GGUF (host only).
//
// The layers may be spread over several files (MiniMax H3 ships its text encoder, layers 0-49, and its generation tail, layers 50-63 with the final norm and the
// head, as two).  Nothing is converted or copied on disk: the loader reads the slices each card needs straight from these files.
//
// ConvRot: a weight W is stored as int8(W . H) row by row, H = the normalized regular Hadamard matrix of 256 (4 levels of h4) applied to every 256 input columns.
// H is orthogonal and symmetric, so W . x = (W . H) . (H . x): the engine rotates the activations and uses the stored weights as they are.
//
// A Q8_0 GGUF (one file, or the first of a split) holds the plain weights with a scale for every 32 values.  read_rotated() turns them into the ConvRot form above while
// they are loaded, so the cards see the same thing for both kinds of file.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::qwen3vl {

constexpr int HEAD_DIM = 128;      // Qwen3's head size (checked against the files)
constexpr int TILE = 128;          // rows of a weight tile on the card (q3_kernels.cuh)
constexpr int ROT = 256;           // ConvRot group
constexpr int MAX_CARDS = 8;

// a tensor's bytes in one of the files
struct Slab {
    int fd = -1;
    uint64_t off = 0, bytes = 0;
};

// an int8 matrix [rows][cols] with one scale per row (or one for all), or a Q8_0 one (no `scale`: read_rotated makes it)
struct Mat {
    Slab q;
    int rows = 0, cols = 0;
    std::vector<float> scale;      // rows values
    bool q8 = false;
};

struct Layer {
    std::vector<float> in_norm, post_norm, q_norm, k_norm;
    Mat q, k, v, o, gate, up, down;
};

struct Model {
    int hidden = 0, ff = 0, heads = 0, kv_heads = 0, vocab = 0;
    float eps = 1e-6f;
    double theta = 5e6;
    int mrope_h = 20, mrope_w = 20;   // interleaved multimodal rope: how many of the 64 frequencies follow the height and the width position
    bool rot = false;
    std::vector<Layer> layers;
    std::vector<float> norm;
    Mat embed, head;
    std::vector<int> fds;

    int heads_per_kv() const { return heads / kv_heads; }
    // the embedding of one token, hidden floats
    void embed_row(int id, float* out) const;

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model();
};

// Opens the files and checks every shape.  Throws std::runtime_error with a readable reason.
void open_model(const std::vector<std::string>& paths, Model& m);

// what one card holds: key/value heads [h0, h1), MLP units of 256 [u0, u1), head tiles [t0, t1)
struct Share {
    int h0 = 0, h1 = 0, u0 = 0, u1 = 0, t0 = 0, t1 = 0;
    int kvh() const { return h1 - h0; }
    int ff() const { return (u1 - u0) * ROT; }
    size_t weight_bytes(const Model& m) const;
};

// Splits every layer over n cards.  Whole key/value heads go round first, then the MLP and the head even out the bytes to `weights` (empty: equal).
std::vector<Share> split_model(const Model& m, int n, const std::vector<double>& weights);

// Rows [r0, r0 + rows) and columns [c0, c0 + cols) of a Q8_0 matrix as int8(W . H) in out[rows][cols], with one scale a row.  c0 and cols are whole ConvRot groups.
// The scale is the slice's own: each card finishes its part of a sum with its own scales.  `raw` is working memory.
void read_rotated(const Mat& a, int r0, int rows, int c0, int cols, int8_t* out, float* scale, std::vector<unsigned char>& raw);

// reads exactly n bytes at off (throws)
void read_at(int fd, void* dst, size_t n, uint64_t off);

}  // namespace strata::qwen3vl
