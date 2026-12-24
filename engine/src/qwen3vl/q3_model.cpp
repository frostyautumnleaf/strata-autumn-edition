// q3_model.cpp - see q3_model.hpp
#include "q3_model.hpp"

#include "../image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace strata::qwen3vl {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

struct Entry {
    int fd = -1;
    uint64_t base = 0;
    image::StTensor t;
};

struct Files {
    std::map<std::string, Entry> all;

    const Entry& need(const std::string& n) const {
        auto it = all.find(n);
        if (it == all.end()) fail("missing tensor " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return all.count(n) != 0; }

    std::vector<unsigned char> bytes(const std::string& n) const {
        const Entry& e = need(n);
        std::vector<unsigned char> b(e.t.end - e.t.begin);
        read_at(e.fd, b.data(), b.size(), e.base + e.t.begin);
        return b;
    }

    std::vector<float> floats(const std::string& n) const {
        const Entry& e = need(n);
        const std::vector<unsigned char> b = bytes(n);
        std::vector<float> out;
        if (e.t.dtype == "F32") {
            out.resize(b.size() / 4);
            std::memcpy(out.data(), b.data(), out.size() * 4);
        } else if (e.t.dtype == "BF16") {
            out.resize(b.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                const uint32_t u = (uint32_t) (b[2 * i] | (b[2 * i + 1] << 8)) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else {
            fail(n + ": type " + e.t.dtype + " (F32 or BF16 expected)");
        }
        return out;
    }

    std::vector<float> vec(const std::string& n, int len) const {
        std::vector<float> v = floats(n);
        if ((int) v.size() != len) fail(n + ": " + std::to_string(v.size()) + " values, " + std::to_string(len) + " expected");
        return v;
    }

    // stem + ".weight" (I8), ".weight_scale" and ComfyUI's ".comfy_quant" note
    Mat mat(const std::string& stem, int rows, int cols, bool* rot) const {
        const Entry& e = need(stem + ".weight");
        if (e.t.dtype != "I8" || e.t.shape.size() != 2) fail(stem + ": only int8_tensorwise weights are read, this one is " + e.t.dtype);
        Mat m;
        m.rows = (int) e.t.shape[0];
        m.cols = (int) e.t.shape[1];
        if ((rows > 0 && m.rows != rows) || (cols > 0 && m.cols != cols))
            fail(stem + ": shape " + std::to_string(m.rows) + " x " + std::to_string(m.cols) + " does not fit the model");
        m.q = Slab{e.fd, e.base + e.t.begin, e.t.end - e.t.begin};
        if (m.q.bytes != (uint64_t) m.rows * (uint64_t) m.cols) fail(stem + ": size and shape differ");
        m.scale = floats(stem + ".weight_scale");
        if (m.scale.size() == 1) m.scale.assign((size_t) m.rows, m.scale[0]);
        if ((int) m.scale.size() != m.rows) fail(stem + ": one scale a row (or one for all) expected");
        *rot = false;
        if (has(stem + ".comfy_quant")) {
            const std::vector<unsigned char> b = bytes(stem + ".comfy_quant");
            std::string s;
            for (unsigned char c : b)
                if (c != ' ') s += (char) c;
            if (s.find("\"int8_tensorwise\"") == std::string::npos) fail(stem + ": unsupported quantization " + s);
            *rot = s.find("\"convrot\":true") != std::string::npos;
            if (*rot) {
                const size_t g = s.find("\"convrot_groupsize\":");
                if (g != std::string::npos && std::atoi(s.c_str() + g + 20) != ROT) fail(stem + ": ConvRot groups of 256 only");
                if (m.cols % ROT != 0) fail(stem + ": " + std::to_string(m.cols) + " columns are not whole ConvRot groups");
            }
        }
        return m;
    }
};

}  // namespace

void read_at(int fd, void* dst, size_t n, uint64_t off) {
    char* p = static_cast<char*>(dst);
    while (n > 0) {
        const ssize_t got = pread(fd, p, n, (off_t) off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) fail(std::string("model file read failed: ") + (got == 0 ? "end of file" : std::strerror(errno)));
        p += got;
        off += (uint64_t) got;
        n -= (size_t) got;
    }
}

Model::~Model() {
    for (int fd : fds) close(fd);
}

void Model::embed_row(int id, float* out) const {
    if (id < 0 || id >= vocab) fail("token id " + std::to_string(id) + " is outside the vocabulary");
    std::vector<int8_t> row((size_t) hidden);
    read_at(embed.q.fd, row.data(), row.size(), embed.q.off + (uint64_t) id * (uint64_t) hidden);
    const float s = embed.scale[(size_t) id];
    for (int i = 0; i < hidden; ++i) out[i] = (float) row[(size_t) i] * s;
}

void open_model(const std::vector<std::string>& paths, Model& m) {
    if (paths.empty()) fail("no model file");
    Files f;
    for (const std::string& p : paths) {
        image::StFile st;
        const std::string err = image::st_read_header(p, st);
        if (!err.empty()) fail(err);
        const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail("cannot open " + p + ": " + std::strerror(errno));
        m.fds.push_back(fd);
        for (auto& kv : st.tensors) {
            if (kv.first.rfind("visual.", 0) == 0) continue;
            if (!f.all.emplace(kv.first, Entry{fd, st.data_start, kv.second}).second) fail("tensor " + kv.first + " is in two of the files");
        }
    }
    bool rot = false;
    m.embed = f.mat("model.embed_tokens", 0, 0, &rot);
    if (rot) fail("a rotated embedding table is not supported");
    m.vocab = m.embed.rows;
    m.hidden = m.embed.cols;
    int n = 0;
    while (f.has("model.layers." + std::to_string(n) + ".input_layernorm.weight")) ++n;
    if (n == 0) fail("no language layers in the files");
    for (const auto& kv : f.all) {   // a gap would silently drop the later layers
        if (kv.first.rfind("model.layers.", 0) == 0 && std::atoi(kv.first.c_str() + 13) >= n)
            fail("layer " + std::to_string(n) + " is missing (" + kv.first + " is there): give the text encoder and its generation tail together");
    }
    if (!f.has("model.norm.weight") || !f.has("model.lm_head.weight")) fail("no final norm or output head in the files: a text encoder without its generation tail cannot write text");
    const Entry& q0 = f.need("model.layers.0.self_attn.q_proj.weight");
    const Entry& k0 = f.need("model.layers.0.self_attn.k_proj.weight");
    const Entry& g0 = f.need("model.layers.0.mlp.gate_proj.weight");
    if (q0.t.shape.empty() || k0.t.shape.empty() || g0.t.shape.empty()) fail("bad weight shapes");
    m.heads = (int) (q0.t.shape[0] / HEAD_DIM);
    m.kv_heads = (int) (k0.t.shape[0] / HEAD_DIM);
    m.ff = (int) g0.t.shape[0];
    if (m.heads < 1 || m.kv_heads < 1 || m.heads != m.kv_heads * 8) fail("only models with eight query heads for each key/value head are supported");
    if (m.hidden % 1024 != 0 || m.hidden > 8192 || m.ff % ROT != 0 || m.vocab % TILE != 0) fail("unsupported model width");
    m.layers.resize((size_t) n);
    int rotated = 0, plain = 0;
    auto mat = [&](const std::string& stem, int rows, int cols) {
        bool r = false;
        Mat x = f.mat(stem, rows, cols, &r);
        (r ? rotated : plain)++;
        return x;
    };
    for (int l = 0; l < n; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        Layer& L = m.layers[(size_t) l];
        L.in_norm = f.vec(p + "input_layernorm.weight", m.hidden);
        L.post_norm = f.vec(p + "post_attention_layernorm.weight", m.hidden);
        L.q_norm = f.vec(p + "self_attn.q_norm.weight", HEAD_DIM);
        L.k_norm = f.vec(p + "self_attn.k_norm.weight", HEAD_DIM);
        L.q = mat(p + "self_attn.q_proj", m.heads * HEAD_DIM, m.hidden);
        L.k = mat(p + "self_attn.k_proj", m.kv_heads * HEAD_DIM, m.hidden);
        L.v = mat(p + "self_attn.v_proj", m.kv_heads * HEAD_DIM, m.hidden);
        L.o = mat(p + "self_attn.o_proj", m.hidden, m.heads * HEAD_DIM);
        L.gate = mat(p + "mlp.gate_proj", m.ff, m.hidden);
        L.up = mat(p + "mlp.up_proj", m.ff, m.hidden);
        L.down = mat(p + "mlp.down_proj", m.hidden, m.ff);
        if (f.has(p + "self_attn.q_proj.bias")) fail("projections with a bias are not supported");
    }
    m.norm = f.vec("model.norm.weight", m.hidden);
    m.head = mat("model.lm_head", m.vocab, m.hidden);
    if (rotated != 0 && plain != 0) fail("a mix of rotated and plain int8 weights is not supported");
    m.rot = rotated != 0;
}

size_t Share::weight_bytes(const Model& m) const {
    const size_t attn = (size_t) kvh() * ((size_t) (10 * HEAD_DIM) * (size_t) m.hidden + (size_t) (8 * HEAD_DIM) * (size_t) m.hidden);
    const size_t mlp = (size_t) ff() * (size_t) m.hidden * 3;
    return m.layers.size() * (attn + mlp) + (size_t) (t1 - t0) * TILE * (size_t) m.hidden;
}

std::vector<Share> split_model(const Model& m, int n, const std::vector<double>& weights) {
    if (n < 1 || n > MAX_CARDS || n > m.kv_heads) fail("between 1 and " + std::to_string(std::min(MAX_CARDS, m.kv_heads)) + " cards");
    std::vector<double> w = weights.empty() ? std::vector<double>((size_t) n, 1.0) : weights;
    if ((int) w.size() != n) fail("one share for each card expected");
    double sum = 0;
    for (double x : w) {
        if (!(x > 0)) fail("shares are positive numbers");
        sum += x;
    }
    std::vector<Share> s((size_t) n);
    const int units = m.ff / ROT, tiles = m.vocab / TILE;
    // heads: the largest remainders, at least one each
    std::vector<int> h((size_t) n, 1);
    for (int left = m.kv_heads - n; left > 0; --left) {
        int best = 0;
        double gap = -1e30;
        for (int c = 0; c < n; ++c) {
            const double g = w[(size_t) c] / sum * m.kv_heads - h[(size_t) c];
            if (g > gap + 1e-9) { gap = g; best = c; }
        }
        ++h[(size_t) best];
    }
    const double head_b = (double) m.hidden * 18 * HEAD_DIM, unit_b = (double) m.hidden * 3 * ROT;
    const double layer_b = head_b * m.kv_heads + unit_b * units;
    // MLP units: what brings the card's layer to its share, again by the largest remainder
    std::vector<int> u((size_t) n, 1);
    for (int left = units - n; left > 0; --left) {
        int best = 0;
        double gap = -1e300;
        for (int c = 0; c < n; ++c) {
            const double g = w[(size_t) c] / sum * layer_b - head_b * h[(size_t) c] - unit_b * u[(size_t) c];
            if (g / w[(size_t) c] > gap) { gap = g / w[(size_t) c]; best = c; }
        }
        ++u[(size_t) best];
    }
    // head tiles: what is left of the total
    const double tile_b = (double) m.hidden * TILE, total = layer_b * (double) m.layers.size() + tile_b * tiles;
    std::vector<int> t((size_t) n, 0);
    for (int left = tiles; left > 0; --left) {
        int best = 0;
        double gap = -1e300;
        for (int c = 0; c < n; ++c) {
            const double have = (head_b * h[(size_t) c] + unit_b * u[(size_t) c]) * (double) m.layers.size() + tile_b * t[(size_t) c];
            const double g = (w[(size_t) c] / sum * total - have) / w[(size_t) c];
            if (g > gap) { gap = g; best = c; }
        }
        ++t[(size_t) best];
    }
    int ah = 0, au = 0, at = 0;
    for (int c = 0; c < n; ++c) {
        Share& x = s[(size_t) c];
        x.h0 = ah; ah += h[(size_t) c]; x.h1 = ah;
        x.u0 = au; au += u[(size_t) c]; x.u1 = au;
        x.t0 = at; at += t[(size_t) c]; x.t1 = at;
    }
    return s;
}

}  // namespace strata::qwen3vl
