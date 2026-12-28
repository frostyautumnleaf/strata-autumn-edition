// q3_model.cpp - see q3_model.hpp
#include "q3_model.hpp"

#include "../image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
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

namespace {

// ---- GGUF ----
constexpr uint32_t GGML_F32 = 0, GGML_Q8_0 = 8;
constexpr int BLOCK = 32, BLOCK_BYTES = 34;       // Q8_0: a half scale, then 32 int8

struct GgufTensor {
    int fd = -1;
    uint64_t off = 0;
    uint32_t type = 0;
    std::vector<uint64_t> ne;                     // ne[0] is the fastest
};

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float v = e == 0 ? std::ldexp((float) f, -24) : (e == 31 ? (f ? NAN : INFINITY) : std::ldexp((float) (f | 1024), e - 25));
    return (h & 0x8000) ? -v : v;
}

struct Gguf {
    std::map<std::string, double> num;            // the numbers and strings of the header; arrays are skipped
    std::map<std::string, std::string> str;
    std::map<std::string, GgufTensor> t;

    // Reads one file's header.  Every length is checked against the file, so that a damaged one ends in an error.
    void add(const std::string& path, int fd) {
        std::ifstream in(path, std::ios::binary);
        in.seekg(0, std::ios::end);
        const uint64_t size = (uint64_t) in.tellg();
        in.seekg(0);
        auto bad = [&](const char* why) { fail(path + ": " + why); };
        auto raw = [&](void* p, size_t n) { if (!in.read((char*) p, (std::streamsize) n)) bad("the GGUF header ends early"); };
        auto u32 = [&] { uint32_t v; raw(&v, 4); return v; };
        auto u64 = [&] { uint64_t v; raw(&v, 8); return v; };
        auto text = [&] {
            const uint64_t n = u64();
            if (n > size) bad("bad GGUF text length");
            std::string s((size_t) n, 0);
            raw(s.data(), s.size());
            return s;
        };
        auto skip = [&](uint64_t n) {
            if (n > size) bad("bad GGUF array length");
            in.seekg((std::streamoff) n, std::ios::cur);
        };
        static const int width[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        char magic[4];
        raw(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) bad("not a GGUF file");
        if (const uint32_t v = u32(); v != 2 && v != 3) bad("unknown GGUF version");
        const uint64_t tensors = u64(), pairs = u64();
        uint64_t align = 32;
        for (uint64_t i = 0; i < pairs; ++i) {
            const std::string key = text();
            uint32_t type = u32();
            if (type == 8) {
                str[key] = text();
            } else if (type == 9) {
                type = u32();
                const uint64_t n = u64();
                if (type == 8) for (uint64_t k = 0; k < n; ++k) skip(u64());
                else if (type < 13 && width[type] && n <= size) skip(n * (uint64_t) width[type]);
                else bad("unknown GGUF array");
            } else {
                if (type > 12) bad("unknown GGUF value");
                unsigned char b[8] = {};
                raw(b, (size_t) width[type]);
                double v = 0;
                if (type == 6) { float x; std::memcpy(&x, b, 4); v = x; }
                else if (type == 12) std::memcpy(&v, b, 8);
                else { uint64_t x; std::memcpy(&x, b, 8); v = (double) x; }     // the counts read here are not negative
                num[key] = v;
                if (key == "general.alignment") align = (uint64_t) v;
            }
        }
        if (align == 0 || align > (1u << 20)) bad("bad GGUF alignment");
        std::vector<std::string> names;
        for (uint64_t i = 0; i < tensors; ++i) {
            const std::string name = text();
            GgufTensor x;
            x.fd = fd;
            const uint32_t dims = u32();
            if (dims > 4) bad("bad GGUF tensor shape");
            for (uint32_t d = 0; d < dims; ++d) x.ne.push_back(u64());
            x.type = u32();
            x.off = u64();
            if (!t.emplace(name, x).second) fail("tensor " + name + " is in the files twice");
            names.push_back(name);
        }
        const uint64_t data = ((uint64_t) in.tellg() + align - 1) / align * align;
        for (const std::string& n : names) t[n].off += data;
    }

    const GgufTensor& need(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) fail("missing tensor " + n);
        return it->second;
    }
    double number(const std::string& k) const {
        auto it = num.find(k);
        if (it == num.end()) fail("the GGUF does not say " + k);
        return it->second;
    }
    std::vector<float> vec(const std::string& n, int len) const {
        const GgufTensor& x = need(n);
        if (x.type != GGML_F32 || x.ne.size() != 1 || x.ne[0] != (uint64_t) len) fail(n + ": " + std::to_string(len) + " 32-bit floats expected");
        std::vector<float> v((size_t) len);
        read_at(x.fd, v.data(), v.size() * 4, x.off);
        return v;
    }
    Mat mat(const std::string& n, int rows, int cols) const {
        const GgufTensor& x = need(n);
        if (x.type != GGML_Q8_0) fail(n + ": only Q8_0 GGUF files are read (this tensor has type " + std::to_string(x.type) + ")");
        if (x.ne.size() != 2 || x.ne[0] != (uint64_t) cols || x.ne[1] != (uint64_t) rows) fail(n + ": the shape does not fit the model");
        Mat m;
        m.q8 = true;
        m.rows = rows;
        m.cols = cols;
        m.q = Slab{x.fd, x.off, (uint64_t) rows * (uint64_t) (cols / BLOCK * BLOCK_BYTES)};
        return m;
    }
};

int open_file(const std::string& p, Model& m) {
    const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open " + p + ": " + std::strerror(errno));
    m.fds.push_back(fd);
    return fd;
}

void open_gguf(const std::string& first, Model& m) {
    Gguf g;
    g.add(first, open_file(first, m));
    if (g.num.count("split.count") && g.num["split.count"] > 1) {
        const int n = (int) g.num["split.count"];
        char tail[32];
        std::snprintf(tail, sizeof tail, "-00001-of-%05d.gguf", n);
        if (first.size() < std::strlen(tail) || first.compare(first.size() - std::strlen(tail), std::string::npos, tail) != 0) fail(first + ": give the first file of the split (its name ends in " + tail + ")");
        const std::string stem = first.substr(0, first.size() - std::strlen(tail));
        for (int i = 2; i <= n; ++i) {
            std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, n);
            g.add(stem + tail, open_file(stem + tail, m));
        }
    }
    const std::string arch = g.str["general.architecture"];
    if (arch != "qwen3vl") fail("the GGUF is a " + arch + " model, qwen3vl expected");
    const int n = (int) g.number(arch + ".block_count");
    m.hidden = (int) g.number(arch + ".embedding_length");
    m.ff = (int) g.number(arch + ".feed_forward_length");
    m.heads = (int) g.number(arch + ".attention.head_count");
    m.kv_heads = (int) g.number(arch + ".attention.head_count_kv");
    m.eps = (float) g.number(arch + ".attention.layer_norm_rms_epsilon");
    m.theta = g.number(arch + ".rope.freq_base");
    const GgufTensor& e = g.need("token_embd.weight");
    if (e.ne.size() != 2) fail("bad embedding table");
    m.vocab = (int) e.ne[1];
    if (n < 1 || n > 1024) fail("bad layer count");
    if (m.heads < 1 || m.kv_heads < 1 || m.heads != m.kv_heads * 8) fail("only models with eight query heads for each key/value head are supported (Qwen3-VL 32B)");
    if (m.hidden < 1024 || m.hidden % 1024 != 0 || m.hidden > 8192 || m.ff < ROT || m.ff % ROT != 0 || m.vocab < TILE || m.vocab % TILE != 0) fail("unsupported model width");
    m.embed = g.mat("token_embd.weight", m.vocab, m.hidden);
    m.layers.resize((size_t) n);
    for (int l = 0; l < n; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& L = m.layers[(size_t) l];
        L.in_norm = g.vec(p + "attn_norm.weight", m.hidden);
        L.post_norm = g.vec(p + "ffn_norm.weight", m.hidden);
        L.q_norm = g.vec(p + "attn_q_norm.weight", HEAD_DIM);
        L.k_norm = g.vec(p + "attn_k_norm.weight", HEAD_DIM);
        L.q = g.mat(p + "attn_q.weight", m.heads * HEAD_DIM, m.hidden);
        L.k = g.mat(p + "attn_k.weight", m.kv_heads * HEAD_DIM, m.hidden);
        L.v = g.mat(p + "attn_v.weight", m.kv_heads * HEAD_DIM, m.hidden);
        L.o = g.mat(p + "attn_output.weight", m.hidden, m.heads * HEAD_DIM);
        L.gate = g.mat(p + "ffn_gate.weight", m.ff, m.hidden);
        L.up = g.mat(p + "ffn_up.weight", m.ff, m.hidden);
        L.down = g.mat(p + "ffn_down.weight", m.hidden, m.ff);
    }
    m.norm = g.vec("output_norm.weight", m.hidden);
    m.head = g.mat("output.weight", m.vocab, m.hidden);
    m.rot = true;
}

// x . H for one ConvRot group: four levels of h4, whose row i is all ones but a minus one at 3 - i
inline void rotate(float* x) {
    float y[ROT];
    float *a = x, *b = y;
    for (int level = 0; level < 4; ++level) {     // each level also moves its digit to the end, so after four every value is back in its place
        for (int i = 0; i < ROT / 4; ++i) {
            const float p = a[i], q = a[i + 64], r = a[i + 128], s = a[i + 192], sum = p + q + r + s;
            b[4 * i] = sum - 2 * s;
            b[4 * i + 1] = sum - 2 * r;
            b[4 * i + 2] = sum - 2 * q;
            b[4 * i + 3] = sum - 2 * p;
        }
        std::swap(a, b);
    }
    for (int i = 0; i < ROT; ++i) x[i] *= 1.0f / 16;
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("avx2", "default")))
#endif
void rotate_row(const unsigned char* src, int cols, float* f, int8_t* out, float* scale) {
    for (int b = 0; b < cols / BLOCK; ++b) {
        uint16_t h;
        std::memcpy(&h, src + b * BLOCK_BYTES, 2);
        const float s = half_to_float(h);
        const int8_t* q = reinterpret_cast<const int8_t*>(src + b * BLOCK_BYTES + 2);
        for (int i = 0; i < BLOCK; ++i) f[b * BLOCK + i] = (float) q[i] * s;
    }
    for (int g = 0; g < cols; g += ROT) rotate(f + g);
    float top = 0;
    for (int i = 0; i < cols; ++i) top = std::max(top, std::fabs(f[i]));
    *scale = top / 127;
    const float inv = top > 0 ? 127 / top : 0;
    for (int i = 0; i < cols; ++i) {
        const float v = f[i] * inv;
        out[i] = (int8_t) (int) (v + (v < 0 ? -0.5f : 0.5f));
    }
}

}  // namespace

void Model::embed_row(int id, float* out) const {
    if (id < 0 || id >= vocab) fail("token id " + std::to_string(id) + " is outside the vocabulary");
    if (embed.q8) {
        std::vector<unsigned char> raw((size_t) (hidden / BLOCK * BLOCK_BYTES));
        read_at(embed.q.fd, raw.data(), raw.size(), embed.q.off + (uint64_t) id * raw.size());
        for (int i = 0; i < hidden; ++i) {
            const unsigned char* b = raw.data() + i / BLOCK * BLOCK_BYTES;
            out[i] = (float) (int8_t) b[2 + i % BLOCK] * half_to_float((uint16_t) (b[0] | (b[1] << 8)));
        }
        return;
    }
    std::vector<int8_t> row((size_t) hidden);
    read_at(embed.q.fd, row.data(), row.size(), embed.q.off + (uint64_t) id * (uint64_t) hidden);
    const float s = embed.scale[(size_t) id];
    for (int i = 0; i < hidden; ++i) out[i] = (float) row[(size_t) i] * s;
}

void read_rotated(const Mat& a, int r0, int rows, int c0, int cols, int8_t* out, float* scale, std::vector<unsigned char>& raw) {
    if (!a.q8 || c0 % ROT != 0 || cols % ROT != 0) fail("bad slice of a Q8_0 matrix");
    const uint64_t line = (uint64_t) (a.cols / BLOCK * BLOCK_BYTES), at = (uint64_t) (c0 / BLOCK * BLOCK_BYTES), part = (uint64_t) (cols / BLOCK * BLOCK_BYTES);
    raw.resize((size_t) rows * part);
    if (part == line) read_at(a.q.fd, raw.data(), raw.size(), a.q.off + (uint64_t) r0 * line);
    else
        for (int r = 0; r < rows; ++r) read_at(a.q.fd, raw.data() + (size_t) r * part, part, a.q.off + (uint64_t) (r0 + r) * line + at);
    std::vector<float> f((size_t) cols);
    for (int r = 0; r < rows; ++r) rotate_row(raw.data() + (size_t) r * part, cols, f.data(), out + (size_t) r * cols, scale + r);
}

void open_model(const std::vector<std::string>& paths, Model& m) {
    if (paths.empty()) fail("no model file");
    if (paths[0].size() > 5 && paths[0].compare(paths[0].size() - 5, 5, ".gguf") == 0) {
        if (paths.size() > 1) fail("give only the first file of a GGUF: the others of a split are found by name");
        open_gguf(paths[0], m);
        return;
    }
    Files f;
    for (const std::string& p : paths) {
        image::StFile st;
        const std::string err = image::st_read_header(p, st);
        if (!err.empty()) fail(err);
        const int fd = open_file(p, m);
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
