// strata-qwen3vl: Qwen3 / Qwen3-VL 32B straight from ComfyUI's int8 safetensors files or a Q8_0 GGUF, every layer split over the cards.
//
//   strata-qwen3vl --model encoder.safetensors --model tail.safetensors [--cards 0,1,2]
//   strata-qwen3vl --model model-00001-of-00002.gguf [--cards 0,1,2]
//
// Requests come on standard input, answers go to standard output; standard error is the log.  A request is lines of "key value", a line "end", then raw little-endian data:
//
//   tokens N            prompt length (required)
//   max_new M           most tokens to write (required)
//   stop A B ...        tokens that end the text
//   sample 0|1, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty, seed
//   positions 1         three rope positions a token follow (time, height, width)
//   visual V            V picture tokens
//   deepstack D         features for the first D layers follow
//   force F             instead of writing: read these F tokens after the prompt and store the logits of each place (--dump-logits)
//   end
//   int32 ids[N]   [int32 positions[3][N]]   [int32 row[V]   f32 embed[V][hidden]   f32 features[D][V][hidden]]   [int32 force[F]]
//
// Answers: "ready ..." once the weights are on the cards (before the first request with --context, and then with context=N), "prompt ..." after the prompt, "tok ID" for each token, "done ...", or "error REASON" (and exit code 1).
#include "q3_engine.hpp"
#include "q3_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <sys/prctl.h>
#include <unistd.h>

using namespace strata::qwen3vl;

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Request {
    int tokens = 0, max_new = 0, visual = 0, deepstack = 0, force = 0;
    bool positions = false;
    std::vector<int> stop;
    Sampling sampling;
    std::vector<int> ids, pos, rows, forced;
    std::vector<float> embed, features;
};

bool read_line(std::string& s) {
    s.clear();
    int c;
    while ((c = std::getchar()) != EOF && c != '\n') s += (char) c;
    return c != EOF || !s.empty();
}

template <class T> void read_raw(std::vector<T>& v, size_t n) {
    v.resize(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) throw std::runtime_error("the request ends early");
}

int number(const std::string& v, const std::string& key, long lo, long hi) {
    char* e = nullptr;
    const long x = std::strtol(v.c_str(), &e, 10);
    if (v.empty() || *e || x < lo || x > hi) throw std::runtime_error("request: bad value for " + key + ": " + v);
    return (int) x;
}

// false: no more requests
bool read_request(Request& r, int hidden) {
    std::string line;
    bool any = false;
    while (true) {
        if (!read_line(line)) {
            if (any) throw std::runtime_error("the request ends early");
            return false;
        }
        if (line.empty() && !any) continue;
        any = true;
        if (line == "end") break;
        const size_t sp = line.find(' ');
        const std::string k = line.substr(0, sp), v = sp == std::string::npos ? "" : line.substr(sp + 1);
        if (k == "tokens") r.tokens = number(v, k, 1, 1 << 20);
        else if (k == "max_new") r.max_new = number(v, k, 0, 1 << 20);
        else if (k == "visual") r.visual = number(v, k, 0, 1 << 20);
        else if (k == "deepstack") r.deepstack = number(v, k, 0, 64);
        else if (k == "force") r.force = number(v, k, 0, 1 << 20);
        else if (k == "positions") r.positions = number(v, k, 0, 1) != 0;
        else if (k == "sample") r.sampling.sample = number(v, k, 0, 1) != 0;
        else if (k == "top_k") r.sampling.top_k = number(v, k, 0, 1 << 20);
        else if (k == "temperature") r.sampling.temperature = std::atof(v.c_str());
        else if (k == "top_p") r.sampling.top_p = std::atof(v.c_str());
        else if (k == "min_p") r.sampling.min_p = std::atof(v.c_str());
        else if (k == "repetition_penalty") r.sampling.repetition_penalty = std::atof(v.c_str());
        else if (k == "presence_penalty") r.sampling.presence_penalty = std::atof(v.c_str());
        else if (k == "seed") r.sampling.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "stop") {
            std::istringstream s(v);
            int t;
            while (s >> t) r.stop.push_back(t);
        } else throw std::runtime_error("request: unknown key " + k);
    }
    if (r.tokens < 1) throw std::runtime_error("request: no tokens");
    if (r.visual > r.tokens) throw std::runtime_error("request: more picture tokens than tokens");
    read_raw(r.ids, (size_t) r.tokens);
    if (r.positions) read_raw(r.pos, (size_t) r.tokens * 3);
    if (r.visual) {
        read_raw(r.rows, (size_t) r.visual);
        read_raw(r.embed, (size_t) r.visual * (size_t) hidden);
        read_raw(r.features, (size_t) r.deepstack * (size_t) r.visual * (size_t) hidden);
    }
    read_raw(r.forced, (size_t) r.force);
    return true;
}

template <class T> std::vector<T> parse_list(const std::string& s) {
    std::vector<T> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        std::istringstream one(t);
        T x;
        if (!(one >> x)) throw std::runtime_error("bad list " + s);
        v.push_back(x);
    }
    return v;
}

void usage() {
    std::puts(
        "strata-qwen3vl --model FILE [--model FILE ...] [options]   (requests on standard input, see q3_main.cpp)\n"
        "  --cards 0,1,2          CUDA cards to split every layer over (default 0)\n"
        "  --shares 1,1,0.9       relative size of each card's share (default equal)\n"
        "  --draft N              most tokens guessed ahead from the text so far, 0-7 (default 3; 0 = off; never changes the text)\n"
        "  --chunk N              prompt tokens read together (default: up to 2048, as video memory allows)\n"
        "  --readers N            threads a card that read the model files (default 3, 8 for a GGUF)\n"
        "  --context N            load at once, with room for up to N tokens a request, or as many as the video memory allows\n"
        "  --reserve-mib N        video memory left free on each card (default 64)\n"
        "  --profile              time every step (slower)\n"
        "  --die-with-parent      stop when the program that started this one ends\n"
        "  --dump-logits FILE     f32 [1 + force][vocab] of a request with `force`\n"
        "  --window N             tokens read together in a `force` request (default 1)\n"
        "  --info                 print the model's shape and the split, then stop\n"
        "  --version");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::string dump;
    Options o;
    o.cards = {0};
    int draft = 3, window = 1, context = 0;
    bool info = false;
    std::signal(SIGPIPE, SIG_DFL);
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--model") files.push_back(next());
            else if (a == "--cards") o.cards = parse_list<int>(next());
            else if (a == "--shares") o.shares = parse_list<double>(next());
            else if (a == "--draft") draft = number(next(), a, 0, 7);
            else if (a == "--chunk") o.chunk = number(next(), a, 0, 4096);
            else if (a == "--readers") o.readers = number(next(), a, 1, 8);
            else if (a == "--context") context = number(next(), a, 1, 1 << 20);
            else if (a == "--reserve-mib") o.reserve_mib = (size_t) number(next(), a, 0, 1 << 20);
            else if (a == "--profile") o.profile = true;
            else if (a == "--die-with-parent") prctl(PR_SET_PDEATHSIG, SIGKILL);
            else if (a == "--dump-logits") dump = next();
            else if (a == "--window") window = number(next(), a, 1, 8);
            else if (a == "--info") info = true;
            else if (a == "--version") { std::puts("strata-qwen3vl " Q3_VERSION); return 0; }
            else if (a == "--help" || a == "-h") { usage(); return 0; }
            else throw std::runtime_error("unknown option " + a);
        }
        const double t0 = now_ms();
        Model m;
        open_model(files, m);
        std::fprintf(stderr, "strata-qwen3vl: %d layers, width %d, MLP %d, %d heads (%d key/value), vocabulary %d, int8%s\n", (int) m.layers.size(), m.hidden, m.ff, m.heads, m.kv_heads,
                     m.vocab, m.head.q8 ? " from Q8_0" : m.rot ? " ConvRot" : "");
        if (info) {
            for (const Share& s : split_model(m, (int) o.cards.size(), o.shares))
                std::printf("heads %d-%d, MLP %d, head rows %d, %.2f GiB\n", s.h0 * 8, s.h1 * 8 - 1, s.ff(), (s.t1 - s.t0) * TILE, (double) s.weight_bytes(m) / (1 << 30));
            return 0;
        }
        std::unique_ptr<Engine> e;
        bool ready = false;
        auto start = [&](int tokens) {
            if (!e) e = std::make_unique<Engine>(m, o);
            if (context > 0 && !ready) tokens = context = e->fit(context);
            e->reserve(tokens);
            if (ready) return;
            std::fputs(e->plan().c_str(), stderr);
            const double t1 = now_ms();
            e->load();
            std::printf("ready start_ms=%.0f load_ms=%.0f", t1 - t0, now_ms() - t1);
            if (context > 0) std::printf(" context=%d", context - 8);
            std::printf("\n");
            std::fflush(stdout);
            ready = true;
        };
        if (context > 0) start(context);
        while (true) {
            Request r;
            if (!read_request(r, m.hidden)) break;
            start(r.tokens + std::max(r.max_new, r.force) + 8);
            Prompt p;
            p.n = r.tokens;
            p.ids = r.ids.data();
            p.pos = r.positions ? r.pos.data() : nullptr;
            p.visual = r.visual;
            p.visual_row = r.rows.data();
            p.visual_embed = r.embed.data();
            p.deepstack = r.visual ? r.deepstack : 0;
            p.deepstack_embed = r.features.data();
            const double t2 = now_ms();
            const float* L = e->prompt(p);
            const double t3 = now_ms();
            std::printf("prompt tokens=%d ms=%.0f\n", r.tokens, t3 - t2);
            std::fflush(stdout);
            if (o.profile) std::fputs(e->profile().c_str(), stderr);
            const size_t V = (size_t) m.vocab;
            if (r.force > 0) {
                std::FILE* f = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
                if (!f) throw std::runtime_error("a request with `force` needs --dump-logits FILE");
                std::fwrite(L, 4, V, f);
                for (int i = 0; i < r.force; i += window) {
                    const int T = std::min(window, r.force - i);
                    std::fwrite(e->decode(r.forced.data() + i, T, r.tokens + i), 4, V * (size_t) T, f);
                }
                std::fclose(f);
                std::printf("done reason=forced tokens=%d ms=%.0f\n", r.force, now_ms() - t3);
                std::fflush(stdout);
                continue;
            }
            Sampler sampler(r.sampling);
            Lookup lookup;
            std::unordered_set<int> seen;
            std::vector<int> text = r.ids;
            for (int row : r.rows) text[(size_t) row] = -1;
            int made = 0, at = r.tokens, windows = 0, drafted = 0, kept = 0;
            const char* why = "length";
            bool over = r.max_new == 0;
            auto emit = [&](const float* row) {
                const int t = sampler.pick(row, m.vocab, seen);
                std::printf("tok %d\n", t);
                std::fflush(stdout);
                seen.insert(t);
                text.push_back(t);
                ++made;
                if (std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end()) {
                    why = "stop";
                    over = true;
                } else if (made >= r.max_new) over = true;
                return t;
            };
            if (!over) emit(L);
            while (!over) {
                std::vector<int> in{text.back()};
                if (draft > 0) {
                    int match = 0;
                    const std::vector<int> g = lookup.guess(text, std::min(draft, r.max_new - made), &match);
                    in.insert(in.end(), g.begin(), g.begin() + (long) std::min(g.size(), (size_t) (match == 1 ? 1 : draft)));     // one word in common is a weak hint
                }
                const float* out = e->decode(in.data(), (int) in.size(), at);
                ++windows;
                drafted += (int) in.size() - 1;
                for (size_t i = 0; i < in.size() && !over; ++i) {
                    const int t = emit(out + i * V);
                    ++at;
                    if (i + 1 < in.size()) {
                        if (t != in[i + 1]) break;
                        ++kept;
                    }
                }
            }
            const double ms = now_ms() - t3;
            std::printf("done reason=%s tokens=%d ms=%.0f windows=%d drafted=%d kept=%d\n", why, made, ms, windows, drafted, kept);
            std::fflush(stdout);
            std::fprintf(stderr, "strata-qwen3vl: %d tokens in %.1f s (%.1f a second), %d windows, %d of %d guesses kept\n", made, ms / 1000, made / (ms / 1000), windows, kept, drafted);
            if (o.profile) std::fputs(e->profile().c_str(), stderr);
        }
        std::fflush(stdout);
        std::fflush(stderr);
        _exit(0);      // the driver frees the cards at once; tearing down three contexts by hand takes longer
    } catch (const std::exception& x) {
        std::printf("error %s\n", x.what());
        std::fflush(stdout);
        std::fprintf(stderr, "strata-qwen3vl: %s\n", x.what());
        std::fflush(stderr);
        _exit(1);
    }
}
