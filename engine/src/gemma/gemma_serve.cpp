#include "gemma_serve.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>

#include "gemma_vision.hpp"

namespace strata::gemma {
namespace {

FILE* g_out = nullptr;

#ifndef _MSC_VER
void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") { state->stop.store(true); continue; }
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.f, top_p = 1.f;
    int top_k = 64;
    uint64_t seed = 0;
    int loop_passes = 0;
    bool mtp = true;                // use the engine's MTP drafter when it has one (mtp=0 turns it off for this request)
    std::vector<int> ids;
    std::vector<std::string> images;
};

std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() + 0 && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else o += s[i];
    }
    return o;
}

bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") { err = "expected: GEN <max_new> [key=value ...] <ids>"; return false; }
    char* e = nullptr;
    const long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) { err = "bad max_new"; return false; }
    r.max_new = static_cast<int>(mn);
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) { err = "bad key " + w[k]; return false; }
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        const double d = std::atof(val.c_str());
        if (key == "image") r.images.push_back(pct_decode(val));
        else if (key == "temperature") r.temperature = static_cast<float>(d);
        else if (key == "top_p") r.top_p = static_cast<float>(d);
        else if (key == "top_k") { const int tk = static_cast<int>(d); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "seed") r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "loop_passes") r.loop_passes = static_cast<int>(d);
        else if (key == "mtp") r.mtp = d != 0;
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;
        else { err = "unsupported key " + key; return false; }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        const long v = std::strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) { err = "bad token id list"; return false; }
        r.ids.push_back(static_cast<int>(v));
        p = static_cast<size_t>(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97) if (!std::isfinite(lg[i])) return false;
    return true;
}

int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x; idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < n; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

}  // namespace

int run_serve(Engine& E, const std::string& model, const ServeOpts& so_in) {
    ServeOpts so = so_in;
    if (E.cfg().arch == Arch::Muse && so.image_token == 258880) { so.image_token = 200092; so.image_begin = 200080; so.image_end = 200081; }   // Muse-Glimmer: <|patch|> (the template's picture), <|image_start|>, <|image_end|>
    g_out = fdopen(dup(fileno(stdout)), "w");
    dup2(fileno(stderr), fileno(stdout));   // every other printf of the process goes to stderr
    const ModelCfg& c = E.cfg();
    const int V = c.n_vocab, max_ctx = E.ctx(), chunk = E.chunk();
    std::unique_ptr<VisionEncoder> vis;
    std::string verr;
    if (!so.mmproj.empty()) {
        vis = VisionEncoder::create(so.mmproj, E.device(), so.image_min_tokens, so.image_max_tokens, so.vision_gpus, verr);
        if (!vis) { proto("ERR vision: %s", verr.c_str()); return 1; }
        if (vis->n_embd() != c.n_embd) { proto("ERR vision: the projector gives rows of %d, the model takes %d", vis->n_embd(), c.n_embd); return 1; }
    }
    std::string base = model;
    if (const size_t sl = base.find_last_of('/'); sl != std::string::npos) base = base.substr(sl + 1);
    proto("INFO engine=strata-gemma-serve-0 arch=%s backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 images=%d placement=%s%s", c.arch == Arch::Gemma4 ? "gemma4" : "muse-glimmer", base.c_str(), c.n_layers, V, chunk,
          vis ? 1 : 0, E.describe().c_str(), E.loop_info().c_str());
    DFlash* df = so.dflash;
    const int df_keep = df ? df->window() + 2 * df->block() + 64 : 0;   // the drafter reads this many positions back: older prompt rows are not captured
    if (df) {
        std::string terr;
        if (!E.set_taps(df->taps(), terr)) { proto("ERR dflash: %s", terr.c_str()); return 1; }
        if (df->taps().size() > 16) { proto("ERR dflash: too many tap layers"); return 1; }
        fprintf(stderr, "[dflash] %s\n", df->describe().c_str());
    }
    proto("READY %d stop", max_ctx);
    LineInput in;
    in.start();
    std::string line, err;
    std::vector<int> tok;           // tokens resident in the caches (in position order); rows of pictures are marked -2 - k
    std::vector<float> lg(static_cast<size_t>(V)), emb, hrow(static_cast<size_t>(c.n_embd));
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) { proto("ERR %s", perr.c_str()); continue; }
        in.stop.store(false);
        const double t_line = now_s();
        double t_req_pic = 0;
        // ---- pictures: encode, expand the placeholder to its run of picture rows
        PromptRows pr;
        const bool has_images = !q.images.empty();
        const int pads = static_cast<int>(std::count(q.ids.begin(), q.ids.end(), so.image_token));
        if (has_images || (so.image_token >= 0 && pads > 0)) {
            if (!vis) { proto("ERR image: this engine was started without the multimodal projector (--mmproj FILE.gguf)"); continue; }
            if (static_cast<int>(q.images.size()) != pads) { proto("ERR image: %zu files for %d image placeholders", q.images.size(), pads); continue; }
            std::string ierr;
            const double tp = now_s();
            if (!vis->build_prompt(q.ids, q.images, so.image_token, so.image_begin, so.image_end, pr, ierr)) { proto("ERR image: %s", ierr.c_str()); continue; }
            for (size_t i = 0; i < pr.counts.size(); ++i) proto("IMG %zu %d", i + 1, pr.counts[i]);
            fprintf(stderr, "[vision] %zu picture(s) laid out in %.2f s (encoding goes on while the prompt is read)\n", pr.counts.size(), now_s() - tp);
            t_req_pic = now_s() - tp;
            q.ids = pr.ids;
        }
        if (E.max_passes() > 1 && E.set_passes(q.loop_passes)) tok.clear();   // the caches were made by another number of passes
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        const double t_req = now_s();
        // ---- prefix reuse: the common prefix of the resident tokens and this prompt, if the sliding caches still hold it
        // (a resident picture row is a negative id: the match stops at the first picture, so only the text before it is reused; an agent step is
        // the same system prompt and history with four new pictures after it)
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0 - 1);
            while (common < m && tok[common] == q.ids[common] && !(has_images && pr.row_of[common] >= 0)) ++common;
        }
        const int fed = static_cast<int>(tok.size());
        int start = common;
        if (start > 0 && fed - start > E.rollback_slack()) start = 0;   // the sliding layers no longer hold the positions before `start`
        tok.assign(q.ids.begin(), q.ids.begin() + start);
        if (df) df->rollback(start);
        if (start > 0) proto("RESUME %d", start);
        // ---- prefill
        const double t0 = now_s();
        int done = start;
        bool cancelled = false;
        bool pic_failed = false;
        int first_pic = T0;
        if (has_images) for (int i = 0; i < T0; ++i) if (pr.row_of[i] >= 0) { first_pic = i; break; }
        std::vector<int> ple;
        while (done < T0) {
            int n = std::min(chunk, T0 - done);
            // the text before the first picture is read as a chunk of its own, while the cards are still encoding the pictures
            if (has_images && done < first_pic && done + n > first_pic) n = first_pic - done;
            const bool last = done + n >= T0;
            emb.resize(static_cast<size_t>(n) * c.n_embd);
            ple.assign(static_cast<size_t>(n), 0);
            if (!E.embed(q.ids.data() + done, n, emb.data(), err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            // picture rows replace the placeholder embeddings; their per-layer inputs use token 0
            for (int i = 0; i < n; ++i) {
                const int id = q.ids[done + i];
                ple[i] = id;
                if (has_images && pr.row_of[done + i] >= 0) {
                    std::string werr;
                    if (!vis->wait_row(pr.row_of[done + i], werr)) { proto("ERR image: %s", werr.c_str()); tok.clear(); pic_failed = true; break; }
                    vis->copy_row(pr.row_of[done + i], emb.data() + static_cast<size_t>(i) * c.n_embd);
                    ple[i] = 0;
                }
            }
            if (pic_failed) break;
            const bool tap_now = df && done + n > T0 - df_keep;
            E.capture_taps(tap_now);
            if (!E.forward_h(emb.data(), ple.data(), n, done, last ? lg.data() : nullptr, false, last && E.has_mtp() ? hrow.data() : nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            if (tap_now) {
                const float* rows[16];
                for (size_t k = 0; k < df->taps().size(); ++k) rows[k] = E.tap_rows(static_cast<int>(k));
                if (!df->inject(rows, n, done, err)) { proto("ERR dflash: %s", err.c_str()); return 1; }
            }
            for (int i = 0; i < n; ++i) tok.push_back(has_images && pr.row_of[done + i] >= 0 ? -2 - pr.row_of[done + i] : q.ids[done + i]);
            done += n;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        if (pic_failed) continue;
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            tok.clear();
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (done - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }
        // ---- decode
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        std::vector<float> one(static_cast<size_t>(c.n_embd));
        long mtp_drafted = 0, mtp_accepted = 0;
        const bool use_mtp = E.has_mtp() && q.mtp && limit > 1 && E.max_passes() <= 1;
        if (use_mtp) {
            // Draft, check, keep.  The drafter guesses the next tokens from the model's last hidden state; one pass of the model over [last token, guesses] gives its own distribution at each
            // of those positions; each token is drawn from that distribution (the same draw as without MTP) and a guess only decides whether the next row is already computed.
            const int K = E.mtp_draft(), En = c.n_embd;
            std::vector<float> hpend = hrow, hcur(static_cast<size_t>(En)), hnext(static_cast<size_t>(En)), lgs(static_cast<size_t>(K + 1) * V), hs(static_cast<size_t>(K + 1) * En), embv;
            std::vector<int> ids, drafts;
            auto is_end = [&](int t) { for (const int e : so.eos) if (e == t) return true; return false; };
            if (!finite_row(lg.data(), V)) finish = "nonfinite";
            else {
                int id_last = pick(lg.data(), V, q, rng);
                ++made;
                proto("T %d", id_last);
                bool over = false;
                if (is_end(id_last)) { finish = "stop"; over = true; }
                else if (made >= limit) over = true;
                while (!over) {
                    if (in.stop.load()) { finish = "cancel"; break; }
                    const int pos0 = static_cast<int>(tok.size());       // where id_last goes
                    drafts.clear();
                    const int want = std::min(K, limit - made - 1);
                    int tin = id_last;
                    std::copy(hpend.begin(), hpend.end(), hcur.begin());
                    for (int k = 0; k < want; ++k) {
                        int d = 0;
                        float p = 0.f;
                        if (!E.mtp_step(tin, hcur.data(), pos0, &d, &p, hnext.data(), err)) { proto("ERR mtp: %s", err.c_str()); return 1; }
                        if (p < so.mtp_min_p) break;
                        drafts.push_back(d);
                        tin = d;
                        hcur = hnext;
                    }
                    const int n = 1 + static_cast<int>(drafts.size());
                    ids.assign(1, id_last);
                    ids.insert(ids.end(), drafts.begin(), drafts.end());
                    embv.resize(static_cast<size_t>(n) * En);
                    if (!E.embed(ids.data(), n, embv.data(), err) || !E.forward_h(embv.data(), ids.data(), n, pos0, lgs.data(), true, hs.data(), err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                    int i = 0, s_tok = 0;
                    bool stop_now = false;
                    for (;; ++i) {
                        const float* row = lgs.data() + static_cast<size_t>(i) * V;
                        if (!finite_row(row, V)) { finish = "nonfinite"; stop_now = true; break; }
                        s_tok = pick(row, V, q, rng);
                        ++made;
                        proto("T %d", s_tok);
                        if (is_end(s_tok)) { finish = "stop"; stop_now = true; break; }
                        if (made >= limit) { stop_now = true; break; }
                        if (i < static_cast<int>(drafts.size()) && s_tok == drafts[static_cast<size_t>(i)]) { ++mtp_accepted; continue; }
                        break;
                    }
                    mtp_drafted += static_cast<long>(drafts.size());
                    for (int k = 0; k <= i; ++k) tok.push_back(ids[static_cast<size_t>(k)]);   // the inputs that were right: the last token and the guesses that were taken
                    if (stop_now) break;
                    id_last = s_tok;
                    std::copy(hs.begin() + static_cast<long>(i) * En, hs.begin() + static_cast<long>(i + 1) * En, hpend.begin());
                }
            }
        }
        const bool use_df = df && !use_mtp && q.mtp && limit > 1 && E.max_passes() <= 1;
        long df_drafted = 0, df_accepted = 0, df_rounds = 0;
        double df_ms = 0;
        if (use_df) {
            // Draft, check, keep (as MTP above): the drafter guesses a block after the last token, one pass of the model over [last token, guesses] gives its own distribution at each
            // of those positions, each token is drawn from it as without drafting, and a guess only decides whether the next row is already computed.  The rows of the model's
            // layers that the drafter reads are captured on that pass; the ones of the inputs that were right go to the drafter as context.
            const int K = std::max(1, std::min(so.dflash_draft, df->block() - 1)), En = c.n_embd;
            std::vector<float> lgs(static_cast<size_t>(K + 1) * V), embv;
            std::vector<int> ids, drafts;
            auto is_end = [&](int t) { for (const int e : so.eos) if (e == t) return true; return false; };
            if (!finite_row(lg.data(), V)) finish = "nonfinite";
            else {
                int id_last = pick(lg.data(), V, q, rng);
                ++made;
                proto("T %d", id_last);
                bool over = false;
                if (is_end(id_last)) { finish = "stop"; over = true; }
                else if (made >= limit) over = true;
                // How many guesses to ask for follows how many were taken lately: a round that checks n rows costs about as much as 1.5 + n/5 plain steps on the 3060s, so where
                // fewer than ~1.5 guesses a round are right (prose), drafting is a loss and the model runs plain for a few steps, then tries a short draft again.
                double df_ema = 2.0;
                int df_skip = 0;
                const bool df_adapt = !std::getenv("DFLASH_FIXED");
                while (!over) {
                    if (in.stop.load()) { finish = "cancel"; break; }
                    const int pos0 = static_cast<int>(tok.size());       // where id_last goes
                    drafts.clear();
                    int want = std::min(K, limit - made - 1);
                    if (df_adapt) {
                        if (df_skip > 0) { --df_skip; want = 0; }
                        else want = std::min(want, std::max(2, static_cast<int>(std::ceil(df_ema * 1.5)) + 1));
                    }
                    if (want > 0 && df->end() == pos0) {
                        const double td = now_s();
                        if (!df->draft(id_last, want, so.dflash_min_p, drafts, nullptr, err)) { proto("ERR dflash: %s", err.c_str()); return 1; }
                        df_ms += (now_s() - td) * 1000.0;
                    }
                    const int n = 1 + static_cast<int>(drafts.size());
                    ids.assign(1, id_last);
                    ids.insert(ids.end(), drafts.begin(), drafts.end());
                    embv.resize(static_cast<size_t>(n) * En);
                    E.capture_taps(true);
                    if (!E.embed(ids.data(), n, embv.data(), err) || !E.forward_h(embv.data(), ids.data(), n, pos0, lgs.data(), true, nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                    int i = 0, s_tok = 0;
                    bool stop_now = false;
                    for (;; ++i) {
                        const float* row = lgs.data() + static_cast<size_t>(i) * V;
                        if (!finite_row(row, V)) { finish = "nonfinite"; stop_now = true; break; }
                        s_tok = pick(row, V, q, rng);
                        ++made;
                        proto("T %d", s_tok);
                        if (is_end(s_tok)) { finish = "stop"; stop_now = true; break; }
                        if (made >= limit) { stop_now = true; break; }
                        if (i < static_cast<int>(drafts.size()) && s_tok == drafts[static_cast<size_t>(i)]) { ++df_accepted; continue; }
                        break;
                    }
                    df_drafted += static_cast<long>(drafts.size());
                    ++df_rounds;
                    if (df_adapt && !drafts.empty()) {
                        df_ema = 0.7 * df_ema + 0.3 * static_cast<double>(i);
                        if (df_ema < 1.5) { df_skip = 8; df_ema = 1.5; }
                    }
                    for (int k = 0; k <= i; ++k) tok.push_back(ids[static_cast<size_t>(k)]);   // the inputs that were right: the last token and the guesses that were taken
                    if (stop_now) break;
                    const float* rows[16];
                    for (size_t k = 0; k < df->taps().size(); ++k) rows[k] = E.tap_rows(static_cast<int>(k));
                    if (!df->inject(rows, i + 1, pos0, err)) { proto("ERR dflash: %s", err.c_str()); return 1; }
                    id_last = s_tok;
                }
            }
            E.capture_taps(false);
        }
        while (!use_mtp && !use_df && made < limit) {
            if (!finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            const int next = pick(lg.data(), V, q, rng);
            ++made;
            proto("T %d", next);
            bool is_eos = false;
            for (const int e : so.eos) is_eos |= e == next;
            if (is_eos) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (!E.embed(&next, 1, one.data(), err) || !E.forward(one.data(), &next, 1, static_cast<int>(tok.size()), lg.data(), false, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            tok.push_back(next);
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f%s", made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0,
              use_mtp ? (" mtp_drafted=" + std::to_string(mtp_drafted) + " mtp_accepted=" + std::to_string(mtp_accepted)).c_str()
                      : use_df ? (" mtp_drafted=" + std::to_string(df_drafted) + " mtp_accepted=" + std::to_string(df_accepted) + " dflash_rounds=" + std::to_string(df_rounds) + " dflash_draft_ms=" + std::to_string(static_cast<long>(df_ms))).c_str() : "");
        if (use_df) fprintf(stderr, "[dflash] %ld rounds, %ld guesses, %ld taken (%.2f tokens per round), drafter %.1f ms per round, %d tokens in %.0f ms\n", df_rounds, df_drafted, df_accepted,
                            df_rounds ? static_cast<double>(made - 1) / static_cast<double>(df_rounds) : 0.0, df_rounds ? df_ms / static_cast<double>(df_rounds) : 0.0, made, decode_ms);
        if (std::getenv("GEMMA_TRACE")) fprintf(stderr, "[trace] picture work %.0f ms, prompt %d tokens (%d reused) read in %.0f ms, %d tokens in %.0f ms, since the line arrived %.0f ms\n", (t_req_pic) * 1000.0, T0, start, prompt_ms, made, decode_ms, (now_s() - t_line) * 1000.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
        (void)t_req;
    }
    return 0;
}

}  // namespace strata::gemma
