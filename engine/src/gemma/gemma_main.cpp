// strata-gemma: Gemma 4 and Muse-Glimmer straight from a GGUF.  `strata-gemma --model F.gguf --serve ...` speaks Strata's engine line protocol (ids in, ids out);
// the other modes are for checking: --info, --logits (all logits of a token list), --gen (greedy), --bench.
#include "gemma_engine.hpp"
#include "gemma_serve.hpp"
#include "gemma_vision.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::gemma;

static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::atoi(t.c_str()));
    return v;
}
static std::vector<int> read_ids(const std::string& path) {
    std::ifstream f(path);
    std::vector<int> v;
    long x;
    while (f >> x) v.push_back(static_cast<int>(x));
    return v;
}

int main(int argc, char** argv) {
    std::string model, tokens, logits_out, trace_out, image_test, dflash_file;
    int dflash_gpu = -1, dflash_test = 0;
    Options o;
    bool serve = false, info = false, bench = false;
    int gen = 0;
    ServeOpts so;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "strata-gemma: %s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--gpu" || a == "--gpus") o.gpus = parse_ints(next());
        else if (a == "--layer-split") o.split = parse_ints(next());
        else if (a == "--ctx" || a == "--max-context") o.ctx = std::atoi(next().c_str());
        else if (a == "--chunk") o.chunk = std::atoi(next().c_str());
        else if (a == "--vram-reserve-mib") o.reserve_mib = static_cast<size_t>(std::atol(next().c_str()));
        else if (a == "--loop-adapter" || a == "--loop-file") o.loop_file = next();
        else if (a == "--loop-passes" || a == "--loop") o.loop_passes = std::atoi(next().c_str());
        else if (a == "--lora") o.lora_file = next();
        else if (a == "--mtp" || a == "--mtp-file") o.mtp_file = next();
        else if (a == "--mtp-min-p") so.mtp_min_p = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--mtp-draft") o.mtp_draft = std::max(1, std::min(8, std::atoi(next().c_str())));
        else if (a == "--dflash") dflash_file = next();
        else if (a == "--dflash-gpu") dflash_gpu = std::atoi(next().c_str());
        else if (a == "--dflash-draft") so.dflash_draft = std::max(1, std::min(15, std::atoi(next().c_str())));
        else if (a == "--dflash-min-p") so.dflash_min_p = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--dflash-selftest") dflash_test = std::atoi(next().c_str());   // N: N random context rows through the drafter (needs --dflash and --model; DFLASH_DUMP=DIR keeps its tensors)
        else if (a == "--lora-scale") o.lora_scale = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--serve") serve = true;
        else if (a == "--info") info = true;
        else if (a == "--bench") bench = true;
        else if (a == "--tokens-file") tokens = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--trace-out") trace_out = next();
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--image-test") image_test = next();
        else if (a == "--eos") so.eos = parse_ints(next());
        else if (a == "--mmproj" || a == "--vision") so.mmproj = next();
        else if (a == "--vision-gpus") so.vision_gpus = parse_ints(next());
        else if (a == "--image-tokens") { auto v = parse_ints(next()); if (v.size() == 2) { so.image_min_tokens = v[0]; so.image_max_tokens = v[1]; } }
        else if (a == "--image-ids") { auto v = parse_ints(next()); if (v.size() == 3) { so.image_token = v[0]; so.image_begin = v[1]; so.image_end = v[2]; } }
        else if (a == "--version") { printf("strata-gemma %s\n", STRATA_GEMMA_VERSION); return 0; }
        else { fprintf(stderr, "strata-gemma: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) { fprintf(stderr, "usage: strata-gemma --model FILE.gguf [--gpu 0[,1..]] [--layer-split a,b] [--ctx N] (--serve | --info | --tokens-file F [--logits-out F | --gen N] | --bench)\n"); return 2; }
    std::string err;
    if (!image_test.empty()) {   // --mmproj F --image-test PIC --logits-out FEATURES: the picture rows, for checking against another implementation
        auto v = VisionEncoder::create(so.mmproj, o.gpus.empty() ? 0 : o.gpus[0], so.image_min_tokens, so.image_max_tokens, so.vision_gpus, err);
        if (!v) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        PromptRows pr;
        const auto t0 = std::chrono::steady_clock::now();
        if (!v->build_prompt({1}, {image_test}, 1, -1, -1, pr, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        fprintf(stderr, "picture: %zu rows in %.0f ms\n", pr.ids.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (!v->wait_all(err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        std::vector<float> row(static_cast<size_t>(v->n_embd()));
        FILE* fo = fopen(logits_out.c_str(), "wb");
        for (size_t r = 0; r < pr.ids.size(); ++r) { v->copy_row(static_cast<int>(r), row.data()); fwrite(row.data(), 4, row.size(), fo); }
        fclose(fo);
        return 0;
    }
    if (dflash_test > 0) {
        auto f = GgufFile::open(model, err);
        ModelCfg c;
        if (!f || !read_config(*f, c, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        auto d = DFlash::create(dflash_file, *f, c.n_embd, c.n_vocab, dflash_gpu >= 0 ? dflash_gpu : 0, err);
        if (!d) { fprintf(stderr, "strata-gemma: --dflash: %s\n", err.c_str()); return 1; }
        const int N = dflash_test, E = c.n_embd, nt = static_cast<int>(d->taps().size());
        std::vector<std::vector<float>> feats(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(N) * E));
        uint64_t sd = 0x9E3779B97F4A7C15ull;
        auto rnd = [&]() { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; return static_cast<double>(sd >> 11) / 9007199254740992.0; };
        for (auto& v : feats) for (auto& x : v) { const double u1 = std::max(rnd(), 1e-12), u2 = rnd(); x = static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)); }
        if (const char* dd = std::getenv("DFLASH_DUMP")) { FILE* fo = fopen((std::string(dd) + "/feats.bin").c_str(), "wb"); for (auto& v : feats) fwrite(v.data(), 4, v.size(), fo); fclose(fo); }
        std::vector<const float*> rows;
        for (auto& v : feats) rows.push_back(v.data());
        if (!d->inject(rows.data(), N, 0, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        const int id = std::getenv("DFLASH_TEST_ID") ? std::atoi(std::getenv("DFLASH_TEST_ID")) : 1000;
        std::vector<int> out;
        std::vector<float> conf;
        if (!d->draft(id, 15, 0.f, out, &conf, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        printf("inject %d rows: %.1f ms, draft: %.1f ms\n", N, d->last_inject_ms(), d->last_draft_ms());
        if (const char* rp = std::getenv("DFLASH_TEST_REPS")) {   // steady-state timing
            const int reps = std::atoi(rp);
            double t_in = 0, t_dr = 0;
            for (int r = 0; r < reps; ++r) {
                d->rollback(N - 4);
                if (!d->inject(rows.data(), 4, N - 4, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
                t_in += d->last_inject_ms();
                if (!d->draft(id, 15, 0.f, out, &conf, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
                t_dr += d->last_draft_ms();
            }
            printf("steady state over %d rounds: inject(4 rows) %.2f ms, draft %.2f ms\n", reps, t_in / reps, t_dr / reps);
        }
        for (size_t i = 0; i < out.size(); ++i) printf("%d(%.3f) ", out[i], conf[i]);
        printf("\n");
        return 0;
    }
    if (info) {
        auto f = GgufFile::open(model, err);
        ModelCfg c;
        if (!f || !read_config(*f, c, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        printf("arch=%s layers=%d embd=%d heads=%d kv=%d vocab=%d window=%d ple=%d\n", c.arch == Arch::Gemma4 ? "gemma4" : "muse-glimmer", c.n_layers, c.n_embd, c.n_head, c.n_kv, c.n_vocab, c.window, c.ple_dim);
        return 0;
    }
    auto eng = Engine::create(model, o, err);
    if (!eng) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "strata-gemma: loaded (%s)\n", eng->describe().c_str());
    std::unique_ptr<DFlash> dflash;
    if (!dflash_file.empty()) {
        const ModelCfg& mc = eng->cfg();
        const int gpu = dflash_gpu >= 0 ? dflash_gpu : (o.gpus.empty() ? 0 : o.gpus.back());
        dflash = DFlash::create(dflash_file, eng->gguf(), mc.n_embd, mc.n_vocab, gpu, err);
        if (!dflash) { fprintf(stderr, "strata-gemma: --dflash: %s\n", err.c_str()); return 1; }
        fprintf(stderr, "strata-gemma: drafter loaded (%s)\n", dflash->describe().c_str());
        so.dflash = dflash.get();
    }
    if (serve) return run_serve(*eng, model, so);
    const ModelCfg& c = eng->cfg();
    if (bench) {
        std::vector<float> emb(static_cast<size_t>(o.chunk) * c.n_embd), lg(c.n_vocab);
        std::vector<int> ids(static_cast<size_t>(o.chunk), 1000);
        if (!eng->embed(ids.data(), o.chunk, emb.data(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<int> z(static_cast<size_t>(o.chunk), 0);
        const int np = std::min(o.ctx - 64, 2 * o.chunk);
        const auto t0 = std::chrono::steady_clock::now();
        int pos = 0;
        for (; pos + o.chunk <= np; pos += o.chunk) if (!eng->forward(emb.data(), z.data(), o.chunk, pos, lg.data(), false, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const double ps = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("prefill %d tokens: %.0f tok/s\n", pos, pos / ps);
        const auto t1 = std::chrono::steady_clock::now();
        const int nd = 32;
        for (int i = 0; i < nd; ++i) if (!eng->forward(emb.data(), z.data(), 1, pos + i, lg.data(), false, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const double ds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        printf("decode (ctx %d): %.1f tok/s\n", pos, nd / ds);
        return 0;
    }
    if (tokens.empty()) { fprintf(stderr, "strata-gemma: nothing to do (--serve, --tokens-file, --bench or --info)\n"); return 2; }
    std::vector<int> ids = read_ids(tokens);
    const int n = static_cast<int>(ids.size());
    std::vector<float> emb(static_cast<size_t>(n) * c.n_embd);
    if (!eng->embed(ids.data(), n, emb.data(), err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
    std::vector<std::vector<float>> trace;
    if (!trace_out.empty()) eng->set_trace(&trace);
    if (!logits_out.empty()) {
        // all logits, chunk by chunk
        FILE* fo = fopen(logits_out.c_str(), "wb");
        std::vector<float> lg(static_cast<size_t>(o.chunk) * c.n_vocab);
        for (int p = 0; p < n; p += o.chunk) {
            const int m = std::min(o.chunk, n - p);
            if (!eng->forward(emb.data() + static_cast<size_t>(p) * c.n_embd, ids.data() + p, m, p, lg.data(), true, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
            fwrite(lg.data(), 4, static_cast<size_t>(m) * c.n_vocab, fo);
        }
        fclose(fo);
        if (!trace_out.empty() && n <= o.chunk) {
            for (size_t l = 0; l < trace.size(); ++l) {
                FILE* ft = fopen((trace_out + ".l" + std::to_string(l)).c_str(), "wb");
                fwrite(trace[l].data(), 4, trace[l].size(), ft);
                fclose(ft);
            }
        }
        return 0;
    }
    std::vector<float> lg(c.n_vocab);
    int pos = 0;
    for (int p = 0; p < n; p += o.chunk) {
        const int m = std::min(o.chunk, n - p);
        if (!eng->forward(emb.data() + static_cast<size_t>(p) * c.n_embd, ids.data() + p, m, p, lg.data(), false, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
        pos = p + m;
    }
    for (int g = 0; g < gen; ++g) {
        int best = 0;
        for (int i = 1; i < c.n_vocab; ++i) if (lg[i] > lg[best]) best = i;
        printf("%d ", best);
        fflush(stdout);
        bool stop = false;
        for (int e : so.eos) stop |= e == best;
        if (stop) break;
        std::vector<float> one(c.n_embd);
        eng->embed(&best, 1, one.data(), err);
        if (!eng->forward(one.data(), &best, 1, pos++, lg.data(), false, err)) { fprintf(stderr, "strata-gemma: %s\n", err.c_str()); return 1; }
    }
    printf("\n");
    return 0;
}
