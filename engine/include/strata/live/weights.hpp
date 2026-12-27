// include/strata/live/weights.hpp - looking into the model while it runs, and changing it (docs/LIVE_WEIGHTS.md).
//
// The engine gives a View: its tensors by the names of the model's file, row by row, in the form it computes with ("raw":
// BF16, Q4_K ...).  Everything else is here and knows no model: changes with their history, the check after each write,
// searches, pictures of a matrix.  A row is the file's: ne[0] numbers that lie side by side.
//
// Nothing here runs unless the engine was started with STRATA_LIVE=1 in its environment.
#pragma once
#include "strata/live/json.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace strata::live {

using js::Value;

struct Error {
    int status;
    std::string msg;
};

struct Info {
    std::string name;
    std::string type;     // the file's
    std::string stored;   // what the engine computes with
    std::string where;    // the card, or main memory
    int64_t cols = 0, rows = 0, mats = 1;   // rows: of all matrices together
    int layer = -1;
    std::string why;      // why it cannot be changed (empty: it can)
};

// what an engine gives.  Every call comes from the engine's own thread, with nothing under way on the cards.
struct View {
    virtual ~View() = default;
    std::vector<Info> list;
    std::unordered_map<std::string, int> by_name;
    void add(Info i) { by_name[i.name] = (int) list.size(); list.push_back(std::move(i)); }
    virtual size_t row_bytes(int t) const = 0;
    virtual std::pair<int, size_t> block(int t) const = 0;   // the numbers that are stored together, and their bytes
    virtual void get(int t, int64_t r0, int64_t n, uint8_t* raw) = 0;         // as the model has it now
    virtual void put(int t, int64_t r0, int64_t n, const uint8_t* raw) = 0;   // into every copy the engine holds
    virtual void file(int t, int64_t r0, int64_t n, uint8_t* raw) = 0;        // as it was loaded
    virtual void decode(int t, const uint8_t* raw, int64_t n, float* out) const = 0;
    virtual bool encode(int t, const float* in, int64_t n, uint8_t* raw) const = 0;   // false: a number the form cannot hold
    // x times whole rows without finding their form anew: blocks carry their scale, and only that changes (false: it has none)
    virtual bool scaled(int, const uint8_t* /*raw*/, int64_t /*n*/, double /*x*/, uint8_t* /*out*/) const { return false; }
};

// Some rows of one tensor beside the model, as the file has them to begin with.  What is done to them is done as it would be
// in the model, and the model knows nothing of it.
struct Sheet : View {
    View& of;
    const int t;
    const int64_t r0, n;
    const size_t rb;
    std::vector<uint8_t> bytes;
    Sheet(View& view, int tensor, int64_t first, int64_t count)
        : of(view), t(tensor), r0(first), n(count), rb(view.row_bytes(tensor)), bytes((size_t) count * rb) {
        add(of.list[(size_t) t]);
        const int64_t step = std::max<int64_t>(1, (int64_t) (((size_t) 64 << 20) / rb));
        for (int64_t a = 0; a < n; a += step) of.file(t, r0 + a, std::min(step, n - a), bytes.data() + (size_t) a * rb);
    }
    size_t row_bytes(int) const override { return rb; }
    std::pair<int, size_t> block(int) const override { return of.block(t); }
    void get(int, int64_t a, int64_t k, uint8_t* raw) override {   // (the rows beside them are the file's)
        const int64_t in = std::clamp(r0, a, a + k), out = std::clamp(r0 + n, a, a + k);
        if (in >= out) { of.file(t, a, k, raw); return; }
        if (in > a) of.file(t, a, in - a, raw);
        std::memcpy(raw + (size_t) (in - a) * rb, bytes.data() + (size_t) (in - r0) * rb, (size_t) (out - in) * rb);
        if (a + k > out) of.file(t, out, a + k - out, raw + (size_t) (out - a) * rb);
    }
    void put(int, int64_t a, int64_t k, const uint8_t* raw) override {
        const int64_t in = std::clamp(r0, a, a + k), out = std::clamp(r0 + n, a, a + k);
        if (in < out) std::memcpy(bytes.data() + (size_t) (in - r0) * rb, raw + (size_t) (in - a) * rb, (size_t) (out - in) * rb);
    }
    void file(int, int64_t a, int64_t k, uint8_t* raw) override { of.file(t, a, k, raw); }
    void decode(int, const uint8_t* raw, int64_t k, float* out) const override { of.decode(t, raw, k, out); }
    bool encode(int, const float* in, int64_t k, uint8_t* raw) const override { return of.encode(t, in, k, raw); }
    bool scaled(int, const uint8_t* raw, int64_t k, double x, uint8_t* out) const override { return of.scaled(t, raw, k, x, out); }
};

template <class F> void in_threads(int64_t n, F f) {   // f(first, end) over pieces of 0 .. n
    const int64_t nt = std::min<int64_t>(n, std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    if (nt <= 1) { f((int64_t) 0, n); return; }
    std::vector<std::thread> th;
    std::vector<std::exception_ptr> failed((size_t) nt);   // what one of them throws is thrown here
    for (int64_t w = 0; w < nt; ++w)
        th.emplace_back([&, w] { try { f(n * w / nt, n * (w + 1) / nt); } catch (...) { failed[(size_t) w] = std::current_exception(); } });
    for (auto& t : th) t.join();
    for (auto& x : failed) if (x) std::rethrow_exception(x);
}

struct Condition {
    int kind = 0;   // see read()
    double a = 0, b = 0;
    bool ok(float v, float was) const {
        switch (kind) {
            case 0: return std::fabs(v - a) <= b;
            case 1: return v > a;
            case 2: return v < a;
            case 3: return v >= a && v <= b;
            case 4: return std::fabs(v) > a;
            case 5: return std::fabs(v) < a;
            default: return std::memcmp(&v, &was, 4) != 0;
        }
    }
    static Condition read(const Value& v) {
        static const char* const names[] = {"equal", "greater", "less", "between", "abs_greater", "abs_less", "changed"};
        Condition c;
        c.kind = -1;
        for (int i = 0; i < 7; ++i) if (v["is"].str() == names[i]) c.kind = i;
        if (c.kind < 0) throw Error{400, "a condition is one of equal, greater, less, between, abs_greater, abs_less and changed"};
        if (c.kind < 6 && !v["a"].is_num()) throw Error{400, "the condition \"" + v["is"].str() + "\" needs the number a"};
        c.a = v["a"].num();
        c.b = v["b"].is_num() ? v["b"].num() : c.kind == 0 ? 1e-6 : c.a;
        return c;
    }
};

// what a text left behind when it was read for a trace
struct Seen {
    std::vector<std::vector<float>> states;                      // the last token's state after each layer
    std::vector<float> last;                                     // what the output matrix was multiplied with
    std::vector<std::vector<std::pair<int, int>>> experts;       // by layer: the routed experts the text used, how often
};

class Weights {
public:
    using Unpack = std::function<bool(const std::string& text, std::vector<uint8_t>& bytes)>;   // base64
    Weights(View& view, Unpack from_text) : v(view), unpack(std::move(from_text)) {}

    struct Step {
        long long id;                 // the change it belongs to: a large one is kept in several steps
        int t;
        int64_t first, count;
        std::string what;
        bool from_file;               // the rows were as loaded before it
        std::vector<uint8_t> before;  // else what they were
    };

    long long rows_changed() const { long long n = 0; for (auto& x : touched) n += (long long) x.second.size(); for (auto& k : kept) n += k.count; return n; }
    long long changes() const { long long n = 0, last = 0; for (auto& s : done) { n += s.id != last; last = s.id; } return n; }

    Value tensors() const {
        Value a = Value::array();
        for (size_t t = 0; t < v.list.size(); ++t) {
            const Info& i = v.list[t];
            Value o = Value::object();
            o.set("name", i.name); o.set("type", i.type); o.set("stored", i.stored); o.set("where", i.where);
            o.set("cols", (long long) i.cols); o.set("rows", (long long) i.rows); o.set("mats", (long long) i.mats);
            o.set("layer", i.layer); o.set("bytes", (long long) (v.row_bytes((int) t) * i.rows));
            o.set("changeable", i.why.empty());
            if (!i.why.empty()) o.set("why", i.why);
            const auto it = touched.find((int) t);
            o.set("changed_rows", it == touched.end() ? 0LL : (long long) it->second.size());
            a.push(o);
        }
        return a;
    }

    // rows as float32, one after the other
    std::string rows(const Value& b) {
        const int t = tensor(b);
        const auto rows_asked = range(b, t);
        const int64_t r0 = rows_asked.first, n = rows_asked.second;
        const size_t cols = (size_t) v.list[t].cols, rb = v.row_bytes(t);
        if ((size_t) n * cols > kMostNumbers) throw Error{413, "at most " + std::to_string(kMostNumbers) + " numbers are read at once"};
        std::vector<uint8_t> raw((size_t) n * rb);
        if (b["of"].str() == "file") v.file(t, r0, n, raw.data()); else v.get(t, r0, n, raw.data());
        std::string out((size_t) n * cols * 4, '\0');
        in_threads(n, [&](int64_t a, int64_t e) { for (int64_t r = a; r < e; ++r) v.decode(t, raw.data() + r * rb, 1, (float*) (&out[0]) + r * cols); });
        return out;
    }

    // one change of the weights, by the name of its request
    Value step(const std::string& what, const Value& b) {
        if (what == "change") return change(b);
        if (what == "write") return write(b);
        if (what == "project") return project(b);
        if (what == "restore") return restore(b);
        throw Error{400, "a change of the weights is one of change, write, project and restore"};
    }

    // {tensors: [{name, rows: [[first, count], ...], steps: [{what, body}, ...]}], only_look}: these rows become what the file's
    // rows are after these steps, one after another, whatever else was done to them.  So a change can be taken out from
    // under later ones: the steps are the ones that stay.  Nothing is taken from the numbers in the model, so what the
    // rounding of a step left behind goes with it, and rows without a step are the file's to the last bit.
    // A step is run with all of its rows, for some look at a whole matrix: the rows grow by those of every step that
    // touches them.  only_look: nothing is written, and the answer says how many rows are not what they should be.
    Value remake(const Value& b) {
        if (is_aside) throw Error{409, "the changes are set aside: bring them back first"};
        const bool look = b["only_look"].truthy();
        const long long id = look ? 0 : next_id++;
        long long rows = 0, off = 0, as_file = 0;
        Value all = Value::array();
        try {
            for (const Value& one : b["tensors"].a) {
                const int t = tensor(one, !look);
                const size_t rb = v.row_bytes(t);
                struct Span { int64_t a, e; };
                std::vector<Span> parts, steps;
                for (const Value& r : one["rows"].a) {
                    Value x = Value::object();
                    x.set("first", r.a.size() == 2 ? r.a[0].integer(-1) : -1LL); x.set("count", r.a.size() == 2 ? r.a[1].integer(-1) : -1LL);
                    const auto got = range(x, t);
                    parts.push_back({got.first, got.first + got.second});
                }
                if (parts.empty()) parts.push_back({0, v.list[(size_t) t].rows});
                for (const Value& s : one["steps"].a) {
                    if (s["body"]["name"].is_str() && tensor(s["body"]) != t) throw Error{400, "a step of another tensor"};
                    if (!s["body"]["name"].is_str()) { steps.push_back({0, 0}); continue; }   // (every tensor's rows as in the file)
                    const auto got = span(s["what"].str(), s["body"], t);
                    steps.push_back({got.first, got.first + got.second});
                }
                for (bool more = true; more;) {
                    more = false;
                    for (const Span& s : steps)
                        for (Span& p : parts)
                            if (s.a < p.e && p.a < s.e && (s.a < p.a || s.e > p.e)) { p = {std::min(p.a, s.a), std::max(p.e, s.e)}; more = true; }
                    std::sort(parts.begin(), parts.end(), [](const Span& x, const Span& y) { return x.a < y.a; });
                    std::vector<Span> joined;
                    for (const Span& p : parts) { if (!joined.empty() && p.a <= joined.back().e) joined.back().e = std::max(joined.back().e, p.e); else joined.push_back(p); }
                    parts = std::move(joined);
                }
                std::vector<Value> told(steps.size());
                for (const Span& p : parts) {
                    Sheet sheet(v, t, p.a, p.e - p.a);
                    Weights beside(sheet, unpack);
                    beside.keeps = false;
                    for (size_t i = 0; i < steps.size(); ++i)
                        if (steps[i].a == steps[i].e || (steps[i].a < p.e && p.a < steps[i].e)) told[i] = beside.step(one["steps"].a[i]["what"].str(), one["steps"].a[i]["body"]);
                    const int64_t piece = std::max<int64_t>(1, (int64_t) (kPiece / rb));
                    std::vector<uint8_t> now, file;
                    for (int64_t a = p.a; a < p.e; a += piece) {
                        const int64_t k = std::min(piece, p.e - a);
                        const uint8_t* const want = sheet.bytes.data() + (size_t) (a - p.a) * rb;
                        now.resize((size_t) k * rb); file.resize((size_t) k * rb);
                        v.get(t, a, k, now.data());
                        v.file(t, a, k, file.data());
                        long long here = 0;
                        for (int64_t r = 0; r < k; ++r) {
                            here += std::memcmp(now.data() + (size_t) r * rb, want + (size_t) r * rb, rb) != 0;
                            as_file += std::memcmp(file.data() + (size_t) r * rb, want + (size_t) r * rb, rb) == 0;
                        }
                        rows += k; off += here;
                        if (look || here == 0) continue;
                        remember(id, t, a, k, "remake");
                        store(t, a, k, want);
                    }
                }
                Value o = Value::object(), list = Value::array();
                for (Value& x : told) list.push(std::move(x));
                o.set("name", v.list[(size_t) t].name); o.set("steps", list);
                all.push(o);
            }
        } catch (...) {
            if (!done.empty() && done.back().id == id) undo();   // all of it or nothing
            throw;
        }
        Value o = Value::object();
        o.set("id", !done.empty() && done.back().id == id ? id : 0LL);
        o.set("rows", rows);                     // the rows that were worked out
        o.set(look ? "rows_off" : "rows_moved", off);   // of them, those that were not like that
        o.set("rows_as_in_the_file", as_file);   // ... and those that are the file's now
        o.set("tensors", all);                   // what each step did, as its own request would have said it
        o.set("changed_rows", rows_changed());
        return o;
    }

    // rows of its caller's own numbers (values: float32, count x cols), or single numbers (cells: [[row, column, number], ...])
    Value write(const Value& b) {
        const int t = tensor(b, true);
        if (b["cells"].is_arr()) {
            const auto held = span("write", b, t);
            std::map<int64_t, std::vector<std::pair<size_t, float>>> own;
            for (const Value& x : b["cells"].a) own[x.a[0].integer()].push_back({(size_t) x.a[1].integer(), (float) x.a[2].num()});
            return apply(t, held.first, held.second, "write", [&](int64_t r, const float*, const float*, float* now) {
                const auto it = own.find(r);
                if (it != own.end()) for (const auto& x : it->second) now[x.first] = x.second;
            });
        }
        const std::vector<uint8_t> values = bytes(b["values"], "values");
        const auto rows_asked = range(b, t);
        const int64_t r0 = rows_asked.first, n = rows_asked.second;
        const size_t cols = (size_t) v.list[t].cols;
        if (values.size() != (size_t) n * cols * 4) throw Error{400, "values has " + std::to_string(values.size() / 4) + " numbers, " + std::to_string((size_t) n * cols) + " are needed"};
        const float* in = (const float*) values.data();
        return apply(t, r0, n, "write", [&](int64_t r, const float*, const float*, float* now) { std::memcpy(now, in + (r - r0) * cols, cols * 4); });
    }

    // project: what each matrix writes along a direction (one number for each of its rows) becomes 1 + value times as much;
    // -1 takes it away, and everything at right angles to it stays
    Value project(const Value& b) {
        const int t = tensor(b, true);
        const std::vector<uint8_t> direction = bytes(b["direction"], "the direction");
        const auto rows_asked = range(b, t);
        const int64_t r0 = rows_asked.first, n = rows_asked.second, cols = v.list[t].cols, per = v.list[t].rows / std::max<int64_t>(1, v.list[t].mats);
        if (r0 % per != 0 || n % per != 0) throw Error{400, "a direction is changed in whole matrices of " + std::to_string(per) + " rows"};
        if (direction.size() != (size_t) per * 4) throw Error{400, "the direction has " + std::to_string(direction.size() / 4) + " numbers, " + std::to_string(per) + " are needed"};
        if (!b["value"].is_num() || !std::isfinite(b["value"].num())) throw Error{400, "a value is needed"};
        const double x = b["value"].num();
        std::vector<float> d((size_t) per);
        std::memcpy(d.data(), direction.data(), direction.size());
        double size = 0;
        for (float one : d) size += (double) one * one;
        if (!(size > 0) || !std::isfinite(size)) throw Error{400, "the direction has no length"};
        const int64_t mats = n / per;
        std::vector<double> along((size_t) (mats * cols), 0.0);   // the direction times each matrix
        const size_t rb = v.row_bytes(t);
        const int64_t step = std::max<int64_t>(1, (int64_t) (kPiece / rb));
        for (int64_t a = 0; a < n; a += step) {
            const int64_t k = std::min(step, n - a);
            std::vector<uint8_t> raw((size_t) k * rb);
            v.get(t, r0 + a, k, raw.data());
            std::mutex mu;
            in_threads(k, [&](int64_t p, int64_t q) {
                std::vector<float> row((size_t) cols);
                std::vector<double> mine((size_t) cols, 0.0);
                const auto give = [&](int64_t m) {
                    std::lock_guard<std::mutex> lk(mu);
                    for (int64_t c = 0; c < cols; ++c) { along[(size_t) (m * cols + c)] += mine[(size_t) c]; mine[(size_t) c] = 0; }
                };
                for (int64_t r = p; r < q; ++r) {
                    v.decode(t, raw.data() + (size_t) r * rb, 1, row.data());
                    const double w = d[(size_t) ((a + r) % per)];
                    for (int64_t c = 0; c < cols; ++c) mine[(size_t) c] += w * row[(size_t) c];
                    if (r + 1 == q || (a + r + 1) % per == 0) give((a + r) / per);
                }
            });
        }
        char what[48];
        std::snprintf(what, sizeof what, "project %.6g", x);
        return apply(t, r0, n, what, [&](int64_t r, const float* was, const float*, float* now) {
            const int64_t m = (r - r0) / per;
            const double w = x * d[(size_t) ((r - r0) % per)] / size;
            for (int64_t c = 0; c < cols; ++c) now[c] = (float) (was[c] + w * along[(size_t) (m * cols + c)]);
        }, -1, &d);
    }

    // multiply, set, add, noise (value x the row's own size, a seed) or copy (from row `source` on), on rows and columns
    // and, with `where`, on the numbers that meet every condition only.  multiply, set, add and copy take `values` as well: a
    // number for each number of the rows (float32, count x cols) in place of `value` or `source`
    Value change(const Value& b) {
        const int t = tensor(b, true);
        const auto rows_asked = range(b, t);
        const int64_t r0 = rows_asked.first, n = rows_asked.second;
        const int64_t cols = v.list[t].cols, c0 = b["from_col"].integer(0), c1 = b["to_col"].is_num() ? b["to_col"].integer() : cols;
        if (c0 < 0 || c1 > cols || c0 >= c1) throw Error{400, "the columns must lie within 0 to " + std::to_string(cols)};
        const std::string op = b["op"].str();
        static const char* const ops[] = {"multiply", "set", "add", "noise", "copy"};
        int k = -1;
        for (int i = 0; i < 5; ++i) if (op == ops[i]) k = i;
        if (k < 0) throw Error{400, "op is one of multiply, set, add, noise and copy"};
        const bool own = b["values"].is_str() && k != 3;
        if (k < 4 && !own && !b["value"].is_num()) throw Error{400, "a value is needed"};
        const double x = b["value"].num();
        if (!std::isfinite(x)) throw Error{400, "the value is not a number"};
        const std::vector<Condition> where = conditions(b);
        std::vector<float> src;
        if (own) {
            const std::vector<uint8_t> raw = bytes(b["values"], "values");
            if (raw.size() != (size_t) n * cols * 4) throw Error{400, "values has " + std::to_string(raw.size() / 4) + " numbers, " + std::to_string(n * cols) + " are needed"};
            src.resize((size_t) n * cols);
            std::memcpy(src.data(), raw.data(), raw.size());
        } else if (k == 4) {
            const int64_t s0 = b["source"].integer(-1);
            if (s0 < 0 || s0 + n > v.list[t].rows) throw Error{400, "the rows to copy from must lie within the tensor"};
            const size_t rb = v.row_bytes(t);
            std::vector<uint8_t> raw((size_t) n * rb);
            v.get(t, s0, n, raw.data());
            src.resize((size_t) n * cols);
            v.decode(t, raw.data(), n, src.data());
        }
        const unsigned long long seed = (unsigned long long) b["seed"].integer(1);
        std::string what = op;
        if (k < 4 && !own) { char num[32]; std::snprintf(num, sizeof num, " %.6g", x); what += num; }
        const double whole = k == 0 && !own && where.empty() && c0 == 0 && c1 == cols && x >= 0 ? x : -1;
        return apply(t, r0, n, what, [&](int64_t r, const float* was, const float* file, float* now) {
            double size = 0;
            std::mt19937_64 rng;
            std::normal_distribution<float> bell;
            if (k == 3) {
                for (int64_t c = 0; c < cols; ++c) size += (double) was[c] * was[c];
                size = std::sqrt(size / cols);
                rng.seed(seed * 1000003ull + (unsigned long long) r);
            }
            for (int64_t c = c0; c < c1; ++c) {
                const float noise = k == 3 ? bell(rng) : 0.f;   // (drawn for every column: the same seed gives the same numbers whatever `where` says)
                bool yes = true;
                for (const Condition& w : where) yes = yes && w.ok(was[c], file[c]);
                if (!yes) continue;
                const double y = own ? src[(size_t) (r - r0) * cols + c] : x;
                switch (k) {
                    case 0: now[c] = (float) (was[c] * y); break;
                    case 1: now[c] = (float) y; break;
                    case 2: now[c] = (float) (was[c] + y); break;
                    case 3: now[c] = (float) (was[c] + noise * size * x); break;
                    default: now[c] = src[(size_t) (r - r0) * cols + c];
                }
            }
        }, whole);
    }

    // rows as they were loaded: of one tensor, or of all
    Value restore(const Value& b) {
        if (is_aside) throw Error{409, "the changes are set aside: bring them back first"};
        long long rows = 0;
        std::vector<int> which;
        const bool all = !b["name"].is_str();
        const long long id = next_id++;
        if (all) for (auto& x : touched) which.push_back(x.first); else which.push_back(tensor(b, true));
        for (int t : which) {
            int64_t r0 = 0, n = v.list[t].rows;
            if (!all) std::tie(r0, n) = range(b, t);
            const auto it = touched.find(t);
            if (it == touched.end()) continue;
            const std::vector<int64_t> mine(it->second.lower_bound(r0), it->second.lower_bound(r0 + n));
            for (size_t i = 0; i < mine.size();) {
                size_t e = i + 1;
                while (e < mine.size() && mine[e] == mine[e - 1] + 1 && (e - i) * v.row_bytes(t) < kPiece) ++e;
                const int64_t a = mine[i], c = (int64_t) (e - i);
                std::vector<uint8_t> want((size_t) c * v.row_bytes(t));
                v.file(t, a, c, want.data());
                remember(id, t, a, c, "restore");
                store(t, a, c, want.data());
                rows += c;
                i = e;
            }
        }
        Value o = Value::object();
        o.set("rows", rows);
        o.set("changed_rows", rows_changed());
        return o;
    }

    // on: the model as it was loaded, for a comparison, the changed rows kept beside it; off: they are put back, byte for byte
    void aside(bool on) {
        if (on == is_aside) return;
        if (on) {
            for (auto& x : touched) {
                const size_t rb = v.row_bytes(x.first);
                for (auto it = x.second.begin(); it != x.second.end();) {
                    Kept k;
                    k.t = x.first;
                    k.first = *it;
                    while (it != x.second.end() && *it == k.first + k.count && (size_t) k.count * rb < kPiece) { ++k.count; ++it; }
                    k.bytes.resize((size_t) k.count * rb);
                    v.get(k.t, k.first, k.count, k.bytes.data());
                    kept.push_back(std::move(k));
                }
            }
        }
        is_aside = on;
        for (const Kept& k : kept) {
            std::vector<uint8_t> file;
            if (on) { file.resize(k.bytes.size()); v.file(k.t, k.first, k.count, file.data()); }
            store(k.t, k.first, k.count, on ? file.data() : k.bytes.data());
        }
        if (!on) kept.clear();   // (`touched` has the rows again)
    }
    bool set_aside() const { return is_aside; }

    // the last change taken back
    Value undo() {
        if (is_aside) throw Error{409, "the changes are set aside: bring them back first"};
        if (done.empty()) throw Error{409, "there is no change to take back"};
        const long long id = done.back().id;
        Value o = Value::object();
        o.set("id", id); o.set("name", v.list[done.back().t].name); o.set("what", done.back().what);
        long long rows = 0;
        while (!done.empty() && done.back().id == id) {
            const Step& s = done.back();
            std::vector<uint8_t> want = s.before;
            if (s.from_file) { want.resize((size_t) s.count * v.row_bytes(s.t)); v.file(s.t, s.first, s.count, want.data()); }
            store(s.t, s.first, s.count, want.data());
            rows += s.count;
            held -= s.before.size();
            done.pop_back();
        }
        o.set("rows", rows);
        o.set("changed_rows", rows_changed());
        o.set("left", changes());
        return o;
    }

    Value history() const {
        Value a = Value::array();
        for (size_t i = 0; i < done.size(); ++i) {
            size_t e = i;
            long long rows = 0;
            while (e < done.size() && done[e].id == done[i].id) rows += done[e++].count;
            Value o = Value::object();
            o.set("id", done[i].id); o.set("name", v.list[done[i].t].name); o.set("first", (long long) done[i].first); o.set("rows", rows); o.set("what", done[i].what);
            a.push(o);
            i = e - 1;
        }
        return a;
    }

    // the changed rows of every tensor, as [first, count] runs
    Value changed() const {
        Value a = Value::array();
        for (auto& x : touched) {
            Value o = Value::object(), runs = Value::array();
            o.set("name", v.list[x.first].name);
            for (auto it = x.second.begin(); it != x.second.end();) {
                const int64_t r0 = *it;
                int64_t n = 0;
                while (it != x.second.end() && *it == r0 + n) { ++n; ++it; }
                Value r = Value::array();
                r.push((long long) r0); r.push((long long) n);
                runs.push(r);
            }
            o.set("rows", runs);
            a.push(o);
        }
        return a;
    }

    // the numbers that meet every condition: how many in each tensor, and the first ones
    Value search(const Value& b) {
        const std::vector<Condition> where = conditions(b);
        if (where.empty()) throw Error{400, "a search needs a condition"};
        const size_t most = (size_t) std::max(1LL, std::min(10000LL, b["limit"].integer(200)));
        std::vector<int> which;
        if (b["names"].is_arr()) for (auto& x : b["names"].a) { Value one = Value::object(); one.set("name", x.str()); which.push_back(tensor(one)); }
        else which.push_back(tensor(b));
        const bool only_changed = std::any_of(where.begin(), where.end(), [](const Condition& c) { return c.kind == 6; });
        Value hits = Value::array(), counts = Value::array();
        long long total = 0;
        size_t shown = 0;
        for (int t : which) {
            long long here = 0;
            if (!only_changed || touched.count(t)) {
                each_piece(t, 0, v.list[t].rows, [&](int64_t a, int64_t n, const float* now, const float* file) {
                    const int64_t cols = v.list[t].cols;
                    std::atomic<long long> found{0};
                    in_threads(n, [&](int64_t p, int64_t q) {
                        long long k = 0;
                        for (int64_t i = p * cols; i < q * cols; ++i) { bool yes = true; for (auto& w : where) yes = yes && w.ok(now[i], file[i]); k += yes; }
                        found += k;
                    });
                    here += found;
                    for (int64_t i = 0; found > 0 && i < n * cols && shown < most; ++i) {
                        bool yes = true;
                        for (auto& w : where) yes = yes && w.ok(now[i], file[i]);
                        if (!yes) continue;
                        Value h = Value::object();
                        h.set("name", v.list[t].name); h.set("row", (long long) (a + i / cols)); h.set("col", (long long) (i % cols));
                        h.set("value", (double) now[i]); h.set("file", (double) file[i]);
                        hits.push(h);
                        ++shown;
                    }
                });
            }
            total += here;
            Value c = Value::object();
            c.set("name", v.list[t].name); c.set("count", here);
            counts.push(c);
        }
        Value o = Value::object();
        o.set("total", total); o.set("tensors", counts); o.set("hits", hits);
        return o;
    }

    // a tensor at a glance: its numbers' sizes, and a picture of width x height cells (each the root mean square of its
    // numbers; `of`: "now", "file" or "difference")
    Value look(const Value& b) {
        const int t = tensor(b);
        const auto rows_asked = range(b, t);
        const int64_t r0 = rows_asked.first, rn = rows_asked.second;
        const int64_t cols = v.list[t].cols;
        const int64_t w = std::min<int64_t>(cols, std::max(1LL, std::min(1024LL, b["width"].integer(256)))), h = std::min<int64_t>(rn, std::max(1LL, std::min(1024LL, b["height"].integer(256))));
        const int of = b["of"].str() == "file" ? 1 : b["of"].str() == "difference" ? 2 : 0;
        std::vector<double> sum((size_t) w * h, 0), num((size_t) w * h, 0);
        double lo = 1e300, hi = -1e300, s1 = 0, s2 = 0;
        long long zero = 0;
        const int64_t first = r0, all = rn;
        each_piece(t, r0, rn, [&](int64_t a, int64_t n, const float* now, const float* file) {
            for (int64_t r = 0; r < n; ++r) {
                const int64_t y = (a - first + r) * h / all;
                for (int64_t c = 0; c < cols; ++c) {
                    const size_t i = (size_t) r * cols + c;
                    const double x = of == 0 ? now[i] : of == 1 ? file[i] : (double) now[i] - file[i];
                    lo = std::min(lo, x); hi = std::max(hi, x); s1 += x; s2 += x * x; zero += x == 0;
                    const size_t cell = (size_t) y * w + (size_t) (c * w / cols);
                    sum[cell] += x * x; num[cell] += 1;
                }
            }
        });
        const double n = (double) rn * cols;
        Value o = Value::object(), cells = Value::array();
        o.set("min", lo); o.set("max", hi); o.set("mean", s1 / n); o.set("rms", std::sqrt(s2 / n)); o.set("zeros", zero); o.set("numbers", (long long) n);
        for (size_t i = 0; i < sum.size(); ++i) cells.push(Value::fixed(std::sqrt(sum[i] / std::max(1.0, num[i])), 6));
        o.set("width", (long long) w); o.set("height", (long long) h); o.set("cells", cells);
        return o;
    }

    // every tensor against the file: the rows that differ must be the ones that were changed
    Value check() {
        long long same = 0, differ = 0, wrong = 0;
        Value bad = Value::array();
        for (size_t t = 0; t < v.list.size(); ++t) {
            const size_t rb = v.row_bytes((int) t);
            const int64_t rows = v.list[t].rows, step = std::max<int64_t>(1, (int64_t) (kPiece / rb));
            const auto it = touched.find((int) t);
            std::vector<uint8_t> now, was;
            long long here = 0;
            for (int64_t r0 = 0; r0 < rows; r0 += step) {
                const int64_t n = std::min(step, rows - r0);
                now.resize((size_t) n * rb); was.resize((size_t) n * rb);
                v.get((int) t, r0, n, now.data());
                v.file((int) t, r0, n, was.data());
                for (int64_t r = 0; r < n; ++r) {
                    if (std::memcmp(now.data() + r * rb, was.data() + r * rb, rb) == 0) { ++same; continue; }
                    ++differ;
                    if (it == touched.end() || !it->second.count(r0 + r)) { ++wrong; ++here; }
                }
            }
            if (here) { Value o = Value::object(); o.set("name", v.list[t].name); o.set("rows", here); bad.push(o); }
        }
        Value o = Value::object();
        o.set("rows_as_in_the_file", same); o.set("rows_changed", differ); o.set("rows_wrong", wrong); o.set("wrong", bad);
        return o;
    }

private:
    View& v;
    const Unpack unpack;
    bool keeps = true;                                      // a history to go back through
    static constexpr size_t kPiece = (size_t) 64 << 20;
    static constexpr size_t kMostNumbers = (size_t) 16 << 20;
    static constexpr size_t kExamples = 8;
    static constexpr size_t kMostHeld = (size_t) 2 << 30;   // what the history may keep: the oldest changes go first
    struct Kept { int t = 0; int64_t first = 0, count = 0; std::vector<uint8_t> bytes; };
    std::vector<Kept> kept;                                 // the changed rows while they are set aside
    bool is_aside = false;
    std::map<int, std::set<int64_t>> touched;               // the rows that differ from the file
    std::deque<Step> done;
    size_t held = 0;
    long long next_id = 1;

    int tensor(const Value& b, bool to_change = false) const {
        const auto it = v.by_name.find(b["name"].str());
        if (it == v.by_name.end()) throw Error{404, "there is no tensor \"" + b["name"].str() + "\" in this model"};
        if (to_change && !v.list[it->second].why.empty()) throw Error{409, v.list[it->second].name + " cannot be changed: " + v.list[it->second].why};
        return it->second;
    }
    std::pair<int64_t, int64_t> range(const Value& b, int t) const {
        const int64_t rows = v.list[t].rows, a = b["first"].integer(0), n = b["count"].is_num() ? b["count"].integer() : rows - a;
        if (a < 0 || n < 1 || a > rows - n) throw Error{400, v.list[t].name + " has the rows 0 to " + std::to_string(rows - 1)};
        return {a, n};
    }
    // the rows a change is about
    std::pair<int64_t, int64_t> span(const std::string& what, const Value& b, int t) const {
        if (what != "write" || !b["cells"].is_arr()) return range(b, t);
        const Info& i = v.list[(size_t) t];
        int64_t a = i.rows, e = 0;
        for (const Value& x : b["cells"].a) {
            if (!x.is_arr() || x.a.size() != 3 || !x.a[2].is_num() || !std::isfinite(x.a[2].num())) throw Error{400, "a cell is [row, column, number]"};
            const int64_t r = x.a[0].integer(-1), c = x.a[1].integer(-1);
            if (r < 0 || r >= i.rows || c < 0 || c >= i.cols) throw Error{400, i.name + " has the rows 0 to " + std::to_string(i.rows - 1) + " and the columns 0 to " + std::to_string(i.cols - 1)};
            a = std::min(a, r); e = std::max(e, r + 1);
        }
        if (a >= e) throw Error{400, "there is no cell to write"};
        return {a, e - a};
    }
    std::vector<uint8_t> bytes(const Value& text, const char* what) const {
        std::vector<uint8_t> raw;
        if (!text.is_str() || !unpack(text.str(), raw)) throw Error{400, std::string(what) + " is not base64"};
        return raw;
    }
    static std::vector<Condition> conditions(const Value& b) {
        std::vector<Condition> w;
        for (auto& x : b["where"].a) w.push_back(Condition::read(x));
        return w;
    }
    template <class F> void each_piece(int t, int64_t r0, int64_t rn, F f) {
        const size_t rb = v.row_bytes(t), cols = (size_t) v.list[t].cols;
        const int64_t step = std::max<int64_t>(1, (int64_t) (kPiece / rb));
        std::vector<uint8_t> raw, was;
        std::vector<float> now, file;
        for (int64_t a = r0; a < r0 + rn; a += step) {
            const int64_t n = std::min(step, r0 + rn - a);
            raw.resize((size_t) n * rb); was.resize((size_t) n * rb); now.resize((size_t) n * cols); file.resize((size_t) n * cols);
            v.get(t, a, n, raw.data());
            v.file(t, a, n, was.data());
            in_threads(n, [&](int64_t p, int64_t q) {
                v.decode(t, raw.data() + p * rb, q - p, now.data() + p * cols);
                v.decode(t, was.data() + p * rb, q - p, file.data() + p * cols);
            });
            f(a, n, now.data(), file.data());
        }
    }

    void remember(long long id, int t, int64_t r0, int64_t n, const std::string& what) {
        if (!keeps) return;
        const size_t rb = v.row_bytes(t);
        Step s{id, t, r0, n, what, true, {}};
        const auto it = touched.find(t);
        if (it != touched.end()) { const auto f = it->second.lower_bound(r0); s.from_file = f == it->second.end() || *f >= r0 + n; }
        if (!s.from_file) { s.before.resize((size_t) n * rb); v.get(t, r0, n, s.before.data()); held += s.before.size(); }
        done.push_back(std::move(s));
        while (held > kMostHeld && done.front().id != id) {   // whole changes only
            const long long old = done.front().id;
            while (done.front().id == old) { held -= done.front().before.size(); done.pop_front(); }
        }
    }
    // the rows into the model, read back, and the rows beside them looked at; what went wrong is put back
    void store(int t, int64_t r0, int64_t n, const uint8_t* want) {
        const size_t rb = v.row_bytes(t);
        const int64_t a = std::max<int64_t>(0, r0 - 1), e = std::min(v.list[t].rows, r0 + n + 1);
        std::vector<uint8_t> before((size_t) (e - a) * rb), after(before.size());
        v.get(t, a, e - a, before.data());
        v.put(t, r0, n, want);
        v.get(t, a, e - a, after.data());
        const size_t at = (size_t) (r0 - a) * rb, len = (size_t) n * rb;
        std::vector<uint8_t> due = before;
        std::memcpy(due.data() + at, want, len);
        if (due != after) {
            v.put(t, a, e - a, before.data());
            throw Error{500, "the card did not take the change of " + v.list[t].name + " as it was sent; the rows were put back"};
        }
        std::vector<uint8_t> file(len);
        v.file(t, r0, n, file.data());
        std::set<int64_t>& mine = touched[t];
        for (int64_t r = 0; r < n; ++r)
            if (std::memcmp(file.data() + r * rb, want + r * rb, rb) == 0) mine.erase(r0 + r); else mine.insert(mine.end(), r0 + r);
        if (mine.empty()) touched.erase(t);
    }
    // f(row, as it is, as in the file, as it becomes) for every row, and what came of it (times: every number of the rows
    // times this, 0 or more; else -1)
    // times: the rows only become so many times as large.  along: what matters is each matrix's sum along this direction
    // (one number for each of its rows).  A direction is spread so thinly over the rows that numbers of few bits would
    // round nearly all of the change away; so what the rounding of a row leaves over is owed to the rows after it.
    template <class F> Value apply(int t, int64_t r0, int64_t n, const std::string& what, F f, double times = -1, const std::vector<float>* along = nullptr) {
        if (is_aside) throw Error{409, "the changes are set aside: bring them back first"};
        const size_t rb = v.row_bytes(t), cols = (size_t) v.list[t].cols;
        const int64_t step = std::max<int64_t>(1, (int64_t) (kPiece / rb));
        const long long id = next_id++;
        double gap = 0, moved = 0, size = 0;
        long long changed = 0, not_kept = 0;
        struct Example { int64_t row; size_t col; float was, asked, stored; };
        std::vector<Example> examples;                       // the first numbers that were to change
        double usual = 0;   // four times the square of the direction's usual number
        if (along) for (float x : *along) usual += 4.0 * x * x / (double) along->size();
        for (int64_t a = r0; a < r0 + n; a += step) {
            const int64_t k = std::min(step, r0 + n - a);
            std::vector<uint8_t> raw((size_t) k * rb), was((size_t) k * rb), want((size_t) k * rb);
            v.get(t, a, k, raw.data());
            v.file(t, a, k, was.data());
            std::atomic<bool> bad{false};
            std::mutex mu;
            in_threads(k, [&](int64_t p, int64_t q) {
                std::vector<float> now(cols), file(cols), then(cols), got(cols), asked(cols);
                std::vector<double> owed(along ? cols : 0, 0.0);
                double g = 0, m = 0, s = 0;
                long long c1 = 0, lost = 0;
                std::vector<Example> seen;
                for (int64_t r = p; r < q; ++r) {
                    v.decode(t, raw.data() + r * rb, 1, now.data());
                    v.decode(t, was.data() + r * rb, 1, file.data());
                    then = now;
                    f(a + r, now.data(), file.data(), then.data());
                    asked = then;
                    const size_t nth = along ? (size_t) (a + r - r0) % along->size() : 0;
                    const double d = along ? (*along)[nth] : 0;
                    if (along && nth == 0) std::fill(owed.begin(), owed.end(), 0.0);   // the next matrix owes nothing
                    if (d != 0) for (size_t c = 0; c < cols; ++c) then[c] = (float) (then[c] - owed[c] * d / std::max(d * d, usual));
                    if (std::memcmp(then.data(), now.data(), cols * 4) == 0) { std::memcpy(want.data() + r * rb, raw.data() + r * rb, rb); }   // (untouched rows keep their very bytes)
                    else {
                        for (float x : then) if (!std::isfinite(x)) bad = true;
                        if (!bad && times >= 0 && v.scaled(t, raw.data() + r * rb, 1, times, want.data() + r * rb)) {}
                        else if (bad || !v.encode(t, then.data(), 1, want.data() + r * rb)) { bad = true; return; }
                        const auto one = v.block(t);   // blocks without a change keep their very bytes too
                        if (times < 0) for (size_t c = 0, at = 0; c < cols; c += one.first, at += one.second)
                            if (std::memcmp(&then[c], &now[c], (size_t) one.first * 4) == 0) std::memcpy(want.data() + r * rb + at, raw.data() + r * rb + at, one.second);
                    }
                    v.decode(t, want.data() + r * rb, 1, got.data());
                    for (size_t c = 0; c < cols; ++c) {
                        g = std::max(g, (double) std::fabs(got[c] - asked[c]));
                        if (along) owed[c] += d * ((double) got[c] - asked[c]);
                        m += ((double) got[c] - now[c]) * ((double) got[c] - now[c]);
                        s += (double) now[c] * now[c];
                        c1 += got[c] != now[c];
                        lost += asked[c] != now[c] && got[c] == now[c];
                        if (seen.size() < kExamples && asked[c] != now[c]) seen.push_back({a + r, c, now[c], asked[c], got[c]});
                    }
                }
                std::lock_guard<std::mutex> lk(mu);
                gap = std::max(gap, g); moved += m; size += s; changed += c1; not_kept += lost;
                examples.insert(examples.end(), seen.begin(), seen.end());
            });
            std::sort(examples.begin(), examples.end(), [](const Example& x, const Example& y) { return std::tie(x.row, x.col) < std::tie(y.row, y.col); });
            if (examples.size() > kExamples) examples.resize(kExamples);
            if (bad) {
                if (!done.empty() && done.back().id == id) undo();
                throw Error{400, "the change gives numbers that " + v.list[t].stored + " cannot hold; nothing was changed"};
            }
            if (want == raw) continue;
            remember(id, t, a, k, what);
            store(t, a, k, want.data());
        }
        Value o = Value::object();
        o.set("id", !done.empty() && done.back().id == id ? id : 0LL);           // 0: nothing had to change
        o.set("changes", changes());
        o.set("numbers_changed", changed);
        o.set("numbers_too_small_to_store", not_kept);
        o.set("largest_gap", gap);                                        // between what was asked for and what is stored
        Value some = Value::array();
        for (const Example& x : examples) {
            Value e = Value::object();
            e.set("row", (long long) x.row); e.set("col", (long long) x.col);
            e.set("was", (double) x.was); e.set("asked", (double) x.asked); e.set("stored", (double) x.stored);
            some.push(e);
        }
        o.set("examples", some);
        o.set("relative_change", size > 0 ? std::sqrt(moved / size) : 0.0);
        o.set("changed_rows", rows_changed());
        return o;
    }
};

}  // namespace strata::live
