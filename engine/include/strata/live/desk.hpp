// include/strata/live/desk.hpp - the engine's side of `LIVE <what> <json>` (docs/LIVE_WEIGHTS.md): one line in, and one line
// `LIVE <status> <json>` out, between requests.  The server (terminal/serve/live.py) holds the key, reads and writes the
// text of words, and gives the commands their HTTP form.
#pragma once

#include "strata/live/base64.hpp"
#include "strata/live/model.hpp"
#include "strata/live/weights.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::live {

struct Engine {
    std::string arch, output;
    int64_t layers = 0, embd = 0, streams = 0, vocab = 0, experts_used = 0;
    std::string no_trace, no_direction;                                            ///< why not (empty: it can)
    std::function<void()> settle;                                                  ///< nothing of the engine's own is under way after it
    std::function<void()> forget;                                                  ///< what was computed so far is not used again
    std::function<void()> fresh;                                                   ///< the next text is read from its start
    std::function<bool(int layer, const float* v)> direction;                      ///< the vector added after a layer (null: none)
    std::function<bool(std::vector<float>& states, std::vector<int32_t>& experts, std::vector<float>& mixed)> seen;
    std::function<bool(const float* state, float* logits)> words;                  ///< what the model would say if it ended there
};

class Desk {
public:
    Desk(std::unique_ptr<Model> model, Engine engine) : m_(std::move(model)), w_(*m_, [](const std::string& text, std::vector<uint8_t>& raw) { return b64decode(text.data(), text.size(), raw); }), e_(std::move(engine)), scales_((size_t) e_.layers, 0.f) {}

    /// The answer's line, without the newline.
    std::string answer(const std::string& line) {
        try {
            const size_t sp = line.find(' ');
            Value b = Value::object();
            std::string err;
            if (sp != std::string::npos && (!js::parse(line.substr(sp + 1), b, &err) || !b.is_obj())) throw Error{400, "the body is not a JSON object: " + err};
            e_.settle();
            return "LIVE 200 " + js::dump(run(line.substr(0, sp), b));
        } catch (const Error& x) {
            Value o = Value::object();
            o.set("error", x.msg);
            return "LIVE " + std::to_string(x.status) + " " + js::dump(o);
        }
    }

private:
    std::unique_ptr<Model> m_;
    Weights w_;
    Engine e_;
    std::vector<float> scales_;
    std::map<int, std::vector<float>> added_;   ///< by layer: what is added after it, the scale in it

    template <class F> Value change(F f) {
        struct Forget { Engine& e; ~Forget() { e.forget(); } } after{e_};   // (whether it went well or not)
        return f();
    }
    Value run(const std::string& what, const Value& b) {
        Value o = Value::object();
        if (what == "about") return about();
        if (what == "tensors") { o.set("tensors", w_.tensors()); return o; }
        if (what == "changes") { o.set("history", w_.history()); o.set("changed", w_.changed()); return o; }
        if (what == "rows") { const std::string r = w_.rows(b); o.set("rows", b64encode((const uint8_t*) r.data(), r.size())); return o; }
        if (what == "look") return w_.look(b);
        if (what == "search") return w_.search(b);
        if (what == "check") return w_.check();
        if (what == "write" || what == "change" || what == "project" || what == "restore") return change([&] { return w_.step(what, b); });
        if (what == "remake") return b["only_look"].truthy() ? w_.remake(b) : change([&] { return w_.remake(b); });
        if (what == "aside") return change([&] { return aside(b); });
        if (what == "undo") return change([&] { return w_.undo(); });
        if (what == "direction") return change([&] { return direction(b); });
        if (what == "fresh") { e_.fresh(); return o; }   // (before a trace: whether a text goes on from a kept one changes the last digits)
        if (what == "seen") return seen(b);
        throw Error{404, "there is no " + what};
    }

    Value about() const {
        Value o = Value::object(), can = Value::array(), cannot = Value::object(), d = Value::array();
        o.set("version", 1);
        o.set("engine", "strata");
        o.set("arch", e_.arch);
        o.set("layers", (long long) e_.layers); o.set("width", (long long) (e_.streams * e_.embd)); o.set("direction_width", (long long) e_.embd); o.set("vocab", (long long) e_.vocab);
        o.set("output", e_.output);
        for (const char* w : {"read", "change", "search", "look", "check", "undo", "project", "aside", "remake"}) can.push(w);
        if (e_.no_trace.empty()) can.push("trace"); else cannot.set("trace", e_.no_trace);
        if (e_.no_direction.empty()) can.push("direction"); else cannot.set("direction", e_.no_direction);
        cannot.set("hold", "a step of this engine runs as one program on the card, which cannot be stopped between two layers");
        o.set("can", can); o.set("cannot", cannot);
        o.set("changed_rows", w_.rows_changed());
        o.set("changes", w_.changes());
        o.set("aside", w_.set_aside());
        for (size_t l = 0; l < scales_.size(); ++l) if (scales_[l] != 0) { Value x = Value::object(); x.set("layer", (int) l); x.set("scale", (double) scales_[l]); d.push(x); }
        o.set("directions", d);
        return o;
    }

    // {on}: the model as it was loaded, without the changes and the directions; and back
    Value aside(const Value& b) {
        if (!b["on"].is_bool()) throw Error{400, "on is true or false"};
        const bool on = b["on"].b;
        if (on != w_.set_aside()) {
            w_.aside(on);
            for (const auto& x : added_) if (!e_.direction(x.first, on ? nullptr : x.second.data())) throw Error{500, "the card did not take the direction"};
        }
        return about();
    }

    // {layer, scale, direction?}: scale x direction, added to every stream of every state after that layer from now on
    Value direction(const Value& b) {
        if (!e_.no_direction.empty()) throw Error{501, e_.no_direction};
        if (w_.set_aside()) throw Error{409, "the changes are set aside: bring them back first"};
        const double scale = b["scale"].num();
        if (!std::isfinite(scale)) throw Error{400, "the scale is not a number"};
        const bool all = b["layer"].is_null() && scale == 0;
        const long long l = b["layer"].integer(-1);
        if (!all && (l < 0 || l >= e_.layers)) throw Error{400, "the layers are 0 to " + std::to_string(e_.layers - 1)};
        std::vector<float> v;
        if (scale != 0) {
            std::vector<uint8_t> raw;
            const std::string& text = b["direction"].str();
            if (!b64decode(text.data(), text.size(), raw) || raw.size() != (size_t) e_.embd * 4) throw Error{400, "a direction is " + std::to_string(e_.embd) + " float32 numbers in base64"};
            v.resize((size_t) e_.embd);
            std::memcpy(v.data(), raw.data(), raw.size());
            for (float& x : v) { x = (float) (x * scale); if (!std::isfinite(x)) throw Error{400, "a direction has only finite numbers"}; }
        }
        for (int64_t i = 0; i < e_.layers; ++i) {
            if (!all && i != l) continue;
            if (!e_.direction((int) i, v.empty() ? nullptr : v.data())) throw Error{500, "the card did not take the direction"};
            scales_[(size_t) i] = (float) scale;
            if (v.empty()) added_.erase((int) i); else added_[(int) i] = v;
        }
        return about();
    }

    Value said(const std::vector<float>& row, int top, const std::vector<int>& follow) const {
        const int V = (int) row.size();
        std::vector<int> ix((size_t) V);
        for (int i = 0; i < V; ++i) ix[(size_t) i] = i;
        top = std::min(top, V);
        std::partial_sort(ix.begin(), ix.begin() + top, ix.end(), [&](int a, int b) { return row[(size_t) a] > row[(size_t) b]; });
        const float most = *std::max_element(row.begin(), row.end());
        double sum = 0;
        for (float x : row) sum += std::exp((double) x - most);
        const auto one = [&](int id) {
            Value o = Value::object();
            o.set("id", id); o.set("p", std::exp((double) row[(size_t) id] - most) / sum); o.set("logit", (double) row[(size_t) id]);
            return o;
        };
        Value o = Value::object(), w = Value::array(), f = Value::array();
        for (int i = 0; i < top; ++i) w.push(one(ix[(size_t) i]));
        for (int id : follow) {
            Value x = one(id);
            long long rank = 1;
            for (float y : row) rank += y > row[(size_t) id];
            x.set("rank", rank);
            f.push(x);
        }
        o.set("words", w);
        if (!follow.empty()) o.set("follow", f);
        return o;
    }

    // what the last window's first row left behind: the server has just had a text read for one word
    Value seen(const Value& b) {
        if (!e_.no_trace.empty()) throw Error{501, e_.no_trace};
        const int top = (int) std::max(1LL, std::min(50LL, b["words"].integer(5)));
        std::vector<int> follow;
        for (const Value& x : b["follow"].a) {
            follow.push_back((int) x.integer(-1));
            if (follow.back() < 0 || follow.back() >= e_.vocab) throw Error{400, "there is no such token"};
        }
        // `layers`: the ones that are asked for; all without it, none with `false` (only the answer's words then)
        std::vector<int64_t> which;
        const Value& w = b["layers"];
        if (w.is_arr()) {
            for (const Value& x : w.a) {
                which.push_back(x.integer(-1));
                if (which.back() < 0 || which.back() >= e_.layers) throw Error{400, "the layers are 0 to " + std::to_string(e_.layers - 1)};
            }
        } else if (!w.is_bool() || w.b) for (int64_t l = 0; l < e_.layers; ++l) which.push_back(l);
        std::vector<float> states, mixed, logits((size_t) e_.vocab);
        std::vector<int32_t> experts;
        if (!e_.seen(states, experts, mixed)) throw Error{500, "the card did not give the states"};
        const size_t W = (size_t) (e_.streams * e_.embd);
        const bool with = b["states"].truthy();
        Value o = Value::object(), a = Value::array();
        o.set("output", e_.output);
        if (with) o.set("last", b64encode((const uint8_t*) mixed.data(), mixed.size() * 4));
        // the last layer's words are the answer's
        if (!e_.words(states.data() + (size_t) (e_.layers - 1) * W, logits.data())) throw Error{500, "the card did not turn a state into words"};
        o.set("answer", said(logits, top, follow));
        for (const int64_t l : which) {
            const float* s = states.data() + (size_t) l * W;
            if (!e_.words(s, logits.data())) throw Error{500, "the card did not turn a state into words"};
            Value x = said(logits, top, follow);
            double size = 0;
            for (size_t i = 0; i < W; ++i) size += (double) s[i] * s[i];
            x.set("layer", (long long) l);
            x.set("size", std::sqrt(size));
            Value used = Value::array();
            for (int64_t k = 0; k < e_.experts_used; ++k) { Value one = Value::array(); one.push(experts[(size_t) (l * e_.experts_used + k)]); one.push(1); used.push(one); }
            x.set("experts", used);
            if (with) x.set("state", b64encode((const uint8_t*) s, W * 4));
            a.push(x);
        }
        o.set("layers", a);
        return o;
    }
};

}  // namespace strata::live
