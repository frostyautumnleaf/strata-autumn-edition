"""Checks strata-qwen3vl against a plain PyTorch Qwen3-VL on a small random model in the same file formats (int8, ConvRot, two files; Q8_0 in a split GGUF).

    python -I check_small.py --engine build-qwen3vl/strata-qwen3vl [--cards 0,0,0] [--comfy PATH_TO_COMFYUI]

Needs torch and safetensors, one NVIDIA card (the same card can be named several times: the split and its exchange run the same way). With --comfy the reference is
ComfyUI's own model class instead of the short one in this file. Exit code 0 = every check passed.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import save_file

HIDDEN, FF, KV, LAYERS, CUT, VOCAB, HEAD = 1024, 2304, 4, 5, 3, 4096, 128
THETA, EPS, MROPE = 5e6, 1e-6, (24, 20, 20)


def hadamard():
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h / 16


def make_model(folder, rot, seed=1):
    """Writes the two files and returns their paths and the float weights they stand for."""
    g = torch.Generator().manual_seed(seed)
    had = hadamard()
    note = {"format": "int8_tensorwise"}
    if rot:
        note |= {"convrot": True, "convrot_groupsize": 256}
    files, plain = [{}, {}], {}

    def mat(f, stem, rows, cols, gain):
        w = torch.randn(rows, cols, generator=g, dtype=torch.float64) * gain / math.sqrt(cols)
        r = (w.reshape(rows, -1, 256) @ had).reshape(rows, cols) if rot else w
        scale = r.abs().amax(1, keepdim=True) / 127
        q = (r / scale).round().clamp(-127, 127)
        back = q * scale.float().double()
        plain[stem + ".weight"] = ((back.reshape(rows, -1, 256) @ had).reshape(rows, cols) if rot else back).float()
        f[stem + ".weight"], f[stem + ".weight_scale"] = q.to(torch.int8), scale.float()
        f[stem + ".comfy_quant"] = torch.tensor(list(json.dumps(note).encode()), dtype=torch.uint8)

    def vec(f, name, n):
        v = (1 + 0.3 * torch.randn(n, generator=g)).to(torch.bfloat16)
        f[name], plain[name] = v, v.float()

    emb = torch.randint(-127, 128, (VOCAB, HIDDEN), generator=g, dtype=torch.int32).to(torch.int8)
    files[0]["model.embed_tokens.weight"], files[0]["model.embed_tokens.weight_scale"] = emb, torch.tensor(0.013)
    files[0]["model.embed_tokens.comfy_quant"] = torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)
    plain["model.embed_tokens.weight"] = emb.float() * 0.013
    files[0]["visual.patch_embed.proj.bias"] = torch.zeros(4)
    for i in range(LAYERS):
        f, p = files[i >= CUT], f"model.layers.{i}."
        vec(f, p + "input_layernorm.weight", HIDDEN)
        vec(f, p + "post_attention_layernorm.weight", HIDDEN)
        vec(f, p + "self_attn.q_norm.weight", HEAD)
        vec(f, p + "self_attn.k_norm.weight", HEAD)
        mat(f, p + "self_attn.q_proj", KV * 8 * HEAD, HIDDEN, 1.0)
        mat(f, p + "self_attn.k_proj", KV * HEAD, HIDDEN, 1.0)
        mat(f, p + "self_attn.v_proj", KV * HEAD, HIDDEN, 1.5)
        mat(f, p + "self_attn.o_proj", HIDDEN, KV * 8 * HEAD, 1.5)
        mat(f, p + "mlp.gate_proj", FF, HIDDEN, 1.5)
        mat(f, p + "mlp.up_proj", FF, HIDDEN, 1.5)
        mat(f, p + "mlp.down_proj", HIDDEN, FF, 1.5)
    vec(files[1], "model.norm.weight", HIDDEN)
    mat(files[1], "model.lm_head", VOCAB, HIDDEN, 4.0)
    paths = [os.path.join(folder, n) for n in ("encoder.safetensors", "tail.safetensors")]
    for f, path in zip(files, paths):
        save_file(f, path)
    return paths, plain


def make_gguf(folder, w):
    """Writes the weights as a split Q8_0 GGUF and returns its first file and the weights one card makes of it: turned, and rounded to int8 with a scale a row."""
    had = hadamard().float()
    names = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "self_attn.q_proj": "attn_q",
             "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    top = {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "model.lm_head": "output"}
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    u32 = lambda k, v: text(k) + struct.pack("<II", 4, v)
    f32 = lambda k, v: text(k) + struct.pack("<If", 6, v)
    parts, plain = [[], []], {}
    for name, t in w.items():
        stem, t = name.removesuffix(".weight"), t.float().cpu()
        layer = int(stem.split(".")[2]) if stem.startswith("model.layers.") else None
        out = top[stem] if layer is None else f"blk.{layer}." + names[stem.split(".", 3)[3]]
        if t.dim() == 2:
            b = t.reshape(-1, 32)
            d = b.abs().amax(1, keepdim=True) / 127
            q, h = (b / d.clamp_min(1e-30)).round().to(torch.int8), d.half()
            plain[name] = (q.float() * h.float()).reshape(t.shape)
            if out != "token_embd":
                turned = (plain[name].reshape(t.shape[0], -1, 256) @ had).reshape(t.shape)
                scale = turned.abs().amax(1, keepdim=True) / 127
                plain[name] = (((turned / scale).round() * scale).reshape(t.shape[0], -1, 256) @ had).reshape(t.shape)
            kind, data = 8, torch.cat((h.view(torch.uint8), q.view(torch.uint8)), 1).numpy().tobytes()
        else:
            plain[name], kind, data = t, 0, t.numpy().tobytes()
        parts[stem in ("model.norm", "model.lm_head") or (layer or 0) >= CUT].append((out + ".weight", list(t.shape)[::-1], kind, data))
    files = []
    for i, tensors in enumerate(parts):
        a = "qwen3vl."
        pairs = [u32("split.count", 2), u32("split.no", i)]
        if i == 0:
            pairs += [text("general.architecture") + struct.pack("<I", 8) + text("qwen3vl"), u32(a + "block_count", LAYERS), u32(a + "embedding_length", HIDDEN), u32(a + "feed_forward_length", FF),
                      u32(a + "attention.head_count", KV * 8), u32(a + "attention.head_count_kv", KV), f32(a + "attention.layer_norm_rms_epsilon", EPS), f32(a + "rope.freq_base", THETA),
                      text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc"), text("x.numbers") + struct.pack("<IIQ3i", 9, 5, 3, 1, 2, 3)]
        head, data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(pairs), b""
        for name, ne, kind, raw in tensors:
            head += text(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", kind, len(data))
            data += raw + b"\0" * (-len(raw) % 32)
        files.append(os.path.join(folder, f"small-{i + 1:05d}-of-00002.gguf"))
        with open(files[-1], "wb") as f:
            f.write(head + b"\0" * (-len(head) % 32) + data)
    return files[:1], plain


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def reference(w, embeds, pos, rows, features):
    """All logits of a sequence: embeds [n, hidden], pos [3, n]."""
    n = embeds.shape[0]
    inv = THETA ** (-torch.arange(0, HEAD, 2, dtype=torch.float64, device=embeds.device) / HEAD)
    f = pos.double()[:, :, None] * inv
    a = f[0].clone()
    for axis in (1, 2):
        at = slice(axis, MROPE[axis] * 3, 3)
        a[:, at] = f[axis][:, at]
    cos, sin = torch.cat((a, a), -1).cos().float(), torch.cat((a, a), -1).sin().float()

    def rope(x):
        x1, x2 = x[..., :64], x[..., 64:]
        return x * cos + torch.cat((-x2, x1), -1) * sin

    mask = torch.full((n, n), -math.inf, device=embeds.device).triu(1)
    x = embeds
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        h = rms(x, w[p + "input_layernorm.weight"])
        q = (h @ w[p + "self_attn.q_proj.weight"].T).view(n, KV * 8, HEAD).transpose(0, 1)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).view(n, KV, HEAD).transpose(0, 1)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).view(n, KV, HEAD).transpose(0, 1).repeat_interleave(8, 0)
        q, k = rope(rms(q, w[p + "self_attn.q_norm.weight"])), rope(rms(k, w[p + "self_attn.k_norm.weight"])).repeat_interleave(8, 0)
        o = ((q @ k.transpose(1, 2)) / math.sqrt(HEAD) + mask).softmax(-1) @ v
        x = x + o.transpose(0, 1).reshape(n, -1) @ w[p + "self_attn.o_proj.weight"].T
        h = rms(x, w[p + "post_attention_layernorm.weight"])
        x = x + (torch.nn.functional.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        if i < len(features):
            x[rows] += features[i]
    return rms(x, w["model.norm.weight"]) @ w["model.lm_head.weight"].T


def comfy_reference(folder, w, device):
    """The same from ComfyUI's Llama2_ class with its 32B configuration made small."""
    sys.path.insert(0, folder)
    from dataclasses import dataclass
    import comfy.ops
    from comfy.text_encoders import llama

    @dataclass
    class Small(llama.Qwen3VL_32BConfig):
        vocab_size: int = VOCAB
        hidden_size: int = HIDDEN
        intermediate_size: int = FF
        num_hidden_layers: int = LAYERS
        num_attention_heads: int = KV * 8
        num_key_value_heads: int = KV
        lm_head: bool = True
        final_norm: bool = True

    model = llama.Llama2_(Small(), device=device, dtype=torch.float32, ops=comfy.ops.manual_cast)
    missing, extra = model.load_state_dict({k[len("model."):]: v for k, v in w.items()}, strict=False)
    assert not missing and not extra, (missing, extra)

    def run(_, embeds, pos, rows, features):
        n = embeds.shape[0]
        mask = torch.zeros(1, n, dtype=torch.bool, device=device)
        mask[0, rows] = True
        out = model(None, embeds=embeds[None], position_ids=pos, deepstack_embeds=list(features) if len(features) else None, visual_pos_masks=mask if len(features) else None)[0]
        return model.lm_head(out)[0]
    return run


def request(head, *arrays):
    return ("".join(f"{k} {v}\n" for k, v in head.items()) + "end\n").encode() + b"".join(a.cpu().contiguous().numpy().tobytes() for a in arrays)


def run(engine, paths, args, data):
    cmd = [engine] + [x for p in paths for x in ("--model", p)] + args
    r = subprocess.run(cmd, input=data, capture_output=True, timeout=60)
    if r.returncode != 0:
        sys.exit(f"engine failed: {' '.join(cmd)}\n{r.stdout.decode()}\n{r.stderr.decode()}")
    return r.stdout.decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--cards", default="0,0,0")
    ap.add_argument("--comfy", default="")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_grad_enabled(False)
    bad = 0

    def check(name, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + name + ("  " + detail if detail else ""))

    with tempfile.TemporaryDirectory() as tmp:
        for rot in (True, False, "gguf"):
            paths, w = make_model(tmp, bool(rot))
            if rot == "gguf":
                paths, w = make_gguf(tmp, w)
            w = {k: v.to(dev) for k, v in w.items()}
            ref = comfy_reference(a.comfy, w, dev) if a.comfy else reference
            g = torch.Generator().manual_seed(7)
            n, force = 700, 150
            ids = torch.randint(0, VOCAB, (n + force,), generator=g, dtype=torch.int32)
            rows = torch.cat((torch.arange(40, 140), torch.arange(480, 560))).int()        # two pictures, the second over a chunk border
            emb = torch.randn(len(rows), HIDDEN, generator=g)
            feat = torch.randn(3, len(rows), HIDDEN, generator=g) * 0.5
            pos = torch.arange(n + force).repeat(3, 1).int()
            for lo, hi, wide in ((40, 140, 10), (480, 560, 8)):
                base = int(pos[0, lo - 1]) + 1
                k = torch.arange(hi - lo)
                pos[0, lo:hi], pos[1, lo:hi], pos[2, lo:hi] = base, base + k // wide, base + k % wide
                pos[:, hi:] = torch.arange(n + force - hi) + int(pos[:, lo:hi].max()) + 1
            x = w["model.embed_tokens.weight"][ids.long().to(dev)].clone()
            x[rows.long().to(dev)] = emb.to(dev)
            want = ref(w, x, pos.to(dev), rows.long().to(dev), feat.to(dev)).float().cpu()[n - 1:]
            text_want = ref(w, w["model.embed_tokens.weight"][ids.long().to(dev)].clone(), torch.arange(n + force).repeat(3, 1).to(dev), rows[:0].long().to(dev), feat[:0].to(dev)).float().cpu()[n - 1:]
            got = {}
            for cards in dict.fromkeys(("0", a.cards)):
                # several cards round their parts of a GGUF's row each with its own scale: as exact as one card's rounding, but another one
                limit, agree = (0.05, 0.9) if rot == "gguf" and cards != "0" else (0.01, 0.97)
                for window in (1, 3, 8):
                    for chunk in ((512, 64, 0) if window == 1 else (512,)):
                        out = os.path.join(tmp, "l.bin")
                        head = {"tokens": n, "max_new": 0, "positions": 1, "visual": len(rows), "deepstack": 3, "force": force}
                        run(a.engine, paths, ["--cards", cards, "--window", str(window), "--chunk", str(chunk), "--dump-logits", out], request(head, ids[:n], pos[:, :n], rows, emb, feat, ids[n:]))
                        l = torch.frombuffer(bytearray(open(out, "rb").read()), dtype=torch.float32).view(-1, VOCAB)
                        got[cards, window, chunk] = l
                        err = ((l - want).norm(dim=-1) / want.norm(dim=-1)).max().item()
                        same = (l.argmax(-1) == want.argmax(-1)).float().mean().item()
                        check(f"rot={rot} cards={cards} window={window} chunk={chunk}", err < limit and same > agree, f"largest relative error {err:.2e}, same best token {same:.1%}")
                check(f"rot={rot} cards={cards} windows of 1 and 8 give the same bits", torch.equal(got[cards, 1, 512], got[cards, 8, 512]))
                check(f"rot={rot} cards={cards} windows of 1 and 3 give the same bits", torch.equal(got[cards, 1, 512], got[cards, 3, 512]))
            out = os.path.join(tmp, "l.bin")
            run(a.engine, paths, ["--cards", a.cards, "--dump-logits", out], request({"tokens": n, "max_new": 0, "force": force}, ids))
            l = torch.frombuffer(bytearray(open(out, "rb").read()), dtype=torch.float32).view(-1, VOCAB)
            err = ((l - text_want).norm(dim=-1) / text_want.norm(dim=-1)).max().item()
            check(f"rot={rot} text only", err < limit, f"largest relative error {err:.2e}")
            loop = ids[:60].repeat(6)                  # a text that repeats, so that guesses are made
            head = {"tokens": len(loop), "max_new": 200, "sample": 1, "temperature": 0.05, "top_k": 64, "top_p": 0.95, "min_p": 0.05, "repetition_penalty": 1.02, "seed": 3, "stop": 1}
            texts = [run(a.engine, paths, ["--cards", a.cards, "--draft", d], request(head, loop)) for d in ("0", "7", "7")]
            toks = [[x for x in t.splitlines() if x.startswith("tok")] for t in texts]
            check(f"rot={rot} the same text with and without guesses", toks[0] == toks[1] == toks[2] and len(toks[0]) > 0, texts[1].splitlines()[-1])
    print("all passed" if bad == 0 else f"{bad} failed")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
