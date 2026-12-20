"""numpy reference of the DFlash2 drafter (llama.cpp src/models/dflash.cpp + dflash2.cpp), compared with the dumps of `strata-gemma --dflash-selftest`:

    DFLASH_DUMP=DIR strata-gemma --model TARGET.gguf --dflash DRAFTER.gguf --dflash-selftest N      (DFLASH_TEST_ID=ID picks the anchor token, default 1000)
    GGUF_PY=/path/to/llama.cpp/gguf-py python3 -I gemma_dflash_ref.py DRAFTER.gguf TARGET.gguf DIR N ID

It needs numpy and llama.cpp's gguf-py (read only: only its dequantizers are used) and about 6 GB of RAM; the head's logits are computed in slices.  Prints, per stage, how close
the engine's tensors are to a float32 evaluation (the engine quantizes the activations of every mat-vec to int8 like llama.cpp does, so layer outputs drift on random input)."""
import sys, struct, os
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, os.environ.get("GGUF_PY", "gguf-py"))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as QT

def parse(path):
    f = open(path, 'rb')
    def rd(fmt):
        n = struct.calcsize(fmt); return struct.unpack(fmt, f.read(n))
    def rstr():
        (n,) = rd('<Q'); return f.read(n).decode('utf8', 'replace')
    def rval(t):
        if t == 8: return rstr()
        if t == 9:
            (et,) = rd('<I'); (n,) = rd('<Q'); return [rval(et) for _ in range(n)]
        m = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
        return rd(m[t])[0]
    f.read(4); rd('<I'); nt, = rd('<Q'); nkv, = rd('<Q')
    kv = {}
    for _ in range(nkv):
        k = rstr(); t, = rd('<I'); v = rval(t)
        if not isinstance(v, list) or len(v) < 64: kv[k] = v
    ts = {}
    for _ in range(nt):
        n = rstr(); nd, = rd('<I'); dims = rd('<' + 'Q' * nd); ty, = rd('<I'); off, = rd('<Q')
        ts[n] = (list(dims), ty, off)
    pos = f.tell(); ds = (pos + 31) // 32 * 32
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    return kv, ts, ds, mm

def bytes_of(ty, K):
    return {0: K * 4, 1: K * 2, 8: K // 32 * 34, 12: K // 256 * 144, 14: K // 256 * 210}[ty]

def load(info, name, rows=None):
    kv, ts, ds, mm = info
    dims, ty, off = ts[name]
    K = dims[0]; N = int(np.prod(dims[1:])) if len(dims) > 1 else 1
    rb = bytes_of(ty, K)
    r0, r1 = (0, N) if rows is None else rows
    raw = np.array(mm[ds + off + r0 * rb: ds + off + r1 * rb])
    n = r1 - r0
    if ty == 0: return raw.view(np.float32).reshape(n, K) if len(dims) > 1 else raw.view(np.float32)
    if ty == 8:
        r = raw.reshape(n, K // 32, 34)
        d = r[:, :, :2].copy().view(np.float16).astype(np.float32)
        q = r[:, :, 2:].view(np.int8).astype(np.float32)
        return (d * q).reshape(n, K)
    return dequantize(raw.reshape(n, rb), QT(ty)).astype(np.float32).reshape(n, K)

def rms(x, w=None, eps=1e-5):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y * w if w is not None else y

def rope(x, pos, base=500000.0):   # x [n, heads, hd], NEOX
    hd = x.shape[-1]; half = hd // 2
    fr = base ** (-2.0 * np.arange(half) / hd)
    th = pos[:, None] * fr[None, :]
    c, s = np.cos(th)[:, None, :], np.sin(th)[:, None, :]
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1)

def conv(x, dyn, base, side, ksz=2, gs=16):
    n, E = x.shape; G = E // gs
    d = dyn.reshape(n, 2, ksz, G)[:, side]                   # [n, tap, G]
    b = base.reshape(2, ksz, E)[side]                         # [tap, E]
    out = np.zeros_like(x)
    for tap in range(ksz):
        w = np.repeat(d[:, tap, :], gs, axis=1) + b[tap][None, :]
        sh = np.zeros_like(x)
        if tap == 0: sh = x
        else: sh[tap:] = x[:-tap]
        out += w * sh
    return out

def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def main():
    dpath, tpath, dd, N, ID = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    D = parse(dpath); T = parse(tpath)
    kv = D[0]
    E = kv['dflash.embedding_length']; nl = kv['dflash.block_count']; H = kv['dflash.attention.head_count']; KVH = kv['dflash.attention.head_count_kv']
    hd = kv['dflash.attention.key_length']; blk = kv['dflash.block_size']; rank = kv['dflash.selector_rank']; topk = kv['dflash.selector_top_k']
    taps = kv['dflash.target_layers']; mask_id = kv['tokenizer.ggml.mask_token_id']
    feats = np.fromfile(dd + '/feats.bin', dtype=np.float32).reshape(len(taps), N, E)
    fc = load(D, 'fc.weight')                                # [E, taps*E]
    acc = sum(feats[k] @ fc[:, k * E:(k + 1) * E].T for k in range(len(taps)))
    h = rms(acc, load(D, 'enc.output_norm.weight'))
    got = np.fromfile(dd + '/inject_h', dtype=np.float32).reshape(-1, E)
    print('inject_h   cos %.6f  maxabs diff %.4g (ref max %.3g)' % (cos(h[:len(got)], got), np.abs(h[:len(got)] - got).max(), np.abs(h).max()))
    pos_ctx = np.arange(N, dtype=np.float64)
    ctxK, ctxV = [], []
    W = {}
    for il in range(nl):
        b = 'blk.%d.' % il
        W[il] = {k: load(D, b + k + '.weight') for k in ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down', 'attn_conv_proj', 'ffn_conv_proj']}
        for k in ['attn_norm', 'attn_q_norm', 'attn_k_norm', 'ffn_norm']: W[il][k] = load(D, b + k + '.weight').ravel()
        W[il]['abase'] = load(D, b + 'attn_conv_base').ravel(); W[il]['fbase'] = load(D, b + 'ffn_conv_base').ravel()
        K = (h @ W[il]['attn_k'].T).reshape(N, KVH, hd)
        K = rope(rms(K, W[il]['attn_k_norm']), pos_ctx)
        V = (h @ W[il]['attn_v'].T).reshape(N, KVH, hd)
        ctxK.append(K); ctxV.append(V)
    emb_id = load(T, 'token_embd.weight', (ID, ID + 1)); emb_mask = load(T, 'token_embd.weight', (mask_id, mask_id + 1))
    x = np.concatenate([emb_id, np.repeat(emb_mask, blk - 1, 0)], 0)
    pos0 = N; pos_blk = pos0 + np.arange(blk, dtype=np.float64)
    for il in range(nl):
        w = W[il]
        xn = rms(x, w['attn_norm'])
        dyn = xn @ w['attn_conv_proj'].T
        cin = conv(xn, dyn, w['abase'], 0)
        q = (cin @ w['attn_q'].T).reshape(blk, H, hd); k = (cin @ w['attn_k'].T).reshape(blk, KVH, hd); v = (cin @ w['attn_v'].T).reshape(blk, KVH, hd)
        q = rope(rms(q, w['attn_q_norm']), pos_blk); k = rope(rms(k, w['attn_k_norm']), pos_blk)
        K = np.concatenate([ctxK[il], k], 0); V = np.concatenate([ctxV[il], v], 0)       # [N+blk, KVH, hd]
        att = np.zeros((blk, H, hd), np.float32)
        for hh in range(H):
            kh = hh // (H // KVH)
            s = (q[:, hh, :] @ K[:, kh, :].T) / np.sqrt(hd)
            s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True)
            att[:, hh, :] = s @ V[:, kh, :]
        o = att.reshape(blk, H * hd) @ w['attn_output'].T
        x = x + conv(o, dyn, w['abase'], 1)
        xn = rms(x, w['ffn_norm'])
        dyn2 = xn @ w['ffn_conv_proj'].T
        cin = conv(xn, dyn2, w['fbase'], 0)
        g = cin @ w['ffn_gate'].T; u = cin @ w['ffn_up'].T
        a = g / (1 + np.exp(-g)) * u
        d = a @ w['ffn_down'].T
        x = x + conv(d, dyn2, w['fbase'], 1)
        got = np.fromfile(dd + '/x_l%d' % il, dtype=np.float32).reshape(blk, E)
        print('layer %d    cos %.6f  rel err %.3g' % (il, cos(x, got), np.linalg.norm(x - got) / np.linalg.norm(x)))
    hn = rms(x, load(D, 'output_norm.weight').ravel())
    got = np.fromfile(dd + '/hn', dtype=np.float32).reshape(blk, E)
    print('hn         cos %.6f' % cos(hn, got))
    # head: logits of rows 1.. through the target's output matrix, top-16
    hrows = got[1:]                                           # use the engine's own hn so that this checks the tail only
    nv = T[1]['output.weight'][0][1]
    lg = np.zeros((blk - 1, nv), np.float32)
    for r0 in range(0, nv, 8192):
        r1 = min(nv, r0 + 8192)
        lg[:, r0:r1] = (load(T, 'output.weight', (r0, r1)) @ hrows.T).T
    cand = np.argsort(-lg, axis=1)[:, :topk]
    cval = np.take_along_axis(lg, cand, 1)
    gc = np.fromfile(dd + '/cand', dtype=np.int32).reshape(blk - 1, topk)
    gv = np.fromfile(dd + '/cval', dtype=np.float32).reshape(blk - 1, topk)
    same = [len(set(cand[r]) & set(gc[r])) for r in range(blk - 1)]
    print('top-16 overlap per row:', same)
    print('cval max abs diff', np.abs(cval - gv).max())
    gate = hrows @ load(D, 'selector_hidden.weight').T       # [15, rank]
    prev_t = D[1]['selector_predecessor.weight'];
    lat = np.zeros((blk - 1, topk, topk), np.float32)
    for r in range(blk - 1):
        pids = [ID] * topk if r == 0 else list(gc[r - 1])
        for pj in range(topk):
            pr = load(D, 'selector_predecessor.weight', (pids[pj], pids[pj] + 1))[0]
            for k in range(topk):
                nx = load(D, 'selector_successor.weight', (gc[r][k], gc[r][k] + 1))[0]
                lat[r, pj, k] = nx @ (pr * gate[r]) + gv[r, k]
    gl = np.fromfile(dd + '/lat', dtype=np.float32).reshape(blk - 1, topk, topk)
    print('lattice    cos %.6f  maxabs diff %.4g (ref range %.3g..%.3g)' % (cos(lat, gl), np.abs(lat - gl).max(), lat.min(), lat.max()))
    pred = 0; ref = []
    for r in range(blk - 1):
        k = int(np.argmax(lat[r, pred])); ref.append(int(gc[r][k])); pred = k
    pred = 0; mine = []
    for r in range(blk - 1):
        k = int(np.argmax(gl[r, pred])); mine.append(int(gc[r][k])); pred = k
    print('walk (numpy lattice):', ref)
    print('walk (engine lattice):', mine)

main()
