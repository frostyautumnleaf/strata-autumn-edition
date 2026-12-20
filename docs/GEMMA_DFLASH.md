# DFlash2 drafting for Muse-Glimmer (`strata-gemma --dflash`)

A DFlash drafter guesses a whole block of tokens in one pass; the model then checks the block in one pass (as the Gemma MTP loop does for 3 tokens, see
`GEMMA_ENGINE.md`). `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` is a DFlash2 drafter (`general.architecture = dflash`): 5 layers, 6656 wide, ffn 19968, 32/8 heads of 128,
block of 16, sliding window 2048, non-causal attention, rope NEOX base 500000, conv kernel 2 / group 16, selector rank 256 / top-16, 2.96 GB at Q8_0.
The code is `engine/src/gemma/gemma_dflash.{hpp,cu}`; the reference is llama.cpp's `src/models/dflash.cpp`, `dflash2.cpp` and `common/speculative.cpp` (read only).

## What one round does

1. **Context.** The drafter reads the target's hidden state: the residual stream that ENTERS target layers `dflash.target_layers` (2, 14, 26, 38, 50) for every position the target has
   run. `Engine::set_taps/capture_taps/tap_rows` copy those rows to pinned host buffers during a forward pass. `DFlash::inject` turns them into the drafter's cache:
   `fc` (33280 -> 6656, cut into one 6656 x 6656 matrix per tap so each stays under the tensor-core size limit) summed over the taps, `enc.output_norm` (rms), then per layer
   K = Wk h (rms-normed per head with `attn_k_norm`, rope) and V = Wv h, stored as half in a ring of `window + 2 * block + 64` positions per layer.
   During a prompt only the last `window + 2 * block + 64` positions are captured and injected (older ones are outside every window); a request that reuses a prefix rolls the
   drafter's context back to the reused length first (`DFlash::rollback`).
2. **Block.** Input rows: the last token (the *anchor*, position n = the next free position) and 15 copies of the mask token (`tokenizer.ggml.mask_token_id`, 201818), taken from
   the TARGET's `token_embd` (raw rows: the drafter was made for the plain table, not Muse's rms-normed input; `DFLASH_EMBED_NORM=1` tries the normed one). Each of the 5 layers:
   `attn_norm`, conv projection (-> 2 x 2 x 416 coefficients per row), **conv** (below), q/k/v, q/k norm + rope at positions n..n+15, attention, `attn_output`, conv (side 1),
   residual add; `ffn_norm`, conv projection, conv, gate/up, silu(gate) * up, down, conv (side 1), residual add. No post-norms, no output scale. Then `output_norm`.
3. **Conv** (`k_dfl_conv`): a depthwise causal convolution over the 16 rows of the block with weights that depend on the row:
   `out[t][c] = sum over tap < 2 of (coef[t][side][tap][c / 16] + base[side][tap][c]) * in[t - tap][c]` (rows before the block read as zero). `side` 0 wraps the input of
   attention / ffn, side 1 their output. The coefficients come from the conv projection of the (norm-ed) input, `base` is `*_conv_base` [side][tap][6656].
4. **Attention** (`k_dfl_attn`): every one of the 16 query rows sees the context cache positions `[max(lo, pos - 2047), n)` and ALL 16 rows of the block (no causal mask). The block's own
   K/V are recomputed every round and kept apart from the context ring.
5. **Lattice.** Rows 1..15 go through the TARGET's output matrix (`output.weight`, copied to the drafter's card): logits, no scale or softcap (the drafter's GGUF has none of those
   keys, as llama.cpp reads it; `DFLASH_LOGIT_SCALE=1` applies the target's). The 16 best candidates per row (`k_dfl_topk`), `gate = selector_hidden . h`, and for every row
   r, predecessor p (the anchor for r = 0, else a candidate of row r - 1) and successor k: `score = <selector_successor[cand k], selector_predecessor[p] * gate> + logit k`
   (`k_dfl_select`). The host walks it greedily: the best successor given the previous pick, position by position; the confidence is `1 / sum exp(score - best)`, the walk stops below
   `--dflash-min-p`.
6. **Check.** `run_serve` feeds `[last token, drafts...]` through the model (all logits), draws every token from the model's own distribution exactly as without drafting, and a guess
   only decides whether the next row is already computed (so sampling is unchanged). The inputs that were right (last token and the accepted guesses) have their tap rows injected
   as new context. STAT reports `mtp_drafted= mtp_accepted= dflash_rounds= dflash_draft_ms=`.

## Flags

`--dflash FILE` the drafter, `--dflash-gpu N` its card (default: the last one in `--gpu`; with 3 cards give it the one that holds the picture tower),
`--dflash-draft N` (<= 15, default 15), `--dflash-min-p P` (default 0), `--dflash-selftest N` (N random context rows through the drafter, no target pass; `DFLASH_DUMP=DIR` keeps its
tensors, `DFLASH_TEST_REPS=R` times R rounds). A request's `mtp=0` also turns the drafter off. Env: `DFLASH_PROF=1` (time per kind of work), `DFLASH_DUMP`, `DFLASH_EMBED_NORM`,
`DFLASH_LOGIT_SCALE`. Memory on its card: 2.96 GB drafter + the target's head (0.76 GB at Q4_K) + 0.11 GB selector tables + about 0.3 GB scratch and rings.

## Checked

* `--dflash-selftest` against a numpy copy of the graph written from llama.cpp's source (`tools/gemma_dflash_ref.py`; it dequantizes both GGUFs):
  `fc` + norm 1.000000 cosine; given the engine's own tensors layer 0's output matches to 3e-8 (every op: conv layout, rope, attention, ffn); the candidate sets, the
  lattice (cos 1.000000, max diff 0.07 on a range of -6..45) and the walk are identical. With random features the layer outputs drift from the fp32 reference (cos 0.9999 after
  layer 0, 0.93 after layer 4) from the int8 activation quantization of every mat-vec (0.2 to 0.8 % each), as in llama.cpp's own quantized products.
* Real Muse (Q4_K_XL on two 3060s, drafter on the third, temperature 0, 300 tokens, 2026-12-20): see "Measured".

## Speed (the multi-column mat-vec)

The one-row-per-warp quantized mat-vec re-read every column's activations for every weight row (17 bytes of activations per byte of weight at 16 columns) and ran at 13.5 ms for the
Q4_K head on a 5070 Ti at 16 columns. `k_mmvq_mr` (5 to 16 columns) serves 4 rows per warp: 4.3 ms; Q8_0 ffn matrices 1.9x faster. It evaluates the same expressions in the same
order, so results are bit for bit the same as the old kernels (checked on real Q4_K and Q8_0 tensors, on synthetic Q4_0/Q5_K/Q6_K/Q8_0/Q4_K weights at 3 shapes x 5 column counts,
and on a 12-row pass through the 4-layer Muse slice: every layer's trace equal; the programs are in `engine/src/gemma/checks/`). `GEMMA_MMVQ_OLD=1` brings the old kernels back. It also speeds up the model's own checking pass
(1..16 rows) and the tail chunks of a prompt. A drafter round: 86 -> 41.5 ms on a 3060, 23.5 -> 11.2 ms on a 5070 Ti.

## Measured (remote 3060s, real Muse)

Plain decode is 9.7 tokens/s (about 102 ms a token). A round (drafter 42 ms + the model's pass over 1 + n rows) takes about 270 ms for 4 rows and 465 ms for 16, so drafting
pays only above about 1.5 guesses taken per round (short drafts) to 4.5 tokens per round (16 rows).

| prompt | fixed 15 guesses | adaptive (default) |
|---|---|---|
| code (prime function + tests) | 8.1 tokens per round, 17.4 tok/s | 7.0 per round, 17.9 tok/s (1.8x) |
| math, step by step | 5.4 per round, 11.0 tok/s | 4.3 per round, 14.7 tok/s (1.5x) |
| prose (sky is blue) | 2.8 per round, 6.0 tok/s | 11.2 tok/s (1.15x) |
| story | 2.1 per round, 4.6 tok/s | 10.1 tok/s (1.04x) |

The drafter's semantics were right the first time (no `DFLASH_EMBED_NORM` / `DFLASH_LOGIT_SCALE` needed). The serve loop therefore keeps a running mean of the guesses taken per round, asks
for about 1.5x that many next, and where it falls under 1.5 runs 8 plain steps before trying again (`DFLASH_FIXED=1` turns this off). A fixed draft of 3 gave 8.8 tok/s on prose and 13.2
on code, a confidence cutoff (`--dflash-min-p 0.35`) 8.7 and 17.5. Each request prints `[dflash] rounds, guesses, taken, ms` on stderr.
Not checked: that the text equals plain decode's text token for token at temperature 0 (the 16-row pass sums in a different order than the 1-row pass, so small differences can occur).

## Status / not done

* The multi-column kernel is still at about a quarter of memory bandwidth at 16 columns; a tensor-core int8 kernel would raise the verify pass and the head again.
* Autumn Air wiring (`prepare_gemma`: pass `--dflash` and `--dflash-gpu` when a `dflash-*.gguf` sits beside the model) and `--dflash` in `terminal/serve` are not done.
* Only the plain DFlash2 selector variant is read; DFlash1 / DSpark / LiliCorr drafters are refused with a message.
