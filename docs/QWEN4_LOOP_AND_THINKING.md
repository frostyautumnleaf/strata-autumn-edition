# Qwen4-35B-A3B Swift Q8: Loop, and how much it thinks

What was done and measured on 2026-12-20 on the remote PC (3 x RTX 3060 12 GB, the Swift Q8_K_XL GGUF of Qwen4-35B-A3B, Strata's `qwen4exp` engine). Everything below is in
`strata-autumn-edition` alone: no Autumn Air setting is needed, so a program that starts Strata itself (Autumn Natter) can use it.

## Starting the Swift Q8 files with Loop

`Swift-Qwen4-35B-A3B-Q8_K_XL-0000N-of-00002.gguf` is a fine-tune of Qwen4-35B-A3B in Unsloth's Q8_K_XL layout. Three ways to run it with the Loop adapter
(`Qwen4-35B-A3B-Loop.safetensors`, 147 MB; core layers 12..27 run twice, `strata_dual_coda_loop_v1`):

1. **`strata launch --model-path <folder with the two shards> --loop on`.** `--model-path` now reads such a file set as the Unsloth build whose quant word its file name carries
   (`Q8_K_XL` -> UD-Q8_K_XL; `qwen4_family.own_build_of_name`); before, a fine-tune with another file name or size was refused as "not a model size Strata knows". Nothing is
   renamed, copied or deleted. (Checked with `--plan`; the engine download of a real launch was not run on the test PC.)
2. **A run config with the key `qwen4_loop`** = the path of the Loop file (this is what the server reads; `qwen4_mtp*` keys are dropped by the server when Loop is on, the draft layer is
   off with Loop). Tested on the three cards: `INFO ... loop_passes=2`, `loop adapter loaded (T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda)`.
3. **The environment, for a program that writes the run config itself** (Autumn Natter writes `strata-<model>.json` without a Loop key): start the server with
   `STRATA_QWEN4_LOOP=<file>` or `STRATA_QWEN4_LOOP=on` (looks for the Loop file next to the model, in a `loop` folder there, and in `STRATA_DATA_DIR`). `off` / `0` leaves it off. The
   config's own `qwen4_loop` key wins. Natter starts `serve/server.py` with an inherited environment, so exporting the variable before Natter is enough.

Costs of Loop on this model (3060s): VRAM about 11.2 GB on each card (the model fills them: use a context near 32K), decode about 38 tokens/s instead of 48 (the request-level
`loop_passes=1` gives the single pass back at once), one request at a time, no draft layer.

## Thinking controls (all existing server features, now also settable from the environment)

| what | request field | config key | environment (this change) |
|---|---|---|---|
| level: off / low / high / xhigh | `reasoning_effort` | `effort`, `reasoning_effort` | `STRATA_QWEN4_EFFORT` |
| most tokens a request may think, then a wrap-up and the answer | `reasoning_budget_tokens` | `reasoning_budget_tokens` | `STRATA_QWEN4_THINK_BUDGET` |
| Loop passes for one request (1 or 2) | `loop_passes` | | |

A key the config names itself is never changed by the environment; a request's own field always wins.

RESULTS_PLACEHOLDER

## Files

* `terminal/serve/qwen4_kind.py`: `with_env_loop`, `with_env_thinking` (called by `serve/server.py` right after the config is read), tests in `terminal/serve/test_qwen4_loop_env.py`.
* `terminal/strata_control/qwen4_family.py`: `own_build_of_name`.
* The evaluation programs (not part of the engine): `tools/qwen4_eval/`.
