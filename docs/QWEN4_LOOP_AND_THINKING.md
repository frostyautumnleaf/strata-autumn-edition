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
3. **The environment, for a program that writes the run config itself** (Autumn Natter writes the run config without a Loop key and starts `serve/server.py` with an inherited
   environment, so exporting the variable before Natter is enough): `STRATA_QWEN4_LEAN=on`, or `STRATA_QWEN4_LOOP=<file>|on`; see "Environment switches" below.

Costs of Loop on this model (3060s): VRAM about 11.2 GB on each card (the model fills them: use a context near 32K), decode about 38 tokens/s instead of 48 (the request-level
`loop_passes=1` gives the single pass back at once), one request at a time, no draft layer.

### Checking that Loop really runs

The server's line "Looped transformer loops over each word twice" only says that a Loop file was asked for. Once the engine is ready, the server writes one more line that says what the
engine did (`serve/loop_check.py`: the engine's INFO line `loop_passes` and its own `loop adapter loaded` line):

```
[strata] Loop: ON, verified. The engine loaded <file> (T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda ...): core layers 12..27 run 2 times for every word.
```

or, when a Loop file is set and the engine reports no loop (an engine older than the Loop adapter, a file it ignored):

```
[strata] Loop: NOT RUNNING. A Loop file is set (<file>) but the engine reports loop_passes=nothing and its log has no "loop adapter loaded" line, so this model answers as a normal single-pass model. ...
```

`GET /health` carries the same as `"loop": {"state": "on" | "off", "passes": 2, "file": ..., "line": ...}`, only for a start that was given a Loop file. A Loop file that is
on only by one of the two witnesses says so ("ON." without "verified"), and a different file than the one named is a WARNING in the line. Autumn Natter shows the line as the note of the start
(a NOT RUNNING line as a problem in the chat).

## Thinking controls (existing server features, now also settable from the environment)

| what | request field | config key | environment (this change) |
|---|---|---|---|
| level: off / low / high / xhigh | `reasoning_effort` | `effort`, `reasoning_effort` | `STRATA_QWEN4_EFFORT` |
| most tokens a request may think, then a wrap-up and the answer | `reasoning_budget_tokens` | `reasoning_budget_tokens` | `STRATA_QWEN4_THINK_BUDGET` |
| Loop passes for one request (1 or 2) | `loop_passes` | | |

A key the config names itself is never changed by the environment; a request's own field always wins.

## Measured results

One server (Swift Q8 on the three 3060s, context 32768, `max_tokens` 7000 for the mixed sets and 16000 for LiveCodeBench), one sample per problem at temperature 0.6, thinking
tokens as the server counts them (`reasoning_tokens`), every number from `tools/qwen4_eval` (the problems, the graders and the stored answers are reproducible; see its README).
The 32 LiveCodeBench problems are noisy: one problem is 3 points, and two samples of the same configuration differ by up to 9 points, so only differences of more than about 10
points mean anything there.

### Mixed sets (HumanEval 82, MBPP 50, Blender 33, GSM8K 30, MATH 30)

| run | items | accuracy (pts vs base) | thinking tokens (vs base) | total tokens (vs base) | seconds per item (vs base) |
|---|---|---|---|---|---|
| baseline: high effort, one pass | 225 | 90.2% (+0.0) | 464 (+0%) | 727 (+0%) | 14.1 (+0%) |
| effort off | 225 | 88.0% (-2.2) | 0 (-100%) | 276 (-62%) | 5.4 (-62%) |
| effort low | 225 | 93.3% (+3.1) | 267 (-42%) | 465 (-36%) | 9.0 (-36%) |
| Loop (2 passes) | 103 | 90.3% (+1.0) | 592 (+9%) | 857 (+5%) | 22.9 (+45%) |
| budget 2000 | 225 | 92.4% (+2.2) | 364 (-21%) | 609 (-16%) | 11.5 (-18%) |
| Loop + budget 2000 | 114 | 91.2% (+1.8) | 387 (-30%) | 637 (-23%) | 17.3 (+7%) |

### Hard coding (LiveCodeBench v6 additions: 10 easy, 14 medium, 8 hard)

| run | items | accuracy (pts vs base) | thinking tokens (vs base) | total tokens (vs base) | seconds per item (vs base) |
|---|---|---|---|---|---|
| baseline: high effort, one pass (sample 1) | 32 | 56.2% (+0.0) | 4781 (+0%) | 5436 (+0%) | 104.3 (+0%) |
| baseline (sample 2) | 32 | 65.6% (+9.4) | 5124 (+7%) | 5623 (+3%) | 108.4 (+4%) |
| effort low | 32 | 43.8% (-12.5) | 3951 (-17%) | 4424 (-19%) | 85.1 (-18%) |
| budget 2000 (sample 1) | 32 | 50.0% (-6.2) | 1033 (-78%) | 1486 (-73%) | 29.6 (-72%) |
| budget 2000 (sample 2) | 32 | 46.9% (-9.4) | 1120 (-77%) | 1604 (-70%) | 31.4 (-70%) |
| Loop + budget 2000 (sample 1) | 32 | 59.4% (+3.1) | 1203 (-75%) | 1671 (-69%) | 46.5 (-55%) |
| Loop + budget 2000 (sample 2) | 32 | 50.0% (-6.2) | 1168 (-76%) | 1608 (-70%) | 44.9 (-57%) |
| Loop + budget 2000, temperature 0.3 | 32 | 62.5% (+6.2) | 1144 (-76%) | 1868 (-66%) | 51.6 (-51%) |
| Loop + budget 1500 | 32 | 53.1% (-3.1) | 880 (-82%) | 2101 (-61%) | 57.4 (-45%) |
| Loop + budget 1000 | 32 | 34.4% (-21.9) | 610 (-87%) | 1080 (-80%) | 31.1 (-70%) |

Two samples pooled (64 problem runs each; the plus-minus is one standard error):

| hard coding, LiveCodeBench | accuracy | thinking tokens | total tokens | seconds per problem |
|---|---|---|---|---|
| baseline: high effort, one pass | 60.9% +- 6.1 | 4953 | 5529 | 106 |
| budget 2000, one pass | 48.4% +- 6.2 | 1077 (-78%) | 1545 (-72%) | 30.5 (-71%) |
| Loop + budget 2000 | 54.7% +- 6.2 | 1186 (-76%) | 1639 (-70%) | 45.7 (-57%) |

### What the numbers say

* **The shipped Loop adapter alone does not make this model think less.** On the mixed sets thinking was 9% higher and decode 45% slower (T=2: 38 against 48 tokens/s); accuracy was the
  same within noise. Swift already thinks briefly on easy tasks (median 143 tokens), so there is little to take out; the adapter was built to shorten the long thinking of the base model.
* **Where the thinking is: the tail.** 10% of the mixed-set problems hold 58% of the thinking tokens, and on LiveCodeBench the medium and hard problems think 5,600 and 9,200 tokens on
  average (easy: 92), most of it exploration that does not end in a right answer (10 of the 11 traces over 6,000 tokens were wrong). A cap on thinking therefore removes most of the
  tokens and few right answers: `reasoning_budget_tokens` 2000 took **78% of the thinking and 72% of all tokens off, and made the hard set 3.5 times faster**.
* **Loop may help under a cap, and the data cannot say more.** With the same 2000-token budget the two-pass model scored 54.7% against 48.4% for one pass (pooled 64 runs each; the
  difference is about one standard error, so it is not established: Loop's second sample, 50.0%, only equals the first one-pass sample), at 76% less thinking than the uncapped
  baseline. Against the uncapped baseline (60.9%) it is about 6 points lower and one pass with the budget about 12 points lower, both inside two standard errors. What the table supports
  is "about three quarters less thinking, 57% less time (71% with one pass), accuracy not clearly lower", and that Loop costs 50% more time than one pass under the same cap.
* **Tighter caps cost quality:** Loop with 1500 gave -82% thinking at 53%; with 1000, -87% at 34%. 2000 is where the quality starts to hold.
* **Effort `low` is the lever for ordinary tasks.** On the mixed sets it took 42% of the thinking off (Blender prompts: -78%, 1042 -> 225 tokens) and accuracy went up 3 points
  (Blender 94% -> 97%, MATH 70% -> 80%, HumanEval 91.5% -> 95.1%). It does nothing for hard problems (-17% thinking, and 12 points lower there), so it is not a default for a coding agent.
  Effort `off` loses 2 points on the mixed sets, unevenly: MBPP falls from 94% to 76%, Blender from 94% to 91%, HumanEval 1 point, while MATH rises from 70% to 90% and GSM8K is unchanged
  (14 problems fixed, 19 broken). It was not run on the hard set.
* **Budget on the mixed sets** (2000): 21% less thinking, accuracy 92.4% against 90.2%: nothing to lose where the thinking was short anyway.

### Recommendation (what `STRATA_QWEN4_LEAN=on` does)

Loop on plus `reasoning_budget_tokens` 2000, effort left at the model's default (high). For chat and short tasks a request may add `reasoning_effort: "low"`; for a hard problem a request
may raise or remove the budget (`reasoning_budget_tokens: 6000`, or 0). The request's own fields always win.

What was not shown: better accuracy than the uncapped model on hard problems. What was not tried: a training round on short traces (the engine refuses `--lora` together with
`--loop-adapter`, and a 35B LoRA step takes about a minute on these cards), an automatic choice of effort per prompt, caps that depend on the level.

## Environment switches for programs that write the run config themselves

`serve/server.py` reads these right after the run config (a key in the config always wins; a request's own fields win over both):

| variable | effect |
|---|---|
| `STRATA_QWEN4_LEAN=on` | `STRATA_QWEN4_LOOP=on` plus `STRATA_QWEN4_THINK_BUDGET=2000` |
| `STRATA_QWEN4_LOOP=<file>` or `on` | sets the config's `qwen4_loop`; `on` looks for `Qwen4-35B-A3B-Loop.safetensors` next to the model file, in a `loop` folder there, in the folder of the prepared pack (`--pack`, `--expert-profile`; Natter keeps them in `packs/<model>/`) and in `STRATA_DATA_DIR` |
| `STRATA_QWEN4_EFFORT=off\|low\|high\|xhigh` | the level of requests that name none |
| `STRATA_QWEN4_THINK_BUDGET=N` | `reasoning_budget_tokens` (0 = none) |

Tested on the three cards with a run config written the way Natter writes it (no Loop key, MTP keys, effort high) and only `STRATA_QWEN4_LEAN=on` in the environment: the server printed
"Loop from STRATA_QWEN4_LOOP", "thinking budget 2000 tokens", "The draft layer is off while Loop (2 steps) is on", the engine loaded the adapter (`T=2 core=[12,28) mode=dual_coda`) and a
request with no extra fields decoded at 37.5 tokens/s.


## Files

* `terminal/serve/loop_check.py`: the line above, called by the engine start in `serve/server.py`; `/health` carries its result (`loop`).
* `terminal/serve/qwen4_kind.py`: `with_env_loop`, `with_env_thinking` (called by `serve/server.py` right after the config is read), tests in `terminal/serve/test_qwen4_loop_env.py`.
* `terminal/strata_control/qwen4_family.py`: `own_build_of_name`.
* The evaluation programs (not part of the engine): `tools/qwen4_eval/`.
