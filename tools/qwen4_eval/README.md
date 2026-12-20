# qwen4_eval: thinking tokens and accuracy of a running Strata server

Programs used for `docs/QWEN4_LOOP_AND_THINKING.md`. They talk to an OpenAI-compatible endpoint (default `http://127.0.0.1:18770/v1/chat/completions`, `QWEN4_EVAL_URL`) and
record, per problem, correctness, the model's thinking tokens (`reasoning_tokens`), total tokens and seconds, with the thinking text, in `results/TAG.jsonl` (resumable).

* `fetch_data.py` downloads the public sets (HumanEval, MBPP, GSM8K, MATH-500, LiveCodeBench test6).
* `evalrun.py --tag TAG [--extra JSON] [--system TEXT|@file] [--sets he,mbpp,blender,gsm,math,lcb] [--max-tokens N]`. `--extra` is merged into the request body, for example
  `{"loop_passes":2,"reasoning_budget_tokens":2000}` or `{"reasoning_effort":"low"}`. Sets: HumanEval (every 2nd problem, 82), MBPP (every 10th of 11..510, 50), `blender`
  (33 prompts in `blender_tasks.py`), GSM8K (test 100..129), MATH-500 (300..329), `lcb` (32 problems of LiveCodeBench v6's newest file: 10 easy, 14 medium, 8 hard). Code is run against
  the sets' tests; Blender scripts run headless in `bpy` and an assertion on the resulting scene decides (`pip install "bpy>=4.5,<4.6"` in a Python 3.11 environment, then
  `BPY_PYTHON=<that python>`; bpy 5.0 removed `Action.fcurves`, which every Blender 4.x script uses).
* `compare.py BASE TAG...` pairs two runs on the problems both finished; `summ.py TAG...`; `make_report.py` prints the tables of the document; `regrade.py TAG...` grades the stored
  answers again after a checker fix.

Items go round-robin over the sets, so any prefix of a run is a balanced sample. One sample per problem at temperature 0.6: differences of a few points between runs are noise
(32 problems: one problem is 3 points).
