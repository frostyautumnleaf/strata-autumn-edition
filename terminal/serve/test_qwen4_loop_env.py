"""STRATA_QWEN4_LOOP: Loop for a run config that has no `qwen4_loop` key (a program that writes the config itself, Autumn Natter, starts the server with the variable set).

    python -m unittest serve.test_qwen4_loop_env
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402


class LoopFromEnvironment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.loop = self.dir / F.LOOP_FILE
        self.loop.write_bytes(b"x")
        self.cfg = {"arch": F.ARCH, "args": ["--native", str(self.dir / "Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf")]}

    def tearDown(self):
        self.tmp.cleanup()

    def key(self, cfg, env):
        return K.with_env_loop(cfg, env, announce=False).get(F.LOOP_CONFIG_KEY)

    def test_a_file_named_is_used(self):
        self.assertEqual(self.key(self.cfg, {K.LOOP_ENV: str(self.loop)}), str(self.loop))

    def test_on_looks_beside_the_model(self):
        self.assertEqual(self.key(self.cfg, {K.LOOP_ENV: "on"}), str(self.loop))

    def test_on_looks_in_the_data_folder(self):
        other = tempfile.TemporaryDirectory()
        try:
            (Path(other.name) / F.LOOP_FILE).write_bytes(b"x")
            cfg = {"arch": F.ARCH, "args": ["--native", "/nowhere/m.gguf"]}
            self.assertEqual(self.key(cfg, {K.LOOP_ENV: "1", "STRATA_DATA_DIR": other.name}), str(Path(other.name) / F.LOOP_FILE))
        finally:
            other.cleanup()

    def test_on_looks_in_the_folder_of_the_pack(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / F.LOOP_FILE).write_bytes(b"x")
            cfg = {"arch": F.ARCH, "args": ["--pack", str(Path(d) / "pack"), "--native", "/nowhere/m.gguf", "--expert-profile", str(Path(d) / "expert-profile.bin")]}
            self.assertEqual(self.key(cfg, {K.LOOP_ENV: "on"}), str(Path(d) / F.LOOP_FILE))

    def test_off_unset_and_missing_leave_loop_off(self):
        for env in ({}, {K.LOOP_ENV: ""}, {K.LOOP_ENV: "off"}, {K.LOOP_ENV: "0"}, {K.LOOP_ENV: str(self.dir / "none.safetensors")}):
            self.assertIsNone(self.key(self.cfg, env), env)

    def test_the_config_key_wins_and_other_models_are_untouched(self):
        cfg = {**self.cfg, F.LOOP_CONFIG_KEY: "/mine/loop.safetensors"}
        self.assertEqual(self.key(cfg, {K.LOOP_ENV: "on"}), "/mine/loop.safetensors")
        other = {"arch": "muse-glimmer", "args": []}
        self.assertIs(K.with_env_loop(other, {K.LOOP_ENV: "on"}, announce=False), other)


class ThinkingFromEnvironment(unittest.TestCase):
    CFG = {"arch": F.ARCH, "effort": "high", "thinking": "on"}

    def test_effort_and_budget_become_the_configs_defaults(self):
        out = K.with_env_thinking(self.CFG, {K.EFFORT_ENV: "low", K.BUDGET_ENV: "900"}, announce=False)
        self.assertEqual((out["reasoning_effort"], out["reasoning_budget_tokens"]), ("low", 900))

    def test_off_is_none_and_bad_words_are_ignored(self):
        self.assertEqual(K.with_env_thinking(self.CFG, {K.EFFORT_ENV: "off"}, announce=False)["reasoning_effort"], "none")
        out = K.with_env_thinking(self.CFG, {K.EFFORT_ENV: "bogus", K.BUDGET_ENV: "many"}, announce=False)
        self.assertNotIn("reasoning_effort", out)
        self.assertNotIn("reasoning_budget_tokens", out)

    def test_the_configs_own_keys_win_and_other_models_are_untouched(self):
        out = K.with_env_thinking({**self.CFG, "reasoning_effort": "high", "reasoning_budget_tokens": 5}, {K.EFFORT_ENV: "low", K.BUDGET_ENV: "9"}, announce=False)
        self.assertEqual((out["reasoning_effort"], out["reasoning_budget_tokens"]), ("high", 5))
        other = {"arch": "muse-glimmer"}
        self.assertIs(K.with_env_thinking(other, {K.EFFORT_ENV: "low"}, announce=False), other)


class LeanSwitch(unittest.TestCase):
    def test_lean_is_loop_plus_the_budget(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / F.LOOP_FILE).write_bytes(b"x")
            cfg = {"arch": F.ARCH, "args": ["--native", str(Path(d) / "m-00001.gguf")]}
            env = {K.LEAN_ENV: "on"}
            self.assertEqual(K.with_env_loop(cfg, env, announce=False)[F.LOOP_CONFIG_KEY], str(Path(d) / F.LOOP_FILE))
            self.assertEqual(K.with_env_thinking(cfg, env, announce=False)["reasoning_budget_tokens"], K.LEAN_BUDGET)

    def test_a_named_value_wins_over_lean(self):
        cfg = {"arch": F.ARCH, "args": [], "reasoning_budget_tokens": 7}
        self.assertEqual(K.with_env_thinking(cfg, {K.LEAN_ENV: "1", K.BUDGET_ENV: "9"}, announce=False)["reasoning_budget_tokens"], 7)
        self.assertEqual(K.with_env_thinking({"arch": F.ARCH}, {K.LEAN_ENV: "1", K.BUDGET_ENV: "9"}, announce=False)["reasoning_budget_tokens"], 9)
        self.assertNotIn("reasoning_budget_tokens", K.with_env_thinking({"arch": F.ARCH}, {K.LEAN_ENV: "off"}, announce=False))

    def test_lean_without_a_loop_file_keeps_loop_off_but_the_budget_stays(self):
        cfg = {"arch": F.ARCH, "args": ["--native", "/nowhere/m.gguf"]}
        self.assertNotIn(F.LOOP_CONFIG_KEY, K.with_env_loop(cfg, {K.LEAN_ENV: "on"}, announce=False))
        self.assertEqual(K.with_env_thinking(cfg, {K.LEAN_ENV: "on"}, announce=False)["reasoning_budget_tokens"], K.LEAN_BUDGET)


class OwnBuildByName(unittest.TestCase):
    def test_quant_word_of_the_file_name(self):
        self.assertEqual(F.own_build_of_name("Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf"), "UD-Q8_K_XL")
        self.assertEqual(F.own_build_of_name("mine-IQ3_XXS.gguf"), "UD-IQ3_XXS")
        self.assertIsNone(F.own_build_of_name("model.gguf"))


if __name__ == "__main__":
    unittest.main()


class LoopReportedInTheLog(unittest.TestCase):
    """serve/loop_check.py: the line that says whether a model that was given a Loop file really runs looped."""
    LOG = ("strata generate: loop adapter loaded (T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda cd_omega=1.000 cd_thinking=1(-2,248069)) "
           "from /l/Qwen4-35B-A3B-Loop.safetensors\n")
    ARGS = ["--native", "/m/q.gguf", "--loop-adapter", "/l/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2"]

    def test_the_engines_info_and_log_agree(self):
        from serve import loop_check as L
        out = L.report(self.ARGS, {"loop_passes": "2"}, self.LOG)
        self.assertEqual((out["state"], out["passes"]), ("on", 2))
        self.assertTrue(out["line"].startswith("Loop: ON, verified."), out["line"])
        self.assertIn("core layers 12..27 run 2 times", out["line"])

    def test_a_loop_file_the_engine_did_not_take_is_not_running(self):
        from serve import loop_check as L
        out = L.report(self.ARGS, {"arch": "qwen4"}, "READY 8192\n")
        self.assertEqual(out["state"], "off")
        self.assertTrue(out["line"].startswith("Loop: NOT RUNNING."), out["line"])
        self.assertIn("/l/Qwen4-35B-A3B-Loop.safetensors", out["line"])
        self.assertEqual(L.report(self.ARGS, {"loop_passes": "1"}, "")["state"], "off")        # a single pass is no loop

    def test_one_source_alone_is_on_but_not_verified(self):
        from serve import loop_check as L
        info_only = L.report(self.ARGS, {"loop_passes": "2"}, "")
        self.assertEqual(info_only["state"], "on")
        self.assertNotIn("verified", info_only["line"])
        log_only = L.report(self.ARGS, {}, self.LOG)
        self.assertEqual(log_only["state"], "on")
        self.assertIn("no loop_passes", log_only["line"])

    def test_another_file_than_the_named_one_is_said(self):
        from serve import loop_check as L
        out = L.report(["--loop-adapter", "/l/Other.safetensors"], {"loop_passes": "2"}, self.LOG)
        self.assertIn("WARNING: the engine loaded /l/Qwen4-35B-A3B-Loop.safetensors, not /l/Other.safetensors", out["line"])

    def test_no_loop_file_no_line(self):
        from serve import loop_check as L
        self.assertIsNone(L.report(["--native", "/m/q.gguf"], {"loop_passes": "2"}, self.LOG))
        self.assertIsNone(L.report(None, None))
