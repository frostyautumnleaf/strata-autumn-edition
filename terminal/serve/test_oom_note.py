"""A start that ended because a card ran out of memory says so in plain words, last in the error: the engine itself only writes
"native dense (STRATA_HC_Q8) alloc blk.34.hc_attn_up.weight" and exits 1 (Natter showed that line as the whole reason, with the
Muse engine of another program holding 21 GiB of the three cards).  A real process and a real pipe, like serve/test_drafting_retry.py."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.server import EngineDied, StrataEngine
from serve.server_parts import engines
from strata_control import vram_fit

# the lines the engine wrote in the failed start of the Swift Q8 (shortened: the 120 "served as Q8_0" notes between are left out)
FAILED = [
    "strata generate: short of GPU memory: CUDA1 has only 2.86 GiB free, too little to hold a share of the model beside its context",
    "strata generate: short of GPU memory: even with the drafter and the head moved off, 2 cards with 4.21 GiB of room in all cannot hold the 40 layers (23.12 GiB): the layer split runs without CUDA2",
    "native dense: blk.39.attn_k.weight is BF16 in the file: served as Q8_0 like its siblings (#4741)",
    "strata generate: native dense projections: native dense (STRATA_HC_Q8) alloc blk.34.hc_attn_up.weight",
]

FAKE = r'''
import sys
args = sys.argv[1:]
if '--oom' in args:
    for line in %r:
        sys.stderr.write(line + chr(10))
    sys.stderr.flush()
    raise SystemExit(1)
if '--other' in args:
    sys.stderr.write('strata generate: the model file is not a GGUF' + chr(10))
    sys.stderr.flush()
    raise SystemExit(1)
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
''' % (FAILED,)

SMI = ("8101, /home/aphom/autumn-air/build-gemma/strata-gemma, 8018\n8101, /home/aphom/autumn-air/build-gemma/strata-gemma, 8778\n"
       "8101, /home/aphom/autumn-air/build-gemma/strata-gemma, 4244\n9000, /usr/bin/small, 120\n")


class OutOfMemoryStart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        py = root / "native.py"
        if os.name == "nt":
            py.write_text(FAKE)
            self.script = root / "native.cmd"
            self.script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.script = py
            py.write_text("#!" + sys.executable + "\n" + FAKE)
            py.chmod(0o700)
        self.log = str(root / "engine.log")

    def died(self, flag):
        with self.assertRaises(EngineDied) as caught:
            StrataEngine(str(self.script), ["--pack", "/d/packs/g", flag], log=self.log)
        return str(caught.exception)

    def test_the_failed_alloc_line_is_a_card_out_of_memory(self):
        self.assertEqual(vram_fit.engine_stop_reason(FAILED),
                         "native dense projections: native dense (STRATA_HC_Q8) alloc blk.34.hc_attn_up.weight")
        self.assertIsNone(vram_fit.engine_stop_reason(FAILED[:3]), "the notes before it are no reason")

    def test_the_error_ends_with_plain_words_and_who_holds_the_cards(self):
        with mock.patch.object(engines, "gpu_holders_words", return_value="strata-gemma (pid 8101) 20.4 GiB"):
            text = self.died("--oom")
        lines = text.splitlines()
        self.assertIn("Not enough GPU memory", text)
        self.assertIn("the layer split runs without CUDA2", text, "what the engine counted is repeated")
        self.assertIn("Programs holding GPU memory now: strata-gemma (pid 8101) 20.4 GiB", lines[-1], "last: a tail of the log shows it")
        self.assertIn("alloc blk.34.hc_attn_up.weight", text)

    def test_without_nvidia_smi_it_still_says_what_to_do(self):
        with mock.patch.object(engines, "gpu_holders_words", return_value=""):
            text = self.died("--oom")
        self.assertIn("Not enough GPU memory", text)
        self.assertIn("Stop what else uses the GPUs", text.splitlines()[-1])

    def test_another_failure_gets_no_memory_note(self):
        text = self.died("--other")
        self.assertIn("not a GGUF", text)
        self.assertNotIn("Not enough GPU memory", text)


class WhoHoldsTheCards(unittest.TestCase):
    def run_smi(self, out=SMI, error=None):
        def fake(*args, **kw):
            if error:
                raise error
            return mock.Mock(stdout=out)
        with mock.patch.object(engines.subprocess, "run", side_effect=fake):
            return engines.gpu_holders_words()

    def test_a_program_on_three_cards_counts_once_and_a_small_one_is_left_out(self):
        self.assertEqual(self.run_smi(), "strata-gemma (pid 8101) 20.5 GiB")

    def test_biggest_first_and_at_most_four(self):
        rows = "".join(f"{100 + i}, /x/p{i}, {1000 * (i + 1)}\n" for i in range(6))
        got = self.run_smi(rows)
        self.assertEqual(got.count("(pid"), 4)
        self.assertTrue(got.startswith("p5 (pid 105)"))

    def test_nothing_without_nvidia_smi_or_on_junk(self):
        self.assertEqual(self.run_smi(error=FileNotFoundError()), "")
        self.assertEqual(self.run_smi("No devices were found\n"), "")


if __name__ == "__main__":
    unittest.main()
