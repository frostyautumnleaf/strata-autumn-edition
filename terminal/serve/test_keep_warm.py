"""serve/keep_warm.py: the pulse that keeps the engine's cards out of their idle power state (a fake driver; no card needed)."""
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import keep_warm as K  # noqa: E402


class FakeDriver:
    """What keep_warm asks of the CUDA driver, written down: which cards have a context now, how many pulses."""

    def __init__(self, places, free_mib=4000, fail_open=None):
        self.places = places                      # {CUDA handle: 'PCI place'}
        self.free = free_mib
        self.fail_open = fail_open
        self.open_now = set()
        self.opened = 0
        self.launched = []
        self.waited = 0
        self.lock = threading.Lock()

    def init(self):
        pass

    def devices(self):
        return list(self.places.items())

    def open(self, device):
        if self.fail_open:
            raise K.KeepWarmError(self.fail_open)
        with self.lock:
            self.open_now.add(device)
            self.opened += 1
        return {"device": device}

    def free_mib(self, handle):
        return self.free

    def launch(self, handle, span_ns):
        assert handle["device"] in self.open_now, "a pulse on a card without a context"
        with self.lock:
            self.launched.append((handle["device"], span_ns))

    def wait(self, handle):
        self.waited += 1

    def close(self, handle):
        with self.lock:
            self.open_now.discard(handle["device"])

    def pulses(self):
        with self.lock:
            return len(self.launched)


# two cards, nvidia-smi's numbers 0 and 1; the driver numbers them the other way round and writes the place shorter
PLACES = {0: K.pci_key("00000000:01:00.0"), 1: K.pci_key("00000000:02:00.0")}
DRIVER_PLACES = {7: "0000:02:00.0", 8: "0000:01:00.0"}


def until(test, condition, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


class Settings(unittest.TestCase):
    def test_hold_defaults_to_a_minute(self):
        self.assertEqual(K.hold_seconds({}, {}), 60.0)

    def test_the_environment_wins_over_the_config(self):
        self.assertEqual(K.hold_seconds({"keep_warm_s": 90}, {"STRATA_KEEP_WARM_S": "30"}), 30.0)
        self.assertEqual(K.hold_seconds({"keep_warm_s": 90}, {}), 90.0)

    def test_zero_and_nonsense_turn_it_off(self):
        self.assertEqual(K.hold_seconds({}, {"STRATA_KEEP_WARM_S": "0"}), 0.0)
        self.assertEqual(K.hold_seconds({}, {"STRATA_KEEP_WARM_S": "soon"}), 0.0)
        self.assertEqual(K.hold_seconds({"keep_warm_s": -5}, {}), 0.0)
        self.assertEqual(K.hold_seconds({}, {"STRATA_KEEP_WARM_S": "nan"}), 0.0)

    def test_the_share_of_each_period_is_kept_within_five_and_fifty_percent(self):
        self.assertEqual(K.percent({}), 20)
        self.assertEqual(K.percent({"STRATA_KEEP_WARM_PERCENT": "1"}), 5)
        self.assertEqual(K.percent({"STRATA_KEEP_WARM_PERCENT": "99"}), 50)
        self.assertEqual(K.percent({"STRATA_KEEP_WARM_PERCENT": "x"}), 20)

    def test_a_place_is_the_same_in_the_drivers_and_nvidia_smis_words(self):
        self.assertEqual(K.pci_key("00000000:01:00.0"), K.pci_key("0000:01:00.0"))
        self.assertNotEqual(K.pci_key("0000:01:00.0"), K.pci_key("0000:02:00.0"))
        self.assertIsNone(K.pci_key("not a place"))


class Keeper(unittest.TestCase):
    def make(self, hold=0.4, cards=(0, 1), loaded=lambda: True, driver=None, said=None):
        driver = driver or FakeDriver(DRIVER_PLACES)
        said = [] if said is None else said
        keeper = K.KeepWarm(cards, hold, 20, driver=driver, places=PLACES, loaded=loaded, say=said.append)
        self.addCleanup(keeper.stop)
        return keeper, driver, said

    def test_it_pulses_the_cards_the_engine_runs_on_and_says_so_once(self):
        keeper, driver, said = self.make()
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 6))
        self.assertEqual(driver.open_now, {7, 8})                      # both cards, found by their place on the bus
        self.assertEqual(sum("keep warm" in line for line in said), 1)
        self.assertEqual({span for _, span in driver.launched}, {2_000_000})   # 20% of a 10 ms period

    def test_only_the_named_cards_are_held(self):
        keeper, driver, _ = self.make(cards=(1,))
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 3))
        self.assertEqual(driver.open_now, {7})                         # card 1 is the driver's 7 (bus 02)

    def test_a_request_stops_the_pulse_and_gives_the_memory_back_and_its_end_starts_it_again(self):
        keeper, driver, _ = self.make(hold=30)
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 3))
        keeper.arrive()
        self.assertTrue(until(self, lambda: not driver.open_now), "the contexts must be gone while the engine works")
        count = driver.pulses()
        time.sleep(0.15)
        self.assertEqual(driver.pulses(), count, "no pulse while a request is in the server")
        keeper.leave()
        self.assertTrue(until(self, lambda: driver.pulses() > count + 2))
        self.assertEqual(driver.open_now, {7, 8})

    def test_overlapping_requests_hold_it_off_until_the_last_one_ends(self):
        keeper, driver, _ = self.make(hold=30)
        keeper.start()
        keeper.arrive()
        keeper.arrive()
        self.assertTrue(until(self, lambda: not driver.open_now))
        keeper.leave()
        time.sleep(0.2)
        self.assertFalse(driver.open_now)
        keeper.leave()
        self.assertTrue(until(self, lambda: driver.open_now == {7, 8}))

    def test_after_the_hold_the_cards_are_let_go_and_nothing_stays_in_memory(self):
        keeper, driver, _ = self.make(hold=0.3)
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 3))
        self.assertTrue(until(self, lambda: not driver.open_now, 3.0))
        count = driver.pulses()
        time.sleep(0.2)
        self.assertEqual(driver.pulses(), count)

    def test_each_request_end_holds_them_again_for_the_whole_time(self):
        keeper, driver, _ = self.make(hold=0.3)
        keeper.start()
        self.assertTrue(until(self, lambda: not driver.open_now and driver.pulses() >= 3))
        before = driver.pulses()
        keeper.arrive()
        keeper.leave()
        self.assertTrue(until(self, lambda: driver.pulses() > before + 2))

    def test_an_engine_that_is_not_loaded_is_not_held(self):
        up = [True]
        keeper, driver, _ = self.make(hold=30, loaded=lambda: up[0])
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 3))
        up[0] = False
        self.assertTrue(until(self, lambda: not driver.open_now, 4.0))
        count = driver.pulses()
        time.sleep(0.2)
        self.assertEqual(driver.pulses(), count)
        up[0] = True
        self.assertTrue(until(self, lambda: driver.pulses() > count + 2, 4.0))

    def test_a_card_the_driver_will_not_open_switches_it_off_with_one_line(self):
        said = []
        keeper, driver, said = self.make(driver=FakeDriver(DRIVER_PLACES, fail_open="cuDevicePrimaryCtxRetain returned 801"), said=said)
        keeper.start()
        self.assertTrue(until(self, lambda: keeper.failed))
        self.assertEqual(len([line for line in said if "keep warm" in line]), 1)
        self.assertIn("off for this run", said[-1])
        self.assertIn("801", said[-1])
        self.assertEqual(driver.pulses(), 0)

    def test_a_card_with_no_memory_to_spare_is_left_alone_and_the_contexts_made_are_given_back(self):
        driver = FakeDriver(DRIVER_PLACES, free_mib=120)
        keeper, driver, said = self.make(driver=driver)
        keeper.start()
        self.assertTrue(until(self, lambda: keeper.failed))
        self.assertIn("120 MiB left", said[-1])
        self.assertEqual(driver.open_now, set())
        self.assertEqual(driver.pulses(), 0)

    def test_a_card_the_process_cannot_see_switches_it_off(self):
        keeper, driver, said = self.make(cards=(0, 5))
        keeper.start()
        self.assertTrue(until(self, lambda: keeper.failed))
        self.assertIn("card 5", said[-1])
        self.assertEqual(driver.open_now, set())

    def test_stop_ends_the_thread_and_gives_the_cards_back(self):
        keeper, driver, _ = self.make(hold=30)
        keeper.start()
        self.assertTrue(until(self, lambda: driver.pulses() >= 3))
        keeper.stop()
        self.assertFalse(keeper.thread.is_alive())
        self.assertEqual(driver.open_now, set())


class Service(unittest.TestCase):
    class Svc:
        gpu_indices = [0, 1]
        gpu_index = 0

        def loaded(self):
            return True

    def test_for_service_is_off_when_the_hold_is_zero(self):
        self.assertIsNone(K.for_service(self.Svc(), {}, None, env={"STRATA_KEEP_WARM_S": "0"}, say=lambda _: None))

    def test_for_service_leaves_other_makes_of_card_alone(self):
        for backend in ("hip", "sycl", "metal", "cpu"):
            self.assertIsNone(K.for_service(self.Svc(), {}, backend, env={}, say=lambda _: None), backend)

    def test_for_service_without_nvidia_smi_does_nothing(self):
        real = K.shutil.which
        K.shutil.which = lambda name: None
        try:
            self.assertIsNone(K.for_service(self.Svc(), {}, None, env={}, say=lambda _: None))
        finally:
            K.shutil.which = real

    def test_the_server_tells_it_when_a_request_comes_and_goes(self):
        from serve.server import ChatTemplate, MockEngine, Service as Server
        from serve.test_api_keys import ByteTokenizer
        tok = ByteTokenizer()
        svc = Server(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.assertIsNone(svc.warm)
        events = []

        class Warm:
            def arrive(self):
                events.append("arrive")

            def leave(self):
                events.append("leave")

        svc.warm = Warm()
        self.assertTrue(svc.reserve_inference())
        svc.release_inference()
        self.assertEqual(events, ["arrive", "leave"])

    def test_a_request_the_server_turns_away_does_not_stop_the_pulse(self):
        from serve.server import ChatTemplate, MockEngine, Service as Server
        from serve.test_api_keys import ByteTokenizer
        tok = ByteTokenizer()
        svc = Server(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        events = []

        class Warm:
            def arrive(self):
                events.append("arrive")

            def leave(self):
                events.append("leave")

        svc.warm = Warm()
        svc.draining = True
        self.assertIsNone(svc.reserve_inference())
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
