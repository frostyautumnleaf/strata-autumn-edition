"""Keeps the engine's NVIDIA cards out of their idle power state for a while after a request.

An idle card drops to its lowest power state (P8: the memory clock at 405 MHz, the PCIe link at Gen1) within a few
seconds.  The next request then runs its first few hundred milliseconds on that slow card - the PCIe link and the clocks
rise only after the card has been busy for a while - so the prompt starts late whatever the engine's own speed: measured
on an RTX 5070 Ti, a 7-token request took 30 ms warm and 180-300 ms after 5 s idle, a 64 MiB copy to the card 2.4 ms
warm and 19 ms after idle (3.6 GB/s instead of 28), a read-write kernel 0.7 ms warm and 20-36 ms after idle.

Holding the card in a middle state costs some power, and little else: one thread of work for 2 ms in every 10 (a
"pulse", 20% of the time - 15% and less do not hold it) put that card into P3 (memory clock 7001 MHz, PCIe Gen4), where
the first request after idle ran as fast as a warm one; it draws about 10 W more than idle.  An RTX 3060 (driver 620,
measured on the 3-card PC) goes to P2 and draws 42 W instead of 14 W.  That is all this does: from the end of a request
for `hold_s` seconds (default 60) it pulses the cards the engine runs on, and then lets them go.  The CUDA context it
makes on each card takes about 220 MiB, so it exists only while the cards are idle: it is released the moment a request
arrives (and after the hold), and a card with less than 300 MiB left once it is made is not held at all.  It does not
pulse while a request is in the server (the engine is then using the cards), and never touches a clock or a power
setting - it only gives the driver a reason to leave the cards where they are.

STRATA_KEEP_WARM_S=<seconds> sets the time (0 turns it off; "keep_warm_s" in the run config does the same, the
environment wins), STRATA_KEEP_WARM_PERCENT=<5..50> the share of each 10 ms the pulse works (default 20).

NVIDIA cards only (the CUDA driver API, through ctypes: no compiler or toolkit needed); with no driver library or no
card it does nothing.  A failure (no memory for the context, a card in exclusive mode, a driver that refuses the code)
is said once and switches this off for the rest of the run.
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time

DEFAULT_HOLD_S = 60.0
DEFAULT_PERCENT = 20
PERIOD_S = 0.010                       # one pulse per period
MIN_FREE_MIB = 300                     # the least a card must have left (with this program's context made) for the cards to be held

# One thread for `span_ns` of the card's own clock, then it ends (the counter is the way out if that clock never moves).
PTX = b""".version 7.0
.target sm_52
.address_size 64

.visible .entry strata_keep_warm(
    .param .u64 span_ns
)
{
    .reg .pred  %p<4>;
    .reg .b64   %rd<7>;

    ld.param.u64    %rd1, [span_ns];
    mov.u64         %rd2, %globaltimer;
    add.u64         %rd3, %rd2, %rd1;
    mov.u64         %rd5, 0;
LOOP:
    mov.u64         %rd4, %globaltimer;
    add.u64         %rd5, %rd5, 1;
    setp.ge.u64     %p1, %rd4, %rd3;
    setp.ge.u64     %p2, %rd5, 200000000;
    or.pred         %p3, %p1, %p2;
    @!%p3 bra       LOOP;
    ret;
}
\x00"""


class KeepWarmError(RuntimeError):
    pass


def hold_seconds(cfg: dict | None = None, env: dict | None = None) -> float:
    """How long the cards are kept warm after a request: STRATA_KEEP_WARM_S, else the config's "keep_warm_s", else 300.
    0 (or anything that is not a number of seconds) turns it off."""
    env = os.environ if env is None else env
    for raw in (env.get("STRATA_KEEP_WARM_S"), (cfg or {}).get("keep_warm_s")):
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, value) if value == value else 0.0     # (not a number: off)
    return DEFAULT_HOLD_S


def percent(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    try:
        value = int(float(env.get("STRATA_KEEP_WARM_PERCENT", DEFAULT_PERCENT)))
    except (TypeError, ValueError):
        return DEFAULT_PERCENT
    return min(50, max(5, value))


def pci_key(text: str) -> tuple[int, int, int, int] | None:
    """'00000000:01:00.0' (nvidia-smi) and '0000:01:00.0' (the driver) are the same place: (domain, bus, device, function)."""
    match = re.fullmatch(r"\s*([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-9a-fA-F])\s*", text or "")
    if not match:
        return None
    return tuple(int(part, 16) for part in match.groups())          # type: ignore[return-value]


def smi_places() -> dict[int, tuple[int, int, int, int]]:
    """nvidia-smi's card number -> where it sits on the PCI bus.  Empty when nvidia-smi cannot say."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {}
    try:
        out = subprocess.run([exe, "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    places = {}
    for line in out.splitlines():
        index, _, place = line.partition(",")
        key = pci_key(place)
        if index.strip().isdigit() and key is not None:
            places[int(index.strip())] = key
    return places


class Driver:
    """The few CUDA driver calls this needs.  Every one raises KeepWarmError on a failure code."""

    def __init__(self, lib):
        self.lib = lib

    @classmethod
    def load(cls) -> "Driver | None":
        try:
            if sys.platform == "win32":
                lib = ctypes.WinDLL("nvcuda.dll")
            elif sys.platform.startswith("linux"):
                lib = ctypes.CDLL("libcuda.so.1")
            else:
                return None
        except OSError:
            return None
        return cls(lib)

    def call(self, name: str, *args):
        fn = getattr(self.lib, name, None)
        if fn is None:
            raise KeepWarmError(f"the driver has no {name}")
        code = fn(*args)
        if code != 0:
            raise KeepWarmError(f"{name} returned {code}")

    def init(self) -> None:
        self.call("cuInit", ctypes.c_uint(0))

    def devices(self) -> list[tuple[int, str]]:
        """[(CUDA device handle, PCI place text)] of the cards this process can see."""
        count = ctypes.c_int()
        self.call("cuDeviceGetCount", ctypes.byref(count))
        found = []
        for ordinal in range(count.value):
            device = ctypes.c_int()
            self.call("cuDeviceGet", ctypes.byref(device), ctypes.c_int(ordinal))
            place = ctypes.create_string_buffer(64)
            self.call("cuDeviceGetPCIBusId", place, ctypes.c_int(64), device)
            found.append((device.value, place.value.decode("ascii", "replace")))
        return found

    def open(self, device: int):
        """-> a handle for pulse()/close(): the card's primary context, the code loaded in it, a stream."""
        flags_set = getattr(self.lib, "cuDevicePrimaryCtxSetFlags_v2", None) or getattr(self.lib, "cuDevicePrimaryCtxSetFlags", None)
        if flags_set is not None:
            flags_set(ctypes.c_int(device), ctypes.c_uint(0x4))     # blocking sync: waiting for a pulse does not spin a core
        context = ctypes.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(context), ctypes.c_int(device))
        try:
            self.call("cuCtxSetCurrent", context)
            module, function, stream = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
            self.call("cuModuleLoadData", ctypes.byref(module), ctypes.c_char_p(PTX))
            self.call("cuModuleGetFunction", ctypes.byref(function), module, ctypes.c_char_p(b"strata_keep_warm"))
            self.call("cuStreamCreate", ctypes.byref(stream), ctypes.c_uint(0x1))
        except KeepWarmError:
            self.release(device)
            raise
        return {"device": device, "context": context, "module": module, "function": function, "stream": stream}

    def launch(self, handle, span_ns: int) -> None:
        """Queues one pulse on the card; returns at once."""
        self.call("cuCtxSetCurrent", handle["context"])
        span = ctypes.c_ulonglong(span_ns)
        params = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(span), ctypes.c_void_p))
        self.call("cuLaunchKernel", handle["function"], ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                  ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(0), handle["stream"], params, None)

    def free_mib(self, handle) -> int:
        """The card's free memory (MiB) with this context made."""
        self.call("cuCtxSetCurrent", handle["context"])
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value >> 20

    def wait(self, handle) -> None:
        self.call("cuStreamSynchronize", handle["stream"])

    def release(self, device: int) -> None:
        fn = getattr(self.lib, "cuDevicePrimaryCtxRelease_v2", None) or getattr(self.lib, "cuDevicePrimaryCtxRelease", None)
        if fn is not None:
            fn(ctypes.c_int(device))

    def close(self, handle) -> None:
        """Gives the card's context back (errors are not interesting: the process may be ending)."""
        try:
            self.lib.cuCtxSetCurrent(handle["context"])
            self.lib.cuStreamDestroy_v2(handle["stream"])
            self.lib.cuModuleUnload(handle["module"])
        except (OSError, AttributeError, ctypes.ArgumentError):
            pass
        self.release(handle["device"])


class KeepWarm:
    """Pulses `cards` (nvidia-smi numbers) while no request is in the server and the last one ended less than `hold_s`
    ago.  `arrive()` / `leave()` bracket each request; `loaded()` says whether the engine is there at all."""

    def __init__(self, cards, hold_s: float = DEFAULT_HOLD_S, share: int = DEFAULT_PERCENT, driver=None, places=None,
                 clock=time.monotonic, loaded=lambda: True, say=print):
        self.cards = list(cards)
        self.hold_s = float(hold_s)
        self.span_ns = int(PERIOD_S * max(5, min(50, share)) / 100.0 * 1e9)
        self.driver = driver
        self.places = places
        self.clock = clock
        self.loaded = loaded
        self.say = say
        self.cv = threading.Condition()
        self.inflight = 0
        self.last = clock()                 # the start counts as activity: the first request after loading finds the cards warm
        self.stopped = False
        self.failed = False
        self.announced = False
        self.handles: list = []
        self.pulses = 0
        self.thread: threading.Thread | None = None

    # -- the server's side --------------------------------------------------------------------------------------------

    def arrive(self) -> None:
        with self.cv:
            self.inflight += 1
            self.cv.notify_all()                # a pulse in the making is the last one

    def leave(self) -> None:
        with self.cv:
            self.inflight = max(0, self.inflight - 1)
            self.last = self.clock()
            self.cv.notify_all()

    def start(self) -> "KeepWarm":
        self.thread = threading.Thread(target=self._run, name="keep-warm", daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5.0)
        self._close()

    # -- the thread ---------------------------------------------------------------------------------------------------

    def _open(self) -> None:
        driver = self.driver or Driver.load()
        if driver is None:
            raise KeepWarmError("no CUDA driver library")
        self.driver = driver
        driver.init()
        smi = self.places if self.places is not None else smi_places()
        by_place = {pci_key(text): device for device, text in driver.devices()}
        opened = []
        try:
            for card in self.cards:
                device = by_place.get(smi.get(card))
                if device is None:
                    raise KeepWarmError(f"card {card} is not one this process can see")
                handle = driver.open(device)
                opened.append(handle)
                left = driver.free_mib(handle)
                if left < MIN_FREE_MIB:          # the engine's memory is not squeezed for this
                    raise KeepWarmError(f"card {card} has only {left} MiB left with its context made ({MIN_FREE_MIB} are wanted)")
        except KeepWarmError:
            for handle in opened:
                driver.close(handle)
            raise
        self.handles = opened

    def _close(self) -> None:
        handles, self.handles = self.handles, []
        for handle in handles:
            self.driver.close(handle)

    def _pulse(self) -> None:
        for handle in self.handles:
            self.driver.launch(handle, self.span_ns)
        for handle in self.handles:
            self.driver.wait(handle)
        self.pulses += 1

    def _run(self) -> None:
        try:
            while True:
                with self.cv:
                    if self.stopped:
                        return
                    busy = self.inflight > 0
                    expired = self.clock() - self.last > self.hold_s
                    gone = not self.loaded()
                    if self.handles and (busy or expired or gone):
                        action = "close"                    # a request is here, the hold is over or the engine is gone: the memory goes back at once
                    elif busy or expired or gone:
                        action = "wait"
                    else:
                        action = "pulse"
                    if action == "wait":
                        self.cv.wait(timeout=1.0)
                        continue
                if action == "close":
                    self._close()
                    continue
                if not self.handles:
                    self._open()
                    if not self.announced:
                        self.announced = True
                        self.say(f"[strata] keep warm: card(s) {', '.join(str(c) for c in self.cards)} are held out of their idle "
                                 f"power state for {self.hold_s:.0f} s after a request, so the next one does not wait for them to "
                                 f"wake (STRATA_KEEP_WARM_S=0 turns it off)")
                started = self.clock()
                self._pulse()
                with self.cv:
                    if self.inflight == 0:
                        self.cv.wait(timeout=max(0.001, PERIOD_S - (self.clock() - started)))
        except KeepWarmError as problem:
            self.failed = True
            self.say(f"[strata] keep warm: off for this run ({problem}); the first request after a pause may start a little late "
                     f"while the card wakes")
            try:
                self._close()
            except (OSError, KeepWarmError, AttributeError):
                pass


def for_service(svc, cfg: dict | None, backend: str | None, env: dict | None = None, say=print) -> "KeepWarm | None":
    """The keeper of this server's cards, started - or None when it is off, the engine is not on NVIDIA cards, or there is
    no way to reach them."""
    env = os.environ if env is None else env
    hold = hold_seconds(cfg, env)
    if hold <= 0 or backend not in (None, "", "cuda", "nvidia"):
        return None
    cards = [c for c in (getattr(svc, "gpu_indices", None) or [getattr(svc, "gpu_index", 0)]) if isinstance(c, int)]
    if not cards or not shutil.which("nvidia-smi"):
        return None
    keeper = KeepWarm(cards, hold, percent(env), loaded=svc.loaded, say=say)
    return keeper.start()
