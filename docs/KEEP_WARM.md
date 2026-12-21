# The half second before a request starts

A request that arrives after a pause can start late whatever the model's speed. Nothing in Strata's own path takes the time:
from the request reaching the server to the prompt line reaching the engine is 5-12 ms (the template renders in 1-20 ms and the
tokenizer in 0.5-70 ms for 1.6k-195k tokens; measured with the Qwen4 tokenizer and template). The time goes in the cards.

An idle NVIDIA card drops to its lowest power state (P8) within a few seconds: the memory clock to 405 MHz and the PCIe link to
Gen1. The clocks and the link rise again only after the card has been busy for a while, so the first few hundred milliseconds of
the next request run on the slow card.

| Measured | warm | after 5-40 s idle |
|---|---|---|
| RTX 5070 Ti: 64 MiB copy to the card | 2.4 ms (28 GB/s) | 18.7 ms (3.6 GB/s) |
| RTX 5070 Ti: read-write kernel over 128 MiB | 0.7 ms | 20-36 ms |
| RTX 5070 Ti, Qwen4-35B-A3B (offloaded experts): a 7-token request, first data to the client | 28-46 ms | 200-300 ms |
| RTX 3060 (the 3-card PC): 32 MiB copy | 3.4 ms (9.9 GB/s) | 12.5 ms (2.7 GB/s) |

The engine's own trace (`STRATA_TRACE=1`) shows the same: the first read after a pause took 154-257 ms for 6 tokens, 15 ms when
warm. What remains with the cards warm is the engine's own work: on this offloaded model a first chunk of 100-450 new tokens
takes 300-500 ms and one of 2,900 tokens 870 ms (measured: 429 tokens 466 ms, 2,855 tokens 870 ms), which is a fixed part of about
400 ms and 0.17 ms a token. A model that sits entirely on the cards has no such part, and the wake-up is then most of what is
left before the first prompt line.

## What keeps the cards awake

`serve/keep_warm.py`: from the end of a request for 60 s the server runs one thread for 2 ms in every 10 on each card the engine
uses (the Monitor's cards). 20% is the least that held the card: 15% and less fell back to P5 or P8. That put the RTX 5070 Ti
into P3 (memory clock 7001 MHz, PCIe Gen4); the first request after any idle then ran as fast as a warm one:

| RTX 5070 Ti, Qwen4-35B-A3B, 10 s pauses between follow-ups of about 200 new tokens | first data to the client | engine's read |
|---|---|---|
| off (`STRATA_KEEP_WARM_S=0`) | 518-611 ms | 504-598 ms |
| on | 382-413 ms | 371-401 ms |
| a 7-token request after 5, 10, 20, 40 s idle: off / on | 200-300 ms / 40-46 ms | |

- **Power.** About +10 W per card on the RTX 5070 Ti (P8 to P3), +28 W on an RTX 3060 (14 W to 42 W, held at P2), for the 60 s
  after each request only. Nothing is changed in a clock or a power setting; the card is only given work.
- **Memory.** The CUDA context of the pulse takes about 220 MiB on a card. It exists only while the cards are idle: the server
  releases it the moment a request arrives (checked on the real driver: no memory held during a request) and after the 60 s. A
  card with less than 300 MiB left once the context is made is not held, and the server says so once.
- **CPU.** About 0.6% of one core while it runs.
- **Settings.** `STRATA_KEEP_WARM_S=<seconds>` (or `"keep_warm_s"` in the run config; the environment wins; 0 turns it off),
  `STRATA_KEEP_WARM_PERCENT=<5..50>` for the share of each 10 ms (default 20; a driver that holds a card at a lower share can save
  power, one that needs more can be given more).
- **Which cards.** NVIDIA only, by the CUDA driver API through ctypes (no toolkit needed). The cards are matched to the Monitor's
  numbers by their PCI place. An AMD, Intel or Apple engine is left alone.
- **The log.** `[strata] keep warm: card(s) 0 are held out of their idle power state for 60 s after a request ...` when it first
  holds them; `keep warm: off for this run (<why>)` if it cannot.

A pause longer than the hold still wakes the card on the next request; a longer hold (`STRATA_KEEP_WARM_S=300`) trades more power
for fewer of those.

Tests: `python -m unittest serve.test_keep_warm` (a fake driver: the hold, the release at each request and at the end, a card that
cannot be opened, one without memory, a card the process cannot see, and the server's two calls).
