# `--changed-parts`: of a screen the model has already seen, only what changed

A picture costs the model one token for each 32 x 32 pixels: 2,040 for a 1920 x 1080 screen.  An agent that watches a screen sends the
same screen again and again, with a few words or a button different.  With this option much less of that repeats in the prompt.

**It is off** unless you ask for it, in any of these ways:

- `--changed-parts` in the run config's `"args"` (in Autumn Air: `args = ["--changed-parts"]` under `[strata]` in its `config.toml`);
- `"changed_parts": true` in the run config;
- `--changed-parts` on the command line of `serve/server.py`.

Without it every prompt is the one it was.

## What it does

- **The frames of a video** (`video_frames`, `video_url`; what Autumn Air sends).  A pair of frames that looks like the pair after it is
  left out, and the picture reader does not read it either.  Every pair that stays is whole, the newest one always.  A line before the
  video says that frames were left out; the times of the others are what they were.
- **Screenshots in a conversation** (each in a message of its own, of the same size).  Of a later one go into the prompt the parts that
  changed since the ones before it, the border of the screen, and of the rest every second token each way: about a quarter to a third of the
  tokens.  The reader reads it whole, and each token keeps **the position it has in the whole picture**.  A line says so; a screenshot that
  is exactly the same becomes a line.  It is whole
  - when it is the first,
  - when more than 60% of it changed,
  - after four in a row that were not,
  - when its message holds several pictures of that size,
  - and when the request asks for it: `{"type": "image_url", "image_url": {...}, "strata_full": true}`.

"Changed" means that a colour value (0 to 255) differs by more than 4 anywhere in a block of 16 x 16 pixels.

The choice depends only on the pictures of the conversation, so a next turn repeats the prompt before it and the prompt cache works as
always.  The log says what was left out:

```
[strata] changed_parts: 3 of 6 pictures look the same as another and are left out (compared in 76 ms)
[strata] changed_parts: 4297 of the 8160 tokens of 4 pictures go into the prompt
```

## Measured

Qwen3.5-4B (Q8) on an RTX 5070 Ti, 2026-12-25, drawn screens of 1920 x 1088 (a window with text, fields, 14 buttons, a dialog), the same 152
questions with and without the option, temperature 0; each prompt new (nothing of it in the prompt cache):

| | right, whole | right, with it | clicks off by (median) | prompt tokens | first word |
|---|---|---|---|---|---|
| video of 12 frames of a still screen (8 more) | 8 | 8 | 11 -> 7 px | 12,386 -> 2,156 | 2.19 -> 0.56 s |
| video of 12 frames, two changes (64 questions) | 51 | 61 | 20 -> 12 px | 12,386 -> 6,254 | 2.61 -> 1.52 s |
| conversation of 2 to 6 screenshots (88 questions) | 52 | 63 | 49 -> 18 px | 8,319 -> 4,277 | 2.16 -> 1.53 s |

No kind of question got significantly worse.  This small model misses many clicks with whole pictures too; a larger model and real screens have
not been measured.

Sending **only** the changed parts was tried first and is not good enough: 63 of 144 right against 99.  The model judges places by the edges it
sees, so its clicks went by the edges of the part.  With the border of the screen added, clicks on what changed were right again, but not those on
what did not; with every second token of the rest they were as good as with whole pictures.  In a video any earlier frame that was not whole
made the model miss in the newest one, so there every frame that stays is whole.

## What it does not do

- One picture alone costs what it did: there is nothing to compare it with.  Autumn Air's screenshots mode sends one picture a step and keeps
  none of the earlier ones, so it gains nothing; its video mode does.
- A video in which something moves all the time (a spinner, another video, a blinking cursor) keeps the pairs in which it moves.
- Parts of a screenshot need the `strata` engine on NVIDIA cards (Qwen3.5, 3.6, 3.8 and 4) built from this version: the engine says
  `picture_parts=1` when it starts.  With another engine the server says so once in the log and sends screenshots whole.  Leaving out the
  frames of a video needs nothing from the engine.
- A picture given as a web address is always whole.

Code: `serve/changed_parts.py` (what is sent), `Service._plan_parts` in `serve/server.py`, and the `SVE2` records in `build_images`
(`engine/src/qwen35/q36_engine.cu`) and the `GENI` request (`engine/src/program/generate.cpp`).
Tests: `python -m unittest serve.test_changed_parts`.
