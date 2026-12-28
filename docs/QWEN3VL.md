# strata-qwen3vl: Qwen3-VL 32B from ComfyUI's int8 files or a Q8_0 GGUF, on all cards at once

`strata-qwen3vl` (`engine/src/qwen3vl`) writes text with **Qwen3-VL 32B** straight from ComfyUI's int8 safetensors files, plain or **ConvRot**. It was made for the text encoder of
MiniMax H3: ComfyUI keeps that model in two files, the encoder (layers 0-49, the embeddings and the vision tower) and a "generation tail" (layers 50-63, the final norm and the head).
The engine reads both where they are. Nothing is converted, and there is no second copy on disk.

It also reads a **Q8_0 GGUF** of the model (architecture `qwen3vl`, one file or split). Give the first file: `--model model-00001-of-00002.gguf`.

Every layer is split over 1 to 8 NVIDIA cards, and all cards work on the same layer at the same time. The cards need no peer access. Linux only.

```
cmake -S engine/src/qwen3vl -B build-qwen3vl -DCMAKE_BUILD_TYPE=Release && cmake --build build-qwen3vl -j     # or -DSTRATA_BUILD_QWEN3VL=ON in the engine tree
build-qwen3vl/strata-qwen3vl --model encoder.safetensors --model tail.safetensors --cards 0,1,2 < request
```

`QWEN3VL_CUDA_ARCH` is `native` by default (the cards of this PC); a list such as `86;89;120` builds for others. `--info` prints the split without loading anything, `--help` lists the options.

SwarmUI Autumn Edition runs it for the prompt enhancement of the MiniMax H3 Guide, and through the chat server below as the language model of OpenH3-IR.

## Chat server

`terminal/serve/qwen3vl_server.py` puts an OpenAI-style API in front of the engine, for a GGUF model (it takes the tokenizer from there). It is separate from `terminal/serve/server.py`:

```
.venv/bin/python terminal/serve/qwen3vl_server.py --model model-00001-of-00002.gguf --engine build-qwen3vl/strata-qwen3vl --port 8080 \
    --mmproj mmproj-model.gguf --vision build-vision/bin/strata-vision
```

* `POST /v1/chat/completions` (no streaming, no tools, no reasoning), `GET /v1/models`, `GET /health`, and `POST /unload`, which frees all video memory. One request at a time, from this machine only.
* The engine loads with the first request, on every NVIDIA card (or those in `CUDA_VISIBLE_DEVICES`), split by the free video memory of each. The room for prompt and answer is what the
  video memory allows, `--context` (40960) at most: 11768 tokens on three empty 12 GB cards.
* Pictures (base64 `data:` URLs) are read by `strata-vision` with the model's mmproj file. It stays loaded beside the engine, which leaves less room (4344 tokens on the same cards), so a text
  that does not fit makes it end and the engine load again. `strata-vision` makes Qwen3-VL's deepstack rows on NVIDIA and AMD cards only (AMD: neither built nor run yet).

## Requests

One request on standard input: lines of `key value`, a line `end`, then raw arrays. The top of `q3_main.cpp` lists every key. The caller does the tokenizing. Answers are lines on
standard output: `ready`, `prompt`, one `tok ID` for each token, `done`, or `error REASON`. The program ends when its input ends, which frees the video memory.

Pictures: the engine has no vision tower. The caller sends the tower's output for each picture token, its features for the first layers (deepstack) and the three rope positions.

## How it works

* **Split.** A card holds whole key/value heads with their eight query heads, a slice of the MLP and a slice of the output head. Heads come in large steps, so the MLP slices even out the
  bytes. `--shares 1,1,0.9` gives a card less.
* **Adding up.** Twice a layer the cards add their parts. Each card writes its part to page-locked host memory and raises a flag there; the others wait for that flag on the GPU. The
  processor takes no part. While writing, parts travel as 32-bit floats. While reading the prompt they travel as 16-bit floats in units of 16, and every card adds the same rounded numbers.
* **Weights** stay int8. ConvRot files hold each row turned by a 256-wide Hadamard matrix; the engine turns the activation the same way instead of turning the weights back. Activations are
  32-bit floats while writing, and 16-bit with a scale for each token in the prompt's matrix products (cuBLAS).
* **GGUF.** Q8_0 has a scale for every 32 weights, which would take 6% more video memory and other kernels. Instead each row is turned like ConvRot and rounded again to int8 with one scale for
  each card's part of it, while loading (0.5% rounding error, like the first rounding). After that nothing differs from a ConvRot file.
* **Guessing ahead** (`--draft N`, default 3, 0 = off). The engine looks for the last place where the end of the text appeared before, prompt included, and reads what followed there together
  with the next token. Wrong guesses are dropped. The text is the same with and without guesses: each row of a window gives the same bits as if it were read alone.
* **Prompt chunks** (`--chunk N`). By default up to 2048 tokens together, less if the video memory is short.
* **Sampling** follows ComfyUI's order: penalties, temperature, top-k, min-p, top-p. The random numbers are the engine's own, so a seed does not give ComfyUI's text.

## Video memory

The int8 weights of the 64 layers and the head take 29.8 GiB: 9.94 GiB on each of three cards. The text takes 262 KB a token, shared by the cards, and the work buffers up to 0.5 GiB a card.
The engine says so and stops when a card is too small. It does not move weights to system memory.

## Measured

Three RTX 3060 12 GB (PCIe 3.0 x16, no peer access), MiniMax H3's int8 ConvRot encoder and tail, model files in the page cache, one request of the MiniMax H3 Guide with 3381 prompt tokens
and 244 written tokens:

| | ComfyUI with the Guide's own tail loader, one card | strata-qwen3vl, three cards |
|---|---|---|
| Until the first token | 30.7 s | about 9 s (2 to 3 s of it loading the model, 6.3 s reading the prompt) |
| Writing | 2.95 s a token (over 24 tokens) | 8.8 s for all 244 (28 tokens a second) |

* A 4000-token prompt takes 7.3 s. Reading 512 tokens at a time with 32-bit parts, as in the first version, it took 12.0 s.
* Guesses: 173 windows for the 244 tokens, 71 of 177 guesses kept. Without guesses the same text took 11.6 s (with `--profile`, which adds a little).
* A window of 1, 2, 3, 4 or 8 tokens takes 41, 44, 46, 50 or 91 ms (763-token prompt). That is why it guesses 3 ahead and not 7.
* Files that are not in the page cache load as fast as the drive: 76 s for everything from a SATA SSD.
* Inside SwarmUI, the whole Guide step for this kind of request (nine pictures and a video attached, text only for the writer) took 16.3 s, against 697.5 s with the Guide's own tail loader.
  Each program drew its own random numbers, so the two texts differ. With the files read from the SATA SSD again it took 73.8 s, 58 s of them loading.

Accuracy, on the same request: the probabilities at all 244 places against ComfyUI's own code run in 32-bit floats.

| | Same most likely token | KL divergence, mean | KL divergence, largest |
|---|---|---|---|
| strata-qwen3vl | 100% | 2.6e-06 | 4.0e-05 |
| ComfyUI as the Guide runs it (bf16) | 99.6% | 2.9e-04 | 4.5e-03 |

The first 24 tokens written without sampling are the same in both programs.

## Checks

`engine/tests/qwen3vl/check_small.py` makes a small random model in the same two-file format and compares the engine with PyTorch, or with ComfyUI's own model class (`--comfy PATH`):
one card and three shares, plain int8, ConvRot and a split Q8_0 GGUF, pictures with deepstack, three window sizes, three chunk sizes, and the same text with and without guesses.

Not done or not measured: Windows, AMD cards, more than three cards, other sizes than 32B with the real weights, batches of several texts.
