# Live weights: looking into the model while it runs, and changing it

A program can read any matrix of the loaded model, change numbers in it, undo that, and ask what the model would say after each of its
layers.  Nothing is written to the model's file: a change is in memory, holds from the next answer on, and is gone when the engine ends.
Autumn Natter's "Live weights" window is made on this; [Autumn Engine](https://github.com/frostyautumnleaf/autumn-engine) answers the same
requests.

**It is off** unless the server is started with a key in its environment:

    LIVE_WEIGHTS_KEY=<a long random text> python -m serve.server --engine strata --config run.json

Without it there is no `/live`, and the engine records and copies nothing.

- Every request carries the key in the header `x-live-key`.  The key is taken out of the environment at once; the engine never has it
  (it gets `STRATA_LIVE=1`).
- A request with an `Origin` or `Sec-Fetch-Site` header is refused (403): a web page has no business here, even one that knows the key.
- `"api_key"` of the run config, where there is one, is asked for as well.
- What changes something is a `POST` with a JSON object.

## The requests

`GET /live` says what the model is, what can be done with it and what cannot, with the reason.  Numbers travel as base64 of float32,
little-endian.  An error is `{"error": "..."}` with a fitting status.

| Request | Body | Answer |
|---|---|---|
| `GET /live` | | `layers`, `width` (numbers in a state), `direction_width`, `can`, `cannot`, `changed_rows`, `aside`, `directions` |
| `GET /live/tensors` | | every tensor: its type in the file, how it is stored now, where, its size, whether it can be changed and why not |
| `GET /live/changes` | | what was changed, in order, and which rows differ from the file |
| `POST /live/rows` | `name`, `first`, `count`, `of`: `now` or `file` | the rows' numbers, raw float32 |
| `POST /live/look` | `name`, `width`, `height`, `of`: `now`, `file` or `difference` | a small picture of a matrix, with its smallest and largest number |
| `POST /live/search` | `name` or `names`, `where`: `[{is, a, b}]`, `limit` | the numbers that fit |
| `POST /live/check` | | compares every tensor with the file |
| `POST /live/change` | `name`, `first`, `count`, `from_col`, `to_col`, `op`: `multiply`, `set`, `add`, `noise` or `copy`, `value`, or `values` with a number for each | what was stored, and `examples`: the first eight numbers as they were, as asked for and as stored |
| `POST /live/write` | `name`, `first`, `count`, `values`; or `name`, `cells`: `[[row, column, number], ...]` | the same, with numbers of your own: whole rows, or only the ones named |
| `POST /live/project` | `name`, `direction` (a number for each row of a matrix), `value` | what the matrix writes along the direction becomes 1 + `value` times as much: -1 takes it away |
| `POST /live/aside` | `on` | `true`: the model as it was loaded, for a comparison; `false`: the changes and directions are back, byte for byte |
| `POST /live/undo` | | takes the last change back |
| `POST /live/restore` | `name`, `first`, `count`, or nothing for all | the file's numbers |
| `POST /live/remake` | `tensors`: `[{name, rows: [[first, count], ...], steps: [{what, body}, ...]}]`, `only_look` | these rows become what the file's rows are after these changes, one after another |
| `POST /live/trace` | `prompt`, `messages` (and `enable_thinking`) or `tokens`; `words`, `follow`, `states`, `layers` | after each layer (or those of the list `layers`; `false`: none): the words the model would say, the size of its state, the experts it used; and the same words for the answer |
| `POST /live/direction` | `layer`, `scale`, `direction` | adds a vector to the state after a layer, in every answer, until `scale` is 0 |

A quantized matrix cannot hold every number.  A change is therefore read back: the answer says how far the stored numbers are from the
ones asked for (`largest_gap`), and a block of numbers nobody touched keeps its very bytes.  If what is read back is not what was written,
or a neighbouring row is not what it was, everything is put back and the request fails.

`/live/remake` undoes one change out of many.  The caller keeps the list of its changes, and sends the rows of the one that goes with the
steps that stay (`what` is `change`, `write`, `project` or `restore`, `body` that request's body).  The rows are worked out beside the
model, from the file on, and then written at once: all of them, or none when a step fails.  Rows that a step ties to others are made again
with them.  With no step left the rows are the file's, byte for byte.  `only_look` writes nothing and says how many rows are not what they
should be (`rows_off`).

A direction is spread thinly over all the rows of a matrix, and numbers of four bits would round nearly all of such a change away.
`/live/project` therefore makes up in the next rows for what the rounding of a row left over: of a direction taken out of a Q4_K matrix,
about a hundredth is left.

A trace always reads its text from the start, whatever is kept of earlier ones, so that the same text gives the same numbers.

A request waits for the answer under way (a minute at most, then 409).  After a change every kept conversation is dropped, for it was
computed with the weights as they were; the next prompt is read from its start.

## What can be changed

The matrices and vectors on the card, the output matrix, the word table, and the experts in main memory together with their copies on the
card.  Not:

- the per-layer word table (`per_layer_token_embd`): its rows are read from the drive when a word needs them;
- the drafter's layers: they only guess words ahead, and the model itself decides;
- experts that are read from the file and not from main memory (`--mmap-experts`, `--resident-experts`), or shared with another engine;
- a matrix that a setting keeps in a second form as well (`STRATA_Q8_PACKED`, `STRATA_Q8_INPLACE`, `STRATA_VHEAD_BITPLANE`).

`GET /live/tensors` gives the reason for each.  A step of the engine runs as one program on the card, so an answer cannot be held between
two layers; `/live/hold` says so.  With several cards, or a model that is not a GGUF file, the requests answer 501.  So do they for a
model that is not of the Qwen family (Hy4, Inkling, Ling, Gemma): those run in engines of their own.

While the server has a key, the state is written out whole after each layer.  That rounds in other places than without one, so an answer
can take another wording where two words were nearly as likely.

**Compare answers with `--deterministic` only** ([DETERMINISTIC.md](DETERMINISTIC.md)).  Without it the timing decides which experts the
processor computes, and the last state of one and the same text differed by about 30% of its size from one reading to the next
(Qwen4-35B-A3B Q4_K_M, RTX 5070 Ti): more than most changes of the weights do.  With it the numbers are the same each time.

A direction is as long as one word's vector (`direction_width`) and is added to each of the four streams of the state, as
`--control-vector` does it.  An engine started with a control vector of its own has neither traces nor directions.

## Checking it

`python -m unittest serve.test_live` (in `terminal/`) checks the server with an engine that is played.  With a real model:

    python tools/live_weights_check.py <run.json of an installed model>

changes one matrix of every kind, and expects the answer's probabilities to move and to be back after an undo.  In one matrix of each
stored form it lays five changes over one another and takes them out in all 120 orders: each time what is left must be, byte for byte,
what the others give on their own.
