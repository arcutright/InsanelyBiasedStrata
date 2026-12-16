# HTTP API

The web API the server hosts: every endpoint, what it returns, and where
behavior depends on which engine is loaded. Index of the usage guides:
[README.md](README.md); flags: [configuration.md](configuration.md).

## Who hosts it

**Only `unbiased-strata` - the front end - serves HTTP.** It embeds
llama.cpp's own server code, so the surface is the familiar llama.cpp/OpenAI
one. The engines (`strata`, `strata-poly`, `strata-dsv41`, ...) **never
expose a port**: spawned with `--serve` they speak a line protocol on
stdin/stdout as the front end's child process
([the engine line protocol](#the-engine-line-protocol-not-http)). So the HTTP
surface below is the same for every engine; what differs per engine is
semantics inside the endpoints ([what differs per
engine](#what-differs-per-engine)).

Also: this build ships **no web UI** (the llama.cpp UI asset table is
stubbed empty). And the `/api/models` switch endpoints documented in
[docs/BACKENDS.md](../BACKENDS.md) belong to upstream PolyStrata's Python
server - this fork's C++ front end does not host them.

## The surface, in one table

From the route registrations in `frontend/strata_context.cpp`:

| Method | Paths | Purpose |
|---|---|---|
| GET | `/health`, `/v1/health` | liveness; 503 while the engine loads or is dead |
| GET | `/props` | engine and template metadata |
| GET | `/models`, `/v1/models` | the loaded model, OpenAI list shape |
| POST | `/completion`, `/completions` | raw completion (llama.cpp shape) |
| POST | `/v1/completions` | raw completion (OpenAI shape) |
| POST | `/chat/completions`, `/v1/chat/completions` | chat - the main endpoint |
| POST | `/tokenize`, `/detokenize` | text <-> token ids with the model's tokenizer |
| POST | `/apply-template` | render a chat template without generating |

Auth: if `--api-key` is set, requests need `Authorization: Bearer <key>`
(llama.cpp's convention). Errors come back as
`{"error": {"message": ..., "type": ..., "code": ...}}` with a matching
status; an engine-side failure surfaces as the engine's own message text
(e.g. a 500 `engine: ...: an illegal memory access was encountered`), and a
CUDA error poisons the context for the rest of that process - the first
error in a round is the interesting one.

## Liveness and metadata

### `GET /health` (and `/v1/health`)

```json
{"status": "ok", "busy": false, "service": "strata", "loaded": true,
 "model": "<name>", "max_context": 32768}
```

`service: "strata"` and `loaded` are the fields PolyStrata-era clients look
for; `status` is llama.cpp's shape. While the engine is loading, and when it
has died, `/health` answers 503 (`the engine is not running`) - the process
is up either way, so this is the endpoint to poll before the first request
(`bench/bench_two_builds.py` and the e2e tests do exactly this).

### `GET /props`

```json
{"default_generation_settings": {"n_ctx": 32768},
 "total_slots": 1,
 "model_path": "...", "model_alias": "<name>",
 "modalities": {"vision": true, "audio": false},
 "chat_template": "...", "chat_template_caps": {...},
 "build_info": "...", "engine": "strata-poly"}
```

`engine` names the engine binary loaded, `modalities.vision` says whether
`image_url` parts will work (a `--mmproj` was given), and `chat_template` /
`chat_template_caps` are what the front end extracted from the `-m` file.

### `GET /models` and `/v1/models`

OpenAI's list shape: `{"object": "list", "data": [{...}]}` with one entry -
`id`, `context_length` and the usual metadata for the loaded model.

## Chat

`POST /v1/chat/completions` (alias `/chat/completions`) is the endpoint real
clients use. Standard OpenAI request body; the front end renders the chat
template itself (from `-m`'s GGUF or template file) and hands the engine
token ids, so everything the engine serves is driven by `messages`:

- **Streaming**: `"stream": true` answers server-sent events (`data: {...}`
  chunks, then `data: [DONE]`).
- **Usage**: non-stream answers carry `usage` with `prompt_tokens` and the
  rest; prompt-cache hits (a continuation re-reads little) show up as a low
  `prompt_tokens` on the next turn, not as an extra field.
- **Reasoning**: controlled by `reasoning_format` and per-model handling
  (see the engine table below).
- **Tools**: `tools` / `tool_choice` as OpenAI defines them; each model's
  tool-call syntax is handled front-end side.
- **Images**: a `content` part of type `image_url` (a data URL is fine)
  requires the front end to run with `--mmproj` ([configuration.md](configuration.md));
  without it the request fails with an image error (4xx/5xx) while the
  server stays healthy.
- **Cancellation**: dropping the connection stops generation engine-side
  (`STOP` on the line protocol); the answer ends with finish reason `cancel`.

## Raw completions

`POST /completion` and `/completions` (llama.cpp shape) and
`POST /v1/completions` (OpenAI shape) complete a raw prompt: `prompt` as
text or as a token-id array, with the usual sampling fields. This is the
path for exact-token work - the one-shot engine mode's `--tokens` equivalent
over HTTP, and what parity scripts drive.

## Tokenization helpers

- `POST /tokenize` - `{"content": "...", "parse_special": true}` ->
  `{"tokens": [...]}`.
- `POST /detokenize` - `{"tokens": [...]}` -> `{"content": "..."}`.
- `POST /apply-template` - the chat body (`messages`, `tools`,
  `chat_template_kwargs`, ...) without generation: renders the final prompt
  and stop strings, so a client can count or cache prompt tokens.

All use the model's own vocabulary and template - the same tokenizer the
engine will see.

## What differs per engine

The routes are identical; these behaviors attach to an engine:

| Engine (`--engine`) | HTTP-visible behavior |
|---|---|
| `strata-poly` (the everyday CUDA engine) | The baseline. GGUF models of any architecture it knows; guesses-ahead, expert streaming and prompt caches are all invisible over HTTP - only their speed shows. Vision via the front end's `--mmproj` (Qwen-class models). |
| `strata` (Qwen3.8 packs) | Same surface. Accepts picture rows only when the engine was given `--vision`; the front end still encodes with `--mmproj`. Turn tokens (`--turn-token`) shape how prompt caches key chats. |
| `strata-dsv41` (maya-ds4) | Reached as `--engine <path>`; plain chat/completions behavior, its DSpark drafter and SSD expert cache show only as speed. |
| `strata-hy4` | Chat requests: `reasoning_effort` (also inside `chat_template_kwargs`) and `enable_thinking: false` are mapped onto the model's thinking switch (`no_think`). |
| `strata-inkling` | Server-side structured chat: reasoning levels and tool calls are parsed from the model's channel tokens (`inkling_chat`), `tool_choice: "none"` strips tools, and effort zero opens the answer's text block. |
| `strata-ik2` | As `strata-inkling` (the Windows Inkling engine). |

`GET /props` `engine` tells you which one answers; `-m` (a GGUF vs a
`.strata` text checkpoint) is what the front end picks the chat handling
from.

## The engine line protocol (not HTTP)

For completeness - and because that is the protocol you would implement to
add a backend ([docs/BACKENDS.md](../BACKENDS.md), "How a backend works"):
the front end and engine exchange lines over the child's stdin/stdout.

To the engine:

| Line | Meaning |
|---|---|
| `GEN <max_new> key=value... <id,id,...>` | generate for these prompt tokens |
| `GENI ... <file>` | same with picture rows from a file (`image_pad=<id>` says which token marks a row) |
| `STOP` | end the current request (output continues to a `DONE` with `finish=cancel`) |
| `STATS`, `VRAM <mib>` | between-request commands with a one-line reply |
| `QUIT` | shut down |

From the engine:

| Line | Meaning |
|---|---|
| `READY <max_context> [stop]` | model loaded; `stop` says it honors `STOP` |
| `INFO k=v ...` / `WARN ...` | load-time facts (VRAM plan, expert split, ...) |
| `T <id>` | one generated token |
| `PP <done> <total>` | prompt-processing progress |
| `RESUME <n>` / `REUSED <n>` | prompt-cache tokens resumed / reused |
| `DONE <produced> <prompt_n> <prompt_ms> <decode_ms> <finish> [drafts_accepted drafts_offered reused ...]` | request finished; `finish` is `stop`, `length`, `cancel` or `nonfinite` |
| `ERR <text>` / `FATAL <text>` | request error / process is dying (the HTTP error message is this text) |

## Checking a running server

`frontend/tests/e2e.sh` (fake engine, no GPU) and
`frontend/tests/acceptance-real-engine.sh` exercise this surface end to
end; `bench/bench_two_builds.py` polls `/health` then drives
`/v1/chat/completions` on port 8190. By hand:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"x","messages":[{"role":"user","content":"Say hello"}],"max_tokens":32,"temperature":0}'
```
