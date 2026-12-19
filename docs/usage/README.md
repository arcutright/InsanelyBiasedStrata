# Usage

How to build, configure, talk to and benchmark the engines. For an overview
of the project itself, see the [main README](../../README.md); deeper design
notes and measurements live in the parent [docs/](../) directory.

| Guide | What it covers |
|---|---|
| [build.md](build.md) | Building from source on Windows + CUDA (`build.ps1`, toolkit and CUDA-arch auto-detection, `BUILDINFO.json` provenance), Linux + CUDA (`make`), macOS (Metal), and AMD/Intel - and why you should compile for your GPU's own CUDA architecture, with measured numbers. |
| [configuration.md](configuration.md) | Every runtime flag and option, grouped by process: the front end (`unbiased-strata`, common to all engines), what engines share, and each engine's own (`strata-poly`, `strata`, `strata-dsv41`, macOS engines); the `STRATA_*` environment switches with their defaults and measured effects. There are no configuration files - this says what to use instead. |
| [http.md](http.md) | The web API: every endpoint the server hosts (health, models, props, chat, completions, tokenize), what differs per engine, and the stdin/stdout line protocol the engines themselves speak instead of HTTP. |
| [model-files.md](model-files.md) | The model file formats and their limits: GGUF (one file or split shards), `.basalt` packs (versions 1-3, packs in parts, read in place with no extracts, text-only), `.strata` text checkpoints, pack directories - and safetensors, which nothing serves from but the converters and drafters take. Includes the drafter files each engine reads and their expected formats. |
| [develop.md](develop.md) | The bench-builds workflow: snapshot two builds (`tools/archive-build.ps1`), measure them against each other with `bench/bench_two_builds.py` (interleaved rounds, medians) and read the table honestly - what to commit and what is noise. |

Quick paths:

- First time on a Windows + NVIDIA box: [build.md](build.md#build-on-windows--cuda),
  then the Quick Start in the [main README](../../README.md).
- Something runs but slowly: check the architecture note in
  [build.md](build.md#which-cuda-architecture-to-build-for), then the
  switches in [configuration.md](configuration.md#documented-switches-mainly-strata-poly).
- Writing a client: [http.md](http.md#the-surface-in-one-table).

## Launch examples

Two real servers and a client check that works for either. The front end
owns the port either way ([http.md](http.md#who-hosts-it)); only the
`--engine` half of the command line changes.

### Qwen4-35B-A3B (`strata-poly`)

This model comes as a split GGUF: pass shard 1 to both the front end and
the engine - the engine opens shard 2 from the file name.

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 8080 `
  -- --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
     --max-context 32768
```

For vision, MTP drafting and the tuned `--kv q8_0` recipe, see the Quick
Start in the [main README](../../README.md); all flags in
[configuration.md](configuration.md#strata-poly-the-everyday-cuda-engine).

The same model as a [.basalt pack](model-files.md#basalt-packs) - one file
holding the weights, the experts, the tokenizer and the metadata, read in
place with no extracts - takes the same command line with the pack path in
both places:

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m Qwen4-35B-A3B-UD-Q4_K_XL.basalt --port 8080 `
  -- --model Qwen4-35B-A3B-UD-Q4_K_XL.basalt --max-context 32768
```

### Qwen3.8-Flash-Next (`strata`)

The pack engine takes the pack directory, the model's shard 1 for its
native path, and shard 2 as the PLE table (`--ple-gguf`) - without shard 2
layer 1's PLE is silently skipped, so always pass it.

```bash
build/bin/unbiased-strata --engine build/bin/strata \
  -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --alias qwen3.8-flash-next --host 127.0.0.1 --port 8080 \
  -- --pack pack-iq3-xxs \
     --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
     --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
     --max-context 32768
```

The main README's Qwen3.8 section has the full tuned line (expert profile
and cache, MTP `--spec`, `--kv int8` + `--kv-resident` for a 24 GB card).

### Testing that a server works

Wait for the engine to load - `/health` answers 503 until it is ready (the
first model load takes up to a couple of minutes), then both servers answer
the same API:

```bash
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:8080/health          # {"status":"ok","loaded":true,...}
curl -s http://127.0.0.1:8080/v1/models       # the model's id
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "qwen4-35b-a3b",
       "messages": [{"role": "user", "content": "Reply with exactly: hello"}],
       "max_tokens": 8, "temperature": 0}'
```

`model` may be the `--alias`; a chat answer that echoes `hello` means the
engine produced tokens through the whole path. Point the same requests at
the `strata` server's port to check that one. Endpoint details:
[http.md](http.md#the-surface-in-one-table).
