# Configuration

Runtime flags and options for the processes you run: the front end
(`unbiased-strata`) and the engines (`strata-poly`, `strata`, `strata-dsv41`,
and the macOS engines). Flags are grouped the way the code is: the front
end's first (identical for every engine), then what engines share, then each
engine's own. Every engine prints its full usage when run without arguments
or with `--help`. The HTTP surface the front end hosts is documented in
[http.md](http.md); the other usage guides are indexed in
[README.md](README.md).

**There is no configuration-file support** - neither the front end nor any
engine reads a config file, and `--config` is not an option. Everything is
command-line flags plus environment variables. In practice:

- Keep the command line in a `.ps1` / `.sh` launcher.
- If you want it as JSON, the bench tool's
  [machine config](../../bench/README.md) is exactly that for
  this pair of binaries: `engine` / `engine_args` / `server` / `server_args`
  / `env` map to the flags and variables below. That file only feeds
  `bench/bench_two_builds.py`; the engine itself never reads it.
- `unbiased-strata` has one structured input file: `--chat-template-kwargs`
  takes a chat-template JSON file (a llama-server option). Everything else
  that names a file (`--expert-profile`, `--draft-vocab-file`,
  `--draft-model`, `--images`, `--mmproj` ...) supplies data, not options.

---

## unbiased-strata (the front end - common to every engine)

```
unbiased-strata --engine <strata|strata-poly|strata-hy4|strata-ik2|strata-inkling|path>
                -m <model> [llama-server options] -- <engine options>
```

The front end owns the HTTP API ([http.md](http.md)); engines are children it
spawns and never expose a port. It adds `--serve` to the engine args itself.

### Engine selection and model

| Flag | Meaning |
|---|---|
| `--engine PATH` | Engine binary. A bare name (`strata-poly`) is looked up beside the front end - so the shipped `build/bin` set works from any working directory, and the arch-120 engine at `bench/builds/<tag>/bin/strata-poly.exe` is just a path. |
| `-m`, `--model FILE` | Vocabulary and chat template come from this file: a GGUF, a [.basalt pack](model-files.md#basalt-packs), or a Hy4 or Inkling `.strata` text checkpoint. For split GGUFs pass shard 1 - the engine opens the other shards from its name. |

### HTTP server and sampling (llama-server options)

`--host`, `--port`, `--api-key`, `--threads-http`, `--temp`, `--top-k`,
`--top-p`, `--min-p`, `--reasoning-format`, `--chat-template-kwargs`,
`--alias` and friends are the standard llama-server options, handled by the
front end's own copy of llama.cpp's server code - `llama-server --help` for
the full list and defaults. Per-request sampling comes from the OpenAI-style
API; these are the defaults.

### Vision (`--mmproj` family)

| Flag | Meaning |
|---|---|
| `--mmproj FILE` | The model's vision projector. `image_url` parts are encoded in this process and handed to the engine (Qwen or Inkling). Runs on the CPU (`--threads N`) unless asked otherwise. |
| `--mmproj-gpu` | Encode on the card instead: ~1 GB of VRAM plus work buffers, taken **before** the engine sizes its expert cache only if the encoder loads first. For cards with room. |
| `--mmproj-swap WORKER` | Encode pictures on the card only while they arrive: the engine's expert cache lends VRAM to the worker (`strata-vision-worker`) and takes it back when idle. Needs `--mmproj` and `--mmproj-swap-vocab`. |
| `--mmproj-swap-vocab FILE` | A GGUF of the model whose vocabulary the worker's llama.cpp reads. |
| `--mmproj-swap-mib N` | VRAM the cache lends (default 1280). |
| `--mmproj-swap-idle S` | Seconds without a picture before the cache takes it back (default 120). |
| `--picture-cache N` | Keep the encoded rows of the last N pictures (default 64, up to 1 GiB) so a chat that resends its pictures every turn encodes each once; 0 turns it off. |

### Engine split

`--` passes everything after it to the engine (with `--serve` added). The
engine sees exactly those flags - which is how
`bench/bench_two_builds.py` builds a working command line.

### Example

```
unbiased-strata --engine strata-poly -m Qwen4-35B-A3B.gguf --port 8080 \
    -- --model Qwen4-35B-A3B.gguf --max-context 32768
```

---

## Engines

The engines this build ships (`build\bin`):

| Engine | Runs | Model input |
|---|---|---|
| `strata-poly` | the everyday CUDA engine: `qwen4exp(_loop)`, `qwen35moe`, `gemma4`, `deepseek4`, `lfm2moe`, `glm5-next`, `bailingmoe3(_loop)` | a GGUF or a [.basalt pack](model-files.md#basalt-packs), read in place (`--model`) |
| `strata` | Qwen3.8-Flash-Next packs only (the first engine, unchanged) | a pack directory (`--pack`) |
| `strata-dsv41` | DeepSeek V4 Flash (`maya-ds4`) | a pack directory (`--pack`) |
| `strata-hy4`, `strata-inkling`, `strata-ik2` | macOS / Metal (and `strata-ik2` on Windows via `build.ps1 inkling`) | a `.strata` text checkpoint |

All of them are driven the same way: the front end spawns them with
`--serve` and speaks a line protocol on stdin/stdout to them
([http.md](http.md#the-engine-line-protocol-not-http)); run bare, they do
one-shot completions and exit. **No engine serves HTTP.**

### Flags shared across the engine serve modes

These exist in the same shape on all three Windows engines; where the
default differs per engine, the table says so. Check `<engine> --help`
before copying a flag sideways - the defaults and a few spellings
(`--tokens` vs `--ids`) are not identical.

| Flag | Meaning (per-engine differences noted) |
|---|---|
| Model input | `strata-poly --model FILE.gguf` (or a [.basalt pack](model-files.md#basalt-packs), read in place); `strata --pack DIR` (plus `--ple-gguf`, which without it *silently skips layer 1's PLE* and changes every number downstream); `strata-dsv41 --pack DIR/maya-ds4`. |
| `--serve` | Long-lived process speaking the line protocol on stdin/stdout (what the front end spawns). Not HTTP. |
| One-shot mode | `strata-poly`/`strata` `--tokens ID,ID,...` (`strata` also `--tokens-file PATH`); `strata-dsv41` `--ids I,J,...`. `--max-new N` caps the answer (default 16 on `strata`). |
| `--max-context N` | Attention-cache capacity. Defaults differ: 8192 (`strata-poly`), 4096 (`strata`). |
| `--expert-profile FILE` | Expert-use counts. `strata-poly`: read to choose the cached experts, written back on exit and by `--serve` after an answer (max every 10 s). `strata`: pre-load a `profile.bin` (see `--expert-profile-save`); `strata-dsv41`: `FILE\|none`. |
| `--prompt-cache N` | Conversation checkpoints for re-reading continuations (default 6 both; ~150 MB RAM each on `strata-poly`, ~118 MB on `strata`). `0` reads from the start. |
| `--prompt-cache-every N` | Extra checkpoint every N fresh prompt tokens (default 2048 `strata-poly`, 16384 `strata`; 0 off). |
| `--conversation-cache-mib N` | RAM budget for parked conversations (default 0 = off), with `-slots N` (default 4), `-min-tokens N` (1024 `strata-poly`, 0 `strata`), `-min-free-mib N` (default 2560). |
| `--batch N` / `--slots N` | Decode N requests together, each with its own sequence and caches (`strata`: 2..8, needs the flag; `strata-poly`: up to 8, default 0 = serial). |
| Sampling (one-shot) | `--temperature F --top-k N --top-p F --seed N` (greedy by default; `strata` names `--greedy` explicitly, `strata-dsv41` has `--n N` for the answer length). |
| `--images FILE` | With the one-shot mode: picture rows as `strata-vision` writes them (`strata` needs `--vision` to accept `GENI` rows while served). |
| `--dump-layers` / `--dump-logits` | Layer checksums / raw logits for debugging and parity work (path vs stderr spelling varies; `strata` has the rich family: `--dump-logits`, `--dump-residual`, `--dump-routing`, ...). |

The front end's `-m` GGUF still supplies the chat template and vocabulary
regardless of engine; engine-side, `strata` also reads the turn tokens
(`--turn-token ID`, default 248045, and `--tail-role-token`).

### strata-poly (the everyday CUDA engine)

```
strata-poly --model FILE.gguf|.basalt (--serve | --tokens ID,ID,... [--max-new N])
```

#### Basics

| Flag | Default | Meaning |
|---|---|---|
| `--serve` | | Serve mode: line protocol on stdin/stdout (the front end spawns this; see [http.md](http.md#the-engine-line-protocol-not-http)). |
| `--tokens ID,...` / `--max-new N` | | One-shot token-id completion. A run `a-b` in the list expands to a,a+1,..,b, so a long prompt is one short token instead of a huge comma list. |
| `--threads N` | ~cores | CPU threads for the experts that are not in VRAM (fewer on a hybrid CPU). |
| `--any-node` | off | On a multi-NUMA PC, let CPU threads run on any node (default: the node whose memory holds most experts). |
| `--version` | | Print version and exit. |

#### VRAM, experts and multi-GPU

| Flag | Default | Meaning |
|---|---|---|
| `--vram-reserve-mib N` | auto | VRAM left free beside the expert cache (min 256). The auto rule keeps a slice of the card whole, sized by the card and by how close free RAM is to the model's size. |
| `--vram-cap-mib N` | off | Treat the card as N MiB whatever it has - keeps the expert split identical run to run (tests). Env: `STRATA_VRAM_CAP_MIB`. Bounds the expert-cache sizing only; dense weights and KV/scratch still add on top. |
| `--vram-budget-mib N` | off | Hard total-VRAM ceiling in MiB, counting context + non-expert allocations: after load the expert cache is trimmed until actual usage is at or under N, so total VRAM (and every benchmark) is repeatable regardless of host load. |
| `--layer-split S` | first card | Spread layers across CUDA devices: `auto` by free VRAM, or first layer of each later card (`20` or `20,30`). See [SECOND_GPU.md](../SECOND_GPU.md). |
| `--expert-swaps N` | 64 | While answering, up to N still-used non-VRAM experts stream in, replacing less-used cached ones; 0 freezes the cache. |
| `--tail-skip N` | 0 | Drop a non-VRAM expert that every token of a window ranks N+1-or-later: faster, answers move a little (setup gives Qwen3.6 `6`). Env: `STRATA_ROUTE_TAIL_SKIP`. |
| `--no-gpu-experts` | off | Every routed expert on the CPU. |
| Env `STRATA_FREEZE_EXPERTS=1` | off | Hold the card/CPU expert split still so the same request reproduces bit for bit (add `--window 1` with guesses on). |

#### Speculative decoding

| Flag | Default | Meaning |
|---|---|---|
| `--window N` | 8 (block 3; GLM 5.3 Flash 4) | Tokens through the model at once while answering: the known one plus guesses that count when right. `1` = no guesses. |
| `--lookup N` | 3 | N-gram suffix lookup over prior repeats; `0` never. |
| `--no-draft` | on | Disable the block drafter entirely. |
| `--draft-model FILE` | none | Same model's file to take the draft block from, when `--model` has none (Gemma 4 assistant, MTP, DFlash). |
| `--draft-vocab N` | 131072 (Qwen3.6, Ornith, Tiel); all (others) | Restrict draft logits to the first N ids. |
| `--draft-vocab-file FILE` | off | Curated little-endian int32 token-id list; overrides the head slice. Env: `STRATA_QWEN4_DRAFT_VOCAB_FILE`. |
| `--draft-head-q4` | off | Pack a planar Q4_0 copy of the draft LM head (lossless; the planar models take it by default). Env: `STRATA_QWEN4_DRAFT_HEAD_Q4=1`. |
| `--loop-count N` | file's | For looped architectures (`bailingmoe3_loop`, `qwen4exp_loop`): override `loop.count` (0 = file's, 1 = single-pass ablation). Env: `STRATA_LOOP_COUNT` (and `LLAMA_LOOP_COUNT`). |

#### Attention caches and CUDA graphs

| Flag | Default | Meaning |
|---|---|---|
| `--kv fmt` | `fp16` | K/V cache format: `fp16`, `q8_0`, `q4_0`, `iq4_nl` (~1.9-3.6x less KV VRAM; 32-value block quants). |
| `--kv-whole` | paged | Whole-context KV in VRAM at load, instead of growing as the conversation does (the expert cache having the rest until then). |
| `--no-graphs` | graphs | Launch kernels one by one instead of replaying per-layer CUDA graphs. |

#### Prompt-read staging (the expert-streaming path)

| Flag | Default | Meaning |
|---|---|---|
| `--prompt-batch N` | 1024 | Prompt tokens read at a time (~1.4 MiB VRAM each). |
| `--stage-mib N` | auto (128 narrow / 2048) | VRAM non-cached experts pass through per batch. |
| `--stage-read-mib N` | auto (-1) | Temporary widening of the staging buffer for multi-batch reads, borrowed from the expert cache. |
| `--stage-ahead N` | 1024 | From N tokens, copy a batch's experts before routing. |
| `--stage-rows N` | 32 | From N tokens, compute streamed experts on the card (`--stage-mib`) with the CPU taking its share; under N all on CPU. `1` = also during answers. |
| `--stage-overlap 0\|1` | 0 | Copy a staging round under the cached experts' kernels. |
| `--mmq-tab 0\|1` | 0 | Launch cached experts in batches of up to 16 wherever their slots lie. |
| `--cpu-share F` | timed | Share of streamed experts the CPU computes meanwhile (0 = none). |

#### Prompt and conversation caches

| Flag | Default | Meaning |
|---|---|---|
| `--prompt-cache N` | 6 (~150 MB RAM each) | Conversation checkpoints kept, for re-reading continuations; `0` reads from the start unless continuing the last token. |
| `--prompt-cache-every N` | 2048 | Checkpoint every N prompt tokens besides the prompt end; 0 none. |
| `--conversation-cache-mib N` | 0 (off) | RAM for parked conversations so several can take turns without re-reading. |
| `--conversation-cache-slots N` | 4 | Parked conversations at most. |
| `--conversation-cache-min-tokens N` | 1024 | Shorter conversations are not parked. |
| `--conversation-cache-min-free-mib N` | 2560 | Park only while this much physical RAM stays free. |

See [PROMPT_CACHE_TAIL.md](../PROMPT_CACHE_TAIL.md) and
[MEMORY_LAYOUT.md](../MEMORY_LAYOUT.md) for the internals.

#### Debug and parity tools

| Flag | Meaning |
|---|---|
| `--dump-layers` | Checksum of every layer's stages to stderr. |
| `--top-probs N` | With `--tokens`: the N most likely ids per step to stderr. |
| `--follow ID,...` | With `--tokens`: force these ids in place of picked ones (for `--top-probs` of the same answer under other settings). |

### strata (Qwen3.8 packs)

```
strata generate --pack DIR --tokens "1,2,3" [options]
```

The first engine (Qwen3.8-Flash-Next only, unchanged from upstream) reads a
**pack** - the directory of shards the setup packs build, with the PLE table
in `--ple-gguf` (mandatory in practice; see the table above). Its help is
long (266 lines) because the engine is a research surface; the groups:

| Group | Representative flags |
|---|---|
| Model input | `--pack DIR`, `--ple-gguf PATH`, `--ple-io direct\|mmap\|ram` (+`--ple-row-cache`, `--ple-inflight`), `--no-ple` (ablation) |
| GPUs | `--gpu LIST` (sets `CUDA_VISIBLE_DEVICES` inside the engine), `--peer-device N` (a second card as adaptive expert-cache tier over P2P), `--expert-cache-device1..3` |
| KV and context | `--kv fp16\|int8\|q4_0\|k8v4`, `--kv-resident N`, `--kv-grow` (+`STRATA_KV_GROW`), `--rope-scaling none\|linear\|yarn` and the YaRN knobs |
| Native paths | `--native SHARD1` (everything at once) or the individual experimental `--native-*` pins (gdn, qsa, router, rope, ...) for A/B |
| Speculation (MTP) | `--spec N`, `--spec-min-p P`, `--mtp-max-t M`, `--suffix-draft N`, `--lookup-chain K`, `--mtp-q4`, `--mtp-draft-vocab FILE`, `--coupled-draft` |
| CPU expert pool | `--pool-workers N`, `--pool-tasks N`, `--pool-affinity`, `--host-core`, `--aux-cpus`, `--no-host-worker`, `--mmap-experts`, `--resident-experts`, `--expert-cache N` (+`--expert-cache-per-layer`), `--adapt-min-gain`, `--adapt-async` |
| Serve extras | the shared cache flags (above) plus `--prompt-cache-tail`, `--prompt-cache-spread`, `--prefill-head-alias`, `--short-read N`, `--turn-token ID`, `--tail-role-token ID`, `--memory-limit-mib N` (+`STRATA_MEMORY_LIMIT_MIB`), `--vram-elastic` (segments + the `VRAM` command, see [VRAM_ELASTIC.md](../VRAM_ELASTIC.md)), `--batch-mtp`, `--batch-groups`, `--pipeline-windows` (see [docs/BACKENDS.md](../BACKENDS.md)), `--control-vector-scaled FILE:SCALE` (per-request `cvec=`) |
| RoPE/prefill batching | `--prefill CHUNK`, `--prefill-pipe R` (+`STRATA_PREFILL_AUTO_MAX`, `STRATA_PREFILL_PIPE`) |
| Measurement | `--gpu-only-full` (the per-token GPU floor), `--graph-only`, `--stage-timing`, `--gpu-stages`, `--stats`, `--spec-follow`, `--window-hashes` (bit-parity fixtures) |
| Debug | `--dump-logits\|residual\|layers\|halves\|routing\|mixed PATH`, `--sync-every-layer`, `--no-token-graph`, `--no-fused-gr`, `--no-pool` |

### strata-dsv41 (DeepSeek V4 Flash, "maya-ds4")

```
maya-ds4 --pack <model>/maya-ds4 (--ids I,J,... [--images FILE] [--n N] | --serve
         | --encode-image FILE.rgb --size WxH --dump-image OUT | --pack-info)
```

Small surface, all of it: `--gpus 0,1,...`, `--tp N` (tensor parallel),
`--max-context N`, `--reserve-mib N`, `--cpu-threads N`,
`--expert-profile FILE|none`, `--no-expert-cache`, `--vram-experts F`,
`--ssd-cache GB` with `--ssd-policy lru|lfu|lfulru`, `--mmap-experts
on|off|auto`, `--prefill-chunk N`, `--dspark on|off|none|auto` with
`--dspark-block N` / `--dspark-conf F` (the DFlash drafter:
[UNSLOTH_Q4.md](../UNSLOTH_Q4.md)-style notes in the README's DFlash
section), `--vision on|off`, `--verbose`, `--n N` (answer length),
`--dump-logits FILE`. Second-GPU notes: [SECOND_GPU.md](../SECOND_GPU.md).

### strata-hy4 / strata-inkling / strata-ik2 (macOS and Inkling)

Not in the Windows CUDA build (`build.ps1 inkling` builds `strata-ik2`).
Flags and launch: [MAC.md](../MAC.md) and the README's Inkling section;
the front end selects their chat handling (`inkling_chat`) and the vision
worker from its side.

---

## Environment variables

### Documented switches (mainly `strata-poly`)

These turn features on or off; the effects column is the README's measured
numbers (the model sections name which models they were measured on). The
`strata` engine's own recognized variables (`STRATA_KV_GROW`,
`STRATA_MEMORY_LIMIT_MIB`, `STRATA_HOST_CORE`, `STRATA_AUX_CPUS`,
`STRATA_PREFILL_AUTO_MAX`, `STRATA_PREFILL_PIPE`, `STRATA_PIPELINE_AUTO`,
`STRATA_BATCH_MTP`, `STRATA_SPEC_COUPLED`) appear beside their flags above.

| Variable | Default | Effect when changed |
|---|---|---|
| `STRATA_QWEN4_TURBO` | on (`=0` off) | Qwen4 fused prefill/decode path: +26-38% decode, 1.9-2.8x prefill. |
| `STRATA_QWEN4_BELL` | on (`=0` off) | Qwen4 Doorbell MoE: +13-14% decode. It falls back to the host by itself when `CUDA_LAUNCH_BLOCKING=1`, because a blocking launch cannot wait for the host to answer a ring. |
| `STRATA_POLY_BELL` | off (`=1` on) | Doorbell MoE on other models (GLM 5.2). |
| `STRATA_POLY_BELL_MULTI` | on (`=0` off) | Multi-tile doorbell variant (with `--batch`). |
| `CUDA_LAUNCH_BLOCKING` | unset (`=1` debug) | Not a STRATA switch - CUDA's own. A blocking launch waits inside every launch, so the engines switch off the async handshakes the host cannot answer from one: strata-poly's Qwen4 doorbell falls back to host-routed experts (the engine still answers, slower), and the `strata` engine's verify windows cannot run (it warns and runs without them). Debugging only: it serializes every kernel. |
| `STRATA_QSA_V3` | on sm_80+ (`=0` off) | QSA tensor-core prefill: +13% at 16k. |
| `STRATA_GDN_MMA` | on (`=0` off) | GDN tensor-core prefill: +5-6% at 4k. |
| `STRATA_POLY_MOE_FUSED` | Qwen4 only (`=1` widens) | Fused MoE: +2-3% decode, but it moves numbers on Ling/WebBrain (~1%), so it stays off there. |
| `STRATA_POLY_STAGED_TILES` | opt-in (`=1`) | Staged-tile expert path (on by default for the DSpark drafter). |
| `STRATA_GDN_PROMPT_KERNEL` | opt-in (`=1`) | Faster GDN prompt kernel (README: off - "+1% or less, or slower decode"). |
| `STRATA_CPU_CCD_LOCAL` | opt-in (`=1`) | CCD-local CPU threads. |
| `STRATA_VRAM_CAP_MIB` | unset | Same as `--vram-cap-mib`. |
| `STRATA_ROUTE_TAIL_SKIP` | unset | Same as `--tail-skip`. |
| `STRATA_FREEZE_EXPERTS` | off (`=1`) | Freeze the expert split for bit-exact reruns. |
| `STRATA_LOOP_COUNT` | unset | Same as `--loop-count`. |
| `STRATA_QWEN4_DRAFT_VOCAB_FILE` | unset | Same as `--draft-vocab-file`. |
| `STRATA_QWEN4_DRAFT_HEAD_Q4` | unset (`=1`) | Same as `--draft-head-q4`. |
| `STRATA_DFLASH_PASS` | 2 (`=1`) | DFlash drafter: one pass instead of two. |
| `STRATA_DFLASH_BRANCH` | on (`=0`) | DFlash static-tree branch. |
| `STRATA_DFLASH_PLE` | on (`=0`) | DFlash PLE-hinted context. |
| `STRATA_DF_QB_Q4` | on (`=0`) | DFlash packed-Q4 Q broadcast. |
| `STRATA_DFLASH_BLOCK` | off (`=1`) | DFlash block-wise draft loop. |
| `STRATA_DF_PDL` | on (`=0`) | DFlash programmatic dependent launch. |
| `STRATA_POLY_CARDS` | all visible | GPU selection on the HIP build (`STRATA_POLY_CARDS=1,2`). |

### Kernel-path and diagnostic knobs

The remaining ~150 `STRATA_*` variables are A/B toggles for individual
kernel paths (attention variants, fusion points, quant kernels), allocator
knobs (`STRATA_ARENA_*`), ISA forcing (`STRATA_FORCE_ISA`,
`STRATA_FORCE_AVX2`), architecture emulation (`STRATA_EMULATE_CC`), timing
and NaN debugging (`STRATA_COMMIT_TIMING`, `STRATA_DBG_NAN`, ...) and
per-arch workarounds (`STRATA_GFX906_*`, `STRATA_GFX1151_DEFAULTS`, ...).
They are stable enough to exist but not documented because their right value
depends on what you are measuring. Two rules of thumb: a knob whose name
matches a README table entry is a feature switch (the table above is those);
everything else belongs in a
[build-vs-build benchmark](develop.md) before you trust it.

To enumerate what this build recognizes:

```powershell
Select-String -Path src\poly\*,src\core\*,src\kernels\* -Pattern 'getenv\("(STRATA_[A-Z_0-9]+)"' -AllMatches
```

```bash
grep -rhoP 'getenv\("\KSTRATA_[A-Z_0-9]+' src | sort -u
```

---

## Launch examples

Single-GPU Qwen4-35B, 32k context, served (what the bench runs, apart from
its own fixed port):

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly -m Qwen4-35B-A3B-00001-of-00002.gguf \
    --host 127.0.0.1 --port 8080 `
    -- --model Qwen4-35B-A3B-00001-of-00002.gguf --max-context 32768 --serve
```

The same with the doorbell path off (a workaround for one consumer-Blackwell
crash, not a normal tuning knob):

```powershell
$env:STRATA_QWEN4_BELL = "0"
.\build\bin\unbiased-strata.exe --engine strata-poly -m Qwen4-35B-A3B-00001-of-00002.gguf \
    -- --model Qwen4-35B-A3B-00001-of-00002.gguf --max-context 32768 --serve
```

AMD HIP, two cards (from the README's AMD section):

```bash
STRATA_POLY_CARDS=1,2 STRATA_POLY_HALVES=1 build/bin/unbiased-strata \
    --engine strata-poly -m model.gguf -- --model model.gguf --serve
```
