# Model files

The file formats this build reads, what each is for, and the limits of each.
A model is usually one of two shapes: a GGUF (often split into shards) or a
[.basalt pack](#basalt-packs) - one file holding everything. The front end
takes the file with `-m` and `strata-poly` with `--model`, the same path on
both halves of the command line; the other engines take their own input
(the table below).

| Format | Read by | Limits |
|---|---|---|
| `.gguf` (one file or split shards) | `strata-poly --model`, front end `-m`; `strata --native` / `--ple-gguf` | The everyday format - see [GGUF](#gguf). Vision (`--mmproj`) needs a GGUF model file. |
| `.basalt` pack (v1/v2/v3, single file or parts) | `strata-poly --model`, front end `-m` | Text serving; vision and a `dflash2` drafter read from the pack. `experts.layout` v5 to v8. Details below. |
| `.strata` text checkpoint (Hy4, Inkling) | front end `-m` (vocabulary and chat template), the macOS / Inkling engines for the weights | Not a `strata-poly` input. |
| pack directory | `strata --pack DIR`, `strata-dsv41 --pack DIR/maya-ds4` | Those engines' own format, not a file. |
| `safetensors` | Nothing serves from one | Not a serving format: it is what the converters take (DFlash drafters, MTP runtime directories, embedding packs) and what `strata-ik2 --draft` reads for its MTP drafter. Convert first - see [Drafter files](#drafter-files). |

## GGUF

The everyday format: `strata-poly --model FILE.gguf`, the front end's `-m`
pointing at the same file. It is read in place like a pack - no extract, no
temp file - and it is what vision needs: `--mmproj` checks the projector
against a GGUF model file.

A model too large for one GGUF comes as `-00001-of-0000N.gguf` shards. Pass
**shard 1** everywhere (`-m` and `--model`): it carries the metadata, and
the engines open the later shards from its name. Shard 1 of a split model
may hold no tensors at all (Unsloth's UD-Q4_K_XL keeps the embedding, the
output head and the PLE table in shard 2); that is normal, not a broken
download. A shard missing, renamed into another model's family, or whose
tensor directory does not add up to `split.tensors.count` is refused at
open.

## .basalt packs

A `.basalt` pack is one file (or a few) holding everything a model runs
from: the tokenizer files, the dense weights, the routed experts, the rest
of the source GGUF's tensors, and the source GGUF's metadata as JSON. It is
[basalt](https://github.com/jesdga95/basalt)'s model-file format; the
authoritative layout is basalt's `include/basalt/core/model_format.hpp`.
`strata-poly` and the front end read packs **in place** - the file is memory
mapped, nothing is extracted or copied to a temp file, so a 37 GB pack loads
the same way a 37 GB split GGUF does, without the disk the extract would
need.

### Running one

Exactly like a GGUF - the pack path goes wherever the model file goes, both
halves of the command line:

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m Qwen4-35B-A3B-UD-Q4_K_XL.basalt `
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 8080 `
  -- --model Qwen4-35B-A3B-UD-Q4_K_XL.basalt `
     --max-context 32768
```

The engine alone, one-shot, works the same:

```powershell
.\build\bin\strata-poly.exe --model Qwen4-35B-A3B-UD-Q4_K_XL.basalt `
  --tokens 1,2,3 --max-new 64
```

The front end takes the vocabulary and the chat template from the pack's
`meta` section (the source GGUF's `tokenizer.*` and `general.*` keys, JSON);
the engine takes the weights, the architecture and every hyperparameter from
the same place. There is no separate GGUF to keep in sync - one file is the
model.

### Versions and parts

| Version | Shape | Notes |
|---|---|---|
| 1 | one file | The container is the version 2 one; a version 1 pack additionally carries a `profile` section and `sampling` / `profile` / `hc8` / converter records in its meta. Those are the converter's, not the engine's: they are read and ignored. |
| 2 | one file | The everyday format: packs that fit one file are written version 2. |
| 3 | one file or parts | A pack too large for one file comes in parts; see below. A version 3 pack that fits one file reads the same as a version 2 one. |

Anything else (version 0, 4, ...) is refused by name. A file without the
`BASALTMF` magic is not a pack at all and the GGUF paths stay in charge.

### Packs in parts

A pack that does not fit one file is `NAME-01.basalt`, `NAME-02.basalt`, ...
(versions 1 and 2 never split; Hugging Face's 500 GB file cap is why parts
exist at all). Part 1 holds the whole section table - every section names the
part holding it - and a table of the other parts (size, pack id). **Pass part
1 to both `-m` and `--model`**; the engine finds the rest by turning the
trailing `-01` into `-02`, `-03`, ... in the same folder:

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m BigModel-01.basalt --port 8080 `
  -- --model BigModel-01.basalt --max-context 32768
```

Giving part 2 or later is refused: the engine takes part 1, the `-01` file.
At open the engine checks each sibling: it exists, it is version 3, it
carries this pack's pack id (a part of another pack is refused, not mixed
in), it is not truncated, and its own section table agrees with part 1's. A
section is never split across files, so every tensor and expert blob lives
wholly inside one part; the parts are mapped together and read as one model.

### What works, what does not

| | |
|---|---|
| Text serving | Yes - chat/completions, the one-shot `--tokens`, batching, the expert cache and streaming, prompt and conversation caches: every `strata-poly` flag behaves as it does on a GGUF. The pack's experts are read from the file like any other tensor source. |
| Architectures | Whatever `strata-poly` supports, as far as the pack's `meta.gguf_kv` carries the keys - tested end to end with `qwen4exp` (Qwen4-35B-A3B). The pack's `general.architecture` picks the model family, as in a GGUF. |
| Expert layouts | `experts.layout` v5 to v8. v5 is the GGUF-converted packs (each layer's experts as `[gate \| up \| down]` blobs); v6 is v5's columns for NVFP4 blobs (which end in a 16-byte FP32 tail); v7 adds a sixth column, the up rows' type, for layers whose gate and up differ; v8 stores per-expert records so a mixed-rate pack packs each expert tight. A layout the reader does not handle is refused by name rather than misread. |
| Vision | A pack carries its projector as a whole GGUF in `vision/mmproj`. `--mmproj` with a pack reads the two projector keys from that mapping in place and writes the section to a temp file once for the encoder (removed at shutdown), so pictures work from a pack. |
| MTP / draft models | A pack may carry its own drafter: an `mtp/dense` draft layer (its `mtp/dense.index` tensors) or a `dflash2` block drafter (`meta.dflash2` plus the `dflash2` section). `qwen4exp` wires both - the mtp layer drafts on the host from `fc_embedding`/`fc_hidden` scored by the main head, the dflash2 block from its tensor table - so `--draft-model` can point at the pack itself. A pack with neither still needs a separate file - see [Drafter files](#drafter-files). |

### What is refused, and why

Every refusal names the file and the bytes that did not add up: a version
this reader does not handle, a bad magic, a truncated file or part, a missing
sibling, a part of another pack, a part whose table disagrees with part 1's,
a tensor whose listed offset or size does not fit its section, an expert
layout that overlaps or does not total what its header says. A pack that
opens is a pack whose every byte accounted for.

### Checking one

```powershell
# the reader's view of a pack: sections, tensors, metadata, expert layers
.\build\bin\basalt_reader_test.exe --real Qwen4-35B-A3B-UD-Q4_K_XL.basalt

# end to end: the engine loads the pack in place and answers, then the front
# end serves it over HTTP and answers a chat completion (needs the GPU free -
# unload whatever else is loaded first)
python tools\test_basalt_pack.py --pack Qwen4-35B-A3B-UD-Q4_K_XL.basalt
```

`basalt_reader_test` without `--real` runs the same reader against synthetic
packs (every version, parts, and each refusal above) - no model, no GPU.

## Drafter files

Speculative decoding drafts ahead of the target model; what the drafter
reads depends on the engine and the model family.

### `strata-poly`

The draft block is one more block after the model's own, and it belongs to
the model rather than to any one file: a file that carries it uses its own,
a file that leaves it out takes it from `--draft-model FILE` - any file
`strata-poly` opens (a GGUF, split shards included, or a `.basalt` pack).
Three shapes, by family:

| Family | `--draft-model` file | What it must carry |
|---|---|---|
| Qwen4 (`qwen4exp`) MTP | Another file of the same model | The model's `nextn` block: `blk.N.nextn.eh_proj.weight` (the probe), plus `enorm` / `hnorm` / `hc_head_norm` / `hc_head_down` / `hc_head_up`. The block's router must be this model's (`[embedding_length, expert_count]`); a block from another model is refused. A block that brings its own token table or output matrix is not run. |
| Gemma 4 | The assistant model, its own file | `general.architecture = "gemma4-assistant"` with the `gemma4-assistant.*` keys; its `embedding_length_out` must equal the model's width and its sliding window and head pattern the model's. |
| BailingMoe 3 | A standalone DFlash GGUF | `general.architecture = "dflash"` with the `dflash.*` keys (`block_count`, `block_size`, `mask_token_id`, `target_layer_ids`, ...) and the `dflash.fc` / `dflash.hidden_norm` / `dflash.output_norm` / `dflash.blk.*` tensors. Convert a Hugging Face DFlash / UBTree `safetensors` checkpoint with `python tools\convert_dflash_gguf.py --src DIR --out dflash.gguf`. |

Two more drafter files, family-independent:

- `--draft-vocab-file FILE` - the draft head's token subset as a raw
  little-endian **int32 token-id list** (a curated vocabulary, e.g. ~106k
  EN+CJK ids); range and uniqueness are validated, and it overrides the
  default head slice (`--draft-vocab N`).
- `--draft-head-q4` - no file: packs a planar Q4_0 copy of the draft LM head
  in memory (lossless; the planar models take it by default). Env
  `STRATA_QWEN4_DRAFT_HEAD_Q4=1`.

### `strata` (Qwen3.8)

MTP drafting reads a **runtime directory**, not the model file:

```powershell
python tools\mtp_rt.py --gguf mtp-q2_0.gguf --out mtp-rt
strata ... --mtp mtp-rt --spec 6
```

`tools\mtp_rt.py` builds the directory from the packed MTP GGUF:
`experts.bin` (the routed experts in the engine's blob layout), `dense.bin`
+ `dense.txt` (the projections as Q8_0, the hyper-connection and router
weights BF16, the norms F32). `--mtp-draft-vocab FILE` takes the draft
head's token subset from FILE instead of the directory's `draft_vocab.bin`.

### `strata-ik2`

`--draft mtp.safetensors` - the official Inkling 2 checkpoint's DSpark MTP
file, BF16 `safetensors`, read directly (no conversion). One GPU only, and
the target's output head must be FP16 or planar Q8_0.