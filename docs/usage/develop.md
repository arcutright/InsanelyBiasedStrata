# Develop

How to demonstrate a speedup (or catch a regression) with the build-comparison
workflow developed for this repo: build the engine twice, snapshot both, and
let `bench/bench_two_builds.py` measure them against each other on the same
machine, model and prompts. See also [build.md](build.md) for how the builds
are made and why the CUDA arch matters, and
[bench/README.md](../../bench/README.md) for the tool reference.

## The shape of the comparison

Every measurement is a *snapshot*: `build\bin` copied under `bench\builds\`
with a folder name (and `BUILDINFO.json`) that records the commit, dirty
flag, CUDA archs and nvcc it came from. A comparison is then just "these
snapshots, interleaved rounds, medians", so results always say which binary
produced which number. Typical pairs to compare:

- two CUDA archs (`-CudaArchs 89` vs the auto-detected native arch)
- two CUDA toolkits (`-CudaToolkitDir` / `CUDA_PATH`)
- the tree at two commits (before/after a kernel change)

## Build and snapshot both variants

For anything that needs a fresh tree (an older commit, a branch), do it in a
git worktree or a second clone so both sources exist at once; for switch-only
variants, rebuild in place and snapshot in between. Windows:

```powershell
# variant A
.\build.ps1 poly -CudaArchs 89
.\tools\archive-build.ps1                     # -> bench\builds\<commit>[_dirty]_cuda-89
# variant B
.\build.ps1 poly                              # arch auto-detects again
.\tools\archive-build.ps1                     # -> bench\builds\<commit>[_dirty]_cuda-120
```

`archive-build.ps1` refuses to overwrite an existing tag (`-Name` for an
explicit one, `-Force` to replace). The `dirty` suffix means the tree had
uncommitted changes - commit the experiment when the result matters. On Linux
the same snapshots work with a plain `Copy-Item`/`cp -r` of `build/bin` into
`bench/builds/<tag>/bin` after each `make build CUDA_ARCHS=...`.

## Machine config and prompts

Copy `bench\machine.example.json` and point `model` (and the engine's
`--model`) at the GGUF you will actually serve; `engine_args` / `server_args`
/ `env` as the engine needs (`strata-poly --help` for flags, and the
README's switches for the `env` values). Prompts: `bench\test-prompts\` ships
`prompt-4k.txt` and `prompt-32k.txt` (regenerate with
`python bench\test-prompts\make_prompts.py`), or pass `--prompt-dir` to any
folder holding those two filenames.

## Run the comparison

The GPU is exclusive - stop whatever else serves from it first - and port 8190
must be free. `--dry-run` first prints the exact server commands:

```powershell
python bench\bench_two_builds.py run --machine bench\my-machine.json `
  --build bench\builds\<tagA>\bin --build bench\builds\<tagB>\bin `
  --out bench\out\my-comparison --prompt-dir bench\test-prompts --rounds 2
python bench\bench_two_builds.py summary --out bench\out\my-comparison
```

A run prints a narration (`launching server` -> load heartbeats ->
`server ready` -> per-cell lines) and keeps a per-server log; a failed round
prints the server's error message and the log tail instead of dying quietly.

## Reading the numbers

`summary` groups by build/cell/temp: `n` (samples), prompt tok/s, decode
tok/s, TTFT, draft acceptance, VRAM/RSS peaks, and the ratio to the baseline
(`--baseline <tag>`; default alphabetically first). What is safe to claim:

- **medians over at least a couple of rounds**, never a single line. Rounds
  alternate the build order on purpose.
- **prefill differences are real** when `n >= 4` (the 4k cell does 2 reps x 2
  temps per round); **32k and decode rows are n=2** - treat small deltas
  there as noise, or raise `--rounds` / narrow with `--cells` / `--temps`.
- **draft acceptance differences confound decode**: two builds with different
  acceptance rates are not measuring the same number of forward passes.

Two traps from experience: a build for a foreign CUDA arch shows a long
`load_s` (driver JIT at startup, not a kernel result), and a CUDA error
poisons the whole CUDA context afterwards, so read the *first* error line in
a round, not the last. `cuobjdump -lelf <exe> | grep sm_` shows what the
binary was really compiled for if in doubt.
