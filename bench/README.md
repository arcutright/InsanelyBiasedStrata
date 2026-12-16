# what is this

Note from a human. This folder contained the detailed logs from Strata; PolyStrata; and UnbiasedStrata's implementations being checked against each other and llama-server.

It has been slimmed down only to reusable scripts.

## Compare performance across builds

`bench_two_builds.py` measures two or more builds of this engine against each other - same
machine, same model, same prompts, interleaved rounds with medians over rounds (the llama.cpp
side of `bench_vs_llama.py` is replaced by build-vs-build, so the summary says which checkout
and which CUDA archs every number came from).  Two engines cannot hold the GPU at once, so
stop any other server first; the bench owns port 8190.

1. **Build.** `..\build.ps1 poly` compiles for the installed GPU's CUDA arch (auto-detected,
   override with `-CudaArchs 89` / `"89;120"`) and stamps `build\bin\BUILDINFO.json` with the
   git commit, dirty flag, archs and nvcc used.
2. **Snapshot each build** so later checkouts do not overwrite it:

   ```powershell
   .\..\tools\archive-build.ps1                      # -> bench\builds\<commit>[_dirty]_cuda-<archs>\bin
   .\..\tools\archive-build.ps1 -Name ab-89          # or an explicit tag
   ```

3. **Write a machine config**: copy `machine.example.json`, point `model` (and the engine's
   `--model`) at your GGUF, and adjust `engine_args` / `server_args` (`strata-poly --help`
   lists the engine flags).  A committed local copy with real paths should stay out of git.
4. **Prompts**: `test-prompts\prompt-4k.txt` and `prompt-32k.txt` are ready-made corpora of
   self-contained HumanEval-style problems (regenerate with `python test-prompts\make_prompts.py`).
   Any files with those two names work via `--prompt-dir DIR`; the old `bench_vs_llama.py
   prompts` tokenizer-built files also still work.
5. **Run and summarize** (tags are the bin folder names; use `--dry-run` first to see the
   exact server commands):

   ```powershell
   python bench_two_builds.py run --machine my-machine.json `
     --build ..\build\bin --build builds\9c54bbf_cuda-89\bin `
     --out out\arch-ab --prompt-dir test-prompts --rounds 2
   python bench_two_builds.py summary --out out\arch-ab
   ```

   `summary` prints one table row per build/cell/temp with prompt and decode tok/s, TTFT,
   draft acceptance, VRAM/RSS peaks, and the ratio to the `--baseline` build (default: the
   alphabetically first).  A first smoke pass with `--cells 4k --rounds 1` is worthwhile:
   a build made for a foreign CUDA arch pays a driver JIT at first load, which shows up as
   a long `load_s` before any kernel is measured.
