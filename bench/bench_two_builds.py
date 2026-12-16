#!/usr/bin/env python3
"""Two-builds comparison of UnbiasedStrata (bench_vs_llama.py with the llama.cpp side dropped).

Instead of comparing against llama-server, every config is a build of this engine: a bin
directory as produced by build.ps1 (build/bin, or a bench/builds/<...>/bin archived by
tools/archive-build.ps1).  One ROUND runs every build once (start, warm-up, cells, stop)
and rounds alternate the build order; two engines cannot hold the GPU together, so like in
bench_vs_llama.py the caller holds the machine's GPU lock and processes stop by PID only.
Each build dir should carry the BUILDINFO.json that build.ps1 writes (git commit, dirty
flag, CUDA archs) so the summary table says which checkout and which kernels each number
came from.  Typical use: same commit built with different -CudaArchs or -CudaToolkitDir.

    python bench_two_builds.py run --build build/bin --build bench/builds/abc1234_cuda-120/bin \
           --machine machine.json --out OUT [--rounds N] [--builds tagA,tagB] [--cells 4k,32k] \
           [--temps 0.0] [--prompt-dir DIR] [--dry-run]
    python bench_two_builds.py summary --out OUT [--baseline tagA]

machine.json: {"model": "path/to/model.gguf", "engine": "strata-poly",
               "engine_args": ["--model", "...", "--max-context", "32768"],
               "server_args": ["-ngl", "99"], "cwd": "optional working directory"}
  "engine" may be a bare name (resolved beside the frontend, i.e. inside the build dir) or a path.
  "engine_args" defaults to ["--model", model]; they go after the "--" (the frontend adds --serve).
  Like the README examples the model path is passed twice: the frontend's -m and the engine's.

Prompts are the prompt-4k.txt / prompt-32k.txt files that bench_vs_llama.py prompts builds
(looked up in --prompt-dir, default --out).  Port 8190 must be free; one server runs at a time.
"""
import argparse, json, os, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

import psutil

EXE = "unbiased-strata.exe" if os.name == "nt" else "unbiased-strata"
CELLS = [("4k", 4000, 2), ("32k", 32000, 1)]       # (name, prompt tokens, reps per round)
PORT = 8190


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        # The server's error body is the only place a failed task's real reason (an engine
        # kernel error, a bad sampler value) ever appears; never swallow it into a bare 500.
        detail = e.read().decode("utf-8", "replace")[:400].strip() or e.reason
        raise RuntimeError("HTTP %d from %s: %s" % (e.code, url, detail)) from None


def vram_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return int(out[0])
    except Exception:
        return -1


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop, self.vram, self.rss, self.sysused = pid, False, 0, 0, 0

    def run(self):
        while not self.stop:
            self.vram = max(self.vram, vram_used_mib())
            try:
                p = psutil.Process(self.pid)
                self.rss = max(self.rss, sum(c.memory_info().rss for c in [p] + p.children(recursive=True)))
            except psutil.Error:
                pass
            self.sysused = max(self.sysused, psutil.virtual_memory().used)
            time.sleep(1.0)


def load_build_info(bdir):
    p = Path(bdir) / "BUILDINFO.json"
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def make_tag(bdir, taken):
    """Label a build by its dir name; on collision the parent dir is prepended (bin -> build_bin)."""
    parts = Path(bdir).resolve().parts
    tag = parts[-1]
    i = -2
    while tag in taken and -i <= len(parts):
        tag = parts[i] + "_" + tag
        i -= 1
    taken.add(tag)
    return tag


class Engine:
    def __init__(self, machine, bdir, tag):
        self.m, self.bdir, self.tag = machine, Path(bdir).resolve(), tag
        self.info = load_build_info(self.bdir)
        self.proc, self.log = None, None

    def command(self):
        exe = self.bdir / EXE
        if not exe.exists():
            raise SystemExit("no %s in %s" % (EXE, self.bdir))
        m = self.m
        cmd = [str(exe), "--engine", m.get("engine", "strata-poly"), "-m", m["model"],
               "--host", "127.0.0.1", "--port", str(PORT)] + m.get("server_args", [])
        return cmd + ["--"] + (m.get("engine_args") or ["--model", m["model"]])

    def start(self, out):
        self.base_vram, self.base_used = vram_used_mib(), psutil.virtual_memory().used
        cmd = self.command()
        self.cmdline = " ".join(cmd)
        self.log = open(Path(out) / ("server-%s-%d.log" % (self.tag, int(time.time()))), "w", encoding="utf-8")
        env = dict(os.environ, **(self.m.get("env") or {}))
        env.setdefault("PYTHONIOENCODING", "utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     cwd=self.m.get("cwd") or str(self.bdir))
        print("[%s] launching server (pid %d); model load can take minutes, log: %s"
              % (self.tag, self.proc.pid, Path(self.log.name).name), flush=True)
        self.t0 = time.time()
        self.sampler = Sampler(self.proc.pid)
        self.sampler.start()
        health = "http://127.0.0.1:%d/health" % PORT
        next_report, loaded_seen = 30.0, False
        while time.time() - self.t0 < 1500:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited rc=%s (see %s)" % (self.proc.returncode, self.log.name))
            el = time.time() - self.t0
            if el > next_report:
                print("[%s] still waiting for the server... %.0f s (health said '%s')"
                      % (self.tag, el, "loading" if not loaded_seen else "not ok yet"), flush=True)
                next_report += 30
            try:
                r = http(health, timeout=5)
                if r.get("status", "ok") == "ok":
                    break
                loaded_seen = True
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("server not ready in 1500 s")
        self.load_s = time.time() - self.t0
        print("[%s] server ready in %.1f s" % (self.tag, self.load_s), flush=True)

    def stop(self):
        if self.proc:
            self.sampler.stop = True
            try:
                p = psutil.Process(self.proc.pid)
                kids = p.children(recursive=True)
                for c in kids + [p]:
                    try:
                        c.terminate()
                    except psutil.Error:
                        pass
                psutil.wait_procs(kids + [p], timeout=30)
                for c in kids + [p]:
                    try:
                        if c.is_running():
                            c.kill()
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            self.log.close()
            self.proc = None
            time.sleep(5)

    def chat(self, prompt, temp, max_tokens=256, seed=1):
        body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": temp, "top_k": 20, "top_p": 0.95, "seed": seed, "stream": False,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        if temp == 0:
            body.pop("top_p"), body.pop("top_k")
        t = time.time()
        r = http("http://127.0.0.1:%d/v1/chat/completions" % PORT, body)
        wall = time.time() - t
        tm = r.get("timings") or {}
        u = r.get("usage") or {}
        return {"wall_s": round(wall, 2), "prompt_n": tm.get("prompt_n", u.get("prompt_tokens")),
                "prompt_ms": tm.get("prompt_ms"), "prompt_tps": tm.get("prompt_per_second"),
                "pred_n": tm.get("predicted_n", u.get("completion_tokens")), "pred_tps": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                "text": (r["choices"][0]["message"].get("content") or "")}


def cmd_run(a):
    m = json.load(open(a.machine, encoding="utf-8-sig"))
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    taken = set()
    all_builds = [(make_tag(b, taken), b) for b in a.build]
    sel = a.builds.split(",") if a.builds else None
    builds = [(t, b) for t, b in all_builds if not sel or t in sel]
    if len(builds) < 2 and not a.dry_run:
        raise SystemExit("pass at least two --build directories (this bench compares builds of one engine)")
    cells = [c for c in CELLS if not a.cells or c[0] in a.cells.split(",")]
    temps = [float(x) for x in a.temps.split(",")]
    pdir = Path(a.prompt_dir or a.out)
    prompts = {}
    if not a.dry_run:
        for cname, _, _ in cells:
            f = pdir / ("prompt-%s.txt" % cname)
            if not f.exists():
                raise SystemExit("missing prompt file %s (create it with bench_vs_llama.py prompts)" % f)
            prompts[cname] = f.read_text(encoding="utf-8")

    meta = {t: {"dir": str(Path(b).resolve()), "info": load_build_info(b)} for t, b in builds}
    if a.dry_run:
        for t, b in builds:
            print("%s: %s" % (t, " ".join(Engine(m, b, t).command())))
        return
    (out / "builds.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    for rnd in range(a.start_round, a.start_round + a.rounds):
        order = builds if rnd % 2 == 0 else builds[::-1]
        print("\n=== round %d of %d: %s ===" % (rnd - a.start_round + 1, a.rounds,
              " then ".join(t for t, _ in order)), flush=True)
        for tag, bdir in order:
            eng = Engine(m, bdir, tag)
            rec_path = out / "raw" / ("%s.jsonl" % tag)
            try:
                eng.start(str(out))
                print("[%s] warm-up: tiny chat, then a long-prompt prefill (exercises the streaming paths)" % tag,
                      flush=True)
                eng.chat("Say hello.", 0.0, 16)                              # warm-up, discarded
                eng.chat(prompts["4k"][:6000] if "4k" in prompts else "hi", 0.0, 32)
                for cname, n, reps in cells:
                    for t in temps:
                        print("[%s] cell %s temp %.1f x%d" % (tag, cname, t, reps), flush=True)
                        for k in range(reps):
                            nonce = "[bench %s r%d %s t%.1f k%d %d]\n" % (tag, rnd, cname, t, k, time.time())
                            r = eng.chat(nonce + prompts[cname] + "\n\nSummarize the text above in three sentences.", t)
                            r.update(build=tag, round=rnd, cell=cname, temp=t, rep=k,
                                     commit=eng.info.get("git_short"), dirty=eng.info.get("dirty"),
                                     vram_peak_mib=eng.sampler.vram, vram_base_mib=eng.base_vram,
                                     rss_peak_gib=round(eng.sampler.rss / 2**30, 2),
                                     sys_used_delta_gib=round((eng.sampler.sysused - eng.base_used) / 2**30, 2),
                                     load_s=round(eng.load_s, 1),
                                     cmd=eng.cmdline if (rnd == a.start_round and k == 0) else None)
                            r["text"] = r["text"][:300]
                            with open(rec_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(r) + "\n")
                            print(tag, rnd, cname, t, "pp %s tg %s draft %s/%s ttft %s" % (
                                r["prompt_tps"], r["pred_tps"], r["draft_acc"], r["draft_n"], r["prompt_ms"]), flush=True)
            except Exception as e:
                print("ERROR", tag, "round", rnd, ":", e, flush=True)
                try:
                    tail = [ln.rstrip() for ln in open(eng.log.name, encoding="utf-8", errors="replace")
                            if ln.strip()][-10:]
                    if tail:
                        print("  last server log lines (%s):" % Path(eng.log.name).name, flush=True)
                        for ln in tail:
                            print("   |", ln, flush=True)
                except OSError:
                    pass
                with open(out / "raw" / "errors.log", "a", encoding="utf-8") as f:
                    f.write("%s r%d %r\n" % (tag, rnd, e))
            finally:
                eng.stop()


def cmd_summary(a):
    out = Path(a.out)
    meta = json.loads((out / "builds.json").read_text(encoding="utf-8")) if (out / "builds.json").exists() else {}
    rows, builds_seen = {}, {}
    for f in sorted((out / "raw").glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            builds_seen[r["build"]] = r
            rows.setdefault((r["build"], r["cell"], r["temp"]), []).append(r)
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    if not rows:
        err = out / "raw" / "errors.log"
        print("no results under %s - every round failed. See %s%s"
              % (out / "raw", err, "" if err.exists() else " (none: the servers never finished a chat)"))
        return

    def medians(b, cell, t, key):
        return med([r[key] for r in rows.get((b, cell, t), []) if r.get(key)])

    baseline = a.baseline or sorted(builds_seen)[0]
    print("# builds")
    for b in sorted(builds_seen):
        info = (meta.get(b) or {}).get("info") or {}
        d = (meta.get(b) or {}).get("dir", "?")
        commit = info.get("git_short") or builds_seen[b].get("commit") or "?"
        dirty = " dirty" if info.get("dirty", builds_seen[b].get("dirty")) else ""
        print("  %-28s commit %s%s archs %s nvcc %s\n  %-28s %s" % (
            b, commit, dirty, info.get("cuda_archs", "?"), info.get("nvcc", "?"), "", d))
    print("\n| build | ctx | temp | n | prompt tok/s | decode tok/s | TTFT s | draft acc | VRAM peak MiB (delta) | RSS GiB | pp vs base | tg vs base |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (b, cell, t), rs in sorted(rows.items()):
        pp = [r["prompt_tps"] for r in rs if r["prompt_tps"]]
        tg = [r["pred_tps"] for r in rs if r["pred_tps"]]
        tt = [r["prompt_ms"] / 1000 for r in rs if r["prompt_ms"]]
        da = [r["draft_acc"] / r["draft_n"] for r in rs if r.get("draft_n")]
        bpp, btg = medians(baseline, cell, t, "prompt_tps"), medians(baseline, cell, t, "pred_tps")
        rpp = (med(pp) / bpp) if (pp and bpp == bpp) else float("nan")
        rtg = (med(tg) / btg) if (tg and btg == btg) else float("nan")
        print("| %s | %s | %.1f | %d | %.1f | %.2f | %.2f | %s | %d (+%d) | %.1f | %s | %s |" % (
            b, cell, t, len(rs), med(pp), med(tg), med(tt), ("%.2f" % med(da)) if da else "-",
            max(r["vram_peak_mib"] for r in rs), max(r["vram_peak_mib"] - r["vram_base_mib"] for r in rs),
            max(r["rss_peak_gib"] for r in rs),
            ("%.3fx" % rpp) if rpp == rpp else "-", ("%.3fx" % rtg) if rtg == rtg else "-"))
    if baseline not in builds_seen:
        print("baseline %s not in these results" % baseline)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--machine")
    ap.add_argument("--build", action="append", default=[], help="build bin dir (repeat; tag = dir name)")
    ap.add_argument("--builds", help="restrict to these tags, comma separated")
    ap.add_argument("--baseline", help="tag to divide ratios by (default: first build alphabetically)")
    ap.add_argument("--cells")
    ap.add_argument("--temps", default="0.0,0.7")
    ap.add_argument("--prompt-dir")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the server commands and exit")
    a = ap.parse_args()
    if a.mode == "run" and not a.machine:
        ap.error("run needs --machine")
    {"run": cmd_run, "summary": cmd_summary}[a.mode](a)
