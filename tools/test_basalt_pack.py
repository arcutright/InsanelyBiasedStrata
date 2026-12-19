# tools/test_basalt_pack.py - the .basalt pack support, end to end.
#
#   1. the engine loads the pack in place (no temp file) and answers a one-shot prompt:
#        strata-poly --model <pack> --tokens 1,2,3 --max-new 8
#   2. the frontend serves it: the vocabulary and chat template come from the pack's meta section
#      (frontend/basalt_vocab.cpp), and one chat completion is answered over HTTP.
#
# The card must have room for the model's dense weights and whatever expert cache fits; run it with
# another engine's weights unloaded (the local-engine-cycle skill's job).  Exit 0 when both phases
# pass, 1 when either fails.
#
#   python tools/test_basalt_pack.py [--pack PATH] [--poly PATH] [--front PATH] [--port N]
#                                    [--skip-engine] [--skip-frontend]

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def phase_engine(pack: str, poly: str, timeout: int) -> bool:
    cmd = [poly, "--model", pack, "--tokens", "1,2,3", "--max-new", "8", "--max-context", "2048"]
    print("[engine] " + " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[engine] TIMED OUT after {timeout}s", flush=True)
        return False
    dt = time.time() - t0
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    if err:
        print("[engine stderr]\n" + err[-8000:], flush=True)
    print(f"[engine] exit {p.returncode} in {dt:.0f}s; stdout: {out[-2000:]!r}", flush=True)
    if p.returncode != 0:
        return False
    ids = [x for x in out.replace(",", " ").split() if x.lstrip("-").isdigit()]
    if not ids:
        print("[engine] the run ended without printing generated ids", flush=True)
        return False
    print(f"[engine] PASS: {len(ids)} ids generated", flush=True)
    return True


def phase_frontend(pack: str, front: str, poly: str, port: int, timeout: int) -> bool:
    cmd = [front, "--engine", poly, "-m", pack, "--host", "127.0.0.1", "--port", str(port),
           "--", "--model", pack, "--max-context", "4096"]
    print("[frontend] " + " ".join(cmd), flush=True)
    t0 = time.time()
    log_path = os.path.join(tempfile.gettempdir(), "basalt-frontend-test.log")
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        # /health is 503 until the engine has loaded and the vocabulary is up
        base = f"http://127.0.0.1:{port}"
        ready = False
        while time.time() - t0 < timeout:
            if proc.poll() is not None:
                print(f"[frontend] the server exited early (code {proc.returncode})", flush=True)
                return False
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            time.sleep(2)
        if not ready:
            print(f"[frontend] not ready after {timeout}s", flush=True)
            return False
        print(f"[frontend] healthy after {time.time() - t0:.0f}s; asking for a reply", flush=True)

        body = json.dumps({
            "messages": [{"role": "user", "content": "Reply with exactly one word: basalt"}],
            "max_tokens": 24,
            "temperature": 0,
            "stream": False,
        }).encode()
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            res = json.loads(r.read())
        content = res["choices"][0]["message"]["content"] or ""
        print(f"[frontend] reply after {time.time() - t0:.0f}s: {content[:500]!r}", flush=True)
        if not content.strip():
            print("[frontend] the reply was empty", flush=True)
            return False
        print("[frontend] PASS", flush=True)
        return True
    finally:
        log.close()
        if proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            tail = f.read()
        print(f"[frontend] its log ({log_path}), last 6000 chars:\n{tail[-6000:]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="the .basalt pack support, end to end: the engine loads the pack in place, the frontend serves it")
    ap.add_argument("--pack", default=r"D:\basalt\models\Qwen4-35B-A3B-UD-Q4_K_XL.basalt")
    ap.add_argument("--poly", default=r"build\bin\strata-poly.exe")
    ap.add_argument("--front", default=r"build\bin\unbiased-strata.exe")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds each phase may take")
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--skip-frontend", action="store_true")
    args = ap.parse_args()

    ok = True
    if not args.skip_engine:
        ok = phase_engine(args.pack, args.poly, args.timeout) and ok
    if not args.skip_frontend:
        ok = phase_frontend(args.pack, args.front, args.poly, args.port, args.timeout) and ok
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())