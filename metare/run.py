"""Resumable campaign runner.

    python -m metare.run --tools qre3 --n 1000 --seed 0 --out results/rq1/main.jsonl

Each test case is written as one JSON line as soon as it finishes. Re-running
the same command skips the (mr, index, seed) triples already present.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib import metadata

from . import core


def versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("qdk", "qsharp", "qualtran", "bartiq", "qref", "pennylane", "pyLIQTR", "openfermion", "sympy", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _json_default(o):
    try:
        return float(o)
    except Exception:  # noqa: BLE001
        return repr(o)


def _worker(conn, tools):
    """Child process: executes test cases on request, so a hang can be killed."""
    mrs = {m.id: m for m in core.load_relations(tools)}
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)  # the tools print diagnostics to stdout; keep logs clean
    os.dup2(devnull, 2)
    while True:
        job = conn.recv()
        if job is None:
            return
        mr_id, index, seed = job
        t0 = time.perf_counter()
        o = core.execute(mrs[mr_id], core.case_rng(seed, mr_id, index))
        conn.send((o.verdict, o.input, json.loads(json.dumps(o.detail, default=_json_default)),
                   time.perf_counter() - t0))


class Executor:
    """Runs cases in a forked worker with a per-case timeout."""

    def __init__(self, tools, timeout):
        self.tools, self.timeout, self.proc, self.conn = tools, timeout, None, None

    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, self.tools), daemon=True)
        self.proc.start()

    def run(self, mr_id, index, seed):
        if self.proc is None or not self.proc.is_alive():
            self._start()
        self.conn.send((mr_id, index, seed))
        if self.conn.poll(self.timeout):
            try:
                return self.conn.recv()
            except EOFError:  # worker died (e.g. abort inside native code)
                self.proc = None
                return (core.ERROR, {}, {"exception": "WorkerDied",
                                         "message": "worker process terminated abnormally"}, 0.0)
        self.proc.kill()
        self.proc.join()
        self.proc = None
        return (core.TIMEOUT, {}, {"message": f"no result within {self.timeout} s"}, float(self.timeout))

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            try:
                self.conn.send(None)
            except Exception:  # noqa: BLE001
                pass
            self.proc.join(2)
            if self.proc.is_alive():
                self.proc.kill()


def run_campaign(tools, n, seed, out_path, only=None, quiet=False, timeout=60.0):
    mrs = core.load_relations(tools)
    if only:
        mrs = [m for m in mrs if any(m.id.startswith(p) for p in only)]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["mr"], r["index"], r["seed"]))
                except Exception:  # noqa: BLE001 - truncated last line after a crash
                    pass
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    meta_path = out_path + ".meta.json"
    if not os.path.exists(meta_path):
        with open(meta_path, "w") as f:
            json.dump({"versions": versions(), "argv": sys.argv, "seed": seed, "n": n,
                       "timeout": timeout, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
    ex = Executor(tools, timeout)
    counts = {}
    verdicts = (core.PASS, core.VIOLATION, core.SKIP, core.ERROR, core.TIMEOUT)
    try:
        with open(out_path, "a") as f:
            for m in mrs:
                for i in range(n):
                    if (m.id, i, seed) in done:
                        continue
                    verdict, inp, detail, elapsed = ex.run(m.id, i, seed)
                    rec = {"mr": m.id, "tool": m.tool, "layer": m.layer, "kind": m.kind,
                           "index": i, "seed": seed, "verdict": verdict,
                           "elapsed": round(elapsed, 6), "input": inp, "detail": detail}
                    f.write(json.dumps(rec, default=_json_default) + "\n")
                    f.flush()
                    counts[(m.id, verdict)] = counts.get((m.id, verdict), 0) + 1
                if not quiet:
                    c = {v: counts.get((m.id, v), 0) for v in verdicts if counts.get((m.id, v), 0)}
                    print(f"{m.id:14s} {m.kind:11s} {c}", flush=True)
    finally:
        ex.close()
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="MR id prefixes")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--timeout", type=float, default=60.0, help="per-case limit in seconds")
    a = ap.parse_args(argv)
    run_campaign(a.tools, a.n, a.seed, a.out, a.only, a.quiet, a.timeout)


if __name__ == "__main__":
    main()
