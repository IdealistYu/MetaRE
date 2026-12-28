"""Probe inputs for the reference-output ("golden") oracle used in RQ2/RQ3.

``probe(group, n, seed)`` runs the tool's main API on n random *source* inputs and returns a
list of JSON-serialisable outputs. Comparing a mutant's probe outputs with the original's
tells whether the mutant changes observable behaviour on these inputs at all, which is what
an ideal regression oracle with a trusted reference implementation would detect.
"""
from __future__ import annotations

import json
import random


def _safe(fn):
    try:
        return fn()
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return {"exception": type(e).__name__}


def _r(x):
    """Round floats to 12 significant digits so that only real changes register."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _r(v) for k, v in x.items()}
    return x


def probe(group: str, n: int, seed: int) -> list:
    out = []
    for i in range(n):
        rng = random.Random(f"probe:{seed}:{group}:{i}")
        if group == "qre3_models_ext":
            group = "qre3_models"
        if group == "qre3_models":
            from .relations import qre3 as rel
            inp = rel.gen_est_input(rng)
            out.append(_safe(lambda: _r({"graph": rel.est(inp, use_graph=True),
                                         "exhaustive": rel.est(inp, use_graph=False)})))
        elif group == "qre3_interop":
            from . import qre3
            from .relations import qre3_frontends as xver
            spec = xver.gen_frontend_spec(rng)
            k = rng.randint(5, 20)
            out.append(_safe(lambda: _r(xver._frontends(spec, k))))
        elif group in ("qualtran_sc", "qualtran_counts"):
            from .relations import qualtran_rel as q
            if group == "qualtran_sc":
                s = q._rand_setup(rng)
                out.append(_safe(lambda: _r(json.loads(json.dumps(q.phys(s), default=str)))))
            else:
                def f():
                    desc, b = q.draw(rng)
                    return _r(json.loads(json.dumps(q.gc_dict(q.gate_cost(b)), default=str)))
                out.append(_safe(f))
        elif group == "bartiq":
            from .relations import bartiq_rel as b
            def f():
                _, _, d = b._draw(rng)
                return {k: str(v) for k, v in b._snapshot(b._compile(d)).items()}
            out.append(_safe(f))
        elif group == "pennylane":
            from .relations import pennylane_rel as pl
            out.append(_safe(lambda: _r(pl.probe_estimate(rng))))
        else:
            raise ValueError(group)
    return out
