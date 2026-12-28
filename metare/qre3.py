"""Adapter for Microsoft QRE v3 (``qdk.qre``)."""
from __future__ import annotations

import os

os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")

import warnings  # noqa: E402

import qdk.qre as qre  # noqa: E402
from qdk.qre import instruction_ids as I  # noqa: E402
from qdk.qre.application import TraceApplication  # noqa: E402
from qdk.qre.models import (GateBased, Litinski19Factory, RoundBasedFactory,  # noqa: E402
                            SurfaceCode)

ID = I.INSTRUCTION_ID_MAP
NAME = {v: k for k, v in ID.items()}


def build_trace(spec: dict) -> "qre.Trace":
    t = qre.Trace(spec["n"])

    def add(block, ops):
        for op in ops:
            if op[0] == "g":
                block.add_operation(ID[op[1]], list(op[2]), list(op[3]))
            else:
                add(block.add_block(op[1]), op[2])

    add(t.root_block(), spec["ops"])
    return t


def trace_summary(t) -> dict:
    return {"qubits": t.total_qubits, "compute_qubits": t.compute_qubits, "depth": t.depth,
            "num_gates": t.num_gates,
            "gate_counts": {NAME.get(k, str(k)): v for k, v in sorted(t.gate_counts.items())},
            "resource_states": {NAME.get(k, str(k)): v for k, v in sorted(t.resource_states.items())},
            "base_error": t.base_error}


def psspc(spec_or_trace, num_ts_per_rotation=20, ccx_magic_states=False) -> dict:
    t = build_trace(spec_or_trace) if isinstance(spec_or_trace, dict) else spec_or_trace
    p = qre.PSSPC(num_ts_per_rotation=num_ts_per_rotation,
                  ccx_magic_states=ccx_magic_states).transform(t)
    return trace_summary(p)


# ------------------------------------------------------------------ estimation
def make_arch(a: dict):
    return GateBased(error_rate=a["error_rate"], gate_time=a["gate_time"],
                     measurement_time=a["measurement_time"],
                     two_qubit_gate_time=a.get("two_qubit_gate_time"))


def make_isa_query(name: str):
    if name == "sc+litinski19":
        return SurfaceCode.q() * Litinski19Factory.q()
    if name == "sc+roundbased":
        return SurfaceCode.q() * RoundBasedFactory.q(use_cache=False)
    raise ValueError(name)


def make_trace_query(tq: dict | None):
    if tq is None:
        return None
    kw = {}
    if "num_ts_per_rotation" in tq:
        kw["num_ts_per_rotation"] = tq["num_ts_per_rotation"]
    if "ccx_magic_states" in tq:
        kw["ccx_magic_states"] = tq["ccx_magic_states"]
    ls = {}
    if "slow_down_factor" in tq:
        ls["slow_down_factor"] = tq["slow_down_factor"]
    return qre.PSSPC.q(**kw) * qre.LatticeSurgery.q(**ls)


def estimate(spec, arch: dict, isa: str = "sc+litinski19", max_error: float = 0.01,
             use_graph: bool = True, trace_query: dict | None = None,
             composition: str = "union"):
    """Return the Pareto frontier as a sorted list of (qubits, runtime_ns, error)."""
    trace = build_trace(spec) if isinstance(spec, dict) else spec
    comp = (qre.ErrorComposition.UnionBound if composition == "union"
            else qre.ErrorComposition.Product)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = qre.estimate(TraceApplication(trace), make_arch(arch), make_isa_query(isa),
                             make_trace_query(trace_query), max_error=max_error,
                             use_graph=use_graph, composition=comp)
    return sorted((int(e.qubits), int(e.runtime), float(e.error)) for e in table)


def enumerate_isas(arch: dict, isa: str = "sc+litinski19"):
    a = make_arch(arch)
    return list(make_isa_query(isa).enumerate(a.context()))


# ------------------------------------------------------------------ frontier relations
def weakly_dominated(p, frontier) -> bool:
    """True iff some frontier point is at least as good as p in qubits and runtime."""
    return any(q[0] <= p[0] and q[1] <= p[1] for q in frontier)


def all_weakly_dominated(points, frontier):
    """Return the points of ``points`` not weakly dominated by ``frontier``."""
    return [p for p in points if not weakly_dominated(p, frontier)]
