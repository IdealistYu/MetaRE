"""Cross-front-end relations for QRE v3 (QRE3-L1-15/16; called XV-01/02 before 2026-12-18).

QRE3-L1-15/16 feed one circuit to QRE v3 through four front ends (hand-built Trace, Q# via
logical counts, Q# via the trace backend, OpenQASM 3).
"""
from __future__ import annotations

import os
import random
import warnings

os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")

from .. import circ, qre3  # noqa: E402
from ..core import NECESSARY, OBSERVATION, mr, ok, violation  # noqa: E402

T = "qre3"

# gate name -> (Q# statement template, OpenQASM statement template)
_FE = {
    "PAULI_X": ("X({0});", "x {0};"), "PAULI_Y": ("Y({0});", "y {0};"), "PAULI_Z": ("Z({0});", "z {0};"),
    "H": ("H({0});", "h {0};"), "S": ("S({0});", "s {0};"), "S_DAG": ("Adjoint S({0});", "sdg {0};"),
    "T": ("T({0});", "t {0};"), "T_DAG": ("Adjoint T({0});", "tdg {0};"),
    "CNOT": ("CNOT({0}, {1});", "cx {0}, {1};"), "CZ": ("CZ({0}, {1});", "cz {0}, {1};"),
    "SWAP": ("SWAP({0}, {1});", "swap {0}, {1};"),
    "CCX": ("CCNOT({0}, {1}, {2});", "ccx {0}, {1}, {2};"),
    "RX": ("Rx({p}, {0});", "rx({p}) {0};"), "RY": ("Ry({p}, {0});", "ry({p}) {0};"),
    "RZ": ("Rz({p}, {0});", "rz({p}) {0};"),
}


def gen_frontend_spec(rng: random.Random) -> dict:
    n = rng.randint(1, 8)
    names = [g for g in _FE if circ.ARITY[g] <= n]
    ops = []
    for _ in range(rng.randint(1, 30)):
        g = rng.choice(names)
        # angles away from multiples of pi/4 so that no front end can simplify the rotation
        p = [round(rng.choice([-1, 1]) * rng.uniform(0.05, 0.7), 6)] if g in circ.ROT_1Q else []
        ops.append(["g", g, rng.sample(range(n), circ.ARITY[g]), p])
    return {"n": n, "ops": ops}


def to_qsharp(spec) -> str:
    body = " ".join(_FE[o[1]][0].format(*[f"q[{i}]" for i in o[2]], p=(o[3] or [0])[0]) for o in spec["ops"])
    return f"{{ use q = Qubit[{spec['n']}]; {body} ResetAll(q); }}"


def to_openqasm(spec) -> str:
    body = " ".join(_FE[o[1]][1].format(*[f"q[{i}]" for i in o[2]], p=(o[3] or [0])[0]) for o in spec["ops"])
    return f'OPENQASM 3.0; include "stdgates.inc"; qubit[{spec["n"]}] q; {body}'


def _frontends(spec, k):
    from qdk.qre.application import OpenQASMApplication, QSharpApplication
    qs = to_qsharp(spec)
    traces = {
        "trace": qre3.build_trace(spec),
        "qsharp_counts": QSharpApplication(qs).get_trace(),
        "qsharp_trace": QSharpApplication(qs, use_trace_backend=True).get_trace(),
        "openqasm": OpenQASMApplication(to_openqasm(spec)).get_trace(),
    }
    out = {}
    for name, t in traces.items():
        s = qre3.trace_summary(qre3.qre.PSSPC(num_ts_per_rotation=k).transform(t))
        out[name] = {"qubits": s["qubits"], "depth": s["depth"], "T": s["resource_states"].get("T", 0),
                     "base_error": s["base_error"]}
    return out


@mr("QRE3-L1-15", T, "L1", "Four QRE v3 front ends agree on PSSPC qubits and magic states", NECESSARY,
    "All front ends are documented to produce the trace of the given program; PSSPC magic-state "
    "and qubit counts depend only on gate counts and the number of qubits.")
def frontends_counts(rng):
    spec = gen_frontend_spec(rng)
    k = rng.randint(5, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = _frontends(spec, k)
    inp = {"spec": spec, "num_ts_per_rotation": k, "qsharp": to_qsharp(spec), "openqasm": to_openqasm(spec)}
    ref = fe["trace"]
    bad = {n: v for n, v in fe.items() if (v["qubits"], v["T"]) != (ref["qubits"], ref["T"])}
    return violation(inp, **fe) if bad else ok(inp)


@mr("QRE3-L1-16", T, "L1", "Four QRE v3 front ends agree on PSSPC logical depth", OBSERVATION,
    "Logical depth depends on the rotation depth, which each front end computes with its own "
    "scheduling rule; agreement is expected but not documented.")
def frontends_depth(rng):
    spec = gen_frontend_spec(rng)
    k = rng.randint(5, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = _frontends(spec, k)
    inp = {"spec": spec, "num_ts_per_rotation": k}
    return ok(inp) if len({v["depth"] for v in fe.values()}) == 1 else violation(inp, **fe)
