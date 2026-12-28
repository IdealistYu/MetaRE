"""Metamorphic relations for pyLIQTR 1.4.2 (MIT Lincoln Laboratory) -- held-out tool of experiment E7.

Written by following docs/framework.md Sect. 3 only (see docs/mr_spec_pyliqtr.md for the per-relation
checklist, the quoted basis of every relation, and the pattern table).

Stages of the estimator model (framework Sect. 1) and the pyLIQTR API used for them
-------------------------------------------------------------------------------------
kappa  ``pyLIQTR.utils.resource_analysis.estimate_resources``  (logical T / Clifford / rotation counts,
       logical qubits); the scheduler's ``Gate profile`` is a second counting stage.
mu     ``pyLIQTR.scheduler.scheduler.schedule_circuit`` with ``scheduler_utils.architecture`` and
       ``state_factory`` (execution time, T-depth, qubits under gate times and magic-state factories).
iota   input forms (gate / operation / circuit; cirq vs QASM lines), ``circuit_precision`` vs
       ``rotation_gate_precision``, decomposition protocols, JSON outputs.

Layers: L1 logical counting, L2 scheduling, L3 interface.

Design notes
------------
* pyLIQTR is imported lazily (inside functions) so that this module imports without pyLIQTR; every tool
  entry point is looked up through its module attribute *at call time*, so the fault-injection tests in
  ``tests/test_pyliqtr_rel.py`` can monkeypatch it.
* A circuit is stored in the case input as a JSON list of ``[gate, [qubit indices], angle_index]``;
  rotation angles are ``j*pi/97`` (j = 1..96), never a Clifford angle.
* Architectures are stored as JSON dicts ``{"T": [[prod, cons, limit, success], ...], "H": 100, ...}``.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple

from ..core import NECESSARY, OBSERVATION, Skip, attach_input, mr, ok, violation

TOOL = "pyliqtr"

G1_CLIFF = ["H", "S", "SDG", "X", "Y", "Z"]
G1_T = ["T", "TDG"]
G1_ROT = ["RZ", "RX", "RY"]
G2 = ["CX", "CZ"]
G3 = ["CCX"]
ALPHABET = G1_CLIFF + G1_T + G1_ROT + G2 + G3

# scheduler gate-profile keys (sets.<X>.name())
PROFILE_KEYS = ["T", "H", "S", "CX", "Toffoli", "CZ", "Pauli (X, Y, Z)", "Measurement/Reset"]
ARCH_ORDER = ["T", "H", "S", "CX", "CCX", "CZ", "PAULI", "MISC"]


# --------------------------------------------------------------------------------------
# lazy access to the tool
# --------------------------------------------------------------------------------------
def _cirq():
    import cirq
    return cirq


def _ra():
    import pyLIQTR.utils.resource_analysis as ra
    return ra


def _sch():
    import pyLIQTR.scheduler.scheduler as sch
    return sch


def _su():
    import pyLIQTR.scheduler.scheduler_utils as su
    return su


def _sets():
    import pyLIQTR.scheduler.sets as sets
    return sets


# --------------------------------------------------------------------------------------
# circuits
# --------------------------------------------------------------------------------------
def _arity(g: str) -> int:
    return 3 if g in ("CCX", "CCZ", "CSWAP") else 2 if g in ("CX", "CZ", "SWAP") else 1


def gen_circuit(rng, n_qubits: Optional[int] = None, n_ops: Optional[int] = None,
                alphabet=ALPHABET, qubit_offset: int = 0) -> List[list]:
    n = n_qubits or rng.randint(1, 4)
    m = n_ops or rng.randint(1, 14)
    alph = [g for g in alphabet if _arity(g) <= n]
    ops = []
    for _ in range(m):
        g = rng.choice(alph)
        k = _arity(g)
        qs = [q + qubit_offset for q in rng.sample(range(n), k)]
        ops.append([g, qs, rng.randint(1, 96) if g in G1_ROT else None])
    return ops


def _op(cirq, g, qs, a):
    q = [cirq.LineQubit(i) if isinstance(i, int) else cirq.NamedQubit(i) for i in qs]
    if g == "H":
        return cirq.H(*q)
    if g == "S":
        return cirq.S(*q)
    if g == "SDG":
        return (cirq.S ** -1)(*q)
    if g == "T":
        return cirq.T(*q)
    if g == "TDG":
        return (cirq.T ** -1)(*q)
    if g == "X":
        return cirq.X(*q)
    if g == "Y":
        return cirq.Y(*q)
    if g == "Z":
        return cirq.Z(*q)
    if g in G1_ROT:
        f = {"RZ": cirq.rz, "RX": cirq.rx, "RY": cirq.ry}[g]
        return f(a * math.pi / 97).on(*q)
    if g == "CX":
        return cirq.CNOT(*q)
    if g == "CZ":
        return cirq.CZ(*q)
    if g == "CCX":
        return cirq.TOFFOLI(*q)
    if g == "CCZ":
        return cirq.CCZ(*q)
    if g == "CSWAP":
        return cirq.CSWAP(*q)
    if g == "SWAP":
        return cirq.SWAP(*q)
    raise ValueError(g)


def build(spec: List[list], new_moments: bool = False):
    cirq = _cirq()
    ops = [_op(cirq, g, qs, a) for g, qs, a in spec]
    if new_moments:
        return cirq.Circuit(ops, strategy=cirq.InsertStrategy.NEW)
    return cirq.Circuit(ops)


def n_rot(spec) -> int:
    return sum(g in G1_ROT for g, _, _ in spec)


def qubits_of(spec) -> set:
    return {q for _, qs, _ in spec for q in qs}


def relabel(spec, mapping: Dict[Any, Any]):
    return [[g, [mapping[q] for q in qs], a] for g, qs, a in spec]


def _rand_relabel(rng, spec, named: bool):
    qs = sorted(qubits_of(spec))
    if named:
        targets = [f"r{rng.randint(0, 999)}_{i}" for i in range(len(qs))]
    else:
        targets = rng.sample(range(0, 3 * len(qs) + 5), len(qs))
    rng.shuffle(targets)
    return dict(zip(qs, targets))


# --------------------------------------------------------------------------------------
# wrappers around the tool
# --------------------------------------------------------------------------------------
def est(element, **kw) -> Dict[str, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(_ra().estimate_resources(element, **kw))


def default_arch_spec() -> dict:
    """The values of ``architecture()`` without arguments (scheduler_utils.py:170-180)."""
    return {"T": [[100, 100, 10, 1]], "H": 100, "S": 100, "CX": 200, "CCX": [[200, 300, 10, 1]],
            "CZ": 200, "PAULI": 100, "MISC": 0}


def gen_arch(rng, success: float = 1) -> dict:
    t = lambda: 50 * rng.randint(1, 8)  # noqa: E731
    spec = {"T": [[t(), t(), rng.randint(1, 10), success] for _ in range(rng.randint(1, 2))],
            "H": t(), "S": t(), "CX": t(), "CCX": [[t(), t(), rng.randint(1, 10), success]],
            "CZ": t(), "PAULI": t(), "MISC": 0}
    return spec


def make_arch(spec: Optional[dict]):
    """A fresh ``architecture`` object (fresh ``state_factory`` objects) for a JSON spec."""
    if spec is None:
        return None
    su, S = _su(), _sets()
    key = {"T": S.T, "H": S.H, "S": S.S, "CX": S.CX, "CCX": S.CCX, "CZ": S.CZ, "PAULI": S.PAULI,
           "MISC": S.MISC}
    timings = {}
    for k in ARCH_ORDER:
        v = spec[k]
        if isinstance(v, list):
            timings[key[k]] = [su.state_factory(production_time=int(p), consumption_time=int(c),
                                                production_limit=int(l), success_prob=s) for p, c, l, s in v]
        else:
            timings[key[k]] = int(v)
    return su.architecture(user_input_timings=timings)


def sched(circuit, arch_spec: Optional[dict] = None, **kw) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _sch().schedule_circuit(circuit, architecture_config=make_arch(arch_spec), **kw)
    return r


def core_sched(r: dict) -> dict:
    return {"time": r["Total time for execution"], "tdepth": r["Circuit T-depth"],
            "qubits": r["Number of qubits used"],
            "profile": {k: r["Gate profile"].get(k) for k in PROFILE_KEYS}}


def scale_arch(spec: dict, k: int) -> dict:
    out = {}
    for key, v in spec.items():
        if isinstance(v, list):
            out[key] = [[p * k, c * k, l, s] for p, c, l, s in v]
        else:
            out[key] = v * k
    return out


def sub(a: dict, b: dict, keys) -> dict:
    return {k: a.get(k, 0) - b.get(k, 0) for k in keys}


COUNT_KEYS = ("T", "Clifford", "Rotations")


def t1(eps: float) -> int:
    """Independent re-implementation of the per-rotation T count documented in
    resource_analysis.py:175-176 (``3.02 * log2(1/eps) + 0.77``) with the seeded Gaussian of l.182-186."""
    import random
    import numpy as np
    r = random.Random(0)
    return int(r.gauss(3.02 * np.log2(1 / eps) + 0.77, 2.06))


def _eps(rng) -> float:
    return 10.0 ** (-rng.randint(2, 12)) * rng.choice([1, 2, 5])


# ======================================================================================
# L1: logical counting (estimate_resources and the scheduler's gate profile)
# ======================================================================================
B_SUM = ("resource_analysis.py:85-95 (a cirq.Circuit is costed by summing "
         "_pylqt_t_complexity_for_gate_or_op(op) over every op of every moment); TComplexity.__add__ "
         "(qualtran t_complexity_protocol.py:50-53) adds componentwise")


@mr("PLQ-L1-01", TOOL, "L1", "Series composition: profile counts (T, Clifford, Rotations) add", NECESSARY,
    "Lemma 1 with sum; " + B_SUM + "; profile=True returns the raw counts (l.158-161)")
def l1_01(rng):
    c1, c2 = gen_circuit(rng), gen_circuit(rng)
    inp = {"c1": c1, "c2": c2}
    with attach_input(inp):
        r1, r2, r = est(build(c1), profile=True), est(build(c2), profile=True), est(build(c1 + c2), profile=True)
    exp = {k: r1[k] + r2[k] for k in COUNT_KEYS}
    got = {k: r[k] for k in COUNT_KEYS}
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


@mr("PLQ-L1-02", TOOL, "L1", "k-fold repetition: profile counts multiply by k", NECESSARY,
    "Lemma 1 (k-fold sum); " + B_SUM + "; cirq.Circuit * k repeats the moments k times")
def l1_02(rng):
    c, k = gen_circuit(rng), rng.randint(2, 5)
    inp = {"c": c, "k": k}
    with attach_input(inp):
        r1, r = est(build(c), profile=True), est(build(c) * k, profile=True)
    exp = {k_: k * r1[k_] for k_ in COUNT_KEYS}
    got = {k_: r[k_] for k_ in COUNT_KEYS}
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


@mr("PLQ-L1-03", TOOL, "L1", "Series composition, default mode, fixed rotation_gate_precision: T adds",
    NECESSARY,
    "Lemma 1; " + B_SUM + "; l.152-154: T += get_T_counts_from_rotations(R, gate_precision=eps) = "
    "R*T1(eps) (l.174-187), linear in R for fixed eps. Clifford is NOT additive (l.155 adds +1 once per "
    "call), so only T is checked")
def l1_03(rng):
    c1, c2, eps = gen_circuit(rng), gen_circuit(rng), _eps(rng)
    inp = {"c1": c1, "c2": c2, "rotation_gate_precision": eps}
    with attach_input(inp):
        r1, r2 = est(build(c1), rotation_gate_precision=eps), est(build(c2), rotation_gate_precision=eps)
        r = est(build(c1 + c2), rotation_gate_precision=eps)
    exp, got = r1["T"] + r2["T"], r["T"]
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


@mr("PLQ-L1-04", TOOL, "L1", "Parallel composition on disjoint qubits: LogicalQubits and counts add",
    NECESSARY,
    "Lemma 1; " + B_SUM + "; l.133 LogicalQubits = cirq.num_qubits(circuit) = number of qubits acted on")
def l1_04(rng):
    c1 = gen_circuit(rng)
    off = max(qubits_of(c1)) + 1
    c2 = gen_circuit(rng, qubit_offset=off)
    inp = {"c1": c1, "c2": c2}
    with attach_input(inp):
        r1, r2, r = est(build(c1), profile=True), est(build(c2), profile=True), est(build(c1 + c2), profile=True)
    keys = ("LogicalQubits",) + COUNT_KEYS
    exp = {k: r1[k] + r2[k] for k in keys}
    got = {k: r[k] for k in keys}
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


@mr("PLQ-L1-05", TOOL, "L1", "Scheduler gate profile adds under series composition", NECESSARY,
    "Lemma 1; scheduler.py:694-739 gate_counting adds one count per finished basic instruction (rotations: "
    "rotation_to_t counts, l.711-723); docstring l.55 'gate_profile: a dictionary tracking each type of gate "
    "to be counted and how many times it occurs'. Precondition: basic gates only (no decomposition)")
def l1_05(rng):
    c1, c2 = gen_circuit(rng), gen_circuit(rng)
    arch = gen_arch(rng)
    inp = {"c1": c1, "c2": c2, "arch": arch}
    with attach_input(inp):
        p1 = core_sched(sched(build(c1), arch))["profile"]
        p2 = core_sched(sched(build(c2), arch))["profile"]
        p = core_sched(sched(build(c1 + c2), arch))["profile"]
    exp = {k: p1[k] + p2[k] for k in PROFILE_KEYS}
    return (ok if p == exp else violation)(inp, expected=exp, got=p)


@mr("PLQ-L1-06", TOOL, "L1", "Qubit relabelling leaves all estimate_resources outputs unchanged", NECESSARY,
    "REWRITE; " + B_SUM + "; the per-op cost is a function of the gate only (cache key _get_hash = op.gate, "
    "qualtran t_complexity_protocol.py:178-196; resource_analysis.py:58-59 replaces op by op.gate); l.133 "
    "qubit count is invariant under an injective relabelling")
def l1_06(rng):
    c = gen_circuit(rng)
    named = rng.random() < 0.5
    mp = _rand_relabel(rng, c, named)
    c2 = relabel(c, mp)
    profile = rng.random() < 0.5
    eps = _eps(rng)
    inp = {"c": c, "mapping": [[k, v] for k, v in mp.items()], "profile": profile, "rotation_gate_precision": eps}
    with attach_input(inp):
        r1 = est(build(c), profile=profile, rotation_gate_precision=eps)
        r2 = est(build(c2), profile=profile, rotation_gate_precision=eps)
    return (ok if r1 == r2 else violation)(inp, source=r1, followup=r2)


@mr("PLQ-L1-07", TOOL, "L1", "Re-packing moments (one op per moment vs earliest) leaves outputs unchanged",
    NECESSARY, "REWRITE; " + B_SUM + " -- the sum runs over all ops irrespective of the moment structure")
def l1_07(rng):
    c = gen_circuit(rng)
    profile = rng.random() < 0.5
    inp = {"c": c, "profile": profile}
    with attach_input(inp):
        r1 = est(build(c, new_moments=True), profile=profile)
        r2 = est(build(c), profile=profile)
    return (ok if r1 == r2 else violation)(inp, source=r1, followup=r2)


B_COUNTABLE = ("qualtran 0.4.0 t_complexity_protocol.py:110-119 (_from_directly_countable: a <=2-qubit op with "
               "stabilizer effect counts clifford=1; T and T**-1 count t=1; X/Y/Z/CZPowGate rotations count "
               "rotations=1), used by pyLIQTR's strategy list resource_analysis.py:61-68")


@mr("PLQ-L1-08", TOOL, "L1", "Inserting Clifford gates: T and Rotations unchanged, Clifford + #inserted",
    NECESSARY, "REWRITE/GROW; " + B_COUNTABLE + "; " + B_SUM)
def l1_08(rng):
    c = gen_circuit(rng)
    n = max(qubits_of(c)) + 1
    ins = gen_circuit(rng, n_qubits=n, n_ops=rng.randint(1, 6), alphabet=G1_CLIFF + (G2 if n >= 2 else []))
    c2 = list(c)
    for op in ins:
        c2.insert(rng.randint(0, len(c2)), op)
    inp = {"c": c, "followup": c2}
    with attach_input(inp):
        r1, r2 = est(build(c), profile=True), est(build(c2), profile=True)
    exp = {"T": r1["T"], "Rotations": r1["Rotations"], "Clifford": r1["Clifford"] + len(ins)}
    got = {k: r2[k] for k in exp}
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


SUBST = {"H": G1_CLIFF, "S": G1_CLIFF, "SDG": G1_CLIFF, "X": G1_CLIFF, "Y": G1_CLIFF, "Z": G1_CLIFF,
         "T": G1_T, "TDG": G1_T, "RX": G1_ROT, "RY": G1_ROT, "RZ": G1_ROT, "CX": G2, "CZ": G2, "CCX": ["CCX"]}


@mr("PLQ-L1-09", TOOL, "L1", "Replacing gates by gates of the same counted class leaves profile counts unchanged",
    NECESSARY, "REWRITE; " + B_COUNTABLE + " -- T<->T**-1, single-qubit Clifford<->single-qubit Clifford, "
    "CX<->CZ (also with swapped qubits), Rx<->Ry<->Rz at a non-Clifford angle")
def l1_09(rng):
    c = gen_circuit(rng)
    c2 = []
    for g, qs, a in c:
        g2 = rng.choice(SUBST[g])
        qs2 = list(reversed(qs)) if g2 in G2 and rng.random() < 0.5 else list(qs)
        c2.append([g2, qs2, a])
    inp = {"c": c, "followup": c2}
    with attach_input(inp):
        r1, r2 = est(build(c), profile=True), est(build(c2), profile=True)
    return (ok if r1 == r2 else violation)(inp, source=r1, followup=r2)


@mr("PLQ-L1-10", TOOL, "L1", "Appending gates does not decrease any count (both modes) or LogicalQubits",
    NECESSARY, "GROW; " + B_SUM + "; every per-op TComplexity has non-negative components; default mode adds "
    "R*T1(eps) >= 0 with T1 fixed for a fixed eps (l.150-155, 174-187)")
def l1_10(rng):
    c = gen_circuit(rng)
    n = max(qubits_of(c)) + 1 + rng.randint(0, 1)
    c2 = c + gen_circuit(rng, n_qubits=n, n_ops=rng.randint(1, 6))
    profile = rng.random() < 0.5
    inp = {"c": c, "followup": c2, "profile": profile}
    with attach_input(inp):
        r1, r2 = est(build(c), profile=profile), est(build(c2), profile=profile)
    bad = [k for k in r1 if r2.get(k, 0) < r1[k]]
    return (violation if bad else ok)(inp, source=r1, followup=r2, decreased=bad)


@mr("PLQ-L1-11", TOOL, "L1", "Tighter rotation_gate_precision does not decrease T or Clifford (default mode)",
    NECESSARY, "PERTURB (closed form, no optimisation): resource_analysis.py:174-187 T1(eps) = int(gauss(3.02*"
    "log2(1/eps)+0.77, 2.06)) after random.seed(0); with a fixed seed the Gaussian draw z is fixed, so T1 = "
    "int(mu(eps)+2.06 z) is non-increasing in eps; T and Clifford add R*T1 and 2R*T1+1 (l.154-155)")
def l1_11(rng):
    c = gen_circuit(rng)
    if n_rot(c) == 0:
        c = c + [["RZ", [0], rng.randint(1, 96)]]
    e1 = _eps(rng)
    e2 = e1 / rng.choice([2, 10, 100, 1000])
    inp = {"c": c, "eps_loose": e1, "eps_tight": e2}
    with attach_input(inp):
        r1 = est(build(c), rotation_gate_precision=e1)
        r2 = est(build(c), rotation_gate_precision=e2)
    bad = [k for k in ("T", "Clifford") if r2[k] < r1[k]]
    return (violation if bad else ok)(inp, loose=r1, tight=r2)


@mr("PLQ-L1-12", TOOL, "L1", "Repeating a circuit k times with circuit_precision k*delta multiplies T by k",
    NECESSARY, "SCALE; docstring resource_analysis.py:122 'the approximation error for each rotation gate "
    "will be bounded by circuit_precision divided by the number of rotation gates'; l.177-178 precision = "
    "circuit_precision/num_rotation_gates; (k delta)/(k R) == delta/R exactly for k a power of two; "
    "Lemma 1 for the T gates of the circuit itself")
def l1_12(rng):
    c = gen_circuit(rng)
    if n_rot(c) == 0:
        c = c + [["RX", [0], rng.randint(1, 96)]]
    k, delta = rng.choice([2, 4]), _eps(rng)
    inp = {"c": c, "k": k, "circuit_precision": delta}
    with attach_input(inp):
        r1 = est(build(c), circuit_precision=delta)
        r2 = est(build(c) * k, circuit_precision=k * delta)
    exp, got = k * r1["T"], r2["T"]
    return (ok if got == exp else violation)(inp, expected=exp, got=got)


@mr("PLQ-L1-13", TOOL, "L1", "Default mode = profile mode + documented rotation synthesis formula", NECESSARY,
    "FORMULA; source comment resource_analysis.py:175-176 'For single qubit rotation gates with a precision "
    "of eps, the T count is 3.02 * log2(1/eps) + 0.77'; l.182-187 (seeded Gaussian, times R); l.154-155 "
    "T += R*T1, Clifford += 2*R*T1 + 1 when R > 0; docstring l.123 'profile: ... include rotation gates as a "
    "separate count rather than estimating their Clifford+T counts'")
def l1_13(rng):
    c = gen_circuit(rng)
    eps = _eps(rng)
    inp = {"c": c, "rotation_gate_precision": eps}
    with attach_input(inp):
        rp = est(build(c), profile=True)
        rd = est(build(c), rotation_gate_precision=eps)
    R, T1 = rp["Rotations"], t1(eps)
    exp = {"LogicalQubits": rp["LogicalQubits"], "T": rp["T"] + R * T1,
           "Clifford": rp["Clifford"] + (2 * R * T1 + 1 if R > 0 else 0)}
    return (ok if rd == exp else violation)(inp, expected=exp, got=rd, R=R, T1=T1)


REFINE_GATES = ["CCX", "CCZ", "CSWAP"]


@mr("PLQ-L1-14", TOOL, "L1", "A cirq composite gate costs the same as its one-level decomposition", NECESSARY,
    "REFINE; resource_analysis.py:61-68 strategy order: from_measurement, _from_explicit_annotation, "
    "_from_directly_countable, _plyqt_from_bloq_build_call_graph, _from_cirq_decomposition; for a gate on which "
    "the first four return None (checked at run time, else Skip) the cost IS the sum over the one-level "
    "decomposition of the gate on cirq.LineQid.for_gate(gate) (qualtran decompose_protocol.py:36-39). "
    "Precondition: decomposition adds no qubits (else LogicalQubits not compared)")
def l1_14(rng):
    cirq, ra = _cirq(), _ra()
    n = rng.randint(3, 4)
    c = gen_circuit(rng, n_qubits=n, alphabet=ALPHABET)
    g = rng.choice(REFINE_GATES)
    qs = rng.sample(range(n), 3)
    pos = rng.randint(0, len(c))
    c_src = c[:pos] + [[g, qs, None]] + c[pos:]
    inp = {"c": c, "gate": g, "qubits": qs, "pos": pos}
    with attach_input(inp):
        op = _op(cirq, g, qs, None)
        gate = op.gate
        for strat in (ra.from_measurement, ra._from_explicit_annotation, ra._from_directly_countable,
                      ra._plyqt_from_bloq_build_call_graph):
            if strat(gate) is not None:
                raise Skip(f"{g} is costed by {strat.__name__}, not by decomposition", inp)
        # The tool decomposes the *gate* on canonical qubits cirq.LineQid.for_gate(gate)
        # (qualtran decompose_protocol.py:36-39); cirq's decompositions may depend on qubit adjacency
        # (e.g. CSWAP), so the follow-up uses the same canonical decomposition mapped onto the op's qubits.
        canon = cirq.LineQid.for_gate(gate)
        dec0 = cirq.decompose_once_with_qubits(gate, canon, context=cirq.DecompositionContext(
            cirq.SimpleQubitManager()), flatten=False, default=None)
        if dec0 is None:
            raise Skip(f"{g} has no decomposition", inp)
        qmap = dict(zip(canon, op.qubits))
        dec = [o.transform_qubits(lambda q: qmap.get(q, q)) for o in cirq.flatten_to_ops(dec0)]
        before, after = build(c[:pos]), build(c[pos:])
        src = build(c_src)
        fol = before + cirq.Circuit(dec) + after
        r1, r2 = est(src, profile=True), est(fol, profile=True)
    keys = COUNT_KEYS + (("LogicalQubits",) if set(fol.all_qubits()) == set(src.all_qubits()) else ())
    a, b = {k: r1[k] for k in keys}, {k: r2[k] for k in keys}
    return (ok if a == b else violation)(inp, source=a, followup=b, decomposition=[str(o) for o in dec])


@mr("PLQ-L1-15", TOOL, "L1", "pyLIQTR annotated operator (BinaryToUnaryBits) vs its decomposition", OBSERVATION,
    "REFINE; the annotation (_t_complexity_, BinaryToUnary.py:176-179) is tried before the decomposition "
    "(resource_analysis.py:61-68); nothing documents that annotation and decomposition agree")
def l1_15(rng):
    cirq = _cirq()
    from pyLIQTR.circuits.operators.BinaryToUnary import BinaryToUnaryBits
    from qualtran._infra.gate_with_registers import get_named_qubits
    nb = rng.randint(1, 6)
    inp = {"n_bits": nb}
    with attach_input(inp):
        gate = BinaryToUnaryBits(n_bits=nb)
        op = gate.on_registers(**get_named_qubits(gate.signature))
        dec = cirq.decompose_once(op, context=cirq.DecompositionContext(cirq.SimpleQubitManager()))
        r1, r2 = est(op, profile=True), est(cirq.Circuit(dec), profile=True)
    a, b = {k: r1[k] for k in COUNT_KEYS}, {k: r2[k] for k in COUNT_KEYS}
    return (ok if a == b else violation)(inp, annotated=a, decomposed=b)


@mr("PLQ-L1-16", TOOL, "L1", "estimate_resources: non-negative integers, LogicalQubits = #qubits, deterministic",
    NECESSARY, "VALID; definition of counts; resource_analysis.py:133 LogicalQubits = cirq.num_qubits(element); "
    "the only randomness is seeded (l.182 random.seed(seed=0)); the per-gate LRU cache (l.51) returns the "
    "same value")
def l1_16(rng):
    c = gen_circuit(rng)
    profile = rng.random() < 0.5
    inp = {"c": c, "profile": profile}
    with attach_input(inp):
        cc = build(c)
        r1, r2 = est(cc, profile=profile), est(build(c), profile=profile)
    probs = []
    for k, v in r1.items():
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            probs.append(f"{k}={v!r} is not a non-negative int")
    if r1.get("LogicalQubits") != len(cc.all_qubits()):
        probs.append("LogicalQubits != number of qubits")
    if r1 != r2:
        probs.append("two calls differ")
    return (violation if probs else ok)(inp, first=r1, second=r2, problems=probs)


# ======================================================================================
# L2: scheduling (schedule_circuit under an architecture model)
# ======================================================================================
@mr("PLQ-L2-01", TOOL, "L2", "Series composition: max(t1,t2) <= time(c1;c2) <= t1+t2", OBSERVATION,
    "COMPOSE on a scheduled metric (Lemma 1 consequence): only bounds, and nothing documents that factory pools "
    "or the greedy list scheduler (scheduler.py:749-784) do not cross the boundary")
def l2_01(rng):
    c1, c2, arch = gen_circuit(rng), gen_circuit(rng), gen_arch(rng)
    inp = {"c1": c1, "c2": c2, "arch": arch}
    with attach_input(inp):
        t1_, t2_ = core_sched(sched(build(c1), arch))["time"], core_sched(sched(build(c2), arch))["time"]
        t = core_sched(sched(build(c1 + c2), arch))["time"]
    good = max(t1_, t2_) <= t <= t1_ + t2_
    return (ok if good else violation)(inp, t1=t1_, t2=t2_, t=t)


@mr("PLQ-L2-02", TOOL, "L2", "Qubit relabelling leaves the schedule (time, T-depth, qubits, profile) unchanged",
    NECESSARY, "REWRITE; source: gates are classified by str(op)[:2], i.e. by gate name only "
    "(Instruction.py:42-43,161-166; scheduler.py:708-734); qubits are used only as dict keys/equality "
    "(DAG.py:44-122 dependency_log, scheduler.py:411-490 resources); all orders are insertion orders of the "
    "op sequence, which a relabelling preserves. Precondition: basic gates only, decomp_level=0")
def l2_02(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    mp = _rand_relabel(rng, c, rng.random() < 0.5)
    inp = {"c": c, "mapping": [[k, v] for k, v in mp.items()], "arch": arch}
    with attach_input(inp):
        r1 = core_sched(sched(build(c), arch))
        r2 = core_sched(sched(build(relabel(c, mp)), arch))
    return (ok if r1 == r2 else violation)(inp, source=r1, followup=r2)


@mr("PLQ-L2-03", TOOL, "L2", "Appending gates does not decrease time or T-depth", OBSERVATION,
    "GROW on a greedy list schedule: appended gates may commute forward and take factory states; no lemma "
    "applies (Lemma 2 needs an exact optimiser)")
def l2_03(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    n = max(qubits_of(c)) + 1
    c2 = c + gen_circuit(rng, n_qubits=n, n_ops=rng.randint(1, 5))
    inp = {"c": c, "followup": c2, "arch": arch}
    with attach_input(inp):
        r1, r2 = core_sched(sched(build(c), arch)), core_sched(sched(build(c2), arch))
    good = r2["time"] >= r1["time"] and r2["tdepth"] >= r1["tdepth"]
    return (ok if good else violation)(inp, source=r1, followup=r2)


@mr("PLQ-L2-04", TOOL, "L2", "Adding a T factory or raising a production limit does not increase time",
    OBSERVATION, "ENLARGE; Lemma 2 premise fails: the scheduler is greedy (scheduler.py:749-784) and picks "
    "the first available factory (scheduler_utils.py:250-267), it does not optimise over a feasible set")
def l2_04(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    arch2 = json.loads(json.dumps(arch))
    if rng.random() < 0.5:
        arch2["T"].append(list(rng.choice(arch["T"])))
        how = "extra T factory"
    else:
        i = rng.randrange(len(arch2["T"]))
        arch2["T"][i][2] += rng.randint(1, 5)
        how = "higher production limit"
    inp = {"c": c, "arch": arch, "arch_enlarged": arch2, "how": how}
    with attach_input(inp):
        t1_, t2_ = core_sched(sched(build(c), arch))["time"], core_sched(sched(build(c), arch2))["time"]
    return (ok if t2_ <= t1_ else violation)(inp, before=t1_, after=t2_)


@mr("PLQ-L2-05", TOOL, "L2", "A slower (integer) gate time does not decrease total time", OBSERVATION,
    "PERTURB; Lemma 3 premise fails: greedy list scheduling, factory pools refill with elapsed time "
    "(scheduler_utils.py:320-355), so Graham-type anomalies are possible")
def l2_05(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    key = rng.choice(["H", "S", "CX", "CZ", "PAULI"])
    arch2 = dict(arch)
    arch2[key] = arch[key] + 50 * rng.randint(1, 4)
    inp = {"c": c, "arch": arch, "arch_slower": arch2, "key": key}
    with attach_input(inp):
        t1_, t2_ = core_sched(sched(build(c), arch))["time"], core_sched(sched(build(c), arch2))["time"]
    return (ok if t2_ >= t1_ else violation)(inp, before=t1_, after=t2_)


@mr("PLQ-L2-06", TOOL, "L2", "Tighter scheduler precision does not decrease T or H counts of the gate profile",
    NECESSARY, "PERTURB (closed form): scheduler.py:787-803 rotation_to_t t = int(gauss(3.02 log2(1/p)+0.77, "
    "2.06)) after random.seed(0), cliff = 2t+1; l.711-723 adds them per rotation; docstring l.824 "
    "'rotation_gate_precision: precision used to decompose rotations into T-gates'")
def l2_06(rng):
    c = gen_circuit(rng)
    if n_rot(c) == 0:
        c = c + [["RY", [0], rng.randint(1, 96)]]
    e1 = _eps(rng)
    e2 = e1 / rng.choice([2, 10, 100])
    inp = {"c": c, "eps_loose": e1, "eps_tight": e2}
    with attach_input(inp):
        p1 = core_sched(sched(build(c), None, rotation_gate_precision=e1))["profile"]
        p2 = core_sched(sched(build(c), None, rotation_gate_precision=e2))["profile"]
    bad = [k for k in ("T", "H") if p2[k] < p1[k]]
    return (violation if bad else ok)(inp, loose=p1, tight=p2)


@mr("PLQ-L2-07", TOOL, "L2", "Scaling all gate and factory times by k=2^j scales total time by k, rest unchanged",
    NECESSARY, "SCALE, Lemma 4 + source: times enter only through sums, order comparisons and "
    "floor((1/p)*elapsed*s) (scheduler_utils.py:334), which is invariant under common scaling and exact in "
    "binary floating point for k a power of two; with success_prob=1 the random.random() test (l.347) is "
    "always true; T-depth/profile do not use times (scheduler.py:610-739). Precondition: integer times, s=1, "
    "basic gates")
def l2_07(rng):
    c, arch, k = gen_circuit(rng), gen_arch(rng), rng.choice([2, 4, 8])
    inp = {"c": c, "arch": arch, "k": k}
    with attach_input(inp):
        r1 = core_sched(sched(build(c), arch))
        r2 = core_sched(sched(build(c), scale_arch(arch, k)))
    exp = dict(r1, time=k * r1["time"])
    return (ok if r2 == exp else violation)(inp, expected=exp, got=r2)


@mr("PLQ-L2-08", TOOL, "L2", "Independent chains of H/S/Y gates: time = max over qubits of summed gate times",
    NECESSARY, "FORMULA, mixed: architecture docstring (scheduler_utils.py:208-211 'Returns an integer "
    "execution time given a type of gate'; notebook 'A gate which is not reliant on a magic state factory can "
    "simply be keyed to an integer'); Scheduler.schedule docstring scheduler.py:750-757 (an instruction "
    "executes as soon as it is free and its resources are available); Clifford gates are unlimited "
    "(limits['Clifford']=1e8, scheduler_utils.py:202-203); H,S,Y take an 'All' dependency (Instruction.py:79-87), "
    "so a chain on one qubit is serial. T-depth 0; profile counts equal the gate counts")
def l2_08(rng):
    arch = gen_arch(rng)
    n = rng.randint(1, 4)
    chains = [[rng.choice(["H", "S", "Y"]) for _ in range(rng.randint(1, 6))] for _ in range(n)]
    pos, spec = [0] * n, []
    while any(pos[i] < len(chains[i]) for i in range(n)):
        i = rng.choice([i for i in range(n) if pos[i] < len(chains[i])])
        spec.append([chains[i][pos[i]], [i], None])
        pos[i] += 1
    tm = {"H": arch["H"], "S": arch["S"], "Y": arch["PAULI"]}
    inp = {"c": spec, "arch": arch}
    with attach_input(inp):
        r = core_sched(sched(build(spec), arch))
    exp_prof = {k: 0 for k in PROFILE_KEYS}
    for g, _, _ in spec:
        exp_prof[{"H": "H", "S": "S", "Y": "Pauli (X, Y, Z)"}[g]] += 1
    exp = {"time": max(sum(tm[g] for g in ch) for ch in chains), "tdepth": 0, "qubits": n, "profile": exp_prof}
    return (ok if r == exp else violation)(inp, expected=exp, got=r)


@mr("PLQ-L2-09", TOOL, "L2", "Schedule validity: integer time >= 0, 1{T>0} <= T-depth <= #T, qubits = #qubits",
    NECESSARY, "VALID; docstring scheduler.py:48 't_depth: keeps track of the number of timesteps which include "
    "a T-gate' (so it is at most the number of T gates and at least 1 if there is one); l.818 'Number of qubits "
    "used'; for basic-gate circuits no ancilla is allocated")
def l2_09(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    inp = {"c": c, "arch": arch}
    with attach_input(inp):
        r = core_sched(sched(build(c), arch))
    nt, probs = r["profile"]["T"], []
    if not isinstance(r["time"], int) or r["time"] < 0:
        probs.append("time not a non-negative int")
    if not (r["tdepth"] <= nt and (nt == 0 or r["tdepth"] >= 1)):
        probs.append("T-depth outside [1{T>0}, #T]")
    if r["qubits"] != len(qubits_of(c)):
        probs.append("qubits != number of circuit qubits")
    return (violation if probs else ok)(inp, got=r, problems=probs)


@mr("PLQ-L2-10", TOOL, "L2", "Scheduling is deterministic when every factory has success_prob = 1", NECESSARY,
    "VALID; the only random draws are random.random() < success_prob (scheduler_utils.py:347), always true "
    "for success_prob=1, and seeded rotation draws (scheduler.py:797); fresh architecture objects per call "
    "(factory state is per object, reset at scheduler.py:781)")
def l2_10(rng):
    c, arch = gen_circuit(rng), gen_arch(rng)
    inp = {"c": c, "arch": arch}
    with attach_input(inp):
        r1, r2 = core_sched(sched(build(c), arch)), core_sched(sched(build(c), arch))
    return (ok if r1 == r2 else violation)(inp, first=r1, second=r2)


@mr("PLQ-L2-11", TOOL, "L2", "Scheduling with success_prob < 1 gives the same result twice", OBSERVATION,
    "VALID-determinism; random.random() on the global RNG (scheduler_utils.py:347) is not seeded by the "
    "scheduler except as a side effect of rotation_to_t (scheduler.py:797); nothing documents determinism")
def l2_11(rng):
    c = gen_circuit(rng)
    if not any(g in G1_T for g, _, _ in c):
        c = c + [["T", [0], None]] * rng.randint(1, 4)
    arch = gen_arch(rng, success=rng.choice([0.3, 0.5, 0.7, 0.9]))
    inp = {"c": c, "arch": arch}
    with attach_input(inp):
        r1, r2 = core_sched(sched(build(c), arch)), core_sched(sched(build(c), arch))
    return (ok if r1 == r2 else violation)(inp, first=r1, second=r2)


# ======================================================================================
# L3: interface
# ======================================================================================
@mr("PLQ-L3-01", TOOL, "L3", "circuit_precision=delta equals rotation_gate_precision=delta/R", NECESSARY,
    "PATH; docstring resource_analysis.py:122 'circuit_precision: If not None, the approximation error for each "
    "rotation gate will be bounded by circuit_precision divided by the number of rotation gates'; R = profile "
    "Rotations; float division delta/R computed identically")
def l3_01(rng):
    c = gen_circuit(rng)
    if n_rot(c) == 0:
        c = c + [["RZ", [0], rng.randint(1, 96)]]
    delta = _eps(rng)
    inp = {"c": c, "circuit_precision": delta}
    with attach_input(inp):
        R = est(build(c), profile=True)["Rotations"]
        r1 = est(build(c), circuit_precision=delta)
        r2 = est(build(c), rotation_gate_precision=delta / R)
    return (ok if r1 == r2 else violation)(inp, circuit_precision=r1, gate_precision=r2, R=R)


@mr("PLQ-L3-02", TOOL, "L3", "estimate_resources: gate, operation and one-op circuit give the same result",
    NECESSARY, "PATH; docstring resource_analysis.py:120 'circuit_element: element to estimate resources of. "
    "Can be circuit, gate, or operation'; l.83-95 all three reach _pylqt_t_complexity_for_gate_or_op on the "
    "same gate; l.133 cirq.num_qubits is defined for all three")
def l3_02(rng):
    cirq = _cirq()
    g = rng.choice(ALPHABET + ["CCZ", "CSWAP"])
    k = 3 if g in G3 + ["CCZ", "CSWAP"] else 2 if g in G2 else 1
    qs = rng.sample(range(5), k)
    a = rng.randint(1, 96) if g in G1_ROT else None
    profile = rng.random() < 0.5
    inp = {"gate": g, "qubits": qs, "angle": a, "profile": profile}
    with attach_input(inp):
        op = _op(cirq, g, qs, a)
        rs = {"gate": est(op.gate, profile=profile), "operation": est(op, profile=profile),
              "circuit": est(cirq.Circuit(op), profile=profile)}
    same = rs["gate"] == rs["operation"] == rs["circuit"]
    return (ok if same else violation)(inp, **rs)


QASM_NAME = {"H": "h", "S": "s", "SDG": "sdg", "T": "t", "TDG": "tdg", "X": "x", "Y": "y", "Z": "z",
             "CX": "cx", "CZ": "cz", "CCX": "ccx"}


def to_qasm_lines(spec) -> List[str]:
    """QASM lines in the format of the scheduling notebook example ('cx q[18], q[7]', no semicolon)."""
    return [f"{QASM_NAME[g]} " + ", ".join(f"q[{q}]" for q in qs) for g, qs, _ in spec]


@mr("PLQ-L3-03", TOOL, "L3", "Scheduler: QASM lines vs the same cirq circuit give the same schedule",
    OBSERVATION, "PATH; notebook: 'you can input a qasm string (or list of qasm strings)' but 'a number of "
    "features will not be available when using qasm input'; docstring scheduler.py:814 says only cirq.Circuit "
    "is supported. No equivalence is documented")
def l3_03(rng):
    c = gen_circuit(rng, alphabet=G1_CLIFF + G1_T + G2 + G3)
    lines = to_qasm_lines(c)
    inp = {"c": c, "qasm": lines}
    with attach_input(inp):
        r1 = core_sched(sched(build(c), None))
        r2 = core_sched(sched(list(lines), None))
    return (ok if r1 == r2 else violation)(inp, cirq=r1, qasm=r2)


@mr("PLQ-L3-04", TOOL, "L3", "Recursive and hierarchical decomposition protocols give the same schedule",
    OBSERVATION, "PATH; notebook: 'Method of advanced decomposition to be used for complex operations' -- the "
    "two protocols are offered as alternatives, no equivalence is stated")
def l3_04(rng):
    n = rng.randint(3, 4)
    c = gen_circuit(rng, n_qubits=n, alphabet=G1_CLIFF + G1_T + G2 + ["SWAP", "CSWAP"])
    inp = {"c": c}
    sch = _sch()
    with attach_input(inp):
        r1 = core_sched(sched(build(c), None, decomposition_protocol=sch.decomposition_protocol.recursive))
        r2 = core_sched(sched(build(c), None, decomposition_protocol=sch.decomposition_protocol.hierarchical))
    return (ok if r1 == r2 else violation)(inp, recursive=r1, hierarchical=r2)


@mr("PLQ-L3-05", TOOL, "L3", "Scheduler gate-profile T equals estimate_resources T (same precision, no Toffoli)",
    OBSERVATION, "PATH; both use 3.02 log2(1/eps)+0.77 (resource_analysis.py:174-187, scheduler.py:787-803) but "
    "nothing documents that the two counts agree")
def l3_05(rng):
    c = gen_circuit(rng, alphabet=G1_CLIFF + G1_T + G1_ROT + G2)
    eps = _eps(rng)
    inp = {"c": c, "precision": eps}
    with attach_input(inp):
        te = est(build(c), rotation_gate_precision=eps)["T"]
        ts = core_sched(sched(build(c), None, rotation_gate_precision=eps))["profile"]["T"]
    return (ok if te == ts else violation)(inp, estimate=te, scheduler=ts)


def _sched_json(circuit, arch_spec):
    d = tempfile.mkdtemp(prefix="plq_json_")
    try:
        base = os.path.join(d, "out")
        r = sched(circuit, arch_spec, json_output_filename=base)
        with open(base + ".json") as f:
            j = json.load(f)
    finally:
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
        os.rmdir(d)
    return r, j


@mr("PLQ-L3-06", TOOL, "L3", "JSON output of schedule_circuit contains the returned results", NECESSARY,
    "ROUNDTRIP; docstring scheduler.py:834 'json_output_filename: if set, results will write to JSON file named "
    "according to input string'; notebook 'results dictionary will output to a JSON file named according to "
    "the input'")
def l3_06(rng):
    c = gen_circuit(rng)
    arch = gen_arch(rng) if rng.random() < 0.5 else None
    inp = {"c": c, "arch": arch}
    with attach_input(inp):
        r, j = _sched_json(build(c), arch)
    r = json.loads(json.dumps(r))
    diff = {k: [r[k], j.get(k)] for k in r if j.get(k) != r[k]}
    return (violation if diff else ok)(inp, differences=diff)


def _expected_input_params(spec):
    names = {"T": "T", "H": "H", "S": "S", "CX": "CX", "CCX": "Toffoli", "CZ": "CZ",
             "PAULI": "Pauli (X, Y, Z)", "MISC": "Measurement/Reset"}
    times, facs = {}, {}
    for k in ARCH_ORDER:
        v = spec[k]
        if isinstance(v, list):
            facs[names[k]] = {f"Factory {i} parameters": {"Production time": p, "Consumption time": c,
                                                          "Production limit": l, "Success probability": s}
                              for i, (p, c, l, s) in enumerate(v)}
        else:
            times[names[k]] = str(v)
    return times, facs


def _check_input_params(j, spec, default: bool):
    times, facs = _expected_input_params(spec)
    ip = j.get("Input parameters", {})
    got_times = {k: ip.get("Gate times", {}).get(k) for k in times}
    if default:  # the default branch writes ints and single-factory dicts (scheduler.py:980-1005)
        got_times = {k: (str(v) if v is not None else None) for k, v in got_times.items()}
        got_facs = {}
        for k, v in ip.get("Factory Configurations", {}).items():
            got_facs[k] = v if "Factory 0 parameters" in v else {"Factory 0 parameters": v}
    else:
        got_facs = ip.get("Factory Configurations", {})
    diffs = {}
    if got_times != times:
        diffs["Gate times"] = [times, got_times]
    if got_facs != facs:
        diffs["Factory Configurations"] = [facs, got_facs]
    return diffs


@mr("PLQ-L3-07", TOOL, "L3", "JSON 'Input parameters' equal the user-supplied architecture", NECESSARY,
    "ROUNDTRIP; notebook: 'If JSON output is specified, all input architecture parameters will be included in "
    "that file.' Compared: integer gate times and factory parameters (production/consumption time, limit, "
    "success probability)")
def l3_07(rng):
    c, arch = gen_circuit(rng), gen_arch(rng, success=rng.choice([1, 1, 0.5, 0.9]))
    inp = {"c": c, "arch": arch}
    with attach_input(inp):
        _, j = _sched_json(build(c), arch)
    diffs = _check_input_params(j, arch, default=False)
    return (violation if diffs else ok)(inp, differences=diffs)


@mr("PLQ-L3-08", TOOL, "L3", "JSON 'Input parameters' for the default architecture equal architecture() defaults",
    OBSERVATION, "ROUNDTRIP; the notebook sentence covers 'input' parameters; whether the implicit default "
    "counts as input is not stated. NOTE: the default branch scheduler.py:979-1006 was read before "
    "classification (it hard-codes success_prob 0.7 and Measurement/Reset 100, while architecture() at "
    "scheduler_utils.py:170-180 uses 1 and 0), so this relation is not a blind test")
def l3_08(rng):
    c = gen_circuit(rng)
    inp = {"c": c}
    with attach_input(inp):
        _, j = _sched_json(build(c), None)
    diffs = _check_input_params(j, default_arch_spec(), default=True)
    return (violation if diffs else ok)(inp, differences=diffs)


@mr("PLQ-L3-09", TOOL, "L3", "write_resource_estimation_json records the T and qubit counts it is given",
    NECESSARY, "ROUNDTRIP; docstring resource_analysis.py:273-275 'Accepts a nested dictionary of resource "
    "estimates and writes to a formatted JSON file'; l.277-295 one entry per model with num_logical_qubits / "
    "num_t_gates (expected_* equal them when no improvement factor is given)")
def l3_09(rng):
    models = {f"m{i}": gen_circuit(rng) for i in range(rng.randint(1, 3))}
    inp = {"models": models}
    d = tempfile.mkdtemp(prefix="plq_rej_")
    try:
        with attach_input(inp):
            ests = {m: est(build(c)) for m, c in models.items()}
            app = os.path.join(d, "app")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ra().write_resource_estimation_json(ests, application_id=app, category="test",
                                                     plot_legend_name="x", plot_color="k")
            with open(app + ".json") as f:
                j = json.load(f)
    finally:
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
        os.rmdir(d)
    exp = [{"num_logical_qubits": e["LogicalQubits"], "num_t_gates": e["T"],
            "expected_num_logical_qubits": e["LogicalQubits"], "expected_num_t_gates": e["T"]}
           for e in ests.values()]
    got = j.get("logical_resource_estimates")
    return (ok if got == exp else violation)(inp, expected=exp, got=got)
