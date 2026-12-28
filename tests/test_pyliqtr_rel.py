"""Unit tests for the pyLIQTR metamorphic relations (metare/relations/pyliqtr_rel.py), experiment E7.

Groups:
  1. registry sanity and helpers (generator, hand-computed known inputs);
  2. every MR runs on unmodified pyLIQTR without errors from our code; inputs are JSON-serialisable;
  3. fault injection: for every NECESSARY MR an artificial fault is monkeypatched into pyLIQTR (or the
     observed output is tampered with) and the MR must report more violations than on the unmodified tool.

Run in the conda env ``e7-pyliqtr`` (pyLIQTR 1.4.2).
"""
from __future__ import annotations

import itertools
import json
import math
import random

import pytest

pytest.importorskip("pyLIQTR", reason="pyLIQTR relations are tested in the conda env e7-pyliqtr")

import cirq  # noqa: E402
import pyLIQTR.scheduler.scheduler as SCH  # noqa: E402
import pyLIQTR.scheduler.scheduler_utils as SU  # noqa: E402
import pyLIQTR.utils.resource_analysis as RA  # noqa: E402
from qualtran.cirq_interop.t_complexity_protocol import TComplexity  # noqa: E402

from metare import core  # noqa: E402
from metare.relations import pyliqtr_rel as pr  # noqa: E402

MRS = {m.id: m for m in core.load_relations(["pyliqtr"])}
NECESSARY_IDS = sorted(i for i, m in MRS.items() if m.kind == core.NECESSARY)
OBSERVATION_IDS = {"PLQ-L1-15", "PLQ-L2-01", "PLQ-L2-03", "PLQ-L2-04", "PLQ-L2-05", "PLQ-L2-11",
                   "PLQ-L3-03", "PLQ-L3-04", "PLQ-L3-05", "PLQ-L3-08"}


_CLEAR_PYLQT = RA._pylqt_t_complexity_for_gate_or_op.cache_clear  # captured before any monkeypatch


def clear_caches():
    _CLEAR_PYLQT()
    from qualtran.cirq_interop.t_complexity_protocol import t_complexity
    t_complexity.cache_clear()


def run_cases(mr_id: str, n: int, seed: int = 7):
    return [core.execute(MRS[mr_id], core.case_rng(seed, mr_id, i)) for i in range(n)]


def count(outs, verdict):
    return sum(o.verdict == verdict for o in outs)


# ----------------------------------------------------------------------------------------
# 1. registry and helpers
# ----------------------------------------------------------------------------------------
def test_registry_is_complete_and_documented():
    assert len(MRS) == 36
    for m in MRS.values():
        assert m.tool == "pyliqtr" and m.layer in ("L1", "L2", "L3") and m.id.startswith(f"PLQ-{m.layer}-")
        assert len(m.basis) > 40, m.id
    assert {i for i, m in MRS.items() if m.kind == core.OBSERVATION} == OBSERVATION_IDS


def test_generator_is_deterministic_and_valid():
    a = pr.gen_circuit(random.Random(3))
    assert a == pr.gen_circuit(random.Random(3))
    for s in range(50):
        c = pr.gen_circuit(random.Random(s))
        for g, qs, ang in c:
            assert len(set(qs)) == len(qs) == pr._arity(g)
            assert (ang is not None) == (g in pr.G1_ROT)
        pr.build(c)  # builds without error
        json.dumps(c)


def test_t1_reimplementation_matches_documented_constants():
    # documented mean 3.02*log2(1/eps)+0.77 (resource_analysis.py:175-176); the seeded draw is within 4 sigma
    for eps in (1e-3, 1e-6, 1e-10):
        assert abs(pr.t1(eps) - (3.02 * math.log2(1 / eps) + 0.77)) <= 4 * 2.06 + 1


def test_known_input_estimate_hand_computed():
    # H, T, CNOT, Rz(pi/97): 2 Cliffords, 1 T, 1 rotation, 2 qubits (counted by hand)
    c = [["H", [0], None], ["T", [1], None], ["CX", [0, 1], None], ["RZ", [0], 1]]
    assert pr.est(pr.build(c), profile=True) == {"LogicalQubits": 2, "T": 1, "Clifford": 2, "Rotations": 1}


def test_known_input_schedule_hand_computed():
    # one T gate with an empty pool: production + consumption time (scheduler_utils.py:342-349)
    r = pr.core_sched(pr.sched(pr.build([["T", [0], None]]), pr.default_arch_spec()))
    assert r["time"] == 200 and r["tdepth"] == 1 and r["qubits"] == 1
    # three H gates on one qubit, 100 each
    r = pr.core_sched(pr.sched(pr.build([["H", [0], None]] * 3), pr.default_arch_spec()))
    assert r["time"] == 300 and r["tdepth"] == 0 and r["profile"]["H"] == 3


def test_scale_arch_and_qasm_lines():
    a = {"T": [[100, 50, 3, 1]], "H": 50, "S": 100, "CX": 150, "CCX": [[200, 100, 2, 1]], "CZ": 50,
         "PAULI": 50, "MISC": 0}
    b = pr.scale_arch(a, 4)
    assert b["T"] == [[400, 200, 3, 1]] and b["H"] == 200 and b["MISC"] == 0
    assert pr.to_qasm_lines([["CX", [3, 1], None], ["TDG", [0], None]]) == ["cx q[3], q[1]", "tdg q[0]"]


# ----------------------------------------------------------------------------------------
# 2. every MR runs on unmodified pyLIQTR
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mr_id", sorted(MRS))
def test_mr_runs_without_framework_errors(mr_id):
    outs = run_cases(mr_id, 8)
    for o in outs:
        assert o.verdict in (core.PASS, core.VIOLATION, core.SKIP, core.ERROR)
        assert o.input, "outcome must carry a reproducible input"
        if o.verdict == core.ERROR:
            frames = [l for l in o.detail["traceback"].splitlines() if l.strip().startswith("File ")]
            assert "site-packages" in frames[-1], o.detail["traceback"]
    assert count(outs, core.PASS) + count(outs, core.VIOLATION) >= 6, "MR is skipped or errors too often"


def test_outcome_inputs_are_json_serialisable():
    for mr_id in sorted(MRS):
        for o in run_cases(mr_id, 3, seed=11):
            json.dumps(o.input)
            json.dumps(o.detail, default=str)


# ----------------------------------------------------------------------------------------
# 3. fault injection
# ----------------------------------------------------------------------------------------
def _wrap_complexity(mp, fn):
    orig = RA.pylqt_t_complexity
    mp.setattr(RA, "pylqt_t_complexity", lambda stc: fn(stc, orig(stc)))


def f_extra_t_per_call(mp):
    """Every call reports one T gate too many (not additive)."""
    _wrap_complexity(mp, lambda stc, r: r + TComplexity(t=1))


def f_qubit_dependent(mp):
    """Cost depends on qubit names."""
    def fn(stc, r):
        if isinstance(stc, cirq.Circuit):
            return r + TComplexity(t=sum(q.x if isinstance(q, cirq.LineQubit) else len(q.name) for q in stc.all_qubits()))
        return r
    _wrap_complexity(mp, fn)


def f_moment_dependent(mp):
    """Cost depends on the moment structure."""
    _wrap_complexity(mp, lambda stc, r: r + TComplexity(clifford=len(stc)) if isinstance(stc, cirq.Circuit) else r)


def f_h_counts_as_t(mp):
    """Hadamard misclassified as a T gate."""
    orig = RA._pylqt_t_complexity_for_gate_or_op
    mp.setattr(RA, "_pylqt_t_complexity_for_gate_or_op",
               lambda g: TComplexity(t=1) if getattr(g, "gate", g) == cirq.H else orig(g))


def f_even_length_halved(mp):
    """Counts halved for circuits with an even number of operations (not monotone)."""
    def fn(stc, r):
        if isinstance(stc, cirq.Circuit) and len(list(stc.all_operations())) % 2 == 0:
            return TComplexity(r.t // 2, r.clifford // 2, r.rotations // 2)
        return r
    _wrap_complexity(mp, fn)


def f_t1_decreasing(mp):
    """Rotation synthesis cost decreases with tighter precision."""
    def bad(num_rotation_gates, gate_precision=1e-8, circuit_precision=None, seed=0):
        p = circuit_precision / num_rotation_gates if circuit_precision is not None else gate_precision
        return int(200 - 3.02 * math.log2(1 / p)) * num_rotation_gates
    mp.setattr(RA, "get_T_counts_from_rotations", bad)


def f_circuit_precision_not_divided(mp):
    """circuit_precision used per rotation, not divided by the number of rotations."""
    orig = RA.get_T_counts_from_rotations

    def bad(num_rotation_gates, gate_precision=1e-8, circuit_precision=None, seed=0):
        if circuit_precision is not None:
            return orig(num_rotation_gates, gate_precision=circuit_precision, seed=seed)
        return orig(num_rotation_gates, gate_precision=gate_precision, seed=seed)
    mp.setattr(RA, "get_T_counts_from_rotations", bad)


def f_decomposition_doubled(mp):
    """Decomposition-based costs doubled."""
    orig = RA._from_cirq_decomposition
    mp.setattr(RA, "_from_cirq_decomposition", lambda s: (lambda r: None if r is None else 2 * r)(orig(s)))


def f_nondeterministic(mp):
    ctr = itertools.count()
    _wrap_complexity(mp, lambda stc, r: r + TComplexity(t=next(ctr) % 2))


def f_negative_count(mp):
    _wrap_complexity(mp, lambda stc, r: TComplexity(-1 - r.t, r.clifford, r.rotations))


def f_circuit_path_differs(mp):
    """estimate_resources on a Circuit reports one more T than on the gate/operation."""
    orig = RA.estimate_resources

    def bad(el, *a, **kw):
        r = orig(el, *a, **kw)
        if isinstance(el, cirq.Circuit):
            r["T"] += 1
        return r
    mp.setattr(RA, "estimate_resources", bad)


def f_write_json_drops_t(mp):
    orig = RA.write_resource_estimation_json

    def bad(estimates, *a, **kw):
        est = {m: dict(v, T=v["T"] + 1) for m, v in estimates.items()}
        return orig(est, *a, **kw)
    mp.setattr(RA, "write_resource_estimation_json", bad)


def f_sched_extra_count(mp):
    """The scheduler's gate profile starts at H=1 instead of 0 (not additive)."""
    orig = SCH.Scheduler.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        self.gate_profile["H"] += 1
    mp.setattr(SCH.Scheduler, "__init__", init)


def f_sched_qubit_dependent(mp):
    """Execution time depends on the qubit name."""
    orig = SCH.Scheduler.assign_execution_time

    def bad(self, inst):
        t = orig(self, inst)
        return t + (1 if str(inst.qubits[0]) < "q(1)" else 0)
    mp.setattr(SCH.Scheduler, "assign_execution_time", bad)


def f_sched_t1_decreasing(mp):
    def bad(self, inst, precision):
        t = int(200 - 3.02 * math.log2(1 / precision))
        return (2 * t + 1, t)
    mp.setattr(SCH.Scheduler, "rotation_to_t", bad)


def f_gate_time_plus_one(mp):
    """Every gate time is one unit longer (not homogeneous; wrong closed form)."""
    orig = SU.architecture.__getitem__

    def bad(self, key, global_time):
        r = orig(self, key, global_time)
        return None if r is None else r + 1
    mp.setattr(SU.architecture, "__getitem__", bad)


def f_tdepth_inflated(mp):
    orig = SCH.Scheduler.parallelism_analysis

    def bad(self, insts):
        orig(self, insts)
        self.t_depth += 1
    mp.setattr(SCH.Scheduler, "parallelism_analysis", bad)


def f_sched_nondeterministic(mp):
    ctr = itertools.count()
    orig = SCH.Scheduler.assign_execution_time
    mp.setattr(SCH.Scheduler, "assign_execution_time", lambda self, inst: orig(self, inst) + next(ctr) % 2)


def _bad_dump(mp, change):
    orig = SCH.json.dump

    def bad(obj, fp, *a, **kw):
        obj = json.loads(json.dumps(obj))
        change(obj)
        return orig(obj, fp, *a, **kw)
    mp.setattr(SCH.json, "dump", bad)


def f_json_time_off_by_one(mp):
    _bad_dump(mp, lambda o: o.__setitem__("Total time for execution", o["Total time for execution"] + 1))


def f_json_factory_param_wrong(mp):
    def change(o):
        for fac in o["Input parameters"]["Factory Configurations"].values():
            for v in fac.values():
                if isinstance(v, dict):
                    v["Production time"] += 1
                else:
                    fac["Production time"] += 1
                    break
    _bad_dump(mp, change)


FAULTS = {
    "PLQ-L1-01": [f_extra_t_per_call],
    "PLQ-L1-02": [f_extra_t_per_call],
    "PLQ-L1-03": [f_extra_t_per_call],
    "PLQ-L1-04": [f_extra_t_per_call],
    "PLQ-L1-05": [f_sched_extra_count],
    "PLQ-L1-06": [f_qubit_dependent],
    "PLQ-L1-07": [f_moment_dependent],
    "PLQ-L1-08": [f_h_counts_as_t],
    "PLQ-L1-09": [f_h_counts_as_t],
    "PLQ-L1-10": [f_even_length_halved],
    "PLQ-L1-11": [f_t1_decreasing],
    "PLQ-L1-12": [f_extra_t_per_call, f_circuit_precision_not_divided],
    "PLQ-L1-13": [f_t1_decreasing],
    "PLQ-L1-14": [f_decomposition_doubled],
    "PLQ-L1-16": [f_nondeterministic, f_negative_count],
    "PLQ-L2-02": [f_sched_qubit_dependent],
    "PLQ-L2-06": [f_sched_t1_decreasing],
    "PLQ-L2-07": [f_gate_time_plus_one],
    "PLQ-L2-08": [f_gate_time_plus_one],
    "PLQ-L2-09": [f_tdepth_inflated],
    "PLQ-L2-10": [f_sched_nondeterministic],
    "PLQ-L3-01": [f_circuit_precision_not_divided],
    "PLQ-L3-02": [f_circuit_path_differs],
    "PLQ-L3-06": [f_json_time_off_by_one],
    "PLQ-L3-07": [f_json_factory_param_wrong],
    "PLQ-L3-09": [f_write_json_drops_t],
}
FAULT_CASES = [(i, f) for i, fs in sorted(FAULTS.items()) for f in fs]


def test_every_necessary_mr_has_a_fault_injection_test():
    assert sorted(FAULTS) == NECESSARY_IDS


@pytest.mark.parametrize("mr_id,fault", FAULT_CASES, ids=[f"{i}:{f.__name__}" for i, f in FAULT_CASES])
def test_fault_is_detected(mr_id, fault, monkeypatch):
    n = 30
    clear_caches()
    baseline = count(run_cases(mr_id, n), core.VIOLATION)
    with monkeypatch.context() as mp:
        fault(mp)
        clear_caches()
        faulty = count(run_cases(mr_id, n), core.VIOLATION)
    clear_caches()
    assert faulty >= baseline + 3, f"{mr_id} did not expose {fault.__name__}: {baseline} -> {faulty} violations"
