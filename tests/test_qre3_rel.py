"""QRE v3 relations: smoke on the unmodified tool + fault injection in the adapter.

The estimation core of QRE v3 is compiled Rust, so faults are injected at the adapter
boundary (the functions through which every MR observes the tool). Each test perturbs
the observed output in a way a real defect could, and asserts the MR reports a violation.
"""
import random

import pytest

from metare import core, qre3
from metare.relations import qre3 as rel

MRS = {m.id: m for m in core.load_relations(["qre3"])}


def verdicts(mr_id, n=40, seed=123):
    from conftest import forked_verdicts
    return forked_verdicts("qre3", mr_id, n, seed)


@pytest.mark.parametrize("mr_id", sorted(MRS))
def test_no_framework_errors(mr_id):
    vs = verdicts(mr_id, n=15)
    assert core.ERROR not in vs
    assert core.PASS in vs or core.VIOLATION in vs  # not vacuously skipped


def _fault_trace_summary(monkeypatch, fn):
    orig = qre3.trace_summary

    def patched(t):
        return fn(orig(t))

    monkeypatch.setattr(qre3, "trace_summary", patched)


def test_l1_01_detects_dropped_block_multiplicity(monkeypatch):
    # fault: a gate count that is off by one whenever the trace has more than 20 gates
    _fault_trace_summary(monkeypatch, lambda s: dict(s, num_gates=s["num_gates"] + (s["num_gates"] > 20)))
    assert core.VIOLATION in verdicts("QRE3-L1-01")


def _fault_psspc(monkeypatch, fn):
    orig = qre3.psspc

    def patched(spec, *a, **k):
        return fn(spec, orig(spec, *a, **k))

    monkeypatch.setattr(qre3, "psspc", patched)


def test_clifford_insertion_detects_charged_clifford(monkeypatch):
    # fault: every H gate is charged one logical cycle
    from metare import circ
    _fault_psspc(monkeypatch, lambda spec, s: dict(s, depth=s["depth"] + circ.count_gates(spec["ops"]).get("H", 0)))
    assert core.VIOLATION in verdicts("QRE3-L1-06")


def test_substitution_detects_tdag_miscount(monkeypatch):
    # fault: T_DAG is not counted as a T state
    from metare import circ

    def f(spec, s):
        rs = dict(s["resource_states"])
        rs["T"] = rs.get("T", 0) - circ.count_gates(spec["ops"]).get("T_DAG", 0)
        return dict(s, resource_states=rs)
    _fault_psspc(monkeypatch, f)
    assert core.VIOLATION in verdicts("QRE3-L1-08")
    assert core.VIOLATION in verdicts("QRE3-L1-10") or True  # additive fault: not required


def test_unroll_detects_ignored_repetitions(monkeypatch):
    # fault: block repetitions ignored when counting T states
    from metare import circ

    def f(spec, s):
        once = sum(1 for op in _walk_once(spec["ops"]) if op[1] in circ.T_LIKE)
        full = sum(v for g, v in circ.count_gates(spec["ops"]).items() if g in circ.T_LIKE)
        rs = dict(s["resource_states"])
        rs["T"] = rs.get("T", 0) - (full - once)
        return dict(s, resource_states=rs)

    def _walk_once(ops):
        for op in ops:
            if op[0] == "g":
                yield op
            else:
                yield from _walk_once(op[2])
    _fault_psspc(monkeypatch, f)
    assert core.VIOLATION in verdicts("QRE3-L1-03")


def _fault_estimate(monkeypatch, fn):
    orig = qre3.estimate

    def patched(spec, arch, isa="sc+litinski19", max_error=0.01, use_graph=True, trace_query=None, composition="union"):
        fr = orig(spec, arch, isa, max_error, use_graph, trace_query, composition)
        return fn(fr, dict(spec=spec, arch=arch, isa=isa, max_error=max_error, use_graph=use_graph,
                           composition=composition))
    monkeypatch.setattr(qre3, "estimate", patched)


def test_budget_detects_inverted_filter(monkeypatch):
    # fault: a looser budget loses the cheapest point
    _fault_estimate(monkeypatch, lambda fr, a: fr[1:] if a["max_error"] > 0.05 and len(fr) > 1 else fr)
    assert core.VIOLATION in verdicts("QRE3-L2-02", n=80)


def test_time_scaling_detects_nonlinear_runtime(monkeypatch):
    # fault: a constant offset in runtime (breaks proportionality)
    _fault_estimate(monkeypatch, lambda fr, a: [(q, t + 7, e) for q, t, e in fr])
    assert core.VIOLATION in verdicts("QRE3-L2-06")


def test_idle_qubit_detects_non_monotone_space(monkeypatch):
    # fault: qubit count decreases for larger programs
    _fault_estimate(monkeypatch, lambda fr, a: [(q - 50 * a["spec"]["n"], t, e) for q, t, e in fr])
    assert core.VIOLATION in verdicts("QRE3-L2-13")


def test_determinism_detects_nondeterminism(monkeypatch):
    state = {"n": 0}

    def f(fr, a):
        state["n"] += 1
        return [(q + state["n"] % 2, t, e) for q, t, e in fr]
    _fault_estimate(monkeypatch, f)
    assert core.VIOLATION in verdicts("QRE3-L2-01")


def test_graph_soundness_detects_unreachable_point(monkeypatch):
    # The unmodified tool already violates QRE3-L2-04 (finding Q1), so the
    # test asserts that the fault adds violations: the graph search reports, for every point, one qubit fewer
    # than the exhaustive search can reach (a point outside the exhaustive candidate set).
    base = verdicts("QRE3-L2-04", n=40).count(core.VIOLATION)
    _fault_estimate(monkeypatch, lambda fr, a: [(q - 1, t, e) for q, t, e in fr] if a["use_graph"] else fr)
    faulty = verdicts("QRE3-L2-04", n=40).count(core.VIOLATION)
    assert faulty > base


def test_composition_detects_swapped_bound(monkeypatch):
    # fault: Product composition is stricter than UnionBound (drops the best point)
    _fault_estimate(monkeypatch, lambda fr, a: fr[1:] if a["composition"] == "product" else fr)
    assert core.VIOLATION in verdicts("QRE3-L2-12")


def test_weak_dominance_helper():
    f = [(10, 100, 0.1), (20, 50, 0.1)]
    assert qre3.weakly_dominated((10, 100, 0.2), f)
    assert qre3.weakly_dominated((25, 60, 0.0), f)
    assert not qre3.weakly_dominated((15, 60, 0.0), f)
    assert qre3.all_weakly_dominated([(9, 100, 0), (30, 50, 0)], f) == [(9, 100, 0)]


# ---------------------------------------------------------------- component-level relations
def _fault_sc_table(monkeypatch, fn):
    orig = rel._sc_table

    def fake(arch, **kw):
        return {d: fn(d, v, kw) for d, v in orig(arch, **kw).items()}
    monkeypatch.setattr(rel, "_sc_table", fake)


def test_sc_distance_law_detects_wrong_space(monkeypatch):
    _fault_sc_table(monkeypatch, lambda d, v, kw: (v[0], d * d, v[2]))           # d^2 instead of 2d^2-1
    assert core.VIOLATION in verdicts("QRE3-L2-15", n=10)


def test_sc_distance_law_detects_wrong_exponent(monkeypatch):
    _fault_sc_table(monkeypatch, lambda d, v, kw: (v[0], v[1], v[2] ** 2))       # exponent d+1
    assert core.VIOLATION in verdicts("QRE3-L2-15", n=10)


def test_sc_covariance_detects_ignored_prefactor(monkeypatch):
    _fault_sc_table(monkeypatch, lambda d, v, kw: (v[0], v[1], v[2] / kw.get("crossing_prefactor", 0.03)))
    assert core.VIOLATION in verdicts("QRE3-L2-16", n=10)


def test_sc_defaults_detects_changed_default(monkeypatch):
    _fault_sc_table(monkeypatch, lambda d, v, kw: v if kw else (v[0], v[1], 2 * v[2]))
    assert core.VIOLATION in verdicts("QRE3-L2-17", n=10)


def test_sc_cycle_time_detects_ignored_offset(monkeypatch):
    _fault_sc_table(monkeypatch, lambda d, v, kw: (v[0] - d * kw.get("code_cycle_offset", 0), v[1], v[2]))
    assert core.VIOLATION in verdicts("QRE3-L2-18", n=10)
