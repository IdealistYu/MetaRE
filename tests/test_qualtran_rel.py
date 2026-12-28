"""Unit tests for metare.relations.qualtran_rel.

Three groups:
  1. helper / generator sanity;
  2. every MR runs on the unmodified Qualtran without framework-level errors;
  3. fault injection: for every NECESSARY MR a deliberately wrong Qualtran
     (monkeypatched) must be reported as a violation, i.e. the checker is not
     vacuous.
"""
import json
import math
import os
import random
import warnings

import pytest

warnings.filterwarnings("ignore")

from metare import core  # noqa: E402
from metare.relations import qualtran_rel as qr  # noqa: E402

import qualtran.surface_code as sc  # noqa: E402
from qualtran import CompositeBloq  # noqa: E402
from qualtran import resource_counting as rc  # noqa: E402
from qualtran.resource_counting import GateCounts, QECGatesCost, QubitCount  # noqa: E402

MRS = {m.id: m for m in core.load_relations(["qualtran"])}
METARE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(qr.__file__)))
NECESSARY_IDS = sorted(i for i, m in MRS.items() if m.kind == core.NECESSARY)


def run_cases(case, n=40, seed=0, **kw):
    """Run an MR body n times through core.execute (so exceptions map to verdicts)."""
    # PhysicalCostModel memoises its results per (model, algorithm) value; without clearing, a fault
    # injected after a healthy run on the same seeds would be masked by the cache.
    sc.PhysicalCostModel._get_physical_cost_base_quantities.cache_clear()
    outs = []
    for i in range(n):
        m = core.MR("T", "qualtran", "L?", "t", core.NECESSARY, "", lambda rng: qr._guard(case, rng, **kw))
        outs.append(core.execute(m, core.case_rng(seed, case.__name__, i)))
    return outs


def verdicts(outs):
    return [o.verdict for o in outs]


def assert_detects(case, n=40, **kw):
    outs = run_cases(case, n=n, **kw)
    v = verdicts(outs)
    assert core.VIOLATION in v, f"fault not detected by {case.__name__}: {set(v)}"
    return outs


# --------------------------------------------------------------------------------------
# 1. helpers and generators
# --------------------------------------------------------------------------------------
def test_registry_layout():
    assert len(MRS) >= 20
    for i, m in MRS.items():
        assert i.startswith("QLT-L") and m.tool == "qualtran" and m.layer == i[4:6]
        assert len(m.basis) > 40


def test_number_helpers():
    assert qr._same_number(3, 3) and not qr._same_number(3, 4)
    assert qr._same_number(1.0, 1.0 + 1e-12) and not qr._same_number(1.0, 1.0 + 1e-6)
    assert qr.fle(1.0, 1.0 + 1e-12) and qr.fle(1.0 + 1e-12, 1.0) and not qr.fle(1.001, 1.0)
    assert not qr.fle(float("nan"), 1.0)
    assert qr._is_count(0) and qr._is_count(7) and not qr._is_count(-1) and not qr._is_count(1.5)
    a, b = GateCounts(t=1, clifford=2), GateCounts(t=1, clifford=3)
    assert qr.gc_diff(a, b) == {"clifford": [2, 3]} and qr.gc_diff(a, b, qr.MAGIC) == {}


def test_draw_is_reproducible_and_json():
    for name in qr.ALL_FAMS:
        d1, b1 = qr.draw(random.Random(5), [name], cap=24)
        d2, b2 = qr.draw(random.Random(5), [name], cap=24)
        assert d1 == d2 and b1 == b2, name
        assert qr.rebuild(json.loads(json.dumps(d1))) == b1, name


def test_every_family_has_costs():
    rng = random.Random(1)
    for name in qr.ALL_FAMS:
        for _ in range(3):
            _, b = qr.draw(rng, [name], cap=16)
            assert isinstance(qr.gate_cost(b), GateCounts), name


def test_pool_is_diverse():
    assert len(qr.ALL_FAMS) >= 60 and len(qr.SYMBOLIC_FAMS) >= 20
    rng = random.Random(0)
    seen = {qr.draw(rng)[0]["family"] for _ in range(600)}
    assert len(seen) >= 0.9 * len(qr.ALL_FAMS)


def test_compose_known_values():
    from qualtran.bloqs.basic_gates import TGate, Toffoli
    from qualtran.bloqs.mcmt import And
    cb = qr.compose([(TGate(), 3), (Toffoli(), 1), (And(), 1), (And(uncompute=True), 1)])
    assert isinstance(cb, CompositeBloq)
    g = qr.gate_cost(cb)
    assert (g.t, g.toffoli, g.and_bloq, g.measurement, g.clifford) == (3, 1, 1, 1, 1)
    assert 3 <= int(qr.qubit_cost(cb)) <= 1 + 3 + 3 + 3
    assert int(qr.qubit_cost(qr.compose([(Toffoli(), 2), (TGate(), 1)]))) == 4


def test_physical_setup_roundtrip():
    rng = random.Random(3)
    for _ in range(20):
        s = qr._rand_setup(rng, factory_kinds=("ccz2t", "multi"))
        s2 = json.loads(json.dumps(s))
        assert qr.phys(s) == qr.phys(s2)
        # independent recomputation of the documented formulas for the simple CCZ2T case
        if s["factory"]["kind"] == "ccz2t" and s["data_block"]["kind"] == "simple":
            g = s["gates"]
            n_ccz = g["toffoli"] + g["cswap"] + g["and_bloq"]
            n_t = g["t"] + 11 * g["rotation"]
            dist = max(2 * s["factory"]["l1"] + 1, s["factory"]["l2"])
            cycles = math.ceil(((n_ccz + math.ceil(n_t / 2)) * 5.5 + math.ceil(n_t / 2)) * dist)
            d = s["data_block"]["data_d"]
            tiles = math.ceil((1 + s["data_block"]["routing_overhead"]) * s["n_algo_qubits"])
            fq = 6 * 64 * s["factory"]["l1"] ** 2 + 64 * s["factory"]["l2"] ** 2
            r = qr.phys(s)
            assert r["n_cycles"] == cycles
            assert r["n_phys_qubits"] == fq + 2 * d * d * tiles
            assert math.isclose(r["duration_hr"], s["cycle_time_us"] * cycles / 3.6e9, rel_tol=1e-12)


def test_guard_attaches_input_to_tool_exceptions():
    def boom(rng):
        qr.draw(rng, ["Toffoli"])
        raise ValueError("tool failure")

    out = run_cases(boom, n=1)[0]
    assert out.verdict == core.ERROR and out.input["drawn"][0]["family"] == "Toffoli"


# --------------------------------------------------------------------------------------
# 2. unmodified Qualtran: no framework-level errors
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("mr_id", sorted(MRS))
def test_mr_runs_on_unmodified_tool(mr_id):
    m = MRS[mr_id]
    seen = []
    for i in range(20):
        o = core.execute(m, core.case_rng(1234, mr_id, i))
        json.dumps({"input": o.input, "detail": o.detail}, default=float)  # must be serialisable
        seen.append(o.verdict)
        if o.verdict == core.ERROR:
            # an `error` must originate inside the tool under test, never in MetaRE code
            frames = [ln for ln in o.detail["traceback"].splitlines() if ln.strip().startswith("File ")]
            assert METARE_DIR not in frames[-1], o.detail["traceback"]
            assert o.input, "error records must carry the reproducing input"
    assert core.PASS in seen, f"{mr_id} never passes on the unmodified tool: {seen}"


# --------------------------------------------------------------------------------------
# 3. fault injection (one or more injected faults per NECESSARY MR)
# --------------------------------------------------------------------------------------
def test_fault_injection_covers_all_necessary_mrs():
    covered = {"QLT-" + name.split("_fault_")[1][:5].upper().replace("_", "-")
               for name in globals() if name.startswith("test_fault_")}
    assert set(NECESSARY_IDS) <= covered, sorted(set(NECESSARY_IDS) - covered)


def test_fault_l1_01_additivity_multiplicity_dropped(monkeypatch):
    """Recursive case forgets the call multiplicity for composite bloqs."""
    from qualtran.resource_counting import _bloq_counts
    orig = _bloq_counts.get_bloq_callee_counts

    def bad(bloq, *a, **k):
        res = orig(bloq, *a, **k)
        return [(b, 1) for b, _ in res] if isinstance(bloq, CompositeBloq) else res

    assert core.VIOLATION not in verdicts(run_cases(qr._additivity_case, fams=["Toffoli", "TGate"]))
    monkeypatch.setattr(_bloq_counts, "get_bloq_callee_counts", bad)
    assert_detects(qr._additivity_case, fams=["Toffoli", "TGate"])


def test_fault_l1_02_qubit_count_overestimates_composites(monkeypatch):
    from qualtran.resource_counting import _qubit_counts
    orig = _qubit_counts._cbloq_max_width
    assert core.VIOLATION not in verdicts(run_cases(qr._qubit_bounds_case, fams=["Toffoli", "TGate"]))
    monkeypatch.setattr(_qubit_counts, "_cbloq_max_width", lambda *a, **k: orig(*a, **k) + 100)
    assert_detects(qr._qubit_bounds_case, fams=["Toffoli", "TGate"])


def test_fault_l1_02_qubit_count_ignores_bystanders(monkeypatch):
    from qualtran.resource_counting import _qubit_counts
    monkeypatch.setattr(_qubit_counts, "_cbloq_max_width", lambda *a, **k: 0)
    assert_detects(qr._qubit_bounds_case, fams=["Toffoli", "TGate"])


def test_fault_l1_03_wrong_call_graph_annotation(monkeypatch):
    """Add's annotated call graph claims one And too many."""
    from qualtran.bloqs.arithmetic import Add
    from qualtran.bloqs.mcmt import And
    orig = Add.build_call_graph

    def bad(self, ssa):
        d = dict(orig(self, ssa))
        d[And()] = d.get(And(), 0) + 1
        return d

    assert core.VIOLATION not in verdicts(run_cases(qr._decomp_case, fams=["Add"], fields=qr.MAGIC))
    monkeypatch.setattr(Add, "build_call_graph", bad)
    outs = assert_detects(qr._decomp_case, fams=["Add"], fields=qr.MAGIC)
    assert all(v == core.VIOLATION for v in verdicts(outs))


def test_fault_l1_07_mul_drops_a_field(monkeypatch):
    orig = GateCounts.__mul__
    import attrs
    monkeypatch.setattr(GateCounts, "__mul__", lambda self, other: attrs.evolve(orig(self, other), cswap=0))
    assert_detects(qr._algebra_case)


def test_fault_l1_07_total_t_nonlinear(monkeypatch):
    orig = GateCounts.total_t_count
    monkeypatch.setattr(GateCounts, "total_t_count",
                        lambda self, **kw: orig(self, **kw) + (1 if self.rotation > 10 ** 6 else 0))
    assert_detects(qr._algebra_case)


def test_fault_l1_08_ccz_view_omits_cswap(monkeypatch):
    def bad(self, ts_per_rotation=11):
        return {"n_t": self.t + ts_per_rotation * self.rotation, "n_ccz": self.toffoli + self.and_bloq}

    assert core.VIOLATION not in verdicts(run_cases(qr._views_case))
    monkeypatch.setattr(GateCounts, "total_t_and_ccz_count", bad)
    assert_detects(qr._views_case)


def test_fault_l1_09_power_off_by_one(monkeypatch):
    from qualtran.bloqs.basic_gates.power import Power
    assert core.VIOLATION not in verdicts(run_cases(qr._power_case, n=20, fams=["Toffoli", "Add", "CSwap"]))
    monkeypatch.setattr(Power, "build_call_graph", lambda self, ssa: {self.bloq: self.power + 1})
    assert_detects(qr._power_case, n=20, fams=["Toffoli", "Add", "CSwap"])


def test_fault_l1_11_negative_count(monkeypatch):
    from qualtran.bloqs.arithmetic import Square
    from qualtran.bloqs.basic_gates import Toffoli
    assert core.VIOLATION not in verdicts(run_cases(qr._nonneg_case, n=20, fams=["Square"]))
    monkeypatch.setattr(Square, "build_call_graph",
                        lambda self, ssa: {Toffoli(): self.bitsize * (self.bitsize - 1) - 10 ** 9})
    assert_detects(qr._nonneg_case, n=20, fams=["Square"])


def test_fault_l2_01_logical_error_grows_with_distance(monkeypatch):
    def bad(self, code_distance, physical_error):
        return self.error_rate_scaler * math.pow(physical_error / self.error_rate_threshold,
                                                 -(code_distance + 1) / 2 / 100)

    assert core.VIOLATION not in verdicts(run_cases(qr._data_d_case, n=20))
    monkeypatch.setattr(sc.QECScheme, "logical_error_rate", bad)
    assert_detects(qr._data_d_case, n=20)


def test_fault_l2_01_data_qubits_linear_in_d(monkeypatch):
    monkeypatch.setattr(sc.DataBlock, "n_physical_qubits",
                        lambda self, n_algo_qubits: 2 * self.data_d * self.n_tiles(n_algo_qubits))
    outs = assert_detects(qr._data_d_case, n=20)
    assert any("data_qubits_scale_as_d_squared" in o.detail.get("failed", {}) for o in outs)


def test_fault_l2_02_error_model_inverted_in_p(monkeypatch):
    def bad(self, code_distance):
        return self._qec_scheme.error_rate_scaler * 1e-6 * math.pow(
            self._qec_scheme.error_rate_threshold / self.physical_error, 0.5)

    assert core.VIOLATION not in verdicts(run_cases(qr._phys_err_case, n=20))
    monkeypatch.setattr(sc.LogicalErrorModel, "__call__", bad)
    assert_detects(qr._phys_err_case, n=20)


def test_fault_l2_02_factory_time_depends_on_p(monkeypatch):
    orig = sc.CCZ2TFactory.n_cycles
    monkeypatch.setattr(sc.CCZ2TFactory, "n_cycles",
                        lambda self, n_logical_gates, logical_error_model:
                        orig(self, n_logical_gates, logical_error_model)
                        + math.ceil(1e9 * logical_error_model.physical_error))
    outs = assert_detects(qr._phys_err_case, n=20)
    assert any("time_changed" in o.detail.get("failed", {}) for o in outs)


def test_fault_l2_04_duration_ignores_cycle_time(monkeypatch):
    assert core.VIOLATION not in verdicts(run_cases(qr._cycle_time_case, n=20))
    monkeypatch.setattr(sc.PhysicalCostModel, "duration_hr",
                        lambda self, algo: self.n_cycles(algo) / 3.6e9)
    assert_detects(qr._cycle_time_case, n=20)


def test_fault_l2_04_wrong_unit_conversion_is_not_an_mr_violation(monkeypatch):
    """A constant factor error is invisible to this MR (documents a limit of the relation)."""
    monkeypatch.setattr(sc.PhysicalCostModel, "duration_hr",
                        lambda self, algo: self.physical_params.cycle_time_us * self.n_cycles(algo) / 3.6e6)
    assert core.VIOLATION not in verdicts(run_cases(qr._cycle_time_case, n=20))


def test_fault_l2_05_tiles_decrease_with_qubits(monkeypatch):
    assert core.VIOLATION not in verdicts(run_cases(qr._growth_case, n=30))
    for cls in (sc.SimpleDataBlock, sc.CompactDataBlock, sc.IntermediateDataBlock, sc.FastDataBlock):
        monkeypatch.setattr(cls, "n_tiles", lambda self, n_algo_qubits: max(1, 10 ** 8 - n_algo_qubits))
    assert_detects(qr._growth_case, n=30)


def test_fault_l2_05_factory_cycles_decrease_with_gates(monkeypatch):
    orig = sc.CCZ2TFactory.n_cycles
    monkeypatch.setattr(sc.CCZ2TFactory, "n_cycles",
                        lambda self, n_logical_gates, logical_error_model:
                        max(1, 10 ** 30 - orig(self, n_logical_gates, logical_error_model)))
    assert_detects(qr._growth_case, n=30)


def test_fault_l2_06_cswap_weighted_twice(monkeypatch):
    def bad(self, ts_per_rotation=11):
        return {"n_t": self.t + ts_per_rotation * self.rotation,
                "n_ccz": self.toffoli + 2 * self.cswap + self.and_bloq}

    assert core.VIOLATION not in verdicts(run_cases(qr._redistribute_case, n=30))
    monkeypatch.setattr(GateCounts, "total_t_and_ccz_count", bad)
    assert_detects(qr._redistribute_case, n=30)


def test_fault_l2_06_cliffords_leak_into_time(monkeypatch):
    orig = sc.DataBlock.data_error
    monkeypatch.setattr(sc.PhysicalCostModel, "n_cycles",
                        lambda self, algo: self._get_physical_cost_base_quantities(algo)[0]
                        + algo.n_logical_gates.clifford)
    assert_detects(qr._redistribute_case, n=30)
    del orig


def test_fault_l2_07_multifactory_multiplies_cycles(monkeypatch):
    assert core.VIOLATION not in verdicts(run_cases(qr._multifactory_case, n=20))
    monkeypatch.setattr(sc.MultiFactory, "n_cycles",
                        lambda self, n_logical_gates, logical_error_model:
                        self.base_factory.n_cycles(n_logical_gates, logical_error_model) * self.n_factories)
    assert_detects(qr._multifactory_case, n=20)


def test_fault_l2_08_distance_two_too_small(monkeypatch):
    orig = sc.QECScheme.code_distance_from_budget
    assert core.VIOLATION not in verdicts(run_cases(qr._budget_case, n=30))
    monkeypatch.setattr(sc.QECScheme, "code_distance_from_budget",
                        lambda self, physical_error, budget: max(1, orig(self, physical_error, budget) - 2))
    assert_detects(qr._budget_case, n=30)


def test_fault_l2_08_distance_grows_with_budget(monkeypatch):
    orig = sc.QECScheme.code_distance_from_budget
    monkeypatch.setattr(sc.QECScheme, "code_distance_from_budget",
                        lambda self, physical_error, budget:
                        orig(self, physical_error, budget) + 2 * int(budget * 1e12 % 7))
    outs = assert_detects(qr._budget_case, n=30)
    assert any("footprint_increased" in o.detail.get("failed", {}) for o in outs)


def test_fault_l2_09_grid_search_returns_worst(monkeypatch):
    from qualtran.surface_code import gidney_fowler_model as gfm
    orig = gfm.get_ccz2t_costs_from_grid_search

    def bad(*, cost_function, **kw):
        return orig(cost_function=lambda pc: -cost_function(pc), **kw)

    assert core.VIOLATION not in verdicts(run_cases(qr._grid_case, n=30))
    monkeypatch.setattr(gfm, "get_ccz2t_costs_from_grid_search", bad)
    assert_detects(qr._grid_case, n=30)


def test_fault_l2_09_grid_search_ignores_budget(monkeypatch):
    from qualtran.surface_code import gidney_fowler_model as gfm
    orig = gfm.get_ccz2t_costs_from_grid_search

    def bad(*, error_budget, **kw):
        return orig(error_budget=float("inf"), **kw)

    monkeypatch.setattr(gfm, "get_ccz2t_costs_from_grid_search", bad)
    outs = assert_detects(qr._grid_case, n=40)
    assert any("budget_exceeded" in o.detail.get("failed", {}) for o in outs)


def test_fault_l2_10_log_model_sign_error(monkeypatch):
    assert core.VIOLATION not in verdicts(run_cases(qr._rotation_case, n=20))
    monkeypatch.setattr(sc.RotationLogarithmicModel, "rotation_cost",
                        lambda self, error_budget: GateCounts(
                            t=math.ceil(self.slope * math.log2(error_budget) + self.overhead + 200)))
    assert_detects(qr._rotation_case, n=20)


def test_fault_l3_01_hidden_state(monkeypatch):
    orig = rc.get_cost_value
    calls = {"n": 0}

    def bad(bloq, cost_key, *a, **k):
        v = orig(bloq, cost_key, *a, **k)
        if isinstance(cost_key, QECGatesCost):
            calls["n"] += 1
            return v + GateCounts(t=calls["n"])
        return v

    assert core.VIOLATION not in verdicts(run_cases(qr._determinism_case, n=10))
    monkeypatch.setattr(rc, "get_cost_value", bad)
    assert_detects(qr._determinism_case, n=10)


def test_fault_l3_02_preset_drift(monkeypatch):
    assert core.VIOLATION not in verdicts(run_cases(qr._preset_case, n=20))
    monkeypatch.setattr(sc.PhysicalParameters, "make_gidney_fowler",
                        classmethod(lambda cls, optimistic_err_rate=False: cls(1e-3, 2.0)))
    monkeypatch.setattr(sc.QECScheme, "make_beverland_et_al", classmethod(lambda cls: cls(0.05, 0.01)))
    outs = assert_detects(qr._preset_case, n=20)
    assert all(v == core.VIOLATION for v in verdicts(outs))


def test_fault_l3_03_roundtrip_changes_bloq(monkeypatch):
    from qualtran.bloqs.basic_gates import TGate
    from qualtran.serialization import bloq as bloq_ser
    # (a quarter of the cases try to decompose the atomic Toffoli first and are skipped)
    assert set(verdicts(run_cases(qr._roundtrip_case, n=12, fams=["Toffoli"]))) == {core.PASS, core.SKIP}
    monkeypatch.setattr(bloq_ser, "bloqs_from_proto", lambda lib: [TGate()])
    assert set(verdicts(run_cases(qr._roundtrip_case, n=12, fams=["Toffoli"]))) == {core.VIOLATION, core.SKIP}


def test_fault_l3_04_cache_path_disagrees(monkeypatch):
    orig = rc.get_cost_cache

    def bad(bloq, cost_key, *a, **k):
        cache = orig(bloq, cost_key, *a, **k)
        if isinstance(cost_key, QECGatesCost) and bloq in cache:
            cache[bloq] = cache[bloq] + GateCounts(toffoli=1)
        return cache

    assert core.VIOLATION not in verdicts(run_cases(qr._cache_case, n=10))
    monkeypatch.setattr(rc, "get_cost_cache", bad)
    assert_detects(qr._cache_case, n=10)


def test_fault_l3_04_from_bloq_off_by_one(monkeypatch):
    def bad(bloq):
        return sc.AlgorithmSummary(n_algo_qubits=int(rc.get_cost_value(bloq, QubitCount())) + 1,
                                   n_logical_gates=rc.get_cost_value(bloq, QECGatesCost()))

    monkeypatch.setattr(sc.AlgorithmSummary, "from_bloq", staticmethod(bad))
    assert_detects(qr._cache_case, n=10)


# --------------------------------------------------------------------------------------
# observation MRs: checker sanity (they must be able to report a violation too)
# --------------------------------------------------------------------------------------
def test_observation_mrs_can_fail(monkeypatch):
    # L1-04: MultiTargetCNOT is the documented counterexample
    assert set(verdicts(run_cases(qr._decomp_case, n=5, fams=["MultiTargetCNOT"], fields=qr.CLIFF))) \
        <= {core.VIOLATION, core.PASS}
    outs = run_cases(qr._decomp_case, n=20, fams=["MultiTargetCNOT"], fields=qr.CLIFF)
    assert core.VIOLATION in verdicts(outs)
    # L1-10: And vs And-dagger is the documented counterexample
    assert core.VIOLATION in verdicts(run_cases(qr._adjoint_case, n=10, fams=["And"]))
    # L1-05 / L1-06 with an injected fault
    from qualtran.bloqs.arithmetic import Square
    from qualtran.bloqs.basic_gates import Toffoli
    from qualtran.symbolics import is_symbolic
    assert core.VIOLATION not in verdicts(run_cases(qr._symbolic_case, n=10, fams=["Square"]))
    assert core.VIOLATION not in verdicts(run_cases(qr._monotone_case, n=10, fams=["Square"]))
    monkeypatch.setattr(Square, "build_call_graph", lambda self, ssa: {
        Toffoli(): self.bitsize ** 2 if is_symbolic(self.bitsize) else 10 ** 9 - self.bitsize})
    assert core.VIOLATION in verdicts(run_cases(qr._symbolic_case, n=10, fams=["Square"]))
    assert core.VIOLATION in verdicts(run_cases(qr._monotone_case, n=10, fams=["Square"]))


def test_corner_probe_reports_exceptions_as_violations():
    outs = run_cases(qr._corner_case, n=40, fams=["Negate"])
    bad = [o for o in outs if o.verdict == core.VIOLATION]
    assert bad and all(o.input["params"]["n"] == 1 for o in bad)
    assert all(o.verdict == core.PASS for o in outs if o.input["params"]["n"] > 1)


# --------------------------------------------------------------------------------------
# Round 2: relations added by the framework-guided gap analysis
# --------------------------------------------------------------------------------------
def test_compose_named_equals_compose_up_to_register_names():
    from qualtran.bloqs.basic_gates import TGate, Toffoli
    items = [(Toffoli(), 2), (TGate(), 1)]
    a, b = qr.compose(items), qr.compose_named(items, "zz")
    assert qr.gc_dict(qr.gate_cost(a)) == qr.gc_dict(qr.gate_cost(b))
    assert {r.name for r in a.signature} != {r.name for r in b.signature}


def test_fault_l1_12_composite_drops_first_callee(monkeypatch):
    """The recursive case forgets the first callee of a composite bloq (instance-order dependent)."""
    from qualtran.resource_counting import _bloq_counts
    orig = _bloq_counts.get_bloq_callee_counts

    def bad(bloq, *a, **k):
        res = list(orig(bloq, *a, **k))
        return res[1:] if (isinstance(bloq, CompositeBloq) and len(res) > 1) else res

    fams = ["Toffoli", "TGate", "Add"]
    assert core.VIOLATION not in verdicts(run_cases(qr._reorder_case, fams=fams))
    monkeypatch.setattr(_bloq_counts, "get_bloq_callee_counts", bad)
    assert_detects(qr._reorder_case, fams=fams)
