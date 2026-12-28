"""Unit tests for the PennyLane metamorphic relations (metare/relations/pennylane_rel.py).

Four groups:
  1. registry, helpers and generator;
  2. every MR runs on unmodified PennyLane without *framework* errors, with JSON-serialisable records;
  3. fault injection: for every NECESSARY MR an artificial fault is monkeypatched into PennyLane and the
     MR must report more violations than on the unmodified tool (the checker is not vacuous);
  4. pinned facts: the minimal reproductions listed in docs/mr_spec_pennylane.md "Pilot findings".
"""
from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys

import pytest

pytest.importorskip("pennylane")

import pennylane as qml  # noqa: E402
import pennylane.estimator as qre  # noqa: E402

from metare import core  # noqa: E402
from metare.relations import pennylane_rel as pr  # noqa: E402

EST = sys.modules["pennylane.estimator.estimate"]        # the module (qre.estimate is the function)
WM = sys.modules["pennylane.estimator.wires_manager"]
MRS = {m.id: m for m in core.load_relations(["pennylane"])}
NECESSARY_IDS = sorted(i for i, m in MRS.items() if m.kind == core.NECESSARY)
OBSERVATION_IDS = {"PNL-L1-02", "PNL-L1-10", "PNL-L1-16", "PNL-L1-17", "PNL-L3-05", "PNL-L1-20"}
TOOL_EXCEPTIONS = ("ValueError", "TypeError", "OverflowError", "NotImplementedError", "ZeroDivisionError",
                   "AssertionError", "ResourcesUndefinedError")


def run_cases(mr_id: str, n: int, seed: int = 7):
    return [core.execute(MRS[mr_id], core.case_rng(seed, mr_id, i)) for i in range(n)]


def count(outs, verdict):
    return sum(o.verdict == verdict for o in outs)


# ----------------------------------------------------------------------------------------
# 1. registry, helpers and generator
# ----------------------------------------------------------------------------------------
def test_registry_is_complete_and_documented():
    assert len(MRS) == 34
    for m in MRS.values():
        assert m.tool == "pennylane" and m.layer in ("L1", "L3") and m.id.startswith(f"PNL-{m.layer}-")
        assert len(m.basis) > 40, m.id
    assert {i for i, m in MRS.items() if m.kind == core.OBSERVATION} == OBSERVATION_IDS
    assert len(NECESSARY_IDS) == 28


def test_module_imports_without_pennylane():
    """The catalogue generator imports all relation modules in environments without PennyLane."""
    code = ("import sys; sys.modules['pennylane'] = None\n"
            "from metare import core\n"
            "ms = core.load_relations(['pennylane'])\n"
            "assert len(ms) == 34 and all(m.basis for m in ms)\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_gate_dict_helpers():
    assert pr.g_add({"T": 2, "X": 1}, {"T": 3}, {"X": -1}) == {"T": 5}
    assert pr.g_scale({"T": 2, "X": 0}, 3) == {"T": 6}
    assert pr.rotation_t_count(1e-9) == 44 and pr.rotation_t_count(1e-5) == 28
    res = qre.estimate(qre.QFT(3))
    assert pr.gates(res) == {"CNOT": 9, "Hadamard": 3, "T": 396}
    assert pr.snap(res) == {"gates": {"CNOT": 9, "Hadamard": 3, "T": 396}, "algo": 3, "zeroed": 0, "any": 0}


def test_bad_counts_detects_negative_float_and_bool():
    t, x = qre.resource_rep(qre.T), qre.resource_rep(qre.X)
    good = qre.Resources(zeroed_wires=1, any_state_wires=0, algo_wires=2, gate_types={t: 3})
    assert pr._bad_counts(good) == []
    bad = qre.Resources(zeroed_wires=-1, any_state_wires=0.0, algo_wires=True, gate_types={t: -3, x: 2.0})
    assert len(pr._bad_counts(bad)) == 5


def test_one_level_matches_estimate_on_known_operators():
    """The test-side one-level expansion reproduces estimate() where the answer is known by hand."""
    cnot_h = {"CNOT", "Hadamard", "T"}
    qft = qre.QFT(3).resource_rep_from_op()
    assert sorted((a.gate.name, a.count) for a in pr.one_level(qft)) == [
        ("ControlledPhaseShift", 3), ("Hadamard", 3), ("SWAP", 1)]
    rx = qre.RX().resource_rep_from_op()              # precision None -> default 1e-9 of ResourceConfig
    assert [(a.gate.name, a.count) for a in pr.one_level(rx)] == [("T", 44)]
    assert pr._fill(rx).params == {"precision": 1e-9} and rx.params == {"precision": None}
    adj = qre.Adjoint(qre.S()).resource_rep_from_op()
    assert sorted(a.gate.name for a in pr.one_level(adj)) == ["S", "Z"]
    assert cnot_h  # silence linters


def test_generator_is_deterministic_and_every_leaf_builds():
    for seed in range(60):
        a = pr.gen_workflow(random.Random(seed))
        b = pr.gen_workflow(random.Random(seed))
        assert a == b
        json.dumps(a)
    rng = random.Random(1)
    for name in pr.LEAF_NAMES:
        for _ in range(5):
            op = pr.build(pr.gen_leaf(rng, (name,)))
            assert isinstance(op, qre.ResourceOperator) and type(op).__name__ == name


def test_generator_is_diverse():
    seen, ok_ = set(), 0
    for seed in range(400):
        spec = pr.gen_spec(random.Random(seed), 2)
        stack = [spec]
        while stack:
            s = stack.pop()
            seen.add(s["op"])
            stack += [s[k] for k in ("base", "compute", "target", "uncompute", "prep", "select") if s.get(k)]
            stack += list(s.get("ops", [])) + [x for x, _ in s.get("factors", [])]
        try:
            pr.est([spec])
            ok_ += 1
        except Exception:  # noqa: BLE001 - known tool errors, see "Pilot findings"
            pass
    assert set(pr.LEAF_NAMES) <= seen
    assert {"Adjoint", "Controlled", "Pow", "Prod", "ChangeOpBasis", "Select", "QPE", "ControlledSequence",
            "IterativeQPE", "TrotterProduct", "Qubitization", "TrotterPauli", "SelectPauli", "TrotterCDF",
            "TrotterTHC", "QubitizeTHC", "SelectTHC", "PrepTHC"} <= seen
    assert ok_ >= 360


def test_gate_sets_always_contain_the_fundamental_gates():
    for seed in range(200):
        gs = pr.gen_gate_set(random.Random(seed))
        assert gs is None or (set(pr.FUNDAMENTAL) <= set(gs) and "Identity" not in gs and gs == sorted(gs))
    for name in pr.FUNDAMENTAL:
        with pytest.raises(qml.exceptions.ResourcesUndefinedError):
            getattr(qre, name).resource_decomp()


def test_pl_circuit_and_spec_forms_describe_the_same_circuit():
    for seed in range(30):
        circ = pr.gen_pl_circuit(random.Random(seed))
        specs = pr.pl_circuit_specs(circ)
        with qml.queuing.AnnotatedQueue() as q:
            pr.pl_circuit_fn(circ)()
        assert len(q.queue) == len(specs) == len(circ)
        for pl_op, spec, g in zip(q.queue, specs, circ):
            assert list(pl_op.wires) == spec["wires"] == g["wires"]
            assert isinstance(pl_op, qml.operation.Operator)


# ----------------------------------------------------------------------------------------
# 2. every MR runs on the unmodified tool
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mr_id", sorted(MRS))
def test_mr_runs_without_framework_errors(mr_id):
    outs = run_cases(mr_id, 20)
    for o in outs:
        assert o.verdict in (core.PASS, core.VIOLATION, core.SKIP, core.ERROR)
        assert o.input, "outcome must carry a reproducible input"
        if o.verdict == core.ERROR:
            # an error must originate inside the tool stack, never in the MR implementation itself
            frames = [l for l in o.detail["traceback"].splitlines() if l.strip().startswith("File ")]
            assert "site-packages" in frames[-1], o.detail["traceback"]
            assert o.detail["exception"] in TOOL_EXCEPTIONS, o.detail
    assert count(outs, core.PASS) + count(outs, core.VIOLATION) >= 10, "MR is skipped or errors too often"
    if MRS[mr_id].kind == core.NECESSARY:
        assert count(outs, core.PASS) >= 10


def test_outcome_records_are_json_serialisable():
    for mr_id in sorted(MRS):
        for o in run_cases(mr_id, 5, seed=11):
            json.dumps(o.input)
            json.dumps(o.detail)


def test_cases_are_reproducible():
    for mr_id in sorted(MRS):
        a = core.execute(MRS[mr_id], core.case_rng(3, mr_id, 0))
        b = core.execute(MRS[mr_id], core.case_rng(3, mr_id, 0))
        assert (a.verdict, a.input) == (b.verdict, b.input)


def test_probe_returns_json():
    from metare import probes
    out = probes.probe("pennylane", 12, 0)
    assert len(out) == 12 and out == probes.probe("pennylane", 12, 0)
    json.dumps(out)
    assert sum("gates" in o for o in out) >= 8


# ----------------------------------------------------------------------------------------
# 3. fault injection
# ----------------------------------------------------------------------------------------
def f_first_op_twice(mp):
    """The function workflow counts its first operator twice (context dependent)."""
    orig = EST._ops_to_compressed_reps

    def bad(ops):
        out = orig(ops)
        return out[:1] + out

    mp.setattr(EST, "_ops_to_compressed_reps", bad)


def f_first_gatecount_plus_one(mp):
    """Every expansion over-counts the first gate of the decomposition by one."""
    orig = EST._get_resource_decomposition

    def bad(comp_res_op, config):
        out = list(orig(comp_res_op, config))
        for i, a in enumerate(out):
            if isinstance(a, qre.GateCount):
                out[i] = qre.GateCount(a.gate, a.count + 1)
                break
        return out

    mp.setattr(EST, "_get_resource_decomposition", bad)


def f_double_adjoint_twice(mp):
    mp.setattr(qre.Adjoint, "adjoint_resource_decomp",
               classmethod(lambda cls, target_resource_params: [qre.GateCount(target_resource_params["base_cmpr_op"], 2)]))


def f_nested_controlled_loses_zero_controls(mp):
    def bad(cls, num_ctrl_wires, num_zero_ctrl, target_resource_params):
        t = target_resource_params
        return [qre.GateCount(cls.resource_rep(t["base_cmpr_op"], t["num_ctrl_wires"] + num_ctrl_wires,
                                               t["num_zero_ctrl"])),
                qre.GateCount(qre.resource_rep(qre.T), 1)]

    mp.setattr(qre.Controlled, "controlled_resource_decomp", classmethod(bad))


def f_nested_pow_adds_exponents(mp):
    """Pow(Pow(op, a), b) -> Pow(op, a + b): the wording of the docstring instead of the product."""
    def bad(cls, pow_z, target_resource_params):
        z = target_resource_params.get("pow_z", 1)
        return [qre.GateCount(cls.resource_rep(target_resource_params["base_cmpr_op"], pow_z + z))]

    mp.setattr(qre.Pow, "pow_resource_decomp", classmethod(bad))


def f_default_pow_zero_is_base(mp):
    orig = qre.ResourceOperator.pow_resource_decomp.__func__

    def bad(cls, pow_z, target_resource_params=None):
        if pow_z == 0:
            return [qre.GateCount(cls.resource_rep(**(target_resource_params or {})))]
        return orig(cls, pow_z, target_resource_params)

    mp.setattr(qre.ResourceOperator, "pow_resource_decomp", classmethod(bad))


def f_prod_drops_last_factor(mp):
    def bad_prod(cls, cmpr_factors_and_counts, num_wires):
        items = list(cmpr_factors_and_counts)
        items[-1] = (items[-1][0], items[-1][1] + 1)
        return [qre.GateCount(c, k) for c, k in items]

    def bad_cob(cls, cmpr_compute_op, cmpr_target_op, cmpr_uncompute_op, num_wires):
        return [qre.GateCount(cmpr_compute_op), qre.GateCount(cmpr_target_op, 2), qre.GateCount(cmpr_uncompute_op)]

    mp.setattr(qre.Prod, "resource_decomp", classmethod(bad_prod))
    mp.setattr(qre.ChangeOpBasis, "resource_decomp", classmethod(bad_cob))


def _f_symbolic_adds_T(mp, method_name):
    """Every decomposition obtained through <method_name> gets one extra T gate."""
    orig = EST._get_symbolic_resource_decomposition

    def bad(decomp_func, params, filtered_kwargs):
        out = list(orig(decomp_func, params, filtered_kwargs))
        if getattr(decomp_func, "__name__", "") == method_name:
            out.append(qre.GateCount(qre.resource_rep(qre.T), 1))
        return out

    mp.setattr(EST, "_get_symbolic_resource_decomposition", bad)


def f_adjoint_adds_T(mp):
    _f_symbolic_adds_T(mp, "adjoint_resource_decomp")


def f_pow_adds_T(mp):
    _f_symbolic_adds_T(mp, "pow_resource_decomp")


def f_controlled_adds_T(mp):
    _f_symbolic_adds_T(mp, "controlled_resource_decomp")


def f_nondeterministic(mp):
    counter = itertools.count()
    orig = EST._ops_to_compressed_reps

    def bad(ops):
        out = orig(ops)
        return out[:-1] if next(counter) % 2 else out

    mp.setattr(EST, "_ops_to_compressed_reps", bad)


def f_default_gate_set_shrunk(mp):
    mp.setattr(EST, "DefaultGateSet", frozenset({"T", "CNOT", "Hadamard", "Y", "Z"}))


def f_resources_workflow_adds_T(mp):
    """estimate(Resources) adds one T whenever it has to expand something."""
    orig = EST._estimate_resources_dispatch
    t = qre.resource_rep(qre.T)

    def bad(workflow, gate_set=None, zeroed=0, any_state=0, tight_budget=False, config=None):
        res = orig(workflow, gate_set, zeroed, any_state, tight_budget, config)
        gs = gate_set if gate_set is not None else EST.DefaultGateSet
        if isinstance(workflow, qre.Resources) and any(c.name not in gs for c in workflow.gate_types):
            res.gate_types[t] += 1
        return res

    mp.setattr(EST, "_estimate_resources_dispatch", bad)


def f_named_gate_counted_twice(mp):
    """An operator outside the default gate set that is named in gate_set is counted twice."""
    orig = EST._update_counts_from_compressed_res_op

    def bad(comp_res_op, gate_counts_dict, wire_manager, gate_set=None, scalar=1, config=None):
        if gate_set is not None and comp_res_op.name in gate_set and comp_res_op.name not in pr.DEFAULT_GATE_SET:
            gate_counts_dict[comp_res_op] += 2 * scalar
            return
        orig(comp_res_op, gate_counts_dict, wire_manager, gate_set, scalar, config)

    mp.setattr(EST, "_update_counts_from_compressed_res_op", bad)


def f_pl_cnot_mapped_to_swap(mp):
    orig = EST._map_to_resource_op

    def bad(op):
        if isinstance(op, (qml.CNOT, qml.RZ, qml.Hadamard, qml.Toffoli, qml.QFT)):
            return qre.SWAP(wires=list(op.wires)[:2] if len(op.wires) >= 2 else None)
        return orig(op)

    mp.setattr(EST, "_map_to_resource_op", bad)


def f_wire_labels_counted_with_multiplicity(mp):
    class FakeWires:
        @staticmethod
        def all_wires(list_of_wires):
            return [w for ws in list_of_wires for w in ws]

    mp.setattr(EST, "Wires", FakeWires)


def f_unlabelled_wires_summed(mp):
    """Operators without labels are treated as disjoint (sum) instead of overlapping (max)."""
    orig_max = max

    def fake_max(*args, **kw):
        if len(args) == 2 and all(isinstance(a, int) for a in args):
            return args[0] + args[1]
        return orig_max(*args, **kw)

    mp.setattr(EST, "max", fake_max, raising=False)


def f_grab_never_reuses_zeroed(mp):
    def bad(self, num_wires):
        self.any_state += num_wires

    mp.setattr(WM.WireResourceManager, "grab_zeroed", bad)


def f_tight_budget_ignored(mp):
    def bad(self, num_wires):
        if num_wires > self.zeroed:
            self.zeroed = 0
        else:
            self.zeroed -= num_wires
        self.any_state += num_wires

    mp.setattr(WM.WireResourceManager, "grab_zeroed", bad)


def f_tight_budget_always_raises(mp):
    orig = WM.WireResourceManager.grab_zeroed

    def bad(self, num_wires):
        if self.tight_budget and num_wires > 0:
            raise ValueError("Grabbing more wires than available zeroed wires. (injected)")
        orig(self, num_wires)

    mp.setattr(WM.WireResourceManager, "grab_zeroed", bad)


def f_add_series_sums_zeroed(mp):
    orig = qre.Resources.add_series

    def bad(self, other):
        r = orig(self, other)
        r.zeroed_wires = self.zeroed_wires + other.zeroed_wires
        return r

    mp.setattr(qre.Resources, "add_series", bad)


def f_add_series_drops_a_gate(mp):
    orig = qre.Resources.add_series

    def bad(self, other):
        r = orig(self, other)
        for k in list(r.gate_types)[:1]:
            r.gate_types[k] += 1
        return r

    mp.setattr(qre.Resources, "add_series", bad)


def f_multiply_parallel_keeps_algo(mp):
    orig = qre.Resources.multiply_parallel

    def bad(self, scalar):
        r = orig(self, scalar)
        r.algo_wires = self.algo_wires
        return r

    mp.setattr(qre.Resources, "multiply_parallel", bad)


def f_resource_keys_renamed(mp):
    for name in pr.LEAF_NAMES:
        cls = getattr(qre, name)
        mp.setattr(cls, "resource_keys", set(cls.resource_keys) | {"bogus"})


def f_config_precision_off(mp):
    orig = qre.ResourceConfig.set_precision
    orig_all = qre.ResourceConfig.set_single_qubit_rot_precision
    mp.setattr(qre.ResourceConfig, "set_precision",
               lambda self, op_type, precision, resource_key="precision": orig(self, op_type, precision / 64,
                                                                               resource_key))
    mp.setattr(qre.ResourceConfig, "set_single_qubit_rot_precision",
               lambda self, precision: orig_all(self, precision / 64))


def f_total_gates_off_by_one(mp):
    mp.setattr(qre.Resources, "total_gates", property(lambda self: sum(self.gate_counts.values()) + 1))


def f_counts_gate_outside_gate_set(mp):
    orig = EST._update_counts_from_compressed_res_op

    def bad(comp_res_op, gate_counts_dict, wire_manager, gate_set=None, scalar=1, config=None):
        if comp_res_op.name == "CZ":
            gate_counts_dict[comp_res_op] += scalar
            return
        orig(comp_res_op, gate_counts_dict, wire_manager, gate_set, scalar, config)

    mp.setattr(EST, "_update_counts_from_compressed_res_op", bad)


def f_rotation_formula_changed(mp):
    import pennylane.estimator.ops.qubit.parametric_ops_single_qubit as PS
    orig = PS._rotation_resources

    def bad(precision=1e-9):
        out = orig(precision)
        return [qre.GateCount(out[0].gate, out[0].count + 3)]

    mp.setattr(PS, "_rotation_resources", bad)


FAULTS = {
    "PNL-L1-01": [f_first_op_twice, f_add_series_drops_a_gate],
    "PNL-L1-03": [f_first_op_twice],
    "PNL-L1-04": [f_first_op_twice],
    "PNL-L1-05": [f_first_gatecount_plus_one],
    "PNL-L1-06": [f_double_adjoint_twice],
    "PNL-L1-07": [f_nested_controlled_loses_zero_controls],
    "PNL-L1-08": [f_nested_pow_adds_exponents],
    "PNL-L1-09": [f_default_pow_zero_is_base],
    "PNL-L1-11": [f_prod_drops_last_factor],
    "PNL-L1-12": [f_adjoint_adds_T],
    "PNL-L1-13": [f_pow_adds_T],
    "PNL-L1-14": [f_controlled_adds_T],
    "PNL-L1-15": [f_first_gatecount_plus_one, f_rotation_formula_changed],
    "PNL-L3-01": [f_nondeterministic],
    "PNL-L3-02": [f_default_gate_set_shrunk],
    "PNL-L3-03": [f_first_op_twice],
    "PNL-L3-04": [f_resources_workflow_adds_T, f_named_gate_counted_twice],
    "PNL-L3-06": [f_named_gate_counted_twice],
    "PNL-L3-07": [f_pl_cnot_mapped_to_swap],
    "PNL-L3-08": [f_wire_labels_counted_with_multiplicity, f_unlabelled_wires_summed],
    "PNL-L3-09": [f_grab_never_reuses_zeroed],
    "PNL-L3-10": [f_tight_budget_ignored, f_tight_budget_always_raises],
    "PNL-L3-11": [f_add_series_sums_zeroed, f_multiply_parallel_keeps_algo],
    "PNL-L3-12": [f_resource_keys_renamed],
    "PNL-L3-13": [f_config_precision_off],
    "PNL-L3-14": [f_total_gates_off_by_one, f_counts_gate_outside_gate_set],
}
FAULT_CASES = [(i, f) for i, fs in sorted(FAULTS.items()) for f in fs]


def test_every_necessary_mr_has_a_fault():
    assert sorted(FAULTS) == NECESSARY_IDS


@pytest.mark.parametrize("mr_id,fault", FAULT_CASES, ids=[f"{i}:{f.__name__}" for i, f in FAULT_CASES])
def test_fault_is_detected(mr_id, fault, monkeypatch):
    n = 60
    before = run_cases(mr_id, n)
    fault(monkeypatch)
    after = run_cases(mr_id, n)
    monkeypatch.undo()
    new = [i for i, (b, a) in enumerate(zip(before, after))
           if a.verdict == core.VIOLATION and b.verdict != core.VIOLATION]
    assert len(new) >= 3, (mr_id, fault.__name__, count(before, core.VIOLATION), count(after, core.VIOLATION))
    again = run_cases(mr_id, 10)
    assert [o.verdict for o in again] == [o.verdict for o in before[:10]], "fault was not undone"


def test_tampered_outputs_are_detected_by_the_comparison_helper():
    inp = {"x": 1}
    assert pr._cmp(inp, {"T": 2}, {"T": 2}).verdict == core.PASS
    assert pr._cmp(inp, {"T": 2}, {"T": 3}).verdict == core.VIOLATION
    assert pr._cmp(inp, {"T": 2, "X": 1}, {"T": 2}).verdict == core.VIOLATION


# ----------------------------------------------------------------------------------------
# 4. pinned facts (docs/mr_spec_pennylane.md, "Pilot findings"); PennyLane 0.45.1
# ----------------------------------------------------------------------------------------
def test_pinned_version():
    assert qml.__version__ == "0.45.1"


def test_p1_pow_zero_of_a_rotation_costs_one_rotation():
    assert dict(qre.estimate(qre.Pow(qre.RX(), 0)).gate_counts) == {"T": 44}
    assert pr.gates(qre.estimate(qre.Pow(qre.QFT(3), 0))) == {}


def test_p2_trotter_cdf_with_one_fragment_has_negative_counts():
    res = qre.estimate(qre.TrotterCDF(qre.CDFHamiltonian(num_orbitals=4, num_fragments=1), num_steps=2, order=2))
    assert res.gate_counts["CNOT"] == -88
    ok_ = qre.estimate(qre.TrotterCDF(qre.CDFHamiltonian(num_orbitals=4, num_fragments=2), num_steps=2, order=2))
    assert min(ok_.gate_counts.values()) > 0


def test_p3_prep_thc_returns_a_float_count():
    res = qre.estimate(qre.PrepTHC(qre.THCHamiltonian(num_orbitals=2, tensor_rank=4)))
    assert isinstance(res.gate_counts["CNOT"], float) and res.gate_counts["CNOT"] == 442.0


def test_p4_select_of_one_operator_allocates_minus_one_wire():
    decomp = qre.Select.resource_decomp(**qre.Select([qre.X()]).resource_params)
    assert decomp[0] == qre.Allocate(-1) and decomp[-1] == qre.Deallocate(-1)
    with pytest.raises(ValueError, match="Freeing more wires"):
        qre.estimate(qre.Select([qre.QFT(4)]))
    assert qre.estimate(qre.Select([qre.QFT(4), qre.QFT(4)])).zeroed_wires == 1


def test_p5_adjoint_of_an_operator_that_keeps_its_work_wires_raises():
    assert qre.estimate(qre.AliasSampling(4)).any_state_wires > 0
    with pytest.raises(ValueError, match="Freeing more wires"):
        qre.estimate(qre.Adjoint(qre.AliasSampling(4)))


def test_p6_default_precision_is_lost_under_two_symbolic_operators():
    assert qre.estimate(qre.Controlled(qre.QROMStatePreparation(2), 1, 0)).total_gates > 0
    assert qre.estimate(qre.Adjoint(qre.QROMStatePreparation(2))).total_gates > 0
    with pytest.raises(TypeError):
        qre.estimate(qre.Adjoint(qre.Controlled(qre.QROMStatePreparation(2), 1, 0)))
    assert qre.estimate(qre.Adjoint(qre.Controlled(qre.QROMStatePreparation(2, precision=1e-9), 1, 0))).total_gates > 0


def test_p7_resource_keys_differ_from_resource_params():
    assert qre.Pow.resource_keys == {"base_cmpr_op", "z"}
    assert set(qre.Pow(qre.X(), 2).resource_params) == {"base_cmpr_op", "pow_z"}
    assert qre.AQFT.resource_keys == {"order, num_wires"}


def test_o1_reestimating_resources_drops_allocated_wires():
    r1 = qre.estimate(qre.SemiAdder(4))
    r2 = qre.estimate(r1)
    assert (r1.zeroed_wires, r2.zeroed_wires) == (3, 0) and r1.gate_counts == r2.gate_counts


def test_o2_wire_count_depends_on_operator_order():
    small = {"op": "AliasSampling", "kw": {"num_coeffs": 2, "precision": 0.01}}
    large = {"op": "AliasSampling", "kw": {"num_coeffs": 3}}
    ab, ba = pr.est([small, large]), pr.est([large, small])
    assert pr.gates(ab) == pr.gates(ba)
    assert pr.wires(ab) == {"algo": 2, "zeroed": 58, "any": 79}
    assert pr.wires(ba) == {"algo": 2, "zeroed": 42, "any": 79}
    assert pr.wires(pr.est([small]).add_series(pr.est([large]))) == pr.wires(ab)


def test_d1_nested_pow_multiplies_exponents_although_the_docstring_says_add():
    rep = qre.Pow(qre.Pow(qre.T(), 2), 3).resource_rep_from_op()
    inner = rep.params["base_cmpr_op"]
    out = qre.Pow.pow_resource_decomp(pow_z=3, target_resource_params=dict(inner.params))
    assert out[0].gate.params["pow_z"] == 6
    assert "adding together" in qre.Pow.pow_resource_decomp.__doc__


# ----------------------------------------------------------------------------------------
# Round 2: relations added by the framework-guided gap analysis
# ----------------------------------------------------------------------------------------
def f_keep_last_two_ops(mp):
    """The function workflow forgets all but its last two operators (appending can then lower counts)."""
    orig = EST._ops_to_compressed_reps

    def bad(ops):
        return orig(ops)[-2:]

    mp.setattr(EST, "_ops_to_compressed_reps", bad)


def f_rotation_formula_inverted(mp):
    """Rotation synthesis uses log2(eps) instead of log2(1/eps): tighter precision gives fewer T gates."""
    import math as _m

    import pennylane.estimator.ops.qubit.parametric_ops_single_qubit as PS

    def bad(precision=1e-9):
        return [qre.GateCount(qre.resource_rep(qre.T), round(1.149 * _m.log2(precision) + 60))]

    mp.setattr(PS, "_rotation_resources", bad)


def f_rotation_adds_hadamard_when_tight(mp):
    """Precise rotations silently add a Hadamard (a non-T gate that depends on the precision)."""
    import pennylane.estimator.ops.qubit.parametric_ops_single_qubit as PS
    orig = PS._rotation_resources

    def bad(precision=1e-9):
        out = list(orig(precision))
        if precision < 1e-6:
            out.append(qre.GateCount(qre.resource_rep(qre.Hadamard), 1))
        return out

    mp.setattr(PS, "_rotation_resources", bad)


ROUND2_FAULTS = {
    "PNL-L1-18": [f_keep_last_two_ops],
    "PNL-L1-19": [f_rotation_formula_inverted, f_rotation_adds_hadamard_when_tight],
}
FAULTS.update(ROUND2_FAULTS)
ROUND2_CASES = [(i, f) for i, fs in sorted(ROUND2_FAULTS.items()) for f in fs]


@pytest.mark.parametrize("mr_id,fault", ROUND2_CASES, ids=[f"{i}:{f.__name__}" for i, f in ROUND2_CASES])
def test_round2_fault_is_detected(mr_id, fault, monkeypatch):
    test_fault_is_detected(mr_id, fault, monkeypatch)


def test_round2_pl_l1_19_unit():
    """Known values: one RZ at 1e-2 vs 1e-9 (formula 17 vs 44 T); CRX adds 2 CNOT + 2 Hadamard."""
    loose = pr.est([{"op": "RZ", "kw": {"precision": 1e-2}}, {"op": "CRX", "kw": {"precision": 1e-2}}])
    tight = pr.est([{"op": "RZ", "kw": {"precision": 1e-9}}, {"op": "CRX", "kw": {"precision": 1e-9}}])
    assert pr.gates(loose) == {"CNOT": 2, "Hadamard": 2, "T": 3 * pr.rotation_t_count(1e-2)}
    assert pr.gates(tight) == {"CNOT": 2, "Hadamard": 2, "T": 3 * 44}


def test_round2_pl_l1_20_pinned_observation():
    """select_swap_depth=None is not the T-minimising depth for QROM(5, 1, restored=True) (24 vs 12 T)."""
    gs = {"T", "CNOT", "Hadamard", "X", "Y", "Z", "S"}
    t = lambda d: qre.estimate(qre.QROM(5, 1, restored=True, select_swap_depth=d), gate_set=gs).gate_counts["T"]  # noqa: E731
    assert (t(None), t(1)) == (24, 12)
