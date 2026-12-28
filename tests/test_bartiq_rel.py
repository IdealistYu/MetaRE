"""Unit tests for the Bartiq metamorphic relations (metare/relations/bartiq_rel.py).

Three groups:
  1. helpers and generator (expression equality, determinism / renaming property, diversity);
  2. every MR runs on unmodified Bartiq without *framework* errors;
  3. fault injection: for every NECESSARY MR an artificial fault is monkeypatched into Bartiq and
     the MR must report more violations than on the unmodified tool (the checker is not vacuous);
  4. pinned facts: the minimal reproductions listed in docs/mr_spec_bartiq.md "Pilot findings".
"""
from __future__ import annotations

import dataclasses
import itertools
import random
import sys
import warnings

import pytest

from importlib import metadata

if tuple(int(x) for x in metadata.version("bartiq").split(".")[:2]) < (0, 17):
    pytest.skip("Bartiq relations are tested against Bartiq >= 0.17 (conda environment metare-bartiq)",
                allow_module_level=True)
import bartiq
import bartiq.compilation._compile as C
import bartiq.compilation._evaluate as E
import bartiq.compilation.derived_resources as D
import bartiq.repetitions as R
import bartiq.transform as T
import pytest
import sympy

from metare import core
from metare.relations import bartiq_rel as br

SB = sys.modules["bartiq.symbolics.sympy_backend"]   # the module (bartiq.symbolics.sympy_backend is the instance)
MRS = {m.id: m for m in core.load_relations(["bartiq"])}
NECESSARY_IDS = sorted(i for i, m in MRS.items() if m.kind == core.NECESSARY)


def run_cases(mr_id: str, n: int, seed: int = 7):
    return [core.execute(MRS[mr_id], core.case_rng(seed, mr_id, i)) for i in range(n)]


def count(outs, verdict):
    return sum(o.verdict == verdict for o in outs)


# ----------------------------------------------------------------------------------------
# 1. helpers and generator
# ----------------------------------------------------------------------------------------
def test_registry_is_complete_and_documented():
    assert len(MRS) == 26
    for m in MRS.values():
        assert m.tool == "bartiq" and m.layer in ("L1", "L3") and m.id.startswith(f"BTQ-{m.layer}-")
        assert len(m.basis) > 40, m.id
    assert {i for i, m in MRS.items() if m.kind == core.OBSERVATION} == {
        "BTQ-L1-05", "BTQ-L3-04", "BTQ-L3-11", "BTQ-L3-12"}


def test_expr_equal_decides_correctly():
    rng = random.Random(0)
    N, M = sympy.symbols("N M")
    assert br.expr_equal(N + N, 2 * N, rng) == (True, None)
    assert br.expr_equal((N + 1) ** 2, N ** 2 + 2 * N + 1, rng)[0] is True
    # not simplifiable by sympy, but numerically equal on positive integers
    assert br.expr_equal(sympy.floor(N / 2) + sympy.ceiling(N / 2), N, rng)[0] is True
    assert br.expr_equal(sympy.Max(N, M) + sympy.Min(N, M), N + M, rng)[0] is True
    # float coefficients produced by Bartiq's arithmetic-sequence formula
    assert br.expr_equal(0.5 * N * (N + 1), N * (N + 1) / 2, rng)[0] is True
    eq, wit = br.expr_equal(N * M, N * M + 1, rng)
    assert eq is False and "point" in wit
    assert br.expr_equal(sympy.ceiling(sympy.log(N, 2)), sympy.floor(sympy.log(N, 2)), rng)[0] is False
    assert br.expr_equal(3, 3.0000000000001, rng)[0] is True          # inside the 1e-9 relative tolerance
    assert br.expr_equal(3, 3.001, rng)[0] is False
    # undefined on the whole domain -> undecided, never a violation
    assert br.expr_equal(sympy.sqrt(-N) + N, sympy.sqrt(-N) + N + 1, rng)[0] is None
    # non-finite values are never accepted as equal, even when structurally identical
    assert br.expr_equal(sympy.zoo, sympy.zoo, rng)[0] is None and br.expr_equal(sympy.nan, 1, rng)[0] is None
    # symbols with namespaced names (promoted parameters) are handled
    a = sympy.Symbol("blk.N")
    assert br.expr_equal(a * 2, a + a, rng)[0] is True and br.expr_equal(a, a + 1, rng)[0] is False


def test_compare_reports_missing_keys_and_type_changes():
    rng = random.Random(0)
    N = sympy.Symbol("N")
    diffs, und = br._compare({"res:x": N, "type:x": "additive"}, {"res:x": N, "type:x": "other", "res:y": 1}, rng)
    assert {d["key"] for d in diffs} == {"type:x", "res:y"} and not und


def test_seq_terms():
    assert [int(t) for t in br.seq_terms({"type": "constant", "multiplier": 3}, 2)] == [3, 3]
    assert [int(t) for t in br.seq_terms({"type": "arithmetic", "initial_term": 2, "difference": 3}, 3)] == [2, 5, 8]
    assert [int(t) for t in br.seq_terms({"type": "geometric", "ratio": 2}, 4)] == [1, 2, 4, 8]
    assert [int(t) for t in br.seq_terms(
        {"type": "custom", "term_expression": "it**2 + 1", "iterator_symbol": "it"}, 3)] == [1, 2, 5]


def test_generator_is_deterministic_and_renaming_preserves_structure():
    for seed in range(40):
        cfg = br.rand_cfg(random.Random(seed))
        a, b = br.gen_tree(seed, cfg), br.gen_tree(seed, cfg)
        assert a == b
        nm = cfg.names()
        alt = dataclasses.replace(nm, inner=br.ALT_INNER_POOL, child=br.ALT_CHILD_POOL, root=br.ALT_ROOT_POOL,
                                  port_leaf="sz", port_comp="wd", local="lv", root_port="Xin")
        c = br.gen_tree(seed, cfg, alt)
        shape = lambda d: [(len(p), len(n.get("children", [])), len(n.get("input_params", [])),  # noqa: E731
                            sorted(r["name"] for r in n.get("resources", [])), "repetition" in n)
                           for p, n in br._walk(d)]
        assert shape(a) == shape(c)
        used = {p for _, n in br._walk(c) for p in n["input_params"]} | {n["name"] for _, n in br._walk(c)}
        assert not used & (set(br.INNER_POOL) | set(br.CHILD_POOL) | set(br.ROOT_POOL))


def test_generator_is_diverse_and_valid():
    depth, kinds, seen, compiled = set(), set(), set(), 0
    n = 300
    for seed in range(n):
        cfg = br.rand_cfg(random.Random(seed))
        d = br.gen_tree(seed, cfg)
        depth.add(max(len(p) for p, _ in br._walk(d)))
        for _, node in br._walk(d):
            if "repetition" in node:
                kinds.add(node["repetition"]["sequence"]["type"])
                seen.add("symbolic_count" if isinstance(node["repetition"]["count"], str) else "literal_count")
            seen.update(r["type"] for r in node.get("resources", []))
            seen.update(k for k in ("local_variables", "ports", "linked_params") if node.get(k))
            for lp in node.get("linked_params", []):
                if any(t.count(".") > 1 for t in lp["targets"]):
                    seen.add("deep_link")
            for r in node.get("resources", []):
                seen.update(f for f in ("log2", "ceiling", "floor", "max", "min", "sqrt", "**") if f in str(r["value"]))
        try:
            r = br._compile(d)
            compiled += 1
            if any("." in p for p in r.input_params):
                seen.add("promoted_param")
        except TypeError:      # known tool errors (see Pilot findings E1): never a generator problem
            pass
    assert depth == {1, 2, 3, 4}
    assert kinds == {"constant", "arithmetic", "geometric", "custom", "closed_form"}
    assert {"additive", "multiplicative", "other", "local_variables", "ports", "linked_params", "deep_link",
            "promoted_param", "symbolic_count", "literal_count", "log2", "ceiling", "floor", "max", "min", "sqrt",
            "**"} <= seen
    assert compiled >= 0.95 * n     # the generator only produces routines Bartiq accepts


def test_res_types_predicts_compiled_resources():
    for seed in range(60):
        cfg = br.rand_cfg(random.Random(seed))
        d = br.gen_tree(seed, cfg)
        try:
            r = br._compile(d)
        except TypeError:
            continue
        assert {k: v.type.value for k, v in r.resources.items()} == br.res_types(d)


def test_undeepen_removes_all_deep_links():
    found = 0
    for seed in range(40):
        cfg = br.rand_cfg(random.Random(seed), max_depth=3, unlinked=0.5, deep=0.9)
        d = br.gen_tree(seed, cfg)
        found += br._undeepen(d, [0])
        assert all(t.count(".") == 1 for _, n in br._walk(d) for lp in n.get("linked_params", [])
                   for t in lp["targets"])
    assert found > 20


def test_expected_rollup_covers_repetitions():
    rep = lambda seq: {"repetition": {"count": 3, "sequence": seq}}  # noqa: E731
    f = lambda *a: float(br._expected_rollup(*a))                    # noqa: E731
    assert f({}, "additive", [2, 3.5], None) == 5.5 and f({}, "multiplicative", [2, 3], None) == 6
    assert f(rep({"type": "constant", "multiplier": 2}), "additive", [5], 3) == 30
    assert f(rep({"type": "constant", "multiplier": 2}), "multiplicative", [2], 3) == 64
    assert f(rep({"type": "arithmetic", "initial_term": 2, "difference": 3}), "additive", [5], 3) == 75
    assert f(rep({"type": "geometric", "ratio": 2}), "additive", [5], 3) == 35
    assert f(rep({"type": "custom", "term_expression": "it**2 + 1", "iterator_symbol": "it"}), "additive", [5], 3) == 40
    assert f(rep({"type": "closed_form", "sum": "nt**2", "num_terms_symbol": "nt"}), "additive", [5], 3) == 45
    # not defined by any document -> not checked
    assert br._expected_rollup(rep({"type": "geometric", "ratio": 2}), "multiplicative", [5], 3) is None
    assert br._expected_rollup(rep({"type": "constant", "multiplier": 2}), "additive", [5], sympy.Symbol("k")) is None


def test_presubstitute_binds_parameters():
    d = {"name": "root", "input_params": ["M"], "children": [
        {"name": "a", "input_params": ["N", "n"], "resources": [{"name": "T", "type": "additive", "value": "N*n"}]}],
        "linked_params": [{"source": "M", "targets": ["a.N"]}]}
    d2 = br._presubstitute(d, {"M": 3, "a.n": 5}, [])
    r = br._compile(d2)
    assert r.resources["T"].value == 15 and list(r.input_params) == []


# ----------------------------------------------------------------------------------------
# 2. every MR runs on unmodified Bartiq without framework errors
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
            assert o.detail["exception"] in ("TypeError", "ValidationError", "ZeroDivisionError"), o.detail
    assert count(outs, core.PASS) + count(outs, core.VIOLATION) >= 10, "MR is skipped or errors too often"
    if MRS[mr_id].kind == core.NECESSARY:
        assert count(outs, core.PASS) >= 10


def test_outcome_inputs_are_json_serialisable():
    import json
    for mr_id in sorted(MRS):
        for o in run_cases(mr_id, 3, seed=11):
            json.dumps(o.input)
            json.dumps(o.detail, default=str)


# ----------------------------------------------------------------------------------------
# 3. fault injection
# ----------------------------------------------------------------------------------------
def f_drop_first_child(mp):
    """Roll-up forgets the first child (order dependent)."""
    orig = C._generate_arithmetic_resources

    def bad(resources, compiled_children, backend):
        kids = dict(list(compiled_children.items())[1:]) if len(compiled_children) > 1 else compiled_children
        return orig(resources, kids, backend)

    mp.setattr(C, "_generate_arithmetic_resources", bad)


def f_drop_min_name_child(mp):
    """Roll-up forgets the child with the alphabetically smallest name (name dependent)."""
    orig = C._generate_arithmetic_resources

    def bad(resources, compiled_children, backend):
        kids = compiled_children
        if len(kids) > 1:
            kids = {k: v for k, v in kids.items() if k != min(kids)}
        return orig(resources, kids, backend)

    mp.setattr(C, "_generate_arithmetic_resources", bad)


def f_constant_rep_plus_one(mp):
    mp.setattr(R.ConstantSequence, "get_sum", lambda self, expr, count, backend: (count * self.multiplier + 1) * expr)
    mp.setattr(R.ConstantSequence, "get_prod", lambda self, expr, count, backend: expr ** (count * self.multiplier + 1))


def f_sequence_sum_plus_one(mp):
    for cls in (R.ArithmeticSequence, R.GeometricSequence, R.CustomSequence):
        orig = cls.get_sum
        mp.setattr(cls, "get_sum", lambda self, expr, count, backend, _o=orig: _o(self, expr, count, backend) + expr)


def f_substitute_ignores_N(mp):
    """Substitution silently skips the symbol called 'N' (name dependent)."""
    orig = SB.SympyBackend.substitute

    def bad(self, expr, replacements, functions_map=None):
        return orig(self, expr, {k: v for k, v in replacements.items() if k != "N"}, functions_map)

    mp.setattr(SB.SympyBackend, "substitute", bad)


def _f_link_off_by_one(mp, pred):
    orig = C._compile_linked_params

    def bad(inputs, linked_params, backend):
        out = orig(inputs, linked_params, backend)
        for source, targets in linked_params.items():
            if pred(source):
                for child, param in targets:
                    out[child][param] = out[child][param] + 1
        return out

    mp.setattr(C, "_compile_linked_params", bad)


def f_link_from_M_off_by_one(mp):
    _f_link_off_by_one(mp, lambda s: s == "M")


def f_deep_link_off_by_one(mp):
    _f_link_off_by_one(mp, lambda s: "." in s)


def f_highwater_order_dependent(mp):
    orig = D.calculate_highwater

    def bad(routine, backend, resource_name="qubit_highwater", ancillae_name="local_ancillae"):
        v = orig(routine, backend, resource_name, ancillae_name)
        if routine.children_order:
            v = v + routine.children[routine.children_order[0]].resources[resource_name].value
        return v

    mp.setattr(D, "calculate_highwater", bad)


def f_evaluate_off_by_one(mp):
    orig = E.evaluate_resources

    def bad(resources, inputs, backend, custom_funcs=None):
        out = orig(resources, inputs, backend, custom_funcs)
        return {k: dataclasses.replace(v, value=v.value + 1) for k, v in out.items()}

    mp.setattr(E, "evaluate_resources", bad)


def f_evaluate_wrong_parameter(mp):
    """evaluate substitutes value+1 for the alphabetically first assigned parameter."""
    orig = E.evaluate_resources

    def bad(resources, inputs, backend, custom_funcs=None):
        if inputs:
            first = min(inputs)
            inputs = {**inputs, first: inputs[first] + 1}
        return orig(resources, inputs, backend, custom_funcs)

    mp.setattr(E, "evaluate_resources", bad)


def f_nondeterministic_sum(mp):
    counter = itertools.count()
    mp.setattr(SB.SympyBackend, "sum", lambda self, *args: sympy.Add(*args) + next(counter))


def f_dict_input_corrupted(mp):
    orig = C.ensure_routine

    def bad(x):
        r = orig(x)
        if isinstance(x, dict):
            r = r.model_copy(deep=True)
            node = r
            while not node.resources and node.children:
                node = node.children[0]
            if node.resources:
                node.resources[0].value = 12345
        return r

    mp.setattr(C, "ensure_routine", bad)


def f_serializer_off_by_one(mp):
    orig = SB.serialize_expression
    mp.setattr(SB, "serialize_expression", lambda e: orig(e) + " + 1")


def f_skip_verification_changes_result(mp):
    orig = bartiq.compile_routine

    def bad(routine, **kw):
        res = orig(routine, **kw)
        if "SKIP_VERIFICATION" in str(kw.get("compilation_flags")) and res.routine.resources:
            r = res.routine
            name = next(iter(r.resources))
            res.routine = dataclasses.replace(r, resources={
                **r.resources, name: dataclasses.replace(r.resources[name], value=r.resources[name].value + 1)})
        return res

    mp.setattr(bartiq, "compile_routine", bad)


def f_aggregation_not_expanded(mp):
    mp.setattr(T, "_expand_aggregation_dict", lambda aggregation_dict, backend=T.BACKEND: aggregation_dict)


def f_port_size_off_by_one(mp):
    orig = C._param_tree_from_compiled_ports

    def bad(connections_map, compiled_ports):
        return {k: {kk: vv + 1 for kk, vv in v.items()} for k, v in orig(connections_map, compiled_ports).items()}

    mp.setattr(C, "_param_tree_from_compiled_ports", bad)


FAULTS = {
    "BTQ-L1-01": [f_drop_first_child],
    "BTQ-L1-02": [f_drop_first_child],
    "BTQ-L1-03": [f_constant_rep_plus_one],
    "BTQ-L1-04": [f_sequence_sum_plus_one],
    "BTQ-L1-06": [f_drop_min_name_child],
    "BTQ-L1-07": [f_drop_first_child],
    "BTQ-L1-08": [f_substitute_ignores_N],
    "BTQ-L1-09": [f_link_from_M_off_by_one],
    "BTQ-L1-10": [f_drop_first_child],
    "BTQ-L1-11": [f_deep_link_off_by_one],
    "BTQ-L1-12": [f_highwater_order_dependent],
    "BTQ-L3-01": [f_evaluate_off_by_one, f_evaluate_wrong_parameter],
    "BTQ-L3-02": [f_evaluate_off_by_one],
    "BTQ-L3-03": [f_drop_first_child, f_constant_rep_plus_one, f_evaluate_wrong_parameter],
    "BTQ-L3-05": [f_nondeterministic_sum],
    "BTQ-L3-06": [f_dict_input_corrupted],
    "BTQ-L3-07": [f_serializer_off_by_one],
    "BTQ-L3-08": [f_skip_verification_changes_result, f_evaluate_off_by_one],
    "BTQ-L3-09": [f_aggregation_not_expanded],
    "BTQ-L3-10": [f_port_size_off_by_one],
}
FAULT_CASES = [(i, f) for i, fs in sorted(FAULTS.items()) for f in fs]


def test_every_necessary_mr_has_a_fault_injection_test():
    assert sorted(FAULTS) == NECESSARY_IDS


@pytest.mark.parametrize("mr_id,fault", FAULT_CASES, ids=[f"{i}:{f.__name__}" for i, f in FAULT_CASES])
def test_fault_is_detected(mr_id, fault, monkeypatch):
    n = 30
    baseline = count(run_cases(mr_id, n), core.VIOLATION)
    with monkeypatch.context() as mp:
        fault(mp)
        SB._attempt_numeric_evaluation.cache_clear()
        faulty = count(run_cases(mr_id, n), core.VIOLATION)
    SB._attempt_numeric_evaluation.cache_clear()
    assert faulty >= baseline + 3, f"{mr_id} did not expose {fault.__name__}: {baseline} -> {faulty} violations"


# ----------------------------------------------------------------------------------------
# 4. pinned facts behind docs/mr_spec_bartiq.md "Pilot findings" (Bartiq 0.17.0)
# ----------------------------------------------------------------------------------------
def _leaf(value, typ="additive", params=("N",)):
    return {"name": "a", "input_params": list(params), "resources": [{"name": "T", "type": typ, "value": value}]}


def _rep(seq, count="k", typ="additive", value="N"):
    return {"name": "root", "input_params": ["N", "k"], "children": [_leaf(value, typ)],
            "linked_params": [{"source": "N", "targets": ["a.N"]}], "repetition": {"count": count, "sequence": seq}}


def test_fact_v1_sequential_substitution_captures_swapped_names():
    d = {"name": "root", "input_params": ["N", "M"], "children": [_leaf("N + 2*M", params=("N", "M"))],
         "linked_params": [{"source": "M", "targets": ["a.N"]}, {"source": "N", "targets": ["a.M"]}]}
    N, M = sympy.symbols("N M")
    assert br._compile(d).resources["T"].value == 3 * N          # a simultaneous substitution gives M + 2*N
    # with fresh names in the child the result is the expected one
    d["children"] = [_leaf("p + 2*q", params=("p", "q"))]
    d["linked_params"] = [{"source": "M", "targets": ["a.p"]}, {"source": "N", "targets": ["a.q"]}]
    assert br._compile(d).resources["T"].value == M + 2 * N


def test_fact_v1b_repetition_resubstitutes_compiled_child_values():
    a = {"name": "a", "input_params": ["x"], "resources": [{"name": "T", "type": "additive", "value": "x"}]}
    mid = {"name": "rep", "input_params": ["N", "M"], "children": [a],
           "linked_params": [{"source": "M", "targets": ["a.x"]}]}
    root = {"name": "root", "input_params": ["N", "K"], "children": [mid],
            "linked_params": [{"source": "K", "targets": ["rep.N"]}, {"source": "N", "targets": ["rep.M"]}]}
    N, K = sympy.symbols("N K")
    assert br._compile(root).resources["T"].value == N           # no repetition: a.x = rep.M = N
    mid["repetition"] = {"count": 2, "sequence": {"type": "constant", "multiplier": 1}}
    assert br._compile(root).resources["T"].value == 2 * N       # Bartiq 0.12.1 gave 2*K here (finding B2)


def test_fact_v1c_generated_parameter_names_collide_under_repetition():
    # no user-chosen name is reused across scopes except the routine name "p" nested in "p"
    leaf = {"name": "r", "input_params": ["t"], "resources": [{"name": "T", "type": "additive", "value": "t"}]}
    inner = {"name": "p", "input_params": ["b"], "children": [leaf]}
    outer = {"name": "p", "input_params": ["b"], "children": [inner],
             "linked_params": [{"source": "b", "targets": ["p.r.t"]}]}
    root = {"name": "root", "input_params": ["R"], "children": [outer],
            "linked_params": [{"source": "R", "targets": ["p.p.b"]}]}
    R, pb = sympy.Symbol("R"), sympy.Symbol("p.b")
    assert br._compile(root).resources["T"].value == pb          # r.t = outer b = promoted parameter "p.b"
    outer["repetition"] = {"count": 2, "sequence": {"type": "constant", "multiplier": 1}}
    assert br._compile(root).resources["T"].value == 2 * pb      # Bartiq 0.12.1 gave 2*R here (finding B2)


def _hygienic_patches(mp):
    """In-memory variant of Bartiq with capture-free substitution (used only to confirm the root cause of V1)."""
    def substitute(self, expr, replacements, functions_map=None):
        if isinstance(expr, (int, float)):
            return expr
        names = {sym.name for sym in expr.free_symbols}
        expr = expr.subs([(sympy.Symbol(o), n) for o, n in replacements.items() if o in names], simultaneous=True)
        for name, func in (functions_map or {}).items():
            expr = self._define_function(expr, name, func)
        return expr if isinstance(expr, (int, float)) else self.ensure_native_number(expr)

    mp.setattr(SB.SympyBackend, "substitute", substitute)


def test_fact_v1_root_cause_confirmed_by_hygienic_substitution(monkeypatch):
    N, M, K = sympy.symbols("N M K")
    swap = {"name": "root", "input_params": ["N", "M"], "children": [_leaf("N + 2*M", params=("N", "M"))],
            "linked_params": [{"source": "M", "targets": ["a.N"]}, {"source": "N", "targets": ["a.M"]}]}
    a = {"name": "a", "input_params": ["x"], "resources": [{"name": "T", "type": "additive", "value": "x"}]}
    mid = {"name": "rep", "input_params": ["N", "M"], "children": [a],
           "linked_params": [{"source": "M", "targets": ["a.x"]}],
           "repetition": {"count": 2, "sequence": {"type": "constant", "multiplier": 1}}}
    rep = {"name": "root", "input_params": ["N", "K"], "children": [mid],
           "linked_params": [{"source": "K", "targets": ["rep.N"]}, {"source": "N", "targets": ["rep.M"]}]}
    assert br._compile(swap).resources["T"].value == 3 * N and br._compile(rep).resources["T"].value == 2 * N
    _hygienic_patches(monkeypatch)
    assert br._compile(swap).resources["T"].value == M + 2 * N
    assert br._compile(rep).resources["T"].value == 2 * N
    # violations of NECESSARY relations in the campaign (seed 0) disappear under the same patch
    for mr_id, index in [("BTQ-L1-01", 481), ("BTQ-L1-02", 1), ("BTQ-L1-08", 177), ("BTQ-L1-09", 153),
                         ("BTQ-L1-11", 4), ("BTQ-L1-11", 56), ("BTQ-L1-11", 180)]:
        assert core.execute(MRS[mr_id], core.case_rng(0, mr_id, index)).verdict == core.PASS, (mr_id, index)


def test_pilot_violations_reproduce_on_unmodified_bartiq():
    for mr_id, index in [("BTQ-L1-02", 1), ("BTQ-L1-08", 177), ("BTQ-L1-09", 153), ("BTQ-L1-11", 4)]:
        assert core.execute(MRS[mr_id], core.case_rng(0, mr_id, index)).verdict == core.VIOLATION, (mr_id, index)


def test_fact_e1_quadratic_custom_sequence_with_symbolic_count_raises():
    seq = {"type": "custom", "term_expression": "it**2 + 1", "iterator_symbol": "it"}
    with pytest.raises(TypeError, match="cannot determine truth value of Relational"):
        br._compile(_rep(seq))
    assert br._compile(_rep(dict(seq, term_expression="it + 1"))) is not None   # linear term compiles


def test_fact_e2_geometric_ratio_one_raises():
    with pytest.raises(TypeError, match="Cannot convert nan to int"):
        br._compile(_rep({"type": "geometric", "ratio": 1}, count=3))
    with pytest.raises(TypeError, match="Cannot convert nan to int"):   # symbolic count
        br._compile(_rep({"type": "geometric", "ratio": 1}))
    with pytest.raises(TypeError, match="Cannot convert nan to int"):   # constant-valued child resource
        br._compile(_rep({"type": "geometric", "ratio": 1}, count=3, value="5"))


def test_fact_e3_symbolic_sequence_parameter_cannot_be_exported():
    import pydantic
    d = _rep({"type": "constant", "multiplier": "m"})
    d["input_params"].append("m")
    res = br._compile_result(d)
    assert res.routine.resources["T"].value == sympy.Mul(*sympy.symbols("N k m"))
    with pytest.raises(pydantic.ValidationError):
        res.to_qref()


def test_fact_e4_closed_form_without_prod_does_not_round_trip():
    res = br._compile_result(_rep({"type": "closed_form", "sum": "nt**2", "num_terms_symbol": "nt"}))
    q = res.to_qref()
    assert q.program.repetition.sequence.prod == "None"
    with pytest.raises(TypeError):
        bartiq.CompiledRoutine.from_qref(q, bartiq.sympy_backend)


def test_fact_o1_multiplicative_under_nonconstant_sequences():
    ev = lambda seq: bartiq.evaluate(br._compile(_rep(seq, typ="multiplicative")), {"N": 10, "k": 3}  # noqa: E731
                                     ).routine.resources["T"].value
    assert ev({"type": "constant", "multiplier": 2}) == 10 ** 6                  # expr ** (count * multiplier)
    assert ev({"type": "arithmetic", "initial_term": 2, "difference": 3}) == 2 * 5 * 8 * 10 ** 3   # prod(term_i * expr)
    assert ev({"type": "geometric", "ratio": 2}) == 10 * (3 + 1) * 2 ** 6        # expr*(count+1)*ratio**(count(count+1)/2)


def test_fact_o2_large_integers_are_rounded_to_15_digits():
    r = br._compile(_leaf("N**12 + 1"))
    got = bartiq.evaluate(r, {"N": 37}).routine.resources["T"].value
    assert isinstance(got, int) and got != 37 ** 12 + 1 and abs(got - 37 ** 12) < 10 ** 5


def test_fact_o3_evaluate_substitutes_sequentially():
    r = br._compile(_leaf("N + 2*M", params=("N", "M")))
    N, M, K = sympy.symbols("N M K")
    assert bartiq.evaluate(r, {"N": "M", "M": "N"}).routine.resources["T"].value == 3 * N
    assert bartiq.evaluate(r, {"N": "M + 1", "M": 5}).routine.resources["T"].value == 16
    assert bartiq.evaluate(r, {"M": 5, "N": "M + 1"}).routine.resources["T"].value == M + 11


def test_fact_o4_recompiling_output_with_repetition_is_rejected():
    res = br._compile_result(_rep({"type": "constant", "multiplier": 2}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(bartiq.errors.BartiqCompilationError, match="should not contain any resources"):
            bartiq.compile_routine(res.to_qref())


def test_fact_max_of_integer_and_irrational_constant_raises():
    # regression relative to Bartiq 0.12.1, which returns 3.32192809488736 and 1.41421356237309
    for value in ("max(2, log2(10))", "max(1, sqrt(2))"):
        with pytest.raises(TypeError, match="Expected a number but got Max"):
            br._compile(_leaf(value, params=()))
    assert br._compile(_leaf("min(2, log2(10))", params=())).resources["T"].value == 2
    assert br._compile(_leaf("max(2, log2(8))", params=())).resources["T"].value == 3


# ----------------------------------------------------------------------------------------
# Round 2: relations added by the framework-guided gap analysis
# ----------------------------------------------------------------------------------------
def f_rollup_first_minus_rest(mp):
    """Additive roll-up computes first child - other children (order dependent, not monotone)."""
    orig = C._generate_arithmetic_resources

    def bad(resources, compiled_children, backend):
        out = orig(resources, compiled_children, backend)
        names = list(compiled_children)
        for k, v in list(out.items()):
            if v.type.value != "additive" or len(names) < 2:
                continue
            terms = [backend.as_expression(f"{c}.{k}") for c in names if k in compiled_children[c].resources]
            if len(terms) >= 2:
                out[k] = dataclasses.replace(v, value=2 * terms[0] - v.value)
        return out

    mp.setattr(C, "_generate_arithmetic_resources", bad)


def f_rollup_plus_one(mp):
    """Additive roll-up adds a constant 1 per parent (an offset: not homogeneous in the leaf costs)."""
    orig = C._generate_arithmetic_resources

    def bad(resources, compiled_children, backend):
        out = orig(resources, compiled_children, backend)
        return {k: (dataclasses.replace(v, value=v.value + 1) if v.type.value == "additive" else v)
                for k, v in out.items()}

    mp.setattr(C, "_generate_arithmetic_resources", bad)


ROUND2_FAULTS = {
    "BTQ-L1-13": [f_rollup_first_minus_rest],
    "BTQ-L1-14": [f_rollup_plus_one],
}
FAULTS.update(ROUND2_FAULTS)
ROUND2_CASES = [(i, f) for i, fs in sorted(ROUND2_FAULTS.items()) for f in fs]


@pytest.mark.parametrize("mr_id,fault", ROUND2_CASES, ids=[f"{i}:{f.__name__}" for i, f in ROUND2_CASES])
def test_round2_fault_is_detected(mr_id, fault, monkeypatch):
    test_fault_is_detected(mr_id, fault, monkeypatch)


def test_round2_monotone_cfg_has_no_modulo():
    rng = random.Random(3)
    for _ in range(30):
        cfg = br._monotone_cfg(rng)
        d = br.gen_tree(rng.getrandbits(48), cfg)
        for _, node in br._walk(d):
            for res in node.get("resources", []):
                assert "%" not in res["value"] and res["type"] == "additive"
            assert "local_variables" not in node
