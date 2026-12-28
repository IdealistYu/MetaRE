"""Unit tests for the OpenFermion resource_estimates relations (metare/relations/openfermion_rel.py).

Groups:
  1. registry sanity and helpers (formulas the relations rely on, checked on the package's own test values);
  2. every relation runs on the unmodified tool without errors raised by *our* code, inputs JSON-serialisable;
  3. fault injection: for every NECESSARY relation an artificial fault is monkeypatched into the tool and the
     relation must report more violations than on the unmodified tool.
Run with the e7-openfermion interpreter; skipped where openfermion is not installed.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import math

import pytest

pytest.importorskip("openfermion")
pytest.importorskip("openfermion.resource_estimates.sf.compute_cost_sf")

import openfermion.resource_estimates.df.compute_cost_df as DF
import openfermion.resource_estimates.pbc.df.compute_df_resources as PDF
import openfermion.resource_estimates.pbc.resources.data_types as DT
import openfermion.resource_estimates.pbc.sf.compute_sf_resources as PSF
import openfermion.resource_estimates.pbc.sparse.compute_sparse_resources as PSP
import openfermion.resource_estimates.pbc.thc.compute_thc_resources as PTHC
import openfermion.resource_estimates.sf.compute_cost_sf as SF
import openfermion.resource_estimates.sparse.costing_sparse as SP
import openfermion.resource_estimates.surface_code_compilation.physical_costing as PC
import openfermion.resource_estimates.thc.compute_cost_thc as THC

from metare import core
from metare.relations import openfermion_rel as ofr

MRS = {m.id: m for m in core.load_relations(["openfermion"])}
NECESSARY_IDS = sorted(i for i, m in MRS.items() if m.kind == core.NECESSARY)
N_CASES = 40


def run_cases(mr_id: str, n: int = N_CASES, seed: int = 11):
    return [core.execute(MRS[mr_id], core.case_rng(seed, mr_id, i)) for i in range(n)]


def count(outs, verdict):
    return sum(o.verdict == verdict for o in outs)


# ----------------------------------------------------------------------------------------
# 1. registry and helpers
# ----------------------------------------------------------------------------------------
def test_registry():
    assert len(MRS) == 26
    for m in MRS.values():
        assert m.tool == "openfermion" and m.id.startswith(f"OFR-{m.layer}-")
        assert len(m.basis) > 40, m.id
    assert {i for i, m in MRS.items() if m.kind == core.OBSERVATION} == {
        "OFR-L1-07", "OFR-L1-08", "OFR-L2-05", "OFR-L2-06", "OFR-L3-06", "OFR-L3-07"}


def test_wrappers_reproduce_package_test_values():
    # values asserted in the package's own unit tests (Reiher FeMoCo, two-pass protocol)
    p = {"variant": "thc", "n": 108, "lam": 306.3, "dE": 0.001, "chi": 10, "beta": 16, "M": 350, "stps": 20000}
    s = ofr.run_cost(p)[0]
    assert ofr.run_cost(dict(p, stps=s)) == (10912, 5250145120, 2142)
    p = {"variant": "sparse", "n": 108, "lam": 2135.3, "d": 705831, "dE": 0.001, "chi": 10, "stps": 20000}
    s = ofr.run_cost(p)[0]
    assert ofr.run_cost(dict(p, stps=s)) == (26347, 88371052334, 2190)


def test_iters_and_control_register_helpers():
    assert ofr.iters_of(306.3, 0.001) == math.ceil(math.pi * 306.3 / 0.002)
    for I in (2, 3, 64, 1000, 2 ** 20):
        lam = ofr.lam_for_iters(I, 0.001)
        assert ofr.iters_of(lam, 0.001) == I
    assert ofr.control_register_qubits("thc", 64) == 2 * 7 - 1      # ceil(log2 65) = 7
    assert ofr.control_register_qubits("sf", 64) == 2 * 6 - 1       # ceil(log2 64) = 6


def test_domain_exit_becomes_skip():
    # utils.QR calls sys.exit outside its domain; this must be a Skip, never a SystemExit
    p = {"variant": "df", "n": 100, "lam": 100.0, "dE": 0.001, "L": 40, "Lxi": 41, "chi": 10, "beta": 20,
         "stps": 20000}
    with pytest.raises(core.Skip):
        ofr.run_cost(p)


def test_module_does_not_import_openfermion_at_import_time():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(ofr))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top for a in n.names] + [getattr(n, "module", "") or "" for n in top]
    assert not any("openfermion" in x or x == "numpy" for x in names)


# ----------------------------------------------------------------------------------------
# 2. runs without framework errors; inputs serialisable
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mr_id", sorted(MRS))
def test_runs_and_inputs_serialisable(mr_id):
    outs = run_cases(mr_id, 15)
    for o in outs:
        json.dumps(o.input)
        if o.verdict == core.ERROR:
            # the only tolerated error is the tool's own timedelta overflow in cost_estimator (recorded, Phase 2)
            assert o.detail["exception"] == "OverflowError", o.detail
            assert "physical_costing.py" in o.detail["traceback"]
    assert count(outs, core.PASS) + count(outs, core.VIOLATION) >= 5, mr_id


# ----------------------------------------------------------------------------------------
# 3. fault injection
# ----------------------------------------------------------------------------------------
MOL = [(SF, "compute_cost"), (DF, "compute_cost"), (THC, "compute_cost"), (SP, "cost_sparse")]


def _lam_dE(fn_mod, args):
    if fn_mod is SP:
        return args[1], args[3]
    return args[1], args[2]


def patch_molecular(monkeypatch, transform):
    """transform(lam, dE, out, kwargs) -> new out, applied to all four cost functions."""
    for mod, name in MOL:
        orig = getattr(mod, name)

        def fake(*args, _orig=orig, _mod=mod, **kw):
            out = _orig(*args, **kw)
            lam, dE = _lam_dE(_mod, args)
            return transform(lam, dE, out, kw)

        monkeypatch.setattr(mod, name, fake)


def patch_estimator(monkeypatch, transform):
    orig = PC.cost_estimator

    def fake(q, t, p=1e-3, portion=1.0):
        cost, params = orig(q, t, p, portion)
        if cost is None:
            return cost, params
        return transform(cost, q, t, p, portion), params

    monkeypatch.setattr(PC, "cost_estimator", fake)


def patch_estimate_cost(monkeypatch, transform):
    orig = PC.AlgorithmParameters.estimate_cost
    monkeypatch.setattr(PC.AlgorithmParameters, "estimate_cost", lambda self: transform(self, orig(self)))


US = datetime.timedelta(microseconds=1)

FAULTS = {
    "OFR-L1-01": lambda mp: patch_molecular(mp, lambda lam, dE, o, kw: (o[0] + int(lam) % 3, o[1], o[2])),
    "OFR-L1-02": lambda mp: patch_molecular(mp, lambda lam, dE, o, kw: (o[0] + int(round(1e4 * dE)), o[1], o[2])),
    "OFR-L1-03": lambda mp: patch_molecular(mp, lambda lam, dE, o, kw: (o[0], o[1] + int(lam * 8) % 3, o[2])),
    "OFR-L1-04": lambda mp: patch_molecular(mp, lambda lam, dE, o, kw: (o[0], o[1] + 1, o[2])),
    "OFR-L1-05": lambda mp: patch_molecular(
        mp, lambda lam, dE, o, kw: (o[0], o[1], o[2] + ofr.iters_of(lam, dE) % 2)),
    "OFR-L1-06": lambda mp: patch_molecular(mp, lambda lam, dE, o, kw: (o[0], float(o[1]), o[2])),
    "OFR-L2-01": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, duration=US * (10 ** 15 // t))),
    "OFR-L2-02": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, physical_qubit_count=10 ** 9 // q)),
    "OFR-L2-03": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, physical_qubit_count=int(10 ** 6 / b))),
    "OFR-L2-04": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, physical_qubit_count=int(1 / p))),
    "OFR-L2-07": lambda mp: patch_estimate_cost(mp, lambda s, c: dataclasses.replace(c, duration=c.duration + US)),
    "OFR-L2-08": lambda mp: patch_estimate_cost(mp, lambda s, c: dataclasses.replace(c, duration=c.duration + US)),
    "OFR-L2-09": lambda mp: patch_estimate_cost(
        mp, lambda s, c: dataclasses.replace(c, physical_qubit_count=c.physical_qubit_count + 1)),
    "OFR-L2-10": lambda mp: patch_estimate_cost(
        mp, lambda s, c: dataclasses.replace(
            c, physical_qubit_count=c.physical_qubit_count + len(s.magic_state_factory.details))),
    "OFR-L2-11": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, algorithm_failure_probability=0.2)),
    "OFR-L3-03": lambda mp: patch_estimator(
        mp, lambda c, q, t, p, b: dataclasses.replace(c, physical_qubit_count=c.physical_qubit_count + 1)),
}


def _fault_pbc_wrapper(mp):
    for mod in (PSF, PDF, PTHC, PSP):
        orig = mod.compute_cost
        mp.setattr(mod, "compute_cost",
                   lambda *a, _o=orig, **kw: dataclasses.replace(_o(*a, **kw), total_toffolis=_o(*a, **kw).total_toffolis + 1))


def _fault_beta(mp):
    orig = PDF.compute_beta_for_resources
    fake = lambda *a, **kw: orig(*a, **kw) + 1
    mp.setattr(PDF, "compute_beta_for_resources", fake)
    mp.setattr(PTHC, "compute_beta_for_resources", fake)


def _fault_roundtrip(mp):
    mp.setattr(DT.ResourceEstimates, "dict",
               lambda self: {"toffolis_per_step": self.toffolis_per_step, "total_toffolis": self.total_toffolis,
                             "logical_qubits": self.logical_qubits + 1})


def _fault_verbose(mp):
    patch_molecular(mp, lambda lam, dE, o, kw: (o[0], o[1], o[2] + (1 if kw.get("verbose") else 0)))


FAULTS.update({"OFR-L3-01": _fault_pbc_wrapper, "OFR-L3-02": _fault_beta, "OFR-L3-04": _fault_roundtrip,
               "OFR-L3-05": _fault_verbose})


def test_every_necessary_relation_has_a_fault():
    assert set(FAULTS) == set(NECESSARY_IDS)


@pytest.mark.parametrize("mr_id", NECESSARY_IDS)
def test_fault_injection(mr_id, monkeypatch):
    base = count(run_cases(mr_id), core.VIOLATION)
    FAULTS[mr_id](monkeypatch)
    faulty = count(run_cases(mr_id), core.VIOLATION)
    assert faulty > base and faulty >= 3, (mr_id, base, faulty)
