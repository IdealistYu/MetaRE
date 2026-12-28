"""Metamorphic relations for PennyLane's logical resource estimator (``pennylane.estimator``, 0.45.1).

Layers
------
L1  logical counting (composition, symbolic operators, documented per-operator rules, closed forms)
L3  interface (workflow forms, gate sets, wire accounting options, ``Resources`` arithmetic, config)

Specification, sources and line numbers for every ``basis`` are in ``docs/mr_spec_pennylane.md``.

Design notes
------------
* PennyLane is imported lazily (:func:`_qre`, :func:`_qml`), so that this module can be imported, and
  its relations listed, in an environment without PennyLane.
* Every entry point of the tool is looked up through its module attribute *at call time*
  (``qre.estimate``, ``qre.Resources.add_series`` ...), so that the fault-injection tests in
  ``tests/test_pennylane_rel.py`` can monkeypatch the tool.
* Test inputs are *specs*: JSON-serialisable descriptions of resource operators that :func:`build`
  turns into ``ResourceOperator`` instances. A workflow is a list of specs; the quantum function
  handed to ``estimate`` instantiates them in order. Every outcome stores the specs it used.
* Gate counts are compared by gate name (``Resources.gate_counts``), exactly, after dropping zero
  entries. "Full" comparisons additionally compare the three wire counts.
* A relation never catches an exception of the tool, with two stated exceptions: PNL-L1-17 treats a
  ``ValueError`` raised by an operator *constructor* for a boundary size as "size rejected" (skip),
  and PNL-L3-10 handles the documented ``ValueError`` of a tight wire budget, which is the output
  that relation is about (expected when the budget is insufficient, a violation when it suffices).
"""
from __future__ import annotations

import functools
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from ..core import NECESSARY, OBSERVATION, Skip, mr, ok, violation

TOOL = "pennylane"
DEFAULT_GATE_SET = ("Toffoli", "T", "CNOT", "X", "Y", "Z", "S", "Hadamard")
# Operators without a resource decomposition (resource_decomp raises ResourcesUndefinedError);
# every gate set used by the relations contains them, see estimate() docstring note.
FUNDAMENTAL = ("Hadamard", "T", "CNOT")
PRECISIONS = (1e-2, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12)


# --------------------------------------------------------------------------------------
# Lazy access to the tool under test
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _qre():
    import pennylane.estimator as qre
    return qre


@functools.lru_cache(maxsize=None)
def _qml():
    import pennylane as qml
    return qml


_CURRENT: Dict[str, Any] = {}


def _set(inp: dict) -> dict:
    """Remember the input of the running case (attached to escaping exceptions by _traced)."""
    _CURRENT["inp"] = inp
    return inp


def _traced(fn):
    """Attach the current input to any exception escaping an MR body (nothing is swallowed)."""

    @functools.wraps(fn)
    def wrapper(rng):
        _CURRENT.clear()
        try:
            return fn(rng)
        except Skip:
            raise
        except BaseException as e:  # noqa: BLE001 - re-raised unchanged
            if not hasattr(e, "metare_input"):
                try:
                    e.metare_input = _CURRENT.get("inp", {})
                except Exception:  # noqa: BLE001 - exceptions without __dict__
                    pass
            raise

    return wrapper


# --------------------------------------------------------------------------------------
# Specs -> resource operators
# --------------------------------------------------------------------------------------
def _ham(spec: dict):
    qre = _qre()
    h = spec["ham"]
    if h["type"] == "pauli":
        return qre.PauliHamiltonian(h["num_qubits"], dict(h["terms"]))
    if h["type"] == "cdf":
        return qre.CDFHamiltonian(h["num_orbitals"], h["num_fragments"])
    if h["type"] == "thc":
        return qre.THCHamiltonian(h["num_orbitals"], h["tensor_rank"])
    raise ValueError(h["type"])


def build(spec: dict):
    """Instantiate the resource operator described by ``spec`` (queues it if a queue is recording)."""
    qre = _qre()
    name = spec["op"]
    if name == "Adjoint":
        return qre.Adjoint(build(spec["base"]))
    if name == "Controlled":
        return qre.Controlled(build(spec["base"]), spec["c"], spec["z"])
    if name == "Pow":
        return qre.Pow(build(spec["base"]), spec["z"])
    if name == "Prod":
        return qre.Prod([(build(s), k) for s, k in spec["factors"]])
    if name == "ChangeOpBasis":
        unc = build(spec["uncompute"]) if spec.get("uncompute") is not None else None
        return qre.ChangeOpBasis(build(spec["compute"]), build(spec["target"]), unc)
    if name == "Select":
        return qre.Select([build(s) for s in spec["ops"]])
    if name in ("QPE", "ControlledSequence", "IterativeQPE"):
        return getattr(qre, name)(build(spec["base"]), spec["n"])
    if name == "TrotterProduct":
        return qre.TrotterProduct([build(s) for s in spec["ops"]], spec["num_steps"], spec["order"])
    if name == "Qubitization":
        return qre.Qubitization(build(spec["prep"]), build(spec["select"]))
    if name in ("TrotterPauli", "TrotterCDF", "TrotterTHC"):
        return getattr(qre, name)(_ham(spec), spec["num_steps"], spec["order"])
    if name in ("SelectPauli", "QubitizeTHC", "SelectTHC", "PrepTHC"):
        return getattr(qre, name)(_ham(spec))
    kw = dict(spec.get("kw", {}))
    if spec.get("wires") is not None:
        kw["wires"] = list(spec["wires"])
    return getattr(qre, name)(**kw)


def workflow(specs: List[dict]):
    """Quantum function that instantiates ``specs`` in order (the documented function workflow)."""

    def circuit():
        for s in specs:
            build(s)

    return circuit


def est(specs: List[dict], gate_set=None, **kw):
    """qre.estimate on a function workflow. ``gate_set`` is a list of names or None."""
    gs = set(gate_set) if gate_set is not None else None
    return _qre().estimate(workflow(specs), gate_set=gs, **kw)()


def est_obj(obj, gate_set=None, **kw):
    """qre.estimate on a ResourceOperator or Resources object."""
    gs = set(gate_set) if gate_set is not None else None
    return _qre().estimate(obj, gate_set=gs, **kw)


# --------------------------------------------------------------------------------------
# Observed outputs
# --------------------------------------------------------------------------------------
def _plain(x):
    """Python scalar for JSON; integral numpy values become int, floats stay floats."""
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
    item = getattr(x, "item", None)
    if callable(item):
        try:
            x = item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(x, (int, float)):
        return x
    return repr(x)


def gates(res) -> Dict[str, Any]:
    """Gate counts by name, zero entries dropped."""
    return {str(k): _plain(v) for k, v in sorted(res.gate_counts.items()) if v != 0}


def wires(res) -> Dict[str, Any]:
    return {"algo": _plain(res.algo_wires), "zeroed": _plain(res.zeroed_wires), "any": _plain(res.any_state_wires)}


def snap(res) -> Dict[str, Any]:
    return {"gates": gates(res), **wires(res)}


def g_add(*ds: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in sorted(out.items()) if v != 0}


def g_scale(d: Dict[str, Any], k: int) -> Dict[str, Any]:
    return {n: v * k for n, v in sorted(d.items()) if v * k != 0}


def _total(d: Dict[str, Any]):
    return sum(d.values())


# --------------------------------------------------------------------------------------
# Random inputs
# --------------------------------------------------------------------------------------
def _prec(rng):
    return rng.choice(PRECISIONS) if rng.random() < 0.4 else None


def _leaf_plain(name):
    return lambda rng: {}


_ROT_LEAVES = ("RX", "RY", "RZ", "PhaseShift", "Rot", "CRX", "CRY", "CRZ", "CRot", "ControlledPhaseShift",
               "SingleExcitation")
_PLAIN_LEAVES = ("X", "Y", "Z", "Hadamard", "S", "T", "SWAP", "CNOT", "CZ", "CY", "CH", "CCZ", "CSWAP",
                 "Identity", "GlobalPhase", "TemporaryAND", "SingleQubitComparator", "TwoQubitComparator")


def _mcx(rng):
    n = rng.randint(0, 7)
    return {"num_ctrl_wires": n, "num_zero_ctrl": rng.randint(0, n) if n else 0}


def _pcphase(rng):
    n = rng.randint(1, 4)
    return {"num_wires": n, "dim": rng.randint(0, 2 ** n)}


LEAVES = {
    **{n: _leaf_plain(n) for n in _PLAIN_LEAVES},
    **{n: (lambda rng: {"precision": _prec(rng)}) for n in _ROT_LEAVES},
    "Toffoli": lambda rng: {"elbow": rng.choice([None, None, "left", "right"])},
    "MultiRZ": lambda rng: {"num_wires": rng.randint(1, 6), "precision": _prec(rng)},
    "PauliRot": lambda rng: {"pauli_string": "".join(rng.choice("IXYZ") for _ in range(rng.randint(1, 5))),
                             "precision": _prec(rng)},
    "QFT": lambda rng: {"num_wires": rng.randint(1, 8)},
    "AQFT": lambda rng: {"order": rng.randint(1, 4), "num_wires": rng.randint(2, 8)},
    "SemiAdder": lambda rng: {"max_register_size": rng.randint(1, 10)},
    "PhaseGradient": lambda rng: {"num_wires": rng.randint(1, 8)},
    "OutMultiplier": lambda rng: {"a_num_wires": rng.randint(1, 5), "b_num_wires": rng.randint(1, 5)},
    "OutOfPlaceSquare": lambda rng: {"register_size": rng.randint(1, 8)},
    "BasisRotation": lambda rng: {"dim": rng.randint(1, 6)},
    "MultiControlledX": _mcx,
    "PCPhase": _pcphase,
    "QROM": lambda rng: {"num_bitstrings": rng.randint(1, 16), "size_bitstring": rng.randint(1, 6),
                         "restored": rng.random() < 0.5, "select_swap_depth": rng.choice([None, None, 1, 2, 4])},
    "QROMStatePreparation": lambda rng: {"num_state_qubits": rng.randint(1, 4),
                                         "positive_and_real": rng.random() < 0.5, "precision": _prec(rng)},
    "MPSPrep": lambda rng: {"num_mps_matrices": rng.randint(1, 5), "max_bond_dim": rng.randint(1, 8),
                            "precision": _prec(rng)},
    "AliasSampling": lambda rng: {"num_coeffs": rng.randint(1, 10), "precision": _prec(rng)},
    "UniformStatePrep": lambda rng: {"num_states": rng.randint(1, 20)},
    "IntegerComparator": lambda rng: {"value": rng.randint(0, 20), "register_size": rng.randint(1, 5),
                                      "geq": rng.random() < 0.5},
    "RegisterComparator": lambda rng: {"first_register": rng.randint(1, 6), "second_register": rng.randint(1, 6),
                                       "geq": rng.random() < 0.5},
    "QubitUnitary": lambda rng: {"num_wires": rng.randint(1, 4), "precision": _prec(rng)},
    "SelectPauliRot": lambda rng: {"rot_axis": rng.choice("XYZ"), "num_ctrl_wires": rng.randint(1, 5),
                                   "precision": _prec(rng)},
    "Reflection": lambda rng: {"num_wires": rng.randint(1, 6)},
    "BasisState": lambda rng: {"num_wires": rng.randint(1, 6)},
}
LEAF_NAMES = tuple(sorted(LEAVES))
SMALL_LEAVES = ("X", "Y", "Z", "Hadamard", "S", "T", "SWAP", "CNOT", "CZ", "RX", "RY", "RZ", "PhaseShift",
                "Toffoli", "QFT", "MultiRZ", "SemiAdder", "CRZ", "MultiControlledX")


def gen_leaf(rng: random.Random, names=LEAF_NAMES) -> dict:
    name = rng.choice(names)
    kw = LEAVES[name](rng)
    return {"op": name, "kw": kw} if kw else {"op": name}


def _gen_ham_op(rng: random.Random) -> dict:
    kind = rng.choice(("TrotterPauli", "SelectPauli", "TrotterCDF", "TrotterTHC", "QubitizeTHC", "SelectTHC",
                       "PrepTHC"))
    if kind in ("TrotterPauli", "SelectPauli"):
        nq = rng.randint(1, 4)
        terms: Dict[str, int] = {}
        for _ in range(rng.randint(1, 4)):
            w = "".join(rng.choice("XYZ") for _ in range(rng.randint(1, nq)))
            terms[w] = terms.get(w, 0) + rng.randint(1, 4)
        ham = {"type": "pauli", "num_qubits": nq, "terms": terms}
    elif kind == "TrotterCDF":
        ham = {"type": "cdf", "num_orbitals": rng.randint(2, 5), "num_fragments": rng.randint(1, 4)}
    else:
        ham = {"type": "thc", "num_orbitals": rng.randint(2, 5), "tensor_rank": rng.randint(2, 8)}
    spec = {"op": kind, "ham": ham}
    if kind.startswith("Trotter"):
        spec.update(num_steps=rng.randint(1, 3), order=rng.choice((1, 2, 4)))
    return spec


def gen_spec(rng: random.Random, depth: int = 2, hams: bool = True) -> dict:
    """Random operator spec: a leaf, a Hamiltonian-based template or (while depth > 0) a composite."""
    r = rng.random()
    if depth <= 0 or r < 0.45:
        return gen_leaf(rng)
    if r < 0.52:
        return _gen_ham_op(rng) if hams else gen_leaf(rng)
    kind = rng.choice(("Adjoint", "Controlled", "Pow", "Prod", "ChangeOpBasis", "Select", "QPE",
                       "ControlledSequence", "IterativeQPE", "TrotterProduct", "Qubitization"))
    sub = lambda: gen_spec(rng, depth - 1, hams)  # noqa: E731
    if kind == "Adjoint":
        return {"op": "Adjoint", "base": sub()}
    if kind == "Controlled":
        c = rng.randint(1, 4)
        return {"op": "Controlled", "base": sub(), "c": c, "z": rng.randint(0, c)}
    if kind == "Pow":
        return {"op": "Pow", "base": sub(), "z": rng.randint(0, 5)}
    if kind == "Prod":
        return {"op": "Prod", "factors": [[sub(), rng.randint(1, 3)] for _ in range(rng.randint(1, 3))]}
    if kind == "ChangeOpBasis":
        return {"op": "ChangeOpBasis", "compute": sub(), "target": sub(),
                "uncompute": sub() if rng.random() < 0.4 else None}
    if kind == "Select":
        return {"op": "Select", "ops": [sub() for _ in range(rng.randint(1, 5))]}
    if kind in ("QPE", "ControlledSequence", "IterativeQPE"):
        return {"op": kind, "base": sub(), "n": rng.randint(1, 5)}
    if kind == "TrotterProduct":
        return {"op": "TrotterProduct", "ops": [sub() for _ in range(rng.randint(1, 3))],
                "num_steps": rng.randint(1, 3), "order": rng.choice((1, 2, 4))}
    return {"op": "Qubitization",
            "prep": gen_leaf(rng, ("UniformStatePrep", "AliasSampling", "QROMStatePreparation", "MPSPrep")),
            "select": {"op": "Select", "ops": [gen_leaf(rng, SMALL_LEAVES) for _ in range(rng.randint(1, 4))]}}


def gen_workflow(rng: random.Random, lo: int = 1, hi: int = 4, depth: int = 2) -> List[dict]:
    return [gen_spec(rng, depth) for _ in range(rng.randint(lo, hi))]


# Extra gate-set names. Identity and GlobalPhase are left out on purpose: they cost nothing, and with
# them in the gate set "no gates" and "one Identity" would be different outputs for the same cost.
_EXTRA_NAMES = ("RX", "RY", "RZ", "PhaseShift", "SWAP", "CZ", "CY", "CH", "CCZ", "CSWAP", "TemporaryAND",
                "MultiRZ", "ControlledPhaseShift", "CRZ")


def gen_gate_set(rng: random.Random) -> Optional[List[str]]:
    """None (default), or the fundamental gates plus random other names (sorted list)."""
    r = rng.random()
    if r < 0.4:
        return None
    gs = set(FUNDAMENTAL)
    gs.update(n for n in ("Toffoli", "X", "Y", "Z", "S") if rng.random() < 0.6)
    if r > 0.7:
        gs.update(rng.sample(_EXTRA_NAMES, rng.randint(1, 4)))
    return sorted(gs)


def _eff(gate_set) -> List[str]:
    return sorted(DEFAULT_GATE_SET) if gate_set is None else list(gate_set)


def _cmp(inp, observed, expected, **extra):
    if observed == expected:
        return ok(inp, observed=observed, **extra)
    return violation(inp, observed=observed, expected=expected, **extra)


# ======================================================================================
# L1  logical counting
# ======================================================================================
@mr("PNL-L1-01", TOOL, "L1", "Sequential composition adds gate counts", NECESSARY,
    "estimate.py:326-330 (every queued operator is expanded independently into one shared counter); "
    "Resources.add_series docstring resources_base.py:107-117 ('Gates: The gates from each circuit are added "
    "together')")
@_traced
def l1_01(rng):
    f, g, gs = gen_workflow(rng), gen_workflow(rng), gen_gate_set(rng)
    inp = _set({"f": f, "g": g, "gate_set": gs})
    rf, rg, rfg = est(f, gs), est(g, gs), est(f + g, gs)
    series = rf.add_series(rg)
    exp = g_add(gates(rf), gates(rg))
    if gates(rfg) != exp:
        return violation(inp, observed=gates(rfg), expected=exp, check="estimate(f;g) vs sum of parts")
    if gates(series) != exp:
        return violation(inp, observed=gates(series), expected=exp, check="add_series vs sum of parts")
    return ok(inp, observed=exp)


@mr("PNL-L1-02", TOOL, "L1", "Wire counts of f;g equal Resources.add_series of the parts", OBSERVATION,
    "Not guaranteed: add_series (resources_base.py:110-116) combines zeroed wires by max and any-state wires by "
    "sum, while estimate() threads one WireResourceManager through the whole queue (estimate.py:309-330), whose "
    "result depends on the order of allocations; no document equates the two")
@_traced
def l1_02(rng):
    f, g = gen_workflow(rng), gen_workflow(rng)
    inp = _set({"f": f, "g": g})
    rf, rg, rfg = est(f), est(g), est(f + g)
    return _cmp(inp, wires(rfg), wires(rf.add_series(rg)))


@mr("PNL-L1-03", TOOL, "L1", "Reordering the operators of a workflow leaves gate counts unchanged", NECESSARY,
    "estimate.py:326-330: gate counts are accumulated per queued operator into a commutative counter, and the "
    "expansion of one operator (estimate.py:454-496) takes no state from earlier operators except the wire "
    "manager, which is not used for gate counts")
@_traced
def l1_03(rng):
    specs, gs = gen_workflow(rng, 2, 5), gen_gate_set(rng)
    perm = list(range(len(specs)))
    rng.shuffle(perm)
    inp = _set({"specs": specs, "perm": perm, "gate_set": gs})
    a = est(specs, gs)
    b = est([specs[i] for i in perm], gs)
    return _cmp(inp, gates(b), gates(a))


@mr("PNL-L1-04", TOOL, "L1", "k repetitions of a workflow cost k times its gates (function, multiply_series, k*op)",
    NECESSARY,
    "Additivity of PNL-L1-01 applied k times; Resources.multiply_series docstring and example "
    "resources_base.py:231-258 (gate counts scaled by the factor); ResourceOperator.__mul__ "
    "resource_operator.py:390-395 and estimate.py:355-362 (count used as scalar)")
@_traced
def l1_04(rng):
    specs, k, gs = gen_workflow(rng, 1, 3), rng.randint(2, 6), gen_gate_set(rng)
    inp = _set({"specs": specs, "k": k, "gate_set": gs})
    one = est(specs, gs)
    exp = g_scale(gates(one), k)
    rep = est(specs * k, gs)
    if gates(rep) != exp:
        return violation(inp, observed=gates(rep), expected=exp, check="k copies in the function")
    ms = one.multiply_series(k)
    if gates(ms) != exp:
        return violation(inp, observed=gates(ms), expected=exp, check="multiply_series")
    op = build(specs[0])
    via_mul = est_obj(k * op, gs)
    exp1 = g_scale(gates(est([specs[0]], gs)), k)
    if gates(via_mul) != exp1:
        return violation(inp, observed=gates(via_mul), expected=exp1, check="estimate(k * op)")
    return ok(inp, observed=exp)


def _fill(cmpr):
    """Compressed operator with unspecified (None) precision parameters replaced by the defaults of a
    fresh ResourceConfig, as documented for ``precision=None`` (e.g. RX docstring)."""
    qre = _qre()
    defaults = qre.ResourceConfig().resource_op_precisions.get(cmpr.op_type, {})
    upd = {k: v for k, v in defaults.items() if v is not None and k in cmpr.params and cmpr.params[k] is None}
    if not upd:
        return cmpr
    return cmpr.op_type.resource_rep(**{**cmpr.params, **upd})


def one_level(cmpr) -> list:
    """One decomposition level of a compressed operator through the public classmethods."""
    qre = _qre()
    if cmpr.op_type in (qre.Adjoint, qre.Controlled, qre.Pow):
        params = dict(cmpr.params)
        base = _fill(params["base_cmpr_op"])
        # the symbolic resource_decomp methods update the base parameters in place; hand them a copy
        params["base_cmpr_op"] = qre.CompressedResourceOp(base.op_type, base.num_wires, dict(base.params), base.name)
        return cmpr.op_type.resource_decomp(**params)
    filled = _fill(cmpr)
    return cmpr.op_type.resource_decomp(**dict(filled.params))


@mr("PNL-L1-05", TOOL, "L1", "Estimating an operator equals estimating the parts of its resource_decomp", NECESSARY,
    "ResourceOperator.resource_decomp docstring resource_operator.py:280-283 ('a list of actions that define the "
    "resources of the operator'); estimate.py:484-496 (operator not in the gate set is replaced by its "
    "decomposition, each GateCount weighted by its count); symbolic operators: Adjoint/Controlled/Pow "
    "resource_decomp docstrings symbolic.py:131, 326, 517")
@_traced
def l1_05(rng):
    qre = _qre()
    spec, gs = gen_spec(rng, 2), gen_gate_set(rng)
    inp = _set({"spec": spec, "gate_set": gs})
    op = build(spec)
    cmpr = op.resource_rep_from_op()
    if cmpr.name in _eff(gs):
        raise Skip("operator is itself in the gate set", inp)
    whole = gates(est_obj(op, gs))
    parts = []
    exp: Dict[str, Any] = {}
    for action in one_level(cmpr):
        if isinstance(action, qre.GateCount):
            r = est_obj(qre.Resources(zeroed_wires=0, algo_wires=action.gate.num_wires,
                                      gate_types={action.gate: action.count}), gs)
            parts.append([action.gate.name, _plain(action.count)])
            exp = g_add(exp, gates(r))
    return _cmp(inp, whole, exp, parts=parts[:40])


@mr("PNL-L1-06", TOOL, "L1", "Adjoint(Adjoint(op)) has the resources of op", NECESSARY,
    "Adjoint.adjoint_resource_decomp docstring symbolic.py:165-185 ('The adjoint of an adjointed operation is "
    "just the original operation. The resources are given as one instance of the base operation.')")
@_traced
def l1_06(rng):
    spec, gs = gen_spec(rng, 2), gen_gate_set(rng)
    inp = _set({"spec": spec, "gate_set": gs})
    a = snap(est([spec], gs))
    b = snap(est([{"op": "Adjoint", "base": {"op": "Adjoint", "base": spec}}], gs))
    return _cmp(inp, b, a)


@mr("PNL-L1-07", TOOL, "L1", "Nested Controlled equals one Controlled on all control wires", NECESSARY,
    "Controlled.controlled_resource_decomp docstring symbolic.py:370-410 ('combining the control qubits, "
    "control-values and work qubits into a single instance of Controlled gate, controlled on the whole set of "
    "control-qubits')")
@_traced
def l1_07(rng):
    spec, gs = gen_spec(rng, 1), gen_gate_set(rng)
    c1, c2 = rng.randint(1, 3), rng.randint(1, 3)
    z1, z2 = rng.randint(0, c1), rng.randint(0, c2)
    inp = _set({"spec": spec, "c1": c1, "z1": z1, "c2": c2, "z2": z2, "gate_set": gs})
    nested = {"op": "Controlled", "base": {"op": "Controlled", "base": spec, "c": c1, "z": z1}, "c": c2, "z": z2}
    flat = {"op": "Controlled", "base": spec, "c": c1 + c2, "z": z1 + z2}
    return _cmp(inp, snap(est([nested], gs)), snap(est([flat], gs)))


@mr("PNL-L1-08", TOOL, "L1", "Pow(Pow(op, a), b) has the resources of Pow(op, a*b)", NECESSARY,
    "(U^a)^b = U^(ab); Pow.pow_resource_decomp symbolic.py:554-576 returns Pow(base, pow_z * z). Its docstring "
    "says the exponents are *added*; see docs/mr_spec_pennylane.md, documentation remark D1")
@_traced
def l1_08(rng):
    spec, gs = gen_spec(rng, 1), gen_gate_set(rng)
    a, b = rng.randint(0, 4), rng.randint(0, 4)
    inp = _set({"spec": spec, "a": a, "b": b, "gate_set": gs})
    nested = {"op": "Pow", "base": {"op": "Pow", "base": spec, "z": a}, "z": b}
    flat = {"op": "Pow", "base": spec, "z": a * b}
    return _cmp(inp, snap(est([nested], gs)), snap(est([flat], gs)))


@mr("PNL-L1-09", TOOL, "L1", "Pow(op, 0) requires no gates", NECESSARY,
    "Pow class and Pow.resource_decomp docstrings symbolic.py:432-436, 529-534 ('If the power z = 0, this "
    "corresponds to the identity gate which requires no resources'); default rule "
    "resource_operator.py:365-376 ('For a power of zero, the identity operator is returned')")
@_traced
def l1_09(rng):
    spec, gs = gen_spec(rng, 1), gen_gate_set(rng)
    inp = _set({"spec": spec, "gate_set": gs})
    g = gates(est([{"op": "Pow", "base": spec, "z": 0}], gs))
    return _cmp(inp, g, {})


@mr("PNL-L1-10", TOOL, "L1", "Pow(op, k) needs at most the gates of k copies of op", OBSERVATION,
    "Not guaranteed: operators may define their own pow_resource_decomp (symbolic.py:517-552), and no document "
    "bounds its cost by the cost of explicit repetition")
@_traced
def l1_10(rng):
    spec, k = gen_spec(rng, 1), rng.randint(1, 5)
    inp = _set({"spec": spec, "k": k})
    p = gates(est([{"op": "Pow", "base": spec, "z": k}]))
    one = gates(est([spec]))
    if _total(p) <= k * _total(one):
        return ok(inp, pow_total=_total(p), copies_total=k * _total(one))
    return violation(inp, pow=p, one_copy=one, k=k)


@mr("PNL-L1-11", TOOL, "L1", "Prod / ChangeOpBasis cost the sum of their factors", NECESSARY,
    "Prod.resource_decomp docstring symbolic.py:727-745 ('the counts for each operation in the product'); "
    "ChangeOpBasis.resource_decomp docstring symbolic.py:927-950 ('the sum of the costs of each'); class docstring "
    "symbolic.py:753-760 ('If no uncompute_op is provided then the adjoint of the compute_op is used')")
@_traced
def l1_11(rng):
    gs = gen_gate_set(rng)
    if rng.random() < 0.5:
        factors = [[gen_spec(rng, 1), rng.randint(1, 4)] for _ in range(rng.randint(1, 4))]
        inp = _set({"kind": "Prod", "factors": factors, "gate_set": gs})
        whole = gates(est([{"op": "Prod", "factors": factors}], gs))
        exp = g_add(*[g_scale(gates(est([s], gs)), k) for s, k in factors])
    else:
        c, t = gen_spec(rng, 1), gen_spec(rng, 1)
        u = gen_spec(rng, 1) if rng.random() < 0.5 else None
        inp = _set({"kind": "ChangeOpBasis", "compute": c, "target": t, "uncompute": u, "gate_set": gs})
        whole = gates(est([{"op": "ChangeOpBasis", "compute": c, "target": t, "uncompute": u}], gs))
        third = u if u is not None else {"op": "Adjoint", "base": c}
        exp = g_add(gates(est([c], gs)), gates(est([t], gs)), gates(est([third], gs)))
    return _cmp(inp, whole, exp)


# Operators whose adjoint_resource_decomp docstring states that the adjoint has the resources of the
# operator itself (file:line of each docstring in docs/mr_spec_pennylane.md, table T1).
SELF_ADJOINT = ("X", "Y", "Z", "Hadamard", "SWAP", "CNOT", "CZ", "CY", "CH", "CCZ", "CSWAP", "Toffoli",
                "MultiControlledX", "Identity", "GlobalPhase", "RX", "RY", "RZ", "Rot", "PhaseShift", "MultiRZ",
                "PauliRot", "CRX", "CRY", "CRZ", "CRot", "ControlledPhaseShift", "Reflection")


def _doc_leaf(rng, names) -> dict:
    """Leaf from ``names``; Toffoli only without elbow (the documented rules are about the plain gate)."""
    spec = gen_leaf(rng, names)
    if spec["op"] == "Toffoli":
        spec = {"op": "Toffoli"}
    return spec


@mr("PNL-L1-12", TOOL, "L1", "Adjoint of a documented self-adjoint operator has the operator's resources", NECESSARY,
    "adjoint_resource_decomp docstrings of the 28 operators in SELF_ADJOINT ('This operation is self-adjoint, so "
    "the resources of the adjoint operation results are same as the original operation' / rotations: 'the "
    "resources of the adjoint operation result in the original operation'); locations in mr_spec_pennylane.md T1")
@_traced
def l1_12(rng):
    spec, gs = _doc_leaf(rng, SELF_ADJOINT), gen_gate_set(rng)
    inp = _set({"spec": spec, "gate_set": gs})
    return _cmp(inp, snap(est([{"op": "Adjoint", "base": spec}], gs)), snap(est([spec], gs)))


SELF_INVERSE = ("X", "Y", "Z", "Hadamard", "SWAP", "CNOT", "CZ", "CY", "CH", "CCZ", "CSWAP", "Toffoli",
                "MultiControlledX")
ONE_ROTATION = ("RX", "RY", "RZ", "Rot", "PhaseShift", "GlobalPhase", "MultiRZ", "PauliRot", "CRX", "CRY", "CRZ",
                "CRot", "ControlledPhaseShift", "Identity")


@mr("PNL-L1-13", TOOL, "L1", "Documented power rules (self-inverse gates, rotations, S, T)", NECESSARY,
    "pow_resource_decomp docstrings: self-inverse gates ('raised to even powers produces identity and raised to "
    "odd powers it produces itself'), rotations ('The resources simplify to just one total single qubit "
    "rotation'), S non_parametric_ops.py:325-345 (z mod 4 -> identity, S, Z, Z+S), T non_parametric_ops.py:686-705 "
    "(T^z equivalent to T^(z mod 8)); locations in mr_spec_pennylane.md T2")
@_traced
def l1_13(rng):
    gs = gen_gate_set(rng)
    family = rng.choice(("self_inverse", "rotation", "S", "T"))
    if family == "self_inverse":
        spec, z = _doc_leaf(rng, SELF_INVERSE), rng.randint(0, 9)
        expected = [spec] if z % 2 else []
    elif family == "rotation":
        spec, z = gen_leaf(rng, ONE_ROTATION), rng.randint(1, 9)      # z = 0 is the subject of PNL-L1-09
        expected = [spec]
    elif family == "S":
        spec, z = {"op": "S"}, rng.randint(0, 11)
        expected = [[], [{"op": "S"}], [{"op": "Z"}], [{"op": "Z"}, {"op": "S"}]][z % 4]
    else:
        spec, z = {"op": "T"}, rng.randint(0, 20)
        expected = [{"op": "Pow", "base": {"op": "T"}, "z": z % 8}]
    inp = _set({"family": family, "spec": spec, "z": z, "expected": expected, "gate_set": gs})
    got = gates(est([{"op": "Pow", "base": spec, "z": z}], gs))
    exp = gates(est(expected, gs)) if expected else {}
    return _cmp(inp, got, exp)


def _ctrl_case(rng) -> Tuple[dict, int, int, List[dict]]:
    """(base spec, num_ctrl_wires, num_zero_ctrl, documented equivalent workflow)."""
    X2 = lambda z: [{"op": "X"}] * (2 * z)  # noqa: E731
    mcx = lambda n, z: [{"op": "MultiControlledX", "kw": {"num_ctrl_wires": n, "num_zero_ctrl": z}}]  # noqa: E731
    fam = rng.choice(("X", "X", "Y", "Z", "Hadamard", "SWAP", "CNOT", "Toffoli", "MultiControlledX", "Identity"))
    if fam == "X":
        n = rng.randint(1, 6)
        z = rng.randint(0, n)
        if n == 1:
            return {"op": "X"}, n, z, [{"op": "CNOT"}] + X2(z)
        if n == 2:
            return {"op": "X"}, n, z, [{"op": "Toffoli"}] + X2(z)
        return {"op": "X"}, n, z, mcx(n, z)
    if fam == "Z":
        n = rng.randint(1, 2)
        z = rng.randint(0, n)
        return {"op": "Z"}, n, z, [{"op": "CZ" if n == 1 else "CCZ"}] + X2(z)
    if fam in ("Y", "Hadamard", "SWAP"):
        z = rng.randint(0, 1)
        named = {"Y": "CY", "Hadamard": "CH", "SWAP": "CSWAP"}[fam]
        return {"op": fam}, 1, z, [{"op": named}] + X2(z)
    if fam == "CNOT":
        n = rng.randint(1, 5)
        z = rng.randint(0, n)
        return {"op": "CNOT"}, n, z, mcx(n + 1, z)
    if fam == "Toffoli":
        n = rng.randint(1, 5)
        z = rng.randint(0, n)
        return {"op": "Toffoli"}, n, z, mcx(n + 2, z)
    if fam == "MultiControlledX":
        m, n = rng.randint(1, 4), rng.randint(1, 4)
        y, z = rng.randint(0, m), rng.randint(0, n)
        return mcx(m, y)[0], n, z, mcx(m + n, y + z)
    n = rng.randint(1, 5)
    return {"op": "Identity"}, n, rng.randint(0, n), [{"op": "Identity"}]


@mr("PNL-L1-14", TOOL, "L1", "Controlled(op) equals the documented named controlled gate", NECESSARY,
    "controlled_resource_decomp docstrings: X non_parametric_ops.py:829-850 (CNOT / Toffoli / MultiControlledX, "
    "two X per zero-controlled qubit), Y :1005, Z :1163 (CZ / CCZ), Hadamard :101 (CH), SWAP :488 (CSWAP), "
    "CNOT controlled_ops.py:887 and Toffoli :1297 ('one general MultiControlledX gate'), MultiControlledX :1522 "
    "(controls merged), Identity identity.py:105 (same as uncontrolled)")
@_traced
def l1_14(rng):
    base, n, z, equiv = _ctrl_case(rng)
    gs = gen_gate_set(rng)
    inp = _set({"base": base, "c": n, "z": z, "equivalent": equiv, "gate_set": gs})
    got = gates(est([{"op": "Controlled", "base": base, "c": n, "z": z}], gs))
    return _cmp(inp, got, gates(est(equiv, gs)))


def rotation_t_count(precision: float) -> int:
    """T count of one single-qubit rotation, RX docstring parametric_ops_single_qubit.py:229-235."""
    return round(1.149 * math.log2(1 / precision) + 9.2)


def _closed_form(rng) -> Tuple[dict, List[str], Dict[str, int], str]:
    """(spec, gate set, expected counts, source of the formula)."""
    fam = rng.choice(("QFT", "OutOfPlaceSquare", "BasisRotation", "MultiRZ", "SelectPauliRot", "CRX", "CCZ", "SWAP",
                      "S", "rotation", "rotation"))
    if fam == "QFT":
        n = rng.randint(1, 12)
        return ({"op": "QFT", "kw": {"num_wires": n}}, ["Hadamard", "SWAP", "ControlledPhaseShift"],
                {"Hadamard": n, "SWAP": n // 2, "ControlledPhaseShift": n * (n - 1) // 2},
                "QFT docstring subroutines.py:1540-1575 (Nielsen & Chuang ch. 5; example n=3: 3 H, 1 SWAP, 3 CPS)")
    if fam == "OutOfPlaceSquare":
        n = rng.randint(1, 12)
        return ({"op": "OutOfPlaceSquare", "kw": {"register_size": n}}, list(DEFAULT_GATE_SET),
                {"Toffoli": (n - 1) ** 2, "CNOT": n},
                "OutOfPlaceSquare.resource_decomp docstring subroutines.py:99-110 ((n-1)^2 Toffoli, n CNOT)")
    if fam == "BasisRotation":
        n = rng.randint(1, 10)
        return ({"op": "BasisRotation", "kw": {"dim": n}}, ["SingleExcitation", "PhaseShift"],
                {"SingleExcitation": n * (n - 1) // 2, "PhaseShift": n * (n + 1) // 2},
                "BasisRotation.resource_decomp docstring subroutines.py:1930-1940 (N(N-1)/2 SingleExcitation, "
                "N(1+(N-1)/2) PhaseShift)")
    if fam == "MultiRZ":
        n = rng.randint(1, 12)
        return ({"op": "MultiRZ", "kw": {"num_wires": n}}, ["RZ", "CNOT"], {"RZ": 1, "CNOT": 2 * (n - 1)},
                "MultiRZ.resource_decomp docstring parametric_ops_multi_qubit.py:96-105 (one RZ, 2(n-1) CNOT)")
    if fam == "SelectPauliRot":
        n, axis = rng.randint(1, 8), rng.choice("XYZ")
        return ({"op": "SelectPauliRot", "kw": {"rot_axis": axis, "num_ctrl_wires": n}},
                ["RX", "RY", "RZ", "CNOT"], {"R" + axis: 2 ** n, "CNOT": 2 ** n},
                "SelectPauliRot.resource_decomp docstring subroutines.py:3235-3245 (2^n CNOT, 2^n rotations of the "
                "given axis)")
    if fam == "CRX":
        return ({"op": "CRX"}, ["CNOT", "Hadamard", "RZ"], {"CNOT": 2, "Hadamard": 2, "RZ": 2},
                "CRX.resource_decomp docstring controlled_ops.py:1646-1660 (two CNOT, two Hadamard, two RZ)")
    if fam == "CCZ":
        return ({"op": "CCZ"}, list(DEFAULT_GATE_SET), {"Toffoli": 1, "Hadamard": 2},
                "CCZ.resource_decomp docstring controlled_ops.py:709-720 (Toffoli conjugated by two Hadamard)")
    if fam == "SWAP":
        return ({"op": "SWAP"}, list(DEFAULT_GATE_SET), {"CNOT": 3},
                "SWAP.resource_decomp docstring non_parametric_ops.py:432-465 (three CNOT)")
    if fam == "S":
        return ({"op": "S"}, ["T", "Hadamard", "CNOT"], {"T": 2},
                "S.resource_decomp docstring non_parametric_ops.py:219-225 (two T)")
    p = rng.choice(PRECISIONS + (0.5, 0.1, 3e-4, 1e-10, 1e-15))
    return ({"op": rng.choice(("RX", "RY", "RZ")), "kw": {"precision": p}}, list(DEFAULT_GATE_SET),
            {"T": rotation_t_count(p)},
            "RX/RY/RZ docstrings parametric_ops_single_qubit.py:221-245 (T count round(1.149*log2(1/eps)+9.2)), "
            "implemented in _rotation_resources :30-51")


@mr("PNL-L1-15", TOOL, "L1", "Gate counts equal the closed forms stated in the operator docstrings", NECESSARY,
    "Per-operator 'Resources:' docstrings that state exact counts: QFT, OutOfPlaceSquare, BasisRotation, MultiRZ, "
    "SelectPauliRot, CRX, CCZ, SWAP, S and the rotation T-count formula; each case stores the docstring it used")
@_traced
def l1_15(rng):
    spec, gs, exp, source = _closed_form(rng)
    inp = _set({"spec": spec, "gate_set": sorted(gs), "source": source})
    exp = {k: v for k, v in sorted(exp.items()) if v != 0}
    return _cmp(inp, gates(est([spec], gs)), exp)


@mr("PNL-L1-16", TOOL, "L1", "A tighter single-qubit rotation precision never lowers the T count", OBSERVATION,
    "Holds for a single rotation by the documented formula (round(1.149*log2(1/eps)+9.2) is non-increasing in "
    "eps); not guaranteed for templates, whose precision-dependent register sizes are rounded independently")
@_traced
def l1_16(rng):
    qre = _qre()
    specs = gen_workflow(rng, 1, 3)
    loose, tight = sorted(rng.sample(PRECISIONS, 2), reverse=True)
    inp = _set({"specs": specs, "loose": loose, "tight": tight})
    out = []
    for p in (loose, tight):
        cfg = qre.ResourceConfig()
        cfg.set_single_qubit_rot_precision(p)
        out.append(gates(est(specs, config=cfg)).get("T", 0))
    if out[1] >= out[0]:
        return ok(inp, t_loose=out[0], t_tight=out[1])
    return violation(inp, t_loose=out[0], t_tight=out[1])


_SIZED = {
    "QFT": ("num_wires",), "AQFT": ("order", "num_wires"), "SemiAdder": ("max_register_size",),
    "PhaseGradient": ("num_wires",), "OutMultiplier": ("a_num_wires", "b_num_wires"),
    "OutOfPlaceSquare": ("register_size",), "BasisRotation": ("dim",), "MultiRZ": ("num_wires",),
    "QROM": ("num_bitstrings", "size_bitstring"), "QROMStatePreparation": ("num_state_qubits",),
    "MPSPrep": ("num_mps_matrices", "max_bond_dim"), "AliasSampling": ("num_coeffs",),
    "UniformStatePrep": ("num_states",), "IntegerComparator": ("value", "register_size"),
    "RegisterComparator": ("first_register", "second_register"), "QubitUnitary": ("num_wires",),
    "SelectPauliRot": ("num_ctrl_wires",), "Reflection": ("num_wires",), "BasisState": ("num_wires",),
    "BasisEmbedding": ("num_wires",), "MultiControlledX": ("num_ctrl_wires",), "PCPhase": ("num_wires", "dim"),
}


def _bad_counts(res) -> List[str]:
    """Violations of 'counts are non-negative integers' on a Resources object (raw values, no coercion)."""
    bad = []
    for cmpr, c in res.gate_types.items():
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            bad.append(f"gate {cmpr.name}: {c!r} ({type(c).__name__})")
    for label, v in (("algo_wires", res.algo_wires), ("zeroed_wires", res.zeroed_wires),
                     ("any_state_wires", res.any_state_wires)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            bad.append(f"{label}: {v!r} ({type(v).__name__})")
    return bad


@mr("PNL-L1-17", TOOL, "L1", "Boundary sizes (0, 1, 2): estimate returns non-negative integer counts", OBSERVATION,
    "Robustness probe: the constructors do not document the admissible range of their size parameters, so "
    "nothing guarantees that sizes 0-2 are supported; a ValueError of the constructor counts as 'rejected'")
@_traced
def l1_17(rng):
    qre = _qre()
    name = rng.choice(sorted(_SIZED))
    kw = {k: rng.choice((0, 1, 1, 2, 2, 3)) for k in _SIZED[name]}
    if name == "SelectPauliRot":
        kw["rot_axis"] = rng.choice("XYZ")
    if name == "PCPhase":
        kw["dim"] = min(kw["dim"], 2 ** kw["num_wires"])      # dim is a dimension of the 2^n space
    spec = {"op": name, "kw": kw}
    inp = _set({"spec": spec})
    try:
        op = getattr(qre, name)(**kw)
    except ValueError as e:
        raise Skip(f"constructor rejects the size: {str(e)[:120]}", inp)
    res = est_obj(op)
    bad = _bad_counts(res)
    if bad:
        return violation(inp, problems=bad[:10], observed=snap(res))
    return ok(inp, observed=snap(res))


# ======================================================================================
# L3  interface
# ======================================================================================
@mr("PNL-L3-01", TOOL, "L3", "estimate is deterministic", NECESSARY,
    "estimate() is documented as a function of its arguments (estimate.py:42-66); the pipeline contains no "
    "randomness and must not keep state between calls")
@_traced
def l3_01(rng):
    specs, gs = gen_workflow(rng), gen_gate_set(rng)
    inp = _set({"specs": specs, "gate_set": gs})
    wf = workflow(specs)
    g = set(gs) if gs is not None else None
    r1 = _qre().estimate(wf, gate_set=g)()
    r2 = _qre().estimate(wf, gate_set=g)()
    r3 = est(specs, gs)
    a, b, c = snap(r1), snap(r2), snap(r3)
    if not (a == b == c) or not (r1 == r2):
        return violation(inp, first=a, second=b, rebuilt=c, resources_eq=bool(r1 == r2))
    return ok(inp, observed=a)


@mr("PNL-L3-02", TOOL, "L3", "gate_set=None equals the documented default gate set given explicitly", NECESSARY,
    "estimate docstring estimate.py:55-57 ('If not provided, the default gate set will be used, i.e., "
    "{'Toffoli', 'T', 'CNOT', 'X', 'Y', 'Z', 'S', 'Hadamard'}')")
@_traced
def l3_02(rng):
    specs = gen_workflow(rng)
    inp = _set({"specs": specs, "gate_set": sorted(DEFAULT_GATE_SET)})
    return _cmp(inp, snap(est(specs, list(DEFAULT_GATE_SET))), snap(est(specs, None)))


@mr("PNL-L3-03", TOOL, "L3", "Operator, function and Resources workflows give the same estimate", NECESSARY,
    "estimate docstring estimate.py:53-54 (workflow may be a Callable, a ResourceOperator or a Resources object); "
    "estimate.py:383-391 (an operator is estimated as the Resources object 1 * op) and :301-336 (function)")
@_traced
def l3_03(rng):
    spec, gs = gen_spec(rng, 2), gen_gate_set(rng)
    inp = _set({"spec": spec, "gate_set": gs})
    as_fn = snap(est([spec], gs))
    as_op = snap(est_obj(build(spec), gs))
    as_res = snap(est_obj(1 * build(spec), gs))
    if as_fn == as_op == as_res:
        return ok(inp, observed=as_fn)
    return violation(inp, function=as_fn, operator=as_op, resources=as_res)


def _intermediate_names(specs: List[dict], rng: random.Random) -> List[str]:
    """Names of the workflow's operators and of the operators one decomposition level below."""
    qre = _qre()
    names = set()
    for s in specs:
        cmpr = build(s).resource_rep_from_op()
        names.add(cmpr.name)
        if cmpr.name in FUNDAMENTAL:
            continue
        for action in one_level(cmpr):
            if isinstance(action, qre.GateCount):
                names.add(action.gate.name)
    names = sorted(names)
    return [n for n in names if rng.random() < 0.6]


@mr("PNL-L3-04", TOOL, "L3", "Estimating in two stages through a coarser gate set gives the same gate counts",
    NECESSARY,
    "estimate docstring estimate.py:53-57 (a Resources object is an accepted workflow) and "
    "_resources_from_resource docstring estimate.py:350-351 ('a Resources object that contains high-level "
    "operators can be analyzed with respect to a lower-level gate set'); counts are linear in the scalar, "
    "estimate.py:355-362, 487-495")
@_traced
def l3_04(rng):
    specs, gs = gen_workflow(rng, 1, 3), gen_gate_set(rng)
    inp = _set({"specs": specs, "gate_set": gs})
    inp["extra"] = extra = _intermediate_names(specs, rng)
    direct = gates(est(specs, gs))
    stage1 = est(specs, sorted(set(_eff(gs)) | set(extra)))
    stage2 = gates(est_obj(stage1, gs))
    return _cmp(inp, stage2, direct, stage1=gates(stage1))


@mr("PNL-L3-05", TOOL, "L3", "Re-estimating a Resources object in the same gate set changes nothing", OBSERVATION,
    "Not guaranteed for wires: _resources_from_resource (estimate.py:353) starts a new wire manager from the "
    "arguments zeroed_wires/any_state_wires and keeps only algo_wires of the input; no document says that the "
    "allocated wire counts of the input are carried over")
@_traced
def l3_05(rng):
    specs, gs = gen_workflow(rng, 1, 3), gen_gate_set(rng)
    inp = _set({"specs": specs, "gate_set": gs})
    r1 = est(specs, gs)
    r2 = est_obj(r1, gs)
    return _cmp(inp, snap(r2), snap(r1))


@mr("PNL-L3-06", TOOL, "L3", "An operator whose name is in the gate set is counted once and not decomposed",
    NECESSARY,
    "estimate docstring estimate.py:55-56 (gate_set: 'names of the fundamental operators to count') and "
    ":479-482; examples in the Adjoint and QFT docstrings (symbolic.py:54-88, subroutines.py:1557-1570)")
@_traced
def l3_06(rng):
    spec = gen_spec(rng, 2)
    inp = _set({"spec": spec})
    op = build(spec)
    name = op.resource_rep_from_op().name
    inp["gate_set"] = sorted(set(FUNDAMENTAL) | {name})
    res = est_obj(op, inp["gate_set"])
    return _cmp(inp, gates(res), {name: 1})


def _pl_table():
    """name -> (number of wires or None for variable, PennyLane constructor, estimator spec builder)."""
    qml = _qml()

    def fixed(n, pl, re_name=None, **kw):
        return n, pl, (lambda w, _n=re_name, _kw=kw: {"op": _n, "kw": dict(_kw), "wires": w})

    t = {
        "Hadamard": fixed(1, lambda w: qml.Hadamard(w), "Hadamard"),
        "S": fixed(1, lambda w: qml.S(w), "S"),
        "T": fixed(1, lambda w: qml.T(w), "T"),
        "PauliX": fixed(1, lambda w: qml.PauliX(w), "X"),
        "PauliY": fixed(1, lambda w: qml.PauliY(w), "Y"),
        "PauliZ": fixed(1, lambda w: qml.PauliZ(w), "Z"),
        "RX": fixed(1, lambda w: qml.RX(0.3, w), "RX"),
        "RY": fixed(1, lambda w: qml.RY(0.3, w), "RY"),
        "RZ": fixed(1, lambda w: qml.RZ(0.3, w), "RZ"),
        "PhaseShift": fixed(1, lambda w: qml.PhaseShift(0.3, w), "PhaseShift"),
        "Rot": fixed(1, lambda w: qml.Rot(0.1, 0.2, 0.3, w), "Rot"),
        "CNOT": fixed(2, lambda w: qml.CNOT(w), "CNOT"),
        "CZ": fixed(2, lambda w: qml.CZ(w), "CZ"),
        "CY": fixed(2, lambda w: qml.CY(w), "CY"),
        "CH": fixed(2, lambda w: qml.CH(w), "CH"),
        "SWAP": fixed(2, lambda w: qml.SWAP(w), "SWAP"),
        "CRX": fixed(2, lambda w: qml.CRX(0.3, w), "CRX"),
        "CRY": fixed(2, lambda w: qml.CRY(0.3, w), "CRY"),
        "CRZ": fixed(2, lambda w: qml.CRZ(0.3, w), "CRZ"),
        "CRot": fixed(2, lambda w: qml.CRot(0.1, 0.2, 0.3, w), "CRot"),
        "ControlledPhaseShift": fixed(2, lambda w: qml.ControlledPhaseShift(0.3, w), "ControlledPhaseShift"),
        "SingleExcitation": fixed(2, lambda w: qml.SingleExcitation(0.3, w), "SingleExcitation"),
        "Toffoli": fixed(3, lambda w: qml.Toffoli(w), "Toffoli"),
        "CCZ": fixed(3, lambda w: qml.CCZ(w), "CCZ"),
        "CSWAP": fixed(3, lambda w: qml.CSWAP(w), "CSWAP"),
        "QFT": (None, lambda w: qml.QFT(wires=w),
                lambda w: {"op": "QFT", "kw": {"num_wires": len(w)}, "wires": w}),
        "MultiRZ": (None, lambda w: qml.MultiRZ(0.3, wires=w),
                    lambda w: {"op": "MultiRZ", "kw": {"num_wires": len(w)}, "wires": w}),
    }
    return t


PL_NAMES = ("Hadamard", "S", "T", "PauliX", "PauliY", "PauliZ", "RX", "RY", "RZ", "PhaseShift", "Rot", "CNOT", "CZ",
            "CY", "CH", "SWAP", "CRX", "CRY", "CRZ", "CRot", "ControlledPhaseShift", "SingleExcitation", "Toffoli",
            "CCZ", "CSWAP", "QFT", "MultiRZ", "MultiControlledX")


def gen_pl_circuit(rng: random.Random) -> List[dict]:
    """Circuit description: [{'gate': name, 'wires': [...], ('control_values': [...])}, ...]."""
    nq = rng.randint(3, 7)
    arity = {n: a for n, (a, _, _) in _pl_table().items()}
    out = []
    for _ in range(rng.randint(1, 6)):
        name = rng.choice(PL_NAMES)
        if name == "MultiControlledX":
            k = rng.randint(2, nq)
            item = {"gate": name, "wires": rng.sample(range(nq), k),
                    "control_values": [rng.randint(0, 1) for _ in range(k - 1)]}
        else:
            k = arity[name] or rng.randint(1, nq)
            item = {"gate": name, "wires": rng.sample(range(nq), k)}
        out.append(item)
    return out


def pl_circuit_fn(circ: List[dict]):
    """Quantum function over standard PennyLane operations."""
    qml = _qml()
    table = _pl_table()

    def circuit():
        for g in circ:
            if g["gate"] == "MultiControlledX":
                qml.MultiControlledX(wires=list(g["wires"]), control_values=list(g["control_values"]))
            else:
                table[g["gate"]][1](list(g["wires"]))

    return circuit


def pl_circuit_specs(circ: List[dict]) -> List[dict]:
    """The same circuit as estimator specs with the same wire labels."""
    table = _pl_table()
    specs = []
    for g in circ:
        w = list(g["wires"])
        if g["gate"] == "MultiControlledX":
            cv = g["control_values"]
            specs.append({"op": "MultiControlledX",
                          "kw": {"num_ctrl_wires": len(cv), "num_zero_ctrl": sum(1 for v in cv if not v)},
                          "wires": w})
        else:
            specs.append(table[g["gate"]][2](w))
    return specs


@mr("PNL-L3-07", TOOL, "L3", "A circuit of standard PennyLane operations equals its resource-operator form",
    NECESSARY,
    "estimate docstring estimate.py:240-267 ('can also be used to estimate the resources of a standard PennyLane "
    "circuit', with the same numbers as the resource-operator example at :83-103); _map_to_resource_op docstring "
    "resource_mapping.py:50-66 ('the resource operator equivalent of the base operator')")
@_traced
def l3_07(rng):
    circ, gs = gen_pl_circuit(rng), gen_gate_set(rng)
    inp = _set({"circuit": circ, "gate_set": gs})
    g = set(gs) if gs is not None else None
    via_pl = snap(_qre().estimate(pl_circuit_fn(circ), gate_set=g)())
    via_re = snap(est(pl_circuit_specs(circ), gs))
    return _cmp(inp, via_pl, via_re)


def _labelled(rng: random.Random) -> Tuple[List[dict], List[int]]:
    """Leaf operators with explicit wire labels drawn from a pool; returns (specs, operator sizes)."""
    pool = list(range(rng.randint(4, 14)))
    specs, sizes = [], []
    for _ in range(40):
        if len(specs) >= rng.randint(1, 5):
            break
        spec = gen_leaf(rng, SMALL_LEAVES + ("QROM", "PhaseGradient", "OutOfPlaceSquare", "CCZ", "CSWAP"))
        n = build(spec).num_wires
        if n is None or n < 1 or n > len(pool):
            continue
        specs.append({**spec, "wires": rng.sample(pool, n)})
        sizes.append(n)
    if not specs:
        specs, sizes = [{"op": "X", "wires": [pool[0]]}], [1]
    return specs, sizes


@mr("PNL-L3-08", TOOL, "L3", "Algorithmic wires: distinct labels when labelled, widest operator when not",
    NECESSARY,
    "estimate docstring estimate.py:151-179 ('the total number of wires that the gates in this circuit act on'; "
    "'When explicit wire labels are not provided, the operators are assumed to be overlapping'; example 3 vs 7 "
    "wires); implementation :310-323. Labels are only identifiers, so a bijective relabelling changes nothing")
@_traced
def l3_08(rng):
    specs, sizes = _labelled(rng)
    labels = sorted({w for s in specs for w in s["wires"]})
    names = [f"q{i}" for i in range(len(labels))]
    rng.shuffle(names)
    ren = dict(zip(labels, names))
    relabelled = [{**s, "wires": [ren[w] for w in s["wires"]]} for s in specs]
    bare = [{k: v for k, v in s.items() if k != "wires"} for s in specs]
    inp = _set({"specs": specs, "relabelled": relabelled})
    a, b, c = est(specs), est(relabelled), est(bare)
    if a.algo_wires != len(labels):
        return violation(inp, check="labelled: algo_wires vs number of distinct labels",
                         observed=_plain(a.algo_wires), expected=len(labels))
    if snap(a) != snap(b):
        return violation(inp, check="relabelling", observed=snap(b), expected=snap(a))
    if c.algo_wires != max(sizes):
        return violation(inp, check="unlabelled: algo_wires vs widest operator",
                         observed=_plain(c.algo_wires), expected=max(sizes))
    if gates(c) != gates(a):
        return violation(inp, check="labels must not change gate counts", observed=gates(c), expected=gates(a))
    return ok(inp, algo_labelled=len(labels), algo_unlabelled=max(sizes))


def _alloc_workflow(rng: random.Random) -> List[dict]:
    """Workflow biased towards operators that allocate work wires."""
    alloc = ("SemiAdder", "MultiControlledX", "QROM", "AliasSampling", "QROMStatePreparation", "UniformStatePrep",
             "IntegerComparator", "RegisterComparator", "Toffoli", "MPSPrep", "PCPhase", "AQFT")
    return [gen_leaf(rng, alloc) if rng.random() < 0.6 else gen_spec(rng, 1) for _ in range(rng.randint(1, 4))]


@mr("PNL-L3-09", TOOL, "L3", "Pre-allocated work wires: same gates, allocated total = max(pre-allocated, needed)",
    NECESSARY,
    "WireResourceManager.grab_zeroed / free_wires wires_manager.py:95-135: any-state wires follow the same "
    "trajectory whatever the pool, and the pool only grows when a request exceeds the available zeroed wires, so "
    "zeroed+any ends at max(z, A) (A = total without pre-allocation); estimate docstring example "
    "estimate.py:216-234 (121 allocated wires without, 150 with zeroed_wires=150, same gates and any-state)")
@_traced
def l3_09(rng):
    specs = _alloc_workflow(rng)
    inp = _set({"specs": specs})
    base = est(specs)
    need = base.zeroed_wires + base.any_state_wires
    z = rng.choice((rng.randint(0, max(need, 1)), need, need + rng.randint(1, 20)))
    y = rng.choice((0, 0, rng.randint(1, 5)))
    inp.update(zeroed_wires=z, any_state_wires=y)
    res = est(specs, zeroed_wires=z, any_state_wires=y)
    exp = {"gates": gates(base), "algo": _plain(base.algo_wires), "any": _plain(base.any_state_wires) + y,
           "allocated": max(z, need) + y}
    got = {"gates": gates(res), "algo": _plain(res.algo_wires), "any": _plain(res.any_state_wires),
           "allocated": _plain(res.zeroed_wires + res.any_state_wires)}
    return _cmp(inp, got, exp, needed_without_preallocation=_plain(need))


@mr("PNL-L3-10", TOOL, "L3", "tight_wires_budget: error iff the pre-allocated wires do not suffice", NECESSARY,
    "estimate docstring estimate.py:60, 236-238 ('an error is raised if the required number of wires exceeds the "
    "number of pre-allocated wires'); WireResourceManager.grab_zeroed wires_manager.py:95-116 (the flag is read "
    "only where the ValueError is raised, so a sufficient budget must give the result of the non-tight run)")
@_traced
def l3_10(rng):
    specs = _alloc_workflow(rng)
    inp = _set({"specs": specs})
    base = est(specs)
    need = base.zeroed_wires + base.any_state_wires
    sufficient = need == 0 or rng.random() < 0.5
    z = need + rng.choice((0, 0, 1, 7)) if sufficient else rng.randint(0, need - 1)
    inp.update(zeroed_wires=z, needed=_plain(need), sufficient=sufficient)
    if sufficient:
        loose = snap(est(specs, zeroed_wires=z))
        try:
            tight = snap(est(specs, zeroed_wires=z, tight_wires_budget=True))
        except ValueError as e:
            if "Grabbing more wires than available" in str(e):
                return violation(inp, check="budget error although the pre-allocated wires suffice",
                                 raised=str(e)[:160], expected=loose)
            raise
        return _cmp(inp, tight, loose)
    try:
        res = est(specs, zeroed_wires=z, tight_wires_budget=True)
    except ValueError as e:
        if "Grabbing more wires than available" in str(e):
            return ok(inp, raised=str(e)[:160])
        raise
    return violation(inp, check="no error although the budget is insufficient", observed=snap(res))


@mr("PNL-L3-11", TOOL, "L3", "Resources arithmetic follows its documented rules", NECESSARY,
    "Resources.add_series / add_parallel docstrings resources_base.py:107-117, 162-173 (zeroed: maximum; any "
    "state: sum; algorithmic: maximum in series, sum in parallel; gates: sum); multiply_series / "
    "multiply_parallel docstrings and examples :231-258, :275-302 (k-fold series / parallel composition)")
@_traced
def l3_11(rng):
    f, g, k = _alloc_workflow(rng), _alloc_workflow(rng), rng.randint(1, 5)
    inp = _set({"f": f, "g": g, "k": k})
    a, b = est(f), est(g)
    sa, sb = snap(a), snap(b)
    checks = {
        "add_series": (snap(a.add_series(b)),
                       {"gates": g_add(sa["gates"], sb["gates"]), "algo": max(sa["algo"], sb["algo"]),
                        "zeroed": max(sa["zeroed"], sb["zeroed"]), "any": sa["any"] + sb["any"]}),
        "add_parallel": (snap(a.add_parallel(b)),
                         {"gates": g_add(sa["gates"], sb["gates"]), "algo": sa["algo"] + sb["algo"],
                          "zeroed": max(sa["zeroed"], sb["zeroed"]), "any": sa["any"] + sb["any"]}),
        "multiply_series": (snap(a.multiply_series(k)),
                            {"gates": g_scale(sa["gates"], k), "algo": sa["algo"], "zeroed": sa["zeroed"],
                             "any": sa["any"] * k}),
        "multiply_parallel": (snap(a.multiply_parallel(k)),
                              {"gates": g_scale(sa["gates"], k), "algo": sa["algo"] * k, "zeroed": sa["zeroed"],
                               "any": sa["any"] * k}),
    }
    for name, (got, exp) in checks.items():
        if got != exp:
            return violation(inp, check=name, observed=got, expected=exp)
    return ok(inp, a=sa, b=sb)


@mr("PNL-L3-12", TOOL, "L3", "resource_params keys equal the operator's resource_keys", NECESSARY,
    "ResourceOperator.resource_params docstring resource_operator.py:262-268 ('The keys of this dictionary should "
    "match the resource_keys attribute of the operator class') and resource_keys docstring :248-260")
@_traced
def l3_12(rng):
    spec = gen_spec(rng, 1) if rng.random() < 0.7 else _extra_keys_spec(rng)
    inp = _set({"spec": spec})
    op = build(spec)
    params = sorted(str(k) for k in op.resource_params)
    keys = sorted(str(k) for k in type(op).resource_keys)
    return _cmp(inp, params, keys, operator=type(op).__name__)


def _extra_keys_spec(rng: random.Random) -> dict:
    """Operators outside the general generator, so that the keys contract is checked for them too."""
    name = rng.choice(("BasisEmbedding", "BBQRAM", "IQP", "HybridQRAM", "SelectOnlyQRAM", "GQSP", "QSP", "QSVT",
                       "ham"))
    if name == "ham":
        return _gen_ham_op(rng)
    if name == "BasisEmbedding":
        return {"op": name, "kw": {"num_wires": rng.randint(1, 6)}}
    if name == "BBQRAM":
        return {"op": name, "kw": {"num_bitstrings": rng.choice((2, 4, 8)), "size_bitstring": rng.randint(1, 4),
                                   "num_wires": 15}}
    if name == "IQP":
        n = rng.randint(2, 5)
        return {"op": name, "kw": {"num_wires": n, "pattern": [[[i]] for i in range(n)] + [[[0, n - 1]]]}}
    if name == "HybridQRAM":
        return {"op": name, "kw": {"data": ["010", "111", "110", "000"], "num_wires": 15, "num_select_wires": 1,
                                   "num_control_wires": 2}}
    if name == "SelectOnlyQRAM":
        return {"op": name, "kw": {"data": ["010", "111", "110", "000"], "num_wires": 8, "num_control_wires": 2,
                                   "num_select_wires": 2}}
    base = gen_leaf(rng, ("RX", "RZ", "QFT", "Hadamard"))
    if name == "GQSP":
        return {"op": "_wrap", "wrap": "GQSP", "base": base, "kw": {"d_plus": rng.randint(1, 4),
                                                                   "d_minus": rng.randint(0, 2)}}
    if name == "QSP":
        return {"op": "_wrap", "wrap": "QSP", "base": {"op": "RX"}, "kw": {"poly_deg": rng.randint(1, 5)}}
    return {"op": "_wrap", "wrap": "QSVT", "base": base, "kw": {"encoding_dims": 1, "poly_deg": rng.randint(1, 5)}}


_build_plain = build


def build(spec: dict):  # noqa: F811 - extends the builder above with single-base templates
    if spec["op"] == "_wrap":
        return getattr(_qre(), spec["wrap"])(_build_plain(spec["base"]), **spec["kw"])
    return _build_plain(spec)


_PRECISION_OPS = ("RX", "RY", "RZ", "Rot", "CRX", "CRY", "CRZ", "CRot", "ControlledPhaseShift", "QubitUnitary",
                  "MultiRZ", "PauliRot", "SingleExcitation", "SelectPauliRot", "AliasSampling", "MPSPrep",
                  "QROMStatePreparation")


@mr("PNL-L3-13", TOOL, "L3", "precision=None with a configured precision equals the explicit precision", NECESSARY,
    "Operator docstrings, e.g. RX parametric_ops_single_qubit.py:224-227 ('The default value is None which "
    "corresponds to using the precision stated in the ResourceConfig'); ResourceConfig.set_precision docstring "
    "resource_config.py:196-215 and set_single_qubit_rot_precision :273-290")
@_traced
def l3_13(rng):
    qre = _qre()
    name = rng.choice(_PRECISION_OPS)
    p = rng.choice(PRECISIONS)
    kw = {k: v for k, v in LEAVES[name](rng).items() if k != "precision"}
    how = "set_single_qubit_rot_precision" if name in ("RX", "RY", "RZ", "CRX", "CRY", "CRZ") and rng.random() < 0.4 \
        else "set_precision"
    inp = _set({"op": name, "kw": kw, "precision": p, "how": how})
    explicit = snap(est([{"op": name, "kw": {**kw, "precision": p}}]))
    cfg = qre.ResourceConfig()
    if how == "set_precision":
        cfg.set_precision(getattr(qre, name), p)
    else:
        cfg.set_single_qubit_rot_precision(p)
    configured = snap(est([{"op": name, "kw": {**kw, "precision": None}}], config=cfg))
    return _cmp(inp, configured, explicit)


@mr("PNL-L3-14", TOOL, "L3", "Output invariants: integer counts, names within the gate set, consistent totals",
    NECESSARY,
    "Resources docstring resources_base.py:42-47 (gate_types: 'number of occurences'; wire numbers), GateCount "
    "docstring resource_operator.py:489-492 (count: int); estimate.py:479-482 (only names in the gate set are "
    "counted); total_wires / total_gates / gate_counts docstrings resources_base.py:319-353")
@_traced
def l3_14(rng):
    specs = gen_workflow(rng, 1, 3)
    if rng.random() < 0.35:
        specs.append(_gen_ham_op(rng))
    gs = gen_gate_set(rng)
    inp = _set({"specs": specs, "gate_set": gs})
    res = est(specs, gs)
    bad = _bad_counts(res)
    outside = sorted(set(res.gate_counts) - set(_eff(gs)))
    if outside:
        bad.append(f"gates outside the gate set: {outside}")
    by_name: Dict[str, Any] = {}
    for cmpr, c in res.gate_types.items():
        by_name[cmpr.name] = by_name.get(cmpr.name, 0) + c
    if {k: v for k, v in by_name.items() if v != 0} != {k: v for k, v in res.gate_counts.items() if v != 0}:
        bad.append("gate_counts differs from gate_types summed by name")
    if res.total_gates != sum(by_name.values()):
        bad.append(f"total_gates {res.total_gates!r} != sum of counts {sum(by_name.values())!r}")
    if res.total_wires != res.algo_wires + res.zeroed_wires + res.any_state_wires:
        bad.append(f"total_wires {res.total_wires!r} != algo + zeroed + any")
    if bad:
        return violation(inp, problems=bad[:10], observed=snap(res))
    return ok(inp, observed=snap(res))


def probe_estimate(rng: random.Random) -> dict:
    """Estimate of one random workflow as a JSON-serialisable dict (reference-output probe)."""
    specs = gen_workflow(rng, 1, 4)
    return snap(est(specs))


# ======================================================================================
# Round 2 (2026-12-18): framework-guided gap filling.
# These relations were added after the first campaign; results/framework/round2.json lists them.
# ======================================================================================
def _no_negative_counts(res) -> bool:
    return all(not (isinstance(c, (int, float)) and c < 0) for c in res.gate_types.values())


@mr("PNL-L1-18", TOOL, "L1", "Appending an operator never lowers a gate count or the algorithmic wire count",
    NECESSARY,
    "Pattern GROW. Gate counts: additivity of sequential composition (estimate.py:326-330, one shared counter; "
    "Resources.add_series docstring resources_base.py:107-117 'The gates from each circuit are added together') "
    "and counts are numbers of occurrences (Resources docstring resources_base.py:46-47), so every count of f;op "
    "is the count of f plus a non-negative count of op. Algorithmic wires without labels: 'the operators are "
    "assumed to be overlapping' (estimate docstring estimate.py:153-155; max over operators :316-317), a maximum "
    "that cannot decrease. Precondition: op alone has no negative count (negative counts are PNL-L3-14 findings)")
@_traced
def l1_18(rng):
    f, op, gs = gen_workflow(rng), gen_spec(rng, 2), gen_gate_set(rng)
    inp = _set({"f": f, "op": op, "gate_set": gs})
    alone = est([op], gs)
    if not _no_negative_counts(alone):
        raise Skip("precondition: the appended operator has a negative gate count (see PNL-L3-14)", inp)
    a, b = est(f, gs), est(f + [op], gs)
    ga, gb = gates(a), gates(b)
    lower = {n: {"before": v, "after": gb.get(n, 0)} for n, v in ga.items()
             if isinstance(v, (int, float)) and gb.get(n, 0) < v}
    if lower:
        return violation(inp, check="gate count decreased", decreased=lower, before=ga, after=gb)
    if b.algo_wires < a.algo_wires:
        return violation(inp, check="algorithmic wires decreased", before=_plain(a.algo_wires),
                         after=_plain(b.algo_wires))
    return ok(inp, before=ga, after=gb)


_ROT_ONLY = ("RX", "RY", "RZ", "CRX", "CRY", "CRZ")
_FIXED_LEAVES = ("X", "Y", "Z", "Hadamard", "S", "T", "CNOT", "CZ", "SWAP", "Toffoli")
_TIGHTEN = (1.0, 0.5, 0.1, 1e-3)


@mr("PNL-L1-19", TOOL, "L1", "Tightening the precision of rotation gates never lowers T and leaves other gates",
    NECESSARY,
    "Pattern PERTURB. RX/RY/RZ docstrings parametric_ops_single_qubit.py:221-245 and _rotation_resources :30-51: "
    "a rotation costs round(1.149*log2(1/eps) + 9.2) T gates and nothing else, non-increasing in eps; CRX/CRY/CRZ "
    "resource_decomp docstrings controlled_ops.py:1647-1673, 1815-1838, 1982-2005: two CNOT (+ two Hadamard for "
    "CRX) and two rotations of the same precision; set_single_qubit_rot_precision docstring resource_config.py:"
    "273-290 (sets RX, RY, RZ, CRX, CRY, CRZ). Restricted to workflows of these rotations and fixed Clifford+T "
    "leaves, so T = fixed + sum of rotation terms (additivity, PNL-L1-01). Unlike PNL-L1-16 (observation), no "
    "template with precision-dependent register sizes is drawn")
@_traced
def l1_19(rng):
    qre = _qre()
    n = rng.randint(1, 6)
    specs = []
    for _ in range(n):
        name = rng.choice(_ROT_ONLY + _ROT_ONLY + _FIXED_LEAVES)
        specs.append({"op": name})
    if not any(s["op"] in _ROT_ONLY for s in specs):
        specs.append({"op": rng.choice(_ROT_ONLY)})
    mode = rng.choice(("config", "explicit"))
    extra = PRECISIONS + (0.5, 0.1, 3e-4, 1e-10, 1e-15)
    if mode == "config":
        loose, tight = sorted(rng.sample(extra, 2), reverse=True)
        inp = _set({"specs": specs, "mode": mode, "loose": loose, "tight": tight})
        out = []
        for p in (loose, tight):
            cfg = qre.ResourceConfig()
            cfg.set_single_qubit_rot_precision(p)
            out.append(est(specs, config=cfg))
    else:
        loose_specs, tight_specs = [], []
        for s in specs:
            if s["op"] in _ROT_ONLY:
                p = rng.choice(extra)
                q = p * rng.choice(_TIGHTEN)
                loose_specs.append({"op": s["op"], "kw": {"precision": p}})
                tight_specs.append({"op": s["op"], "kw": {"precision": q}})
            else:
                loose_specs.append(s)
                tight_specs.append(s)
        inp = _set({"mode": mode, "loose_specs": loose_specs, "tight_specs": tight_specs})
        out = [est(loose_specs), est(tight_specs)]
    gl, gt = gates(out[0]), gates(out[1])
    tl, tt = gl.get("T", 0), gt.get("T", 0)
    if tt < tl:
        return violation(inp, check="T count decreased under a tighter precision", t_loose=tl, t_tight=tt)
    rest_l = {k: v for k, v in gl.items() if k != "T"}
    rest_t = {k: v for k, v in gt.items() if k != "T"}
    if rest_l != rest_t or wires(out[0]) != wires(out[1]):
        return violation(inp, check="non-T gates or wires changed with the precision", loose=snap(out[0]),
                         tight=snap(out[1]))
    return ok(inp, t_loose=tl, t_tight=tt)


_T_ONLY_GATE_SET = ("T", "CNOT", "Hadamard", "X", "Y", "Z", "S")


@mr("PNL-L1-20", TOOL, "L1", "QROM with select_swap_depth=None has no more T gates than any admissible fixed depth",
    OBSERVATION,
    "Pattern ENLARGE. QROM docstring subroutines.py:2525-2529 ('Defaults to None, which sets the depth that "
    "minimizes T-gate count'). Not guaranteed (Lemma 2 premise fails): _t_optimized_select_swap_width "
    "subroutines.py:2579-2594 compares only the two powers of two around a continuous optimum of an internal "
    "cost model 4*(ceil(N/w)-2) + 6*(w-1)*size, which ignores the restored=True prefactors of resource_decomp "
    "(:2700-2704). Compared in the gate set {T, CNOT, Hadamard, X, Y, Z, S}, so that every non-Clifford is a T")
@_traced
def l1_20(rng):
    nb = max(2, int(round(math.exp(rng.uniform(math.log(2), math.log(4000))))))
    size = rng.randint(1, 30)
    restored = rng.random() < 0.5
    inp = _set({"num_bitstrings": nb, "size_bitstring": size, "restored": restored})

    def t_of(depth):
        spec = {"op": "QROM", "kw": {"num_bitstrings": nb, "size_bitstring": size, "restored": restored,
                                     "select_swap_depth": depth}}
        return gates(est([spec], list(_T_ONLY_GATE_SET))).get("T", 0)

    t_none = t_of(None)
    max_depth = 2 ** math.ceil(math.log2(nb))
    depths = [2 ** i for i in range(int(math.log2(max_depth)) + 1)]
    per_depth = {d: t_of(d) for d in depths}
    best_d = min(depths, key=lambda d: (per_depth[d], d))
    if per_depth[best_d] < t_none:
        return violation(inp, t_default=t_none, best_depth=best_d, t_best=per_depth[best_d],
                         t_per_depth={str(d): v for d, v in per_depth.items()})
    return ok(inp, t_default=t_none, t_best=per_depth[best_d])
