"""Metamorphic relations for OpenFermion 1.8.1 ``openfermion.resource_estimates`` (held-out tool, experiment E7).

Instantiated from ``docs/framework.md`` (patterns, Lemmas 1-4, procedure Sect. 3) and from the tool's
own docstrings / source and the paper its code comments cite (Lee et al., "Even more efficient quantum
computations of chemistry through tensor hypercontraction", arXiv:2011.03494; equation numbers such as
(A17), (C27), (29), (43) in the code comments are that paper's).  Per-relation checklist and the pattern
table are in ``docs/mr_spec_openfermion.md``.

Stages of the tool (framework Sect. 1)
--------------------------------------
kappa  molecular cost formulas  ``sf.compute_cost``, ``df.compute_cost``, ``thc.compute_cost``,
       ``sparse.costing_sparse.cost_sparse``  -> (Toffolis per step, total Toffolis, logical qubits).
       The "program" is a Hamiltonian described by scalars (n, lambda, rank, ...); C = (dE, chi, beta, stps).
mu     ``surface_code_compilation.physical_costing``: ``AlgorithmParameters.estimate_cost`` (one
       configuration) and ``cost_estimator`` (exhaustive grid over factories x code distance, minimising
       physical qubits x duration subject to failure probability <= 0.1).
iota   periodic (PBC) wrappers ``pbc.*.compute_cost`` (documented as light wrappers around
       ``_compute_cost``), ``ResourceEstimates`` dataclass, ``verbose`` option, input types.

Design notes
------------
* ``openfermion`` is imported lazily (module importable without it).  Every tool entry point is looked
  up through its module attribute *at call time*, so tests can monkeypatch faults into it.
* ``openfermion.resource_estimates.utils.QR`` calls ``sys.exit`` when its documented domain
  ("L is smaller than M: increase RANK ...") is violated.  The wrappers turn that ``SystemExit`` into a
  ``Skip`` (precondition not met) so that it can never terminate a campaign.
* All inputs are small random parameter sets inside the documented domain; no integrals, no PySCF.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import importlib
import io
import math
from typing import Any, Dict, List, Optional, Tuple

from ..core import NECESSARY, OBSERVATION, Skip, attach_input, mr, ok, violation

TOOL = "openfermion"
RE = "openfermion.resource_estimates"
VARIANTS = ("sf", "df", "thc", "sparse")
MAX_EXACT = 2 ** 53          # integers below this are exact in binary64
FAILURE_LIMIT = 0.1          # physical_costing.py:195


# --------------------------------------------------------------------------------------
# Lazy access to the tool
# --------------------------------------------------------------------------------------
def _mod(name: str):
    return importlib.import_module(f"{RE}.{name}")


def _cost_fn(variant: str):
    if variant == "sf":
        return _mod("sf.compute_cost_sf").compute_cost
    if variant == "df":
        return _mod("df.compute_cost_df").compute_cost
    if variant == "thc":
        return _mod("thc.compute_cost_thc").compute_cost
    if variant == "sparse":
        return _mod("sparse.costing_sparse").cost_sparse
    raise ValueError(variant)


def _pc():
    return _mod("surface_code_compilation.physical_costing")


def _pbc(variant: str):
    return _mod({"sf": "pbc.sf.compute_sf_resources", "df": "pbc.df.compute_df_resources",
                 "thc": "pbc.thc.compute_thc_resources",
                 "sparse": "pbc.sparse.compute_sparse_resources"}[variant])


@contextlib.contextmanager
def _domain_guard(inp: dict):
    """Map the tool's own domain checks to Skip; attach the input to any other exception."""
    with attach_input(inp):
        try:
            yield
        except SystemExit as e:  # utils.QR: "L is smaller than M: increase RANK ..."
            raise Skip(f"outside documented domain (QR sys.exit): {e}", inp)


# --------------------------------------------------------------------------------------
# kappa: molecular cost formulas
# --------------------------------------------------------------------------------------
def gen_params(rng, variant: str) -> dict:
    """Random parameters inside the documented domain (docstrings of the four compute_cost functions).
    n is even (spin-orbitals, n//2 spatial orbitals); dE is the QPE error in Hartree."""
    n = 2 * rng.randint(5, 60)
    p: Dict[str, Any] = {
        "variant": variant, "n": n,
        "lam": round(rng.uniform(5.0, 5000.0), 1),
        "dE": rng.choice([0.0005, 0.001, 0.0016, 0.002, 0.005]),
        "chi": rng.randint(6, 14),
        "stps": rng.randint(1000, 30000),
    }
    if variant == "sf":
        p["L"] = rng.randint(max(32, n // 2), 3 * n + 32)
    elif variant == "df":
        p["beta"] = rng.randint(8, 20)
        p["L"] = rng.randint(max(32, n // 2), 3 * n + 32)
        lo = max(p["L"], n * p["beta"] // 2 + 1)
        p["Lxi"] = rng.randint(lo, lo + p["L"] * n // 4)
    elif variant == "thc":
        p["beta"] = rng.randint(8, 20)
        p["M"] = rng.randint(max(8, n // 2), 4 * n)
    elif variant == "sparse":
        p["d"] = rng.randint(1000, 2_000_000)
    return p


def run_cost(p: dict, verbose: Optional[bool] = None) -> Tuple[int, int, int]:
    """(step_cost, total_cost, qubits) for a parameter dict, via the tool."""
    f = _cost_fn(p["variant"])
    v = p["variant"]
    kw = {} if verbose is None else {"verbose": verbose}
    with _domain_guard(p):
        if v == "sf":
            out = f(p["n"], p["lam"], p["dE"], p["L"], p["chi"], p["stps"], **kw)
        elif v == "df":
            out = f(p["n"], p["lam"], p["dE"], p["L"], p["Lxi"], p["chi"], p["beta"], p["stps"], **kw)
        elif v == "thc":
            out = f(p["n"], p["lam"], p["dE"], p["chi"], p["beta"], p["M"], p["stps"], **kw)
        else:
            out = f(p["n"], p["lam"], p["d"], p["dE"], p["chi"], p["stps"])
    return tuple(out)


def iters_of(lam: float, dE: float) -> int:
    """Number of walk steps I = ceil(pi*lam/(2*dE)) (arXiv:2011.03494 Eq. (45)); same float operation
    order as the tool (np.pi * lam / (dE * 2)), so the value is bit-identical."""
    return int(math.ceil(math.pi * lam / (dE * 2)))


def control_register_qubits(variant: str, I: int) -> int:
    """Phase-estimation control register + unary-iteration ancillas, as stated in arXiv:2011.03494:
    SF  App. B item 1 ('together need 2 ceil(log I) - 1 qubits');
    DF  App. C qubit list item 1, sparse App. A item 1 and Eq. (A18), THC Sect. III item 1 / Eq. (46):
        ceil(log(I+1)) + ceil(log(I+1)) - 1."""
    if variant == "sf":
        return 2 * math.ceil(math.log2(I)) - 1
    return 2 * math.ceil(math.log2(I + 1)) - 1


def lam_for_iters(I: int, dE: float) -> float:
    """A lambda value whose walk-step count is exactly I (checked by the caller)."""
    return (I - 0.5) * 2 * dE / math.pi


def _variant(rng, allowed=VARIANTS) -> str:
    return rng.choice(list(allowed))


def _check_types(out) -> Optional[str]:
    for x in out:
        if type(x) is not int:
            return f"non-int output {x!r} of type {type(x).__name__}"
        if x < 0:
            return f"negative output {x}"
    return None


# --------------------------------------------------------------------------------------
# L1: kappa
# --------------------------------------------------------------------------------------
@mr("OFR-L1-01", TOOL, "L1", "GROW: larger lambda -> total Toffolis and qubits not smaller, step cost unchanged",
    NECESSARY,
    "arXiv:2011.03494 Eq. (23)/(45): total = ceil(pi*lam/(2 eps_PEA)) x per-step cost, per-step cost independent "
    "of lambda; source: step cost expression does not reference lam in compute_cost_sf.py:164-178, "
    "compute_cost_df.py:174, compute_cost_thc.py:131, costing_sparse.py:81-92; qubit terms depend on lam only "
    "through the control register (sf:181, df:184, thc:134, sparse:100), non-decreasing in iters")
def l1_01(rng):
    p = gen_params(rng, _variant(rng))
    q = dict(p, lam=round(p["lam"] * rng.uniform(1.0, 8.0) + rng.choice([0.0, 0.1, 1.0]), 1))
    a, b = run_cost(p), run_cost(q)
    inp = {"source": p, "followup": q}
    if b[0] != a[0] or b[1] < a[1] or b[2] < a[2]:
        return violation(inp, source=a, followup=b)
    return ok(inp, source=a, followup=b)


@mr("OFR-L1-02", TOOL, "L1", "PERTURB: tighter dE -> total Toffolis and qubits not smaller, step cost unchanged",
    NECESSARY,
    "arXiv:2011.03494 Eq. (23)/(45) (number of steps ceil(pi lam/(2 eps_PEA)) non-increasing in eps_PEA); source: "
    "step cost does not reference dE (same lines as OFR-L1-01); docstrings: 'dE (float) - allowable error in "
    "phase estimation'")
def l1_02(rng):
    p = gen_params(rng, _variant(rng))
    q = dict(p, dE=p["dE"] / rng.choice([1.25, 1.6, 2.0, 3.0, 10.0]))
    a, b = run_cost(p), run_cost(q)
    inp = {"source": p, "followup": q}
    if b[0] != a[0] or b[1] < a[1] or b[2] < a[2]:
        return violation(inp, source=a, followup=b)
    return ok(inp, source=a, followup=b)


@mr("OFR-L1-03", TOOL, "L1", "SCALE: (lam, dE) -> (2^j lam, 2^j dE) leaves all outputs unchanged", NECESSARY,
    "Outputs depend on lam and dE only through iters = ceil(pi*lam/(dE*2)) (sf:161, df:177, thc:173, sparse:95; "
    "paper Eq. (45)); Lemma 4 with degree 0; scaling by a power of two is exact in binary64, so no rounding "
    "intervenes")
def l1_03(rng):
    p = gen_params(rng, _variant(rng))
    k = 2.0 ** rng.choice([-3, -2, -1, 1, 2, 3, 5])
    q = dict(p, lam=p["lam"] * k, dE=p["dE"] * k)
    a, b = run_cost(p), run_cost(q)
    inp = {"source": p, "followup": q, "k": k}
    return (ok if a == b else violation)(inp, source=a, followup=b)


@mr("OFR-L1-04", TOOL, "L1", "FORMULA: total Toffolis = step cost x ceil(pi*lam/(2 dE))", NECESSARY,
    "arXiv:2011.03494 Eq. (45): 'For the total cost, this needs to be multiplied by the number of iterations "
    "needed for the phase estimation I = ceil(pi lam/(2 eps_PEA))' (also text after Eq. (23)); docstrings: "
    "'step_cost (int) - Toffolis per step', 'total_cost (int) - Total number of Toffolis'")
def l1_04(rng):
    p = gen_params(rng, _variant(rng))
    a = run_cost(p)
    I = iters_of(p["lam"], p["dE"])
    if a[0] * I >= MAX_EXACT:
        raise Skip("product beyond exact float range", p)
    inp = {"source": p}
    return (ok if a[1] == a[0] * I else violation)(inp, out=a, iters=I, expected=a[0] * I)


@mr("OFR-L1-05", TOOL, "L1", "FORMULA: qubit change under lambda change equals change of the control register",
    NECESSARY,
    "arXiv:2011.03494: only the phase-estimation control register depends on I; it uses "
    "2 ceil(log(I+1)) - 1 qubits for sparse (App. A list item 1, Eq. (A18)), DF (App. C list item 1, Eq. (C40)) "
    "and THC (Sect. III list item 1, Eq. (46)), and 2 ceil(log I) - 1 for SF (App. B list item 1). Code comments "
    "cite these lists ('listing on page 39', 'list on page 54'). Source: no other qubit term references lam")
def l1_05(rng):
    v = _variant(rng)
    p = gen_params(rng, v)
    # second lambda: half of the cases put I' exactly on a power of two (ceil(log) boundary)
    if rng.random() < 0.5:
        I2 = 2 ** rng.randint(4, 26)
    else:
        I2 = rng.randint(2, 2 ** 26)
    q = dict(p, lam=lam_for_iters(I2, p["dE"]))
    if iters_of(q["lam"], q["dE"]) != I2:
        raise Skip("could not hit the target iteration count", {"source": p, "followup": q})
    I1 = iters_of(p["lam"], p["dE"])
    a, b = run_cost(p), run_cost(q)
    exp = control_register_qubits(v, I2) - control_register_qubits(v, I1)
    inp = {"source": p, "followup": q}
    return (ok if b[2] - a[2] == exp else violation)(
        inp, source=a, followup=b, iters=[I1, I2], expected_delta=exp, actual_delta=b[2] - a[2])


@mr("OFR-L1-06", TOOL, "L1", "VALID: outputs are non-negative ints, deterministic, total >= step", NECESSARY,
    "Docstrings: 'Returns: step_cost (int) - Toffolis per step, total_cost (int) - Total number of Toffolis, "
    "total_qubit_count/ancilla_cost (int)'; counts are non-negative by definition; iters >= 1; the functions "
    "use no randomness or state (source)")
def l1_06(rng):
    p = gen_params(rng, _variant(rng))
    a, b = run_cost(p), run_cost(p)
    inp = {"source": p}
    msg = _check_types(a)
    if msg or a != b or a[1] < a[0]:
        return violation(inp, out=a, repeat=b, message=msg)
    return ok(inp, out=a)


@mr("OFR-L1-07", TOOL, "L1", "GROW (obs.): more spin-orbitals or larger rank -> step cost not smaller", OBSERVATION,
    "Not guaranteed: step cost contains discrete choices (rotation bits br = argmin over oh, QROM k restricted to "
    "floor/ceil of 0.5 log2(L/M) in utils.QR:23-34) that are re-selected when sizes change")
def l1_07(rng):
    v = _variant(rng)
    p = gen_params(rng, v)
    key = rng.choice(["n", {"sf": "L", "df": "Lxi", "thc": "M", "sparse": "d"}[v]])
    inc = 2 * rng.randint(1, 10) if key == "n" else rng.randint(1, max(2, p[key] // 4))
    q = dict(p, **{key: p[key] + inc})
    a, b = run_cost(p), run_cost(q)
    inp = {"source": p, "followup": q, "grown": key}
    return (ok if b[0] >= a[0] else violation)(inp, source=a, followup=b)


@mr("OFR-L1-08", TOOL, "L1", "PERTURB (obs.): more coefficient/rotation bits (chi, beta) -> step cost not smaller",
    OBSERVATION,
    "Not guaranteed: chi and beta enter QROM output sizes, whose optimal k (utils.QR) is re-selected; no "
    "monotonicity is documented")
def l1_08(rng):
    v = _variant(rng)
    p = gen_params(rng, v)
    keys = ["chi"] + (["beta"] if v in ("df", "thc") else [])
    key = rng.choice(keys)
    q = dict(p, **{key: p[key] + rng.randint(1, 4)})
    a, b = run_cost(p), run_cost(q)
    inp = {"source": p, "followup": q, "perturbed": key}
    return (ok if b[0] >= a[0] else violation)(inp, source=a, followup=b)


# --------------------------------------------------------------------------------------
# mu: physical costing
# --------------------------------------------------------------------------------------
def gen_phys(rng) -> dict:
    return {
        "num_logical_qubits": rng.randint(50, 5000),
        "num_toffoli": int(10 ** rng.uniform(6, 12)),
        "physical_error_rate": rng.choice([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3]) if rng.random() < 0.5
        else float(f"{10 ** rng.uniform(-4, -2.5):.3g}"),
        "portion_of_bounding_box": rng.choice([1.0, 0.5, 0.25]) if rng.random() < 0.5
        else round(rng.uniform(0.05, 1.0), 3),
    }


def run_estimator(x: dict):
    pc = _pc()
    with attach_input(x):
        return pc.cost_estimator(x["num_logical_qubits"], x["num_toffoli"], x["physical_error_rate"],
                                 x["portion_of_bounding_box"])


def objective(cost) -> Optional[datetime.timedelta]:
    """The quantity cost_estimator minimises (physical_costing.py:199-200): qubits x duration."""
    if cost is None:
        return None
    return cost.physical_qubit_count * cost.duration


def summarise(cost, params=None) -> dict:
    if cost is None:
        return {"feasible": False}
    d = {"physical_qubits": cost.physical_qubit_count, "duration_us": cost.duration // datetime.timedelta(microseconds=1),
         "failure": cost.algorithm_failure_probability}
    if params is not None:
        d.update(distance=params.logical_data_qubit_distance, factory=params.magic_state_factory.details)
    return d


def _not_worse(src, fup) -> bool:
    """Scalar-objective reading of Lemmas 2/3: if fup's feasible set contains src's and objective values are
    pointwise not larger, then fup's minimum is not larger. 'Infeasible' (None) is the worst value."""
    a, b = objective(src), objective(fup)
    if a is None:
        return True
    return b is not None and b <= a


def _monotone_case(rng, x: dict, y: dict, inp: dict):
    """Relation 'E(y) is not better than E(x)' (y is the harder instance)."""
    (cx, px), (cy, py) = run_estimator(x), run_estimator(y)
    det = {"source": summarise(cx, px), "followup": summarise(cy, py)}
    return (ok if _not_worse(cy, cx) else violation)(inp, **det)


@mr("OFR-L2-01", TOOL, "L2", "GROW: more Toffolis -> optimised qubits x duration not smaller", NECESSARY,
    "Lemma 2/3 (scalar form) on physical_costing.py:171-204: exhaustive grid over a candidate set that does "
    "not depend on the Toffoli count (iter_known_factories(p) x d in range(7,35,2)); per configuration "
    "(estimate_cost, l.35-65) qubits do not depend on toffoli_count, rounds = int(toffoli/4*rounds) and both "
    "failure terms are non-decreasing in it, so the feasible set (failure <= 0.1) shrinks and the objective "
    "is pointwise not smaller")
def l2_01(rng):
    x = gen_phys(rng)
    y = dict(x, num_toffoli=int(x["num_toffoli"] * rng.uniform(1.0, 10.0)) + rng.randint(0, 1000))
    return _monotone_case(rng, x, y, {"source": x, "followup": y})


@mr("OFR-L2-02", TOOL, "L2", "GROW: more logical qubits -> optimised qubits x duration not smaller", NECESSARY,
    "Lemma 2/3 (scalar form) on physical_costing.py:43-65, 171-204: storage = ceil(Q*1.5)*2(d+1)^2 and "
    "data failure (proportional to logical_storage) are non-decreasing in Q; duration independent of Q; "
    "candidate set independent of Q")
def l2_02(rng):
    x = gen_phys(rng)
    y = dict(x, num_logical_qubits=x["num_logical_qubits"] + rng.randint(1, 3 * x["num_logical_qubits"]))
    return _monotone_case(rng, x, y, {"source": x, "followup": y})


@mr("OFR-L2-03", TOOL, "L2", "ENLARGE: smaller portion_of_bounding_box -> optimised qubits x duration not larger",
    NECESSARY,
    "Lemma 2 (scalar form): portion_of_bounding_box only multiplies data_failure (physical_costing.py:52-59), so "
    "lowering it enlarges the feasible set and leaves qubits and duration of every configuration unchanged")
def l2_03(rng):
    x = gen_phys(rng)
    y = dict(x, portion_of_bounding_box=round(x["portion_of_bounding_box"] * rng.uniform(0.05, 0.95), 6))
    if y["portion_of_bounding_box"] <= 0:
        raise Skip("portion rounded to 0", {"source": x, "followup": y})
    # harder instance is x (larger portion)
    return _monotone_case(rng, y, x, {"source": x, "followup": y})


@mr("OFR-L2-04", TOOL, "L2", "PERTURB: worse physical error rate (follow-up p' != 0.001) -> objective not smaller",
    NECESSARY,
    "Lemma 3 (scalar form): topological error 0.1*(100p)^((d+1)/2) (l.68-69) and AutoCCZ distillation error "
    "(l.133-164) are increasing in p, footprint/rounds of the AutoCCZ candidates do not depend on p (l.115-130); "
    "candidate set at p' is a subset of that at p unless p' == 0.001 != p (l.76-79 adds a factory only at "
    "p == 0.001). Precondition: p' != 0.001 or p == 0.001; p' >= 1.05 p (keeps libm pow monotonicity safe)")
def l2_04(rng):
    x = gen_phys(rng)
    for _ in range(20):
        pp = float(f"{x['physical_error_rate'] * rng.uniform(1.05, 4.0):.3g}")
        if pp >= 1.05 * x["physical_error_rate"] and not (pp == 0.001 and x["physical_error_rate"] != 0.001):
            break
    else:
        raise Skip("no admissible follow-up error rate", x)
    y = dict(x, physical_error_rate=pp)
    return _monotone_case(rng, x, y, {"source": x, "followup": y})


@mr("OFR-L2-05", TOOL, "L2", "PERTURB (obs.): p < 0.001 -> p' = 0.001 objective not smaller", OBSERVATION,
    "Lemma 3 premise fails: at exactly p == 0.001 iter_known_factories adds a two-level T factory "
    "(physical_costing.py:76-79), so the candidate set grows while p worsens; the relation is plausible but not "
    "implied")
def l2_05(rng):
    x = gen_phys(rng)
    x["physical_error_rate"] = float(f"{rng.uniform(0.0002, 0.00095):.3g}")
    y = dict(x, physical_error_rate=0.001)
    return _monotone_case(rng, x, y, {"source": x, "followup": y})


@mr("OFR-L2-06", TOOL, "L2", "GROW (obs.): more Toffolis -> physical qubits and duration each not smaller",
    OBSERVATION,
    "Not implied: only the product qubits x duration is minimised (l.197-200); a longer run can select a larger "
    "distance with fewer qubits on one axis (Lemma 2 consequence: per-component monotonicity is not implied)")
def l2_06(rng):
    x = gen_phys(rng)
    y = dict(x, num_toffoli=int(x["num_toffoli"] * rng.uniform(1.0, 10.0)) + rng.randint(0, 1000))
    (cx, px), (cy, py) = run_estimator(x), run_estimator(y)
    inp = {"source": x, "followup": y}
    det = {"source": summarise(cx, px), "followup": summarise(cy, py)}
    if cx is None or cy is None:
        raise Skip("infeasible instance", inp)
    good = cy.physical_qubit_count >= cx.physical_qubit_count and cy.duration >= cx.duration
    return (ok if good else violation)(inp, **det)


def gen_config(rng, require_integral_rounds: bool = False) -> dict:
    """A single AlgorithmParameters configuration (JSON form)."""
    pc = _pc()
    p = rng.choice([1e-4, 5e-4, 1e-3, 2e-3])
    facs = list(pc.iter_auto_ccz_factories(p))
    if require_integral_rounds:
        facs = [f for f in facs if float(f.rounds).is_integer()]
    f = rng.choice(facs)
    return {
        "physical_error_rate": p,
        "cycle_time_us": 1,
        "logical_data_qubit_distance": rng.randrange(7, 35, 2),
        "factory": dataclasses.asdict(f),
        "toffoli_count": 4 * rng.randint(10 ** 3, 10 ** 9),
        "max_allocated_logical_qubits": rng.randint(10, 5000),
        "factory_count": 4,
        "routing_overhead_proportion": 0.5,
        "proportion_of_bounding_box": rng.choice([1.0, 0.5]),
    }


def make_params(c: dict):
    pc = _pc()
    return pc.AlgorithmParameters(
        physical_error_rate=c["physical_error_rate"],
        surface_code_cycle_time=datetime.timedelta(microseconds=c["cycle_time_us"]),
        logical_data_qubit_distance=c["logical_data_qubit_distance"],
        magic_state_factory=pc.MagicStateFactory(**c["factory"]),
        toffoli_count=c["toffoli_count"],
        max_allocated_logical_qubits=c["max_allocated_logical_qubits"],
        factory_count=c["factory_count"],
        routing_overhead_proportion=c["routing_overhead_proportion"],
        proportion_of_bounding_box=c["proportion_of_bounding_box"],
    )


def run_config(c: dict):
    with attach_input(c):
        return make_params(c).estimate_cost()


@mr("OFR-L2-07", TOOL, "L2", "COMPOSE: series composition (Toffolis add, same width) -> durations add, qubits equal",
    NECESSARY,
    "Lemma 1 on estimate_cost (physical_costing.py:43-65): qubits = storage + distillation area do not depend on "
    "toffoli_count; duration = int(toffoli/factory_count*rounds) x cycle. Precondition: toffoli counts are "
    "multiples of factory_count and the factory's rounds is integral (depth 5 case of l.110), so the int() is "
    "exact and additive")
def l2_07(rng):
    c = gen_config(rng, require_integral_rounds=True)
    t1, t2 = c["toffoli_count"], 4 * rng.randint(10 ** 3, 10 ** 9)
    c1, c2, c12 = c, dict(c, toffoli_count=t2), dict(c, toffoli_count=t1 + t2)
    if (t1 + t2) // 4 * c["factory"]["rounds"] >= MAX_EXACT:
        raise Skip("beyond exact float range", c)
    r1, r2, r12 = run_config(c1), run_config(c2), run_config(c12)
    inp = {"part1": c1, "part2": c2, "series": c12}
    good = (r12.duration == r1.duration + r2.duration
            and r12.physical_qubit_count == r1.physical_qubit_count == r2.physical_qubit_count)
    det = {"durations_us": [r // datetime.timedelta(microseconds=1) for r in (r1.duration, r2.duration, r12.duration)],
           "qubits": [r1.physical_qubit_count, r2.physical_qubit_count, r12.physical_qubit_count]}
    return (ok if good else violation)(inp, **det)


@mr("OFR-L2-08", TOOL, "L2", "SCALE: cycle time x k -> duration x k, qubits and failure unchanged", NECESSARY,
    "Lemma 4: duration = rounds * surface_code_cycle_time (physical_costing.py:63) with rounds independent of the "
    "cycle time; qubits (l.43-49) and failure (l.51-59) do not reference it; timedelta x int is exact")
def l2_08(rng):
    c = gen_config(rng)
    k = rng.randint(2, 50)
    d = dict(c, cycle_time_us=c["cycle_time_us"] * k)
    a, b = run_config(c), run_config(d)
    inp = {"source": c, "followup": d, "k": k}
    good = (b.duration == k * a.duration and b.physical_qubit_count == a.physical_qubit_count
            and b.algorithm_failure_probability == a.algorithm_failure_probability)
    return (ok if good else violation)(inp, source=summarise(a), followup=summarise(b))


@mr("OFR-L2-09", TOOL, "L2", "FORMULA: physical qubits and duration of one configuration", NECESSARY,
    "arXiv:2011.03494 Sect. V ('the physical qubit count per logical qubit is 2(d+1)^2', four factories, 1 us "
    "cycle) and physical_costing.py:43-50, 63, 167-168: qubits = ceil(Q(1+r)) 2(d+1)^2 + F*footprint, "
    "duration = floor(T/F*rounds) cycles")
def l2_09(rng):
    c = gen_config(rng)
    a = run_config(c)
    Q, r, d, F = (c["max_allocated_logical_qubits"], c["routing_overhead_proportion"],
                  c["logical_data_qubit_distance"], c["factory_count"])
    exp_q = math.ceil(Q * (1 + r)) * 2 * (d + 1) ** 2 + F * c["factory"]["physical_qubit_footprint"]
    exp_rounds = int(c["toffoli_count"] / F * c["factory"]["rounds"])
    exp_t = exp_rounds * datetime.timedelta(microseconds=c["cycle_time_us"])
    good = a.physical_qubit_count == exp_q and a.duration == exp_t
    return (ok if good else violation)({"source": c}, out=summarise(a), expected_qubits=exp_q,
                                       expected_duration_us=exp_t // datetime.timedelta(microseconds=1))


@mr("OFR-L2-10", TOOL, "L2", "REWRITE: renaming the factory 'details' label leaves the estimate unchanged",
    NECESSARY,
    "Source: MagicStateFactory.details (physical_costing.py:10) is a description string; estimate_cost "
    "(l.35-65) reads only physical_qubit_footprint, rounds and failure_rate of the factory")
def l2_10(rng):
    c = gen_config(rng)
    d = dict(c, factory=dict(c["factory"], details=f"renamed-{rng.randint(0, 10 ** 6)}"))
    a, b = run_config(c), run_config(d)
    inp = {"source": c, "followup": d}
    return (ok if a == b else violation)(inp, source=summarise(a), followup=summarise(b))


@mr("OFR-L2-11", TOOL, "L2", "VALID: cost_estimator result is feasible, on the grid, deterministic", NECESSARY,
    "Source physical_costing.py:182 (d in range(7,35,2)), l.191 (factory_count=4), l.195 (failure <= 0.1 "
    "enforced), l.64 (failure capped at 1); docstring 'Produce best cost in terms of physical qubits and real "
    "run time'; no randomness")
def l2_11(rng):
    x = gen_phys(rng)
    (c1, p1), (c2, p2) = run_estimator(x), run_estimator(x)
    inp = {"source": x}
    if c1 is None:
        good = c2 is None and p1 is None
        return (ok if good else violation)(inp, feasible=False)
    good = (c1 == c2 and p1 == p2
            and 0.0 <= c1.algorithm_failure_probability <= FAILURE_LIMIT
            and type(c1.physical_qubit_count) is int and c1.physical_qubit_count > 0
            and c1.duration >= datetime.timedelta(0)
            and p1.logical_data_qubit_distance in range(7, 35, 2) and p1.factory_count == 4
            and p1.toffoli_count == x["num_toffoli"] and p1.max_allocated_logical_qubits == x["num_logical_qubits"])
    return (ok if good else violation)(inp, out=summarise(c1, p1), repeat=summarise(c2, p2))


# --------------------------------------------------------------------------------------
# L3: interface
# --------------------------------------------------------------------------------------
def gen_pbc(rng, variant: str) -> dict:
    n = 2 * rng.randint(4, 40)
    p: Dict[str, Any] = {"variant": variant, "num_spin_orbs": n,
                         "lambda_tot": round(rng.uniform(5.0, 3000.0), 1),
                         "kmesh": [rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)],
                         "dE_for_qpe": rng.choice([0.0016, 0.001, 0.002]),
                         "chi": rng.randint(6, 14)}
    if variant == "sf":
        p["num_aux"] = rng.randint(n, 4 * n)
    elif variant == "df":
        p["num_aux"] = rng.randint(n, 4 * n)
        p["num_eig"] = rng.randint(p["num_aux"], p["num_aux"] * n // 2)
        p["beta"] = rng.randint(8, 20)
    elif variant == "thc":
        p["thc_dim"] = rng.randint(n // 2, 4 * n)
        p["beta"] = rng.randint(8, 20)
    else:
        p["num_sym_unique"] = rng.randint(1000, 200000)
    return p


def pbc_wrapper(p: dict, beta="given"):
    m = _pbc(p["variant"])
    kw = {k: v for k, v in p.items() if k not in ("variant", "beta")}
    if "beta" in p:
        kw["beta"] = p["beta"] if beta == "given" else beta
    with _domain_guard(p):
        r = m.compute_cost(**kw)
    return r


def pbc_two_pass(p: dict) -> Tuple[int, int, int]:
    """Direct _compute_cost calls following the documented wrapper ('Light wrapper around _compute_cost to
    automate choice of stps parameter'): first stps=20000, then stps=step cost of the first pass. For THC the
    wrapper docstring only says 'Light wrapper around _compute_cost', and it is a single pass with
    stps=20000."""
    m = _pbc(p["variant"])
    v, (kx, ky, kz) = p["variant"], p["kmesh"]
    n, lam, dE, chi = p["num_spin_orbs"], p["lambda_tot"], p["dE_for_qpe"], p["chi"]
    with _domain_guard(p):
        if v == "sf":
            f = lambda s: m._compute_cost(n, lam, p["num_aux"], dE, chi, s, kx, ky, kz)
        elif v == "df":
            f = lambda s: m._compute_cost(n=n, lam=lam, dE=dE, L=p["num_aux"], Lxi=p["num_eig"], chi=chi,
                                          beta=p["beta"], Nkx=kx, Nky=ky, Nkz=kz, steps=s)
        elif v == "thc":
            return tuple(m._compute_cost(n=n, lam=lam, dE=dE, chi=chi, beta=p["beta"], M=p["thc_dim"],
                                         Nkx=kx, Nky=ky, Nkz=kz, stps=20_000))
        else:
            f = lambda s: m._compute_cost(n, lam, p["num_sym_unique"], dE, chi, s, kx, ky, kz)
        first = f(20_000)
        return tuple(f(first[0]))


def _re_tuple(r) -> Tuple[int, int, int]:
    return (r.toffolis_per_step, r.total_toffolis, r.logical_qubits)


@mr("OFR-L3-01", TOOL, "L3", "PATH: PBC compute_cost wrapper equals the documented _compute_cost protocol",
    NECESSARY,
    "Docstrings pbc/{sf,sparse}/compute_*_resources.py compute_cost: 'Light wrapper around _compute_cost to "
    "automate choice of stps paramter', df: '... choice of steps parameter', thc: 'Light wrapper around "
    "_compute_cost'; the protocol (pass 1 with 20000, pass 2 with the pass-1 step cost; THC one pass) is the "
    "one in the wrappers' source and in the package's own tests (compute_sf_resources_test.py:33-38)")
def l3_01(rng):
    p = gen_pbc(rng, _variant(rng))
    a = _re_tuple(pbc_wrapper(p))
    b = pbc_two_pass(p)
    inp = {"source": p}
    return (ok if a == b else violation)(inp, wrapper=a, direct=b)


@mr("OFR-L3-02", TOOL, "L3", "PATH: default beta equals the documented expression passed explicitly", NECESSARY,
    "pbc/df/compute_df_resources.py:25-35 compute_beta_for_resources docstring ('Compute beta (number of bits "
    "for controlled rotations). Uses expression from arXiv 2007.14460', value ceil(5.652 + log2(N Nk/dE))) and "
    "the beta=None branch of compute_cost in pbc df (l.63-66) and thc (l.51-55)")
def l3_02(rng):
    p = gen_pbc(rng, rng.choice(["df", "thc"]))
    nk = p["kmesh"][0] * p["kmesh"][1] * p["kmesh"][2]
    beta = int(math.ceil(5.652 + math.log2(p["num_spin_orbs"] * nk / p["dE_for_qpe"])))
    a = _re_tuple(pbc_wrapper(p, beta=None))
    b = _re_tuple(pbc_wrapper(p, beta=beta))
    inp = {"source": p, "explicit_beta": beta}
    return (ok if a == b else violation)(inp, default=a, explicit=b)


@mr("OFR-L3-03", TOOL, "L3", "PATH: cost_estimator's returned parameters reproduce its returned cost", NECESSARY,
    "Source physical_costing.py:194-204: best_cost is params.estimate_cost() of the returned best_params; both "
    "dataclasses are frozen")
def l3_03(rng):
    x = gen_phys(rng)
    c, prm = run_estimator(x)
    if c is None:
        raise Skip("infeasible instance", x)
    with attach_input(x):
        again = prm.estimate_cost()
    return (ok if again == c else violation)({"source": x}, returned=summarise(c, prm), recomputed=summarise(again))


@mr("OFR-L3-04", TOOL, "L3", "ROUNDTRIP: ResourceEstimates -> dict() -> ResourceEstimates is the identity",
    NECESSARY,
    "pbc/resources/data_types.py:21-35: frozen dataclass with three documented attributes and 'dict = asdict'; "
    "dataclasses.asdict returns every field (Python documentation)")
def l3_04(rng):
    p = gen_pbc(rng, _variant(rng))
    r = pbc_wrapper(p)
    m = _mod("pbc.resources.data_types")
    with attach_input(p):
        d = r.dict()
        back = m.ResourceEstimates(**d)
    return (ok if back == r and set(d) == {"toffolis_per_step", "total_toffolis", "logical_qubits"} else violation)(
        {"source": p}, dict=d)


@mr("OFR-L3-05", TOOL, "L3", "PATH: verbose=True only prints; outputs equal verbose=False", NECESSARY,
    "Docstrings sf/df/thc compute_cost: 'verbose (bool) - do additional printing of intermediates?'; source: "
    "verbose guards print statements only (compute_cost_sf.py:209-213, df:219-228, thc:176-215)")
def l3_05(rng):
    p = gen_params(rng, _variant(rng, ("sf", "df", "thc")))
    a = run_cost(p, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):
        b = run_cost(p, verbose=True)
    return (ok if a == b else violation)({"source": p}, quiet=a, verbose=b)


@mr("OFR-L3-06", TOOL, "L3", "PATH (obs.): numpy scalar inputs give the same outputs as Python scalars",
    OBSERVATION, "Not documented: docstrings type the inputs as int/float only; plausible, not implied")
def l3_06(rng):
    import numpy as np
    p = gen_params(rng, _variant(rng))
    q = {k: (np.int64(v) if isinstance(v, int) and k != "stps" else np.float64(v) if isinstance(v, float) else v)
         for k, v in p.items()}
    a, b = run_cost(p), run_cost(q)
    return (ok if tuple(int(x) for x in a) == tuple(int(x) for x in b) else violation)(
        {"source": p, "followup": "same values as numpy scalars"}, python=a, numpy=[int(x) for x in b])


@mr("OFR-L3-07", TOOL, "L3", "PATH (obs.): the two-pass stps protocol is at a fixed point (third pass = second)",
    OBSERVATION,
    "Not documented: the tests call compute_cost twice ('a very rough estimate of the number of steps to give a "
    "more accurate number of steps'); no claim that the procedure converges after two passes")
def l3_07(rng):
    p = gen_params(rng, _variant(rng))
    p1 = dict(p, stps=20000)
    s1 = run_cost(p1)
    p2 = dict(p, stps=s1[0])
    s2 = run_cost(p2)
    s3 = run_cost(dict(p, stps=s2[0]))
    return (ok if s3 == s2 else violation)({"source": p1}, passes=[s1, s2, s3])
