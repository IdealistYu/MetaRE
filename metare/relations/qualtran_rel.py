"""Metamorphic relations for Qualtran 0.7.0 (tool = "qualtran").

Layers
------
L1  logical counting   (qualtran.resource_counting: QECGatesCost, QubitCount, GateCounts)
L2  physical mapping   (qualtran.surface_code: PhysicalCostModel and friends)
L3  interface          (determinism, presets, serialization, caches)

The specification of every relation (transformation, output relation,
preconditions, basis, tolerance) is in ``docs/mr_spec_qualtran.md``.

Conventions
-----------
* Integer counts are compared exactly; floats with relative tolerance ``RTOL``.
* Every MR body is a function ``_xxx_case(rng, fams=...)`` so that the unit
  tests can restrict the input pool when injecting faults; the registered
  ``run(rng)`` simply calls it with the default pool.
* Exceptions raised by Qualtran are *not* swallowed (the framework records them
  as ``error``), except for the documented "no decomposition" /
  "no valid factory" signals which are stated preconditions (-> ``Skip``).
"""
from __future__ import annotations

import dataclasses
import math
import random
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy

from ..core import NECESSARY, OBSERVATION, Skip, mr, ok, violation

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"qualtran.*")

import qualtran.surface_code as sc  # noqa: E402
from qualtran import (  # noqa: E402
    BloqBuilder,
    CompositeBloq,
    DecomposeNotImplementedError,
    DecomposeTypeError,
    QInt,
    QUInt,
    Register,
    Side,
)
from qualtran import resource_counting as rc  # noqa: E402
from qualtran.resource_counting import GateCounts, QECGatesCost, QubitCount  # noqa: E402
from qualtran.surface_code import beverland_et_al_model as bev  # noqa: E402
from qualtran.surface_code import gidney_fowler_model as gfm  # noqa: E402

TOOL = "qualtran"
RTOL = 1e-9

#: FifteenToOne inputs are restricted to physical_error <= P_RATIO_15TO1 * threshold
P_RATIO_15TO1 = 0.1

#: (d_X, d_Z, d_m) triples used for FifteenToOne.  Arbitrary triples (e.g. d_m = 1 with large d_Z)
#: make the first-order channel probabilities exceed 1 even at low p (see Pilot findings).
FIFTEEN_TO_ONE_CONFIGS = [(5, 3, 3), (7, 3, 3), (9, 3, 3), (9, 5, 5), (11, 5, 5), (13, 5, 5),
                          (15, 7, 7), (17, 7, 7)]

FIELDS = ("t", "toffoli", "cswap", "and_bloq", "clifford", "rotation", "measurement")
#: fields that consume magic states / are non-Clifford
MAGIC = ("t", "toffoli", "cswap", "and_bloq", "rotation")
CLIFF = ("clifford", "measurement")


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def gate_cost(bloq) -> GateCounts:
    """QECGatesCost with a fresh cache (module attribute lookup so tests can patch)."""
    return rc.get_cost_value(bloq, QECGatesCost())


def qubit_cost(bloq):
    return rc.get_cost_value(bloq, QubitCount())


def _plain(v):
    """JSON-friendly rendering of an int / sympy value."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, sympy.Basic):
        if v.is_Integer:
            return int(v)
        if v.is_number and not v.free_symbols:
            return float(v)
        return str(v)
    return repr(v)


def gc_dict(g: GateCounts) -> Dict[str, Any]:
    return {f: _plain(getattr(g, f)) for f in FIELDS}


def gc_sum(gs: Sequence[GateCounts]) -> GateCounts:
    tot = GateCounts()
    for g in gs:
        tot = tot + g
    return tot


def _same_number(a, b) -> bool:
    """Exact for ints, RTOL for anything float-like, structural for symbolic."""
    a, b = _plain(a), _plain(b)
    if isinstance(a, str) or isinstance(b, str):
        try:
            return sympy.simplify(sympy.sympify(a) - sympy.sympify(b)) == 0
        except Exception:  # noqa: BLE001
            return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=RTOL, abs_tol=0.0)


def gc_diff(a: GateCounts, b: GateCounts, fields=FIELDS) -> Dict[str, Any]:
    """Fields (restricted to ``fields``) on which two GateCounts differ."""
    out = {}
    for f in fields:
        if not _same_number(getattr(a, f), getattr(b, f)):
            out[f] = [_plain(getattr(a, f)), _plain(getattr(b, f))]
    return out


def feq(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=RTOL, abs_tol=0.0)


def fle(a: float, b: float) -> bool:
    """a <= b up to relative tolerance."""
    a, b = float(a), float(b)
    return a <= b or math.isclose(a, b, rel_tol=RTOL, abs_tol=0.0)


def _logint(rng: random.Random, lo: int, hi: int) -> int:
    """Log-uniform integer in [lo, hi]."""
    lo_, hi_ = math.log(max(lo, 1)), math.log(hi + 1)
    return max(lo, min(hi, int(math.exp(rng.uniform(lo_, hi_)))))


def _logfloat(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _size(rng: random.Random, cap: int, lo: int = 1) -> int:
    """A register width: mixture of tiny / medium / large values, bounded by cap."""
    r = rng.random()
    if r < 0.35:
        hi = min(cap, 8)
    elif r < 0.8:
        hi = min(cap, 64)
    else:
        hi = cap
    hi = max(hi, lo)
    return _logint(rng, lo, hi)


# --------------------------------------------------------------------------------------
# bloq families (input generators for L1 / L3)
# --------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Family:
    name: str
    sample: Callable[[random.Random, int], Dict[str, Any]]   # (rng, cap) -> params (JSON-able)
    build: Callable[[Dict[str, Any]], Any]                   # params -> Bloq
    size_key: Optional[str] = None       # the parameter that is a "problem size"
    symbolic: bool = False               # build() accepts a sympy symbol for size_key
    min_size: int = 1


FAMILIES: Dict[str, Family] = {}


def _fam(name, sample, build, size_key=None, symbolic=False, min_size=1):
    assert name not in FAMILIES
    FAMILIES[name] = Family(name, sample, build, size_key, symbolic, min_size)


def _fit(const, n):
    """Reduce a classical constant so that it fits in an n-bit register (n may be symbolic)."""
    return const % (1 << n) if isinstance(n, int) else const


def _coprime(k, mod):
    k = k % mod or 1
    while math.gcd(k, mod) != 1:
        k += 1
    return k


def _odd_mod(rng, n):
    """An odd modulus 3 <= mod < 2^n - 1 (n >= 3).

    mod = 2^n - 1 is excluded from the general pool because ModSub/ModNeg raise on it
    (see Pilot findings); QLT-L3-05 probes that boundary explicitly.
    """
    return rng.randrange(3, 2 ** min(n, 40) - 2) | 1


def _register_families():
    from qualtran.bloqs import arithmetic as ar
    from qualtran.bloqs import basic_gates as bg
    from qualtran.bloqs import mod_arithmetic as ma
    from qualtran.bloqs.chemistry.hubbard_model.qubitization import (
        PrepareHubbard,
        SelectHubbard,
        get_walk_operator_for_hubbard_model,
    )
    from qualtran.bloqs.data_loading.qroam_clean import QROAMClean
    from qualtran.bloqs.data_loading.qrom import QROM
    from qualtran.bloqs.data_loading.select_swap_qrom import SelectSwapQROM
    from qualtran.bloqs.mcmt import And, MultiAnd, MultiControlX, MultiTargetCNOT
    from qualtran.bloqs.phase_estimation import RectangularWindowState, TextbookQPE
    from qualtran.bloqs.qft import ApproximateQFT, QFTPhaseGradient, QFTTextBook
    from qualtran.bloqs.rotations import HammingWeightPhasing, PhaseGradientState, QvrZPow
    from qualtran.bloqs.state_preparation import StatePreparationAliasSampling
    from qualtran.bloqs.swap_network import CSwapApprox, SwapWithZero

    n_only = lambda lo=1: (lambda rng, cap: {"n": _size(rng, cap, lo)})  # noqa: E731

    # ---- arithmetic -----------------------------------------------------------------
    _fam("Add", n_only(), lambda p: ar.Add(QUInt(p["n"])), "n", True)
    _fam("AddSigned", n_only(), lambda p: ar.Add(QInt(p["n"])), "n", True)
    _fam("AddK", lambda rng, cap: {"n": _size(rng, cap), "k": rng.randrange(0, 1 << 16)},
         lambda p: ar.AddK(QUInt(p["n"]), _fit(p["k"], p["n"])), "n", True)
    _fam("CAdd", n_only(), lambda p: ar.CAdd(QUInt(p["n"])), "n", True)
    _fam("OutOfPlaceAdder", n_only(), lambda p: ar.OutOfPlaceAdder(p["n"]), "n", True)
    _fam("Subtract", n_only(), lambda p: ar.Subtract(QUInt(p["n"])), "n", True)
    _fam("Negate", n_only(2), lambda p: ar.Negate(QInt(p["n"])), "n", True, 2)
    _fam("Square", n_only(), lambda p: ar.Square(p["n"]), "n", True)
    _fam("Product", lambda rng, cap: {"n": _size(rng, cap), "m": _size(rng, cap)},
         lambda p: ar.Product(p["n"], p["m"]), "n", False)
    # Product(symbol, int) raises TypeError (Python max() on a symbol, multiplication.py:344);
    # the symbolic MR therefore uses the square case only (see Pilot findings in the spec).
    _fam("ProductSame", n_only(), lambda p: ar.Product(p["n"], p["n"]), "n", True)
    _fam("MultiplyTwoReals", n_only(2), lambda p: ar.MultiplyTwoReals(p["n"]), "n", True, 2)
    _fam("SquareRealNumber", n_only(3), lambda p: ar.SquareRealNumber(p["n"]), "n", True, 3)
    _fam("SumOfSquares", lambda rng, cap: {"n": _size(rng, cap), "k": rng.randint(1, 6)},
         lambda p: ar.SumOfSquares(p["n"], p["k"]), "n", True)
    # result register is QFxp(r, r - i): requires i_bitsize <= r_bitsize
    def scale_s(rng, cap):
        n = _size(rng, cap, 2)
        return {"n": n, "i": rng.randint(1, n)}

    _fam("ScaleIntByReal", scale_s, lambda p: ar.ScaleIntByReal(p["n"], p["i"]), "n", False, 2)
    _fam("PlusEqualProduct", lambda rng, cap: {"n": _size(rng, cap), "m": _size(rng, cap)},
         lambda p: ar.PlusEqualProduct(p["n"], p["m"], p["n"] + p["m"]), "n", False)
    _fam("ToContiguousIndex", n_only(), lambda p: ar.ToContiguousIndex(p["n"], 2 * p["n"]),
         "n", True)
    _fam("LessThanConstant", lambda rng, cap: {"n": _size(rng, cap), "c": rng.randrange(0, 1 << 12)},
         lambda p: ar.LessThanConstant(p["n"], _fit(p["c"], p["n"])), "n", True)
    _fam("LessThanEqual", lambda rng, cap: {"n": _size(rng, cap), "m": _size(rng, cap)},
         lambda p: ar.LessThanEqual(p["n"], p["m"]), "n", False)
    _fam("GreaterThan", lambda rng, cap: {"n": _size(rng, cap), "m": _size(rng, cap)},
         lambda p: ar.GreaterThan(p["n"], p["m"]), "n", False)
    _fam("LessThanEqualSame", n_only(), lambda p: ar.LessThanEqual(p["n"], p["n"]), "n", True)
    _fam("EqualsAConstant", lambda rng, cap: {"n": _size(rng, cap), "c": rng.randrange(0, 1 << 12)},
         lambda p: ar.EqualsAConstant(p["n"], _fit(p["c"], p["n"])), "n", True)
    _fam("Equals", n_only(), lambda p: ar.Equals(QUInt(p["n"])), "n", True)
    _fam("LinearDepthHalfGreaterThan", n_only(),
         lambda p: ar.LinearDepthHalfGreaterThan(QUInt(p["n"])), "n", True)
    _fam("CLinearDepthGreaterThan", n_only(),
         lambda p: ar.CLinearDepthGreaterThan(QUInt(p["n"])), "n", True)
    _fam("SingleQubitCompare", lambda rng, cap: {}, lambda p: ar.SingleQubitCompare())
    _fam("BiQubitsMixer", lambda rng, cap: {}, lambda p: ar.BiQubitsMixer())
    _fam("HammingWeightCompute", n_only(2), lambda p: ar.HammingWeightCompute(p["n"]), "n", True, 2)
    _fam("BitonicSort", lambda rng, cap: {"k": rng.choice([2, 4, 8]), "n": _size(rng, min(cap, 16))},
         lambda p: ar.BitonicSort(p["k"], p["n"]), "n", False)
    _fam("Xor", n_only(), lambda p: ar.Xor(QUInt(p["n"])), "n", True)
    _fam("XorK", lambda rng, cap: {"n": _size(rng, min(cap, 60)), "k": rng.randrange(0, 1 << 10)},
         lambda p: ar.XorK(QUInt(p["n"]), p["k"] % (1 << p["n"])), "n", False)
    _fam("BitwiseNot", n_only(), lambda p: ar.BitwiseNot(QUInt(p["n"])), "n", True)

    # ---- modular arithmetic ---------------------------------------------------------
    def mod_s(rng, cap):
        n = _size(rng, min(cap, 256), 3)
        return {"n": n, "mod": _odd_mod(rng, n), "k": rng.randrange(1, 1 << 10)}

    _fam("ModAdd", mod_s, lambda p: ma.ModAdd(p["n"], p["mod"]), "n", False, 3)
    _fam("ModAddK", mod_s, lambda p: ma.ModAddK(p["n"], p["mod"], p["k"] % p["mod"]), "n", False, 3)
    _fam("CModAddK", mod_s, lambda p: ma.CModAddK(k=p["k"] % p["mod"], mod=p["mod"], bitsize=p["n"]),
         "n", False, 3)
    _fam("ModSub", mod_s, lambda p: ma.ModSub(QUInt(p["n"]), p["mod"]), "n", False, 3)
    _fam("ModNeg", mod_s, lambda p: ma.ModNeg(QUInt(p["n"]), p["mod"]), "n", False, 3)
    _fam("ModDbl", mod_s, lambda p: ma.ModDbl(QUInt(p["n"]), p["mod"]), "n", False, 3)
    _fam("CtrlScaleModAdd", mod_s,
         lambda p: ma.CtrlScaleModAdd(k=p["k"] % p["mod"], mod=p["mod"], bitsize=p["n"]), "n", False, 3)
    _fam("CModMulK", mod_s, lambda p: ma.CModMulK(QUInt(p["n"]), k=_coprime(p["k"], p["mod"]), mod=p["mod"]),
         "n", False, 3)

    # ---- swaps, multi-controlled gates ----------------------------------------------
    _fam("CSwap", n_only(), lambda p: bg.CSwap(p["n"]), "n", True)
    _fam("CSwapApprox", n_only(), lambda p: CSwapApprox(p["n"]), "n", True)
    _fam("SwapWithZero",
         lambda rng, cap: {"sel": rng.randint(1, 4), "n": _size(rng, min(cap, 32)), "ntgt": 0},
         lambda p: SwapWithZero(p["sel"], p["n"], p["ntgt"] or (1 << p["sel"])), "n", False)
    _fam("And", lambda rng, cap: {"cv1": rng.randint(0, 1), "cv2": rng.randint(0, 1),
                                  "uncompute": rng.random() < 0.4},
         lambda p: And(p["cv1"], p["cv2"], uncompute=p["uncompute"]))
    _fam("MultiAnd", lambda rng, cap: {"cvs": [rng.randint(0, 1) for _ in range(_size(rng, min(cap, 64), 3))]},
         lambda p: MultiAnd(tuple(p["cvs"])))
    _fam("MultiControlX", lambda rng, cap: {"cvs": [rng.randint(0, 1) for _ in range(_size(rng, min(cap, 64)))]},
         lambda p: MultiControlX(tuple(p["cvs"])))
    _fam("MultiTargetCNOT", n_only(), lambda p: MultiTargetCNOT(p["n"]), "n", True)

    # ---- basic gates ----------------------------------------------------------------
    _fam("Toffoli", lambda rng, cap: {}, lambda p: bg.Toffoli())
    _fam("TGate", lambda rng, cap: {"adj": rng.random() < 0.5}, lambda p: bg.TGate(is_adjoint=p["adj"]))
    _fam("TwoBitCSwap", lambda rng, cap: {}, lambda p: bg.TwoBitCSwap())
    _cliffs = {"H": bg.Hadamard, "S": bg.SGate, "X": bg.XGate, "Z": bg.ZGate, "Y": bg.YGate,
               "CNOT": bg.CNOT, "CZ": bg.CZ, "Swap": bg.TwoBitSwap, "CY": bg.CYGate}
    _fam("Clifford", lambda rng, cap: {"g": rng.choice(sorted(_cliffs))}, lambda p: _cliffs[p["g"]]())
    _fam("CHadamard", lambda rng, cap: {}, lambda p: bg.CHadamard())
    _rots = {"Rz": bg.Rz, "Rx": bg.Rx, "Ry": bg.Ry}
    _pows = {"ZPow": bg.ZPowGate, "XPow": bg.XPowGate, "YPow": bg.YPowGate}

    def angle_s(rng, cap):
        # generic angles, plus the special (Clifford / T) angles that Qualtran reclassifies
        if rng.random() < 0.3:
            a = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, -0.25, -0.5]) * math.pi
        else:
            a = rng.uniform(-2 * math.pi, 2 * math.pi)
        return {"g": rng.choice(sorted(_rots)), "angle": a}

    def expo_s(rng, cap):
        if rng.random() < 0.3:
            e = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, -0.25, -0.5, 1.5])
        else:
            e = rng.uniform(-2, 2)
        return {"g": rng.choice(sorted(_pows)), "exponent": e}

    _fam("Rotation", angle_s, lambda p: _rots[p["g"]](p["angle"]))
    _fam("PowGate", expo_s, lambda p: _pows[p["g"]](p["exponent"]))
    _fam("CZPowGate", lambda rng, cap: {"exponent": rng.uniform(-2, 2)},
         lambda p: bg.CZPowGate(p["exponent"]))
    _fam("CRz", lambda rng, cap: {"angle": rng.uniform(-6, 6)}, lambda p: bg.CRz(p["angle"]))

    # ---- data loading ---------------------------------------------------------------
    def data_s(rng, cap):
        n = _size(rng, min(cap * 8, 300), 2)
        return {"n": n, "bits": rng.randint(1, 12), "dseed": rng.randrange(1 << 30)}

    def _data(p):
        r = random.Random(p["dseed"])
        return np.array([r.randrange(0, 1 << p["bits"]) for _ in range(p["n"])])

    _fam("QROM", data_s, lambda p: QROM.build_from_data(_data(p)), "n", False, 2)
    _fam("SelectSwapQROM", data_s, lambda p: SelectSwapQROM.build_from_data(_data(p)), "n", False, 2)
    _fam("QROAMClean", data_s, lambda p: QROAMClean.build_from_data(_data(p)), "n", False, 2)
    bs_s = lambda rng, cap: {"n": _size(rng, cap * 64, 2), "bits": rng.randint(1, 32)}  # noqa: E731
    _fam("QROM_bitsize", bs_s, lambda p: QROM.build_from_bitsize((p["n"],), (p["bits"],)), "n", True, 2)
    _fam("SelectSwapQROM_bitsize", bs_s,
         lambda p: SelectSwapQROM.build_from_bitsize((p["n"],), (p["bits"],)), "n", True, 2)
    _fam("QROAMClean_bitsize", bs_s,
         lambda p: QROAMClean.build_from_bitsize((p["n"],), (p["bits"],)), "n", True, 2)

    # ---- QFT / rotations ------------------------------------------------------------
    _fam("QFTTextBook", lambda rng, cap: {"n": _size(rng, min(cap, 48)), "rev": rng.random() < 0.5},
         lambda p: QFTTextBook(p["n"], with_reverse=p["rev"]), "n", False)
    _fam("QFTPhaseGradient", lambda rng, cap: {"n": _size(rng, min(cap, 48)), "rev": rng.random() < 0.5},
         lambda p: QFTPhaseGradient(p["n"], with_reverse=p["rev"]), "n", False)
    _fam("ApproximateQFT", lambda rng, cap: {"n": _size(rng, min(cap, 48), 2), "rev": rng.random() < 0.5},
         lambda p: ApproximateQFT(p["n"], with_reverse=p["rev"]), "n", False, 2)
    _fam("PhaseGradientState", lambda rng, cap: {"n": _size(rng, min(cap, 64))},
         lambda p: PhaseGradientState(p["n"]), "n", False)
    _fam("QvrZPow", lambda rng, cap: {"n": _size(rng, min(cap, 32)), "gamma": rng.uniform(0.05, 2.0),
                                      "eps": _logfloat(rng, 1e-12, 1e-2)},
         lambda p: QvrZPow.from_bitsize(p["n"], p["gamma"], eps=p["eps"]), "n", False)
    _fam("HammingWeightPhasing", lambda rng, cap: {"n": _size(rng, min(cap, 64), 2), "exponent": rng.uniform(-1, 1)},
         lambda p: HammingWeightPhasing(p["n"], p["exponent"]), "n", False, 2)

    # ---- chemistry / block encodings / state preparation ---------------------------
    # Qualtran documents "Currently only supports the case where x_dim=y_dim" -> square lattices only.
    hub_s = lambda rng, cap: {"x": rng.randint(2, min(cap, 4)),  # noqa: E731
                              "t": rng.choice([1, 2]), "u": rng.choice([2, 4, 8])}
    _fam("SelectHubbard", hub_s, lambda p: SelectHubbard(p["x"], p["x"]), "x", False, 2)
    _fam("PrepareHubbard", hub_s, lambda p: PrepareHubbard(p["x"], p["x"], t=p["t"], u=p["u"]),
         "x", False, 2)
    _fam("HubbardWalk", hub_s,
         lambda p: get_walk_operator_for_hubbard_model(p["x"], p["x"], p["t"], p["u"]), "x", False, 2)

    def alias_s(rng, cap):
        return {"n": _size(rng, min(cap * 4, 200), 2), "pseed": rng.randrange(1 << 30),
                "precision": _logfloat(rng, 1e-8, 1e-1)}

    def alias_b(p):
        r = random.Random(p["pseed"])
        return StatePreparationAliasSampling.from_probabilities(
            [r.uniform(0.01, 1.0) for _ in range(p["n"])], precision=p["precision"])

    _fam("AliasSampling", alias_s, alias_b, "n", False, 2)
    _fam("AliasSampling_ncoeff",
         lambda rng, cap: {"n": _size(rng, cap * 64, 2), "precision": _logfloat(rng, 1e-8, 1e-1)},
         lambda p: StatePreparationAliasSampling.from_n_coeff(p["n"], 1.0, precision=p["precision"]),
         "n", True, 2)
    _fam("TextbookQPE", lambda rng, cap: {"n": rng.randint(1, min(cap, 6)), "exponent": rng.uniform(0.01, 0.99)},
         lambda p: TextbookQPE(bg.ZPowGate(p["exponent"]), RectangularWindowState(p["n"])), "n", False)


_register_families()

ALL_FAMS: List[str] = sorted(FAMILIES)
SIZED_FAMS: List[str] = sorted(n for n, f in FAMILIES.items() if f.size_key)
SYMBOLIC_FAMS: List[str] = sorted(n for n, f in FAMILIES.items() if f.symbolic)


#: descriptions of the inputs drawn by the MR body that is currently running; attached to any
#: exception that escapes the body so that `error` records are reproducible (see `_guard`).
_TRACE: List[Any] = []


def _guard(case: Callable, rng: random.Random, **kw):
    """Run an MR body; if the tool raises, attach the inputs drawn so far and re-raise."""
    del _TRACE[:]
    try:
        return case(rng, **kw)
    except Skip as s:
        if not s.inp:
            s.inp = {"drawn": list(_TRACE)}
        raise
    except BaseException as e:  # noqa: BLE001 - re-raised unchanged
        if not hasattr(e, "metare_input"):
            try:
                e.metare_input = {"drawn": list(_TRACE)}
            except Exception:  # noqa: BLE001
                pass
        raise


def draw(rng: random.Random, fams: Optional[Sequence[str]] = None, cap: int = 2048):
    """Draw (description, bloq). The description is JSON-serialisable and reproduces the bloq."""
    name = rng.choice(list(fams or ALL_FAMS))
    fam = FAMILIES[name]
    params = fam.sample(rng, cap)
    desc = {"family": name, "params": params}
    _TRACE.append(desc)
    return desc, fam.build(params)


def rebuild(desc: Dict[str, Any]):
    """Re-create a bloq from its description (used by reproduction scripts and tests)."""
    return FAMILIES[desc["family"]].build(desc["params"])


def compose(items: Sequence[Tuple[Any, int]]) -> CompositeBloq:
    """Build one CompositeBloq containing every (bloq, reps).

    Each bloq acts on its own fresh registers.  A bloq with reps > 1 (only used
    when all its registers are THRU) is applied reps times in series on the same
    wires.
    """
    bb = BloqBuilder()
    outs = {}
    for i, (b, reps) in enumerate(items):
        wires = {}
        for reg in b.signature.lefts():
            wires[reg.name] = bb.add_register(
                Register(f"b{i}_{reg.name}", reg.dtype, reg.shape, side=Side.LEFT))
        for _ in range(reps):
            wires = bb.add_d(b, **wires)
        for reg in b.signature.rights():
            outs[f"b{i}_out_{reg.name}"] = wires[reg.name]
    return bb.finalize(**outs)


def _all_thru(b) -> bool:
    return all(reg.side == Side.THRU for reg in b.signature)


# --------------------------------------------------------------------------------------
# L1  logical counting
# --------------------------------------------------------------------------------------
def _draw_composition(rng, fams, cap):
    k = rng.randint(1, 6)
    descs, items = [], []
    for _ in range(k):
        d, b = draw(rng, fams, cap)
        reps = rng.randint(2, 4) if (_all_thru(b) and rng.random() < 0.3) else 1
        d = dict(d, reps=reps)
        descs.append(d)
        items.append((b, reps))
    return {"parts": descs}, items


def _additivity_case(rng, fams=None):
    inp, items = _draw_composition(rng, fams, cap=512)
    parts = [gate_cost(b) for b, _ in items]
    expected = gc_sum([g * r for g, (_, r) in zip(parts, items)])
    actual = gate_cost(compose(items))
    d = gc_diff(expected, actual)
    if d:
        return violation(inp, diff_expected_actual=d, expected=gc_dict(expected), actual=gc_dict(actual))
    return ok(inp, total=gc_dict(actual))


@mr("QLT-L1-01", TOOL, "L1", "Composition additivity of QECGatesCost", NECESSARY,
    "CompositeBloq.build_call_graph counts every sub-bloq instance (_infra/composite_bloq.py:265-272); "
    "QECGatesCost.compute recursive case sums n_times_called * callee_cost "
    "(resource_counting/_bloq_counts.py:387-394); GateCounts.__add__/__mul__ are field-wise (:141-164).")
def qlt_l1_01(rng):
    return _guard(_additivity_case, rng)


def _qubit_bounds_case(rng, fams=None):
    inp, items = _draw_composition(rng, fams, cap=24)
    qs = [int(qubit_cost(b)) for b, _ in items]
    q = int(qubit_cost(compose(items)))
    det = dict(parts=qs, composite=q)
    if not (max(qs) <= q <= sum(qs)):
        return violation(inp, **det)
    return ok(inp, **det)


@mr("QLT-L1-02", TOOL, "L1", "QubitCount of a composition lies in [max_i q_i, sum_i q_i]", NECESSARY,
    "QubitCount docstring: sub-bloqs are executed sequentially; width at a sub-bloq is its own QubitCount "
    "plus bystander wires; result is the max over time points (resource_counting/_qubit_counts.py:39-76, "
    "80-103, 115-117). Bystander wires of part j are bounded by its signature size <= q_j.")
def qlt_l1_02(rng):
    return _guard(_qubit_bounds_case, rng)


def _decompose(b, inp):
    try:
        return b.decompose_bloq()
    except (DecomposeNotImplementedError, DecomposeTypeError) as e:
        raise Skip(f"no decomposition: {type(e).__name__}", inp)


def _decomp_case(rng, fams=None, fields=MAGIC):
    inp, b = draw(rng, fams, cap=24)
    cb = _decompose(b, inp)
    inp = dict(inp, call_graph_annotated=not type(b).build_call_graph.__qualname__.startswith("Bloq."))
    top, dec = gate_cost(b), gate_cost(cb)
    d = gc_diff(top, dec, fields)
    if d:
        return violation(inp, diff_bloq_decomposed=d, bloq=gc_dict(top), decomposed=gc_dict(dec))
    return ok(inp, bloq=gc_dict(top))


@mr("QLT-L1-03", TOOL, "L1",
    "Hierarchical vs one-level-decomposed bloq: equal non-Clifford counts", NECESSARY,
    "Bloq.build_call_graph docstring: 'must return a set of (bloq, n) tuples where bloq is called n times in "
    "the decomposition' (_infra/bloq.py:396-413); qualtran.testing.assert_equivalent_bloq_example_counts "
    "treats a disagreement between annotated and decomposition-derived counts as FAIL (testing.py:444-515). "
    "Restricted to t/toffoli/cswap/and_bloq/rotation, whose leaf classification does not depend on the "
    "level at which a bloq is counted.")
def qlt_l1_03(rng):
    return _guard(_decomp_case, rng, fields=MAGIC)


@mr("QLT-L1-04", TOOL, "L1",
    "Hierarchical vs one-level-decomposed bloq: equal Clifford and measurement counts", OBSERVATION,
    "Same contract as QLT-L1-03, but Qualtran documents that Clifford accounting is not decomposition-"
    "invariant: MultiTargetCNOT is counted as one Clifford instead of its decomposition "
    "(_bloq_counts.py:363-369, TODO issue #1318) and library tests use the ignore_cliffords generalizer. "
    "Hence not a bug oracle.")
def qlt_l1_04(rng):
    return _guard(_decomp_case, rng, fields=CLIFF)


def _subs_value(expr, sym, k):
    v = sympy.sympify(expr).subs(sym, k)
    v = sympy.simplify(v) if v.free_symbols else v
    if v.free_symbols:
        return str(v)
    if v.is_Integer:
        return int(v)
    f = float(v)
    return f


def _symbolic_case(rng, fams=None):
    name = rng.choice(list(fams or SYMBOLIC_FAMS))
    fam = FAMILIES[name]
    params = fam.sample(rng, 512)
    k = max(params[fam.size_key], fam.min_size)
    params[fam.size_key] = k
    for const in ("k", "c"):  # classical constants must be identical in both builds
        if const in params:
            params[const] %= 1 << k
    inp = {"family": name, "params": params, "size_key": fam.size_key}
    _TRACE.append(inp)
    n = sympy.Symbol("n", positive=True, integer=True)
    sym_bloq = fam.build(dict(params, **{fam.size_key: n}))
    con_bloq = fam.build(params)
    sg, cg = gate_cost(sym_bloq), gate_cost(con_bloq)
    diff, cliff_diff = {}, {}
    for f in FIELDS:
        sv, cv = _subs_value(getattr(sg, f), n, k), _plain(getattr(cg, f))
        if not _same_number(sv, cv):
            (diff if f in MAGIC else cliff_diff)[f] = {
                "symbolic_expr": str(getattr(sg, f)), "symbolic_at_k": sv, "concrete": cv}
    if diff:
        return violation(inp, diff=diff, clifford_diff=cliff_diff)
    return ok(inp, concrete=gc_dict(cg), clifford_diff=cliff_diff)


@mr("QLT-L1-05", TOOL, "L1",
    "Symbolic non-Clifford counts evaluated at n=k equal those of the bloq built with n=k", OBSERVATION,
    "Bloq attributes are documented as SymbolicInt and the cost of bloq(n) is meant to describe the same "
    "family, but Qualtran has no documented guarantee that the symbolic branch (taken when "
    "is_symbolic(...) is true) is exact rather than a simplified/leading-order expression. "
    "Hence a consistency observation, not a bug oracle.")
def qlt_l1_05(rng):
    return _guard(_symbolic_case, rng)


def _monotone_case(rng, fams=None):
    name = rng.choice(list(fams or SIZED_FAMS))
    fam = FAMILIES[name]
    params = fam.sample(rng, 512)
    k = max(params[fam.size_key], fam.min_size)
    delta = rng.choice([1, 1, 1, 2, 3, 8, 64])
    p1, p2 = dict(params, **{fam.size_key: k}), dict(params, **{fam.size_key: k + delta})
    if name in ("SelectHubbard", "PrepareHubbard", "HubbardWalk", "TextbookQPE"):
        p2[fam.size_key] = k + 1  # expensive call graphs: smallest step only
    _TRACE.append(p1)
    inp = {"family": name, "params": p1, "size_key": fam.size_key, "larger": p2[fam.size_key]}
    g1, g2 = gate_cost(fam.build(p1)), gate_cost(fam.build(p2))
    dec = {f: [_plain(getattr(g1, f)), _plain(getattr(g2, f))] for f in MAGIC
           if getattr(g2, f) < getattr(g1, f)}
    t1, t2 = g1.total_t_count(), g2.total_t_count()
    if t2 < t1:
        return violation(inp, total_t=[_plain(t1), _plain(t2)], decreased_fields=dec)
    return ok(inp, total_t=[_plain(t1), _plain(t2)], decreased_fields=dec)


@mr("QLT-L1-06", TOOL, "L1", "Total T count does not decrease when the size parameter grows", OBSERVATION,
    "Plausible for arithmetic/data-loading constructions but not stated by Qualtran; constructions with "
    "discrete internal optimisation (e.g. QROAM block size, alias-sampling precision bits) may legitimately "
    "be non-monotone.")
def qlt_l1_06(rng):
    return _guard(_monotone_case, rng)


def _rand_counts(rng, hi=10 ** 12, sparse=0.3) -> GateCounts:
    vals = {f: (0 if rng.random() < sparse else _logint(rng, 1, hi)) for f in FIELDS}
    return GateCounts(**vals)


def _tc_tuple(tc):
    return (tc.t, tc.clifford, tc.rotations)


def _algebra_case(rng, fams=None):
    a, b = _rand_counts(rng), _rand_counts(rng)
    k = _logint(rng, 0, 10 ** 6) if rng.random() < 0.9 else 0
    kw = dict(ts_per_toffoli=rng.randint(1, 8), ts_per_cswap=rng.randint(1, 8),
              ts_per_and_bloq=rng.randint(1, 8), ts_per_rotation=rng.randint(1, 60))
    inp = {"a": gc_dict(a), "b": gc_dict(b), "k": k, "t_weights": kw}
    bad = {}
    s = a + b
    # ring-like structure of GateCounts
    if gc_diff(s, b + a):
        bad["add_commutes"] = True
    if gc_diff(a + GateCounts(), a):
        bad["add_zero"] = True
    if gc_diff(a * k, k * a):
        bad["mul_commutes"] = True
    if gc_diff(s * k, a * k + b * k):
        bad["mul_distributes"] = [gc_dict(s * k), gc_dict(a * k + b * k)]
    if gc_diff(a * 1, a) or gc_diff(a * 0, GateCounts()):
        bad["mul_identity_zero"] = True
    for f in FIELDS:
        if getattr(s, f) != getattr(a, f) + getattr(b, f):
            bad[f"add_field_{f}"] = [_plain(getattr(s, f)), _plain(getattr(a, f) + getattr(b, f))]
    # linear summaries
    for label, kwargs in (("default", {}), ("custom", kw)):
        if s.total_t_count(**kwargs) != a.total_t_count(**kwargs) + b.total_t_count(**kwargs):
            bad[f"total_t_count_additive_{label}"] = True
        if (a * k).total_t_count(**kwargs) != k * a.total_t_count(**kwargs):
            bad[f"total_t_count_homogeneous_{label}"] = True
    r = kw["ts_per_rotation"]
    for key in ("n_t", "n_ccz"):
        if s.total_t_and_ccz_count(r)[key] != a.total_t_and_ccz_count(r)[key] + b.total_t_and_ccz_count(r)[key]:
            bad[f"t_and_ccz_additive_{key}"] = True
        if (a * k).total_t_and_ccz_count(r)[key] != k * a.total_t_and_ccz_count(r)[key]:
            bad[f"t_and_ccz_homogeneous_{key}"] = True
    for key in ("meas", "R", "T", "Tof", "D_R"):
        if s.total_beverland_count()[key] != a.total_beverland_count()[key] + b.total_beverland_count()[key]:
            bad[f"beverland_additive_{key}"] = True
    ta, tb, ts_ = (_tc_tuple(x.to_legacy_t_complexity()) for x in (a, b, s))
    if ts_ != tuple(x + y for x, y in zip(ta, tb)):
        bad["legacy_t_complexity_additive"] = [ts_, ta, tb]
    import attrs
    a_tof, b_tof = attrs.evolve(a, t=0, rotation=0), attrs.evolve(b, t=0, rotation=0)
    if (a_tof + b_tof).total_toffoli_only() != a_tof.total_toffoli_only() + b_tof.total_toffoli_only():
        bad["toffoli_only_additive"] = True
    # asdict drops exactly the zero fields
    if a.asdict() != {f: getattr(a, f) for f in FIELDS if getattr(a, f) != 0}:
        bad["asdict"] = a.asdict()
    if bad:
        return violation(inp, failed=bad)
    return ok(inp)


@mr("QLT-L1-07", TOOL, "L1", "GateCounts algebra: +, * and all derived totals are linear", NECESSARY,
    "GateCounts.__add__/__mul__/__rmul__ are field-wise (_bloq_counts.py:141-167); total_t_count (:186-207), "
    "total_t_and_ccz_count (:209-212), total_toffoli_only (:214-220), to_legacy_t_complexity (:222-258) and "
    "total_beverland_count (:260-283) are fixed linear forms of the fields; asdict (:175-184) drops zeros.")
def qlt_l1_07(rng):
    return _guard(_algebra_case, rng)


def _views_case(rng, fams=None):
    import attrs
    a = _rand_counts(rng)
    inp = {"a": gc_dict(a)}
    bad = {}
    tc = a.total_t_and_ccz_count()
    if a.total_t_count() != tc["n_t"] + 4 * tc["n_ccz"]:
        bad["total_t_vs_t_and_ccz"] = [a.total_t_count(), tc]
    bv = a.total_beverland_count()
    if bv["Tof"] != tc["n_ccz"] or bv["T"] != a.t or bv["R"] != a.rotation or bv["D_R"] != a.rotation \
            or bv["meas"] != a.measurement:
        bad["beverland_vs_fields"] = {k: _plain(v) for k, v in bv.items()}
    leg = a.to_legacy_t_complexity(ts_per_cswap=4)
    if leg.t != a.total_t_count(ts_per_rotation=0) or leg.rotations != a.rotation:
        bad["legacy_vs_total_t"] = [leg.t, a.total_t_count(ts_per_rotation=0)]
    a_tof = attrs.evolve(a, t=0, rotation=0)
    if a_tof.total_toffoli_only() != a_tof.total_t_and_ccz_count()["n_ccz"] \
            or 4 * a_tof.total_toffoli_only() != a_tof.total_t_count():
        bad["toffoli_only_vs_ccz"] = True
    if bad:
        return violation(inp, failed=bad)
    return ok(inp)


@mr("QLT-L1-08", TOOL, "L1", "Different GateCounts summaries of the same counts agree", NECESSARY,
    "With default weights total_t_count = t + 4(toffoli+cswap+and_bloq) + 11 rotation (_bloq_counts.py:186-207) "
    "and total_t_and_ccz_count gives n_t = t + 11 rotation, n_ccz = toffoli+cswap+and_bloq (:209-212); "
    "total_beverland_count 'Tof' is the same sum (:276); to_legacy_t_complexity(ts_per_cswap=4).t is the "
    "same linear form without rotations (:248-252); total_toffoli_only is n_ccz when t=rotation=0 (:214-220).")
def qlt_l1_08(rng):
    return _guard(_views_case, rng)


def _power_case(rng, fams=None):
    from qualtran.bloqs.basic_gates.power import Power
    pool = [n for n in (fams or ALL_FAMS)]
    for _ in range(50):
        inp, b = draw(rng, pool, cap=512)
        if _all_thru(b):
            break
    else:
        raise Skip("no all-THRU bloq drawn", {})
    k = _logint(rng, 1, 10 ** 6)
    inp = dict(inp, power=k)
    base, powd = gate_cost(b), gate_cost(Power(b, k))
    d = gc_diff(base * k, powd)
    if d:
        return violation(inp, diff_expected_actual=d, base=gc_dict(base), power_cost=gc_dict(powd))
    return ok(inp, power_cost=gc_dict(powd))


@mr("QLT-L1-09", TOOL, "L1", "cost(Power(bloq, k)) = k * cost(bloq)", NECESSARY,
    "Power docstring: 'Wrapper that repeats a bloq k times'; Power.build_call_graph returns {bloq: power} "
    "(bloqs/basic_gates/power.py); QECGatesCost recursion multiplies callee cost by the call count "
    "(_bloq_counts.py:387-394).")
def qlt_l1_09(rng):
    return _guard(_power_case, rng)


def _adjoint_case(rng, fams=None):
    inp, b = draw(rng, fams, cap=512)
    g, ga = gate_cost(b), gate_cost(b.adjoint())
    d = gc_diff(g, ga, MAGIC)
    if d:
        return violation(inp, diff_bloq_adjoint=d, bloq=gc_dict(g), adjoint=gc_dict(ga))
    return ok(inp, bloq=gc_dict(g))


@mr("QLT-L1-10", TOOL, "L1", "Adjoint preserves non-Clifford counts", OBSERVATION,
    "Not guaranteed: And(uncompute=True) is implemented by measurement and costs no magic states "
    "(_bloq_counts.py:348-352), so any bloq whose (un)computation uses And is cheaper/more expensive "
    "than its adjoint by design.")
def qlt_l1_10(rng):
    return _guard(_adjoint_case, rng)


def _is_count(v) -> bool:
    v = _plain(v)
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _nonneg_case(rng, fams=None):
    inp, b = draw(rng, fams, cap=2048)
    g = gate_cost(b)
    bad = {f: _plain(getattr(g, f)) for f in FIELDS if not _is_count(getattr(g, f))}
    if bad:
        return violation(inp, not_a_count=bad, gate_counts=gc_dict(g))
    return ok(inp, gate_counts=gc_dict(g))


@mr("QLT-L1-11", TOOL, "L1", "Gate counts of a concrete bloq are non-negative integers", NECESSARY,
    "GateCounts is 'a data class of counts of the typical target gates in a compilation' "
    "(_bloq_counts.py:126-139); a count of gate applications of a fully concrete bloq is a non-negative "
    "integer.")
def qlt_l1_11(rng):
    return _guard(_nonneg_case, rng)


# --------------------------------------------------------------------------------------
# L2  physical mapping: input generators
# --------------------------------------------------------------------------------------
def _rand_algo_counts(rng) -> GateCounts:
    hi = 10 ** rng.randint(2, 12)
    g = _rand_counts(rng, hi=hi, sparse=0.35)
    if g.total_t_count() == 0:  # at least one magic state
        import attrs
        g = attrs.evolve(g, **{rng.choice(MAGIC): _logint(rng, 1, hi)})
    return g


def _rand_qec(rng):
    r = rng.random()
    if r < 0.35:
        return {"preset": "gidney_fowler"}, sc.QECScheme.make_gidney_fowler()
    if r < 0.7:
        return {"preset": "beverland_et_al"}, sc.QECScheme.make_beverland_et_al()
    a, th = _logfloat(rng, 0.01, 0.5), _logfloat(rng, 5e-3, 2e-2)
    return {"error_rate_scaler": a, "error_rate_threshold": th}, sc.QECScheme(a, th)


def _build_qec(d):
    if d.get("preset") == "gidney_fowler":
        return sc.QECScheme.make_gidney_fowler()
    if d.get("preset") == "beverland_et_al":
        return sc.QECScheme.make_beverland_et_al()
    return sc.QECScheme(d["error_rate_scaler"], d["error_rate_threshold"])


def _threshold(qec_desc):
    return qec_desc.get("error_rate_threshold", 0.01)


def _rand_data_block_desc(rng, kinds=("simple", "compact", "intermediate", "fast")):
    kind = rng.choice(kinds)
    d = {"kind": kind, "data_d": 2 * rng.randint(1, 30) + 1}
    if kind == "simple":
        d["routing_overhead"] = rng.choice([0.5, 0.5, 0.0, 0.25, 1.0, round(rng.uniform(0, 2), 3)])
    return d


def _build_data_block(d):
    k = d["kind"]
    if k == "simple":
        return sc.SimpleDataBlock(data_d=d["data_d"], routing_overhead=d["routing_overhead"])
    return {"compact": sc.CompactDataBlock, "intermediate": sc.IntermediateDataBlock,
            "fast": sc.FastDataBlock}[k](data_d=d["data_d"])


def _rand_factory_desc(rng, kinds=("ccz2t", "ccz2t", "multi", "15to1")):
    kind = rng.choice(kinds)
    if kind in ("ccz2t", "multi"):
        l1 = 2 * rng.randint(2, 12) + 1
        l2 = l1 + 2 * rng.randint(1, 10)
        d = {"kind": kind, "l1": l1, "l2": l2}
        if kind == "multi":
            d["n_factories"] = rng.randint(1, 8)
        return d
    dx, dz, dm = rng.choice(FIFTEEN_TO_ONE_CONFIGS)
    return {"kind": "15to1", "d_X": dx, "d_Z": dz, "d_m": dm}


def _build_factory(d):
    if d["kind"] == "15to1":
        return sc.FifteenToOne(d["d_X"], d["d_Z"], d["d_m"])
    base = sc.CCZ2TFactory(distillation_l1_d=d["l1"], distillation_l2_d=d["l2"])
    if d["kind"] == "multi":
        return sc.MultiFactory(base_factory=base, n_factories=d["n_factories"])
    return base


def _rand_setup(rng, factory_kinds=("ccz2t", "ccz2t", "multi", "15to1"), max_p_ratio=0.9):
    """A random physical-cost-model configuration + algorithm, as a JSON description."""
    qec_d, _ = _rand_qec(rng)
    fac = _rand_factory_desc(rng, factory_kinds)
    if fac["kind"] == "15to1":
        # FifteenToOne builds noise channels from first-order error formulas that leave [0, 1]
        # for p close to threshold or a large prefactor (cirq raises / NaN); stay in the
        # low-error regime with the two preset QEC schemes.
        max_p_ratio = min(max_p_ratio, P_RATIO_15TO1)
        qec_d = {"preset": rng.choice(["gidney_fowler", "beverland_et_al"])}
    th = _threshold(qec_d)
    p = _logfloat(rng, 1e-6, max_p_ratio * th)
    g = _rand_algo_counts(rng)
    return {
        "qec": qec_d,
        "physical_error": p,
        "cycle_time_us": _logfloat(rng, 1e-2, 1e4),
        "data_block": _rand_data_block_desc(rng),
        "factory": fac,
        "n_algo_qubits": _logint(rng, 1, 10 ** 6),
        "gates": gc_dict(g),
    }


def build_model(s) -> "sc.PhysicalCostModel":
    return sc.PhysicalCostModel(
        physical_params=sc.PhysicalParameters(physical_error=s["physical_error"],
                                              cycle_time_us=s["cycle_time_us"]),
        data_block=_build_data_block(s["data_block"]),
        factory=_build_factory(s["factory"]),
        qec_scheme=_build_qec(s["qec"]),
    )


def build_algo(s) -> "sc.AlgorithmSummary":
    return sc.AlgorithmSummary(n_algo_qubits=s["n_algo_qubits"], n_logical_gates=GateCounts(**s["gates"]))


def phys(s) -> Dict[str, Any]:
    """Run the PhysicalCostModel described by s; returns plain numbers."""
    _TRACE.append(s)
    model, algo = build_model(s), build_algo(s)
    return {
        "n_cycles": int(model.n_cycles(algo)),
        "n_phys_qubits": int(model.n_phys_qubits(algo)),
        "error": float(model.error(algo)),
        "duration_hr": float(model.duration_hr(algo)),
    }


def _factory_qubits(s) -> int:
    return int(_build_factory(s["factory"]).n_physical_qubits())


def _verdict(inp, bad, **detail):
    if bad:
        return violation(inp, failed=bad, **detail)
    return ok(inp, **detail)


# --------------------------------------------------------------------------------------
# L2  relations
# --------------------------------------------------------------------------------------
def _data_d_case(rng, fams=None):
    s1 = _rand_setup(rng, max_p_ratio=0.5)
    d1 = s1["data_block"]["data_d"]
    d2 = d1 + 2 * rng.randint(1, 6)
    s2 = dict(s1, data_block=dict(s1["data_block"], data_d=d2))
    r1, r2 = phys(s1), phys(s2)
    fq = _factory_qubits(s1)
    bad = {}
    if (r2["n_phys_qubits"] - fq) * d1 ** 2 != (r1["n_phys_qubits"] - fq) * d2 ** 2:
        bad["data_qubits_scale_as_d_squared"] = True
    if r2["n_phys_qubits"] < r1["n_phys_qubits"]:
        bad["qubits_decreased"] = True
    if r2["n_cycles"] < r1["n_cycles"]:
        bad["cycles_decreased"] = True
    if not fle(r2["error"], r1["error"]):
        bad["error_increased"] = True
    return _verdict(dict(s1, data_d_followup=d2), bad, source=r1, followup=r2, factory_qubits=fq)


@mr("QLT-L2-01", TOOL, "L2",
    "Larger data code distance: error not larger, qubits/cycles not smaller, data qubits scale as d^2", NECESSARY,
    "DataBlock.n_physical_qubits = 2 d^2 n_tiles (surface_code/data_block.py:101-104); DataBlock.n_cycles = "
    "d * n_steps (:96-99) and PhysicalCostModel takes max with the d-independent factory cycles "
    "(physical_cost_model.py:93-101); data_error = n_tiles * n_cycles * a (p/p*)^((d+1)/2) "
    "(data_block.py:106-112, qec_scheme.py:68-70). For p/p* <= 0.5 and d >= 3 the factor "
    "(d'/d)(p/p*)^((d'-d)/2) < 1, and the factory error does not depend on data_d.")
def qlt_l2_01(rng):
    return _guard(_data_d_case, rng)


def _phys_err_case(rng, fams=None, factory_kinds=("ccz2t", "ccz2t", "multi")):
    s1 = _rand_setup(rng, factory_kinds=factory_kinds, max_p_ratio=0.8)
    th = _threshold(s1["qec"])
    p1 = s1["physical_error"]
    cap = (P_RATIO_15TO1 if factory_kinds == ("15to1",) else 0.95) * th
    p2 = min(p1 * _logfloat(rng, 1.01, 100.0), cap)
    if not p2 > p1:
        raise Skip("source error rate already at the upper end of the sampled range", s1)
    s2 = dict(s1, physical_error=p2)
    r1, r2 = phys(s1), phys(s2)
    bad = {}
    if r2["n_phys_qubits"] != r1["n_phys_qubits"]:
        bad["qubits_changed"] = True
    if factory_kinds != ("15to1",):
        if r2["n_cycles"] != r1["n_cycles"] or not feq(r2["duration_hr"], r1["duration_hr"]):
            bad["time_changed"] = True
    elif r2["n_cycles"] < r1["n_cycles"]:
        bad["cycles_decreased"] = True
    if not fle(r1["error"], r2["error"]):
        bad["error_decreased"] = True
    return _verdict(dict(s1, physical_error_followup=p2), bad, source=r1, followup=r2)


@mr("QLT-L2-02", TOOL, "L2",
    "Worse physical error rate (CCZ2T factories): error not smaller, qubits and duration unchanged", NECESSARY,
    "LogicalErrorModel(d) = a (p/p*)^((d+1)/2) is increasing in p (qec_scheme.py:68-70); every term of "
    "CCZ2TFactory.l2_error is a positive-coefficient polynomial in p and LogicalErrorModel values "
    "(ccz2t_factory.py:47-125); CCZ2TFactory.n_cycles / n_physical_qubits, MultiFactory and all DataBlock "
    "size/time methods do not read the error model (ccz2t_factory.py:131-157, data_block.py:85-104).")
def qlt_l2_02(rng):
    return _guard(_phys_err_case, rng)


@mr("QLT-L2-03", TOOL, "L2",
    "Worse physical error rate (15-to-1 factory): error and cycles not smaller, qubits unchanged", OBSERVATION,
    "FifteenToOne obtains p_fail and p_out from a density-matrix simulation of the noisy distillation "
    "circuit (fifteen_to_one_factory.py:56-104); monotonicity in p is expected physically but is not derivable "
    "from a closed-form expression in the source.")
def qlt_l2_03(rng):
    return _guard(_phys_err_case, rng, factory_kinds=("15to1",))


def _cycle_time_case(rng, fams=None):
    s1 = _rand_setup(rng)
    k = rng.choice([2.0, 10.0, 0.5, 1000.0, _logfloat(rng, 1e-3, 1e3)])
    s2 = dict(s1, cycle_time_us=s1["cycle_time_us"] * k)
    r1, r2 = phys(s1), phys(s2)
    bad = {}
    if not feq(r2["duration_hr"], k * r1["duration_hr"]):
        bad["duration_not_scaled"] = [r2["duration_hr"], k * r1["duration_hr"]]
    if r2["n_phys_qubits"] != r1["n_phys_qubits"] or r2["n_cycles"] != r1["n_cycles"]:
        bad["qubits_or_cycles_changed"] = True
    if not feq(r2["error"], r1["error"]):
        bad["error_changed"] = True
    return _verdict(dict(s1, k=k), bad, source=r1, followup=r2)


@mr("QLT-L2-04", TOOL, "L2", "Cycle time times k: duration times k; qubits, cycles and error unchanged", NECESSARY,
    "PhysicalCostModel.duration_hr = cycle_time_us * n_cycles / 3.6e9 (physical_cost_model.py:127-132); "
    "cycle_time_us is read nowhere else in _get_physical_cost_base_quantities (:90-120).")
def qlt_l2_04(rng):
    return _guard(_cycle_time_case, rng)


def _growth_case(rng, fams=None):
    s1 = _rand_setup(rng)
    g1 = GateCounts(**s1["gates"])
    delta = _rand_counts(rng, hi=max(10, 10 * max(s1["gates"].values())), sparse=0.5)
    dq = rng.choice([0, 0, 1, _logint(rng, 1, 10 ** 5)])
    s2 = dict(s1, gates=gc_dict(g1 + delta), n_algo_qubits=s1["n_algo_qubits"] + dq)
    r1, r2 = phys(s1), phys(s2)
    bad = {}
    for key in ("n_cycles", "n_phys_qubits"):
        if r2[key] < r1[key]:
            bad[f"{key}_decreased"] = True
    if not fle(r1["duration_hr"], r2["duration_hr"]):
        bad["duration_decreased"] = True
    if not fle(r1["error"], r2["error"]):
        bad["error_decreased"] = True
    return _verdict(dict(s1, delta_gates=gc_dict(delta), delta_qubits=dq), bad, source=r1, followup=r2)


@mr("QLT-L2-05", TOOL, "L2", "Larger algorithm (more gates / qubits): cycles, qubits, duration, error not smaller",
    NECESSARY,
    "n_tiles is ceil of an increasing function of n_algo_qubits for every DataBlock (data_block.py:139-229); "
    "factory n_cycles and factory_error are non-decreasing in n_t and n_ccz (ccz2t_factory.py:136-157, "
    "fifteen_to_one_factory.py:86-104, multi_factory.py:45-55); data_error = n_tiles * n_cycles * rate "
    "(data_block.py:106-112); totals are sums / max of these (physical_cost_model.py:90-120).")
def qlt_l2_05(rng):
    return _guard(_growth_case, rng)


def _redistribute_case(rng, fams=None):
    s1 = _rand_setup(rng)
    g = s1["gates"]
    n_ccz = g["toffoli"] + g["cswap"] + g["and_bloq"]
    a = rng.randint(0, n_ccz)
    b = rng.randint(0, n_ccz - a)
    g2 = dict(g, toffoli=a, cswap=b, and_bloq=n_ccz - a - b,
              clifford=_logint(rng, 0, 10 ** 12), measurement=_logint(rng, 0, 10 ** 12))
    mode = rng.choice(["none", "rot_to_t", "t_to_rot"])
    if mode == "rot_to_t" and g["rotation"] > 0:
        r = rng.randint(1, g["rotation"])
        g2["rotation"], g2["t"] = g["rotation"] - r, g["t"] + 11 * r
    elif mode == "t_to_rot" and g["t"] >= 11:
        r = rng.randint(1, g["t"] // 11)
        g2["rotation"], g2["t"] = g["rotation"] + r, g["t"] - 11 * r
    s2 = dict(s1, gates=g2)
    r1, r2 = phys(s1), phys(s2)
    bad = {}
    for key in ("n_cycles", "n_phys_qubits"):
        if r2[key] != r1[key]:
            bad[f"{key}_changed"] = True
    for key in ("error", "duration_hr"):
        if not feq(r1[key], r2[key]):
            bad[f"{key}_changed"] = True
    return _verdict(dict(s1, gates_followup=g2), bad, source=r1, followup=r2)


@mr("QLT-L2-06", TOOL, "L2",
    "Physical costs depend on gate counts only through n_ccz = toffoli+cswap+and_bloq and n_t = t + 11 rotation",
    NECESSARY,
    "DataBlock.n_cycles, CCZ2TFactory.factory_error/n_cycles read only GateCounts.total_t_and_ccz_count() "
    "(data_block.py:96-97, ccz2t_factory.py:140-151); FifteenToOne reads only total_t_count() = n_t + 4 n_ccz "
    "(fifteen_to_one_factory.py:96,103; _bloq_counts.py:186-212). Clifford and measurement counts are read "
    "nowhere in qualtran.surface_code.physical_cost_model.")
def qlt_l2_06(rng):
    return _guard(_redistribute_case, rng)


def _multifactory_case(rng, fams=None):
    s0 = _rand_setup(rng, factory_kinds=("ccz2t",))
    base = s0["factory"]
    k = rng.randint(1, 8)
    j = rng.randint(1, 8)
    s1 = dict(s0, factory=dict(base, kind="multi", n_factories=1))
    sk = dict(s0, factory=dict(base, kind="multi", n_factories=k))
    skj = dict(s0, factory=dict(base, kind="multi", n_factories=k + j))
    r0, r1, rk, rkj = phys(s0), phys(s1), phys(sk), phys(skj)
    fq = _factory_qubits(s0)
    bad = {}
    if r0["n_cycles"] != r1["n_cycles"] or r0["n_phys_qubits"] != r1["n_phys_qubits"] \
            or not feq(r0["error"], r1["error"]) or not feq(r0["duration_hr"], r1["duration_hr"]):
        bad["one_factory_differs_from_base"] = True
    if rkj["n_phys_qubits"] - rk["n_phys_qubits"] != j * fq:
        bad["footprint_not_multiplied"] = True
    if rkj["n_cycles"] > rk["n_cycles"]:
        bad["cycles_increased"] = True
    if not fle(rkj["error"], rk["error"]):
        bad["error_increased"] = True
    return _verdict(dict(s0, k=k, j=j), bad, base=r0, multi_1=r1, multi_k=rk, multi_k_plus_j=rkj)


@mr("QLT-L2-07", TOOL, "L2",
    "MultiFactory: one factory equals the base factory; more factories add footprint, never add cycles or error",
    NECESSARY,
    "MultiFactory docstring: 'footprint is multiplied by n_factories, n_cycles is divided by n_factories, and "
    "distillation_error is independent on the number of factories' (multi_factory.py:27-55); the data error is "
    "proportional to n_cycles (data_block.py:106-112).")
def qlt_l2_07(rng):
    return _guard(_multifactory_case, rng)


def _budget_inputs(rng):
    g = _rand_algo_counts(rng)
    p = _logfloat(rng, 1e-5, 3e-3)
    fd = _rand_factory_desc(rng, kinds=("ccz2t", "ccz2t", "multi"))
    inp = {"gates": gc_dict(g), "n_algo_qubits": _logint(rng, 1, 10 ** 5), "physical_error": p,
           "cycle_time_us": _logfloat(rng, 1e-2, 1e3), "routing_overhead": rng.choice([0.5, 0.0, 0.25, 1.0]),
           "factory": fd}
    return inp, g


def _from_budget(inp, g, budget):
    return gfm.get_ccz2t_costs_from_error_budget(
        n_logical_gates=g, n_algo_qubits=inp["n_algo_qubits"], phys_err=inp["physical_error"],
        error_budget=budget, cycle_time_us=inp["cycle_time_us"],
        routing_overhead=inp["routing_overhead"], factory=_build_factory(inp["factory"]))


def _summary(c):
    return {"failure_prob": float(c.failure_prob), "footprint": int(c.footprint),
            "duration_hr": float(c.duration_hr)}


def _budget_case(rng, fams=None):
    inp, g = _budget_inputs(rng)
    lem = sc.LogicalErrorModel(qec_scheme=sc.QECScheme.make_gidney_fowler(),
                               physical_error=inp["physical_error"])
    ferr = float(_build_factory(inp["factory"]).factory_error(n_logical_gates=g, logical_error_model=lem))
    inp["factory_error"] = ferr
    if not ferr < 0.5:
        raise Skip("factory error alone is >= 0.5; no meaningful budget exists", inp)
    e1 = ferr + _logfloat(rng, 1e-9, 0.4) * (1 - ferr)
    e2 = e1 + _logfloat(rng, 1e-6, 1.0) * (1 - e1)
    if not (ferr < e1 < e2):
        raise Skip("budgets not strictly ordered after rounding", inp)
    inp.update(error_budget=e1, error_budget_followup=e2)
    c1, c2 = _summary(_from_budget(inp, g, e1)), _summary(_from_budget(inp, g, e2))
    bad = {}
    if not fle(c1["failure_prob"], e1):
        bad["budget_exceeded_source"] = True
    if not fle(c2["failure_prob"], e2):
        bad["budget_exceeded_followup"] = True
    if c2["footprint"] > c1["footprint"]:
        bad["footprint_increased"] = True
    if not feq(c1["duration_hr"], c2["duration_hr"]):
        bad["duration_changed"] = True
    return _verdict(inp, bad, source=c1, followup=c2)


@mr("QLT-L2-08", TOOL, "L2",
    "get_ccz2t_costs_from_error_budget: result meets the budget; a larger budget never needs more qubits",
    NECESSARY,
    "Docstring: error_budget is 'the acceptable chance of an error occurring at any point'; the data distance "
    "is 'chosen from the remaining error budget' (gidney_fowler_model.py:89-95, 121-134). "
    "QECScheme.code_distance_from_budget returns d = 2 ceil(r) - 1 with a (p/p*)^ceil(r) <= budget and r "
    "non-increasing in budget for p < p* (qec_scheme.py:72-83); SimpleDataBlock has no consumption cycles so "
    "the duration is fixed by the factory (data_block.py:142-147).")
def qlt_l2_08(rng):
    return _guard(_budget_case, rng)


_COST_FUNCS = {
    "qubit_hours": lambda pc: pc.qubit_hours,
    "duration_hr": lambda pc: pc.duration_hr,
    "footprint": lambda pc: pc.footprint,
}


def _grid(inp, g, budget, factories, blocks):
    cf = _COST_FUNCS[inp["cost_function"]]
    try:
        cost, fac, blk = gfm.get_ccz2t_costs_from_grid_search(
            n_logical_gates=g, n_algo_qubits=inp["n_algo_qubits"], phys_err=inp["physical_error"],
            error_budget=budget, cycle_time_us=inp["cycle_time_us"],
            factory_iter=[_build_factory(f) for f in factories],
            data_block_iter=[sc.SimpleDataBlock(data_d=d) for d in blocks], cost_function=cf)
    except ValueError as e:
        if "No valid factories found" in str(e):
            return None
        raise
    return dict(_summary(cost), cost=float(cf(cost)), data_d=blk.data_d, factory=repr(fac))


def _grid_case(rng, fams=None):
    g = _rand_algo_counts(rng)
    all_f = [{"kind": "ccz2t", "l1": l1, "l2": l2} for l1 in range(5, 25, 2) for l2 in range(l1 + 2, 41, 2)]
    all_d = list(range(7, 35, 2))
    f_sub = rng.sample(all_f, rng.randint(1, 5))
    d_sub = sorted(rng.sample(all_d, rng.randint(1, 5)))
    if rng.random() < 0.3:
        f_sub = [dict(f, kind="multi", n_factories=rng.randint(2, 4)) for f in f_sub]
    f_sup = f_sub + rng.sample(all_f, rng.randint(1, 3))
    d_sup = d_sub + rng.sample(all_d, rng.randint(0, 2))
    e1 = _logfloat(rng, 1e-4, 0.5)
    e2 = min(1.0, e1 * _logfloat(rng, 1.0001, 100))
    inp = {"gates": gc_dict(g), "n_algo_qubits": _logint(rng, 1, 10 ** 4),
           "physical_error": _logfloat(rng, 1e-5, 2e-3), "cycle_time_us": _logfloat(rng, 1e-2, 1e3),
           "cost_function": rng.choice(sorted(_COST_FUNCS)), "factories": f_sub, "data_ds": d_sub,
           "factories_superset": f_sup, "data_ds_superset": d_sup,
           "error_budget": e1, "error_budget_followup": e2}
    base = _grid(inp, g, e1, f_sub, d_sub)
    if base is None:
        raise Skip("no feasible grid point for the source budget (documented ValueError)", inp)
    relaxed = _grid(inp, g, e2, f_sub, d_sub)
    wider = _grid(inp, g, e1, f_sup, d_sup)
    bad = {}
    if base["failure_prob"] > e1:
        bad["budget_exceeded"] = True
    if relaxed is None or not fle(relaxed["cost"], base["cost"]):
        bad["relaxed_budget_worse"] = True
    elif relaxed["failure_prob"] > e2:
        bad["budget_exceeded_followup"] = True
    if wider is None or not fle(wider["cost"], base["cost"]):
        bad["superset_grid_worse"] = True
    return _verdict(inp, bad, source=base, relaxed_budget=relaxed, superset_grid=wider)


@mr("QLT-L2-09", TOOL, "L2",
    "Grid search: optimum meets the budget and cannot get worse with a larger budget or a superset grid",
    NECESSARY,
    "get_ccz2t_costs_from_grid_search enumerates every (factory, data_block) pair, discards those with "
    "failure_prob > error_budget and keeps the minimum of cost_function (gidney_fowler_model.py:215-238; "
    "docstring 'Grid search over parameters to minimize the space-time volume'). An exhaustive minimum over a "
    "feasible set is monotone under enlargement of that set.")
def qlt_l2_09(rng):
    return _guard(_grid_case, rng)


def _rotation_case(rng, fams=None):
    slope, overhead = rng.uniform(0.1, 4.0), rng.uniform(0.0, 20.0)
    bitsize = rng.randint(1, 40)
    eps1 = _logfloat(rng, 1e-15, 0.5)
    eps2 = eps1 * _logfloat(rng, 1e-6, 0.999)
    inp = {"slope": slope, "overhead": overhead, "bitsize": bitsize, "eps": eps1, "eps_tighter": eps2}
    log_model = sc.RotationLogarithmicModel(slope=slope, overhead=overhead)
    const_model = sc.ConstantWithOverheadRotationCost(bitsize=bitsize, overhead_rotation_cost=log_model)
    bad = {}
    t1, t2 = log_model.rotation_cost(eps1), log_model.rotation_cost(eps2)
    if t2.t < t1.t:
        bad["log_model_tighter_budget_cheaper"] = [t1.t, t2.t]
    if gc_diff(log_model.preparation_overhead(eps1), GateCounts()):
        bad["log_model_has_preparation_cost"] = True
    c1, c2 = const_model.rotation_cost(eps1), const_model.rotation_cost(eps2)
    if gc_diff(c1, c2) or gc_diff(c1, GateCounts(toffoli=max(bitsize - 2, 0))):
        bad["const_model_depends_on_budget"] = True
    prep = const_model.preparation_overhead(eps1)
    if gc_diff(prep, bitsize * log_model.rotation_cost(eps1 / bitsize)):
        bad["const_model_preparation"] = gc_dict(prep)
    # Beverland et al. T-state count: non-increasing in the error budget, exact formula for 0 rotations
    g = _rand_algo_counts(rng)
    alg = sc.AlgorithmSummary(n_algo_qubits=_logint(rng, 1, 10 ** 5), n_logical_gates=g)
    inp["gates"] = gc_dict(g)
    ts1 = bev.t_states(error_budget=eps1, alg=alg, rotation_model=log_model)
    ts2 = bev.t_states(error_budget=eps2, alg=alg, rotation_model=log_model)
    if ts2 < ts1:
        bad["t_states_tighter_budget_cheaper"] = [_plain(ts1), _plain(ts2)]
    import attrs
    g0 = attrs.evolve(g, rotation=0)
    alg0 = sc.AlgorithmSummary(n_algo_qubits=alg.n_algo_qubits, n_logical_gates=g0)
    ts0 = bev.t_states(error_budget=eps1, alg=alg0, rotation_model=log_model)
    if ts0 != g0.total_t_count():
        bad["t_states_without_rotations"] = [_plain(ts0), _plain(g0.total_t_count())]
    exp = g0.total_t_count() + g.rotation * log_model.rotation_cost(eps1 / 3 / g.rotation).t if g.rotation else ts0
    if ts1 != exp:
        bad["t_states_formula_D4"] = [_plain(ts1), _plain(exp)]
    return _verdict(inp, bad, log_t=[t1.t, t2.t], t_states=[_plain(ts1), _plain(ts2)])


@mr("QLT-L2-10", TOOL, "L2",
    "Rotation cost models: tighter synthesis budget never costs fewer T; documented formulas hold", NECESSARY,
    "RotationLogarithmicModel: #T = ceil(-slope log2(budget) + overhead), no preparation cost "
    "(rotation_cost_model.py:37-65); ConstantWithOverheadRotationCost: bitsize-2 Toffoli 'independent of the "
    "error budget', preparation = bitsize * base.rotation_cost(budget/bitsize) (:69-95); "
    "beverland_et_al_model.t_states = M_T + 4 M_Tof + M_R * rotation_cost(eps/(3 M_R)) (eq. D4; "
    "beverland_et_al_model.py:109-156).")
def qlt_l2_10(rng):
    return _guard(_rotation_case, rng)


# --------------------------------------------------------------------------------------
# L3  interface
# --------------------------------------------------------------------------------------
def _determinism_case(rng, fams=None):
    desc, b1 = draw(rng, fams, cap=24)
    b2 = rebuild(desc)
    s = _rand_setup(rng)
    inp = {"bloq": desc, "setup": s}
    bad = {}
    g1, g2 = gate_cost(b1), gate_cost(b2)
    if gc_diff(g1, g2):
        bad["gate_counts"] = [gc_dict(g1), gc_dict(g2)]
    q1, q2 = qubit_cost(b1), qubit_cost(b2)
    if not _same_number(q1, q2):
        bad["qubit_count"] = [_plain(q1), _plain(q2)]
    r1, r2 = phys(s), phys(s)
    if r1 != r2:
        bad["physical"] = [r1, r2]
    return _verdict(inp, bad, gate_counts=gc_dict(g1), qubits=_plain(q1), physical=r1)


@mr("QLT-L3-01", TOOL, "L3", "Repeated evaluation of the same input gives identical results", NECESSARY,
    "All cost computations are pure functions of frozen attrs objects; no randomness is documented or present "
    "in resource_counting/_costing.py or surface_code/physical_cost_model.py.")
def qlt_l3_01(rng):
    return _guard(_determinism_case, rng)


def _preset_case(rng, fams=None):
    g = _rand_algo_counts(rng)
    nq = _logint(rng, 1, 10 ** 6)
    d = 2 * rng.randint(1, 30) + 1
    algo = sc.AlgorithmSummary(n_algo_qubits=nq, n_logical_gates=g)
    which = rng.choice(["gidney_fowler", "beverland_et_al"])
    inp = {"preset": which, "data_d": d, "gates": gc_dict(g), "n_algo_qubits": nq}

    def out(m):
        return {"n_cycles": int(m.n_cycles(algo)), "n_phys_qubits": int(m.n_phys_qubits(algo)),
                "error": float(m.error(algo)), "duration_hr": float(m.duration_hr(algo))}

    bad = {}
    if which == "gidney_fowler":
        preset = out(sc.PhysicalCostModel.make_gidney_fowler(data_d=d))
        explicit = out(sc.PhysicalCostModel(
            physical_params=sc.PhysicalParameters(physical_error=1e-3, cycle_time_us=1.0),
            data_block=sc.SimpleDataBlock(data_d=d, routing_overhead=0.5),
            factory=sc.CCZ2TFactory(distillation_l1_d=15, distillation_l2_d=31),
            qec_scheme=sc.QECScheme(error_rate_scaler=0.1, error_rate_threshold=0.01)))
        legacy = gfm.get_ccz2t_costs(n_logical_gates=g, n_algo_qubits=nq, phys_err=1e-3, cycle_time_us=1.0,
                                     factory=sc.CCZ2TFactory(), data_block=sc.SimpleDataBlock(data_d=d))
        if legacy.footprint != preset["n_phys_qubits"] or not feq(legacy.failure_prob, preset["error"]) \
                or not feq(legacy.duration_hr, preset["duration_hr"]):
            bad["get_ccz2t_costs_differs"] = _summary(legacy)
    else:
        name = rng.choice(["compact", "fast", "intermediate"])
        fds = rng.choice([(9, 3, 3), (7, 3, 3), (5, 3, 3), (9, 5, 5)])
        inp.update(data_block_name=name, factory_ds=list(fds))
        preset = out(sc.PhysicalCostModel.make_beverland_et_al(data_d=d, data_block_name=name, factory_ds=fds))
        blk = {"compact": sc.CompactDataBlock, "fast": sc.FastDataBlock,
               "intermediate": sc.IntermediateDataBlock}[name](data_d=d)
        explicit = out(sc.PhysicalCostModel(
            physical_params=sc.PhysicalParameters(physical_error=1e-3, cycle_time_us=0.4),
            data_block=blk, factory=sc.FifteenToOne(*fds),
            qec_scheme=sc.QECScheme(error_rate_scaler=0.03, error_rate_threshold=0.01)))
    for key in ("n_cycles", "n_phys_qubits"):
        if preset[key] != explicit[key]:
            bad[key] = [preset[key], explicit[key]]
    for key in ("error", "duration_hr"):
        if not feq(preset[key], explicit[key]):
            bad[key] = [preset[key], explicit[key]]
    return _verdict(inp, bad, preset=preset, explicit=explicit)


@mr("QLT-L3-02", TOOL, "L3", "Preset constructors equal the explicitly spelled-out configuration", NECESSARY,
    "PhysicalCostModel.make_gidney_fowler / make_beverland_et_al (physical_cost_model.py:144-188) with "
    "PhysicalParameters presets: p=1e-3, cycle 1.0 us resp. (4*50+2*100)/1000 = 0.4 us "
    "(physical_parameters.py:31-90); QECScheme presets (0.1, 0.01) resp. (0.03, 0.01) (qec_scheme.py:90-108); "
    "defaults CCZ2TFactory(15, 31), SimpleDataBlock.routing_overhead=0.5; get_ccz2t_costs 'exists for "
    "backwards-compatibility' and wraps the same model (gidney_fowler_model.py:32-68).")
def qlt_l3_02(rng):
    return _guard(_preset_case, rng)


def _roundtrip_case(rng, fams=None):
    from qualtran.serialization import bloq as bloq_ser
    desc, b = draw(rng, fams, cap=24)
    composite = rng.random() < 0.25
    if composite:
        b = _decompose(b, desc)
    inp = dict(desc, decomposed=composite)
    try:
        lib = bloq_ser.bloqs_to_proto(b)
        b2 = bloq_ser.bloqs_from_proto(bloq_ser.bloq_pb2.BloqLibrary.FromString(lib.SerializeToString()))[0]
    except BaseException as e:  # re-raised: recorded as `error` by the framework, with the input attached
        e.metare_input = inp
        raise
    g1, g2 = gate_cost(b), gate_cost(b2)
    bad = {}
    if gc_diff(g1, g2):
        bad["gate_counts"] = [gc_dict(g1), gc_dict(g2)]
    q1, q2 = qubit_cost(b), qubit_cost(b2)
    if not _same_number(q1, q2):
        bad["qubit_count"] = [_plain(q1), _plain(q2)]
    return _verdict(inp, bad, equal_bloq=bool(b == b2), gate_counts=gc_dict(g1))


@mr("QLT-L3-03", TOOL, "L3", "Serialization round trip preserves gate and qubit costs", NECESSARY,
    "qualtran.testing.assert_bloq_example_serializes: 'the given bloq can be serialized to a proto format and "
    "the corresponding proto can be deserialized back to a bloq which is equal to the original bloq' "
    "(testing.py:560-600); equal bloqs have equal costs by QLT-L3-01.")
def qlt_l3_03(rng):
    return _guard(_roundtrip_case, rng)


def _cache_case(rng, fams=None):
    desc, b = draw(rng, fams, cap=24)
    others = [draw(rng, fams, cap=24) for _ in range(rng.randint(1, 3))]
    inp = {"bloq": desc, "cache_warmers": [d for d, _ in others]}
    fresh_g, fresh_q = gate_cost(b), qubit_cost(b)
    bad = {}
    # (a) shared cache warmed by other bloqs
    gcache: Dict[Any, GateCounts] = {}
    qcache: Dict[Any, Any] = {}
    for _, ob in others:
        rc.get_cost_value(ob, QECGatesCost(), costs_cache=gcache)
        rc.get_cost_value(ob, QubitCount(), costs_cache=qcache)
    warm_g = rc.get_cost_value(b, QECGatesCost(), costs_cache=gcache)
    warm_q = rc.get_cost_value(b, QubitCount(), costs_cache=qcache)
    if gc_diff(fresh_g, warm_g) or not _same_number(fresh_q, warm_q):
        bad["warm_cache"] = [gc_dict(warm_g), _plain(warm_q)]
    # (b) get_cost_cache / query_costs entries for the root bloq
    cc = rc.get_cost_cache(b, QECGatesCost())
    if b in cc and gc_diff(cc[b], fresh_g):
        bad["get_cost_cache"] = gc_dict(cc[b])
    qcst = rc.query_costs(b, [QECGatesCost(), QubitCount()])
    if b in qcst:
        if gc_diff(qcst[b][QECGatesCost()], fresh_g) or not _same_number(qcst[b][QubitCount()], fresh_q):
            bad["query_costs"] = True
    # (c) AlgorithmSummary.from_bloq
    summ = sc.AlgorithmSummary.from_bloq(b)
    if gc_diff(summ.n_logical_gates, fresh_g) or summ.n_algo_qubits != int(fresh_q):
        bad["algorithm_summary_from_bloq"] = [gc_dict(summ.n_logical_gates), summ.n_algo_qubits]
    return _verdict(inp, bad, gate_counts=gc_dict(fresh_g), qubits=_plain(fresh_q))


@mr("QLT-L3-04", TOOL, "L3",
    "Cost is independent of the access path (fresh cache, warmed cache, get_cost_cache, query_costs, from_bloq)",
    NECESSARY,
    "get_cost_value docstring: costs_cache is a cache of computed cost values (_costing.py:154-184); "
    "get_cost_cache / query_costs return the same computed values (:187-252); AlgorithmSummary.from_bloq "
    "calls get_cost_value with QECGatesCost and QubitCount (algorithm_summary.py:47-51).")
def qlt_l3_04(rng):
    return _guard(_cache_case, rng)


def _corner_params(rng, name):
    """Boundary-size parameters (n in 1..3; modulus 2^n - 1) that the general pool avoids."""
    fam = FAMILIES[name]
    params = fam.sample(rng, 8)
    n = rng.choice([1, 1, 2, 3])
    params[fam.size_key] = n
    if name == "ScaleIntByReal":
        params["i"] = min(params["i"], n)
    if "mod" in params:
        params["mod"] = (1 << n) - 1 if rng.random() < 0.6 else max(1, rng.randrange(1, 1 << n) | 1)
        params["k"] = rng.randrange(1, 4)
    return params


def _corner_case(rng, fams=None):
    name = rng.choice(list(fams or SIZED_FAMS))
    params = _corner_params(rng, name)
    inp = {"family": name, "params": params}
    _TRACE.append(inp)
    try:
        b = FAMILIES[name].build(params)
    except Exception as e:  # noqa: BLE001 - the constructor rejects the input: not a valid input
        raise Skip(f"constructor rejects boundary input: {type(e).__name__}: {str(e)[:120]}", inp)
    bad, out = {}, {}
    for label, fn in (("gate_cost", gate_cost), ("qubit_cost", qubit_cost)):
        try:
            v = fn(b)
            out[label] = gc_dict(v) if isinstance(v, GateCounts) else _plain(v)
        except Exception as e:  # noqa: BLE001 - the exception *is* the output under test here
            bad[label] = f"{type(e).__name__}: {str(e)[-300:]}"
    if "gate_cost" in out:
        neg = {f: v for f, v in out["gate_cost"].items() if not _is_count(v)}
        if neg:
            bad["not_a_count"] = neg
    if "qubit_cost" in out and not _is_count(out["qubit_cost"]):
        bad["qubit_count_not_a_count"] = out["qubit_cost"]
    return _verdict(inp, bad, **out)


@mr("QLT-L3-05", TOOL, "L3",
    "Boundary-size bloqs accepted by the constructor have well-defined, non-negative gate and qubit costs",
    OBSERVATION,
    "Qualtran does not document minimum register sizes for most bloqs; a constructor that accepts n=1 (or a "
    "modulus 2^n-1) suggests, but does not guarantee, that costs are defined there. Robustness probe only.")
def qlt_l3_05(rng):
    return _guard(_corner_case, rng)


# --------------------------------------------------------------------------------------
# Round 2 (2026-12-18): framework-guided gap filling.
# Added after the first campaign; results/framework/round2.json lists these relations.
# --------------------------------------------------------------------------------------
def compose_named(items: Sequence[Tuple[Any, int]], prefix: str) -> CompositeBloq:
    """Like :func:`compose`, with register names ``{prefix}{i}_...`` instead of ``b{i}_...``."""
    bb = BloqBuilder()
    outs = {}
    for i, (b, reps) in enumerate(items):
        wires = {}
        for reg in b.signature.lefts():
            wires[reg.name] = bb.add_register(
                Register(f"{prefix}{i}_{reg.name}", reg.dtype, reg.shape, side=Side.LEFT))
        for _ in range(reps):
            wires = bb.add_d(b, **wires)
        for reg in b.signature.rights():
            outs[f"{prefix}{i}_out_{reg.name}"] = wires[reg.name]
    return bb.finalize(**outs)


def _reorder_case(rng, fams=None):
    inp, items = _draw_composition(rng, fams, cap=512)
    perm = list(range(len(items)))
    rng.shuffle(perm)
    prefix = rng.choice(["p", "reg", "x_", "zz"])
    inp = dict(inp, permutation=perm, register_prefix=prefix)
    a = gate_cost(compose(items))
    b = gate_cost(compose_named([items[i] for i in perm], prefix))
    d = gc_diff(a, b)
    if d:
        return violation(inp, diff_original_rewritten=d, original=gc_dict(a), rewritten=gc_dict(b))
    return ok(inp, total=gc_dict(a))


@mr("QLT-L1-12", TOOL, "L1", "Reordering the parts of a composition and renaming its registers leaves QECGatesCost "
    "unchanged", NECESSARY,
    "Pattern REWRITE. CompositeBloq.build_call_graph 'Build this composite bloq's call graph by counting up all the "
    "subbloqs' (_infra/composite_bloq.py:265-272) via build_cbloq_call_graph, which only counts "
    "counts[binst.bloq] += 1 over bloq_instances (resource_counting/_call_graph.py:72-84): neither the order of "
    "the instances nor register names enter the counts; QECGatesCost's recursive case sums n_times_called * "
    "callee_cost (resource_counting/_bloq_counts.py:387-394), a commutative sum. QubitCount is not included: it "
    "is computed over a schedule and may depend on the order.")
def qlt_l1_12(rng):
    return _guard(_reorder_case, rng)
