"""Metamorphic relations for Bartiq 0.12.1 (PsiQuantum's symbolic resource-estimation compiler).

Layers
------
L1  resource composition (additive / multiplicative roll-up, repetition, naming, hierarchy)
L3  symbolic layer (compile/evaluate commutation, serialisation, options, port sizes)

Specification, sources and line numbers for every ``basis`` are in ``docs/mr_spec_bartiq.md``.

Design notes
------------
* All Bartiq entry points are looked up through their module attribute *at call time*
  (``bartiq.compile_routine``, ``bartiq.evaluate``, ``btransform.add_aggregated_resources`` ...)
  so that the fault-injection tests in ``tests/test_bartiq_rel.py`` can monkeypatch them.
* Random inputs are QREF v1 dictionaries produced by :func:`gen_tree`.  The generator never
  lets a *name* influence how much randomness is consumed, so the same seed with a different
  :class:`Names` table gives the same routine up to consistent renaming.  The renaming MRs
  (L1-06/08/09) are built on that property instead of on textual search-and-replace.
* Expression equality (:func:`expr_equal`): structural equality, then ``expand``/``simplify``
  of the difference under a time limit, then numeric comparison at >= 5 random positive
  integer points with relative tolerance 1e-9.  Only a numeric witness yields "not equal".
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import os
import random
import signal
import subprocess
import sys
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import bartiq
import sympy
from bartiq import transform as btransform
from bartiq.compilation import derived_resources as bderived
from bartiq.compilation import postprocessing as bpost
from bartiq.compilation import preprocessing as bpre
from qref import SchemaV1
from sympy.codegen.cfunctions import log2 as _sym_log2

from ..core import NECESSARY, OBSERVATION, Skip, mr, ok, violation

BACKEND = bartiq.sympy_backend
TOOL = "bartiq"
REL_TOL = 1e-9
N_POINTS = 8          # numeric points tried per comparison
MIN_POINTS = 5        # minimum number of points that must evaluate to finite reals
POINT_LO, POINT_HI = 1, 24

ADD = ("T_gates", "toffolis", "rotations")
MUL = ("mult_factor",)
OTHER = "aux_peak"
ANCILLAE = "local_ancillae"
HIGHWATER = "qubit_highwater"


# --------------------------------------------------------------------------------------
# Thin wrappers around the tool under test
# --------------------------------------------------------------------------------------
def _compile_kwargs(kw: dict) -> dict:
    """Bartiq >= 0.13 leaves child resources as symbols (``a.T``) unless the documented flag
    ``CompilationFlags.EXPAND_RESOURCES`` is set, and replaces the ``skip_verification`` argument by a flag.
    All relations are stated on fully expanded costs, so the flag is always set."""
    kw = dict(kw)
    flags_cls = getattr(bartiq.compilation, "CompilationFlags", None)
    if flags_cls is None:          # Bartiq <= 0.12: expansion is the only behaviour
        return kw
    flags = flags_cls.EXPAND_RESOURCES
    if kw.pop("skip_verification", False):
        flags |= flags_cls.SKIP_VERIFICATION
    kw["compilation_flags"] = flags
    return kw


def _compile_raw(routine, **kw):
    """bartiq.compile_routine on an arbitrary accepted input form, with expanded resources."""
    return bartiq.compile_routine(routine, **_compile_kwargs(kw))


def _compile_result(d: dict, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _compile_raw({"version": "v1", "program": copy.deepcopy(d)}, **kw)


def _compile(d: dict, **kw):
    return _compile_result(d, **kw).routine


def _evaluate(routine, assignments: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bartiq.evaluate(routine, dict(assignments)).routine


# --------------------------------------------------------------------------------------
# Expression comparison
# --------------------------------------------------------------------------------------
class _Timeout(Exception):
    pass


@contextlib.contextmanager
def _time_limit(seconds: float):
    """SIGALRM-based time limit (main thread, POSIX only); otherwise no limit."""
    usable = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    if not usable:
        yield
        return

    def _handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _S(e):
    return sympy.sympify(e)


def _numeric(e, point: Dict[str, int]):
    """Value of ``e`` at ``point`` as a 40-digit sympy Float, or None if not a finite real."""
    e = _S(e)
    try:
        if e.free_symbols:
            e = e.xreplace({s: sympy.Integer(point[s.name]) for s in e.free_symbols if s.name in point})
        v = sympy.N(e.doit(), 40)
    except _Timeout:
        raise
    except Exception:  # noqa: BLE001 - e.g. evalf failures on degenerate expressions
        return None
    if isinstance(v, sympy.Float) or (v.is_Rational and v.is_finite):
        return sympy.Float(v, 40)
    return None


def _close(a, b, tol: float = REL_TOL) -> bool:
    return bool(abs(a - b) <= tol * max(1, abs(a), abs(b)))


def _short(x, n: int = 300) -> str:
    s = str(x)
    return s if len(s) <= n else s[:n] + f"...<{len(s)} chars>"


def expr_equal(a, b, rng: random.Random) -> Tuple[Optional[bool], Optional[dict]]:
    """Decide whether two expressions (sympy / int / float) denote the same function.

    Returns ``(True, None)``, ``(False, witness)`` or ``(None, None)`` when undecided
    (fewer than MIN_POINTS points evaluate to finite reals on both sides).
    """
    a, b = _S(a), _S(b)
    if any(x.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo) for x in (a, b)):
        return None, None      # non-finite constants are never accepted as "equal"
    if a == b:
        return True, None
    d = a - b
    names = sorted(s.name for s in d.free_symbols | a.free_symbols | b.free_symbols)
    if names:
        try:
            with _time_limit(0.4):
                if d.count_ops() <= 400 and sympy.expand(d) == 0:
                    return True, None
                if d.count_ops() <= 60 and sympy.simplify(d) == 0:
                    return True, None
        except _Timeout:
            pass
        except Exception:  # noqa: BLE001 - simplification is only a shortcut
            pass
    valid = 0
    for _ in range(N_POINTS if names else 1):
        point = {n: rng.randint(POINT_LO, POINT_HI) for n in names}
        try:
            with _time_limit(2.0):
                va, vb = _numeric(a, point), _numeric(b, point)
        except _Timeout:
            continue
        if va is None or vb is None:
            if (va is None) != (vb is None):
                return False, {"point": point, "a": _short(va), "b": _short(vb), "note": "one side undefined"}
            continue
        valid += 1
        if not _close(va, vb):
            return False, {"point": point, "a": _short(va), "b": _short(vb)}
    if valid >= (MIN_POINTS if names else 1):
        return True, None
    return None, None


# --------------------------------------------------------------------------------------
# Snapshots of compiled routines and their comparison
# --------------------------------------------------------------------------------------
def _snapshot(r, deep: bool = True, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for n, res in r.resources.items():
        out[f"{prefix}res:{n}"] = res.value
        out[f"{prefix}type:{n}"] = res.type.value
    for n, p in r.ports.items():
        out[f"{prefix}port:{n}"] = p.size
    if r.repetition is not None:
        out[f"{prefix}rep:count"] = r.repetition.count
    if deep:
        for cn, c in r.children.items():
            out.update(_snapshot(c, True, f"{prefix}{cn}/"))
    return out


def _rename_syms(e, fn: Callable[[str], str]):
    e = _S(e)
    if not e.free_symbols:
        return e
    return e.xreplace({s: sympy.Symbol(fn(s.name)) for s in e.free_symbols})


def _compare(sa: Dict[str, Any], sb: Dict[str, Any], rng) -> Tuple[List[dict], List[str]]:
    diffs, undecided = [], []
    for k in sorted(set(sa) | set(sb)):
        if k not in sa or k not in sb:
            diffs.append({"key": k, "a": _short(sa.get(k, "<missing>")), "b": _short(sb.get(k, "<missing>"))})
            continue
        va, vb = sa[k], sb[k]
        if isinstance(va, str) or isinstance(vb, str):
            if va != vb:
                diffs.append({"key": k, "a": va, "b": vb})
            continue
        eq, wit = expr_equal(va, vb, rng)
        if eq is False:
            diffs.append({"key": k, "a": _short(va), "b": _short(vb), "witness": wit})
        elif eq is None:
            undecided.append(k)
    return diffs, undecided


def _verdict(inp: dict, diffs: List[dict], undecided: List[str], **detail):
    if diffs:
        return violation(inp, diffs=diffs[:6], n_diffs=len(diffs), **detail)
    if undecided:
        raise Skip(f"equality undecided for {undecided[:4]} (too few finite evaluation points)", inp)
    return ok(inp, **detail)


def _point(rng, names, lo=POINT_LO, hi=POINT_HI) -> Dict[str, int]:
    return {n: rng.randint(lo, hi) for n in sorted(names)}


# --------------------------------------------------------------------------------------
# Random QREF generator
# --------------------------------------------------------------------------------------
INNER_POOL = ("N", "n", "d", "b", "t")
ROOT_POOL = ("M", "K", "L", "R", "W")
CHILD_POOL = ("prep", "sel", "qft", "add", "cmp", "rot", "walk", "blk")
ALT_CHILD_POOL = ("zeta", "yank", "xor", "wrap", "vee", "uncmp", "tof", "swp")
ALT_INNER_POOL = ("q0", "q1", "q2", "q3", "q4")
ALT_ROOT_POOL = ("X0", "X1", "X2", "X3", "X4")


@dataclasses.dataclass(frozen=True)
class Names:
    root: Tuple[str, ...] = ROOT_POOL        # parameter names of the root routine
    inner: Tuple[str, ...] = INNER_POOL      # parameter names of every non-root routine
    child: Tuple[str, ...] = CHILD_POOL      # names of children (sampled without replacement)
    port_leaf: str = "s"                     # symbol used as input-port size of a leaf
    port_comp: str = "w"                     # symbol used as input-port size of a composite
    local: str = "v0"                        # local-variable name
    root_port: str = "Win"                   # root input-port size (also a root parameter)
    reps: str = "reps"                       # symbolic repetition count parameter
    mlt: str = "mlt"                         # symbolic sequence parameter


@dataclasses.dataclass(frozen=True)
class Cfg:
    max_depth: int = 3               # depth of the routine tree below the root (1..4)
    ports: bool = False              # every routine has in_0/out_0, children wired as a chain
    shared_names: bool = False       # root parameters drawn from the same pool as inner ones
    rep: float = 0.2                 # probability that a composite is a repetition
    rep_kinds: Tuple[str, ...] = ("constant", "constant", "arithmetic", "geometric", "custom", "closed_form")
    root_rep: bool = True            # may the root itself be a repetition
    sym_seq: float = 0.0             # probability of a symbolic sequence parameter / omitted closed-form prod
    own_res: float = 0.2             # probability that a composite declares a resource explicitly
    unlinked: float = 0.1            # probability that a child parameter is left unlinked
    deep: float = 0.5                # probability that a free descendant parameter is deep-linked
    local_vars: float = 0.3
    mul: bool = True                 # allow multiplicative resources
    other: bool = True               # allow "other"-typed resources
    ancillae: bool = False           # leaves may declare local_ancillae (type "qubits")
    budget: int = 14                 # soft bound on the number of routines

    def names(self) -> Names:
        return Names(root=INNER_POOL) if self.shared_names else Names()


def rand_cfg(rng: random.Random, **over) -> Cfg:
    base = dict(max_depth=rng.randint(1, 4), ports=rng.random() < 0.5, shared_names=rng.random() < 0.25)
    base.update(over)
    return Cfg(**base)


def gen_expr(rng: random.Random, syms: List[str], depth: int = 2, int_only: bool = False) -> str:
    """Random non-negative expression in Bartiq syntax over ``syms`` (positive integers)."""

    def atom() -> str:
        r = rng.random()
        k = rng.randrange(len(syms)) if syms else 0
        c = rng.randint(1, 9)
        return syms[k] if (syms and r < 0.75) else str(c)

    def rec(d: int) -> str:
        r = rng.random()
        if d <= 0 or r < 0.25:
            a, r2, c = atom(), rng.random(), rng.randint(2, 9)
            if r2 < 0.25:
                return f"{c}*{a}"
            if r2 < 0.4:
                return f"{a}**{2 + c % 2}"
            return a
        op = rng.randrange(10)
        a, b = rec(d - 1), rec(d - 1)
        c = rng.randint(2, 3)
        if op in (0, 1):
            return f"({a} + {b})"
        if op in (2, 3):
            return f"({a})*({b})"
        if op == 4:
            return f"ceiling(log2({a} + 1))"
        if op == 5:
            return f"floor(({a})/{c})"
        if op == 6:
            return f"max({a}, {b})"
        if op == 7:
            return f"min({a}, {b})"
        if op == 8:
            return f"({a} + {c})" if int_only else f"log2({a} + 1)"
        return f"(({a}) % {c + 1})" if int_only else f"sqrt({a})"

    return rec(depth)


def res_types(node: dict) -> Dict[str, str]:
    """Names -> types of the resources the compiled ``node`` is expected to carry."""
    own = {r["name"]: r["type"] for r in node.get("resources", [])}
    for c in node.get("children", []):
        for n, t in res_types(c).items():
            if t in ("additive", "multiplicative"):
                own.setdefault(n, t)
    return own


def _chain(names: List[str]) -> List[str]:
    if not names:
        return ["in_0 -> out_0"]
    conns = [f"in_0 -> {names[0]}.in_0"]
    conns += [f"{a}.out_0 -> {b}.in_0" for a, b in zip(names, names[1:])]
    conns.append(f"{names[-1]}.out_0 -> out_0")
    return conns


def _ports(in_size, out_size) -> List[dict]:
    return [{"name": "in_0", "direction": "input", "size": in_size},
            {"name": "out_0", "direction": "output", "size": out_size}]


def _gen_seq(rng, kind: str, sym: Optional[str]) -> dict:
    """Sequence spec. ``sym`` (if given) replaces the leading numeric parameter by a symbol."""
    a, b, k = rng.randint(1, 3), rng.randint(1, 3), rng.randrange(4)
    if kind == "constant":
        return {"type": "constant", "multiplier": sym or a}
    if kind == "arithmetic":
        return {"type": "arithmetic", "initial_term": sym or (a - 1), "difference": b}
    if kind == "geometric":
        return {"type": "geometric", "ratio": 2 + (a % 2)}
    if kind == "custom":
        return {"type": "custom", "term_expression": ["it + 1", "2*it + 1", "it**2 + 1", "3"][k],
                "iterator_symbol": "it"}
    if kind == "closed_form":
        seq = {"type": "closed_form", "sum": ["nt*(nt + 1)/2", "nt**2", "2*nt", "nt + 3"][k],
               "num_terms_symbol": "nt"}
        if sym is None:
            seq["prod"] = "nt + 1"
        return seq
    raise ValueError(kind)


def _gen_leaf(rng, cfg: Cfg, nm: Names, name: str, pool, no_other: bool, no_mul: bool) -> dict:
    params = rng.sample(pool, rng.randint(0, 2))
    syms = list(params)
    node: Dict[str, Any] = {"name": name, "input_params": params}
    if cfg.ports:
        r, k, c, r2 = rng.random(), rng.randrange(5), rng.randint(1, 8), rng.random()
        if r < 0.85:
            s = nm.port_leaf
            syms.append(s)
            out = [s, s, f"{s} + 1", f"2*{s}", f"{s} + {params[0]}" if params else f"{s} + 2"][k]
            node["ports"] = _ports(s, out)
        else:
            node["ports"] = _ports(None, params[0] if (params and r2 < 0.5) else c)
    res = []
    for x in rng.sample(ADD, rng.randint(1, 2)):
        res.append({"name": x, "type": "additive", "value": gen_expr(rng, syms, 2)})
    if cfg.mul and not no_mul and rng.random() < 0.4:
        res.append({"name": MUL[0], "type": "multiplicative", "value": gen_expr(rng, syms, 1)})
    if cfg.other and not no_other and rng.random() < 0.2:
        res.append({"name": OTHER, "type": "other", "value": gen_expr(rng, syms, 1)})
    if cfg.ancillae and rng.random() < 0.5:
        res.append({"name": ANCILLAE, "type": "qubits", "value": gen_expr(rng, syms, 1, int_only=True)})
    node["resources"] = res
    return node


def _gen_node(rng, cfg: Cfg, nm: Names, st: dict, name: str, depth: int,
              no_other: bool = False, no_mul: bool = False) -> Tuple[dict, List[str]]:
    """Returns (routine dict, list of unlinked parameter paths relative to this routine)."""
    is_root = depth == 0
    pool = nm.root if is_root else nm.inner
    st["n"] += 1
    r_leaf = rng.random()
    if not is_root and (depth >= cfg.max_depth or st["n"] >= cfg.budget or r_leaf < 0.3):
        return _gen_leaf(rng, cfg, nm, name, pool, no_other, no_mul), []

    params = rng.sample(pool, rng.randint(1, 3 if is_root else 2))
    node: Dict[str, Any] = {"name": name, "input_params": params}
    in_size = None
    r_port = rng.random()
    if cfg.ports:
        if is_root:
            params.append(nm.root_port)
            in_size = nm.root_port
        elif r_port < 0.7:
            in_size = nm.port_comp
    sources = list(params) + ([in_size] if (in_size and not is_root) else [])
    r_loc = rng.random()
    loc_expr = gen_expr(rng, list(sources), 1, int_only=True)
    if r_loc < cfg.local_vars:
        node["local_variables"] = {nm.local: loc_expr}
        sources.append(nm.local)

    # repetition
    r_rep, k_kind, r_cnt, cnt, r_sym = rng.random(), rng.randrange(len(cfg.rep_kinds)), rng.random(), \
        rng.randint(1, 4), rng.random()
    rep_kind = cfg.rep_kinds[k_kind] if (r_rep < cfg.rep and (cfg.root_rep or not is_root)) else None
    child_no_mul = no_mul
    if rep_kind:
        sym_count = r_cnt < 0.5 and rep_kind != "geometric"
        sym_par = nm.mlt if (r_sym < cfg.sym_seq and rep_kind in ("constant", "arithmetic", "closed_form")) else None
        seq = _gen_seq(rng, rep_kind, sym_par)
        if sym_count:
            params.append(nm.reps)
        if sym_par and rep_kind != "closed_form":
            params.append(nm.mlt)
        node["repetition"] = {"count": nm.reps if sym_count else cnt, "sequence": seq}
        child_no_mul = no_mul or rep_kind != "constant" or sym_count or bool(sym_par)
        n_children = 1
    else:
        n_children = rng.randint(1, 5 if is_root else 3)

    cnames = rng.sample(nm.child, n_children)
    children, links, free = [], {}, []
    for cn in cnames:
        child, cfree = _gen_node(rng, cfg, nm, st, cn, depth + 1, no_other=bool(rep_kind), no_mul=child_no_mul)
        children.append(child)
        for p in child["input_params"]:
            r, k = rng.random(), rng.randrange(len(sources))
            if r < cfg.unlinked:
                free.append(f"{cn}.{p}")
            else:
                links.setdefault(sources[k], []).append(f"{cn}.{p}")
        for f in cfree:
            r, k = rng.random(), rng.randrange(len(sources))
            if r < cfg.deep:
                links.setdefault(sources[k], []).append(f"{cn}.{f}")
            else:
                free.append(f"{cn}.{f}")
    node["children"] = children
    if links:
        node["linked_params"] = [{"source": s, "targets": t} for s, t in links.items()]

    # explicitly declared resource (overrides the automatic roll-up for that name)
    r_own = rng.random()
    names_pool = ADD + (MUL if (cfg.mul and not child_no_mul) else ())
    x = names_pool[rng.randrange(len(names_pool))]
    own_expr = gen_expr(rng, [p for p in params if p not in (nm.reps, nm.mlt)], 1)
    if not rep_kind and r_own < cfg.own_res:
        terms = [own_expr]
        for c in children:
            r, k = rng.random(), rng.randint(1, 3)
            if x in res_types(c) and r < 0.7:
                terms.append(f"{k}*{c['name']}.{x}")
        node["resources"] = [{"name": x, "type": "multiplicative" if x in MUL else "additive",
                              "value": " + ".join(terms)}]
    if cfg.ports:
        node["ports"] = _ports(in_size, None)
        node["connections"] = _chain(cnames)
    return node, free


def gen_tree(seed: int, cfg: Cfg, nm: Optional[Names] = None) -> dict:
    """Deterministic random routine tree. Same (seed, cfg) with another ``nm`` = consistent renaming."""
    rng = random.Random(seed)
    node, _ = _gen_node(rng, cfg, nm or cfg.names(), {"n": 0}, "root", 0)
    return node


def _walk(node: dict, path: Tuple[str, ...] = ()):
    yield path, node
    for c in node.get("children", []):
        yield from _walk(c, path + (c["name"],))


_CURRENT: Dict[str, Any] = {}   # input of the test case being executed (attached to tool exceptions)


def _inp(d: dict, seed=None, cfg: Optional[Cfg] = None, **extra) -> dict:
    out: Dict[str, Any] = {"routine": d}
    if cfg is not None:
        out["gen"] = {"seed": seed, "cfg": dataclasses.asdict(cfg)}
    out.update(extra)
    _CURRENT["inp"] = out
    return out


def _traced(fn):
    """Attach the current input to any exception escaping an MR body (nothing is swallowed),
    so that the runner can record a reproducible input for `error` verdicts."""
    import functools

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


def _draw(rng, **over) -> Tuple[int, Cfg, dict]:
    cfg = rand_cfg(rng, **over)
    seed = rng.getrandbits(48)
    d = gen_tree(seed, cfg)
    _inp(d, seed, cfg)
    return seed, cfg, d


# --------------------------------------------------------------------------------------
# L1 - resource composition
# --------------------------------------------------------------------------------------
def _extra_leaf(rng, nm: Names, typ: str) -> dict:
    params = rng.sample(nm.inner, rng.randint(1, 2))
    names = rng.sample(ADD, rng.randint(1, 2)) if typ == "additive" else list(MUL)
    return {"name": "extra_blk", "input_params": params,
            "resources": [{"name": x, "type": typ, "value": gen_expr(rng, list(params), 2 if typ == "additive" else 1)}
                          for x in names]}


def _add_child_case(rng, typ: str):
    seed, cfg, d = _draw(rng, root_rep=False)
    nm = cfg.names()
    extra = _extra_leaf(rng, nm, typ)
    srcs = list(d["input_params"])
    link = {p: rng.choice(srcs) for p in extra["input_params"]}
    d2 = copy.deepcopy(d)
    d2["children"].insert(rng.randint(0, len(d2["children"])), extra)
    lp = {l["source"]: list(l["targets"]) for l in d2.get("linked_params", [])}
    for p, s in link.items():
        lp.setdefault(s, []).append(f"extra_blk.{p}")
    d2["linked_params"] = [{"source": s, "targets": t} for s, t in lp.items()]
    inp = _inp(d, seed, cfg, followup=d2, extra=extra, extra_links=link)

    src = _snapshot(_compile(d), deep=False)
    fol = _snapshot(_compile(d2), deep=False)
    alone = _compile(extra)
    declared = {r["name"] for r in d.get("resources", [])}
    expected = dict(src)
    for x, res in alone.resources.items():
        val = _S(res.value).xreplace({sympy.Symbol(p): sympy.Symbol(s) for p, s in link.items()})
        if x in declared:
            continue  # the root's own definition takes precedence; value must stay unchanged
        key = f"res:{x}"
        if key in src:
            expected[key] = src[key] + val if typ == "additive" else src[key] * val
        else:
            expected[key], expected[f"type:{x}"] = val, typ
    diffs, und = _compare(expected, fol, rng)
    return _verdict(inp, diffs, und)


@mr("BTQ-L1-01", TOOL, "L1", "Adding a child adds its additive resources to the parent", NECESSARY,
    "Docs 'Compilation' step 2.5/2.7 (parent resource = sum over children that define it); "
    "_compile.py:381-427 _generate_arithmetic_resources docstring")
@_traced
def l1_01(rng):
    return _add_child_case(rng, "additive")


@mr("BTQ-L1-02", TOOL, "L1", "Adding a child multiplies its multiplicative resources into the parent", NECESSARY,
    "Docs 'Compilation' step 2.5 ('sum (or product) of the resource over all children that define it'); "
    "_compile.py:418-426")
@_traced
def l1_02(rng):
    return _add_child_case(rng, "multiplicative")


def seq_terms(seq: dict, k: int) -> List[sympy.Expr]:
    """Number of repetitions of the body in iterations 0..k-1, per the sequence docstrings."""
    t = seq["type"]
    if t == "constant":
        return [_S(seq["multiplier"])] * k
    if t == "arithmetic":
        return [_S(seq["initial_term"]) + i * _S(seq["difference"]) for i in range(k)]
    if t == "geometric":
        return [_S(seq["ratio"]) ** i for i in range(k)]
    if t == "custom":
        it = sympy.Symbol(seq["iterator_symbol"])
        term = sympy.sympify(seq["term_expression"], locals={seq["iterator_symbol"]: it})
        return [term.subs(it, i) for i in range(k)]
    raise ValueError(t)


def _unroll_case(rng, kinds: Tuple[str, ...], mul_mode: str):
    """mul_mode: 'any' (additive + multiplicative), 'none' (additive only), 'only' (compare multiplicative only)."""
    kind = rng.choice(kinds)
    cfg = rand_cfg(rng, max_depth=rng.randint(2, 3), ports=False, rep=0.15, rep_kinds=("constant",),
                   unlinked=0.0, deep=0.0, mul=mul_mode != "none")
    nm = cfg.names()
    k = 0 if rng.random() < 0.1 else rng.randint(1, 4)
    if kind == "constant":
        seq = {"type": "constant", "multiplier": rng.randint(1, 3)}
    elif kind == "arithmetic":
        seq = {"type": "arithmetic", "initial_term": rng.randint(1 if mul_mode == "only" else 0, 3),
               "difference": rng.randint(1 if mul_mode == "only" else 0, 3)}
    elif kind == "geometric":
        seq = {"type": "geometric", "ratio": rng.randint(2 if mul_mode == "only" else 1, 3)}
    else:
        seq = {"type": "custom", "term_expression": rng.choice(["it + 1", "2*it + 1", "it**2 + 1", "3"]),
               "iterator_symbol": "it"}
    for _ in range(8):  # for the multiplicative-only relation, redraw until the body has such a resource
        body, _ = _gen_node(rng, cfg, nm, {"n": 1}, "body", 1, no_other=True, no_mul=mul_mode == "none")
        if mul_mode != "only" or "multiplicative" in res_types(body).values():
            break
    params = rng.sample(nm.root, rng.randint(1, 2))
    link = {p: rng.choice(params) for p in body["input_params"]}
    sym_count = rng.random() < 0.5

    def links(names):
        lp: Dict[str, List[str]] = {}
        for p, s in link.items():
            lp.setdefault(s, []).extend(f"{n}.{p}" for n in names)
        return [{"source": s, "targets": t} for s, t in lp.items() if t]

    hier = {"name": "root", "input_params": params + ([nm.reps] if sym_count else []),
            "children": [body], "linked_params": links(["body"]),
            "repetition": {"count": nm.reps if sym_count else k, "sequence": seq}}
    total = int(sum(seq_terms(seq, k)))
    copies = [dict(copy.deepcopy(body), name=f"body_{j}") for j in range(total)]
    flat = {"name": "root", "input_params": list(params), "children": copies,
            "linked_params": links([c["name"] for c in copies])}
    inp = _inp(hier, cfg=cfg, followup=flat, count=k, total_copies=total)
    types = res_types(body)
    want_types = {"any": ("additive", "multiplicative"), "none": ("additive",), "only": ("multiplicative",)}[mul_mode]
    wanted = [x for x, t in types.items() if t in want_types]
    if not wanted:
        raise Skip("body has no resource of the type under test", inp)

    rh = _compile(hier)
    if sym_count:
        rh = _evaluate(rh, {nm.reps: k})
    rf = _compile(flat)
    diffs, und = [], []
    for x in wanted:
        ident = 0 if types[x] == "additive" else 1
        a = rh.resources[x].value if x in rh.resources else ident
        b = rf.resources[x].value if x in rf.resources else ident
        eq, wit = expr_equal(a, b, rng)
        if eq is False:
            diffs.append({"key": f"res:{x}", "type": types[x], "hierarchical": _short(a), "unrolled": _short(b),
                          "witness": wit})
        elif eq is None:
            und.append(x)
    return _verdict(inp, diffs, und, sequence=seq["type"], symbolic_count=sym_count)


@mr("BTQ-L1-03", TOOL, "L1", "Constant repetition equals count*multiplier explicit copies", NECESSARY,
    "repetitions.py:38-49 ConstantSequence docstring ('repeat an element `multiplier` times in each iteration') "
    "and get_sum/get_prod; combined with the roll-up rule of BTQ-L1-01/02")
@_traced
def l1_03(rng):
    return _unroll_case(rng, ("constant",), "any")


@mr("BTQ-L1-04", TOOL, "L1", "Arithmetic/geometric/custom repetition (additive) equals explicit copies", NECESSARY,
    "repetitions.py:61-71, 93-102, 152-164 sequence docstrings (number of repetitions per iteration) and get_sum; "
    "qref schema_v1.py ArithmeticSequenceV1/GeometricSequenceV1/CustomSequenceV1 docstrings")
@_traced
def l1_04(rng):
    return _unroll_case(rng, ("arithmetic", "geometric", "custom"), "none")


@mr("BTQ-L1-05", TOOL, "L1", "Non-constant repetition (multiplicative) equals explicit copies", OBSERVATION,
    "Not guaranteed: no documentation defines multiplicative resources under non-constant sequences; "
    "get_prod in repetitions.py:73-80, 104-105, 166-167 uses a different convention than ConstantSequence.get_prod")
@_traced
def l1_05(rng):
    return _unroll_case(rng, ("arithmetic", "geometric", "custom"), "only")


def _renaming_case(rng, make_names: Callable[[Names, random.Random], Names],
                   sym_map: Callable[[Names, Names], Callable[[str], str]], **over):
    seed, cfg, d = _draw(rng, **over)
    nm = cfg.names()
    nm2 = make_names(nm, rng)
    d2 = gen_tree(seed, cfg, nm2)
    inp = _inp(d, seed, cfg, followup=d2, names_followup=dataclasses.asdict(nm2))
    fn = sym_map(nm, nm2)
    src = {k: (v if isinstance(v, str) else _rename_syms(v, fn)) for k, v in _snapshot(_compile(d), deep=False).items()}
    fol = _snapshot(_compile(d2), deep=False)
    diffs, und = _compare(src, fol, rng)
    return _verdict(inp, diffs, und, shared_names=cfg.shared_names)


def _component_map(m: Dict[str, str], last: bool) -> Callable[[str], str]:
    """Rename path components of a (possibly namespaced) symbol name: all but the last, or only the last."""

    def fn(name: str) -> str:
        comps = name.split(".")
        if len(comps) == 1:
            return name
        if last:
            comps[-1] = m.get(comps[-1], comps[-1])
        else:
            comps[:-1] = [m.get(c, c) for c in comps[:-1]]
        return ".".join(comps)

    return fn


@mr("BTQ-L1-06", TOOL, "L1", "Renaming children does not change the root's resources", NECESSARY,
    "Child names are bound identifiers used only for connections, links and `child.resource` references "
    "(_compile.py:302-306, 412, 422); compile_routine docstring: result is defined in terms of global input parameters")
@_traced
def l1_06(rng):
    def mk(nm, r):
        alt = list(ALT_CHILD_POOL)
        r.shuffle(alt)
        return dataclasses.replace(nm, child=tuple(alt))

    return _renaming_case(rng, mk, lambda a, b: _component_map(dict(zip(a.child, b.child)), last=False))


@mr("BTQ-L1-07", TOOL, "L1", "Permuting children (and other list orders) does not change resources", NECESSARY,
    "Sum/product roll-up is commutative (_compile.py:408-426 iterates over sets); children order is only used "
    "for traversal, which follows connection topology (_routine.py:123-142)")
@_traced
def l1_07(rng):
    seed, cfg, d = _draw(rng)
    d2 = copy.deepcopy(d)
    for _, node in _walk(d2):
        for key in ("children", "linked_params", "resources", "connections", "ports"):
            if key in node:
                rng.shuffle(node[key])
        for lp in node.get("linked_params", []):
            rng.shuffle(lp["targets"])
        rng.shuffle(node["input_params"])
    inp = _inp(d, seed, cfg, followup=d2)
    diffs, und = _compare(_snapshot(_compile(d)), _snapshot(_compile(d2)), rng)
    return _verdict(inp, diffs, und)


@mr("BTQ-L1-08", TOOL, "L1", "Alpha-renaming routine-local parameters does not change the result", NECESSARY,
    "compile_routine docstring (_compile.py:123-126): compilation maps 'routine-local variables' to 'global "
    "input parameters', so the names of local parameters, local variables and port-size symbols are bound")
@_traced
def l1_08(rng):
    def mk(nm, r):
        return dataclasses.replace(nm, inner=ALT_INNER_POOL, port_leaf="sz", port_comp="wd", local="lv")

    return _renaming_case(rng, mk, lambda a, b: _component_map(dict(zip(a.inner, b.inner)), last=True))


@mr("BTQ-L1-09", TOOL, "L1", "Renaming root parameters renames them in the result (equivariance)", NECESSARY,
    "Root input parameters are the free symbols of the compiled routine (_compile.py:326-332); "
    "their names carry no meaning")
@_traced
def l1_09(rng):
    def mk(nm, r):
        return dataclasses.replace(nm, root=ALT_ROOT_POOL, root_port="Xin")

    def sm(a, b):
        m = dict(zip(a.root, b.root))
        m[a.root_port] = b.root_port
        return lambda name: m.get(name, name) if "." not in name else name

    return _renaming_case(rng, mk, sm)


@mr("BTQ-L1-10", TOOL, "L1", "Flattening one level of hierarchy does not change the root's resources", NECESSARY,
    "Roll-up is a sum/product over children at every level (docs step 2.5/2.7; _compile.py:381-427), hence "
    "associative; port sizes propagate along connections (_compile.py:200-206, 287-300)")
@_traced
def l1_10(rng):
    cfg = rand_cfg(rng, max_depth=rng.randint(2, 4), unlinked=0.0, deep=0.0, own_res=0.2)
    nm = cfg.names()
    st = {"n": 2}
    rparams = rng.sample(nm.root, rng.randint(1, 2)) + ([nm.root_port] if cfg.ports else [])
    mparams = rng.sample(nm.inner, rng.randint(1, 2))
    names = rng.sample(nm.child, rng.randint(1, 3) + rng.randint(0, 3))
    n_mid = min(len(names), rng.randint(1, 3))
    mid_children = [_gen_node(rng, cfg, nm, st, cn, 2)[0] for cn in names[:n_mid]]
    top_children = [_gen_node(rng, cfg, nm, st, cn, 1)[0] for cn in names[n_mid:]]
    mid_link = {(c["name"], p): rng.choice(mparams) for c in mid_children for p in c["input_params"]}
    root_link_mid = {p: rng.choice(rparams) for p in mparams}
    root_link_top = {(c["name"], p): rng.choice(rparams) for c in top_children for p in c["input_params"]}

    def to_lp(pairs):
        lp: Dict[str, List[str]] = {}
        for s, t in pairs:
            lp.setdefault(s, []).append(t)
        return [{"source": s, "targets": t} for s, t in lp.items()]

    mid = {"name": "mid", "input_params": mparams, "children": mid_children,
           "linked_params": to_lp((s, f"{c}.{p}") for (c, p), s in mid_link.items())}
    pos = rng.randint(0, len(top_children))
    kids = top_children[:pos] + [mid] + top_children[pos:]
    nested = {"name": "root", "input_params": rparams, "children": kids,
              "linked_params": to_lp([(s, f"mid.{p}") for p, s in root_link_mid.items()]
                                     + [(s, f"{c}.{p}") for (c, p), s in root_link_top.items()])}
    lifted = [dict(copy.deepcopy(c), name=f"mid_{c['name']}") for c in mid_children]
    fkids = top_children[:pos] + lifted + top_children[pos:]
    flat = {"name": "root", "input_params": rparams, "children": fkids,
            "linked_params": to_lp([(root_link_mid[s], f"mid_{c}.{p}") for (c, p), s in mid_link.items()]
                                   + [(s, f"{c}.{p}") for (c, p), s in root_link_top.items()])}
    if cfg.ports:
        mid["ports"], mid["connections"] = _ports(None, None), _chain([c["name"] for c in mid_children])
        nested["ports"], nested["connections"] = _ports(nm.root_port, None), _chain([c["name"] for c in kids])
        flat["ports"], flat["connections"] = _ports(nm.root_port, None), _chain([c["name"] for c in fkids])
    inp = _inp(nested, cfg=cfg, followup=flat)
    diffs, und = _compare(_snapshot(_compile(nested), deep=False), _snapshot(_compile(flat), deep=False), rng)
    return _verdict(inp, diffs, und)


def _undeepen(node: dict, counter: List[int]) -> int:
    """Rewrite deep links (`child.grandchild.param`) into chains of direct links, in place."""
    n = 0
    kids = {c["name"]: c for c in node.get("children", [])}
    for lp in node.get("linked_params", []):
        new_targets = []
        for t in lp["targets"]:
            comps = t.split(".")
            if len(comps) > 2:
                child, newp = kids[comps[0]], f"dl{counter[0]}"
                counter[0] += 1
                n += 1
                child["input_params"] = list(child.get("input_params", [])) + [newp]
                child.setdefault("linked_params", []).append({"source": newp, "targets": [".".join(comps[1:])]})
                new_targets.append(f"{comps[0]}.{newp}")
            else:
                new_targets.append(t)
        lp["targets"] = new_targets
    for c in node.get("children", []):
        n += _undeepen(c, counter)
    return n


@mr("BTQ-L1-11", TOOL, "L1", "A deep parameter link equals a chain of direct links", NECESSARY,
    "preprocessing.py:180-217 propagate_linked_params docstring: 'Turns parameter links of level deeper than "
    "one into sequence of direct links'; docs 'Compilation' preprocessing stage 1")
@_traced
def l1_11(rng):
    seed, cfg, d = _draw(rng, max_depth=rng.randint(2, 4), unlinked=0.5, deep=0.85)
    d2 = copy.deepcopy(d)
    n = _undeepen(d2, [0])
    inp = _inp(d, seed, cfg, followup=d2, n_deep_links=n)
    if n == 0:
        raise Skip("generated routine has no deep link", inp)
    diffs, und = _compare(_snapshot(_compile(d)), _snapshot(_compile(d2)), rng)
    return _verdict(inp, diffs, und, n_deep_links=n)


def _highwater_spec():
    return [{"name": HIGHWATER, "type": "qubits",
             "calculate": lambda routine, backend: bderived.calculate_highwater(routine, backend)}]


@mr("BTQ-L1-12", TOOL, "L1", "Qubit highwater: invariant under child-list order; bounds children and ports", NECESSARY,
    "derived_resources.py:29-71 calculate_highwater (children visited in topological order, value is a max over "
    "watermarks that include every child's highwater when children form a single chain) and its docstring")
@_traced
def l1_12(rng):
    seed, cfg, d = _draw(rng, ports=True, rep=0.0, other=False, ancillae=True, unlinked=0.0)
    d2 = copy.deepcopy(d)
    for _, node in _walk(d2):
        if "children" in node:
            rng.shuffle(node["children"])
    inp = _inp(d, seed, cfg, followup=d2)
    r1 = _compile(d, derived_resources=_highwater_spec())
    r2 = _compile(d2, derived_resources=_highwater_spec())
    pick = lambda snap: {k: v for k, v in snap.items() if k.endswith(f"res:{HIGHWATER}")}  # noqa: E731
    diffs, und = _compare(pick(_snapshot(r1)), pick(_snapshot(r2)), rng)
    # bound: at numeric points every routine's highwater >= its children's highwater and its own port sizes
    for _ in range(3):
        theta = _point(rng, r1.input_params)
        e = _evaluate(r1, theta)
        stack = [((), e)]
        while stack:
            path, node = stack.pop()
            hw = _numeric(node.resources[HIGHWATER].value, {})
            lower = [(f"port:{n}", p.size) for n, p in node.ports.items()]
            lower += [(f"child:{cn}", c.resources[HIGHWATER].value) for cn, c in node.children.items()]
            for label, val in lower:
                v = _numeric(val, {})
                if hw is not None and v is not None and hw < v and not _close(hw, v):
                    diffs.append({"key": "/".join(path) + f" highwater >= {label}", "point": theta,
                                  "highwater": _short(hw), "bound": _short(v)})
            stack.extend((path + (cn,), c) for cn, c in node.children.items())
    return _verdict(inp, diffs, und)


# --------------------------------------------------------------------------------------
# L3 - symbolic layer
# --------------------------------------------------------------------------------------
def _presubstitute(d: dict, theta: Dict[str, Any], new_params: List[str]) -> dict:
    """Bind root-level parameters to values *before* compilation.

    Declared root parameters become root local variables; promoted (unlinked) descendant
    parameters `a.b.p` are bound through a fresh root local variable linked to `a.b.p`.
    """
    d2 = copy.deepcopy(d)
    loc = dict(d2.get("local_variables", {}))
    lp = list(d2.get("linked_params", []))
    for j, (p, v) in enumerate(theta.items()):
        if "." in p:
            loc[f"pv{j}"] = str(v)
            lp.append({"source": f"pv{j}", "targets": [p]})
        else:
            loc[p] = str(v)
    d2["input_params"] = [p for p in d2["input_params"] if p not in theta] + list(new_params)
    d2["local_variables"] = loc
    if lp:
        d2["linked_params"] = lp
    return d2


@mr("BTQ-L3-01", TOOL, "L3", "Compile-then-evaluate equals substitute-then-compile", NECESSARY,
    "evaluate docstring (_evaluate.py:60-79 'Substitutes variables into compiled routine'); local variables are "
    "substituted during compilation (docs step 2.2; _compile.py:159-172, 270-278); compilation is substitution "
    "of parent expressions into children, which commutes with binding a parameter")
@_traced
def l3_01(rng):
    seed, cfg, d = _draw(rng)
    r = _compile(d)
    params = list(r.input_params)
    chosen = [p for p in params if rng.random() < 0.7] or params[:1]
    symbolic = rng.random() < 0.3
    fresh = ["Z0", "Z1"] if symbolic else []
    theta = {p: (gen_expr(rng, fresh, 1, int_only=True) if symbolic else rng.randint(1, 20)) for p in chosen}
    used = [z for z in fresh if any(z in str(v) for v in theta.values())]
    d2 = _presubstitute(d, theta, used)
    inp = _inp(d, seed, cfg, followup=d2, assignments=theta)
    if not chosen:
        raise Skip("routine has no parameters", inp)
    a = _snapshot(_evaluate(r, theta))
    b = _snapshot(_compile(d2))
    diffs, und = _compare(a, b, rng)
    return _verdict(inp, diffs, und, symbolic_values=symbolic)


@mr("BTQ-L3-02", TOOL, "L3", "Staged evaluation equals one-shot evaluation, in any order", NECESSARY,
    "evaluate docstring (_evaluate.py:60-79): assignments map 'a subset of input params' to values; numeric "
    "substitutions of distinct symbols commute")
@_traced
def l3_02(rng):
    seed, cfg, d = _draw(rng)
    r = _compile(d)
    theta = _point(rng, r.input_params, 1, 20)
    keys = list(theta)
    rng.shuffle(keys)
    cut = rng.randint(0, len(keys))
    t1, t2 = {k: theta[k] for k in keys[:cut]}, {k: theta[k] for k in keys[cut:]}
    inp = _inp(d, seed, cfg, theta1=t1, theta2=t2)
    if len(keys) < 2:
        raise Skip("fewer than two parameters", inp)
    full = _snapshot(_evaluate(r, theta))
    s12 = _snapshot(_evaluate(_evaluate(r, t1), t2))
    s21 = _snapshot(_evaluate(_evaluate(r, t2), t1))
    d1, u1 = _compare(full, s12, rng)
    d2, u2 = _compare(full, s21, rng)
    return _verdict(inp, d1 + d2, u1 + u2)


def _expected_rollup(dnode: dict, typ: str, vals: List[Any], count):
    """Numeric value a parent must have given its children's values (None = not checked)."""
    rep = dnode.get("repetition")
    nums = [_numeric(v, {}) for v in vals]
    if any(v is None for v in nums):
        return None
    if rep is None:
        out = sympy.Float(0 if typ == "additive" else 1, 40)
        for v in nums:
            out = out + v if typ == "additive" else out * v
        return out
    c = _numeric(count, {})
    if c is None or c % 1 != 0 or c < 0 or len(nums) != 1:   # NB: sympy Float(2.0) != Integer(2)
        return None
    k, seq = int(c), rep["sequence"]
    if seq["type"] == "closed_form":
        if typ != "additive":
            return None
        total = sympy.sympify(seq["sum"]).subs(sympy.Symbol(seq["num_terms_symbol"]), k)
    else:
        if typ != "additive" and seq["type"] != "constant":
            return None
        if k > 5000:
            return None
        total = sum(seq_terms(seq, k))
    total = _numeric(total, {})
    if total is None:
        return None
    return nums[0] * total if typ == "additive" else nums[0] ** total


@mr("BTQ-L3-03", TOOL, "L3", "Evaluated tree is pointwise consistent with the roll-up rules", NECESSARY,
    "Docs step 2.5-2.7 and _compile.py:209-249, 381-427 (roll-up and repetition rules); evaluate substitutes the "
    "same assignments at every level (_evaluate.py:91-119)")
@_traced
def l3_03(rng):
    seed, cfg, d = _draw(rng)
    r = _compile(d)
    theta = _point(rng, r.input_params, 1, 12)
    e = _evaluate(r, theta)
    inp = _inp(d, seed, cfg, theta=theta)
    diffs, checked = [], 0
    stack = [((), d, e)]
    while stack:
        path, dnode, enode = stack.pop()
        declared = {x["name"] for x in dnode.get("resources", [])}
        kids = [(c, enode.children[c["name"]]) for c in dnode.get("children", [])]
        for name, res in enode.resources.items():
            typ = res.type.value
            if name in declared or typ not in ("additive", "multiplicative") or not kids:
                continue
            vals = [k.resources[name].value for _, k in kids
                    if name in k.resources and k.resources[name].type == res.type]
            count = enode.repetition.count if enode.repetition is not None else None
            exp = _expected_rollup(dnode, typ, vals, count)
            got = _numeric(res.value, {})
            if exp is None or got is None:
                continue
            checked += 1
            if not _close(exp, got):
                diffs.append({"key": "/".join(path) + f" res:{name}", "expected_from_children": _short(exp),
                              "got": _short(got)})
        stack.extend((path + (c["name"],), c, k) for c, k in kids)
    # the symbolic root expression, evaluated independently with sympy, must agree with bartiq.evaluate
    for name, res in r.resources.items():
        a, b = _numeric(res.value, theta), _numeric(e.resources[name].value, {})
        if a is None or b is None:
            continue
        checked += 1
        if not _close(a, b):
            diffs.append({"key": f"root res:{name} symbolic-vs-evaluate", "sympy": _short(a), "bartiq": _short(b)})
    if not checked and not diffs:
        raise Skip("nothing numerically checkable", inp)
    return _verdict(inp, diffs, [], checked=checked)


@mr("BTQ-L3-04", TOOL, "L3", "Recompiling a compiled routine leaves root resources and ports unchanged", OBSERVATION,
    "Not guaranteed: no documentation states that compile_routine accepts its own output; expected only because "
    "compiled resources are already expressed in global parameters")
@_traced
def l3_04(rng):
    seed, cfg, d = _draw(rng, rep=0.0)  # precondition: no repetition (see spec: recompilation is then rejected)
    inp = _inp(d, seed, cfg)
    res = _compile_result(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = res.to_qref()
        r2 = _compile_raw(q).routine
    diffs, und = _compare(_snapshot(res.routine, deep=False), _snapshot(r2, deep=False), rng)
    return _verdict(inp, diffs, und)


_SUBPROCESS_SCRIPT = r"""
import json, sys, warnings
warnings.simplefilter("ignore")
import sympy, bartiq
def snap(r, prefix=""):
    out = {}
    for n, res in r.resources.items():
        out[prefix + "res:" + n] = sympy.srepr(sympy.sympify(res.value))
    for n, p in r.ports.items():
        out[prefix + "port:" + n] = sympy.srepr(sympy.sympify(p.size))
    for cn, c in r.children.items():
        out.update(snap(c, prefix + cn + "/"))
    return out
_F = getattr(bartiq.compilation, "CompilationFlags", None)
_KW = {} if _F is None else {"compilation_flags": _F.EXPAND_RESOURCES}
print(json.dumps(snap(bartiq.compile_routine(json.load(sys.stdin), **_KW).routine)))
"""


def _srepr_snapshot(r, prefix: str = "") -> Dict[str, str]:
    out = {}
    for n, res in r.resources.items():
        out[f"{prefix}res:{n}"] = sympy.srepr(_S(res.value))
    for n, p in r.ports.items():
        out[f"{prefix}port:{n}"] = sympy.srepr(_S(p.size))
    for cn, c in r.children.items():
        out.update(_srepr_snapshot(c, f"{prefix}{cn}/"))
    return out


def _from_srepr(s: str):
    return sympy.sympify(s, locals={"log2": _sym_log2})


@mr("BTQ-L3-05", TOOL, "L3", "Compilation is deterministic (same process; fresh process with another hash seed)",
    NECESSARY,
    "compile_routine is documented as a function of its arguments only (_compile.py:114-138); no randomness or "
    "global state is documented")
@_traced
def l3_05(rng):
    seed, cfg, d = _draw(rng)
    cross = rng.random() < 0.1
    hash_seed = rng.randint(1, 10 ** 6)
    inp = _inp(d, seed, cfg, cross_process=cross, hash_seed=hash_seed)
    r1, r2 = _compile(d), _compile(d)
    diffs, und = _compare(_snapshot(r1), _snapshot(r2), rng)
    t1, t2 = _srepr_snapshot(r1), _srepr_snapshot(r2)
    textual = t1 == t2
    if cross and not diffs:
        env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
        proc = subprocess.run([sys.executable, "-c", _SUBPROCESS_SCRIPT], env=env, text=True, capture_output=True,
                              input=json.dumps({"version": "v1", "program": d}), timeout=120)
        if proc.returncode != 0:
            raise RuntimeError("subprocess compile failed: " + proc.stderr[-1500:])
        t3 = json.loads(proc.stdout.strip().splitlines()[-1])
        if t3 != t1:
            textual = False
            a = {k: _from_srepr(v) for k, v in t1.items()}
            b = {k: _from_srepr(v) for k, v in t3.items()}
            d3, u3 = _compare(a, b, rng)
            diffs += d3
            und += u3
    return _verdict(inp, diffs, und, textual_identical=textual)


@mr("BTQ-L3-06", TOOL, "L3", "All accepted input forms of the same routine compile identically", NECESSARY,
    "compile_routine signature (_compile.py:114-122: SchemaV1 | RoutineV1 | Routine); qref.functools.ensure_routine "
    "docstring (dict / SchemaV1 / RoutineV1 denote the same routine); Routine.from_qref/to_qref (_routine.py:155-181)")
@_traced
def l3_06(rng):
    seed, cfg, d = _draw(rng)
    inp = _inp(d, seed, cfg)
    full = {"version": "v1", "program": d}
    base = _snapshot(_compile(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        schema = SchemaV1(**copy.deepcopy(full))
        routine_obj = bartiq.Routine.from_qref(SchemaV1(**copy.deepcopy(full)), BACKEND)
        forms = {
            "SchemaV1": schema,
            "RoutineV1": SchemaV1(**copy.deepcopy(full)).program,
            "json_roundtrip": json.loads(schema.model_dump_json()),
            "Routine": routine_obj,
            "Routine.to_qref": routine_obj.to_qref(BACKEND),
        }
        diffs, und = [], []
        for label, form in forms.items():
            r = _compile_raw(form).routine
            dd, uu = _compare(base, _snapshot(r), rng)
            diffs += [dict(x, form=label) for x in dd]
            und += uu
    return _verdict(inp, diffs, und)


@mr("BTQ-L3-07", TOOL, "L3", "A compiled routine survives a QREF export/import round trip", NECESSARY,
    "CompilationResult.to_qref (_compile.py:109-111 'Converts `routine` to QREF'), routine_to_qref and "
    "CompiledRoutine.from_qref (_routine.py:192-201, 268-279 'Exports'/'Load ... from a QREF definition')")
@_traced
def l3_07(rng):
    seed, cfg, d = _draw(rng, sym_seq=0.15)
    inp = _inp(d, seed, cfg)
    res = _compile_result(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = res.to_qref()
        r_obj = bartiq.CompiledRoutine.from_qref(q, BACKEND)
        r_json = bartiq.CompiledRoutine.from_qref(json.loads(q.model_dump_json()), BACKEND)
    base = _snapshot(res.routine)
    d1, u1 = _compare(base, _snapshot(r_obj), rng)
    d2, u2 = _compare(base, _snapshot(r_json), rng)
    theta = _point(rng, res.routine.input_params, 1, 12)
    d3, u3 = _compare(_snapshot(_evaluate(res.routine, theta)), _snapshot(_evaluate(r_json, theta)), rng)
    return _verdict(inp, d1 + d2 + d3, u1 + u2 + u3, theta=theta)


@mr("BTQ-L3-08", TOOL, "L3", "Result-neutral options do not change the result", NECESSARY,
    "skip_verification only skips checks (_compile.py:139-148); propagate_child_resources deprecation message: "
    "'this is now handled directly in the compilation' (preprocessing.py:43-46); evaluate with no assignments "
    "substitutes nothing (_evaluate.py:80-88); derived resources are added without touching others "
    "(_compile.py:353-378); an empty aggregation dictionary aggregates nothing (transform.py:73-144)")
@_traced
def l3_08(rng):
    seed, cfg, d = _draw(rng)
    inp = _inp(d, seed, cfg)
    base_r = _compile(d)
    base = _snapshot(base_r)
    variants = {
        "skip_verification": _snapshot(_compile(d, skip_verification=True)),
        "propagate_child_resources": _snapshot(_compile(
            d, preprocessing_stages=(bpre.propagate_child_resources, *bpre.DEFAULT_PREPROCESSING_STAGES))),
        "evaluate_empty": _snapshot(_evaluate(base_r, {})),
        "empty_aggregation": _snapshot(_compile(d, postprocessing_stages=[bpost.aggregate_resources({})])),
    }
    derived = _snapshot(_compile(d, derived_resources=[
        {"name": "zz_derived", "type": "additive", "calculate": lambda routine, backend: 1}]))
    variants["derived_resource"] = {k: v for k, v in derived.items() if not k.endswith(":zz_derived")}
    diffs, und = [], []
    for label, snap in variants.items():
        dd, uu = _compare(base, snap, rng)
        diffs += [dict(x, variant=label) for x in dd]
        und += uu
    return _verdict(inp, diffs, und)


@mr("BTQ-L3-09", TOOL, "L3", "Resource aggregation is linear and composes over nested dictionaries", NECESSARY,
    "transform.py:73-101 add_aggregated_resources docstring (decomposition 'into more fundamental components along "
    "with their respective multipliers'), 147-192 nested expansion; postprocessing.py:26-45 aggregate_resources is "
    "'just a wrapper'")
@_traced
def l3_09(rng):
    seed, cfg, d = _draw(rng, mul=False, other=False)
    a, b = rng.sample(ADD, 2)
    c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
    c1v: Any = c1 if rng.random() < 0.7 else f"{c1}*Q"
    inp = _inp(d, seed, cfg, aggregation={a: {b: c1v}, b: {"base_gate": c2}})
    r = _compile(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = btransform.add_aggregated_resources(r, {a: {b: c1v}, b: {"base_gate": c2}})
        step1 = btransform.add_aggregated_resources(r, {a: {b: c1v}})
        step2 = btransform.add_aggregated_resources(step1, {b: {"base_gate": c2}})
    post = _compile(d, postprocessing_stages=[bpost.aggregate_resources({a: {b: c1v}, b: {"base_gate": c2}})])
    # expected by linearity, node by node
    c1e = BACKEND.as_expression(c1v) if isinstance(c1v, str) else c1
    expected: Dict[str, Any] = {}
    stack = [("", r)]
    while stack:
        prefix, node = stack.pop()
        for n, p in node.ports.items():
            expected[f"{prefix}port:{n}"] = p.size
        if node.repetition is not None:
            expected[f"{prefix}rep:count"] = node.repetition.count
        va = node.resources[a].value if a in node.resources else None
        vb = node.resources[b].value if b in node.resources else None
        for n, res in node.resources.items():
            if n not in (a, b):
                expected[f"{prefix}res:{n}"], expected[f"{prefix}type:{n}"] = res.value, res.type.value
        if va is not None or vb is not None:
            total = (c1e * c2 * _S(va) if va is not None else 0) + (c2 * _S(vb) if vb is not None else 0)
            expected[f"{prefix}res:base_gate"] = total
            expected[f"{prefix}type:base_gate"] = "additive"
        stack.extend((f"{prefix}{cn}/", c) for cn, c in node.children.items())
    diffs, und = [], []
    for label, got in (("nested", nested), ("two_steps", step2), ("postprocessing_stage", post)):
        dd, uu = _compare(expected, _snapshot(got), rng)
        diffs += [dict(x, variant=label) for x in dd]
        und += uu
    return _verdict(inp, diffs, und)


@mr("BTQ-L3-10", TOOL, "L3", "Connected ports have equal compiled sizes", NECESSARY,
    "Docs 'Compilation' step 2.3-2.4 and 2.8; _compile.py:200-206, 287-300, 321-324 (the compiled size of a source "
    "port is passed as the size of the port it is connected to)")
@_traced
def l3_10(rng):
    seed, cfg, d = _draw(rng, ports=True)
    inp = _inp(d, seed, cfg)
    r = _compile(d)
    diffs, und, stack = [], [], [((), r)]
    while stack:
        path, node = stack.pop()
        for src, tgt in node.connections.items():
            sizes = []
            for ep in (src, tgt):
                owner = node if ep.routine_name is None else node.children[ep.routine_name]
                sizes.append(owner.ports[ep.port_name].size)
            eq, wit = expr_equal(sizes[0], sizes[1], rng)
            label = "/".join(path) + f" {src.routine_name}.{src.port_name}->{tgt.routine_name}.{tgt.port_name}"
            if eq is False:
                diffs.append({"key": label, "source_size": _short(sizes[0]), "target_size": _short(sizes[1]),
                              "witness": wit})
            elif eq is None:
                und.append(label)
        stack.extend((path + (cn,), c) for cn, c in node.children.items())
    return _verdict(inp, diffs, und)


@mr("BTQ-L3-11", TOOL, "L3", "Integer-valued resources evaluate to exact integers", OBSERVATION,
    "Not guaranteed: sympy_backend.py:38, 116-132 rounds numeric values through a 15-digit float "
    "(NUM_DIGITS_PRECISION); exactness is expected by users counting gates but is not documented")
@_traced
def l3_11(rng):
    cfg = rand_cfg(rng, ports=False, rep=0.0, own_res=0.0, local_vars=0.0, mul=False, other=False)
    seed = rng.getrandbits(48)
    d = gen_tree(seed, cfg)
    for _, node in _walk(d):   # make every resource an integer polynomial-like expression
        for res in node.get("resources", []):
            res["value"] = gen_expr(rng, list(node["input_params"]), 2, int_only=True)
    _inp(d, cfg=cfg)
    r = _compile(d)
    hi = rng.choice([20, 10 ** 3, 10 ** 5, 10 ** 7])
    theta = _point(rng, r.input_params, 1, hi)
    inp = _inp(d, cfg=cfg, theta=theta)
    e = _evaluate(r, theta)
    diffs = []
    for name, res in r.resources.items():
        exact = _S(res.value).xreplace({sympy.Symbol(k): sympy.Integer(v) for k, v in theta.items()}).doit()
        if not exact.is_Integer:
            continue
        got = e.resources[name].value
        if not (isinstance(got, int) or getattr(got, "is_Integer", False)) or int(got) != int(exact):
            diffs.append({"key": f"res:{name}", "exact": _short(exact), "bartiq": _short(got),
                          "bartiq_type": type(got).__name__, "exact_digits": len(str(abs(int(exact))))})
    return _verdict(inp, diffs, [])


@mr("BTQ-L3-12", TOOL, "L3", "Expression-valued assignments in evaluate are applied simultaneously", OBSERVATION,
    "Not guaranteed: evaluate docstring (_evaluate.py:60-79) describes assignments as a mapping but does not say "
    "whether substitution is simultaneous; sympy_backend.py:189-191 uses sequential expr.subs(list)")
@_traced
def l3_12(rng):
    seed, cfg, d = _draw(rng)
    r = _compile(d)
    params = [p for p in r.input_params]
    inp = _inp(d, seed, cfg)
    if len(params) < 2:
        raise Skip("fewer than two parameters", inp)
    p, q = rng.sample(params, 2)
    mode = rng.choice(["swap", "chain"])
    assign = {p: q, q: p} if mode == "swap" else {p: f"{q} + 1", q: rng.randint(1, 9)}
    if rng.random() < 0.5:
        assign = dict(reversed(list(assign.items())))
    inp["assignments"] = assign
    e = _evaluate(r, assign)
    repl = {sympy.Symbol(k): (BACKEND.as_expression(v) if isinstance(v, str) else sympy.Integer(v))
            for k, v in assign.items()}
    expected = {k: (v if isinstance(v, str) else _S(v).xreplace(repl)) for k, v in _snapshot(r, deep=False).items()}
    diffs, und = _compare(expected, _snapshot(e, deep=False), rng)
    return _verdict(inp, diffs, und, mode=mode)


# --------------------------------------------------------------------------------------
# Round 2 (2026-12-18): framework-guided gap filling.
# Added after the first campaign; results/framework/round2.json lists these relations.
# --------------------------------------------------------------------------------------
def _monotone_cfg(rng, **over) -> Cfg:
    """Generator settings under which every leaf / declared expression is non-negative and non-decreasing in
    its (positive integer) parameters: no local variables, ancillae or ports (the only places where gen_expr is
    called with int_only=True, i.e. with '%'), no multiplicative / other resources, numeric sequences only."""
    base = dict(ports=False, local_vars=0.0, ancillae=False, mul=False, other=False, sym_seq=0.0)
    base.update(over)
    return rand_cfg(rng, **base)


@mr("BTQ-L1-13", TOOL, "L1", "Increasing a parameter never lowers an additive resource (monotone leaf costs)",
    NECESSARY,
    "Pattern GROW. Docs 'Compilation' step 2.5/2.7 and _compile.py:447-493 _generate_arithmetic_resources docstring "
    "('value of a resource is equal to sum ... of the resources of it's children'); repetitions.py sequence "
    "get_sum (count*multiplier for constant, sums of non-negative terms for arithmetic/geometric/custom/closed "
    "form). Sums and non-negative multiples of non-decreasing non-negative functions are non-decreasing, so the "
    "condition holds when every declared cost is non-negative and non-decreasing in its parameters. Bartiq does "
    "not document non-negativity, so this is a precondition on our inputs (_monotone_cfg: built only from "
    "+, *, max, min, floor, ceiling, log2, sqrt of positive symbols and constants). Compiled root expressions are "
    "evaluated by simultaneous substitution (not by bartiq.evaluate, see BTQ-L3-12)")
@_traced
def l1_13(rng):
    cfg = _monotone_cfg(rng)
    seed = rng.getrandbits(48)
    d = gen_tree(seed, cfg)
    _inp(d, seed, cfg)
    r = _compile(d)
    params = sorted(str(p) for p in r.input_params)
    if not params:
        raise Skip("routine has no parameters", _inp(d, seed, cfg))
    theta = _point(rng, params, 1, 12)
    p = rng.choice(params)
    theta2 = dict(theta, **{p: theta[p] + rng.randint(1, 6)})
    inp = _inp(d, seed, cfg, theta=theta, theta_grown=theta2, grown=p)
    diffs, und, vals = [], [], {}
    for name, res in r.resources.items():
        if res.type.value != "additive":
            continue
        try:
            with _time_limit(4.0):
                v1, v2 = _numeric(res.value, theta), _numeric(res.value, theta2)
        except _Timeout:
            und.append(name)
            continue
        if v1 is None or v2 is None:
            und.append(name)
            continue
        vals[name] = [float(v1), float(v2)]
        if v2 < v1 and not _close(v1, v2):
            diffs.append({"key": f"res:{name}", "at_theta": _short(v1), "at_grown": _short(v2),
                          "expr": _short(res.value)})
    if not vals and not diffs:
        raise Skip("no additive resource could be evaluated", inp)
    return _verdict(inp, diffs, [], values=vals, not_evaluable=und)


@mr("BTQ-L1-14", TOOL, "L1", "Scaling every leaf cost of one additive resource by k scales it by k at every node",
    NECESSARY,
    "Pattern SCALE (Lemma 4, cost prefactor). Docs 'Compilation' step 2.5/2.7 and _compile.py:447-493 (parent = "
    "sum of the children's additive resources); repetitions.py get_sum (body resource times a count or a sum of "
    "sequence terms). Every node's additive resource is therefore a sum of leaf costs with coefficients that do not "
    "depend on the costs, i.e. positively homogeneous of degree 1 in them, with no rounding in between (the leaf "
    "expression is multiplied as a whole). Inputs without explicitly declared composite resources (own_res=0), "
    "which would otherwise be a second, unscaled source of cost")
@_traced
def l1_14(rng):
    cfg = rand_cfg(rng, own_res=0.0, mul=rng.random() < 0.5, other=rng.random() < 0.5)
    seed = rng.getrandbits(48)
    d = gen_tree(seed, cfg)
    present = sorted({res["name"] for _, n in _walk(d) for res in n.get("resources", []) if res["name"] in ADD})
    if not present:
        raise Skip("no additive resource", _inp(d, seed, cfg))
    x = rng.choice(present)
    k = rng.randint(2, 9)
    d2 = copy.deepcopy(d)
    for _, node in _walk(d2):
        for res in node.get("resources", []):
            if res["name"] == x:
                res["value"] = f"{k}*({res['value']})"
    inp = _inp(d, seed, cfg, followup=d2, resource=x, k=k)
    sa, sb = _snapshot(_compile(d)), _snapshot(_compile(d2))
    expected = {key: (k * _S(v) if key.split("/")[-1] == f"res:{x}" else v) for key, v in sa.items()}
    diffs, und = _compare(expected, sb, rng)
    return _verdict(inp, diffs, und, resource=x, k=k)
