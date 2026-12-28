"""Metamorphic relations for Microsoft QRE v3 (qdk.qre). See docs/mr_spec.md."""
from __future__ import annotations

import copy
import math
import random

from .. import circ, qre3
from ..core import NECESSARY, OBSERVATION, Skip, mr, ok, violation

T = "qre3"
SRC = "qdk v1.35.0 source/qre/src"


# ------------------------------------------------------------------ generators
def gen_arch(rng: random.Random) -> dict:
    g = rng.choice([10, 20, 50, 100, 200, 1000, rng.randint(1, 2000)])
    return {"error_rate": 10 ** rng.uniform(-5.0, -3.05),
            "gate_time": g,
            "measurement_time": rng.choice([g, 2 * g, rng.randint(1, 3000)]),
            "two_qubit_gate_time": rng.choice([None, g, rng.randint(1, 2000)])}


def gen_budget(rng) -> float:
    return 10 ** rng.uniform(-4, -0.3)


def gen_isa(rng) -> str:
    return rng.choice(["sc+litinski19", "sc+litinski19", "sc+roundbased"])


def gen_est_input(rng, **kw) -> dict:
    return {"spec": circ.random_spec(rng, **kw), "arch": gen_arch(rng),
            "isa": gen_isa(rng), "max_error": gen_budget(rng)}


def est(inp, **over):
    a = dict(inp)
    a.update(over)
    return qre3.estimate(a["spec"], a["arch"], a["isa"], a["max_error"],
                         use_graph=a.get("use_graph", True),
                         trace_query=a.get("trace_query"),
                         composition=a.get("composition", "union"))


def need(frontier, inp):
    if not frontier:
        raise Skip("source input has no feasible estimate", inp)
    return frontier


def psspc_params(rng):
    return {"num_ts_per_rotation": rng.randint(5, 20), "ccx_magic_states": rng.random() < 0.5}


def pss(spec, pp):
    return qre3.psspc(spec, **pp)


# ====================================================================== L1
@mr("QRE3-L1-01", T, "L1", "Concatenation: gate counts add", NECESSARY,
    f"Trace.gate_counts sums multiplicities over all gates ({SRC}/trace.rs gate_counts).")
def l1_concat_counts(rng):
    n = rng.randint(1, 20)
    a = {"n": n, "ops": circ.random_ops(rng, n, rng.randint(1, 30))}
    b = {"n": n, "ops": circ.random_ops(rng, n, rng.randint(1, 30))}
    ab = {"n": n, "ops": a["ops"] + b["ops"]}
    ca, cb, cab = (qre3.trace_summary(qre3.build_trace(s)) for s in (a, b, ab))
    exp = dict(ca["gate_counts"])
    for k, v in cb["gate_counts"].items():
        exp[k] = exp.get(k, 0) + v
    inp = {"a": a, "b": b}
    if exp != cab["gate_counts"] or ca["num_gates"] + cb["num_gates"] != cab["num_gates"]:
        return violation(inp, expected=exp, actual=cab["gate_counts"])
    return ok(inp)


@mr("QRE3-L1-02", T, "L1", "Qubit relabelling leaves trace metrics and PSSPC output unchanged",
    NECESSARY, "Depth, gate counts and the PSSPC counters depend on qubits only through "
    "which gates share a qubit; a permutation of labels preserves this.")
def l1_relabel(rng):
    s = circ.random_spec(rng)
    perm = list(range(s["n"]))
    rng.shuffle(perm)
    s2 = {"n": s["n"], "ops": circ.relabel(s["ops"], perm)}
    pp = psspc_params(rng)
    a, b = qre3.trace_summary(qre3.build_trace(s)), qre3.trace_summary(qre3.build_trace(s2))
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "perm": perm, "psspc": pp}
    if a != b or pa != pb:
        return violation(inp, src=a, fol=b, psspc_src=pa, psspc_fol=pb)
    return ok(inp)


def _blocky_spec(rng):
    for _ in range(50):
        s = circ.random_spec(rng, max_qubits=10, max_len=20)
        if circ.has_blocks(s["ops"]):
            return s
    raise Skip("no block generated")


@mr("QRE3-L1-03", T, "L1", "Repeated block vs explicit unrolling: gate counts and magic-state counts",
    NECESSARY, "A block with repetitions r denotes r executions of its body; Trace.flatten() "
    "is documented to yield gates 'once per repetition'. Counts are multiplicity-weighted sums.")
def l1_unroll_counts(rng):
    s = _blocky_spec(rng)
    u = {"n": s["n"], "ops": circ.unroll(s["ops"])}
    pp = psspc_params(rng)
    a, b = qre3.trace_summary(qre3.build_trace(s)), qre3.trace_summary(qre3.build_trace(u))
    pa, pb = pss(s, pp), pss(u, pp)
    inp = {"spec": s, "psspc": pp}
    if (a["gate_counts"] != b["gate_counts"] or a["num_gates"] != b["num_gates"]
            or pa["resource_states"] != pb["resource_states"]
            or pa["qubits"] != pb["qubits"]
            or not math.isclose(pa["base_error"], pb["base_error"], rel_tol=1e-12, abs_tol=0)):
        return violation(inp, src=a, fol=b, psspc_src=pa, psspc_fol=pb)
    return ok(inp)


@mr("QRE3-L1-04", T, "L1", "Repeated block vs explicit unrolling: Trace.depth", OBSERVATION,
    "Not guaranteed: depth of a block may be defined compositionally (block as a rigid box).")
def l1_unroll_depth(rng):
    s = _blocky_spec(rng)
    u = {"n": s["n"], "ops": circ.unroll(s["ops"])}
    a, b = qre3.build_trace(s).depth, qre3.build_trace(u).depth
    inp = {"spec": s}
    if a != b:
        return violation(inp, depth_blocks=a, depth_unrolled=b)
    return ok(inp)


@mr("QRE3-L1-05", T, "L1", "Repeated block vs explicit unrolling: PSSPC logical depth", OBSERVATION,
    "Not guaranteed: PSSPC's rotation-depth counter iterates gates with multiplicities.")
def l1_unroll_psspc_depth(rng):
    s = _blocky_spec(rng)
    u = {"n": s["n"], "ops": circ.unroll(s["ops"])}
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(u, pp)
    inp = {"spec": s, "psspc": pp}
    if pa["depth"] != pb["depth"]:
        return violation(inp, depth_blocks=pa["depth"], depth_unrolled=pb["depth"])
    return ok(inp)


@mr("QRE3-L1-06", T, "L1", "Inserting single-qubit Clifford gates leaves PSSPC output unchanged",
    NECESSARY, "PSSPC (Beverland et al. 2022, App. D) charges only T, CCZ/CCiX, rotations and "
    "measurements; Cliffords are absorbed into the Pauli frame. psspc.rs: a Clifford touching "
    "one qubit leaves every counter unchanged.")
def l1_clifford_1q(rng):
    s = circ.random_spec(rng)
    k = rng.randint(1, 10)

    def ins(op):
        out = [op]
        if rng.random() < 0.3:
            out.insert(rng.randint(0, 1), ["g", rng.choice(circ.CLIFFORD_1Q), [rng.randrange(s["n"])], []])
        return out

    s2 = {"n": s["n"], "ops": circ.map_gates(s["ops"], ins)}
    for _ in range(k):
        s2["ops"].insert(rng.randint(0, len(s2["ops"])),
                         ["g", rng.choice(circ.CLIFFORD_1Q), [rng.randrange(s["n"])], []])
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "followup": s2, "psspc": pp}
    if pa != pb:
        return violation(inp, src=pa, fol=pb)
    return ok(inp)


@mr("QRE3-L1-07", T, "L1", "Inserting two-qubit Clifford gates: magic states unchanged, depth not smaller",
    NECESSARY, "Multi-qubit Cliffords carry no magic-state cost but synchronise the rotation "
    "depth of their qubits (psspc.rs), so rotation depth, hence logical depth, cannot decrease.")
def l1_clifford_2q(rng):
    s = circ.random_spec(rng, blocks=False)
    if s["n"] < 2:
        raise Skip("needs >= 2 qubits")
    s2 = copy.deepcopy(s)
    for _ in range(rng.randint(1, 10)):
        s2["ops"].insert(rng.randint(0, len(s2["ops"])),
                         ["g", rng.choice(circ.CLIFFORD_2Q), rng.sample(range(s["n"]), 2), []])
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "followup": s2, "psspc": pp}
    if (pa["resource_states"] != pb["resource_states"] or pa["qubits"] != pb["qubits"]
            or pa["base_error"] != pb["base_error"] or pb["depth"] < pa["depth"]):
        return violation(inp, src=pa, fol=pb)
    return ok(inp)


_SUBST = [circ.T_LIKE, circ.CCX_LIKE, circ.ROT_1Q, circ.ROT_2Q, circ.MEAS, circ.CLIFFORD_1Q]


@mr("QRE3-L1-08", T, "L1", "Replacing a gate by a Clifford-equivalent gate of the same class "
    "leaves PSSPC output unchanged", NECESSARY,
    "T/T†/√√X..., CCX/CCY/CCZ, RX/RY/RZ, and Pauli measurements in different bases are related "
    "by Clifford conjugation; instruction_ids.rs classifies them into the same is_*_like class.")
def l1_substitute(rng):
    s = circ.random_spec(rng)

    def sub(op):
        for fam in _SUBST:
            if op[1] in fam and rng.random() < 0.7:
                return [["g", rng.choice(fam), op[2], op[3]]]
        return [op]

    s2 = {"n": s["n"], "ops": circ.map_gates(s["ops"], sub)}
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "followup": s2, "psspc": pp}
    if pa != pb:
        return violation(inp, src=pa, fol=pb)
    return ok(inp)


@mr("QRE3-L1-09", T, "L1", "CCX as magic state vs decomposed: T(False) = T(True) + 4*CCX(True)",
    NECESSARY, "PSSPC docstring: with ccx_magic_states=False CCX gates are 'decomposed into T "
    "gates'; psspc.rs num_magic_states uses 4 T per CCX; depth formula is independent of the flag.")
def l1_ccx_magic(rng):
    s = circ.random_spec(rng)
    k = rng.randint(5, 20)
    a = qre3.psspc(s, k, False)
    b = qre3.psspc(s, k, True)
    inp = {"spec": s, "num_ts_per_rotation": k}
    ta, tb, cb = a["resource_states"].get("T", 0), b["resource_states"].get("T", 0), b["resource_states"].get("CCX", 0)
    if ta != tb + 4 * cb or a["depth"] != b["depth"] or a["qubits"] != b["qubits"] or a["resource_states"].get("CCX", 0) != 0:
        return violation(inp, decomposed=a, magic=b)
    return ok(inp)


@mr("QRE3-L1-10", T, "L1", "Concatenation under PSSPC: magic states add; max(d1,d2) <= depth <= d1+d2",
    NECESSARY, "Magic-state counts are sums over gates; logical depth is a sum over gates plus "
    "num_ts_per_rotation*rotation_depth, and rotation depth is sub-additive and monotone under "
    "concatenation.")
def l1_concat_psspc(rng):
    n = rng.randint(1, 20)
    a = {"n": n, "ops": circ.random_ops(rng, n, rng.randint(1, 30))}
    b = {"n": n, "ops": circ.random_ops(rng, n, rng.randint(1, 30))}
    ab = {"n": n, "ops": a["ops"] + b["ops"]}
    pp = psspc_params(rng)
    pa, pb, pab = pss(a, pp), pss(b, pp), pss(ab, pp)
    inp = {"a": a, "b": b, "psspc": pp}
    exp = dict(pa["resource_states"])
    for k, v in pb["resource_states"].items():
        exp[k] = exp.get(k, 0) + v
    exp = {k: v for k, v in exp.items()}
    good = (exp == pab["resource_states"]
            and max(pa["depth"], pb["depth"]) <= pab["depth"] <= pa["depth"] + pb["depth"]
            and math.isclose(pa["base_error"] + pb["base_error"], pab["base_error"], rel_tol=1e-9, abs_tol=1e-300))
    if not good:
        return violation(inp, a=pa, b=pb, ab=pab)
    return ok(inp)


@mr("QRE3-L1-11", T, "L1", "LatticeSurgery slow_down_factor k (integer) multiplies depth by k",
    NECESSARY, "LatticeSurgery docstring: slow_down_factor is a 'multiplicative factor applied "
    "to the trace depth'; lattice_surgery.rs: ceil(depth*k).")
def l1_slowdown(rng):
    s = circ.random_spec(rng)
    k = rng.randint(1, 8)
    p = qre3.qre.PSSPC(**psspc_params(rng)).transform(qre3.build_trace(s))
    a = qre3.qre.LatticeSurgery(slow_down_factor=1.0).transform(p)
    b = qre3.qre.LatticeSurgery(slow_down_factor=float(k)).transform(p)
    inp = {"spec": s, "k": k}
    if (b.depth != k * a.depth or a.depth != p.depth or a.resource_states != b.resource_states
            or a.total_qubits != b.total_qubits or a.base_error != b.base_error):
        return violation(inp, psspc_depth=p.depth, d1=a.depth, dk=b.depth)
    return ok(inp)


@mr("QRE3-L1-12", T, "L1", "JSON round trip preserves the trace", NECESSARY,
    "Trace.to_json/from_json are documented as (de)serialisation of the trace.")
def l1_json(rng):
    s = circ.random_spec(rng)
    t = qre3.build_trace(s)
    if rng.random() < 0.5:
        t = qre3.qre.PSSPC(**psspc_params(rng)).transform(t)
    t2 = qre3.qre.Trace.from_json(t.to_json())
    a, b = qre3.trace_summary(t), qre3.trace_summary(t2)
    if a != b or t.to_json() != t2.to_json():
        return violation({"spec": s}, src=a, fol=b)
    return ok({"spec": s})


@mr("QRE3-L1-13", T, "L1", "Appending gates: PSSPC depth and magic states do not decrease",
    NECESSARY, "All PSSPC counters are monotone in the gate sequence (psspc.rs).")
def l1_append(rng):
    s = circ.random_spec(rng)
    s2 = {"n": s["n"], "ops": s["ops"] + circ.random_ops(rng, s["n"], rng.randint(1, 10))}
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "followup": s2, "psspc": pp}
    bad = pb["depth"] < pa["depth"] or pb["base_error"] < pa["base_error"] or any(
        pb["resource_states"].get(k, 0) < v for k, v in pa["resource_states"].items())
    if bad:
        return violation(inp, src=pa, fol=pb)
    return ok(inp)


# ====================================================================== L2
@mr("QRE3-L2-01", T, "L2", "Determinism: repeated estimation returns the identical frontier",
    NECESSARY, "The estimator is a deterministic enumeration; no randomness is documented.")
def l2_determinism(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = rng.random() < 0.5
    a, b = est(inp), est(inp)
    if a != b:
        return violation(inp, first=a, second=b)
    return ok(inp, frontier_size=len(a))


def _budget_mr(rng, use_graph):
    inp = gen_est_input(rng)
    inp["use_graph"] = use_graph
    e2 = min(0.9, inp["max_error"] * 10 ** rng.uniform(0.01, 1.5))
    lo = need(est(inp), inp)
    hi = est(inp, max_error=e2)
    inp["max_error_relaxed"] = e2
    bad = qre3.all_weakly_dominated(lo, hi)
    if bad:
        return violation(inp, tight=lo, relaxed=hi, undominated=bad)
    return ok(inp)


@mr("QRE3-L2-02", T, "L2", "Relaxing max_error (exhaustive search): every tight-budget point is "
    "weakly dominated by the relaxed frontier", NECESSARY,
    "estimate() returns the Pareto-optimal (qubits, runtime) results among all (trace, ISA) "
    "candidates with error <= max_error (docstring); with use_graph=False no pruning is done, "
    "and max_error is only a feasibility filter (trace.rs estimate), so the feasible set grows. "
    "Qubits and runtime of a candidate do not depend on max_error; the T states per rotation are a "
    "trace-query parameter (PSSPC domain 5..20), not derived from the budget.")
def l2_budget_exhaustive(rng):
    return _budget_mr(rng, False)


@mr("QRE3-L2-03", T, "L2", "Relaxing max_error (graph search, default)", OBSERVATION,
    "use_graph=True is documented as possibly missing Pareto points.")
def l2_budget_graph(rng):
    return _budget_mr(rng, True)


@mr("QRE3-L2-04", T, "L2", "Graph search is sound: each of its points is weakly dominated by the "
    "exhaustive frontier", NECESSARY,
    "estimate() docstring: use_graph=True 'prunes suboptimal ISAs' and 'may miss some results that "
    "use_graph=False would find'. Our inference (not stated in the documentation): pruning can remove "
    "candidates but cannot create new ones.")
def l2_graph_sound(rng):
    inp = gen_est_input(rng)
    g = need(est(inp, use_graph=True), inp)
    x = est(inp, use_graph=False)
    bad = qre3.all_weakly_dominated(g, x)
    if bad:
        return violation(inp, graph=g, exhaustive=x, undominated=bad)
    return ok(inp)


@mr("QRE3-L2-05", T, "L2", "Graph search is complete: equals the exhaustive frontier", OBSERVATION,
    "Documented as not guaranteed (estimate() docstring Note).")
def l2_graph_complete(rng):
    inp = gen_est_input(rng)
    x = need(est(inp, use_graph=False), inp)
    g = est(inp, use_graph=True)
    if [p[:2] for p in g] != [p[:2] for p in x]:
        return violation(inp, graph=g, exhaustive=x)
    return ok(inp)


@mr("QRE3-L2-06", T, "L2", "Scaling all physical gate/measurement times by integer k scales every "
    "runtime by k and leaves qubits and error unchanged", NECESSARY,
    "GateBased times enter SurfaceCode only via code_cycle_time (linear), factories take "
    "times as multiples of the code cycle, and the factory-copy count depends on the ratio "
    "runtime/factory_time (trace.rs estimate).")
def l2_time_scale(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = False
    if inp["arch"]["two_qubit_gate_time"] is None:
        inp["arch"]["two_qubit_gate_time"] = inp["arch"]["gate_time"]
    k = rng.choice([2, 3, 5, 10, 1000])
    a2 = {**inp["arch"], **{f: inp["arch"][f] * k for f in ("gate_time", "measurement_time", "two_qubit_gate_time")}}
    src = need(est(inp), inp)
    fol = est(inp, arch=a2)
    inp["k"] = k
    exp = [(q, t * k, e) for q, t, e in src]
    same = len(exp) == len(fol) and all(
        a[0] == b[0] and a[1] == b[1] and math.isclose(a[2], b[2], rel_tol=1e-9) for a, b in zip(exp, fol))
    if not same:
        return violation(inp, expected=exp, actual=fol)
    return ok(inp)


def _error_rate_mr(rng, families):
    inp = gen_est_input(rng, families=families)
    inp["use_graph"] = False
    inp["isa"] = "sc+litinski19"
    p2 = min(9e-4, inp["arch"]["error_rate"] * 10 ** rng.uniform(0.01, 1.0))
    worse = need(est(inp, arch={**inp["arch"], "error_rate": p2}), inp)
    better = est(inp)
    inp["error_rate_worse"] = p2
    bad = qre3.all_weakly_dominated(worse, better)
    if bad:
        return violation(inp, worse=worse, better=better, undominated=bad)
    return ok(inp)


@mr("QRE3-L2-07", T, "L2", "Worse physical error rate, magic-state-free program: every point is "
    "weakly dominated by the frontier at the better error rate", NECESSARY,
    "Without magic states only LATTICE_SURGERY is used; SurfaceCode space/time do not depend on "
    "the physical error rate and its logical error is increasing in it (_surface_code.py, "
    "Fowler et al. 2012 Eq. 11), so the feasible set shrinks.")
def l2_error_rate_clifford(rng):
    return _error_rate_mr(rng, ("c1", "c2", "m"))


@mr("QRE3-L2-08", T, "L2", "Worse physical error rate, general program", OBSERVATION,
    "Factory catalogues are discrete tables selected by error-rate regime (Litinski19Factory "
    "docstring); monotonicity of the selected factory is not guaranteed.")
def l2_error_rate_general(rng):
    return _error_rate_mr(rng, None)


@mr("QRE3-L2-09", T, "L2", "Frontier vs single-point estimates: the frontier is exactly the Pareto "
    "set of Trace.estimate over all enumerated (trace, ISA) pairs", NECESSARY,
    "estimate() docstring: 'The estimation is performed for each combination of transformed "
    "trace and ISA ... The collection only contains the results that are optimal with respect "
    "to the total number of qubits and the total runtime' (use_graph=False).")
def l2_single_vs_frontier(rng):
    inp = gen_est_input(rng, max_len=25)
    inp["isa"] = "sc+litinski19"
    k = rng.randint(5, 20)
    inp["trace_query"] = {"num_ts_per_rotation": k}
    frontier = est(inp, use_graph=False)
    tr = qre3.qre.LatticeSurgery().transform(
        qre3.qre.PSSPC(num_ts_per_rotation=k).transform(qre3.build_trace(inp["spec"])))
    pts = []
    for isa in qre3.enumerate_isas(inp["arch"], inp["isa"]):
        try:
            r = tr.estimate(isa, inp["max_error"])
        except Exception:  # noqa: BLE001 - infeasible ISA for this trace
            r = None
        if r is not None:
            pts.append((int(r.qubits), int(r.runtime), float(r.error)))
    if not pts and not frontier:
        raise Skip("infeasible", inp)
    undominated = qre3.all_weakly_dominated(pts, frontier)
    ptset = {p[:2] for p in pts}
    spurious = [p for p in frontier if p[:2] not in ptset]
    if undominated or spurious:
        return violation(inp, frontier=frontier, undominated=undominated[:5], spurious=spurious[:5],
                         n_single=len(pts))
    return ok(inp, n_single=len(pts))


@mr("QRE3-L2-10", T, "L2", "Tightening max_error to a returned point's own error keeps that point "
    "attainable", NECESSARY,
    "A returned result has error e <= max_error; trace.rs rejects only actual_error > max_error, "
    "so with max_error := e the same candidate remains feasible (exhaustive search).")
def l2_self_budget(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = False
    src = need(est(inp), inp)
    p = rng.choice(src)
    fol = est(inp, max_error=p[2])
    inp["chosen"] = p
    if not qre3.weakly_dominated(p, fol):
        return violation(inp, source=src, followup=fol)
    return ok(inp)


@mr("QRE3-L2-11", T, "L2", "Explicit default trace query equals trace_query=None", NECESSARY,
    "_estimation.py: 'if trace_query is None: trace_query = PSSPC.q() * LatticeSurgery.q()'.")
def l2_default_query(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = rng.random() < 0.5
    a = est(inp)
    b = est(inp, trace_query={})
    if a != b:
        return violation(inp, default=a, explicit=b)
    return ok(inp)


@mr("QRE3-L2-12", T, "L2", "Product error composition: every UnionBound point is weakly dominated "
    "by the Product frontier", NECESSARY,
    "1 - prod(1 - p_i) <= sum p_i, so every candidate feasible under UnionBound is feasible "
    "under Product (ErrorComposition docstring; exhaustive search). trace.rs Trace::estimate: qubits "
    "and runtime do not depend on the composition rule, and every partial error is checked against "
    "max_error; by Bernoulli's inequality each Product partial error is at most the UnionBound one.")
def l2_composition(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = False
    u = need(est(inp), inp)
    p = est(inp, composition="product")
    bad = qre3.all_weakly_dominated(u, p)
    if bad:
        return violation(inp, union=u, product=p, undominated=bad)
    return ok(inp)


@mr("QRE3-L2-13", T, "L2", "Adding an idle qubit: every point of the larger program is weakly "
    "dominated by the frontier of the original", NECESSARY,
    "PSSPC logical qubits 2n+ceil(sqrt(8n))+1 are increasing in n; depth and magic states are "
    "unchanged; lattice-surgery space and error are linear in arity (_surface_code.py), so each "
    "candidate of the larger program costs at least as much and errs at least as much.")
def l2_idle_qubit(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = False
    big = {"n": inp["spec"]["n"] + rng.randint(1, 5), "ops": inp["spec"]["ops"]}
    fb = need(est(inp, spec=big), inp)
    fs = est(inp)
    inp["n_big"] = big["n"]
    bad = qre3.all_weakly_dominated(fb, fs)
    if bad:
        return violation(inp, small=fs, big=fb, undominated=bad)
    return ok(inp)


@mr("QRE3-L2-14", T, "L2", "Appending gates does not make the frontier better", OBSERVATION,
    "Not guaranteed: factory copies = ceil(count / floor(runtime/factory_time)) can drop when "
    "runtime grows (trace.rs estimate).")
def l2_append(rng):
    inp = gen_est_input(rng)
    inp["use_graph"] = False
    big = {"n": inp["spec"]["n"], "ops": inp["spec"]["ops"] + circ.random_ops(rng, inp["spec"]["n"], rng.randint(1, 10))}
    fb = need(est(inp, spec=big), inp)
    fs = est(inp)
    inp["followup"] = big
    bad = qre3.all_weakly_dominated(fb, fs)
    if bad:
        return violation(inp, small=fs, big=fb, undominated=bad)
    return ok(inp)


@mr("QRE3-L1-14", T, "L1", "Replacing a CNOT by a CCX on a superset of its qubits does not "
    "decrease the PSSPC logical depth", NECESSARY,
    "Beverland et al. 2022 App. D: rotation depth counts layers of rotations under the circuit's "
    "qubit dependencies. CCX(a,b,c) creates every dependency CNOT(a,b) creates, and adds 3 "
    "logical cycles, so no term of the depth formula can decrease.")
def l1_cnot_to_ccx(rng):
    s = circ.random_spec(rng, blocks=False, families=("c1", "c2", "r1", "r2", "t"))
    if s["n"] < 3:
        raise Skip("needs >= 3 qubits")
    idx = [i for i, op in enumerate(s["ops"]) if op[1] == "CNOT"]
    if not idx:
        s["ops"].insert(rng.randint(0, len(s["ops"])), ["g", "CNOT", rng.sample(range(s["n"]), 2), []])
        idx = [i for i, op in enumerate(s["ops"]) if op[1] == "CNOT"]
    s2 = copy.deepcopy(s)
    for i in idx:
        a, b = s2["ops"][i][2]
        c = rng.choice([q for q in range(s["n"]) if q not in (a, b)])
        s2["ops"][i] = ["g", "CCX", [a, c, b], []]
    pp = psspc_params(rng)
    pa, pb = pss(s, pp), pss(s2, pp)
    inp = {"spec": s, "followup": s2, "psspc": pp}
    if pb["depth"] < pa["depth"]:
        return violation(inp, cnot=pa, ccx=pb)
    return ok(inp)


# ====================================================================== component level
# Added after the first mutation analysis (RQ2) showed that frontier-level relations are
# insensitive to faults inside the Python model layer.
SC_DOC = ("SurfaceCode docstring and code comments (qdk/qre/models/qec/_surface_code.py): "
          "2d^2-1 physical qubits per patch (arXiv:1111.4022 Sect. 7.1); logical error "
          "crossing_prefactor*(p/threshold)^((d+1)/2) (arXiv:1208.0928 Eqs. 10-11); a logical "
          "step is d syndrome-extraction cycles")


def _sc_table(arch: dict, **kw):
    """{distance: (time, space per patch, error per patch)} of the SurfaceCode lattice-surgery instruction."""
    from qdk.qre import instruction_ids as I, property_keys as PK
    from qdk.qre.models import SurfaceCode
    out = {}
    for isa in SurfaceCode.q(**kw).enumerate(qre3.make_arch(arch).context()):
        ins = isa[I.LATTICE_SURGERY]
        out[int(ins.get_property(PK.DISTANCE))] = (ins.expect_time(1), ins.expect_space(1), ins.expect_error_rate(1))
    return out


def _gen_sc(rng):
    arch = gen_arch(rng)
    kw = {"crossing_prefactor": rng.choice([0.03, 0.1, round(10 ** rng.uniform(-2, -0.5), 4)]),
          "error_correction_threshold": rng.choice([0.01, round(rng.uniform(0.005, 0.03), 4)]),
          "one_qubit_gate_depth": rng.randint(1, 3), "two_qubit_gate_depth": rng.randint(1, 6)}
    return {"arch": arch, "sc": kw}


@mr("QRE3-L2-15", T, "L2", "SurfaceCode distance law: d -> d+2 adds 8d+8 qubits per patch, multiplies the "
    "logical error by p/threshold and the step time by (d+2)/d", NECESSARY, SC_DOC)
def l2_sc_distance_law(rng):
    inp = _gen_sc(rng)
    tab = _sc_table(inp["arch"], **inp["sc"])
    p, th = inp["arch"]["error_rate"], inp["sc"]["error_correction_threshold"]
    bad = []
    for d in sorted(tab):
        if d + 2 not in tab:
            continue
        (t1, s1, e1), (t2, s2, e2) = tab[d], tab[d + 2]
        if s2 - s1 != 8 * d + 8 or t2 * d != t1 * (d + 2) or not math.isclose(e2, e1 * p / th, rel_tol=1e-9):
            bad.append({"d": d, "at_d": tab[d], "at_d_plus_2": tab[d + 2]})
    if len(tab) < 2:
        raise Skip("fewer than two distances enumerated", inp)
    return violation(inp, failing=bad[:3]) if bad else ok(inp)


@mr("QRE3-L2-16", T, "L2", "SurfaceCode parameter covariance: prefactor times a scales the error by a; "
    "threshold times b scales the error by b^-((d+1)/2); space and time unchanged", NECESSARY, SC_DOC)
def l2_sc_param_covariance(rng):
    inp = _gen_sc(rng)
    a, b = rng.choice([0.5, 2.0, 3.0]), rng.choice([0.5, 2.0, 1.5])
    inp["a"], inp["b"] = a, b
    kw = inp["sc"]
    src = _sc_table(inp["arch"], **kw)
    f1 = _sc_table(inp["arch"], **{**kw, "crossing_prefactor": kw["crossing_prefactor"] * a})
    f2 = _sc_table(inp["arch"], **{**kw, "error_correction_threshold": kw["error_correction_threshold"] * b})
    bad = []
    for d, (t, s, e) in src.items():
        if d not in f1 or d not in f2:
            bad.append({"d": d, "missing": True})
            continue
        if (f1[d][0], f1[d][1]) != (t, s) or (f2[d][0], f2[d][1]) != (t, s) \
                or not math.isclose(f1[d][2], a * e, rel_tol=1e-9) \
                or not math.isclose(f2[d][2], e * b ** (-((d + 1) // 2)), rel_tol=1e-9):
            bad.append({"d": d, "src": src[d], "prefactor_scaled": f1[d], "threshold_scaled": f2[d]})
    return violation(inp, failing=bad[:3]) if bad else ok(inp)


@mr("QRE3-L2-17", T, "L2", "SurfaceCode documented defaults (prefactor 0.03, threshold 0.01, gate depths 1 "
    "and 4, offset 0) equal the same values passed explicitly", NECESSARY,
    "SurfaceCode docstring states each default value (qdk/qre/models/qec/_surface_code.py).")
def l2_sc_defaults(rng):
    inp = {"arch": gen_arch(rng)}
    src = _sc_table(inp["arch"])
    fol = _sc_table(inp["arch"], crossing_prefactor=0.03, error_correction_threshold=0.01,
                    one_qubit_gate_depth=1, two_qubit_gate_depth=4, code_cycle_offset=0)
    return ok(inp) if src == fol else violation(inp, default=src, explicit=fol)


@mr("QRE3-L2-18", T, "L2", "SurfaceCode cycle time: step time = d*(g1*t_1q + g2*t_2q + t_meas + offset); "
    "an override c replaces the computed cycle time; space and error unaffected", NECESSARY,
    "SurfaceCode docstring (code_cycle_override, code_cycle_offset, gate depths) and the comment "
    "citing Fig. 2 of arXiv:1009.3686 (qdk/qre/models/qec/_surface_code.py).")
def l2_sc_cycle_time(rng):
    inp = _gen_sc(rng)
    a, kw = inp["arch"], inp["sc"]
    off, c = rng.randint(0, 500), rng.randint(1, 5000)
    inp["offset"], inp["override"] = off, c
    t2q = a["two_qubit_gate_time"] or a["gate_time"]
    cyc = kw["one_qubit_gate_depth"] * a["gate_time"] + kw["two_qubit_gate_depth"] * t2q + a["measurement_time"]
    src = _sc_table(a, **kw)
    f_off = _sc_table(a, **kw, code_cycle_offset=off)
    f_ovr = _sc_table(a, **kw, code_cycle_override=c, code_cycle_offset=off)
    bad = []
    for d, (t, s, e) in src.items():
        if t != d * cyc or f_off[d] != (d * (cyc + off), s, e) or f_ovr[d] != (d * (c + off), s, e):
            bad.append({"d": d, "src": src[d], "with_offset": f_off[d], "with_override": f_ovr[d], "cycle": cyc})
    return violation(inp, failing=bad[:3]) if bad else ok(inp)
