# MR specification: OpenFermion 1.8.1 `openfermion.resource_estimates` (held-out tool, E7 Phase 1)

Date: 2026-12-18. Env: `e7-openfermion` (Python 3.11, `openfermion[resources]==1.8.1`, plus `pytest`, which
`sf/generate_costing_table_sf.py` imports at module level). Code: `metare/relations/openfermion_rel.py`;
self-tests: `tests/test_openfermion_rel.py`. Machine-readable summary: `results/framework/heldout.json` key
`openfermion`.

This instantiation followed only `docs/framework.md` (model, 11 patterns, Lemmas 1–4, procedure §3), the
package's docstrings and source, its README (v1.8.1, read-only on GitHub) and the paper the code comments cite.
No other tool's relation list was read. A feasibility sketch was read; its guesses were checked
against the source and several were changed (see "Where the framework was unclear or insufficient").

**Phase 1 only.** No campaign (`python -m metare.run`) was run. All classes below were fixed in the
`@mr` decorators before the relation was first executed (first execution: the pre-campaign self-test).

## Sources used as basis

- **Source** paths are relative to `site-packages/openfermion/resource_estimates/` in env `e7-openfermion`.
- **Paper**: J. Lee, D. W. Berry, C. Gidney, W. J. Huggins, J. R. McClean, N. Wiebe, R. Babbush, "Even more
  efficient quantum computations of chemistry through tensor hypercontraction", arXiv:2011.03494. The code
  comments refer to it as "the document" and cite its equation numbers and pages ((A13), (A17), "page 39"
  for sparse; (C27), (C29), "page 50/54" for DF; (27), (29), (32), (42), (43) for THC; "pages 43 and 44" for SF).
  The equations used here were read in the arXiv PDF: Eq. (23) and the following paragraph (total =
  ⌈πλ/(2ε_PEA)⌉ × per-step cost), Eq. (45) (I = ⌈πλ/(2ε_PEA)⌉), the qubit lists before Eq. (46) (THC),
  (A18) (sparse), (C40) (DF) and App. B list item 1 (SF), and Sect. V ("the physical qubit count per logical
  qubit is 2(d+1)²", four CCZ factories, 1 µs cycle time).
- **Documentation**: docstrings (`Returns: step_cost (int) - Toffolis per step ...`, PBC `compute_cost`:
  "Light wrapper around _compute_cost to automate choice of stps paramter", `compute_beta_for_resources`:
  "Uses expression from https://arxiv.org/pdf/2007.14460.pdf", `verbose (bool) - do additional printing of
  intermediates?`). The README (v1.8.1) only says `compute_cost()` estimates "the number of logical qubits and
  Toffoli gates"; it says nothing about the physical costing.

## Estimator model for this tool (framework §1)

| Stage | API | P | H | C | R |
|---|---|---|---|---|---|
| κ | `sf.compute_cost(n, lam, dE, L, chi, stps)`, `df.compute_cost(n, lam, dE, L, Lxi, chi, beta, stps)`, `thc.compute_cost(n, lam, dE, chi, beta, M, stps)`, `sparse.costing_sparse.cost_sparse(n, lam, d, dE, chi, stps)` | Hamiltonian described by scalars (n, λ, rank L/Lxi/M, nonzeros d) | — | dE, chi, beta, stps | (Toffolis/step, total Toffolis, logical qubits) |
| μ | `physical_costing.AlgorithmParameters(...).estimate_cost()`; `physical_costing.cost_estimator(Q, T, p, portion)` | logical counts (Q, T) | p, cycle time, factory | factory count, routing overhead, portion of bounding box | (physical qubits, duration, failure probability); `cost_estimator` returns the argmin of qubits × duration over factories × d ∈ {7,…,33} subject to failure ≤ 0.1 |
| ι | PBC wrappers `pbc.{sf,df,thc,sparse}.compute_*_resources.compute_cost`, `ResourceEstimates.dict`, `verbose`, input types | | | | |

`cost_estimator` is an **exact minimiser of a scalar objective** over a finite grid, not a Pareto-set
estimator. Lemmas 2 and 3 were applied in their scalar form (see gaps, item 2).

## Pattern decisions (framework §3 step 1 for every pattern)

| Pattern | Decision | Relations (N = necessary, O = observation) | Reason / note |
|---|---|---|---|
| COMPOSE | instantiated (μ only) | L2-07 N | κ: inputs are scalar descriptors of one Hamiltonian; no API composes two programs, so κ-COMPOSE is not applicable. μ: series composition of two logical programs of equal width = adding Toffoli counts in `estimate_cost`; Lemma 1 holds exactly under a precondition |
| REWRITE | instantiated (μ only) | L2-10 N | κ has no names, orderings or gate sets to rewrite; μ has a factory label (`details`) not used in the computation |
| GROW | instantiated | L1-01 N, L2-01 N, L2-02 N, L1-07 O, L2-06 O | λ is a program-size quantity; n / rank growth is only an observation (discrete re-optimisation) |
| REFINE | **not applicable** | — | no operation/decomposition exists in any input: κ takes scalars, μ takes counts; nothing can be replaced by a documented decomposition |
| ENLARGE | instantiated | L2-03 N | `cost_estimator` has no error-budget argument (0.1 hard-coded, l.195) and no search-mode option; the only feasible-set-enlarging input is `portion_of_bounding_box` |
| PERTURB | instantiated | L1-02 N, L2-04 N, L1-08 O, L2-05 O | L2-05 is the textbook broken premise of Lemma 3 (extra factory exactly at p = 0.001) |
| SCALE | instantiated | L1-03 N, L2-08 N | L1-03 is a degree-0 instance (joint scaling leaves outputs unchanged) |
| FORMULA | instantiated | L1-04 N, L1-05 N, L2-09 N | |
| PATH | instantiated | L3-01 N, L3-02 N, L3-03 N, L3-05 N, L3-06 O, L3-07 O | |
| ROUNDTRIP | instantiated (weak) | L3-04 N | the only serialisation is `ResourceEstimates.dict` (dataclass `asdict`); low defect-revealing value, kept for completeness |
| VALID | instantiated | L1-06 N, L2-11 N | |

Counts: **26 relations, 20 necessary, 6 observations; 10 of 11 patterns instantiated, 1 not applicable
(REFINE).** By layer: L1 8 (6 N, 2 O), L2 11 (9 N, 2 O), L3 7 (5 N, 2 O).

## Common definitions

- Input generator for κ (`gen_params`): n even in [10, 120]; λ ∈ [5, 5000] (0.1 resolution); dE ∈
  {0.0005, 0.001, 0.0016, 0.002, 0.005} Ha; chi ∈ [6, 14]; stps ∈ [1000, 30000]; SF L ∈ [max(32, n/2), 3n+32];
  DF beta ∈ [8, 20], L as SF, Lxi ≥ max(L, n·beta/2+1) (the QROM domain of `utils.QR`); THC beta ∈ [8, 20],
  M ∈ [max(8, n/2), 4n]; sparse d ∈ [1000, 2·10⁶]. The package's test inputs (n = 108/152, λ ≈ 300–4300,
  dE = 0.001, chi = 10) lie inside these ranges.
- `utils.QR` calls `sys.exit` outside its domain ("L is smaller than M: increase RANK ..."); our wrapper maps
  this `SystemExit` to `Skip` (precondition not met), so it cannot stop a campaign.
- I = ⌈π·λ/(dE·2)⌉ computed with the tool's floating-point operation order (bit-identical).
- Input generator for μ (`gen_phys`): Q ∈ [50, 5000]; T = ⌊10^U(6,12)⌋; p from {1e-4, 2e-4, 5e-4, 1e-3, 2e-3,
  3e-3} or log-uniform in [1e-4, 10^-2.5]; portion ∈ {1, 0.5, 0.25} or U(0.05, 1). The paper's scenario
  (Q ≈ 2000, T ≈ 5·10⁹, p = 10⁻³) lies inside.
- For μ, "objective" = `physical_qubit_count × duration` (a `timedelta`), the quantity minimised at l.197–200;
  "infeasible" (`None`) is treated as the worst value.
- All comparisons are exact (integers, `timedelta`, or floats produced by identical operations). No
  tolerance is used anywhere; where float rounding could matter, a precondition makes the computation exact
  (L1-03: power-of-two scaling; L2-07: integral factory rounds and Toffoli counts divisible by 4; L2-04:
  p′ ≥ 1.05p).

## Relations (checklist of framework §3)

Each entry: transformation; relation; precondition; basis (kind); class; comparison; self-tests
(F = fault-injection test in `tests/test_openfermion_rel.py::test_fault_injection`).

### L1 — κ, logical cost formulas (variant drawn from SF/DF/THC/sparse per case)

**OFR-L1-01 (GROW).** λ → λ′ ≥ λ (×U(1,8) + {0, 0.1, 1}). Relation: step′ = step, total′ ≥ total, qubits′ ≥
qubits. Precondition: inputs in domain. Basis (mixed): paper Eq. (23)/(45) (per-step cost independent of λ;
total = I × per-step); source: step-cost expression does not reference `lam` (sf:164–178, df:174, thc:131,
sparse:81–92); `lam` enters qubits only via the control register (sf:181, df:184, thc:134, sparse:100),
non-decreasing in I. Class **necessary**. Comparison exact ints. F: step cost made to depend on ⌊λ⌋ mod 3.

**OFR-L1-02 (PERTURB).** dE → dE/c, c ∈ {1.25, 1.6, 2, 3, 10}. Relation as L1-01. Basis (mixed): Eq. (45), I
non-increasing in ε_PEA; same source lines. **Necessary.** F: step cost + round(10⁴·dE).

**OFR-L1-03 (SCALE, degree 0).** (λ, dE) → (2^j λ, 2^j dE), j ∈ {−3,…,5}\{0}. Relation: all three outputs
identical. Basis (source + Lemma 4): outputs depend on λ, dE only through I (sf:161, df:177, thc:173,
sparse:95); power-of-two scaling is exact in binary64, so the float quotient is bit-identical (no rounding
between θ and y, as Lemma 4 requires). **Necessary.** F: total + ⌊8λ⌋ mod 3.

**OFR-L1-04 (FORMULA).** No transformation. Relation: total = step × I. Precondition: step × I < 2⁵³.
Basis (paper): Eq. (45) "For the total cost, this needs to be multiplied by the number of iterations needed
for the phase estimation I = ⌈πλ/(2ε_PEA)⌉"; docstrings "Toffolis per step", "Total number of Toffolis".
**Necessary.** F: total + 1.

**OFR-L1-05 (FORMULA).** λ → λ′ chosen so that I′ is a target (half the cases a power of two, to exercise the
⌈log⌉ boundary — the framework lists rounding as the typical breaker). Relation: qubits′ − qubits =
c(I′) − c(I) with c(I) = 2⌈log₂(I+1)⌉ − 1 for sparse (App. A list item 1, Eq. (A18)), DF (App. C list item 1,
Eq. (C40)), THC (list before Eq. (46)), and c(I) = 2⌈log₂ I⌉ − 1 for SF (App. B list item 1). Basis (paper;
the code comments cite these lists, e.g. sparse "listing on page 39"); source: no other qubit term references
λ. **Necessary.** F: qubits + (I mod 2).
*Disclosure:* while reading the source for step 3 I noticed that `costing_sparse.py:100` uses
`2*ceil(log2(iters)) - 1` where (A18) has ⌈log(I+1)⌉ (the file header says "Note this is WIP"). The class
was fixed from the paper before any run; the relation was not designed around this observation, but its
power-of-two input choice does make the difference visible. In the pre-campaign self-test (30 cases, seed 1)
5 cases violated, all sparse with I or I′ a power of two. **Not triaged** (Phase 2); possible outcomes
include a relation error on our side, a paper/code inconsistency, or a documented WIP limitation.

**OFR-L1-06 (VALID).** Repeat the call. Relation: outputs are Python `int`, ≥ 0, identical across calls,
total ≥ step. Basis (documentation + source): "Returns: step_cost (int) ... total_cost (int) ... (int)"; no
randomness or global state. **Necessary.** F: total returned as float.

**OFR-L1-07 (GROW, observation).** n → n + 2k or rank (L/Lxi/M/d) increased. Relation: step′ ≥ step. Not
implied: rotation bits br = argmin(oh) and QROM k ∈ {⌊½log₂(L/M)⌋, ⌈·⌉} (utils.QR:23–34) are re-selected.
**Observation.**

**OFR-L1-08 (PERTURB, observation).** chi (+ beta for DF/THC) increased by 1–4. Relation: step′ ≥ step. Not
implied: these enter re-optimised QROM output sizes; no documented monotonicity. **Observation.**

### L2 — μ, physical costing

**OFR-L2-01 (GROW).** T → T′ ≥ T. Relation: objective(E(Q,T′,p,b)) ≥ objective(E(Q,T,p,b)); if the source is
infeasible the follow-up is infeasible. Basis (source + Lemma 2/3, scalar form): candidate set
`iter_known_factories(p) × range(7,35,2)` does not depend on T (l.181–182); per configuration qubits do not
depend on T, rounds = int(T/4·r) is non-decreasing (float rounding is monotone), distillation and data failure
are non-decreasing in T, so F(T′) ⊆ F(T) and the objective is pointwise not smaller. **Necessary.**
F: duration replaced by 10¹⁵/T µs.

**OFR-L2-02 (GROW).** Q → Q′ > Q. Same relation. Basis: storage = ⌈1.5Q⌉·2(d+1)² and data failure ∝
logical_storage are non-decreasing in Q (l.43–59); duration independent of Q. **Necessary.** F: qubits =
10⁹/Q.

**OFR-L2-03 (ENLARGE).** portion b → b′ < b. Relation: objective(b′) ≤ objective(b). Basis (Lemma 2, scalar
form): b only multiplies data_failure (l.52–59); feasible set grows, qubits and duration of every
configuration unchanged. **Necessary.** F: qubits = 10⁶/b.

**OFR-L2-04 (PERTURB).** p → p′ ∈ [1.05p, 4p] (3 significant digits). Relation: objective(p′) ≥ objective(p).
Precondition: not (p′ = 0.001 ≠ p). Basis (Lemma 3, scalar form, source): topological error
0.1·(100p)^((d+1)/2) (l.68–69) and the AutoCCZ error (l.133–164) increase with p; AutoCCZ footprint and
rounds do not depend on p (l.115–130); the candidate set at p′ is a subset of that at p except when the
follow-up is exactly 0.001 (l.76–79). The 5 % margin avoids relying on monotonicity of libm `pow` for nearly
equal arguments. **Necessary.** F: qubits = 1/p.

**OFR-L2-05 (PERTURB, observation).** p ∈ [2·10⁻⁴, 9.5·10⁻⁴] → p′ = 0.001. Lemma 3's premise fails (a factory
is added while p worsens). **Observation.**

**OFR-L2-06 (GROW, observation).** T → T′ ≥ T. Relation: physical qubits and duration each not smaller. Not
implied: only the product is minimised. **Observation.** (Self-test showed this observation does not hold:
4/30 cases, e.g. a larger level-2 factory distance with fewer qubits. Expected; never evidence of a defect.)

**OFR-L2-07 (COMPOSE).** One configuration with T₁, T₂ and T₁+T₂ (all multiples of 4). Relation:
duration(T₁+T₂) = duration(T₁) + duration(T₂); qubits equal for all three. Precondition: factory rounds
integral (AutoCCZ factories with depth 5, l.98–110), T/4·rounds < 2⁵³ — then int() is exact and additive.
Basis (source, Lemma 1): l.43–50, 63. **Necessary.** F: duration + 1 µs.

**OFR-L2-08 (SCALE).** cycle time 1 µs → k µs, k ∈ [2, 50]. Relation: duration ×k, qubits and failure
unchanged. Basis (Lemma 4, source l.63): duration = rounds × cycle time, rounds and failure independent of
cycle time; `timedelta × int` is exact. **Necessary.** F: duration + 1 µs.

**OFR-L2-09 (FORMULA).** Relation: qubits = ⌈Q(1+r)⌉·2(d+1)² + F·footprint; duration = ⌊T/F·rounds⌋ cycles.
Basis (mixed): paper Sect. V "the physical qubit count per logical qubit is 2(d+1)²", four factories, 1 µs
cycle; source l.43–50, 63, 167–168. **Necessary.** F: qubits + 1.

**OFR-L2-10 (REWRITE).** Factory `details` string renamed. Relation: estimate unchanged. Basis (source):
`details` is a label (l.10); `estimate_cost` reads only footprint, rounds and failure_rate. **Necessary.**
F: qubits + len(details).

**OFR-L2-11 (VALID).** Repeat `cost_estimator`. Relation: identical results; failure ∈ [0, 0.1]; qubits
positive int; duration ≥ 0; d ∈ {7, 9, …, 33}; factory_count = 4; params echo Q and T; infeasible ⇒ both
`None`. Basis (source l.182, 191, 195, 64; docstring "Produce best cost ..."). **Necessary.** F: failure set to
0.2.

### L3 — ι, interface

**OFR-L3-01 (PATH).** PBC `compute_cost(...)` vs direct `_compute_cost`: pass 1 with stps = 20000, pass 2
with stps = pass-1 step cost (SF, DF, sparse); one pass with 20000 (THC). Relation: identical
(step, total, qubits). Basis (documentation): wrapper docstrings "Light wrapper around _compute_cost to
automate choice of stps paramter"; protocol as in the wrapper source and the package tests
(`compute_sf_resources_test.py:33–38`). Inputs: n ∈ [8, 80] per k-point, kmesh ∈ {1,2,3}³, chi ∈ [6, 14],
dE ∈ {0.0016, 0.001, 0.002}, num_aux ∈ [n, 4n], num_eig ∈ [num_aux, num_aux·n/2], thc_dim ∈ [n/2, 4n],
num_sym_unique ∈ [10³, 2·10⁵]. **Necessary.** F: wrapper total + 1.

**OFR-L3-02 (PATH, preset vs explicit).** PBC DF/THC `compute_cost(beta=None)` vs `beta =
⌈5.652 + log₂(N·N_k/dE)⌉`. Basis (mixed): `compute_beta_for_resources` docstring ("Compute beta (number of
bits for controlled rotations). Uses expression from arXiv 2007.14460") and the `beta is None` branches
(df l.63–66, thc l.51–55). **Necessary.** F: preset + 1.

**OFR-L3-03 (PATH).** `cost_estimator` result vs `best_params.estimate_cost()`. Relation: equal. Basis
(source l.194–204). Precondition: feasible. **Necessary.** F: returned qubits + 1.

**OFR-L3-04 (ROUNDTRIP).** `ResourceEstimates(**r.dict()) == r` and the dict has exactly the three documented
keys. Basis (source `pbc/resources/data_types.py:21–35`, `dict = asdict`). **Necessary.** F: `dict` alters
one field.

**OFR-L3-05 (PATH).** `verbose=True` vs `False` (SF/DF/THC; sparse has no such argument). Relation: equal
outputs. Basis (documentation): "verbose (bool) - do additional printing of intermediates?"; source: the flag
guards prints only. **Necessary.** F: qubits + 1 when verbose.

**OFR-L3-06 (PATH, observation).** Python scalars vs `numpy.int64/float64`. Undocumented. **Observation.**

**OFR-L3-07 (PATH, observation).** Two-pass stps protocol: third pass equals second. The tests describe the
first pass as "a very rough estimate"; no convergence claim. **Observation.**

## Self-test results (pre-campaign; not a campaign)

`<e7-openfermion env>/bin/python -m pytest tests/test_openfermion_rel.py`:
**52 passed** (12.5 s): registry, helpers reproduce the package's own test values (THC (10912, 5250145120,
2142), sparse (26347, 88371052334, 2190)), `SystemExit`→`Skip`, module imports without openfermion (also
checked in env `metare`: the test module is skipped there), every relation runs with JSON-serialisable
inputs, and all 20 fault-injection tests make their relation report more violations than on the unmodified
tool.

Observed during the self-test, **not triaged** (Phase 2): (a) OFR-L1-05 violations on sparse at power-of-two
I (see disclosure above); (b) `OverflowError` raised inside `cost_estimator` (l.199–200: `qubits × duration`
exceeds the `timedelta` range of 999 999 999 days) for large T × Q in the generator's range (≈ 1–10 % of
μ cases; T up to 10¹² Toffolis). The generator range was fixed before these runs and was **not** narrowed
afterwards; these cases will appear as `error` records. Mean time per case: 1–14 ms (κ ≈ 3 ms, μ ≈ 12 ms).

## Size

Lines of code: `openfermion_rel.py` 706, `test_openfermion_rel.py` 223. Counts: 26 relations instantiated
(20 necessary, 6 observations), 1 pattern not applicable (REFINE), 0 patterns empty for lack of
documentation. No relation needed a change after its first run.

## Where the framework was unclear or insufficient

1. **Scalar-parameter tools.** The model's P is "a circuit, a trace, a hierarchy"; here P is a handful of
   scalars describing a Hamiltonian. Whether λ is "program" (GROW) or "configuration" (PERTURB) was my
   choice (λ → GROW, dE → PERTURB). COMPOSE, REWRITE and REFINE are defined on program structure and mostly
   do not apply to κ; the framework gives no guidance on whether to look for them on μ instead (I did, and
   found one each for COMPOSE and REWRITE).
2. **Lemmas 2–3 are stated for exact Pareto sets.** `cost_estimator` returns the argmin of a scalar
   objective. The scalar analogue (min over a superset is not larger; pointwise larger objective gives a
   larger minimum) is immediate, but the framework does not state it, and it says nothing about whether the
   *components* of the argmin are monotone (they are not; L2-06 observation). A one-line "scalar objective"
   corollary should be added.
3. **Floating point in sufficient conditions.** Lemma 4 mentions rounding; Lemmas 2–3 implicitly assume
   exact arithmetic. I had to argue monotonicity of IEEE operations (rounding is monotone; libm `pow` is not
   guaranteed monotone, hence the 5 % margin in L2-04) and exactness of power-of-two scaling (L1-03). The
   framework's step 6 ("tolerance stated in advance") does not cover "make the relation exact by a
   precondition", which was the better choice here.
4. **Basis hierarchy when code and cited paper disagree.** For L1-05 the code comments cite the paper but
   the code differs from the paper's equation for one variant. The framework says "documentation, a cited
   model or source code" without ranking them; I took the cited paper as the oracle, which makes any
   discrepancy a candidate "documentation inconsistency" in triage. The framework should say which basis wins
   and how the label is chosen.
5. **Classify-before-run vs. reading source.** Step 3 requires reading the source, which can reveal a
   likely violation before any run (L1-05). The procedure does not say how to handle such foreknowledge; I
   disclosed it. A rule such as "record any suspected discrepancy noticed during step 3 in the checklist" is
   needed to keep the procedure honest.
6. **Domain for inputs** is not part of the procedure. The tool documents no ranges; I used the paper's
   scenarios as anchors. The `OverflowError` cases show the generator range affects error counts; the
   framework should require the input domain and its justification as a checklist item.
7. **"Not applicable" vs. "weak instance".** ROUNDTRIP is technically applicable (`dict()`), but the instance
   tests little beyond Python's `dataclasses`. The framework has no way to record "applicable but of low
   value"; the coverage matrix will count it the same as a strong relation.
8. **Private API.** L3-01 compares a public wrapper with the private `_compute_cost`, justified by the
   wrapper's own docstring. The framework does not say whether private functions are admissible paths.
