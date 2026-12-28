# Metamorphic relations for Qualtran 0.7.0 — specification

Implementation: `metare/relations/qualtran_rel.py` (tool id `qualtran`). Unit tests: `tests/test_qualtran_rel.py`.
All file/line references are to the installed `qualtran==0.7.0` wheel (paths relative to `site-packages/qualtran/`).

## 0. Conventions

**Kinds.** `NECESSARY` = the relation follows from a Qualtran docstring, a model formula in the source, or the
definition of the quantity; a violation is a candidate defect that still needs root-cause analysis.
`OBSERVATION` = a plausible expectation with no such guarantee; a violation is a data point, never a bug oracle.

**Comparison.** Gate and qubit counts: exact equality of integers. Floats (`error`, `duration_hr`, cost-function
values): relative tolerance `RTOL = 1e-9` (`math.isclose(a, b, rel_tol=1e-9, abs_tol=0)`); one-sided relations
`a <= b` are accepted if `a <= b` or `isclose(a, b)`. NaN never satisfies a relation. Symbolic values are
substituted and compared numerically (integers exactly, non-integers with `RTOL`).

**Verdicts.** `skip` only for stated preconditions (documented "no decomposition" exceptions
`DecomposeTypeError`/`DecomposeNotImplementedError`; documented `ValueError("No valid factories found!")`; inputs
outside the stated domain). Any other exception raised by Qualtran propagates and is recorded as `error` with the
drawn inputs attached (`input.drawn`). The only place where an exception is turned into a `violation` is the
robustness probe QLT-L3-05, where "the cost query raises" is the output under test.

**Inputs for L1/L3 (bloq pool).** 73 families (`qualtran_rel.FAMILIES`), each with a JSON-serialisable parameter
sampler; `rebuild(desc)` reconstructs the bloq. Families: arithmetic (Add unsigned/signed, AddK, CAdd,
OutOfPlaceAdder, Subtract, Negate, Square, Product, MultiplyTwoReals, SquareRealNumber, SumOfSquares,
ScaleIntByReal, PlusEqualProduct, ToContiguousIndex, LessThanConstant, LessThanEqual, GreaterThan,
EqualsAConstant, Equals, LinearDepthHalfGreaterThan, CLinearDepthGreaterThan, SingleQubitCompare, BiQubitsMixer,
HammingWeightCompute, BitonicSort, Xor, XorK, BitwiseNot); modular arithmetic (ModAdd, ModAddK, CModAddK, ModSub,
ModNeg, ModDbl, CtrlScaleModAdd, CModMulK); swaps and multi-controlled gates (CSwap, CSwapApprox, SwapWithZero,
And incl. uncompute and negative controls, MultiAnd, MultiControlX, MultiTargetCNOT); basic gates (Toffoli, T/T†,
TwoBitCSwap, nine Clifford gates, CHadamard, Rx/Ry/Rz and X/Y/ZPow with generic *and* Clifford/T angles,
CZPowGate, CRz); data loading (QROM, SelectSwapQROM, QROAMClean, each from random data and from bitsizes);
QFT/rotations (QFTTextBook, QFTPhaseGradient, ApproximateQFT, PhaseGradientState, QvrZPow,
HammingWeightPhasing); chemistry/block encodings (SelectHubbard, PrepareHubbard, Hubbard qubitization walk
operator, StatePreparationAliasSampling from probabilities and from `n_coeff`, TextbookQPE).
Register widths are drawn log-uniformly from a mixture of ranges (<= 8, <= 64, <= cap); the cap is 2048 for
count-only relations, 512 for compositions, 24 where a decomposition or `QubitCount` (which decomposes) is needed.

**Generator constraints (inputs deliberately excluded from the general pool; all probed by QLT-L3-05).**
Classical constants are reduced modulo `2^n`; Hubbard lattices are square (Qualtran raises
`NotImplementedError: Currently only supports the case where x_dim=y_dim`); `ScaleIntByReal` uses
`i_bitsize <= r_bitsize` (result register is `QFxp(r, r-i)`); `CModMulK` uses `gcd(k, mod) = 1` (constructor
assertion); `Negate`, `HammingWeightCompute`, `HammingWeightPhasing` use n >= 2 and modular bloqs use n >= 3 with
`mod != 2^n - 1` (see Pilot findings F3–F5); the symbolic relation uses `Product(n, n)` only (F8).

**Inputs for L2 (physical configurations).** `_rand_setup`: QEC scheme = Gidney–Fowler preset, Beverland preset,
or random (`a` in [0.01, 0.5], `p*` in [5e-3, 2e-2]); physical error log-uniform in [1e-6, r·p*] (r <= 0.9
depending on the relation); cycle time log-uniform in [1e-2, 1e4] µs; data block in {Simple (routing overhead in
[0, 2]), Compact, Intermediate, Fast} with odd `data_d` in [3, 61]; factory in {CCZ2TFactory (l1 odd in [5, 25],
l2 = l1 + 2..20), MultiFactory over CCZ2T (1–8 copies), FifteenToOne}; algorithm = `GateCounts` with each field 0
(prob. 0.35) or log-uniform up to 10^2..10^12, at least one magic-state-consuming gate; `n_algo_qubits`
log-uniform in [1, 10^6]. FifteenToOne is restricted to eight (d_X, d_Z, d_m) triples, the two preset QEC schemes
and `p <= 0.1 p*` (outside this regime the tool raises or returns NaN, finding F6).

---

## 1. L1 — logical counting (`qualtran.resource_counting`)

Notation: `C(b) = get_cost_value(b, QECGatesCost())` (a `GateCounts` with fields t, toffoli, cswap, and_bloq,
clifford, rotation, measurement); `Q(b) = get_cost_value(b, QubitCount())`. "Magic fields" = t, toffoli, cswap,
and_bloq, rotation.

### QLT-L1-01 Composition additivity of QECGatesCost — NECESSARY
- **Source input:** 1–6 random bloqs `b_i`, each with a repetition `r_i` (r_i in 2..4 only if all registers are
  THRU, else 1).
- **Transformation:** build one `CompositeBloq` with `BloqBuilder` in which each `b_i` acts on its own fresh
  registers and is applied `r_i` times in series.
- **Relation:** `C(composite) == sum_i r_i * C(b_i)` on all seven fields (exact).
- **Preconditions:** none.
- **Basis:** `CompositeBloq.build_call_graph` counts every sub-bloq instance (`_infra/composite_bloq.py:265-272`);
  the recursive case of `QECGatesCost.compute` returns `sum n_times_called * callee_cost`
  (`resource_counting/_bloq_counts.py:387-394`); `GateCounts.__add__/__mul__` are field-wise (`:141-164`).

### QLT-L1-02 QubitCount of a composition is bounded by its parts — NECESSARY
- **Input/transformation:** as L1-01 (register cap 24).
- **Relation:** `max_i Q(b_i) <= Q(composite) <= sum_i Q(b_i)`.
- **Basis:** `QubitCount` docstring (`resource_counting/_qubit_counts.py:80-103`): sub-bloqs are executed
  sequentially, the width while a sub-bloq runs is its own `QubitCount` plus the bystander wires, and the result is
  the maximum over time points (`_cbloq_max_width`, `:39-76`; composite branch `:115-117`). The bystander wires of
  part j never exceed its signature size, which is a lower bound of `Q(b_j)` ("bounded from below by the number of
  qubits implied by the signature", `:83`).
- **Note:** equality with the sum is *not* required (parts with LEFT/RIGHT registers of different size need not
  peak simultaneously).

### QLT-L1-03 Hierarchical vs. one-level decomposition, magic fields — NECESSARY
- **Source input:** random bloq `b` (cap 24). **Follow-up:** `b.decompose_bloq()`.
- **Relation:** `C(b)` and `C(b.decompose_bloq())` agree on t, toffoli, cswap, and_bloq, rotation (exact).
- **Preconditions:** `b` has a decomposition (else skip). The input records whether `b` overrides
  `build_call_graph`; if it does not, both sides use the same code path and the case is trivially a pass.
- **Basis:** `Bloq.build_call_graph` docstring: "This method must return a set of `(bloq, n)` tuples where `bloq`
  is called `n` times in the decomposition" (`_infra/bloq.py:396-413`); Qualtran's own
  `qualtran.testing.assert_equivalent_bloq_example_counts` reports a disagreement between annotated and
  decomposition-derived counts as FAIL (`testing.py:444-515`). The restriction to magic fields removes the
  documented level-dependence of Clifford accounting (see L1-04).
- **Caveat for classification:** a bloq whose docstring declares its call graph to be an estimate/upper bound
  would make a violation "documented behaviour"; this must be checked per violating bloq.

### QLT-L1-04 Hierarchical vs. one-level decomposition, Clifford and measurement fields — OBSERVATION
- Same input/transformation; relation on `clifford` and `measurement`.
- **Why not necessary:** `QECGatesCost.compute` counts `MultiTargetCNOT` as a single Clifford instead of using its
  decomposition (`_bloq_counts.py:363-369`, TODO referencing Qualtran issue #1318), and library bloq examples are
  checked with generalizers that ignore Cliffords / split-join bookkeeping.

### QLT-L1-05 Symbolic vs. concrete non-Clifford counts — OBSERVATION
- **Source input:** a family whose size parameter accepts a sympy symbol (29 families) with concrete size `k`.
  **Follow-up:** the same bloq built with a positive integer symbol `n` in place of `k` (all other parameters,
  including classical constants, identical).
- **Relation:** `C(b(n))|_{n=k} == C(b(k))` on the magic fields. Differences in clifford/measurement are logged in
  `detail.clifford_diff` but do not affect the verdict.
- **Why not necessary:** bloqs switch to a separate branch when `is_symbolic(...)`; Qualtran does not document
  that branch as exact, and several sources say otherwise (e.g. "TODO: The T-gate cost here is an upper bound",
  `bloqs/qft/qft_phase_gradient.py:100-107`).

### QLT-L1-06 Size monotonicity of the total T count — OBSERVATION
- **Transformation:** size parameter `n -> n + delta`, delta in {1, 2, 3, 8, 64} (+1 for Hubbard / QPE).
- **Relation:** `C(b(n+delta)).total_t_count() >= C(b(n)).total_t_count()`; per-field decreases are logged.
- **Why not necessary:** nothing in Qualtran states it; constructions with internal discrete choices (QROAM block
  size, alias-sampling precision bits, recursive splitting) can legitimately be non-monotone.

### QLT-L1-07 GateCounts algebra — NECESSARY
- **Input:** random `GateCounts` a, b (entries 0 or up to 10^12), integer k in [0, 10^6], random T-conversion
  weights.
- **Relations (all exact):** `a+b == b+a`; `a+GateCounts() == a`; `a*k == k*a`; `(a+b)*k == a*k + b*k`;
  `a*1 == a`; `a*0 == GateCounts()`; field-wise sum; `total_t_count` (default and custom weights) additive and
  homogeneous; `total_t_and_ccz_count` additive and homogeneous; `total_beverland_count` additive;
  `to_legacy_t_complexity` additive; `total_toffoli_only` additive when t = rotation = 0; `asdict()` contains
  exactly the non-zero fields.
- **Basis:** `_bloq_counts.py:141-167` (operators), `:175-184` (asdict), `:186-207`, `:209-212`, `:214-220`,
  `:222-258`, `:260-283` — every summary is a fixed linear form of the fields.

### QLT-L1-08 Agreement between GateCounts summaries — NECESSARY
- **Relations (exact):** with default weights `total_t_count() == n_t + 4*n_ccz` where
  `(n_t, n_ccz) = total_t_and_ccz_count()`; `total_beverland_count()` gives `Tof == n_ccz`, `T == t`,
  `R == D_R == rotation`, `meas == measurement`; `to_legacy_t_complexity(ts_per_cswap=4).t ==
  total_t_count(ts_per_rotation=0)` and `.rotations == rotation`; for t = rotation = 0,
  `total_toffoli_only() == n_ccz` and `4*total_toffoli_only() == total_t_count()`.
- **Basis:** the defining expressions at `_bloq_counts.py:186-212, 214-220, 248-258, 276-283`.

### QLT-L1-09 Power — NECESSARY
- **Transformation:** `b -> Power(b, k)`, k log-uniform in [1, 10^6]; `b` has only THRU registers.
- **Relation:** `C(Power(b, k)) == k * C(b)` on all fields.
- **Basis:** `Power` repeats a bloq `power` times and `Power.build_call_graph` returns `{bloq: power}`
  (`bloqs/basic_gates/power.py`); recursion multiplies by the call count (`_bloq_counts.py:387-394`).

### QLT-L1-10 Adjoint preserves non-Clifford counts — OBSERVATION
- **Transformation:** `b -> b.adjoint()`. **Relation:** equal magic fields.
- **Why not necessary:** `And(uncompute=True)` is measurement-based and costs no magic state
  (`_bloq_counts.py:348-352`); any bloq built from compute/uncompute `And` ladders is asymmetric by design.

### QLT-L1-11 Counts are non-negative integers — NECESSARY
- **Input:** random concrete bloq (cap 2048). **Relation:** every field of `C(b)` is an `int >= 0`.
- **Basis:** `GateCounts` is "a data class of counts of the typical target gates in a compilation"
  (`_bloq_counts.py:126-139`); the number of gate applications of a fully concrete bloq is a non-negative integer.
- **Note:** single-output property (no follow-up input); kept because negative counts silently cancel in
  compositions and would otherwise be invisible to L1-01.

---

## 2. L2 — physical mapping (`qualtran.surface_code`)

Outputs of a `PhysicalCostModel` on an `AlgorithmSummary`: `n_cycles`, `n_phys_qubits`, `error`, `duration_hr`.
Model (physical_cost_model.py:90-132): `n_cycles = int(max(factory.n_cycles, data_block.n_cycles))`;
`n_phys_qubits = factory.n_physical_qubits() + data_block.n_physical_qubits(n_algo_qubits)`;
`error = factory.factory_error + data_block.data_error(n_algo_qubits, n_cycles)`;
`duration_hr = cycle_time_us * n_cycles / 3.6e9`.

### QLT-L2-01 Larger data code distance — NECESSARY
- **Transformation:** `data_d -> data_d + 2j`, j in 1..6; everything else fixed.
- **Relations:** (a) `(N' - F) * d^2 == (N - F) * d'^2` exactly, with N the physical qubits and F the factory
  qubits; (b) `N' >= N`; (c) `n_cycles' >= n_cycles`; (d) `error' <= error` (RTOL).
- **Preconditions:** `p / p* <= 0.5`, `d >= 3` (enforced by the generator).
- **Basis:** `DataBlock.n_physical_qubits = 2 d^2 n_tiles` (`surface_code/data_block.py:101-104`);
  `DataBlock.n_cycles = d * n_steps` (`:96-99`), factory cycles do not depend on `data_d`;
  `data_error = n_tiles * n_cycles * a (p/p*)^((d+1)/2)` (`data_block.py:106-112`, `qec_scheme.py:68-70`). Since
  `n_cycles'/n_cycles <= d'/d`, the data error changes by at most `(d'/d)(p/p*)^((d'-d)/2) <= (5/3)(0.5) < 1`;
  the factory error is independent of `data_d`.

### QLT-L2-02 Worse physical error rate, CCZ2T factories — NECESSARY
- **Transformation:** `p -> p' = min(p * u, 0.95 p*)`, u log-uniform in [1.01, 100]. Factory is `CCZ2TFactory`
  or `MultiFactory(CCZ2TFactory)`.
- **Relations:** `n_phys_qubits`, `n_cycles` unchanged; `duration_hr` unchanged (RTOL); `error' >= error` (RTOL).
- **Basis:** `QECScheme.logical_error_rate = a (p/p*)^((d+1)/2)` is increasing in p (`qec_scheme.py:68-70`);
  every term of `CCZ2TFactory.l2_error` is a positive-coefficient combination of p and logical error rates
  (`ccz2t_factory.py:47-125`); `CCZ2TFactory.n_cycles/n_physical_qubits` (`:131-157`), `MultiFactory`
  (`multi_factory.py:42-55`) and the `DataBlock` size/time methods (`data_block.py:85-104`) never read the error
  model.

### QLT-L2-03 Worse physical error rate, 15-to-1 factory — OBSERVATION
- Same transformation (p' capped at 0.1 p*). **Relations:** qubits unchanged; `n_cycles' >= n_cycles`;
  `error' >= error`.
- **Why not necessary:** `FifteenToOne.p_fail/p_out` come from a density-matrix simulation of a noisy circuit
  (`fifteen_to_one_factory.py:56-104`); monotonicity is physically expected but not derivable from a closed form,
  and `p_out = 1 - Tr(...)` is subject to floating-point cancellation at very small p.

### QLT-L2-04 Cycle-time scaling — NECESSARY
- **Transformation:** `cycle_time_us -> k * cycle_time_us`, k in {2, 10, 0.5, 1000, log-uniform [1e-3, 1e3]}.
- **Relations:** `duration_hr' == k * duration_hr` (RTOL); `n_phys_qubits`, `n_cycles` equal; `error` equal (RTOL).
- **Basis:** `duration_hr` formula (`physical_cost_model.py:127-132`); `cycle_time_us` is read nowhere else
  (`:90-120`).
- **Known blind spot (tested):** a wrong constant unit-conversion factor is invisible to this relation.

### QLT-L2-05 Larger algorithm — NECESSARY
- **Transformation:** `gates -> gates + delta` (delta >= 0 field-wise), `n_algo_qubits -> n_algo_qubits + dq`.
- **Relations:** `n_cycles`, `n_phys_qubits` not smaller; `duration_hr`, `error` not smaller (RTOL).
- **Basis:** `n_tiles` is the ceiling of an increasing function for every data block (`data_block.py:139-229`);
  factory `n_cycles` / `factory_error` are non-decreasing in `n_t`, `n_ccz` (`ccz2t_factory.py:136-157`,
  `fifteen_to_one_factory.py:86-104`, `multi_factory.py:45-55`); `data_error = n_tiles * n_cycles * rate`.
- **Assumption:** the per-state error returned by the factory is non-negative (true by definition of a
  probability; a negative `p_out` from floating-point cancellation in `FifteenToOne` would surface here).

### QLT-L2-06 Gate-type redistribution invariance — NECESSARY
- **Transformation:** redistribute `toffoli + cswap + and_bloq` arbitrarily among the three fields; replace the
  clifford and measurement counts by random values; optionally convert r rotations into 11r T gates or back.
- **Relations:** `n_cycles`, `n_phys_qubits` equal; `error`, `duration_hr` equal (RTOL).
- **Basis:** `DataBlock.n_cycles`, `CCZ2TFactory.factory_error/n_cycles` read only
  `GateCounts.total_t_and_ccz_count()` (`data_block.py:96-97`, `ccz2t_factory.py:140-151`); `FifteenToOne` reads
  only `total_t_count()` (`fifteen_to_one_factory.py:96, 103`); both are functions of `n_ccz` and
  `n_t = t + 11 rotation` only (`_bloq_counts.py:186-212`).

### QLT-L2-07 MultiFactory — NECESSARY
- **Transformation:** base `CCZ2TFactory` -> `MultiFactory(base, 1)`, `MultiFactory(base, k)`,
  `MultiFactory(base, k + j)`.
- **Relations:** all four outputs of `MultiFactory(base, 1)` equal those of `base`;
  `N(k+j) - N(k) == j * base.n_physical_qubits()` exactly; `n_cycles(k+j) <= n_cycles(k)`;
  `error(k+j) <= error(k)` (RTOL).
- **Basis:** `MultiFactory` docstring and code: footprint multiplied, cycles divided (ceil), distillation error
  independent of the number of factories (`multi_factory.py:27-55`); data error is proportional to `n_cycles`.

### QLT-L2-08 Error-budget relaxation in `get_ccz2t_costs_from_error_budget` — NECESSARY
- **Source input:** gates, qubits, p in [1e-5, 3e-3], routing overhead, CCZ2T (multi)factory; budget
  `e1 > factory_error`. **Follow-up:** `e2 > e1`.
- **Relations:** `failure_prob(e_i) <= e_i` (RTOL); `footprint(e2) <= footprint(e1)`;
  `duration_hr` equal (RTOL).
- **Preconditions:** factory error < 0.5 (else skip — no meaningful budget); at least one magic gate.
- **Basis:** docstring: `error_budget` is "the acceptable chance of an error occurring at any point"; the data
  code distance is chosen from the left-over budget (`gidney_fowler_model.py:89-95, 121-134`);
  `QECScheme.code_distance_from_budget` returns `d = 2 ceil(r) - 1` (min 3) with
  `r = ln(budget/a)/ln(p/p*)`, hence `a (p/p*)^((d+1)/2) <= budget` and d non-increasing in the budget for
  `p < p*` (`qec_scheme.py:72-83`); `SimpleDataBlock` contributes no cycles (`data_block.py:142-147`).

### QLT-L2-09 Grid search optimality is monotone — NECESSARY
- **Source input:** random sub-grid (1–5 CCZ2T (multi)factories, 1–5 `SimpleDataBlock` distances), budget e1,
  cost function in {qubit_hours, duration_hr, footprint}. **Follow-ups:** (i) budget `e2 > e1`, same grid;
  (ii) same budget, superset grid.
- **Relations:** `failure_prob(best) <= e1`; `cost(best_i) <= cost(best)` and `cost(best_ii) <= cost(best)`
  (RTOL); a feasible source implies feasible follow-ups.
- **Preconditions:** the source grid has a feasible point (otherwise the documented
  `ValueError("No valid factories found!")` -> skip).
- **Basis:** exhaustive loop that discards `failure_prob > error_budget` and keeps the minimum of `cost_function`
  (`gidney_fowler_model.py:215-238`); the minimum over a finite feasible set cannot increase when the set grows.

### QLT-L2-10 Rotation cost models — NECESSARY
- **Input:** slope in [0.1, 4], overhead in [0, 20], bitsize in [1, 40], budgets `eps2 < eps1`.
- **Relations:** `RotationLogarithmicModel.rotation_cost(eps2).t >= rotation_cost(eps1).t`; its
  `preparation_overhead` is zero; `ConstantWithOverheadRotationCost.rotation_cost` is budget-independent and
  equals `GateCounts(toffoli=max(bitsize-2, 0))`; its `preparation_overhead(eps) ==
  bitsize * base.rotation_cost(eps/bitsize)`; `beverland_et_al_model.t_states` is non-increasing in the error
  budget, equals `total_t_count()` when there are no rotations, and equals
  `M_T + 4 M_Tof + M_R * rotation_cost(eps/(3 M_R))` otherwise.
- **Basis:** `rotation_cost_model.py:37-65, 69-95`; `beverland_et_al_model.py:109-156` (eq. D4 of
  arXiv:2211.07629 as quoted in the docstring).

---

## 3. L3 — interface

### QLT-L3-01 Determinism — NECESSARY
- Build the same bloq twice from its description and evaluate `C`, `Q`; evaluate one physical configuration twice.
  All results identical. **Basis:** cost computations are pure functions of frozen attrs objects; no randomness
  is documented or present in `resource_counting/_costing.py` and `surface_code/physical_cost_model.py`.

### QLT-L3-02 Presets vs. explicit configuration — NECESSARY
- `PhysicalCostModel.make_gidney_fowler(d)` == explicit model (p = 1e-3, cycle 1.0 µs, `SimpleDataBlock(d, 0.5)`,
  `CCZ2TFactory(15, 31)`, `QECScheme(0.1, 0.01)`) == legacy `get_ccz2t_costs(...)`;
  `make_beverland_et_al(d, name, factory_ds)` == explicit model (p = 1e-3, cycle 0.4 µs, named data block,
  `FifteenToOne(*factory_ds)`, `QECScheme(0.03, 0.01)`). Integers exact, floats RTOL.
- **Basis:** `physical_cost_model.py:144-188`; `physical_parameters.py:31-90` (cycle = (4·50 + 2·100) ns);
  `qec_scheme.py:90-108`; class defaults in `ccz2t_factory.py:40-41`, `data_block.py:137`;
  `get_ccz2t_costs` "exists for backwards-compatibility" (`gidney_fowler_model.py:32-68`).

### QLT-L3-03 Serialization round trip — NECESSARY
- `b -> bloqs_from_proto(parse(serialize(bloqs_to_proto(b))))[0]` (25 % of cases use `b.decompose_bloq()`).
  `C` and `Q` equal.
- **Basis:** `qualtran.testing.assert_bloq_example_serializes`: the proto "can be deserialized back to a bloq
  which is equal to the original bloq" (`testing.py:560-600`).
- **Note:** exceptions raised by the (de)serializer are recorded as `error` (see finding F7).

### QLT-L3-04 Access-path independence — NECESSARY
- `get_cost_value` with a fresh cache vs. (a) a cache warmed by 1–3 other bloqs, (b) `get_cost_cache(b)[b]`,
  (c) `query_costs(b, [QECGatesCost(), QubitCount()])[b]`, (d) `AlgorithmSummary.from_bloq(b)`.
- **Basis:** `_costing.py:154-252` (the cache holds computed values of the same computation);
  `algorithm_summary.py:47-51`.

### QLT-L3-05 Boundary-size robustness probe — OBSERVATION
- **Input:** sized family with n in {1, 2, 3}; modular bloqs with `mod = 2^n - 1` (60 %) or another odd modulus.
- **Relation:** if the constructor accepts the input, both `C` and `Q` are returned without exception and all
  values are non-negative integers.
- **Why not necessary:** Qualtran does not document minimum sizes; acceptance by the constructor does not
  guarantee that the construction is defined there.

---

## 4. Fault-injection evidence (tests/test_qualtran_rel.py)

Every NECESSARY relation has at least one test that monkeypatches a relevant fault into Qualtran and asserts
that the relation reports a violation (and passes on the same seeds without the fault):

| MR | Injected fault |
|---|---|
| L1-01 | recursion drops the call multiplicity for composite bloqs |
| L1-02 | composite width +100; composite width 0 |
| L1-03 | `Add.build_call_graph` reports one extra `And` |
| L1-07 | `GateCounts.__mul__` drops `cswap`; `total_t_count` made non-linear |
| L1-08 | `total_t_and_ccz_count` omits `cswap` |
| L1-09 | `Power.build_call_graph` off by one |
| L1-11 | `Square` Toffoli count made negative |
| L2-01 | logical error grows with distance; data qubits linear in d |
| L2-02 | error model inverted in p; factory cycles depend on p |
| L2-04 | duration ignores the cycle time |
| L2-05 | tiles decrease with qubits; factory cycles decrease with gates |
| L2-06 | `cswap` weighted twice; Clifford count leaks into `n_cycles` |
| L2-07 | `MultiFactory.n_cycles` multiplies instead of divides |
| L2-08 | code distance two too small; distance grows with budget |
| L2-09 | grid search returns the worst point; grid search ignores the budget |
| L2-10 | sign error in the logarithmic rotation model |
| L3-01 | hidden call counter added to the T count |
| L3-02 | preset parameters drift |
| L3-03 | deserializer returns a different bloq |
| L3-04 | `get_cost_cache` / `from_bloq` disagree with `get_cost_value` |

Testing note: `PhysicalCostModel._get_physical_cost_base_quantities` is `lru_cache`d on (model, algorithm) values;
tests clear it before each batch so that an injected fault is not masked by results cached from a healthy run.

---

## 5. Pilot findings (n = 200 per MR, seed 0)

Command: `python -m metare.run --tools qualtran --n 200 --seed 0 --out <scratch>/qlt_pilot.jsonl`
(qualtran 0.7.0, cirq-core 1.7.0, protobuf 7.37.0, numpy 2.4.6, Python 3.11). 5200 cases, 137 s CPU; slowest
single case 1.3 s (QLT-L3-04 on a Hubbard walk operator), all other MRs < 0.8 s per case.

| MR | kind | pass | violation | skip | error |
|---|---|---|---|---|---|
| QLT-L1-01 | necessary | 200 | 0 | 0 | 0 |
| QLT-L1-02 | necessary | 200 | 0 | 0 | 0 |
| QLT-L1-03 | necessary | 149 | 2 | 49 | 0 |
| QLT-L1-04 | observation | 136 | 20 | 44 | 0 |
| QLT-L1-05 | observation | 178 | 22 | 0 | 0 |
| QLT-L1-06 | observation | 194 | 6 | 0 | 0 |
| QLT-L1-07 | necessary | 200 | 0 | 0 | 0 |
| QLT-L1-08 | necessary | 200 | 0 | 0 | 0 |
| QLT-L1-09 | necessary | 200 | 0 | 0 | 0 |
| QLT-L1-10 | observation | 179 | 21 | 0 | 0 |
| QLT-L1-11 | necessary | 198 | 2 | 0 | 0 |
| QLT-L2-01 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-02 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-03 | observation | 199 | 1 | 0 | 0 |
| QLT-L2-04 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-05 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-06 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-07 | necessary | 200 | 0 | 0 | 0 |
| QLT-L2-08 | necessary | 166 | 0 | 34 | 0 |
| QLT-L2-09 | necessary | 174 | 0 | 26 | 0 |
| QLT-L2-10 | necessary | 200 | 0 | 0 | 0 |
| QLT-L3-01 | necessary | 200 | 0 | 0 | 0 |
| QLT-L3-02 | necessary | 200 | 0 | 0 | 0 |
| QLT-L3-03 | necessary | 81 | 0 | 9 | 110 |
| QLT-L3-04 | necessary | 200 | 0 | 0 | 0 |
| QLT-L3-05 | observation | 162 | 35 | 3 | 0 |

Skips: L1-03/L1-04/L3-03 — bloq has no decomposition (atomic gates, or bloqs that only annotate a call graph);
L2-08 — the factory error alone is >= 0.5; L2-09 — no feasible grid point; L3-05 — constructor rejects the input.
Of the 149 L1-03 passes, 134 are on bloqs with an annotated call graph (two independent count sources) and 15 on
bloqs without one (trivial).

The items below state facts only; **none of them has been through the project's defect-adjudication procedure**
and the category is a preliminary proposal. Categories: SD = suspected defect, DOC = documented behaviour,
MODEL = model approximation / limitation, TBD = undetermined.

### Violations of NECESSARY relations

**F1. `QFTPhaseGradient`: annotated call graph under-counts T gates for even `bitsize >= 4` (QLT-L1-03, 2 cases).**
- Minimal input: `QFTPhaseGradient(4)`.
- Expected (relation): `C(b).t == C(b.decompose_bloq()).t`. Actual: 40 vs 48. Same pattern for n = 6 (112 vs
  152), 8 (168 vs 208), 10 (320 vs 440), 12 (400 vs 512); equal for n = 2, 3, 5, 7, 9, 11.
- Callees: annotated `{QFTPhaseGradient(2, with_reverse=True): 1, PlusEqualProduct(2,2,4): 1, Swap(1): 2}`;
  decomposition `{QFTPhaseGradient(2, with_reverse=False): 2, PlusEqualProduct(2,2,4): 1, TwoBitSwap: 2}`.
- Source: `bloqs/qft/qft_phase_gradient.py:111-117` builds a dict literal with the keys
  `QFTPhaseGradient(self.bitsize // 2)` and `QFTPhaseGradient(self.bitsize - self.bitsize // 2)`; for even
  bitsize the two keys are equal, so the dict keeps one entry with count 1, while `decompose_from_registers`
  (`:82-97`) calls the half-size QFT twice. The annotation also uses the default `with_reverse=True` for the
  halves where the decomposition uses `False` (affects Clifford counts only; seen in QLT-L1-04).
- Proposed category: **SD** (the class docstring calls the T count "O(n^2), based on the approximation for
  PlusEqualsProduct" but does not declare the concrete call graph an estimate; the "upper bound" TODO is in the
  symbolic branch only, and here the annotated value is *lower* than the decomposition).

**F2. Negative Clifford count for 1-bit adders (QLT-L1-11, 2 cases; also QLT-L1-04, QLT-L3-05).**
- Minimal input: `Add(QUInt(1))` (same for `QInt(1)`). Actual: `C = GateCounts(clifford=-3)`; the decomposition
  gives `clifford=1`. Also `AddK(QUInt(1), 1)`: clifford -1; `CAdd(QUInt(1))`: clifford -2 (and_bloq 1).
- Source: `bloqs/arithmetic/addition.py:202-205`: `n_cnot = (n - 2) * 6 + 3`, `And: n - 1`; the formula is
  negative at n = 1, and the negative value propagates into every bloq whose call graph contains a 1-bit `Add`.
- Proposed category: **SD (boundary case, Clifford field only)** — magic-state counts are unaffected.

### Errors

**F7. Serialization (QLT-L3-03, 110 errors).** Four distinct exceptions, all raised inside
`qualtran.serialization`:
- 99× `TypeError: Field qualtran.BloqArg.int_val: Expected an int, got a boolean` for any bloq with a `bool`
  attribute (e.g. `TGate(is_adjoint=False)`, `And`, `Add`'s sub-bloqs). `serialization/bloq.py:54-56` tests
  `isinstance(val, int)` (true for `bool`) and passes the value to an integer proto field, which the installed
  protobuf 7.37.0 rejects. Qualtran 0.7.0 declares `protobuf` without a version bound. Proposed category:
  **TBD (dependency-compatibility; whether it counts as a Qualtran defect depends on the supported protobuf
  range)**. Consequence for this study: with the pinned environment only bloqs without bool attributes
  (81 passes) exercise the round-trip relation.
- 8× `ValueError: Object arrays cannot be saved when allow_pickle=False` for bloqs built with
  `build_from_bitsize` / `from_n_coeff` (shape-only data, `serialization/args.py:38`); 1× `Cannot serialize
  Shaped(...)`. Proposed category: **MODEL/limitation** (symbolic-shape bloqs are not serializable).
- 2× `ValueError: Unable to find a Bloq corresponding to ...mod_subtraction.ModSub` — the module is missing from
  the deserializer's resolver list (`serialization/bloq.py:146-175`). Proposed category: **SD (minor)**.

### Violations of OBSERVATION relations (characterisation only)

**QLT-L1-04 (20).** Clifford counts differ between annotation and decomposition for `MultiTargetCNOT`
(1 vs 2n-1; DOC, issue #1318 TODO in `_bloq_counts.py:363-369`), `MultiAnd` with negative controls
(annotation counts the X gates, e.g. 6 vs 0), `CSwapApprox` (43 vs 41 at n = 2), `CModAddK` (242 vs 244),
`QFTPhaseGradient` (swap bookkeeping, see F1) and 1-bit `Add` (F2). Measurement counts never differed.

**QLT-L1-05 (22).** Symbolic non-Clifford counts differ from concrete ones for:
`HammingWeightCompute` (symbolic and_bloq `n - 1`, concrete `n - popcount(n)`, e.g. 4 vs 3 at n = 5);
`LessThanEqual(n, n)` at n = 1 (3 vs 1); `StatePreparationAliasSampling.from_n_coeff` (e.g. 106 vs 98 And at
n = 52); `SelectSwapQROM`/`QROAMClean.build_from_bitsize` (symbolic block size is not rounded to a power of two:
non-integer T counts such as 11.71 vs 16 at N = 12, and negative values at small N such as T = -152 at N = 2,
bits = 19). Proposed category: **MODEL** (symbolic expressions are leading-order / continuous relaxations);
the negative and non-integer symbolic values are not counted as defects.

**QLT-L1-06 (6).** Total T count decreases with size for `PrepareHubbard` (x = 3 -> 4: 192 -> 108), the Hubbard
walk operator, and alias sampling (29 -> 30 coefficients: 386 -> 378). Proposed category: **MODEL** (discrete
internal parameters, e.g. power-of-two index ranges and precision bits).

**QLT-L1-10 (21).** Adjoint changes `and_bloq` (and for QROAMClean also t/toffoli) for And, MultiAnd,
OutOfPlaceAdder, HammingWeightCompute, BiQubitsMixer, LinearDepthHalfGreaterThan, QROAMClean. **DOC**
(measurement-based uncomputation).

**QLT-L2-03 (1). F9. FifteenToOne error estimate is dominated by floating-point noise at very low p.**
- Input: Gidney–Fowler scheme, `FifteenToOne(13, 5, 5)`, FastDataBlock(d = 49), 3.4e11 Toffoli-like gates
  (1.35e12 T states), p = 1.359e-6 -> 1.909e-6 (case index 127). `error` drops from 1.5e-4 to 3.5e-76.
- `p_out = 1 - Tr(rho_projected * target)` (`fifteen_to_one_factory.py:72-84`) evaluates to 0.0 or to a multiple
  of ~1e-16 for p <~ 2e-6 (measured: 0.0 at p = 1e-6, 1.36e-6, 2e-6; 1.07e-14 at 1e-5); multiplied by the
  T count (`:103-104`) the rounding residue becomes a macroscopic error probability or exactly zero.
- Proposed category: **MODEL (numerical precision of the simulation-based factory model)**.

**QLT-L3-05 (35) — boundary inputs accepted by the constructor.**
- **F3.** `ModSub`, `ModNeg` (and `CModSub`, `CModNeg`, checked manually) raise
  `ValueError: Too-large classical value encountered in val` in both cost queries whenever `mod = 2^n - 1`
  (e.g. `ModSub(QUInt(3), 7)`), because they build `AddK(dtype, mod + 1)` and `mod + 1 = 2^n` does not fit in n
  bits (`bloqs/mod_arithmetic/mod_subtraction.py:89, 104, 172, 197, 270-280, 350-360`). ModAdd, ModAddK, CModAddK,
  ModDbl, CtrlScaleModAdd, CModMulK accept the same modulus. Proposed category: **SD (boundary case)**.
- **F4.** `Negate(QInt(1))`: `ValueError: Too-large classical _Int(bitsize=1): 1` (`AddK(QInt(1), k=1)`,
  `bloqs/arithmetic/negate.py:64`). Proposed category: **TBD** (1-bit signed negate is degenerate).
- **F5.** `HammingWeightCompute(1)` (and `HammingWeightPhasing(1, ·)`): `QECGatesCost` returns `clifford: 1` but
  `QubitCount` raises `RuntimeError ... _QReg(qubits=(), dtype=QAny(bitsize=0))` (zero-width junk register in the
  decomposition). Proposed category: **SD (boundary case)**.
- Negative counts from closed-form annotations at the smallest sizes: `MultiplyTwoReals(1)` toffoli -1
  (`multiplication.py:464`, `n^2 - n - 1`); `QROM/QROAMClean/SelectSwapQROM.build_from_bitsize((1,), ...)`
  and_bloq = measurement = -1 or -2; `ModAddK(1, 1, 1)` clifford -15; 1-bit adders (F2). In an earlier pilot
  (seed 2) `ApproximateQFT(2)` (default `phase_bitsize = 1`) gave toffoli -2 via
  `AddIntoPhaseGrad(0, 1, ...)` (`bloqs/qft/approximate_qft.py:146-148`) — this input is inside the general pool
  and would be reported by QLT-L1-11. Proposed category: **SD (boundary case)** for sizes that are plainly
  valid (ApproximateQFT(2), Add(1)); **TBD** for degenerate ones (1-entry QROM).
- `SelectHubbard(1, 1)` / Hubbard walk at 1x1: `BloqError: LeftDangle.q_y is not an available Soquet`;
  `StatePreparationAliasSampling` with one coefficient: `KeyError: 'target'`. Proposed category: **TBD**
  (degenerate sizes).

### Findings made while building the generators (not part of the pilot counts)

- **F6. FifteenToOne has no domain check.** For p close to threshold, a large prefactor, or unbalanced
  (d_X, d_Z, d_m) (e.g. `FifteenToOne(3, 7, 1)` with a = 0.41, p/p* = 0.02; or `(3, 3, 1)` with the
  Gidney–Fowler scheme at p = 5e-3) the first-order channel probabilities built in
  `fifteen_to_one_factory.py:107-384` exceed 1: cirq raises `ValueError: p_z was greater than 1`, or NumPy emits
  `RuntimeWarning: invalid value encountered in sqrt` and `p_fail` becomes a complex NaN, after which
  `n_cycles` fails with `TypeError: ufunc 'ceil' not supported`. The class docstring of `PhysicalCostModel`
  states the low-error assumption ("sufficiently low to permit a first-order approximation"). Proposed category:
  **MODEL** (out-of-domain input; unhelpful failure mode). The generator therefore restricts FifteenToOne to
  p <= 0.1 p*, the two preset schemes and eight standard triples.
- **F8.** `Product(a_bitsize=n, b_bitsize=5)` with symbolic `n`: `TypeError: cannot determine truth value of
  Relational: n < 5` from Python `max()` in `bloqs/arithmetic/multiplication.py:344` (`Product(n, n)` works).
  Proposed category: **SD (minor, symbolic support)**.
- `get_ccz2t_costs_from_error_budget(n_logical_gates=GateCounts(clifford=10), n_algo_qubits=5)` raises
  `ZeroDivisionError`: it divides by `n_logical_qubits * n_cycles` (`gidney_fowler_model.py:129-130`), which is
  zero for an algorithm without magic-state gates (verified manually). The generator always includes at least one
  such gate. Proposed category: **TBD** (degenerate input; unhelpful failure mode).

### Design uncertainties

1. **QLT-L1-03 as NECESSARY** rests on the `build_call_graph` contract plus Qualtran's own test helper. If
   maintainers regard annotated call graphs as estimates in general, F1 would be DOC rather than SD.
2. **QLT-L1-11 / QLT-L3-05 boundary sizes:** whether n = 1 is a "valid" input for an adder is a judgment call; the
   relation is necessary only for inputs the tool is supposed to support.
3. **QLT-L1-02** proves only bounds; `QubitCount` has no exact compositional law that follows from the docs.
4. **QLT-L2 relations are checked against the same formulas they are derived from** (source-level basis), so they
   are strong regression/mutation oracles but can only reveal defects that break monotonicity/invariance — the
   pilot found none in `qualtran.surface_code` apart from the FifteenToOne numerical issues.
5. **QLT-L3-03** is mostly blocked by the protobuf incompatibility in the pinned environment (55 % errors).
