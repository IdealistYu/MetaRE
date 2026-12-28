# MR specification: pyLIQTR 1.4.2 (held-out tool, experiment E7, Phase 1)

Status: Phase 1 complete (2026-12-18). Classification frozen before any test run of the relations
(snapshot of `metare/relations/pyliqtr_rel.py`, sha256 `ba04da72…`, 11:57 JST); no campaign has been run.
Tool: pyLIQTR 1.4.2 (MIT Lincoln Laboratory), conda env `e7-pyliqtr` (Python 3.11, qualtran 0.4.0,
cirq-core 1.4.0). Module: `metare/relations/pyliqtr_rel.py` (tool name `pyliqtr`, ids `PLQ-Lx-yy`).
Tests: `tests/test_pyliqtr_rel.py`. Machine-readable summary: `results/framework/heldout.json` key `pyliqtr`.

Inputs used: only `docs/framework.md` (model, patterns, Lemmas 1–4, procedure §3), the installed pyLIQTR
source and docstrings, the qualtran 0.4.0 source that pyLIQTR calls, and the public notebook
`Examples/Algorithms_and_Infrastructure/scheduling_example.ipynb` (read-only, GitHub, quoted below as
"notebook"). A feasibility sketch was read; its pattern guesses (older six-letter catalogue) were not
reused without re-deriving them. Line numbers refer to
`site-packages/pyLIQTR/...` in env `e7-pyliqtr` unless a file is named otherwise.

## 1. Step 1 — locating the stages

| Stage | pyLIQTR API | Outputs |
|---|---|---|
| κ (counting) | `utils.resource_analysis.estimate_resources(element, rotation_gate_precision=1e-10, circuit_precision=None, profile=False)` | `LogicalQubits`, `T`, `Clifford` (+ `Rotations` if `profile`) — integers |
| κ (second counter) | `scheduler.scheduler.schedule_circuit(...)["Gate profile"]` | per gate class counts — integers |
| μ (scheduling) | `schedule_circuit(circuit, architecture_config, rotation_gate_precision, decomp_level, decomposition_protocol, json_output_filename)` with `scheduler_utils.architecture(user_input_timings)` and `state_factory(production_time, consumption_time, production_limit, success_prob)` | `Total time for execution` (int), `Circuit T-depth` (int), `Number of qubits used` (int) |
| ι (interface) | element forms (gate / operation / circuit), `circuit_precision` vs `rotation_gate_precision`, cirq vs QASM-line input, recursive vs hierarchical protocol, JSON outputs (`json_output_filename`, `write_resource_estimation_json`) | as above |

pyLIQTR has **no error-correction / physical-qubit model** (no code distance, no physical error rate) and
**no optimiser**: counting is a sum, rotation synthesis a seeded closed form, scheduling a greedy list
scheduler. This decides ENLARGE and most of PERTURB (below).

Input generator (all relations): random circuits of 1–14 gates on 1–4 `LineQubit`s over
{H, S, S†, X, Y, Z, T, T†, Rx, Ry, Rz, CNOT, CZ, TOFFOLI}; rotation angles `j·π/97` (j=1..96, never
Clifford). Stored as JSON `[gate, [qubits], j]`. Architectures: integer times in multiples of 50 (50–400),
1–2 T factories and 1 Toffoli factory with `success_prob = 1` unless stated, `MISC = 0` (the notebook:
"`sets.MISC` ... must be included in every timing dictionary"). Each case runs in < 0.1 s.

## 2. Pattern table (11 patterns)

| Pattern | Decision | Relations (N = necessary, O = observation) | Reason |
|---|---|---|---|
| COMPOSE | necessary | N: L1-01, L1-02, L1-03, L1-04, L1-05; O: L2-01 | Lemma 1 holds for counts (source sums over ops). Scheduled time: only bounds, no documentation excluding cross-boundary effects (factory pools) → O |
| REWRITE | necessary | N: L1-06, L1-07, L1-08, L1-09, L2-02 | per-op cost is a function of the gate only; scheduler classifies by gate name and uses qubits only as keys |
| GROW | necessary | N: L1-10; O: L2-03 | sum of non-negative terms; greedy schedule: no lemma |
| REFINE | necessary | N: L1-14; O: L1-15 | for cirq composite gates the tool's cost *is* the decomposition cost; annotated pyLIQTR operators: no documented agreement |
| ENLARGE | **observation only** | O: L2-04 | no optimiser over a feasible set (greedy scheduler, first-available factory, scheduler_utils.py:250-267): Lemma 2 premise fails. No error budget / search mode exists |
| PERTURB | necessary | N: L1-11, L2-06; O: L2-05 | rotation synthesis is a seeded monotone closed form; gate-time perturbation goes through a greedy scheduler (Lemma 3 premise fails) |
| SCALE | necessary | N: L1-12, L2-07 | docstring of `circuit_precision`; Lemma 4 + source proof for the scheduler with k = 2^j |
| FORMULA | necessary | N: L1-13, L2-08 | rotation formula (source comment + code); Clifford chains (docstrings) |
| PATH | necessary | N: L3-01, L3-02; O: L3-03, L3-04, L3-05 | documented equivalences (docstrings) vs alternatives without an equivalence claim |
| ROUNDTRIP | necessary | N: L3-06, L3-07, L3-09; O: L3-08 | JSON outputs documented to contain the results / the input architecture |
| VALID | necessary | N: L1-16, L2-09, L2-10; O: L2-11 | definitions; determinism only provable for success_prob = 1 |

Totals: 36 relations, **26 necessary, 10 observation**; 11/11 patterns instantiated; 10 patterns with at
least one necessary relation; 1 pattern observation-only (ENLARGE); 0 not applicable.
By layer: L1 16 (15 N), L2 11 (6 N), L3 9 (5 N).

## 3. Per-relation checklist

Comparison: all compared outputs are Python integers (or dicts of integers / strings), so every comparison is
**exact**; no tolerance is used anywhere. The one float computation in a relation (`δ/R`, L3-01; `kδ/(kR)`,
L1-12) is done exactly as the tool does or is exact by construction (k a power of two).
Self-tests (all relations): `test_mr_runs_without_framework_errors` (8 cases, no error from our code) and
`test_outcome_inputs_are_json_serialisable`. Known-input tests are per family:
`test_known_input_estimate_hand_computed`, `test_known_input_schedule_hand_computed`,
`test_t1_reimplementation_matches_documented_constants`, `test_scale_arch_and_qasm_lines`. Fault injection
(necessary only): `test_fault_is_detected[<id>:<fault>]`, ≥ 3 more violations in 30 cases than on the
unmodified tool.

### L1 — logical counting

**PLQ-L1-01** — COMPOSE — N — basis: source.
Transformation: c1, c2 → c1;c2 (concatenation). Relation: `T, Clifford, Rotations` (profile=True) of c1;c2 =
sum. Precondition: none. Basis: resource_analysis.py:85-95 "for moment in stc: for op in moment: ...
ret += thisComplexity"; qualtran t_complexity_protocol.py:50-53 `TComplexity.__add__` componentwise;
l.158-161 profile mode returns the raw counts. Lemma 1 (sum). Fault: `f_extra_t_per_call`.

**PLQ-L1-02** — COMPOSE (k-fold) — N — source. c → c*k (k=2..5). Counts ×k. Same basis. Fault:
`f_extra_t_per_call`.

**PLQ-L1-03** — COMPOSE — N — source. c1, c2 → c1;c2 in default mode at fixed `rotation_gate_precision` ε.
Relation: T additive only. Basis: l.152-154 `T += get_T_counts_from_rotations(R, gate_precision=ε)` =
R·T1(ε) (l.183-187 `return T_from_single_rotation*num_rotation_gates`), linear in R. Precondition:
`circuit_precision=None` (with `circuit_precision` the per-rotation ε depends on the total R, so additivity
fails by design). Clifford is excluded because l.155 adds `2*Ts_from_rotations + 1`, i.e. +1 per call:
Lemma 1's premise (cost defined by an aggregation) fails for Clifford in default mode. Fault:
`f_extra_t_per_call`.

**PLQ-L1-04** — COMPOSE (parallel) — N — source. c2 placed on qubits disjoint from c1. LogicalQubits and
profile counts add. Basis: as L1-01 plus l.133 `{'LogicalQubits': cirq.num_qubits(circuit_element)}`.
Fault: `f_extra_t_per_call`.

**PLQ-L1-05** — COMPOSE — N — mixed. Scheduler `Gate profile` of c1;c2 = sum of the profiles (8 keys).
Basis: docstring scheduler.py:55 "gate_profile: a dictionary tracking each type of gate to be counted and
how many times it occurs"; l.694-739 `gate_counting` adds one count per finished basic instruction
(rotations: `rotation_to_t` counts, l.711-723). Precondition: basic gates only (no complex-op
decomposition), random architecture with s=1. Fault: `f_sched_extra_count`.

**PLQ-L1-06** — REWRITE — N — source. Injective qubit relabelling (LineQubit permutation/shift or
NamedQubit). All `estimate_resources` outputs equal (both modes, random ε). Basis: l.58-59 replaces the op
by its gate; LRU cache key `_get_hash` = op.gate (qualtran t_complexity_protocol.py:178-196); sum as L1-01;
l.133 count invariant under injective maps. Fault: `f_qubit_dependent`.

**PLQ-L1-07** — REWRITE — N — source. One op per moment (`InsertStrategy.NEW`) vs EARLIEST packing.
Outputs equal. Basis: the l.85-95 sum ranges over all ops irrespective of moments. Fault:
`f_moment_dependent`.

**PLQ-L1-08** — REWRITE/GROW — N — source. Insert 1–6 Clifford gates (H, S, S†, X, Y, Z, CNOT, CZ) at
random positions. Relation: T and Rotations unchanged, Clifford + number inserted (profile). Basis: qualtran
t_complexity_protocol.py:110-112 "if cirq.num_qubits(stc) <= 2 and cirq.has_stabilizer_effect(stc): #
Clifford operation. return TComplexity(clifford=1)", reached through pyLIQTR's strategy list
resource_analysis.py:61-68 (cirq gates have no `_t_complexity_`, are not Bloqs). Fault: `f_h_counts_as_t`.

**PLQ-L1-09** — REWRITE — N — source. Replace each gate by one of the same counted class (T↔T†;
1-qubit Clifford ↔ 1-qubit Clifford; CNOT↔CZ, optionally with swapped qubits; Rx↔Ry↔Rz at the same
non-Clifford angle; TOFFOLI kept). Profile counts equal. Basis: t_complexity_protocol.py:110-119 (Clifford
test; `_T_GATESET = cirq.Gateset(cirq.T, cirq.T**-1)` l.24; `_ROTS_GATESET` X/Y/ZPowGate l.25). Fault:
`f_h_counts_as_t`.

**PLQ-L1-10** — GROW — N — source. Append 1–6 gates (possibly on one new qubit). No output component
decreases (random mode). Basis: sum of TComplexity values with non-negative components; default mode adds
R·T1(ε) ≥ 0 with T1 fixed for fixed ε. Fault: `f_even_length_halved`.

**PLQ-L1-11** — PERTURB — N — source. ε → ε/m (m ∈ {2,10,100,1000}), default mode, ≥ 1 rotation. T and
Clifford do not decrease. Basis: l.182-186 `random.seed(seed)` then `int(random.gauss(T_COUNT_SLOPE *
np.log2(1 / precision) + T_COUNT_CONST, T_COUNT_STD_DEV))`; `random.seed` resets the cached Gaussian, so the
standard normal draw z is the same on every call and T1 = int(μ(ε) + 2.06 z) is non-increasing in ε
(int truncation is monotone). Not via Lemma 3 (no optimiser; see §5). Fault: `f_t1_decreasing`.

**PLQ-L1-12** — SCALE (× COMPOSE) — N — mixed. c, δ → c*k with `circuit_precision = kδ`, k ∈ {2,4}.
Relation: T(c*k, kδ) = k·T(c, δ). Basis: docstring l.122 "circuit_precision: If not None, the approximation
error for each rotation gate will be bounded by `circuit_precision` divided by the number of rotation gates
in `circuit_element`"; l.177-178 `precision = (circuit_precision / num_rotation_gates)`; (kδ)/(kR) = δ/R
exactly in binary floating point for k a power of two. Precondition: ≥ 1 rotation. Faults:
`f_extra_t_per_call`, `f_circuit_precision_not_divided`.

**PLQ-L1-13** — FORMULA — N — mixed. Default-mode result equals profile result plus the documented
synthesis cost: T = T_p + R·T1(ε); Clifford = C_p + 2R·T1(ε) + [R>0]; LogicalQubits equal. T1 is
re-implemented independently (`pr.t1`, own `random.Random(0)` instance). Basis: docstring l.123 "profile:
set to True to include rotation gates as a separate count rather than estimating their Clifford+T counts";
code comment l.175-176 "For single qubit rotation gates with a precision of ε, the T count is 3.02 *
log2(1/ε) + 0.77"; l.154-155. The Gaussian noise and the "+1" are source-only. Fault: `f_t1_decreasing`.

**PLQ-L1-14** — REFINE — N — source. Insert a cirq composite gate g ∈ {TOFFOLI, CCZ, CSWAP} into a random
circuit; follow-up replaces it by its one-level decomposition **computed as the tool does**: the gate
decomposed on `cirq.LineQid.for_gate(g)` and mapped to the op's qubits. Profile counts equal (LogicalQubits
too when no ancilla is introduced). Precondition (checked at run time, else Skip): `from_measurement`,
`_from_explicit_annotation`, `_from_directly_countable`, `_plyqt_from_bloq_build_call_graph` all return None
for g. Basis: resource_analysis.py:61-68 strategy order ending in `_from_cirq_decomposition`; qualtran
decompose_protocol.py:36-39 `cirq.decompose_once_with_qubits(val, cirq.LineQid.for_gate(val), ...)`.
Fault: `f_decomposition_doubled`. *Relation error found by self-test (see §5, item 4).*

**PLQ-L1-15** — REFINE — O — source. `BinaryToUnaryBits(n)` (n=1..6): annotated cost vs cost of its
decomposition. The annotation (BinaryToUnary.py:176-179) is tried first (resource_analysis.py:61-68);
nothing documents agreement (annotations may be deliberately cheaper).

**PLQ-L1-16** — VALID — N — source. All outputs are non-negative ints; LogicalQubits = number of distinct
qubits; two calls give equal results. Basis: definition of counts; l.133; the only randomness is seeded
(l.182). Faults: `f_nondeterministic`, `f_negative_count`.

### L2 — scheduling

**PLQ-L2-01** — COMPOSE — O — source. max(t(c1), t(c2)) ≤ t(c1;c2) ≤ t(c1)+t(c2). Lemma 1 consequence:
bounds only, and nothing documents that factory pools (state carried across the boundary,
scheduler_utils.py:320-355) and the greedy list scheduler (scheduler.py:749-784) do not cross the boundary.

**PLQ-L2-02** — REWRITE — N — source. Injective relabelling (LineQubit or NamedQubit). time, T-depth,
qubits and profile equal. Basis (whole-file source argument): gate class is decided by `str(op)[:2]`, which
starts with the gate name (Instruction.py:42-43, 161-166; scheduler.py:708-734); qubits appear only as
dict keys and in equality tests (DAG.py:44-122 `dependency_log`, `qubit_node_idx`; scheduler.py:411-490
resources); every iteration order is the insertion order of the op sequence, which a relabelling preserves
(`transform_qubits` keeps moments and op order). Precondition: basic gates only, `decomp_level=0`.
Fault: `f_sched_qubit_dependent`.

**PLQ-L2-03** — GROW — O — source. Appending 1–5 gates does not decrease time or T-depth. Appended gates
may commute forward in the DAG (Z/X dependency groups, DAG.py:94-95) and take factory states.

**PLQ-L2-04** — ENLARGE — O — source. Add a copy of a T factory, or raise one production limit: time does
not increase. Lemma 2 needs an exact optimiser; the scheduler takes the first factory with a state in its
pool, else the one with the smallest reported time (scheduler_utils.py:250-267).

**PLQ-L2-05** — PERTURB — O — source. One integer gate time (H, S, CX, CZ or Pauli) +50..200: time does
not decrease. Lemma 3 premise fails (greedy scheduling; factories refill with elapsed time).

**PLQ-L2-06** — PERTURB — N — mixed. ε → ε/m (m ∈ {2,10,100}), ≥ 1 rotation, default architecture:
profile T and H do not decrease. Basis: docstring scheduler.py:824 "rotation_gate_precision: precision used
to decompose rotations into T-gates"; l.797-803 seeded closed form, `cliff = (t * 2) + 1`; l.711-723 adds
them per rotation. Fault: `f_sched_t1_decreasing`.

**PLQ-L2-07** — SCALE — N — source. Every integer gate time and every factory production/consumption
time × k, k ∈ {2,4,8}. Relation: time × k; T-depth, qubits, profile unchanged. Basis: Lemma 4 + source:
times enter only through sums, order comparisons (`execution_q.sort`, `finish_time <= first_done_time`,
scheduler.py:559-580, 769) and `math.floor((1/self.production_time) * elapsed_time * self.success_prob)`
(scheduler_utils.py:334), which is invariant under common scaling and, for k a power of two, exact in binary
floating point (scaling by 2^j commutes with rounding); with `success_prob = 1`, `random.random() <
self.success_prob` (l.347) is always true; T-depth and profile do not read times (scheduler.py:610-739;
`depth_from_rotations` uses `limits['T']`, a count). Preconditions: integer times (`__getitem__` accepts only
`int`, scheduler_utils.py:214), s = 1, basic gates. Fault: `f_gate_time_plus_one`.

**PLQ-L2-08** — FORMULA — N — mixed. Independent chains of H/S/Y gates on 1–4 qubits, randomly
interleaved, random architecture. Relation: time = max over qubits of the summed gate times; T-depth 0;
qubits = n; profile H, S, Pauli = gate counts, others 0. Basis: scheduler_utils.py:208-211 "Returns an
integer execution time given a type of gate"; notebook "A gate which is not reliant on a magic state factory
can simply be keyed to an integer"; `Scheduler.schedule` docstring scheduler.py:750-757 ("Query the DAG for
free nodes ... Move instructions from the ready queue to the execute queue as appropriate ... Execute all
instructions in the execute queue which finish before or at the current timestep"); Clifford gates are not a
limited resource (`limits['Clifford'] = 1e8`, scheduler_utils.py:202-203); H, S, Y take an 'All' dependency
(Instruction.py:79-87), so a chain on one qubit is serial, and chains on different qubits are independent.
Fault: `f_gate_time_plus_one`. *Pilot violations seen in self-test (§6).*

**PLQ-L2-09** — VALID — N — mixed. time is an int ≥ 0; 1{#T>0} ≤ T-depth ≤ #T (profile T); qubits =
number of circuit qubits. Basis: docstring scheduler.py:48 "t_depth: keeps track of the number of timesteps
which include a T-gate"; l.838 "'Number of qubits used'"; basic-gate circuits allocate no ancilla.
Fault: `f_tdepth_inflated`.

**PLQ-L2-10** — VALID — N — source. Two runs with fresh architecture objects, success_prob = 1, are
equal. Basis: the only random draws are `random.random()` (scheduler_utils.py:347, always true for s=1) and
the seeded rotation draws (scheduler.py:797); factory state is per object and reset (scheduler.py:781).
Fault: `f_sched_nondeterministic`.

**PLQ-L2-11** — VALID — O — source. Same with success_prob ∈ {0.3,0.5,0.7,0.9}: the global RNG is not
seeded by the scheduler except as a side effect of `rotation_to_t`; determinism is not documented.

### L3 — interface

**PLQ-L3-01** — PATH — N — documentation. `circuit_precision = δ` ≡ `rotation_gate_precision = δ/R`
(R = profile Rotations, ≥ 1). Basis: docstring resource_analysis.py:122 (quoted under L1-12). All outputs
equal. Fault: `f_circuit_precision_not_divided`.

**PLQ-L3-02** — PATH — N — mixed. `estimate_resources(gate) = (op) = (cirq.Circuit(op))` for a random
gate incl. CCZ/CSWAP, both modes. Basis: docstring l.120 "circuit_element: element to estimate resources of.
Can be circuit, gate, or operation"; l.83-95 all three reach `_pylqt_t_complexity_for_gate_or_op` on the same
gate; l.133. Fault: `f_circuit_path_differs`.

**PLQ-L3-03** — PATH — O — documentation. Scheduler with QASM lines (`"cx q[3], q[1]"`, format of the
notebook example, no semicolons) vs the same cirq circuit (no rotations). Notebook: "you can input a qasm
string (or list of qasm strings)" but "a number of features will not be available when using qasm input";
docstring scheduler.py:814 lists only `cirq.Circuit`. No equivalence is claimed.

**PLQ-L3-04** — PATH — O — documentation. Recursive vs hierarchical `decomposition_protocol` on circuits
with complex ops (SWAP, CSWAP). Notebook: "Method of advanced decomposition to be used for complex
operations" — alternatives, no equivalence stated. (`decomp_level` 0 vs 'Full' is documented to differ —
notebook "NOTE: T-depth, qubit counts, and execution time will differ at different decomposition levels" —
so no relation was written for it.)

**PLQ-L3-05** — PATH — O — source. Scheduler profile T = `estimate_resources` T at the same precision
(no Toffoli). Both use the same constants, but no document says the two counters agree.

**PLQ-L3-06** — ROUNDTRIP — N — documentation. Every key of the returned dict appears with the same value
in the file written by `json_output_filename`. Basis: docstring scheduler.py:834 "json_output_filename: if
set, results will write to JSON file named according to input string"; notebook "results dictionary will
output to a JSON file named according to the input". Fault: `f_json_time_off_by_one`.

**PLQ-L3-07** — ROUNDTRIP — N — documentation. With a user architecture (success_prob also 0.5/0.9), the
JSON `Input parameters` contain the integer gate times (as written, `str(int)`) and every factory's
production/consumption time, limit and success probability. Basis: notebook "If JSON output is specified,
all input architecture parameters will be included in that file." Fault: `f_json_factory_param_wrong`.

**PLQ-L3-08** — ROUNDTRIP — O — mixed. Same for `architecture_config=None` against the values of
`architecture()` (scheduler_utils.py:170-180). Classified O because it is not stated that the implicit
default counts as an "input". **Disclosure:** while reading the source for L3-06/07 (before classification)
we saw that the default branch (scheduler.py:979-1006) hard-codes success probability 0.7 and
Measurement/Reset 100 while `architecture()` uses 1 and 0; this relation is therefore not a blind test.

**PLQ-L3-09** — ROUNDTRIP — N — mixed. `write_resource_estimation_json` for 1–3 models: the file's
`logical_resource_estimates` list equals `num_logical_qubits`/`num_t_gates` (and the `expected_*` copies) of
the given estimates, in order. Basis: docstring resource_analysis.py:273-275 "Accepts a nested dictionary
of resource estimates and writes to a formatted JSON file."; l.277-295. Fault: `f_write_json_drops_t`.

## 4. Test results (Phase 1 self-tests only)

`QDK_PYTHON_TELEMETRY=none .../envs/e7-pyliqtr/bin/python -m pytest -q tests/test_pyliqtr_rel.py`:
**72 passed in 6.1 s** (registry, 5 helper/known-input tests, 36 run-without-error tests, JSON test, the
"every necessary MR has a fault" test, 28 fault-injection tests covering all 26 necessary relations).
Without pyLIQTR (envs `metare`, `e7-openfermion`) the module imports and registers 36 MRs; the test module
is skipped.

## 5. Size and where the framework was unclear

Source read: resource_analysis.py 315 lines, scheduler package 1 972 lines, qualtran t_complexity_protocol.py
257 lines, decompose_protocol.py 43 lines, one notebook.
Code: `metare/relations/pyliqtr_rel.py` 944 lines (797 non-blank; 36 relations); tests 349 lines.
Patterns: 11 instantiated, 0 not applicable, 1 observation-only (ENLARGE); relations 26 N / 10 O.

Points where the procedure was unclear or insufficient:

1. **No lemma for closed forms or greedy procedures.** Lemmas 2–3 assume an exact Pareto optimiser.
   pyLIQTR has none. For the seeded closed form (L1-11, L2-06) monotonicity follows directly from the
   formula — the framework offers no lemma for "monotone closed form" and I used a FORMULA-style argument
   under the PERTURB pattern. For the greedy scheduler the framework only says the premise fails
   (→ observation); it does not say whether a direct source proof (as for L2-07, L2-02) may make a relation
   necessary. I allowed it; another instantiator might not.
2. **Depth and form of a source basis.** Step 3 asks for "the source location". L2-02 and L2-07 rest on
   *negative, whole-module* facts ("qubits are only used as keys", "times enter only through sums,
   comparisons and one floor"), which have no single location. The framework does not say how much source
   must be read, or how to cite such claims.
3. **Basis kinds.** documentation / paper / source / mixed does not distinguish docstrings, code comments
   and prose docs. Most pyLIQTR "documentation" is docstrings; one formula is a code comment (L1-13).
   I counted docstrings and the notebook as documentation and code comments as source.
4. **REFINE: which decomposition?** "documented cost-of-decomposition rule" was ambiguous. My first
   instantiation of L1-14 used `cirq.decompose_once(op)` on the actual qubits; the tool decomposes the
   *gate* on canonical qubits, and cirq's CSWAP decomposition depends on qubit adjacency, giving 1
   violation in 5 pilot cases. This is a **relation error** (ours), found by the step-7 self-test after the
   classification was frozen; fixed in the implementation, classification unchanged. Step 2 should say that
   the reference transformation must replicate the tool's own rule exactly.
5. **Non-aggregation corrections.** Lemma 1 requires cost(P;Q) = cost(P) ⊕ cost(Q). Default-mode Clifford
   counts have a +1 per call. The framework does not say whether to drop the component, add the
   correction to the relation, or treat it as a finding; I dropped it from COMPOSE (L1-03) and covered it
   with FORMULA (L1-13).
6. **Combined patterns.** L1-12 is COMPOSE × SCALE; the catalogue has no rule for assigning one pattern.
7. **Floating point.** Lemma 4 speaks of rounding/integer conversion but not of floating-point exactness;
   the scheduler's floor of a float product required the extra precondition k = 2^j.
8. **Knowledge gained while reading source.** Step 5 says "classify before any run", but reading the
   source to establish the basis already reveals some violations (L3-08). The procedure has no rule for
   this; I classified it as observation and disclosed it.
9. **Pilot violations of necessary relations during self-test.** Step 7 runs the relation on the real
   tool; L2-08 showed violations there (§6). The framework does not say whether self-test runs count as a
   campaign or how such violations are handled before Phase 2. I left the class unchanged and did not
   triage.
10. **Layer assignment.** The scheduler mixes κ (gate profile) and μ (time); the stage→layer mapping is
    not one-to-one. I put the scheduler's gate-profile additivity in L1.
11. **Known-input test per relation** (step 7) is not well defined for a metamorphic relation; I wrote
    hand-computed known-input tests per family, not per relation.
12. The `mr_kind` taxonomy (metamorphic / differential / invariant / conformance) required for
    `heldout.json` is not defined in the framework; the mapping is mine.

## 6. Pilot outcomes seen during self-tests (not findings, not triaged)

Seed 7, 20 cases per relation, unmodified tool (only to check that the implementation runs):
all necessary relations passed 20/20 except **PLQ-L2-08 (6/20 violations**; e.g. chains
`[H,Y]` on q1 and others, measured time 550 vs predicted 500). Observations: L2-01 2/20, L2-05 1/20,
L2-11 1/20, L3-03 9/20, L3-04 4/20, L3-08 20/20 violations. These go to triage (framework §4) in Phase 2;
the classification above was frozen before they were seen and has not been changed.
