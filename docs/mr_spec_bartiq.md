# Metamorphic relations for Bartiq — specification

Tool under test: **Bartiq 0.17.0** with **qref 0.11.1** and sympy 1.14.0, in the separate conda environment
`metare-bartiq` (versions pinned in `environment-bartiq.yml`).

> **Note of 2026-12-18.** This specification was written on 2026-12-15 against Bartiq 0.12.1 / qref 0.11.0, the
> version that Qualtran 0.7.0 pins. Bartiq is now tested at its latest release,
> 0.17.0. The relation definitions were not changed. What changed:
>
> - *Expansion convention.* From release 0.13 on, `compile_routine` leaves the costs of subroutines symbolic by
>   default. The relations compare fully expanded costs, so the adapter in `metare/relations/bartiq_rel.py`
>   passes the documented flag `CompilationFlags.EXPAND_RESOURCES` to every compilation; the former argument
>   `skip_verification=True` is passed as the flag `SKIP_VERIFICATION`. The default (non-expanded) mode of
>   0.17.0 is not tested.
> - *Source references.* File paths and line numbers below are those of 0.12.1 and were not re-derived for
>   0.17.0; statements such as "`CompilationFlags` does not exist in 0.12.1" describe that release.
> - *Results.* The "Pilot findings" section and all counts below are the original record for 0.12.1. Current
>   results are in `results/rq1/BTQ-*.jsonl` and `results/triage/findings.json`. On 0.17.0 one
>   earlier item no longer occurs and was dropped, B1, B3, B4, B5 and B8 reproduce, and a new item B10
>   (`max()` with an irrational constant argument raises `TypeError`) was added.
>
> The text below is otherwise the original record.
Implementation: `metare/relations/bartiq_rel.py`; unit tests and fault injection: `tests/test_bartiq_rel.py`.

Sources used as *basis* (all read directly):

- Installed source, paths relative to `site-packages/bartiq/` (line numbers are those of 0.12.1).
- Documentation page "Compilation", <https://psiq.github.io/bartiq/latest/concepts/compilation/> (fetched 2026-12-15).
  The page is for the *latest* release, not 0.12.1 (it mentions `CompilationFlags`, which 0.12.1 does not have), and
  states itself that "the code is the only source-of-truth". Whenever the page and the 0.12.1 source could differ,
  the source line is the basis and the page is only supporting evidence.
- "Known limitations", <https://psiq.github.io/bartiq/latest/limitations/> (nothing there concerns the relations below).
- QREF schema docstrings, `site-packages/qref/schema_v1.py` (sequence classes at lines 170–227).

## 0. Common definitions

### 0.1 What Bartiq computes

A *routine* (QREF v1) is a tree. Each routine has input parameters, ports, resources (name, type ∈ {additive,
multiplicative, qubits, other}, symbolic value), children, connections between ports, `linked_params` (parent
symbol → child parameter), optional `local_variables` and an optional `repetition`.
`compile_routine(R)` returns the same tree with every resource value and port size expressed in the root's
parameters ("transforming a routine defined in terms of routine-local variables into one defined in terms of global
input parameters", `compilation/_compile.py:123-126`). `evaluate(C, θ)` substitutes values for parameters in a
compiled routine (`compilation/_evaluate.py:60-88`).

Resource types (`_routine.py:33-39`; roll-up in `_compile.py:381-427`): a parent that does not itself declare an
*additive* (*multiplicative*) resource `X` receives the sum (product) of `X` over the children that have it.
`qubits` and `other` resources are not rolled up. In a routine with `repetition` (exactly one child, no own
resources, `verification.py:35-79`) additive resources become `sequence_sum`, multiplicative ones `sequence_prod`,
`qubits` resources are dropped for constant sequences, anything else is an error (`_compile.py:209-249`).

### 0.2 Input generator (`gen_tree`)

Random QREF dictionaries; every outcome stores the dictionary itself plus `(seed, cfg)`:

- tree depth 1–4 below the root, 1–5 children at the root and 1–3 below, at most ~14 routines;
- parameters: root 1–3, inner routines 0–2, drawn from small pools; with probability 0.25 the root uses the same
  pool as inner routines (`shared_names`), so the same letter can denote different things at different levels;
- resource values: random expressions over the local parameters and port-size symbol built from `+`, `*`, integer
  powers, `ceiling(log2(·+1))`, `floor(·/c)`, `max`, `min`, `log2`, `sqrt` (integer-only variant adds `%`);
  all values are non-negative on positive integer inputs;
- 1–2 additive resources per leaf (names `T_gates`, `toffolis`, `rotations`), optionally a multiplicative one
  (`mult_factor`) and an `other` one (`aux_peak`);
- links: each child parameter is linked to a random parent parameter, local variable or port-size symbol
  (integer-valued), or left unlinked with probability 0.1 (Bartiq then promotes it to the root as `child.param`);
  unlinked parameters of deeper descendants are linked by an ancestor through a *deep* link
  (`child.grandchild.param`) with probability 0.5;
- local variables (probability 0.3), explicitly declared parent resources referring to `child.X` (0.2);
- ports (probability 0.5): every routine has `in_0`/`out_0`, children are wired as one chain; leaf output sizes
  are `s`, `s+1`, `2*s`, `s+param` or constants; composite output sizes are left to Bartiq (`size: null`);
- repetition (probability 0.2 per composite): constant, arithmetic, geometric, custom or closed-form sequence,
  literal count 1–4 or a symbolic count parameter `reps`.

Restrictions that keep generated inputs inside what the 0.12.1 source accepts or defines:
no `other`/`qubits` resource directly under a repetition (rejected, `_compile.py:242-245`); no multiplicative
resource below a non-constant sequence or below a symbolic count (semantics undefined, see BTQ-L1-05, and numbers
explode); geometric ratio ≥ 2 and literal count in the general generator (ratio 1 is exercised only by BTQ-L1-04);
no through ports, one input and one output port per routine; no `constraints`.

Renaming MRs (L1-06/08/09) do not edit strings. The generator consumes randomness independently of names, so the
same seed with another name table yields the consistently renamed routine
(tested by `test_generator_is_deterministic_and_renaming_preserves_structure`).

### 0.3 Equality of expressions (`expr_equal`) — tolerance

For two values `a`, `b` (sympy expression, int or float):

1. if either contains `nan`, `zoo` or `±oo` → **undecided**;
2. structurally equal → equal;
3. `expand(a-b) == 0` (if ≤ 400 operations) or `simplify(a-b) == 0` (if ≤ 60 operations), both under a 0.4 s
   time limit → equal; a failure or timeout of this step proves nothing and is ignored;
4. otherwise evaluate both at 8 random points, every free symbol an integer in [1, 24], with 40-digit arithmetic.
   A point counts if both sides are finite reals. Any counted point with
   `|a-b| > 1e-9 · max(1, |a|, |b|)` → **not equal** (the point is stored as witness); a point where exactly one
   side is finite → not equal; if at least 5 points count and all agree → equal; otherwise **undecided**.

Only step 4 can produce "not equal", so sympy being unable to simplify never causes a violation. "Undecided" maps
to verdict `skip`. The relative tolerance 1e-9 is needed because Bartiq converts numeric results through 15-digit
floats (`symbolics/sympy_backend.py:38,116-132`) and its arithmetic-sequence formula uses the float `0.5`
(`repetitions.py:71`). Integer exactness is examined separately (BTQ-L3-11).

Compiled routines are compared through *snapshots*: `{res:<name> → value, type:<name> → type, port:<name> → size,
rep:count → count}`, for the root only or for the whole tree (keys prefixed by the child path). A key present on
one side only is a difference.

### 0.4 Verdicts

`pass` / `violation` as above; `skip` when a stated precondition fails or equality is undecided; `error` when
Bartiq (or sympy/pydantic below it) raises. Exceptions are never caught by the MR code; the generated input is
attached to the exception so that the runner can log it.

---

## L1 — resource composition

### BTQ-L1-01 Adding a child adds its additive resources to the parent — NECESSARY
- **Source input**: random routine `R` whose root is not a repetition.
- **Transformation**: insert a new port-less leaf `E` (1–2 parameters, 1–2 additive resources) at a random
  position among the root's children; link each parameter of `E` to a root parameter `σ(p)`.
- **Output relation**: for every additive resource `X` of `E` that the root does not declare explicitly,
  `root'.X = root.X + E.X[p := σ(p)]` (or `E.X[...]` if `root` has no `X`), where `E.X` comes from compiling `E`
  alone and the substitution is done simultaneously by the test. All other root resources, types and port sizes
  are unchanged.
- **Preconditions**: root has no `repetition`.
- **Basis**: docs "Compilation" step 2.5 ("defining it as a sum (or product) of the resource over all children
  that define it") and 2.7; `_compile.py:381-427` (`_generate_arithmetic_resources` and its docstring);
  linked parameters `_compile.py:175-185`.
- **Tolerance**: §0.3.

### BTQ-L1-02 Adding a child multiplies its multiplicative resources into the parent — NECESSARY
Same as L1-01 with a multiplicative resource: `root'.X = root.X · E.X[p := σ(p)]`.
**Basis**: docs step 2.5; `_compile.py:418-426`.

### BTQ-L1-03 Constant repetition equals `count·multiplier` explicit copies — NECESSARY
- **Source input**: root with `repetition = {count: k, sequence: constant(m)}` over a random body `B`
  (k ∈ 0..4, m ∈ 1..3; with probability 0.5 the count is a symbolic root parameter that is then evaluated at k).
- **Transformation**: root without repetition whose children are `k·m` renamed copies of `B` with the same links.
- **Output relation**: every additive and multiplicative root resource is equal (a resource absent from an
  empty unrolling counts as 0 / 1).
- **Preconditions**: no ports, no unlinked parameters (copies would each get their own promoted parameter).
- **Basis**: `repetitions.py:37-49` (docstring "we repeat an element `multiplier` times in each iteration";
  `get_sum = count*multiplier*expr`, `get_prod = expr**(count*multiplier)`); `qref/schema_v1.py:170-177`;
  roll-up rule of L1-01/02.

### BTQ-L1-04 Arithmetic / geometric / custom repetition (additive) equals explicit copies — NECESSARY
- As L1-03 with the number of copies taken from the sequence docstrings: arithmetic "start from `initial_term`
  repetitions … in each iteration we increase it by `difference`" → Σᵢ(a+i·d); geometric "start from 1 repetition
  … multiply it by `ratio`" → Σᵢ rⁱ; custom → Σᵢ term(i), i = 0..count−1 (`repetitions.py:164`).
  Parameters: a, d ∈ 0..3, r ∈ 1..3, terms `it+1`, `2*it+1`, `it**2+1`, `3`.
- **Output relation**: every *additive* root resource is equal.
- **Preconditions**: body has no multiplicative resource; no ports; no unlinked parameters.
- **Basis**: `repetitions.py:60-71, 92-102, 151-164`; `qref/schema_v1.py:180-227`.
- **Tolerance**: §0.3 (Bartiq's arithmetic formula yields floats).

### BTQ-L1-05 Non-constant repetition (multiplicative) equals explicit copies — OBSERVATION
- As L1-04 but for *multiplicative* resources (a, d ≥ 1, r ≥ 2 to avoid poles of the Γ-based formula).
- **Why only an observation**: no documentation says what a multiplicative resource means under a non-constant
  sequence. The source uses Π(termᵢ·expr) for arithmetic and custom sequences (`repetitions.py:73-80, 166-167`),
  a third formula for geometric (`:104-105`), and exprᵏᵐ for constant sequences (`:48-49`); only the last one
  agrees with unrolling.

### BTQ-L1-06 Renaming children does not change the root's resources — NECESSARY
- **Transformation**: regenerate the same routine with every child name replaced through a random bijection
  (fresh names, different alphabetical order).
- **Output relation**: root resources, types and port sizes are equal after renaming the path components of
  promoted parameters (`old.N` → `new.N`) in the source result.
- **Basis**: child names only serve as identifiers in connections, links and `child.resource` references
  (`_compile.py:302-306, 412, 422`); result is "in terms of global input parameters" (`_compile.py:123-126`).

### BTQ-L1-07 Permuting children and other list orders does not change resources — NECESSARY
- **Transformation**: at every routine shuffle `children`, `linked_params` (and their targets), `resources`,
  `connections`, `ports`, `input_params`.
- **Output relation**: whole-tree snapshots are equal.
- **Basis**: roll-up iterates over sets and uses commutative sum/product (`_compile.py:398-426`); children are
  visited in an order derived from the connection topology (`_routine.py:123-142`); QREF sorts ports, resources,
  connections and links itself (`qref/schema_v1.py`, `_name_sorter`/`_source_sorter`).
- Highwater is order-sensitive by design and is treated separately (L1-12).

### BTQ-L1-08 Alpha-renaming routine-local names does not change the result — NECESSARY
- **Transformation**: regenerate the routine with all parameter names of non-root routines, local-variable names
  and port-size symbols replaced by fresh ones (`N,n,d,b,t → q0..q4`, `s → sz`, `w → wd`, `v0 → lv`).
- **Output relation**: root snapshot equal after renaming the last path component of promoted parameters.
- **Basis**: `_compile.py:123-126` — the names being renamed are "routine-local variables"; the result only
  mentions global input parameters.

### BTQ-L1-09 Renaming root parameters is equivariant — NECESSARY
- **Transformation**: regenerate with root parameter names replaced by fresh ones (`→ X0..X4`, `Win → Xin`).
- **Output relation**: follow-up root snapshot = source root snapshot with the same renaming applied.
- **Basis**: root parameters are the free symbols of the result (`_compile.py:326-332`).

### BTQ-L1-10 Flattening one level of hierarchy does not change the root's resources — NECESSARY
- **Source input**: root with children `top₁..topₖ` and one composite `mid` (no own resources, no local
  variables, no repetition) with children `g₁..gₘ` (arbitrary subtrees).
- **Transformation**: replace `mid` by its children (renamed `mid_gᵢ`), compose the parameter links
  (`root.S → mid.P → g.p` becomes `root.S → mid_g.p`), and splice the port chain.
- **Output relation**: root resources, types and port sizes equal.
- **Preconditions**: every parameter linked.
- **Basis**: roll-up is a sum/product at each level, hence associative (docs steps 2.5/2.7; `_compile.py:381-427`);
  sizes propagate along connections (`_compile.py:200-206, 287-300`).

### BTQ-L1-11 A deep parameter link equals a chain of direct links — NECESSARY
- **Transformation**: every link target with more than one level (`c.g.p`) is replaced by a fresh parameter
  `dlⱼ` of `c`, a direct link to `c.dlⱼ`, and a link `dlⱼ → g.p` inside `c` (recursively).
- **Output relation**: whole-tree snapshots equal.
- **Preconditions**: the source has at least one deep link (otherwise `skip`).
- **Basis**: `compilation/preprocessing.py:180-217`, docstring "Turns parameter links of level deeper than one
  into sequence of direct links"; docs preprocessing stage 1.

### BTQ-L1-12 Qubit highwater: order-invariant for chains and bounded below — NECESSARY
- **Source input**: routine with ports (single chain), no repetition, leaves may declare `local_ancillae`
  (type `qubits`); compiled with `derived_resources=[qubit_highwater ← calculate_highwater]`.
- **Relation (a)**: shuffling every `children` list leaves `qubit_highwater` of every routine unchanged.
- **Relation (b)**: at 3 random points, every routine's highwater ≥ each child's highwater and ≥ each of its own
  port sizes.
- **Basis**: `compilation/derived_resources.py:29-71` — children are visited via `sorted_children()`, i.e. in
  topological order when the list order disagrees with the connections (`_routine.py:123-142`; for a chain that
  order is unique), and the value is `max` over watermarks that contain the inflow, the outflow and, for a chain,
  each child's highwater, plus non-negative ancillae. Docstring: "number of qubits needed … where it's widest".

---

## L3 — symbolic layer

### BTQ-L3-01 Compile-then-evaluate equals substitute-then-compile — NECESSARY
- **Transformation**: choose assignments θ for a subset of the compiled routine's parameters: integers in 1..20,
  or (30 %) integer-valued expressions in fresh symbols `Z0, Z1`. Follow-up routine `R_θ`: each assigned root
  parameter becomes a root local variable with that value; each assigned *promoted* parameter `a.b.p` is bound
  through a fresh root local variable linked to `a.b.p`.
- **Output relation**: `evaluate(compile(R), θ)` and `compile(R_θ)` have equal whole-tree snapshots.
- **Basis**: `_evaluate.py:67-79` ("Substitutes variables into compiled routine"); local variables are
  substituted during compilation (docs step 2.2; `_compile.py:159-172, 270-278`); links accept local variables as
  sources (`_compile.py:175-185`). Compilation is repeated substitution of parent values into children, which
  commutes with binding a parameter to a value that contains no other parameter of the routine.

### BTQ-L3-02 Staged evaluation equals one-shot evaluation — NECESSARY
- **Transformation**: integer point θ over all parameters, split at random into θ₁ ∪ θ₂.
- **Output relation**: `evaluate(C, θ)`, `evaluate(evaluate(C, θ₁), θ₂)` and `evaluate(evaluate(C, θ₂), θ₁)`
  have equal whole-tree snapshots.
- **Preconditions**: at least two parameters.
- **Basis**: `_evaluate.py:67-79` (assignments for "a subset of input params"); numeric substitutions for
  distinct symbols commute.

### BTQ-L3-03 The evaluated tree is pointwise consistent with the roll-up rules — NECESSARY
- **Check**: compile, evaluate at a random integer point (1..12), then at *every* routine and for every
  additive/multiplicative resource `X` it does not declare itself: value = Σ / Π of the children's evaluated `X`;
  for a repetition: additive `X` = child·Σᵢ termᵢ (per sequence type, closed form uses its `sum`), multiplicative
  `X` under a constant sequence = child^(count·multiplier). Additionally the root's *symbolic* expression,
  evaluated independently with sympy at the same point, equals the value returned by `evaluate`.
- The children's values are Bartiq's own outputs; the check only applies the composition rule.
- **Basis**: docs steps 2.5–2.7; `_compile.py:209-249, 381-427`; `_evaluate.py:91-119`.

### BTQ-L3-04 Recompiling a compiled routine changes nothing at the root — OBSERVATION
- **Transformation**: `compile_routine(compile_routine(R).to_qref())`.
- **Output relation**: root resources and port sizes equal.
- **Preconditions**: no repetition anywhere (a compiled repetition carries resources and is then rejected by
  `verify_uncompiled_repetitions`, `verification.py:71-79`; pinned by `test_fact_o4_…`).
- **Why only an observation**: nothing documents that compiled output is valid compiler input. Children's
  parameter lists do change on recompilation (their global symbols are promoted again as `child.M`).

### BTQ-L3-05 Compilation is deterministic — NECESSARY
- **Check**: two compilations in the same process give equal whole-tree snapshots; in 10 % of the cases a third
  compilation runs in a fresh interpreter with a random `PYTHONHASHSEED` (results exchanged as `sympy.srepr`).
  Textual identity is recorded in the detail but only a difference in *value* is a violation.
- **Basis**: `compile_routine` is documented as a function of its arguments (`_compile.py:114-138`); no
  randomness or state is documented. The roll-up iterates over Python sets (`_compile.py:398-426`), hence the
  cross-process variant.

### BTQ-L3-06 All accepted input forms compile identically — NECESSARY
- **Forms**: dict, `SchemaV1`, `RoutineV1`, JSON round trip of the schema, `Routine.from_qref(...)`,
  `Routine.from_qref(...).to_qref(...)`.
- **Output relation**: whole-tree snapshots equal to the dict form.
- **Basis**: `_compile.py:114-122` (accepted types), `qref/functools.py` `ensure_routine` docstring,
  `_routine.py:155-181`.

### BTQ-L3-07 A compiled routine survives a QREF export/import round trip — NECESSARY
- **Transformation**: `CompiledRoutine.from_qref(result.to_qref())`, directly and through JSON text.
- **Output relation**: whole-tree snapshots equal; evaluating both at a random point gives equal snapshots.
- **Input variation**: with probability 0.15 a repetition uses a symbolic sequence parameter (constant multiplier
  or arithmetic initial term) or a closed-form sequence without `prod`.
- **Basis**: `_compile.py:109-111` ("Converts `routine` to QREF"), `_routine.py:192-201` ("Load CompiledRoutine
  from a QREF definition"), `_routine.py:268-279`; QREF is the documented exchange format.

### BTQ-L3-08 Result-neutral options do not change the result — NECESSARY
Each variant must give the same whole-tree snapshot as the default call:
| variant | basis |
|---|---|
| `skip_verification=True` (input is valid) | flag only guards the checks, `_compile.py:139-148` |
| `preprocessing_stages=(propagate_child_resources, *DEFAULT)` | deprecation text "this is now handled directly in the compilation", `preprocessing.py:43-46` |
| `evaluate(C, {})` | no assignment → nothing substituted, `_evaluate.py:80-88` |
| `postprocessing_stages=[aggregate_resources({})]` | empty dictionary aggregates nothing, `transform.py:104-144` |
| `derived_resources=[constant extra resource]` (other resources compared) | derived resources are added after the routine's own, `_compile.py:346, 353-378` |

### BTQ-L3-09 Resource aggregation is linear and composes — NECESSARY
- **Setup**: additive resources `A`, `B`; dictionary `{A: {B: c₁}, B: {base_gate: c₂}}`, c₁ an integer or
  `c·Q` with a new symbol `Q`.
- **Output relations** (every routine of the tree): (i) `base_gate = c₁c₂·A + c₂·B`, `A` and `B` removed, all
  other resources and ports unchanged; (ii) aggregating in two steps (`{A:{B:c₁}}` then `{B:{base_gate:c₂}}`)
  gives the same; (iii) passing `aggregate_resources(dict)` as postprocessing stage gives the same.
- **Preconditions**: no multiplicative/other resources generated.
- **Basis**: `transform.py:73-101` (docstring and example), `:147-192` (nested expansion),
  `compilation/postprocessing.py:26-45` ("just a wrapper").

### BTQ-L3-10 Connected ports have equal compiled sizes — NECESSARY
- **Check**: in the compiled tree, for every connection of every routine, size(source port) = size(target port).
- **Preconditions**: routine generated with ports.
- **Basis**: docs steps 2.3, 2.4, 2.8; `_compile.py:200-206, 287-300, 321-324`.

### BTQ-L3-11 Integer-valued resources evaluate to exact integers — OBSERVATION
- **Check**: routine whose resources are integer-valued expressions; evaluate at integers up to 10⁷; compare
  with exact integer substitution done by sympy.
- **Why only an observation**: Bartiq documents no precision guarantee; the source rounds through 15-digit floats
  (`symbolics/sympy_backend.py:38, 116-132`).

### BTQ-L3-12 Expression-valued assignments in `evaluate` are applied simultaneously — OBSERVATION
- **Check**: `evaluate(C, {p: q, q: p})` or `evaluate(C, {p: "q+1", q: 5})` (either key order) against a
  simultaneous substitution done by the test.
- **Why only an observation**: the docstring calls `assignments` a mapping "into concrete values, or other
  expressions" without stating whether later assignments apply to earlier results.

---

## Relations considered and not implemented

- Through ports, multiple ports per routine, fan-out, and `constraints`: not generated (time); L3-10 therefore
  covers only single chains.
- `functions_map` of `evaluate`, non-sympy backends, the LaTeX/Jupyter integrations and `bartiq.analysis`
  rewriters: out of scope.
- "Transitive resources" / `CompilationFlags` mentioned on the docs page do not exist in 0.12.1.
- Highwater under repetition: `calculate_highwater` relies on a resource that `_process_repeated_resources`
  drops for constant sequences (`_compile.py:230-234`); no documented expectation to test against.

## Fault-injection evidence (checker sensitivity)

`tests/test_bartiq_rel.py::test_fault_is_detected` monkeypatches one artificial fault into Bartiq and requires
each NECESSARY MR to report at least 3 more violations on 30 cases than on the unmodified tool.

| MR | injected fault |
|---|---|
| L1-01, L1-02, L1-07, L1-10, L3-03 | roll-up forgets the first child |
| L1-06 | roll-up forgets the alphabetically first child |
| L1-03, L3-03 | constant repetition counts one iteration too many |
| L1-04 | non-constant `get_sum` adds one extra body |
| L1-08 | substitution ignores the symbol named `N` |
| L1-09 | links whose source is named `M` pass value+1 |
| L1-11 | parameters created for deep links pass value+1 |
| L1-12 | highwater adds the first-listed child's highwater |
| L3-01, L3-02, L3-08 | `evaluate` returns every resource +1 |
| L3-01, L3-03 | `evaluate` substitutes value+1 for one parameter |
| L3-05 | roll-up adds a call counter |
| L3-06 | dict input has one resource overwritten |
| L3-07 | expression serialiser appends `+ 1` |
| L3-08 | `skip_verification=True` changes one resource |
| L3-09 | nested aggregation dictionary is not expanded |
| L3-10 | sizes passed along connections are +1 |

---

## Pilot findings

Command (2026-12-15, Bartiq 0.12.1, qref 0.11.0):

```
python -m metare.run --tools bartiq --n 200 --seed 0 --out <scratch>/btq_pilot.jsonl
```

4800 cases; 603 s summed case time (max 6.4 s for one case, 24 cases above 1 s; 7.5 min wall-clock when run
alone, 10 min when the unit tests ran concurrently). The numbers below were obtained twice with identical verdict
counts (before and after the last checker fixes listed at the end of this section).

| MR | kind | pass | violation | skip | error |
|---|---|---|---|---|---|
| BTQ-L1-01 | necessary | 197 | 0 | 0 | 3 |
| BTQ-L1-02 | necessary | 197 | 1 | 0 | 2 |
| BTQ-L1-03 | necessary | 200 | 0 | 0 | 0 |
| BTQ-L1-04 | necessary | 176 | 0 | 0 | 24 |
| BTQ-L1-05 | observation | 30 | 151 | 0 | 19 |
| BTQ-L1-06 | necessary | 197 | 0 | 0 | 3 |
| BTQ-L1-07 | necessary | 194 | 0 | 0 | 6 |
| BTQ-L1-08 | necessary | 195 | 2 | 0 | 3 |
| BTQ-L1-09 | necessary | 194 | 2 | 0 | 4 |
| BTQ-L1-10 | necessary | 197 | 0 | 0 | 3 |
| BTQ-L1-11 | necessary | 149 | 4 | 42 | 5 |
| BTQ-L1-12 | necessary | 200 | 0 | 0 | 0 |
| BTQ-L3-01 | necessary | 196 | 0 | 0 | 4 |
| BTQ-L3-02 | necessary | 178 | 0 | 16 | 6 |
| BTQ-L3-03 | necessary | 196 | 0 | 0 | 4 |
| BTQ-L3-04 | observation | 200 | 0 | 0 | 0 |
| BTQ-L3-05 | necessary | 196 | 0 | 0 | 4 |
| BTQ-L3-06 | necessary | 195 | 0 | 0 | 5 |
| BTQ-L3-07 | necessary | 179 | 0 | 0 | 21 |
| BTQ-L3-08 | necessary | 197 | 0 | 0 | 3 |
| BTQ-L3-09 | necessary | 194 | 0 | 0 | 6 |
| BTQ-L3-10 | necessary | 198 | 0 | 0 | 2 |
| BTQ-L3-11 | observation | 177 | 23 | 0 | 0 |
| BTQ-L3-12 | observation | 131 | 45 | 22 | 2 |
| total | | 4363 | 228 | 80 | 129 |

Skips: L1-11 "no deep link generated" (42); L3-02 and L3-12 "fewer than two parameters" (16, 22). No case was
skipped because equality was undecided. All 129 errors carry their input. L3-05: 16 cross-process cases ran
(15 pass, 1 hit E1 before reaching the subprocess); every passing case was also textually identical.

Every violation and error falls into one of the classes below. The statements are facts from the pilot and from
reading the source; the category is a first assessment and **not** a verdict that something is a bug. All minimal
inputs are pinned as `test_fact_*` in `tests/test_bartiq_rel.py`.

### V1 — result depends on how parameters are named (9 violations of NECESSARY relations)

Cases (seed 0): L1-02 #1; L1-08 #177, #186; L1-09 #56, #153; L1-11 #4, #56, #100, #180. Eight of the nine have
`shared_names = true` (the root reuses parameter letters that inner routines also use); #100 does not. In the
earlier 30-case smoke run with seed 1 the same class also surfaced through L3-01 (two cases).

**V1a — sequential substitution.**
- Minimal input: root with parameters `N, M`; one child `a` with parameters `N, M` and additive `T = N + 2*M`;
  links `M → a.N`, `N → a.M`.
- Expected (docs step 2.2/2.7; each child parameter takes the value of its linked source): `T = M + 2*N`.
- Actual: `T = 3*N`. With the child's parameters named `p, q` instead: `M + 2*N`.
- Source: `symbolics/sympy_backend.py:189-191` — `expr.subs(restricted_replacements)` with a *list*, which sympy
  applies one pair after another; the value inserted for the first parameter is rewritten by the second pair.
  All parameter passing in `_compile` and `evaluate` goes through this function.

**V1b — a repetition substitutes into its child's already compiled value.**
- Minimal input: root(`N, K`) → `rep`(`N, M`; repetition count 2, constant multiplier 1) → `a`(`x`; `T = x`);
  links root `K → rep.N`, `N → rep.M`; rep `M → a.x`.
- Expected: `a.x = rep.M = N`, so `T = 2*N`. Without the `repetition` field Bartiq returns `T = N`.
- Actual with repetition: `T = 2*K`.
- Source: `_compile.py:225-229` puts the child's compiled value (already in global symbols) into the parent's
  resource; `_compile.py:319` then substitutes the parent's local parameter map into it, so the global `N` is
  taken for the routine-local `N` (bound to `K`). Non-repeated parents refer to `child.resource` symbols instead
  (`_compile.py:302-310`) and are not affected.

**V1c — V1b triggered by names Bartiq generates itself** (case L1-11 #100, no shared letters).
- Minimal input: root(`R`) → `p`(`b`, unlinked; repetition 2×) → `p`(`b`) → `r`(`t`; `T = t`); links root
  `R → p.p.b`, outer `b → p.r.t`.
- Expected: `r.t` = outer `b`, which is unlinked and therefore promoted to the root as parameter `p.b`:
  `T = 2*p.b`. Without repetition Bartiq returns `p.b`.
- Actual with repetition: `T = 2*R`.
- Source: `preprocessing.py:180-217` names the parameter it creates in outer `p` for the deep link `p.b`
  (`further_path.param`); `preprocessing.py:82-108` names the promoted root parameter `p.b` (`child.param`).
  The two coincide when a routine and its child have the same name, and V1b then confuses them.

**Confirmation of the root cause.** With two in-memory patches (site-packages untouched) — `simultaneous=True`
in `substitute`, and repetition resources expressed through `child.resource` symbols — all nine cases pass
(six need only the first patch, three only the second) and all 45 violations of L3-12 pass
(`test_fact_v1_root_cause_confirmed_by_hygienic_substitution`).

**Category: suspected defect (V1a, V1b, V1c).** Reasons: the output changes under renaming of bound names, which
is at odds with the compile docstring; the affected inputs pass Bartiq's verification; the pages read state no
rule against reusing a parameter name at different levels. Counter-consideration: a maintainer may regard unique
names as an implicit convention. Frequency in the pilot: 9 violations in the 800 cases of the four relations
that reported it; the generator reuses names across levels in 25 % of the cases.

### E1 — `TypeError: cannot determine truth value of Relational` (95 errors, spread over 20 relations)

- Minimal input: repetition with symbolic count `k`, custom sequence `term_expression = "it**2 + 1"`, child with
  additive `T = N`. Also: multiplicative `T = 5` under custom sequence `it + 1` with symbolic count.
  Terms `3`, `it + 1`, `2*it + 1` with an additive symbolic child compile; literal counts compile.
- Expected: a symbolic `Sum(...)`/`Product(...)` as for the linear terms. Actual: exception at compile time.
- Source: `symbolics/sympy_backend.py:116-125` — after every substitution `_value_of` calls
  `sympy.N(expr).round(...)` and treats only the message "Cannot round symbolic expression" as "not numeric";
  `sympy.N` of a `Sum`/`Product` with symbolic limits raises a different `TypeError` (from
  `Sum.euler_maclaurin` / `evalf_prod`), which is re-raised.
- Category: **suspected defect** (crash on input accepted by the schema and by verification); the exception
  originates in sympy's numeric summation, so part of the cause is upstream.
- The same exception is why 3–6 cases of most tree-based relations end as `error`: the general generator emits
  such sequences in roughly 2 % of the trees.

### E2 — geometric sequence with `ratio = 1` (17 errors, all in L1-04)

- Minimal input: repetition count 3, `{"type": "geometric", "ratio": 1}`, child `T = N`.
- Expected by the docstring ("start from 1 repetition … multiply it by `ratio`"): 3 repetitions, `T = 3*N`.
- Actual: `TypeError: Cannot convert nan to int` (symbolic child value) or `ZeroDivisionError` (numeric child
  value, e.g. `T = 5`).
- Source: `repetitions.py:102`, `expr * (1 - ratio**count) / (1 - ratio)`.
- Category: **undetermined** — the closed formula is undefined at ratio 1 and a constant sequence expresses the
  same thing, but the schema accepts the value and the error message does not name the cause. Related fact:
  an arithmetic sequence with `difference = 0` and a multiplicative resource raises `ZeroDivisionError`
  (`repetitions.py:75-80`).

### E3 — compiled routine with a symbolic sequence parameter cannot be exported (16 errors, L3-07)

- Minimal input: repetition `{"count": "k", "sequence": {"type": "constant", "multiplier": "m"}}`; compiles to
  `T = N*k*m` and evaluates correctly. Same for arithmetic `initial_term: "m"`.
- Actual: `CompilationResult.to_qref()` raises `pydantic.ValidationError` (a sympy `Symbol` where int/float/str
  is required).
- Source: `repetitions.py:276` and `:281` pass the expression objects unchanged, whereas the geometric case
  (`:286`) converts with `backend.as_native`.
- Category: **suspected defect**.

### E4 — closed-form sequence without `prod` does not round-trip (1 error, L3-07)

- Minimal input: `{"type": "closed_form", "sum": "nt**2", "num_terms_symbol": "nt"}` (schema default
  `prod = None`).
- Actual: `to_qref()` writes `prod: "None"`; `CompiledRoutine.from_qref` on that output raises `TypeError`.
- Source: `repetitions.py:290-296` (`backend.serialize(sequence.prod)` on `None`).
- Category: **suspected defect**.

### O1 — multiplicative resources under non-constant sequences (L1-05, observation: 151 violations of 181)

- Facts (child value 10, count 3): constant ×2 → 10⁶ = 10^(3·2); arithmetic (2, +3) → 80 000 = (2·5·8)·10³;
  geometric ratio 2 → 2560 = 10·(3+1)·2⁶; custom `it+1` → 6000 = 3!·10³. Unrolling into explicit copies gives
  10⁶, 10¹⁵, 10⁷ and 10⁶ respectively. The 30 passes are counts 0 and 1.
- Source: `repetitions.py:48-49, 73-80, 104-105, 166-167`.
- Category: **undetermined** — no document defines the intended meaning; the formulas for the four sequence
  types follow three different conventions, and the geometric one equals neither Π(rⁱ·x) (= 8000 here) nor
  x^Σrⁱ.

### O2 — integer results above ~10¹⁵ are not exact (L3-11, observation: 23 violations of 200)

- Minimal input: leaf `T = N**12 + 1`, `evaluate(..., {"N": 37})` → `6582952005840029696` (a Python `int`);
  exact value `6582952005840035282`. Smallest affected value in the pilot had 16 digits; none below.
- Source: `symbolics/sympy_backend.py:38, 116-132` (`N(expr)` at default 15 digits, then conversion to `int`).
- Category: **model approximation / precision limit**, not documented; the result type `int` does not show it.

### O3 — `evaluate` applies expression-valued assignments one after another (L3-12, observation: 45 of 176)

- Minimal input: compiled `T = N + 2*M`. `{"N": "M", "M": "N"}` → `3*N`; `{"N": "M + 1", "M": 5}` → `16`;
  `{"M": 5, "N": "M + 1"}` → `M + 11`. 33 of 85 swap cases and 12 of 91 chain cases violated simultaneity.
- Source: same line as V1a. Category: **undetermined** for `evaluate` (the docstring does not specify the
  semantics; the result depends on dictionary order).

### O4 — smaller facts noted on the way (no violation counted)

- Recompiling compiled output is rejected when it contains a repetition ("Routine with repetition should not
  contain any resources", `verification.py:71-79`); without repetitions L3-04 passed 200/200.
- `to_qref()` serialises powers as `^` (`symbolics/sympy_serializer.py:42-47`); reading that output back emits
  Bartiq's own `DeprecationWarning` for `^` (`symbolics/ast_parser.py:148`).
- A child input port with a constant size (3) connected to a parent port of symbolic size (`M`) compiles without
  message (constraint handling: `_common.py:79-97`); not investigated further.

### Problems in our own relations found and fixed during the pilot

Recorded because they are threats to validity of this test suite:

1. L3-03's repetition branch compared a sympy `Float` with an `int` (`Float(2.0) != 2` in current sympy) and
   therefore never checked anything; found because the fault-injection test for a miscounted constant repetition
   reported 0 detections. Fixed; `test_expected_rollup_covers_repetitions` pins it.
2. L3-08 first used an `other`-typed derived resource, which Bartiq legitimately rejects under repetitions
   (18 spurious errors in a 30-case run). Now `additive`.
3. `expr_equal` accepted two structurally identical non-finite values (`zoo == zoo`) as equal. Non-finite
   values are now "undecided".
4. L3-04 originally ran on trees with repetitions and reported Bartiq's verification error as `error`; the
   precondition "no repetition" was added and the fact moved to O4.
5. `error` verdicts first had empty inputs; exceptions now carry the generated routine.
