# The MetaRE framework for metamorphic testing of resource estimators

Version of 2026-12-18. Pattern assignment of every relation:
`results/framework/patterns.json`.

Note on origin: the pattern catalogue below was abstracted from the relations
written for QRE v3, Qualtran and Bartiq. The PennyLane relations were written from a list of relation
families close to these patterns. The only evidence of generality that does not depend on hindsight is the
held-out instantiation of experiment E7 and the gap analysis of round 2 (Sect. 5), both reported separately.

---

## 1. Estimator model

An estimator is a function

    E : (P, H, C)  ->  R

- P, the **program**: a circuit, a trace, a hierarchy of subroutines (bloqs, routines, resource operators),
  possibly with symbolic size parameters.
- H, the **hardware and error-correction model**: physical error rates, gate and measurement times, code
  family and its parameters, available magic-state factories.
- C, the **estimation configuration**: error budget and its split, search mode, gate set to count in,
  precision of rotation synthesis, pre-allocated wires, options.
- R, the **result**: logical counts (a vector over gate classes plus qubit numbers), physical resources
  (qubits, runtime, achieved error), a set of such points (a frontier), or symbolic expressions of these.

E is a composition of three stages:

    kappa (counting):   P, C            -> logical counts L      (layer L1)
    mu    (mapping):    L, H, C         -> physical result       (layer L2)
    iota  (interface):  representations of P, H, C and R: front ends, presets, serialisation,
                        symbolic evaluation, API forms           (layer L3)

The four tools instantiate different subsets: PennyLane implements kappa and iota only; Bartiq mainly kappa
(symbolically) and iota; Qualtran and QRE v3 all three stages.

**Orders on results.** Logical count vectors are compared componentwise. Physical points (q, t, e) — qubits,
runtime, error — are compared by weak Pareto dominance: p ⪯ p' iff q ≤ q', t ≤ t', e ≤ e'. A frontier F is
*not worse* than F' (F ⊑ F') iff every point of F' is weakly dominated by some point of F.

## 2. Relation patterns

A pattern fixes a family of input transformations, an output relation, and a **sufficient condition**
under which every instance is necessary. A relation instantiated from a pattern is classified *necessary*
only if the condition can be established for the tool from documentation, a cited model or source code;
otherwise it is an *observation*, which is run and reported but never used as evidence of a defect.

| Family | Pattern | Transformation | Output relation | Sufficient condition | Typical breakers |
|---|---|---|---|---|---|
| program (kappa) | COMPOSE | series / parallel / k-fold repetition; adding a child | additive (or multiplicative, or ×k); qubits between max and sum | Lemma 1 | depth, qubit reuse across parts |
| | REWRITE | relabel, reorder, rename; insert or replace gates the metric does not distinguish; identities of symbolic operators | unchanged | metric is a function of the gate-class multiset or of a preserved semantics | order-dependent metrics |
| | GROW | append gates; add an idle qubit; enlarge a size; replace by a more expensive gate | not decreasing | metric monotone in the multiset; for optimised physical outputs only with Lemma 2 | discrete re-optimisation |
| | REFINE | replace an operation by its documented decomposition | equal modulo the expansion rule | documented cost-of-decomposition rule | deliberately cheaper annotations |
| model (mu) | ENLARGE | relax budget; offer more options; heuristic → exhaustive | result not worse (⊑) | Lemma 2 | heuristic search |
| | PERTURB | worsen a physical parameter; raise distance; tighten a precision | moves in the documented direction | Lemma 3 | heuristic re-selection, rounding |
| | SCALE | multiply time parameters, prefactors, thresholds | outputs scale by the constant, others unchanged | Lemma 4 | rounding, integer cycles |
| | FORMULA | none / a parameter value with a known result | equals the documented closed form | formula stated in documentation or cited model | undocumented corrections |
| interface (iota) | PATH | same input through another documented path | equal | documented equivalence | undocumented differences |
| | ROUNDTRIP | serialise and deserialise | equal | format documented to be complete | lossy formats |
| | VALID | none / repetition | property of one output (determinism, non-negative integers, totals) | definition of the quantity | — |

### Lemmas (sufficient conditions)

**Lemma 1 (composition).** If the documented cost of a composite program is defined as
cost(P ; Q) = cost(P) ⊕ cost(Q) for an aggregation ⊕ (sum for counts, max for peak width, product for
multiplicative resources), then every COMPOSE instance with that ⊕ is necessary. *Proof:* by definition.
*Consequence:* metrics computed by scheduling (logical depth) or by allocation across boundaries (wires)
satisfy only bounds (max ≤ cost ≤ sum), which are necessary only if the tool documents that no
cross-boundary optimisation lowers the cost below the maximum.

**Lemma 2 (feasible-set enlargement).** Suppose E returns the exact Pareto set of objective vectors
f(c) over a feasible set F(x) of configurations. If a transformation x → x' gives F(x) ⊆ F(x') and leaves f
unchanged, then E(x') ⊑ E(x). *Proof:* every point f(c) of E(x) has c ∈ F(x'), so it is weakly dominated
by some point of the exact Pareto set E(x'). *Consequence:* if E uses a heuristic search, the premise
fails and the instance is an observation (QRE3-L2-03 vs QRE3-L2-02); the same lemma justifies that a
heuristic result is dominated by the exhaustive one (soundness, QRE3-L2-04) but not that they are equal
(completeness, QRE3-L2-05, observation).

**Lemma 3 (parameter monotonicity).** Suppose E returns the exact Pareto set over F(θ), and a parameter
change θ → θ' satisfies F(θ') ⊆ F(θ) and f_θ'(c) ⪰ f_θ(c) for every c. Then E(θ) ⊑ E(θ'). *Proof:* each
point f_θ'(c) of E(θ') dominates f_θ(c), and c ∈ F(θ), so f_θ(c) is weakly dominated by E(θ).
*Consequence:* worsening a physical error rate satisfies both premises only when the set of choices is not
re-selected by a heuristic and every per-configuration output is monotone in θ; for programs with magic
states QRE v3's factory selection breaks this (QRE3-L2-08 observation; QRE3-L2-07 necessary for
magic-state-free programs).

**Lemma 4 (scaling).** If an output y = g(θ) is positively homogeneous of degree 1 in a parameter
vector θ (g(kθ) = k g(θ)) and no rounding or integer conversion is applied between θ and y, then scaling θ
by k scales y by k. *Consequence:* any ceiling or floor between them breaks the relation unless k and the
rounded quantity are integers; QRE3-L2-06 was demoted after the campaign because a factory duration is
rounded (relation error, reported).

## 3. Instantiation procedure

For each tool and each pattern:

1. **Locate** the stage(s) the pattern acts on (kappa, mu, iota) and the tool's API for it. If the tool has
   no such stage, record "not applicable" with the reason.
2. **Instantiate** the transformation on the tool's inputs (concrete API calls) and the output relation on
   its outputs (which fields; integer or float).
3. **Establish the condition** of the pattern for this tool: quote the documentation sentence, the model
   formula of the cited paper, or the source location. Record the basis (documentation / paper / source /
   mixed).
4. **Write preconditions** on the inputs under which the condition holds (e.g. magic-state-free programs;
   exhaustive search).
5. **Classify** necessary or observation at this point, before any run.
6. **Fix the comparison**: exact for integers; for floats a tolerance stated in advance and justified.
7. **Self-test**: a unit test with a known input, and a fault-injection test that perturbs the tool and
   checks that the relation reports a violation.

Checklist per relation (stored with the relation): id, pattern, transformation, relation, precondition,
basis with quote, class, comparison, self-tests.

## 4. Triage protocol

1. **Reduce** each violating or erroring case to a minimal trigger (automated where possible; scripts
   `experiments/triage_*.py`).
2. **Suspect ourselves first**: check the relation's derivation and our adapter; a cause on our side is a
   *relation error* (reported, not a finding).
3. **Locate** the cause in the tool's source.
4. **Label** with one of six labels: suspected defect, documented behaviour, model limitation,
   documentation inconsistency, environment, undetermined.
5. **Adjudicate** twice independently from one evidence sheet; on disagreement take the more conservative
   label.
6. **Check upstream** (read-only) for existing reports or fixes.
7. **Draft** an issue with a stand-alone reproduction; filing is the authors' decision.

## 5. Coverage and gaps

The matrix pattern × tool (necessary/observation counts) follows from that file.
Every empty cell must be explained: either the pattern does not apply to the tool (no such stage, no such
API) or the tool documents nothing from which the condition follows, or the cell is a gap that round 2
fills with framework-guided relations. Relations added in round 2 carry a flag and are reported separately
from the relations designed before the first campaign.

---

## 6. Refinements after the held-out instantiations of E7 (2026-12-18)

The two held-out instantiations (pyLIQTR, `docs/mr_spec_pyliqtr.md` §5, 12 points; OpenFermion
`resource_estimates`, `docs/mr_spec_openfermion.md`, 8 points) were carried out with the first version (§1–§5 above,
unchanged). The points they raised are answered below. **These revisions were made after the held-out
experiment and have not themselves been validated on a held-out tool**. The held-out
results refer to the first version. Source of each item in brackets
(P = pyLIQTR point, O = OpenFermion point).

**Estimator model.**
- R1 [O1] The program P is whatever describes the computation being costed; for formula-based estimators it
  is a vector of problem descriptors (e.g. Hamiltonian norm λ, number of orbitals). A parameter of P is one
  that changes *what* is computed; a parameter of C or H changes *how* it is costed (precision, error
  budget, hardware). Program patterns may also apply to the mapping stage μ when μ takes a structured input
  (e.g. a list of logical gate counts).
- R2 [P10] A relation's layer is the layer of the outputs it compares, not the stage it transforms.

**Sufficient conditions.**
- R3 [O2] Corollary of Lemmas 2–3 for a scalar objective: if E returns argmin_c g(c) over F, then
  F ⊆ F′ gives min g over F′ ≤ min g over F, and a pointwise larger g gives a larger minimum. Nothing
  follows for the individual components of the minimiser (OFR-L2-06 is correctly an observation).
- R4 [P1] Lemma 5 (monotone closed form): if an output is a documented closed-form expression that is
  monotone in a parameter, PERTURB instances in that parameter are necessary with basis "documentation"
  (or "source" if the expression is only in code).
- R5 [P1, P2] Greedy or heuristic procedures: Lemmas 2–3 do not apply. A relation may still be necessary
  on a direct argument from the source (e.g. "qubit labels are used only as keys"), provided the argument is
  written out in the checklist with every location it relies on; whole-module negative claims must name the
  files read. Such relations carry basis "source" and are flagged *source-argued*.
- R6 [P5] Lemma 1 with documented per-call corrections: include the correction in the relation if it is
  documented; otherwise exclude that component from COMPOSE and test it with FORMULA.
- R7 [O3, P7] Floating point: prefer making a relation exact by a precondition (scaling by powers of two,
  integer-valued inputs) to a tolerance; a tolerance must be fixed before any run and justified by an error
  bound, not by observed differences.

**Basis.**
- R8 [P3] Basis kinds: *documentation* = prose documentation, docstrings and official notebooks;
  *paper* = a model the tool cites; *source* = code and code comments; *mixed* = more than one.
- R9 [O4] When documentation or a cited paper and the code disagree, the relation is built on the
  documented or cited model, and a violation caused by that disagreement is labelled *documentation
  inconsistency* unless the code itself evidently intends the documented behaviour (then *suspected
  defect*).
- R10 [O8] A private function may be one end of a PATH relation only if public documentation states that
  the public API is equivalent to it; otherwise the relation is an observation.

**Procedure.**
- R11 [O6] New checklist item: the input domain and its justification (documented ranges, published
  scenarios), fixed before any run.
- R12 [P4] REFINE: the reference transformation must replicate the tool's own decomposition rule exactly
  (same gate object, same qubits as the tool uses), not a mathematically equivalent decomposition.
- R13 [P6] A relation that uses two patterns is assigned the pattern whose sufficient condition its
  necessity rests on; the other is recorded as secondary.
- R14 [O5, P8] Foreknowledge: any discrepancy noticed while establishing the basis (step 3) is recorded in
  the checklist before classification; violations of such relations are reported separately and are not
  counted as blind detections.
- R15 [P9] Self-test runs on the real tool (step 7) do not change the frozen classification; violations seen
  there are recorded and triaged with the campaign.
- R16 [O7] A relation may be marked *weak* (applicable, but testing little beyond the language runtime, e.g.
  a round trip through `dataclasses.asdict`); weak relations are counted separately in the coverage matrix.
- R17 [P11] The known-input self-test is per relation family (one hand-computed case per transformation
  family); fault injection remains per necessary relation.
- R18 [P12] The relation type (metamorphic, differential, invariant, conformance) is defined as: metamorphic
  = source and follow-up differ by a transformation of the input; differential = the same input through two
  implementations or paths; invariant = a property of one output; conformance = an output against a
  documented formula.
