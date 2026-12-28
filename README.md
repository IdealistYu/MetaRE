# MetaRE: Metamorphic Testing of Quantum Resource Estimators

MetaRE checks quantum resource estimators with metamorphic relations: it changes an input in a way whose effect
on the estimate is known from the tool's documentation, its cited model or its source, runs the tool on both inputs,
and compares the two answers. No reference value for the "true" cost is needed.

Relations are provided for six estimators: PennyLane (`pennylane.estimator`), Microsoft QRE v3 (`qdk.qre`), Qualtran,
Bartiq, OpenFermion (`resource_estimates`) and pyLIQTR.

This repository contains the framework and the relations. The experiment drivers and the raw results are in a
separate replication package.

## Contents

| Path | Content |
|---|---|
| `metare/core.py` | relation registry, verdicts, deterministic case generation |
| `metare/run.py` | resumable runner, one process and one JSON record per test case |
| `metare/circ.py`, `metare/qre3.py` | tool-neutral circuit specification and the QRE v3 adapter |
| `metare/relations/` | the relations, one module per tool, plus `qre3_frontends.py` for the front ends of QRE v3 |
| `metare/mutation.py`, `metare/probes.py` | mutation engine (mutants are loaded through an import hook; installed packages are never modified) and probes |
| `tests/` | unit tests of the framework, including fault-injection tests of the relations |
| `docs/` | the relation patterns (`framework.md`), the specification of every relation with its derivation (`mr_spec*.md`) and the catalogue exported from the code (`mr_catalog.md`) |
| `envs/` | exact exports of the conda environments |

## Setup

The tools need separate conda environments, because Qualtran 0.7.0 pins an older Bartiq release and PennyLane has
its own dependencies:

```bash
conda env create -f environment.yml             # "metare": qdk 1.35.0, qualtran 0.7.0
conda env create -f environment-bartiq.yml      # "metare-bartiq": bartiq 0.17.0, qref 0.11.1
conda env create -f environment-pennylane.yml   # "metare-pennylane": pennylane 0.45.1
conda env create -f envs/e7-openfermion.yml     # openfermion 1.8.1
conda env create -f envs/e7-pyliqtr.yml         # pyLIQTR 1.4.2
```

Only the environment of the tool to be tested is needed. `requirements.lock.txt` lists every installed package of
`metare`. MetaRE itself has no installation step; run it from the root of the repository. No account, GPU or network
access is needed after the installation. Tested on Linux x86-64 with Python 3.11.

## Usage

```bash
conda activate metare
export QDK_PYTHON_TELEMETRY=none             # the qdk package sends telemetry unless disabled

# 20 cases of one relation
python -m metare.run --tools qre3 --only QRE3-L2-04 --n 20 --seed 0 --out one.jsonl

# 100 cases of every Qualtran relation
python -m metare.run --tools qualtran --n 100 --seed 0 --out qualtran.jsonl
```

`--tools` takes `qre3`, `qualtran`, `bartiq`, `pennylane`, `openfermion` or `pyliqtr`; `--only` takes prefixes of
relation ids. Each case is written as one JSON line with its input and its verdict: `pass`, `violation`, `skip`
(precondition not met), `error` or `timeout`. Relation, seed and index determine a case completely, and a run that
is started again skips the cases already recorded.

A relation is a function registered with the decorator `metare.core.mr`, which records its identifier, tool, layer,
class (`necessary` or `observation`) and the basis of its derivation:

```python
@mr("QRE3-L1-01", "qre3", "L1", "Concatenation: gate counts add", NECESSARY,
    "Trace.gate_counts sums multiplicities over all gates.")
def l1_concat_counts(rng):
    ...                       # build both inputs from rng, run the tool, compare
    return ok(inp)            # or violation(inp, expected=..., actual=...)
```

A violation of a necessary relation means that the tool contradicts its own specification; a violation of an
observation is only a reason to look closer.

## Tests

```bash
python -m pytest tests -q                                  # in "metare"
python -m pytest tests/test_bartiq_rel.py tests/test_mutation.py -q   # in "metare-bartiq"
python -m pytest tests/test_pennylane_rel.py -q            # in "metare-pennylane"
```

Test files of tools that are not installed in the active environment are skipped.

## Notes

- The specifications in `docs/` and some comments name result files (`results/...`) and experiment scripts
  (`experiments/...`). These are part of the replication package, not of this repository.
- Bartiq is tested at 0.17.0; the copy of Bartiq 0.12.1 that Qualtran installs into `metare` is not a test subject.

## Licence

MIT, see `LICENSE`. The tools under test are not redistributed.
