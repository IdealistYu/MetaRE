"""Core data model: metamorphic relations, outcomes, registry.

A metamorphic relation (MR) is registered as a function ``run(rng) -> Outcome``.
The function draws a *source input* from ``rng``, derives the *follow-up
input(s)* by the MR's input transformation, executes the tool under test on
both, and checks the MR's output relation.

Verdicts
--------
pass       the output relation holds
violation  the output relation does not hold
skip       a stated precondition of the MR is not met by the drawn input
           (e.g. the tool reports that no estimate exists for the source input)
error      the tool raised an unexpected exception on an input that satisfies
           the MR's preconditions
"""
from __future__ import annotations

import dataclasses
import random
import traceback
from typing import Any, Callable, Dict, List, Optional

PASS, VIOLATION, SKIP, ERROR = "pass", "violation", "skip", "error"
TIMEOUT = "timeout"  # the tool did not return within the per-case time limit

NECESSARY = "necessary"      # derivable from documentation / model definition / source
OBSERVATION = "observation"  # plausible expectation that is NOT guaranteed; never a bug oracle


@dataclasses.dataclass
class Outcome:
    verdict: str
    input: Dict[str, Any] = dataclasses.field(default_factory=dict)   # enough to reproduce
    detail: Dict[str, Any] = dataclasses.field(default_factory=dict)  # outputs / message


def ok(inp=None, **detail) -> Outcome:
    return Outcome(PASS, inp or {}, detail)


def violation(inp=None, **detail) -> Outcome:
    return Outcome(VIOLATION, inp or {}, detail)


def skip(inp=None, **detail) -> Outcome:
    return Outcome(SKIP, inp or {}, detail)


class Skip(Exception):
    """Raised inside an MR body when a precondition is not met."""

    def __init__(self, reason: str, inp: Optional[dict] = None):
        super().__init__(reason)
        self.reason, self.inp = reason, inp or {}


class attach_input:
    """Context manager: if the tool raises inside the block, remember the test input so that
    the runner can store a reproducible ``error`` record. The exception is re-raised unchanged."""

    def __init__(self, inp: dict):
        self.inp = inp

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None and not isinstance(exc, Skip) and not hasattr(exc, "metare_input"):
            try:
                exc.metare_input = self.inp
            except Exception:  # noqa: BLE001 - exception types without __dict__
                pass
        return False


@dataclasses.dataclass(frozen=True)
class MR:
    id: str          # e.g. "QRE3-L1-01"
    tool: str        # qre3 | qualtran | bartiq | pennylane | pyliqtr | openfermion
    layer: str       # L1 | L2 | L3
    title: str
    kind: str        # NECESSARY | OBSERVATION
    basis: str       # why the relation must hold (doc / paper / source location)
    run: Callable[[random.Random], Outcome]


REGISTRY: Dict[str, MR] = {}


def mr(id: str, tool: str, layer: str, title: str, kind: str, basis: str):
    """Decorator registering an MR implementation."""
    assert kind in (NECESSARY, OBSERVATION)

    def deco(fn):
        assert id not in REGISTRY, f"duplicate MR id {id}"
        REGISTRY[id] = MR(id, tool, layer, title, kind, basis, fn)
        return fn

    return deco


def execute(m: MR, rng: random.Random) -> Outcome:
    """Run one MR test case, mapping exceptions to verdicts."""
    try:
        out = m.run(rng)
        assert isinstance(out, Outcome), "MR must return an Outcome"
        return out
    except Skip as s:
        return Outcome(SKIP, s.inp, {"reason": s.reason})
    except BaseException as e:  # noqa: BLE001 - PyO3 panics derive from BaseException
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return Outcome(
            ERROR,
            getattr(e, "metare_input", {}),
            {"exception": type(e).__name__, "message": str(e)[:2000],
             "traceback": traceback.format_exc()[-3000:]},
        )


# Relations renamed after the campaign keep the id under which
# they were run as their RNG key, so that re-running reproduces the records.
RNG_KEY = {"QRE3-L1-15": "XV-01", "QRE3-L1-16": "XV-02"}


def case_rng(seed: int, mr_id: str, index: int) -> random.Random:
    """Independent, reproducible RNG for test case (seed, mr, index)."""
    return random.Random(f"{seed}:{RNG_KEY.get(mr_id, mr_id)}:{index}")


def load_relations(tools: Optional[List[str]] = None) -> List[MR]:
    """Import relation modules (which self-register) and return selected MRs."""
    import importlib

    modules = {
        "qre3": ["metare.relations.qre3", "metare.relations.qre3_frontends"],
        "qualtran": "metare.relations.qualtran_rel",
        "bartiq": "metare.relations.bartiq_rel",
        "pennylane": "metare.relations.pennylane_rel",
        "pyliqtr": "metare.relations.pyliqtr_rel",
        "openfermion": "metare.relations.openfermion_rel",
    }
    for t, mods in modules.items():
        if tools is None or t in tools:
            for mod in ([mods] if isinstance(mods, str) else mods):
                importlib.import_module(mod)
    return [m for m in REGISTRY.values() if tools is None or m.tool in tools]
