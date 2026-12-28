"""Tool-neutral random circuit specifications and input transformations.

A circuit spec is JSON-serialisable:
    {"n": <num qubits>, "ops": [op, ...]}
    op = ["g", <gate name>, [qubits], [params]]   a gate
       | ["b", <repetitions>, [op, ...]]          a repeated block
Gate names are QRE v3 instruction-id names (``qdk.qre.instruction_ids``).
"""
from __future__ import annotations

import copy
import random
from typing import List

CLIFFORD_1Q = ["PAULI_X", "PAULI_Y", "PAULI_Z", "H", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG"]
CLIFFORD_2Q = ["CNOT", "CZ", "SWAP", "CY"]
T_LIKE = ["T", "T_DAG", "SQRT_SQRT_X", "SQRT_SQRT_X_DAG", "SQRT_SQRT_Y", "SQRT_SQRT_Y_DAG"]
CCX_LIKE = ["CCX", "CCZ", "CCY"]
ROT_1Q = ["RX", "RY", "RZ"]
ROT_2Q = ["RXX", "RYY", "RZZ"]
MEAS = ["MEAS_X", "MEAS_Y", "MEAS_Z"]

ARITY = {**{g: 1 for g in CLIFFORD_1Q + T_LIKE + ROT_1Q + MEAS},
         **{g: 2 for g in CLIFFORD_2Q + ROT_2Q},
         **{g: 3 for g in CCX_LIKE}}


def random_gate(rng: random.Random, n: int, families=None) -> list:
    fams = [("c1", CLIFFORD_1Q, 3), ("t", T_LIKE, 3), ("r1", ROT_1Q, 2), ("m", MEAS, 1)]
    if n >= 2:
        fams += [("c2", CLIFFORD_2Q, 3), ("r2", ROT_2Q, 1)]
    if n >= 3:
        fams += [("ccx", CCX_LIKE, 2)]
    if families is not None:
        fams = [f for f in fams if f[0] in families]
    fam = rng.choices(fams, weights=[f[2] for f in fams])[0]
    name = rng.choice(fam[1])
    qs = rng.sample(range(n), ARITY[name])
    params = [round(rng.uniform(-3.14, 3.14), 6)] if name in ROT_1Q + ROT_2Q else []
    return ["g", name, qs, params]


def random_ops(rng, n, length, depth=0, max_depth=2, block_prob=0.15, families=None) -> list:
    ops = []
    for _ in range(length):
        if depth < max_depth and rng.random() < block_prob:
            reps = rng.choice([1, 1, 2, 3, 5, 10])
            inner = random_ops(rng, n, rng.randint(1, 6), depth + 1, max_depth, block_prob, families)
            ops.append(["b", reps, inner])
        else:
            ops.append(random_gate(rng, n, families))
    return ops


def random_spec(rng: random.Random, max_qubits=20, max_len=40, blocks=True, families=None) -> dict:
    n = rng.randint(1, max_qubits)
    return {"n": n, "ops": random_ops(rng, n, rng.randint(1, max_len),
                                      max_depth=2 if blocks else 0, families=families)}


# ---------------------------------------------------------------- transformations
def unroll(ops: list) -> list:
    """Replace every repeated block by its explicit repetition (flat gate list)."""
    out = []
    for op in ops:
        if op[0] == "g":
            out.append(op)
        else:
            inner = unroll(op[2])
            for _ in range(op[1]):
                out.extend(copy.deepcopy(inner))
    return out


def relabel(ops: list, perm: List[int]) -> list:
    out = []
    for op in ops:
        if op[0] == "g":
            out.append(["g", op[1], [perm[q] for q in op[2]], list(op[3])])
        else:
            out.append(["b", op[1], relabel(op[2], perm)])
    return out


def map_gates(ops: list, fn) -> list:
    """Apply fn(gate_op) -> list of ops to every gate, preserving block structure."""
    out = []
    for op in ops:
        if op[0] == "g":
            out.extend(fn(op))
        else:
            out.append(["b", op[1], map_gates(op[2], fn)])
    return out


def count_gates(ops: list, mult: int = 1, acc=None) -> dict:
    acc = {} if acc is None else acc
    for op in ops:
        if op[0] == "g":
            acc[op[1]] = acc.get(op[1], 0) + mult
        else:
            count_gates(op[2], mult * op[1], acc)
    return acc


def has_blocks(ops: list) -> bool:
    return any(op[0] == "b" for op in ops)
