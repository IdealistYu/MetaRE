import pytest
import json
import random

from metare import circ, core
from metare.run import run_campaign


def test_case_rng_reproducible():
    a = core.case_rng(0, "X", 3).random()
    assert a == core.case_rng(0, "X", 3).random()
    assert a != core.case_rng(0, "X", 4).random()
    assert a != core.case_rng(1, "X", 3).random()


def test_execute_maps_exceptions():
    def boom(rng):
        raise RuntimeError("x")

    def skipper(rng):
        raise core.Skip("pre", {"a": 1})

    m = core.MR("T-1", "t", "L1", "", core.NECESSARY, "", boom)
    assert core.execute(m, random.Random(0)).verdict == core.ERROR
    m = core.MR("T-2", "t", "L1", "", core.NECESSARY, "", skipper)
    o = core.execute(m, random.Random(0))
    assert o.verdict == core.SKIP and o.input == {"a": 1}


def test_unroll_and_counts():
    ops = [["g", "T", [0], []], ["b", 3, [["g", "H", [0], []], ["b", 2, [["g", "T", [1], []]]]]]]
    assert circ.count_gates(ops) == {"T": 7, "H": 3}
    flat = circ.unroll(ops)
    assert not circ.has_blocks(flat) and len(flat) == 10
    assert circ.count_gates(flat) == circ.count_gates(ops)


def test_relabel_is_permutation():
    rng = random.Random(1)
    s = circ.random_spec(rng)
    perm = list(range(s["n"]))
    rng.shuffle(perm)
    inv = [perm.index(i) for i in range(s["n"])]
    assert circ.relabel(circ.relabel(s["ops"], perm), inv) == s["ops"]


def test_random_spec_valid():
    rng = random.Random(2)
    for _ in range(200):
        s = circ.random_spec(rng)
        for op in circ.unroll(s["ops"]):
            assert len(op[2]) == circ.ARITY[op[1]] == len(set(op[2]))
            assert all(0 <= q < s["n"] for q in op[2])


def test_runner_resume_and_timeout(tmp_path):
    pytest.importorskip("qdk")
    out = tmp_path / "r.jsonl"
    run_campaign(["qre3"], 3, 0, str(out), only=["QRE3-L1-01"], quiet=True)
    lines = out.read_text().splitlines()
    assert len(lines) == 3
    run_campaign(["qre3"], 5, 0, str(out), only=["QRE3-L1-01"], quiet=True)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 5 and [r["index"] for r in recs] == [0, 1, 2, 3, 4]
    assert recs[:3] == [json.loads(x) for x in lines]  # earlier results untouched
