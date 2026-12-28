import subprocess
import sys

from metare import mutation

SRC = '''
import math
def f(a, b):
    """doc 3 + 4"""
    if a < b and b > 0:
        return math.ceil(a / b) + 1
    return -max(a, b) * 2.0
'''


def test_enumerate_and_apply():
    ms = mutation.enumerate_mutants(SRC)
    ops = {m[1] for m in ms}
    assert ops == {"AOR", "ROR", "LCR", "CRP", "FNR", "UOD"}
    assert not any("doc" in m[3] for m in ms)
    seen = set()
    for i, op, v, _ in ms:
        new = mutation.apply_mutant(SRC, i, op, v)
        assert new != __import__("ast").unparse(__import__("ast").parse(SRC))
        compile(new, "<m>", "exec")
        seen.add(new)
    assert len(seen) == len(ms)  # all mutants are syntactically distinct


def test_line_filter():
    ms = mutation.enumerate_mutants(SRC, lines={7})
    assert ms and all(m[3].startswith("L7") for m in ms)


def test_import_hook_changes_behaviour_in_fresh_process():
    code = r'''
import sys
sys.path.insert(0, ".")
from metare import mutation
path, src = mutation.module_source("bartiq.repetitions")
ms = mutation.enumerate_mutants(src)
i, op, v, d = ms[0]
mutation.install("bartiq.repetitions", mutation.apply_mutant(src, i, op, v))
import bartiq.repetitions as m
assert type(m.__spec__.loader).__name__ == "_MutLoader"
assert m.__spec__.loader.get_data(path).decode() != src
print("OK")
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert "OK" in r.stdout, r.stderr[-500:]
