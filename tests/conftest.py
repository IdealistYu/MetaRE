import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def forked_verdicts(tool, mr_id, n, seed, timeout=10.0):
    """Run cases in a freshly forked worker (inherits monkeypatches; hangs are killed)."""
    from metare.run import Executor
    ex = Executor([tool], timeout)
    try:
        return [ex.run(mr_id, i, seed)[0] for i in range(n)]
    finally:
        ex.close()
