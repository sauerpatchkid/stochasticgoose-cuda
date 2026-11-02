"""Run a project script against the fake game engine (tests only).

    python tests/fake_runner.py run_local.py --game fake --offline
    python tests/fake_runner.py bench/det_trace.py --game fake --moves 20 --out t.npz

Scripts that `import run_local` get this already-patched module.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import fakegame  # noqa: E402
import run_local  # noqa: E402

run_local.make_arcade = lambda offline: fakegame.FakeArcade()
script, sys.argv = sys.argv[1], sys.argv[1:]
if script.endswith("run_local.py"):
    run_local.main()
else:
    runpy.run_path(str(ROOT / script), run_name="__main__")
