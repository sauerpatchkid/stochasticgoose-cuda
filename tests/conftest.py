"""Shared test setup. pytest loads this before any test module.

Test output goes to a temp folder instead of results/, logging switches are off,
and the repo root is importable. These must be set before the baseline is
imported: utils.py reads EVAL_RESULTS_DIR on import.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["EVAL_RESULTS_DIR"] = tempfile.mkdtemp(prefix="sg_test_")
os.environ["EVAL_SEED"] = "0"
os.environ["EVAL_LOG_METRICS"] = "0"
os.environ["EVAL_LOG_TRANSITIONS"] = "0"
os.environ["EVAL_SAVE_VIS"] = "0"
for name in ("PROF_STAGES", "PROF_NVTX", "E2E_RUNNER"):
    os.environ.pop(name, None)
# Tests never start or read this machine's real session (tools/env_report.py).
os.environ["SG_SESSION"] = "test-session"
# A notebook kernel exports MPLBACKEND for inline plots. This environment cannot
# load that backend, and the game toolkit imports matplotlib, so name one it can.
os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
