"""Kaggle recovery launcher for the twelve frozen seed-13 encoder jobs.

Run this in the same notebook session after copying the frozen input bundle and
applying the operational checkpoint-cleanup patch. The model schedule, subset
indices, checkpoint revisions, and test policy remain unchanged.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path("/kaggle/working/shc_work")
SCRIPT = ROOT / "runner/colab_sweep.py"
EXPECTED_SHA256 = "b0d4ec8ced492b812604ade602af444e23f1286547547593b437698d05ebf860"
LOG = Path("/kaggle/working/shc_seed13_sequential.log")

if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != EXPECTED_SHA256:
    raise RuntimeError("Runner differs from the audited Kaggle recovery version")

environment = os.environ.copy()
environment["CUDA_VISIBLE_DEVICES"] = "0"
command = [
    sys.executable,
    str(SCRIPT),
    "--project", str(ROOT / "project"),
    "--runner-dir", str(ROOT / "runner"),
    "--results-dir", "/kaggle/working/shc_results_13",
    "--job-root", "/kaggle/working/shc_jobs_13",
    "--max-new-jobs", "12",
    "--seeds", "13",
    "--drop-checkpoint-after-test",
    "--bundle", "/kaggle/working/shc_results_13.zip",
]
with LOG.open("w", encoding="utf-8") as output:
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

print(f"Seed 13 sweep started: PID {process.pid}, GPU 0, log {LOG}")
