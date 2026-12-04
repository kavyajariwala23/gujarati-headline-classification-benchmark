"""Reproduce the saved 1% TF-IDF + LinearSVC validation run.

Run from any VS Code terminal:
    python D:\\College\\SEM7\\NLP_Research\\final_2026_11_17\\implementation\\demo_1pct\\run_svm_demo.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(r"D:\College\SEM7\NLP_Research"),
        help="Folder containing dataset/ and final_2026_11_17/",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    implementation = root / "final_2026_11_17" / "implementation"
    part1 = implementation / "part1_2026-10-18"
    output = Path(__file__).resolve().parent / "live_svm_seed13_1pct_validation.json"
    command = [
        sys.executable,
        str(part1 / "run_sparse.py"),
        "--train", str(root / "dataset" / "author_shc" / "Gujarati_SHC_Train.csv"),
        "--validation", str(root / "dataset" / "author_shc" / "Gujarati_SHC_Valid.csv"),
        "--text-column", "text",
        "--label-column", "labels",
        "--subsets", str(part1 / "subsets.json"),
        "--eval-manifest", str(part1 / "eval_manifest.json"),
        "--seed", "13",
        "--fraction", "0.01",
        "--out", str(output),
    ]

    print("Training TF-IDF + LinearSVC on the saved 1% subset (seed 13)...", flush=True)
    subprocess.run(command, check=True)
    live = json.loads(output.read_text(encoding="utf-8"))
    selection = json.loads((implementation / "baseline_selection.json").read_text(encoding="utf-8"))
    frozen = [
        job for job in selection["jobs"]
        if job["model"] == "svm" and job["seed"] == 13 and job["fraction"] == 0.01
    ]
    if len(frozen) != 1 or not math.isclose(
        live["best"]["validation_macro_f1"],
        frozen[0]["selected_validation_macro_f1"],
        rel_tol=0,
        abs_tol=1e-8,
    ):
        raise RuntimeError("Live validation Macro-F1 differs from the frozen research result")

    best = live["best"]
    print(f"\nTraining rows: {live['n_train']}; clean validation rows: {live['validation_rows']}")
    print(f"Selected word n-grams: {best['ngrams'][0]}-{best['ngrams'][1]}; SVM C: {best['C']}")
    print(f"Validation Macro-F1: {best['validation_macro_f1']:.6f}; accuracy: {best['validation_accuracy']:.6f}")
    print(f"Sparse training entries: {best['train_sparse_nnz']}; vocabulary: {best['vocabulary_size']}")
    print("The result matches the frozen validation record. No test rows were read.")


if __name__ == "__main__":
    main()
