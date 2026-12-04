"""Freeze Part 3 baseline configurations before any test evaluation.

Reads training/subset metadata and saved validation result JSONs only.
It does not open the test CSV or use test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SEEDS = (13, 42, 2025)
FRACTIONS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    train_path = root / "dataset/author_shc/Gujarati_SHC_Train.csv"
    subset_path = root / "implementation/part1_2026-10-18/subsets.json"
    eval_path = root / "implementation/part1_2026-10-18/eval_manifest.json"
    result_dir = root / "implementation/part3_2026-10-24/results"
    binary_path = root / "implementation/part3_2026-10-24/fasttext.exe"
    subsets = json.loads(subset_path.read_text(encoding="utf-8"))
    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    if subsets["source_file_sha256"] != sha256(train_path):
        raise ValueError("Training file differs from the saved subset manifest")
    if evaluation["source_sha256"]["train"] != sha256(train_path):
        raise ValueError("Evaluation manifest refers to different training data")
    jobs = []
    for model in ("svm", "fasttext"):
        for seed in SEEDS:
            for fraction in FRACTIONS:
                name = f"{model}_seed{seed}_budget{round(fraction*100):03d}.json"
                path = result_dir / name
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["status"] != "validation_only_no_test_access":
                    raise ValueError(f"Unexpected status in {path}")
                if saved["seed"] != seed or saved["fraction"] != fraction:
                    raise ValueError(f"Seed or fraction mismatch in {path}")
                expected_rows = subsets["seeds"][str(seed)][str(fraction)]["n"]
                actual_rows = saved["n_train"] if model == "svm" else saved["train_rows"]
                if actual_rows != expected_rows or saved["validation_rows"] != 3203:
                    raise ValueError(f"Row count mismatch in {path}")
                config = saved["best"]
                if model == "svm":
                    if saved["source_train_sha256"] != sha256(train_path):
                        raise ValueError(f"Source hash mismatch in {path}")
                    chosen = {"ngrams": config["ngrams"], "C": config["C"]}
                else:
                    if saved["train_sha256"] != sha256(train_path):
                        raise ValueError(f"Source hash mismatch in {path}")
                    if saved["fasttext_binary_sha256"].lower() != sha256(binary_path).lower():
                        raise ValueError(f"fastText binary mismatch in {path}")
                    chosen = {key: config[key] for key in (
                        "dimension", "word_ngrams", "character_ngram_min",
                        "character_ngram_max", "epochs", "learning_rate",
                        "bucket", "loss", "thread")}
                jobs.append({"model": model, "seed": seed, "fraction": fraction,
                             "training_rows": expected_rows,
                             "selected_validation_macro_f1": config["validation_macro_f1"],
                             "configuration": chosen,
                             "source_result": name,
                             "source_result_sha256": sha256(path)})
    output = {
        "status": "frozen_baseline_selection_before_test_access",
        "evaluation_policy": evaluation["policy"],
        "selection_metric": "clean validation Macro-F1",
        "primary_test_metric": "clean test Macro-F1",
        "seeds": SEEDS, "fractions": FRACTIONS,
        "source_sha256": {"train": sha256(train_path),
                          "subsets": sha256(subset_path),
                          "evaluation_manifest": sha256(eval_path),
                          "fasttext_binary": sha256(binary_path)},
        "jobs": jobs,
        "note": "Original Part 3 settings are retained, including fastText's fixed 20 epochs. Post-hoc validation experiments do not replace them.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"Frozen {len(jobs)} jobs: {args.out}")


if __name__ == "__main__":
    main()
