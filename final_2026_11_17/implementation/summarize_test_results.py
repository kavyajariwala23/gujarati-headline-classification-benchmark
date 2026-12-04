"""Summarize frozen clean-test jobs without selecting models from test scores."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

MODELS = ("svm", "fasttext", "indicbertv2", "mbert")
BUDGETS = (.01, .05, .1, .25, .5, 1.0)
SEEDS = (13, 42, 2025)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--encoder-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    records = {}
    evidence = {}
    test_hashes = set()
    for folder in (args.baseline_dir, args.encoder_dir):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") not in {
                "frozen_configuration_held_out_test_evaluation",
                "frozen_encoder_clean_test_evaluation",
            }:
                continue
            key = (row["model"], row["seed"], row["fraction"])
            if key in records:
                raise ValueError(f"Duplicate job: {key}")
            if key[0] not in MODELS or key[1] not in SEEDS or key[2] not in BUDGETS:
                raise ValueError(f"Unexpected job: {key}")
            metric = row["clean_test"]
            if metric.get("rows", row.get("test_rows_clean")) != 3134:
                raise ValueError(f"Unexpected clean test size: {path}")
            if not 0 <= metric["macro_f1"] <= 1:
                raise ValueError(f"Invalid Macro-F1: {path}")
            test_hashes.add(row.get("source_test_sha256", row.get("test_csv_sha256")))
            records[key] = row
            evidence[str(path.resolve())] = digest(path)
    if len(test_hashes) > 1:
        raise ValueError("Mixed test files")
    groups = {}
    for model in MODELS:
        groups[model] = {}
        for budget in BUDGETS:
            items = [records[(model, seed, budget)] for seed in SEEDS
                     if (model, seed, budget) in records]
            values = [x["clean_test"]["macro_f1"] for x in items]
            groups[model][str(budget)] = {
                "n": len(values),
                "seeds": [x["seed"] for x in items],
                "macro_f1": values,
                "mean_macro_f1": statistics.mean(values) if values else None,
                "sample_sd_macro_f1": statistics.stdev(values) if len(values) > 1 else None,
                "mean_accuracy": statistics.mean(x["clean_test"]["accuracy"] for x in items)
                if items else None,
            }
    paired = {}
    for budget in BUDGETS:
        paired[str(budget)] = {}
        for a, b in (("svm", "fasttext"), ("indicbertv2", "mbert"),
                     ("svm", "indicbertv2"), ("fasttext", "indicbertv2")):
            seeds = [seed for seed in SEEDS if (a, seed, budget) in records
                     and (b, seed, budget) in records]
            diffs = [records[(a, seed, budget)]["clean_test"]["macro_f1"]
                     - records[(b, seed, budget)]["clean_test"]["macro_f1"]
                     for seed in seeds]
            paired[str(budget)][f"{a}_minus_{b}"] = {
                "seeds": seeds, "differences": diffs,
                "mean": statistics.mean(diffs) if diffs else None,
                "sample_sd": statistics.stdev(diffs) if len(diffs) > 1 else None,
            }
    output = {
        "status": "clean_test_summary_from_frozen_jobs",
        "test_csv_sha256": next(iter(test_hashes), None),
        "completed_jobs": len(records), "planned_jobs": 72,
        "complete": len(records) == 72,
        "groups": groups, "paired": paired,
        "input_sha256": evidence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {len(records)}/72 jobs; wrote {args.output}")
    for budget in BUDGETS:
        cells = []
        for model in MODELS:
            g = groups[model][str(budget)]
            cells.append("-" if not g["n"] else
                         f"{g['mean_macro_f1']:.4f} ± {g['sample_sd_macro_f1']:.4f}"
                         if g["sample_sd_macro_f1"] is not None else
                         f"{g['mean_macro_f1']:.4f} (n=1)")
        print(f"{int(budget*100):>3}%  " + " | ".join(cells))

if __name__ == "__main__":
    main()
