"""Produce descriptive findings from the frozen clean-test summary.

This script never selects hyperparameters or checkpoints. The input summary is
built by summarize_test_results.py from saved, already evaluated jobs.
"""

import argparse
import json
from pathlib import Path


MODELS = ("svm", "fasttext", "indicbertv2", "mbert")
BUDGETS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)
SEEDS = (13, 42, 2025)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--baseline-dir", required=True, type=Path)
    ap.add_argument("--encoder-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    records = {}
    for folder in (args.baseline_dir, args.encoder_dir):
        for path in folder.glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") not in {
                "frozen_configuration_held_out_test_evaluation",
                "frozen_encoder_clean_test_evaluation",
            }:
                continue
            records[(row["model"], row["seed"], row["fraction"])] = row

    threshold = {}
    validation_threshold = {}
    h1 = {}
    for model in MODELS:
        by_seed = {}
        validation_by_seed = {}
        for seed in SEEDS:
            full = records.get((model, seed, 1.0))
            if full is None:
                continue
            validation_key = ("validation_replication_macro_f1" if model in ("svm", "fasttext")
                              else "selected_validation_macro_f1")
            validation_target = 0.95 * full[validation_key]
            first_validation = next(
                (budget for budget in BUDGETS
                 if (model, seed, budget) in records
                 and records[(model, seed, budget)][validation_key] >= validation_target),
                None,
            )
            validation_by_seed[str(seed)] = {
                "full_validation_score": full[validation_key],
                "threshold": validation_target,
                "first_measured_budget": first_validation,
            }
            target = 0.95 * full["clean_test"]["macro_f1"]
            first = next(
                (budget for budget in BUDGETS
                 if (model, seed, budget) in records
                 and records[(model, seed, budget)]["clean_test"]["macro_f1"] >= target),
                None,
            )
            by_seed[str(seed)] = {"full_score": full["clean_test"]["macro_f1"],
                                 "threshold": target, "first_measured_budget": first}
        threshold[model] = by_seed
        validation_threshold[model] = validation_by_seed
        low = summary["groups"][model]["0.01"]
        high = summary["groups"][model]["1.0"]
        h1[model] = None if not (low["n"] == high["n"] == 3) else {
            "mean_1pct": low["mean_macro_f1"],
            "mean_100pct": high["mean_macro_f1"],
            "mean_difference": high["mean_macro_f1"] - low["mean_macro_f1"],
            "direction_supported": high["mean_macro_f1"] > low["mean_macro_f1"],
        }

    h2 = {}
    for budget in BUDGETS:
        key = str(budget)
        encoder_groups = [summary["groups"][model][key]
                          for model in ("indicbertv2", "mbert")]
        if not all(group["n"] == 3 for group in encoder_groups):
            h2[key] = None
            continue
        best = max(group["mean_macro_f1"] for group in encoder_groups)
        h2[key] = {
            "best_encoder_mean": best,
            "lightweight": {
                model: {
                    "mean": summary["groups"][model][key]["mean_macro_f1"],
                    "gap_below_best_encoder": best - summary["groups"][model][key]["mean_macro_f1"],
                    "within_or_above_one_point":
                    summary["groups"][model][key]["mean_macro_f1"] >= best - 0.01,
                }
                for model in ("svm", "fasttext")
            },
        }

    full_per_class = {}
    for model in MODELS:
        rows = [records[(model, seed, 1.0)] for seed in SEEDS
                if (model, seed, 1.0) in records]
        if not rows:
            continue
        classes = rows[0]["clean_test"]["per_class"].keys()
        full_per_class[model] = {
            cls: {"mean_f1": sum(row["clean_test"]["per_class"][cls]["f1"]
                                  for row in rows) / len(rows),
                  "support": rows[0]["clean_test"]["per_class"][cls]["support"]}
            for cls in classes
        }

    result = {
        "status": "descriptive_clean_test_analysis",
        "completed_jobs": summary["completed_jobs"],
        "planned_jobs": summary["planned_jobs"],
        "complete": summary["complete"],
        "notes": [
            "H1 and H2 are descriptive comparisons, not significance tests.",
            "The 95% thresholds use each model and seed's own clean-test 100% score; "
            "they describe results and are not used for model selection.",
            "The separately reported validation thresholds follow the pre-specified "
            "RQ2 rule and use the saved selected or replicated validation scores.",
            "Full-budget training rows repeat across seeds, so these are not independent "
            "subset replicates; other training randomness can still vary.",
        ],
        "h1": h1,
        "h2": h2,
        "first_95pct_budget_by_seed": threshold,
        "first_95pct_validation_budget_by_seed": validation_threshold,
        "full_budget_per_class": full_per_class,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}; {summary['completed_jobs']}/{summary['planned_jobs']} jobs")


if __name__ == "__main__":
    main()
