"""Independently audit saved encoder predictions and metrics.

No model is loaded and no setting is selected. This only checks evidence files.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, classes):
    matrix = [[0 for _ in classes] for _ in classes]
    index = {name: i for i, name in enumerate(classes)}
    for row in rows:
        matrix[index[row["gold"]]][index[row["predicted"]]] += 1
    total = len(rows)
    per_class = {}
    for i, name in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(line[i] for line in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall,
                           "f1": f1, "support": support}
    return {"macro_f1": sum(v["f1"] for v in per_class.values()) / len(classes),
            "accuracy": sum(matrix[i][i] for i in range(len(classes))) / total,
            "per_class": per_class, "confusion_matrix": matrix}


def compare(actual, reported, stem):
    assert actual["confusion_matrix"] == reported["confusion_matrix"], stem
    for field in ("macro_f1", "accuracy"):
        assert abs(actual[field] - reported[field]) < 1e-12, (stem, field)
    for name, row in actual["per_class"].items():
        for field, value in row.items():
            assert abs(value - reported["per_class"][name][field]) < 1e-12, (stem, name, field)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    count = 0
    schedule_hashes = set()
    test_hashes = set()
    for path in sorted(args.results_dir.glob("*_test.json")):
        stem = path.name[:-10]
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["status"] == "frozen_encoder_clean_test_evaluation", stem
        assert result["model"] in {"indicbertv2", "mbert"}, stem
        assert stem == f'{result["model"]}_seed{result["seed"]}_budget{round(100*result["fraction"]):03d}', stem
        schedule_hashes.add(result["schedule_sha256"])
        test_hashes.add(result["test_csv_sha256"])
        pred_path = args.results_dir / f"{stem}_predictions.csv"
        val_path = args.results_dir / f"{stem}_validation.json"
        meta_path = args.results_dir / f"{stem}_metadata.json"
        assert all(p.exists() for p in (pred_path, val_path, meta_path)), stem
        assert sha256(pred_path) == result["predictions_sha256"], stem
        assert sha256(val_path) == result["validation_metrics_sha256"], stem
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["schedule_sha256"] == result["schedule_sha256"], stem
        assert meta["checkpoint_sha256"] == result["checkpoint_sha256"], stem
        assert meta["metrics_sha256"] == result["validation_metrics_sha256"], stem
        with pred_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == result["test_rows_official_scorable"] == 3346, stem
        ids = [int(row["original_test_index"]) for row in rows]
        assert len(ids) == len(set(ids)), stem
        assert set(row["clean"] for row in rows) <= {"0", "1"}, stem
        assert all(row["gold"] in result["class_order"] and row["predicted"] in result["class_order"] for row in rows), stem
        clean = [row for row in rows if row["clean"] == "1"]
        assert len(clean) == result["test_rows_clean"] == 3134, stem
        compare(metrics(clean, result["class_order"]), result["clean_test"], stem)
        compare(metrics(rows, result["class_order"]), result["official_scorable_test"], stem)
        count += 1
    assert len(schedule_hashes) <= 1, "Mixed encoder schedules"
    assert len(test_hashes) <= 1, "Mixed test sources"
    print(f"Verified {count} encoder jobs with matching predictions, metrics, hashes, and schedule")


if __name__ == "__main__":
    main()
