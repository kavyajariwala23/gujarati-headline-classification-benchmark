"""Freeze clean validation/test row indices using normalized text only.

The official splits remain untouched on disk. This manifest excludes missing
records, exact normalized text shared with an earlier split, and repeated
texts within the current split. It never uses label values for selection.
Keep both official and clean scores in the final paper, clearly distinguished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from audit_dataset import normalize


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_later_rows(frame: pd.DataFrame, excluded: set[str], text_col: str,
                      label_col: str) -> tuple[list[int], set[str]]:
    seen: set[str] = set()
    selected: list[int] = []
    for i, row in frame.iterrows():
        value = normalize(row[text_col])
        if not value or pd.isna(row[label_col]) or value in excluded or value in seen:
            continue
        selected.append(int(i))
        seen.add(value)
    return selected, seen


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "test"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--text-column", required=True)
    p.add_argument("--label-column", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paths = {name: getattr(a, name) for name in ("train", "validation", "test")}
    frames = {name: pd.read_csv(path, encoding="utf-8-sig") for name, path in paths.items()}
    for name, frame in frames.items():
        missing = {a.text_column, a.label_column} - set(frame)
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")
    train_text = {normalize(v) for v in frames["train"][a.text_column]}
    train_text.discard("")
    val_indices, clean_val_text = unique_later_rows(
        frames["validation"], train_text, a.text_column, a.label_column
    )
    test_indices, _ = unique_later_rows(
        frames["test"], train_text | clean_val_text, a.text_column, a.label_column
    )
    output = {
        "policy": "clean_eval_v1",
        "selection_uses_label_values": False,
        "text_normalization": "NFC, casefold, whitespace collapse",
        "source_sha256": {name: file_hash(path) for name, path in paths.items()},
        "official_rows": {name: len(frame) for name, frame in frames.items()},
        "validation_indices": val_indices,
        "test_indices": test_indices,
        "validation_rows_clean": len(val_indices),
        "test_rows_clean": len(test_indices),
        "note": "Official scores remain a separate comparability analysis. Validation selection uses clean validation; final test can report both official and clean partitions after settings freeze.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "clean_validation": len(val_indices),
                      "clean_test": len(test_indices)}, indent=2))


if __name__ == "__main__":
    main()
