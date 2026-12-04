"""Audit official CSV splits before any model training; never output raw headlines."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


def normalize(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value)).casefold()).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path, text_col: str, label_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = {text_col, label_col} - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}; found {list(frame.columns)}")
    return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--text-column", required=True)
    p.add_argument("--label-column", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paths = {"train": a.train, "validation": a.validation, "test": a.test}
    frames = {name: load(path, a.text_column, a.label_column) for name, path in paths.items()}
    report: dict[str, object] = {
        "source_license": "Author repository README: CC BY-NC-SA 4.0; research purposes",
        "published_gujarati_shc_counts": {"train": 26472, "validation": 3417, "test": 3347},
        "splits": {}, "cross_split_overlap": {}, "issues": [],
    }
    hashes: dict[str, set[str]] = {}
    for name, frame in frames.items():
        normalized = frame[a.text_column].map(normalize)
        labels = frame[a.label_column].astype("string")
        nonempty = normalized[normalized.ne("")]
        hashes[name] = {hashlib.sha256(s.encode("utf-8")).hexdigest() for s in nonempty}
        grouped = pd.DataFrame({"text": normalized, "label": labels}).query("text != ''").groupby("text")["label"].nunique(dropna=False)
        conflict_count = int((grouped > 1).sum())
        label_counts = {str(k): int(v) for k, v in labels.value_counts(dropna=False).sort_index().items()}
        report["splits"][name] = {
            "path": str(paths[name].resolve()),
            "sha256": sha256(paths[name]),
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "missing_text": int(frame[a.text_column].isna().sum()),
            "missing_label": int(frame[a.label_column].isna().sum()),
            "empty_normalized_text": int(normalized.eq("").sum()),
            "rows_in_duplicate_text_groups": int(normalized[normalized.ne("")].duplicated(keep=False).sum()),
            "same_text_multiple_labels": conflict_count,
            "label_counts": label_counts,
            "headline_char_length_quantiles": {
                str(q): float(nonempty.str.len().quantile(q)) if len(nonempty) else None
                for q in (0.5, 0.9, 0.95, 0.99)
            },
        }
        expected = report["published_gujarati_shc_counts"][name]
        if len(frame) != expected:
            report["issues"].append(f"{name} row count differs from published {expected}")
        if conflict_count:
            report["issues"].append(f"{name} has identical normalized text with conflicting labels")
    names = list(hashes)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            count = len(hashes[left] & hashes[right])
            report["cross_split_overlap"][f"{left}__{right}"] = count
            if count:
                report["issues"].append(f"{left}/{right} have {count} exact normalized headline overlaps")
    all_label_sets = [set(details["label_counts"]) for details in report["splits"].values()]
    if len(set(map(frozenset, all_label_sets))) != 1:
        report["issues"].append("Label sets differ across splits")
    report["status"] = "review_required" if report["issues"] else "basic_audit_clear"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "out": str(a.out), "issues": report["issues"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
