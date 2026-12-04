"""Train official fastText CLI on one matched subset; score clean validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def clean(value: object) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--source-revision", required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--text-column", required=True)
    p.add_argument("--label-column", required=True)
    p.add_argument("--subsets", type=Path, required=True)
    p.add_argument("--eval-manifest", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-model", type=Path)
    a = p.parse_args()

    if not a.binary.is_file():
        raise FileNotFoundError(a.binary)
    train = pd.read_csv(a.train, encoding="utf-8-sig")
    validation = pd.read_csv(a.validation, encoding="utf-8-sig")
    subsets = json.loads(a.subsets.read_text(encoding="utf-8"))
    evaluation = json.loads(a.eval_manifest.read_text(encoding="utf-8"))
    if subsets["source_file_sha256"] != sha256(a.train):
        raise ValueError("Training CSV does not match subset manifest")
    if evaluation["source_sha256"]["validation"] != sha256(a.validation):
        raise ValueError("Validation CSV does not match evaluation manifest")
    chosen = subsets["seeds"][str(a.seed)][str(a.fraction)]
    train = train.iloc[chosen["indices"]]
    validation = validation.iloc[evaluation["validation_indices"]]
    for frame in (train, validation):
        if frame[[a.text_column, a.label_column]].isna().any().any():
            raise ValueError("Selected rows contain missing text or labels")
    labels = sorted(train[a.label_column].astype(str).unique())
    if any(" " in value or "\t" in value for value in labels):
        raise ValueError("Whitespace in labels is unsupported")

    x_val = validation[a.text_column].map(clean).tolist()
    y_val = validation[a.label_column].astype(str).tolist()
    records: list[dict] = []
    best_key = None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gujarati_fasttext_", dir=a.out.parent.resolve()) as directory:
        temp = Path(directory)
        train_txt = temp / "train.txt"
        valid_txt = temp / "validation.txt"
        with train_txt.open("w", encoding="utf-8", newline="\n") as handle:
            for value, label in zip(train[a.text_column], train[a.label_column]):
                handle.write(f"__label__{label} {clean(value)}\n")
        valid_txt.write_text("\n".join(x_val) + "\n", encoding="utf-8", newline="\n")
        for dimension in (100, 200):
            for word_ngrams in (1, 2):
                prefix = temp / f"model_{dimension}_{word_ngrams}"
                command = [str(a.binary), "supervised", "-input", str(train_txt),
                           "-output", str(prefix), "-lr", "0.3", "-epoch", "20",
                           "-dim", str(dimension), "-wordNgrams", str(word_ngrams),
                           "-minn", "3", "-maxn", "6", "-minCount", "1",
                           "-bucket", "200000", "-loss", "softmax",
                           "-thread", "1", "-verbose", "0"]
                subprocess.run(command, check=True, capture_output=True, text=True)
                model_file = prefix.with_suffix(".bin")
                prediction = subprocess.run(
                    [str(a.binary), "predict", str(model_file), str(valid_txt)],
                    check=True, capture_output=True, text=True, encoding="utf-8"
                )
                predicted = [line.removeprefix("__label__").strip()
                             for line in prediction.stdout.splitlines()]
                if len(predicted) != len(y_val):
                    raise ValueError(f"Expected {len(y_val)} predictions, got {len(predicted)}")
                score = float(f1_score(y_val, predicted, average="macro", zero_division=0))
                record = {
                    "dimension": dimension, "word_ngrams": word_ngrams,
                    "character_ngram_min": 3, "character_ngram_max": 6,
                    "epochs": 20, "learning_rate": 0.3, "bucket": 200_000,
                    "loss": "softmax", "thread": 1,
                    "validation_macro_f1": score,
                    "validation_accuracy": float(accuracy_score(y_val, predicted)),
                    "trained_model_bytes": model_file.stat().st_size,
                }
                records.append(record)
                key = (score, -dimension, -word_ngrams)
                if best_key is None or key > best_key:
                    best_key = key
                    if a.save_model:
                        a.save_model.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(model_file, a.save_model)
    best = max(records, key=lambda item: (item["validation_macro_f1"],
                                           -item["dimension"], -item["word_ngrams"]))
    result = {
        "status": "validation_only_no_test_access",
        "model": "supervised_fasttext_official_cli", "seed": a.seed,
        "fraction": a.fraction, "train_rows": len(train),
        "validation_rows": len(validation), "evaluation_policy": evaluation["policy"],
        "train_sha256": subsets["source_file_sha256"],
        "fasttext_source_revision": a.source_revision,
        "fasttext_binary_sha256": sha256(a.binary),
        "saved_model": str(a.save_model) if a.save_model else None,
        "best": best, "grid": records,
        "complexity": {
            "time": "O(E*N*(A*d+C*d)); A active word/character features per example, flat softmax",
            "space": "O((V+K)*d+C*d)",
            "symbols": {"E": 20, "N": len(train), "C": len(labels), "d": best["dimension"],
                        "K": 200_000, "A": "measure active features", "V": "measure vocabulary"},
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
