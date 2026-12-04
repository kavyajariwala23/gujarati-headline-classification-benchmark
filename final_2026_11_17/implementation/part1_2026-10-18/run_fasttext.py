"""Train supervised fastText on one matched subset; tune on clean validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def clean(text: object) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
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
    import fasttext

    train = pd.read_csv(a.train, encoding="utf-8-sig")
    validation = pd.read_csv(a.validation, encoding="utf-8-sig")
    manifest = json.loads(a.subsets.read_text(encoding="utf-8"))
    eval_manifest = json.loads(a.eval_manifest.read_text(encoding="utf-8"))
    if manifest["source_file_sha256"] != hashlib.sha256(a.train.read_bytes()).hexdigest():
        raise ValueError("Subset manifest does not match train CSV")
    if eval_manifest["source_sha256"]["validation"] != hashlib.sha256(a.validation.read_bytes()).hexdigest():
        raise ValueError("Evaluation manifest does not match validation CSV")
    indices = manifest["seeds"][str(a.seed)][str(a.fraction)]["indices"]
    selected = train.iloc[indices]
    validation = validation.iloc[eval_manifest["validation_indices"]]
    if selected[[a.text_column, a.label_column]].isna().any().any() or validation[[a.text_column, a.label_column]].isna().any().any():
        raise ValueError("Missing text or labels in selected rows")
    labels = sorted(train[a.label_column].astype(str).unique())
    if any(" " in label for label in labels):
        raise ValueError("fastText labels must not contain whitespace")
    x_val = validation[a.text_column].map(clean).tolist()
    y_val = validation[a.label_column].astype(str).tolist()
    records = []
    best_model = None
    best_score = -1.0
    with tempfile.TemporaryDirectory() as temp:
        input_file = Path(temp) / "train.txt"
        with input_file.open("w", encoding="utf-8") as handle:
            for text, label in zip(selected[a.text_column], selected[a.label_column]):
                handle.write(f"__label__{label} {clean(text)}\n")
        for dimension in (100, 200):
            for word_ngrams in (1, 2):
                # A flat 10-class softmax, fixed 200K hash buckets, and one thread
                # make the analytical cost and run settings explicit.
                model = fasttext.train_supervised(
                    input=str(input_file), epoch=20, lr=0.3, dim=dimension,
                    wordNgrams=word_ngrams, minCount=1, bucket=200_000,
                    loss="softmax", thread=1, verbose=0,
                )
                predictions = [model.predict(text, k=1)[0][0].removeprefix("__label__") for text in x_val]
                score = float(f1_score(y_val, predictions, average="macro", zero_division=0))
                record = {
                    "dimension": dimension, "word_ngrams": word_ngrams, "epochs": 20,
                    "learning_rate": 0.3, "bucket": 200_000, "loss": "softmax",
                    "validation_macro_f1": score,
                    "validation_accuracy": float(accuracy_score(y_val, predictions)),
                    "lexicon_size": len(model.get_words()),
                }
                records.append(record)
                if score > best_score:
                    best_score = score
                    best_model = model
                    if a.save_model:
                        a.save_model.parent.mkdir(parents=True, exist_ok=True)
                        model.save_model(str(a.save_model))
    best = max(records, key=lambda r: (r["validation_macro_f1"], -r["dimension"], -r["word_ngrams"]))
    result = {
        "status": "validation_only_no_test_access",
        "model": "supervised_fasttext", "seed": a.seed, "fraction": a.fraction,
        "train_rows": len(selected), "validation_rows": len(validation),
        "evaluation_policy": eval_manifest["policy"],
        "source_train_sha256": manifest["source_file_sha256"],
        "best": best, "grid": records,
        "saved_model": str(a.save_model) if a.save_model else None,
        "complexity": {
            "time": "O(E*(A*d+N*C*d)) for flat-softmax supervised fastText",
            "space": "O((V+K)*d+C*d)",
            "symbols": {"E": 20, "N": len(selected), "C": len(labels),
                        "A": "measure active word/subword features per input", "d": best["dimension"],
                        "V": best["lexicon_size"], "K": 200_000},
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "best": best}, indent=2))


if __name__ == "__main__":
    main()
