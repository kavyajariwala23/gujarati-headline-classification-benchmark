"""Fit TF-IDF + LinearSVC on one declared subset and select C on validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC


def normalize(text: object) -> str:
    return unicodedata.normalize("NFC", str(text)).casefold()


def indic_words(text: str) -> list[str]:
    """Preserve Gujarati combining marks inside word tokens; split punctuation."""
    words, buffer = [], []
    for char in text:
        if unicodedata.category(char)[0] in {"L", "M", "N"}:
            buffer.append(char)
        elif buffer:
            words.append("".join(buffer))
            buffer = []
    if buffer:
        words.append("".join(buffer))
    return words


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
    a = p.parse_args()
    train = pd.read_csv(a.train, encoding="utf-8-sig")
    val = pd.read_csv(a.validation, encoding="utf-8-sig")
    for name, frame in (("train", train), ("validation", val)):
        missing = {a.text_column, a.label_column} - set(frame)
        if missing:
            raise ValueError(f"{name}: missing {sorted(missing)}")
        if name == "train" and frame[[a.text_column, a.label_column]].isna().any().any():
            raise ValueError(f"{name}: missing text or labels; resolve audit issues")
    eval_manifest = json.loads(a.eval_manifest.read_text(encoding="utf-8"))
    if eval_manifest["source_sha256"]["validation"] != hashlib.sha256(a.validation.read_bytes()).hexdigest():
        raise ValueError("Clean evaluation manifest does not match validation SHA-256")
    val = val.iloc[eval_manifest["validation_indices"]].copy()
    if val[[a.text_column, a.label_column]].isna().any().any():
        raise ValueError("Clean validation still has missing text or labels")
    manifest = json.loads(a.subsets.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(a.train.read_bytes()).hexdigest()
    if manifest["source_file_sha256"] != source_hash:
        raise ValueError("Subset manifest does not match the training file SHA-256")
    selected = manifest["seeds"][str(a.seed)][str(a.fraction)]
    indices = selected["indices"]
    if max(indices) >= len(train) or len(indices) != selected["n"]:
        raise ValueError("Subset indices are inconsistent with the training CSV")
    x_train = train.iloc[indices][a.text_column].map(normalize).tolist()
    y_train = train.iloc[indices][a.label_column].astype(str).tolist()
    x_val = val[a.text_column].map(normalize).tolist()
    y_val = val[a.label_column].astype(str).tolist()
    if set(y_val) - set(y_train):
        raise ValueError("Training subset lacks one or more validation labels")
    records = []
    for ngrams in ((1, 1), (1, 2), (1, 3)):
        vectorizer = TfidfVectorizer(tokenizer=indic_words, token_pattern=None, lowercase=False,
                                     preprocessor=None, ngram_range=ngrams, min_df=1,
                                     max_features=200_000, sublinear_tf=True)
        fit_x = vectorizer.fit_transform(x_train)
        eval_x = vectorizer.transform(x_val)
        for c in (0.1, 1.0, 10.0):
            model = LinearSVC(C=c, max_iter=5000, random_state=a.seed)
            model.fit(fit_x, y_train)
            predicted = model.predict(eval_x)
            records.append({
                "ngrams": list(ngrams), "C": c,
                "validation_macro_f1": float(f1_score(y_val, predicted, average="macro", zero_division=0)),
                "validation_accuracy": float(accuracy_score(y_val, predicted)),
                "vocabulary_size": len(vectorizer.vocabulary_),
                "train_sparse_nnz": int(fit_x.nnz),
                "validation_sparse_nnz": int(eval_x.nnz),
            })
    best = max(records, key=lambda r: (r["validation_macro_f1"], -r["vocabulary_size"], -r["C"]))
    result = {
        "status": "validation_only_no_test_access",
        "model": "tfidf_linearsvc",
        "seed": a.seed, "fraction": a.fraction, "n_train": len(indices),
        "source_train_sha256": source_hash,
        "validation_rows": len(val),
        "evaluation_policy": eval_manifest["policy"],
        "selected_by": "validation_macro_f1",
        "best": best, "grid": records,
        "complexity": {
            "time": "TF-IDF O(T) expected; one-vs-rest LinearSVC O(I*Z*C) conditional on solver passes",
            "space": "O(Z+V*C)",
            "symbols": {"Z": best["train_sparse_nnz"], "V": best["vocabulary_size"],
                        "C": len(set(y_train)), "I": "solver-dependent; not measured"},
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "best": best}, indent=2))


if __name__ == "__main__":
    main()
