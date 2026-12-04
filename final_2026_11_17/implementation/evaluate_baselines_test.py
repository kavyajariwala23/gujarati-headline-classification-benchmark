"""Evaluate frozen SVM and fastText configurations on the clean held-out test.

Every job is refitted on its original training subset. Clean validation is used
only to verify that the frozen Part 3 result reproduces. The test set never
selects a hyperparameter or changes the training schedule. Jobs are resumable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.svm import LinearSVC


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sparse_normalize(value: object) -> str:
    return unicodedata.normalize("NFC", str(value)).casefold()


def indic_words(text: str) -> list[str]:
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


def fasttext_clean(value: object) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def metrics(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, zero_division=0)
    matrix = confusion_matrix(gold, pred, labels=labels)
    return {
        "rows": len(gold),
        "macro_f1": float(f1_score(gold, pred, labels=labels,
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(gold, pred)),
        "per_class": {label: {"precision": float(precision[i]),
                              "recall": float(recall[i]), "f1": float(f1[i]),
                              "support": int(support[i])}
                      for i, label in enumerate(labels)},
        "confusion_matrix": matrix.tolist(),
    }


def predict_fasttext(binary: Path, model_file: Path, texts: list[str],
                     working: Path, name: str) -> list[str]:
    path = working / f"{name}.txt"
    path.write_text("\n".join(texts) + "\n", encoding="utf-8", newline="\n")
    process = subprocess.run([str(binary), "predict", str(model_file), str(path)],
                             check=True, capture_output=True, text=True,
                             encoding="utf-8")
    predicted = [line.removeprefix("__label__").strip()
                 for line in process.stdout.splitlines()]
    if len(predicted) != len(texts):
        raise ValueError(f"{name}: predicted {len(predicted)} of {len(texts)} rows")
    return predicted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", choices=("svm", "fasttext"), nargs="+",
                        default=("svm", "fasttext"))
    args = parser.parse_args()
    root = args.project
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection["status"] != "frozen_baseline_selection_before_test_access":
        raise ValueError("Configurations were not frozen before test access")
    train_path = root / "dataset/author_shc/Gujarati_SHC_Train.csv"
    val_path = root / "dataset/author_shc/Gujarati_SHC_Valid.csv"
    test_path = root / "dataset/author_shc/Gujarati_SHC_Test.csv"
    subset_path = root / "implementation/part1_2026-10-18/subsets.json"
    eval_path = root / "implementation/part1_2026-10-18/eval_manifest.json"
    binary = root / "implementation/part3_2026-10-24/fasttext.exe"
    if selection["source_sha256"] != {
        "train": sha256(train_path), "subsets": sha256(subset_path),
        "evaluation_manifest": sha256(eval_path),
        "fasttext_binary": sha256(binary)}:
        raise ValueError("A frozen source file changed")
    manifest = json.loads(eval_path.read_text(encoding="utf-8"))
    if manifest["policy"] != "clean_eval_v1":
        raise ValueError("Unexpected clean evaluation policy")
    if manifest["source_sha256"]["validation"] != sha256(val_path):
        raise ValueError("Validation CSV differs from audit")
    if manifest["source_sha256"]["test"] != sha256(test_path):
        raise ValueError("Test CSV differs from clean evaluation manifest")
    subsets = json.loads(subset_path.read_text(encoding="utf-8"))
    train = pd.read_csv(train_path, encoding="utf-8-sig")
    val = pd.read_csv(val_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    labels = sorted(train["labels"].astype(str).unique())
    clean_val_idx = [int(i) for i in manifest["validation_indices"]]
    clean_test_idx = [int(i) for i in manifest["test_indices"]]
    official_test_idx = [int(i) for i, row in test.iterrows()
                         if pd.notna(row["text"]) and pd.notna(row["labels"])]
    if len(labels) != 10 or len(clean_val_idx) != 3203 or len(clean_test_idx) != 3134:
        raise ValueError("Unexpected class or clean evaluation counts")
    if len(official_test_idx) != 3346 or not set(clean_test_idx).issubset(official_test_idx):
        raise ValueError("Unexpected official test population")
    val_clean = val.iloc[clean_val_idx]
    test_scorable = test.iloc[official_test_idx]
    test_positions = {index: position for position, index in enumerate(official_test_idx)}
    clean_positions = [test_positions[index] for index in clean_test_idx]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for job in selection["jobs"]:
        model_name = job["model"]
        if model_name not in args.models:
            continue
        seed, fraction = job["seed"], job["fraction"]
        stem = f"{model_name}_seed{seed}_budget{round(fraction*100):03d}"
        result_path = args.out_dir / f"{stem}.json"
        if result_path.exists():
            prior = json.loads(result_path.read_text(encoding="utf-8"))
            if prior.get("selection_sha256") != sha256(args.selection):
                raise ValueError(f"Existing result uses another selection: {result_path}")
            print(f"SKIP {stem}", flush=True)
            continue
        print(f"RUN {stem}", flush=True)
        indices = subsets["seeds"][str(seed)][str(fraction)]["indices"]
        if len(indices) != job["training_rows"]:
            raise ValueError(f"Training subset changed: {stem}")
        subset = train.iloc[indices]
        y_train = subset["labels"].astype(str).tolist()
        y_val = val_clean["labels"].astype(str).tolist()
        y_test = test_scorable["labels"].astype(str).tolist()
        config = job["configuration"]
        if model_name == "svm":
            vectorizer = TfidfVectorizer(
                tokenizer=indic_words, token_pattern=None, lowercase=False,
                preprocessor=None, ngram_range=tuple(config["ngrams"]),
                min_df=1, max_features=200_000, sublinear_tf=True)
            x_train = vectorizer.fit_transform(subset["text"].map(sparse_normalize))
            x_val = vectorizer.transform(val_clean["text"].map(sparse_normalize))
            x_test = vectorizer.transform(test_scorable["text"].map(sparse_normalize))
            classifier = LinearSVC(C=config["C"], max_iter=5000,
                                   random_state=seed)
            classifier.fit(x_train, y_train)
            pred_val = classifier.predict(x_val).tolist()
            pred_test = classifier.predict(x_test).tolist()
            work = {"train_sparse_nnz": int(x_train.nnz),
                    "test_sparse_nnz": int(x_test.nnz),
                    "vocabulary_size": len(vectorizer.vocabulary_),
                    "time": "TF-IDF O(T) expected; one-vs-rest LinearSVC O(I*Z*C), solver dependent",
                    "space": "O(Z+V*C)"}
        else:
            with tempfile.TemporaryDirectory(prefix="shc_final_fasttext_",
                                             dir=args.out_dir.resolve()) as tmp:
                workdir = Path(tmp)
                train_txt = workdir / "train.txt"
                prefix = workdir / "model"
                with train_txt.open("w", encoding="utf-8", newline="\n") as handle:
                    for text, label in zip(subset["text"], subset["labels"]):
                        handle.write(f"__label__{label} {fasttext_clean(text)}\n")
                command = [str(binary), "supervised", "-input", str(train_txt),
                           "-output", str(prefix), "-lr", str(config["learning_rate"]),
                           "-epoch", str(config["epochs"]), "-dim", str(config["dimension"]),
                           "-wordNgrams", str(config["word_ngrams"]),
                           "-minn", str(config["character_ngram_min"]),
                           "-maxn", str(config["character_ngram_max"]),
                           "-minCount", "1", "-bucket", str(config["bucket"]),
                           "-loss", config["loss"], "-thread", str(config["thread"]),
                           "-verbose", "0"]
                subprocess.run(command, check=True, capture_output=True, text=True)
                model_file = prefix.with_suffix(".bin")
                pred_val = predict_fasttext(binary, model_file,
                                            val_clean["text"].map(fasttext_clean).tolist(),
                                            workdir, "validation")
                pred_test = predict_fasttext(binary, model_file,
                                             test_scorable["text"].map(fasttext_clean).tolist(),
                                             workdir, "test")
                work = {"trained_model_bytes": model_file.stat().st_size,
                        "time": "O(E*N*(A*d+C*d)), flat softmax",
                        "space": "O((V+K)*d+C*d)"}
        val_f1 = float(f1_score(y_val, pred_val, labels=labels,
                                average="macro", zero_division=0))
        if abs(val_f1 - job["selected_validation_macro_f1"]) > 1e-8:
            raise ValueError(f"Validation score did not replicate: {stem}: {val_f1}")
        clean_gold = [y_test[position] for position in clean_positions]
        clean_pred = [pred_test[position] for position in clean_positions]
        result = {
            "status": "frozen_configuration_held_out_test_evaluation",
            "model": model_name, "seed": seed, "fraction": fraction,
            "training_rows": len(indices), "configuration": config,
            "selection_sha256": sha256(args.selection),
            "source_result_sha256": job["source_result_sha256"],
            "source_test_sha256": sha256(test_path),
            "validation_replication_macro_f1": val_f1,
            "clean_test": metrics(clean_gold, clean_pred, labels),
            "official_scorable_test": metrics(y_test, pred_test, labels),
            "complexity": work,
            "class_order": labels,
        }
        prediction_path = args.out_dir / f"{stem}_predictions.csv"
        with prediction_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["original_test_index", "clean", "gold", "predicted"])
            clean_set = set(clean_test_idx)
            for original_index, gold, guess in zip(official_test_idx, y_test, pred_test):
                writer.writerow([original_index, int(original_index in clean_set), gold, guess])
        result["predictions_sha256"] = sha256(prediction_path)
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"DONE {stem} val={val_f1:.4f} clean_test={result['clean_test']['macro_f1']:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
