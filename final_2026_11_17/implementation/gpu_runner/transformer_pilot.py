"""Small, validation-only fine-tuning pilot for pinned Gujarati encoders.

This is an execution scaffold, not a final experiment. It uses one saved
training subset, the fixed clean validation manifest, and no test rows.
Run it only in a Python environment with PyTorch and Transformers installed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import unicodedata
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)


NAMES = {"indicbertv2": "IndicBERTv2", "mbert": "mBERT"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if any("text" not in row or "labels" not in row for row in rows):
        raise ValueError(f"Missing columns in {path}")
    return rows


class EncodedRows(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        encoded = tokenizer(texts, truncation=True, max_length=max_length,
                            padding=False, add_special_tokens=True)
        self.features = [{key: value[i] for key, value in encoded.items()}
                         for i in range(len(texts))]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {**self.features[index], "labels": self.labels[index]}


def classification_metrics(gold: list[int], pred: list[int], names: list[str]) -> dict:
    n = len(names)
    matrix = [[0] * n for _ in range(n)]
    for truth, guess in zip(gold, pred):
        matrix[truth][guess] += 1
    classes = {}
    for i, name in enumerate(names):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        classes[name] = {"precision": precision, "recall": recall,
                         "f1": f1, "support": support}
    return {"macro_f1": sum(item["f1"] for item in classes.values()) / n,
            "accuracy": sum(matrix[i][i] for i in range(n)) / len(gold),
            "per_class": classes, "confusion_matrix": matrix}


@torch.no_grad()
def evaluate(model, loader, device: torch.device, names: list[str]) -> dict:
    model.eval()
    gold, pred = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        gold.extend(batch["labels"].cpu().tolist())
        pred.extend(logits.argmax(dim=-1).cpu().tolist())
    return classification_metrics(gold, pred, names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True,
                        help="Draft 5 tokenizer_audit.json")
    parser.add_argument("--model", choices=tuple(NAMES), required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--fraction", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-best-model", action="store_true")
    parser.add_argument("--run-kind", choices=("exploratory", "scheduled_validation"),
                        default="exploratory")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.micro_batch < 1 or args.eval_batch < 1 or args.grad_accum < 1:
        raise ValueError("Epochs and batch sizes must be positive")

    train_path = args.project / "dataset/author_shc/Gujarati_SHC_Train.csv"
    val_path = args.project / "dataset/author_shc/Gujarati_SHC_Valid.csv"
    manifest_dir = args.project / "implementation/part1_2026-10-18"
    subset_path = manifest_dir / "subsets.json"
    eval_path = manifest_dir / "eval_manifest.json"
    subsets = json.loads(subset_path.read_text(encoding="utf-8"))
    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    if subsets["source_file_sha256"] != sha256(train_path):
        raise ValueError("Training CSV does not match saved subset indices")
    if evaluation["source_sha256"]["validation"] != sha256(val_path):
        raise ValueError("Validation CSV does not match clean evaluation indices")
    selected = subsets["seeds"][str(args.seed)][str(args.fraction)]["indices"]
    all_train = read_rows(train_path)
    train = [all_train[index] for index in selected]
    all_validation = read_rows(val_path)
    validation = [all_validation[index] for index in evaluation["validation_indices"]]
    if any(not row["text"] or not row["labels"] for row in train + validation):
        raise ValueError("Selected rows contain missing text or label")
    class_names = sorted({row["labels"] for row in all_train if row["labels"]})
    if len(class_names) != 10:
        raise ValueError(f"Expected ten classes, found {len(class_names)}")
    label_to_id = {name: i for i, name in enumerate(class_names)}
    if any(row["labels"] not in label_to_id for row in validation):
        raise ValueError("Validation has an unknown class")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit["status"] != "tokenizer_audit_only_no_weights_no_test_access":
        raise ValueError("Unexpected tokenizer audit status")
    max_length = audit["common_length"]
    if max_length is None:
        raise ValueError("No common sequence cap was selected")
    model_info = audit["models"][NAMES[args.model]]
    repo_id, revision = model_info["repo_id"], model_info["revision"]
    # Load the pinned local snapshot. Transformers 4.57.3 otherwise queries the
    # Hub while probing an unrelated tokenizer regex, even in offline mode.
    snapshot = (Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
                / "snapshots" / revision)
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Pinned local checkpoint snapshot is absent: {snapshot}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    # FP32 AdamW minimally needs weights, gradients, and two moment arrays:
    # approximately 16 bytes per trainable parameter, before activations.
    planned_params = model_info["config_derived_parameter_counts"][
        "ten_class_model_parameters_including_pooler"]
    lower_bound_bytes = 16 * planned_params
    if device.type == "cuda" and lower_bound_bytes >= torch.cuda.get_device_properties(0).total_memory:
        raise RuntimeError(
            f"FP32 AdamW parameter/gradient/state lower bound is {lower_bound_bytes:,} "
            "bytes before activations and exceeds this GPU's total memory. "
            "Use a larger accelerator or explicitly change the training protocol."
        )

    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True,
                                              local_files_only=True)
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        snapshot, num_labels=10, local_files_only=True,
        id2label={i: name for i, name in enumerate(class_names)},
        label2id=label_to_id, output_loading_info=True,
    )
    missing_encoder = [key for key in loading_info.get("missing_keys", [])
                       if key.startswith(("bert.embeddings.", "bert.encoder."))]
    if missing_encoder:
        raise RuntimeError(f"Pretrained encoder tensors were not loaded: {missing_encoder[:8]}")
    model.to(device)
    train_set = EncodedRows([normalize(row["text"]) for row in train],
                            [label_to_id[row["labels"]] for row in train],
                            tokenizer, max_length)
    val_set = EncodedRows([normalize(row["text"]) for row in validation],
                          [label_to_id[row["labels"]] for row in validation],
                          tokenizer, max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True,
                                       return_tensors="pt")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.micro_batch, shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.eval_batch,
                            shuffle=False, collate_fn=collator, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=0.01)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = args.epochs * updates_per_epoch
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(0.1 * total_updates),
        num_training_steps=total_updates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch_index, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            remaining = len(train_loader) - (batch_index // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, remaining)
            loss = model(**batch).loss
            (loss / group_size).backward()
            losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(train_loader):
                print(f"epoch={epoch} training_batch={batch_index + 1}/{len(train_loader)}",
                      flush=True)
            if (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(model, val_loader, device, class_names)
        record = {"epoch": epoch, "mean_training_loss": sum(losses) / len(losses),
                  "validation": metrics}
        history.append(record)
        # Preserve completed epochs if a long exploratory run is interrupted.
        (args.out_dir / "epoch_progress.json").write_text(
            json.dumps({"status": "incomplete_exploratory_validation_run",
                        "model": args.model, "seed": args.seed,
                        "fraction": args.fraction, "planned_epochs": args.epochs,
                        "history": history}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"epoch={epoch} validation_macro_f1={metrics['macro_f1']:.4f}", flush=True)
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            if args.save_best_model:
                model.save_pretrained(args.out_dir / "best_model", safe_serialization=True)
                tokenizer.save_pretrained(args.out_dir / "best_model")
    loaded_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    output = {
        "status": ("scheduled_transformer_run_validation_only_no_test_access"
                   if args.run_kind == "scheduled_validation"
                   else "exploratory_transformer_pilot_validation_only_no_test_access"),
        "model": args.model, "repo_id": repo_id, "revision": revision,
        "seed": args.seed, "fraction": args.fraction,
        "train_rows": len(train), "clean_validation_rows": len(validation),
        "class_names": class_names,
        "max_length": max_length, "dynamic_padding": True,
        "epochs": args.epochs, "micro_batch": args.micro_batch,
        "eval_batch": args.eval_batch,
        "gradient_accumulation": args.grad_accum,
        "effective_batch_size": args.micro_batch * args.grad_accum,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW, FP32", "device": str(device),
        "torch_version": torch.__version__,
        "loaded_parameters": loaded_parameters,
        "trainable_parameters": trainable_parameters,
        "loading_info": {key: value for key, value in loading_info.items()
                         if key in {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}},
        "source_sha256": {"train": sha256(train_path), "validation": sha256(val_path),
                          "subsets": sha256(subset_path), "evaluation": sha256(eval_path)},
        "complexity": {
            "training_time": "O(E*N*M*(L^2*h+L*h^2)) for dense BERT layers",
            "principal_space": "O(P+B*M*(L*h+H*L^2)), plus FP32 AdamW parameter states",
            "symbols": {"E": args.epochs, "N": len(train),
                        "M": model.config.num_hidden_layers,
                        "L": max_length, "h": model.config.hidden_size,
                        "H": model.config.num_attention_heads,
                        "B": args.micro_batch, "P": loaded_parameters},
            "fp32_adamw_parameter_state_lower_bound_bytes": lower_bound_bytes,
        },
        "history": history,
        "best_epoch": max(history, key=lambda row: row["validation"]["macro_f1"])["epoch"],
        "best_validation_macro_f1": best_score,
        "saved_best_model": bool(args.save_best_model),
    }
    metrics_name = ("validation_metrics.json" if args.run_kind == "scheduled_validation"
                    else "pilot_metrics.json")
    (args.out_dir / metrics_name).write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
