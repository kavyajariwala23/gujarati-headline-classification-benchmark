"""Run frozen IndicBERT v2/mBERT jobs on Colab and evaluate held-out test.

Run in bounded batches with --max-new-jobs. Each completed result is printed
and written to /content/shc_results, then bundled for local download. No test
score changes a remaining job's declared configuration or schedule.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding)

from transformer_pilot import EncodedRows, classification_metrics, normalize, read_rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(model, tokenizer, rows: list[dict], names: list[str], batch_size: int,
             device: torch.device) -> tuple[list[int], list[int]]:
    name_to_id = {name: i for i, name in enumerate(names)}
    data = EncodedRows([normalize(row["text"]) for row in rows],
                       [name_to_id[row["labels"]] for row in rows],
                       tokenizer, 128)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer,
                                                          padding=True,
                                                          return_tensors="pt"))
    gold, pred = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            gold.extend(labels.tolist())
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
    return gold, pred


def make_bundle(results_dir: Path, out_path: Path) -> None:
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(results_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(results_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--runner-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--job-root", type=Path, required=True)
    parser.add_argument("--max-new-jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2025],
                        choices=[13, 42, 2025],
                        help="Run only assigned subset seeds on this accelerator")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--skip-jobs", nargs="*", default=[],
                        help="Previously completed job names to omit on this runtime")
    parser.add_argument("--drop-checkpoint-after-test", action="store_true",
                        help="Copy metrics then remove generated weights to conserve session disk")
    args = parser.parse_args()
    if args.max_new_jobs < 1:
        raise ValueError("max-new-jobs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this sweep")
    schedule_path = args.runner_dir / "encoder_sweep_schedule.json"
    audit_path = args.project / "research/paper_draft_v5_2026-10-28/audit_output/tokenizer_audit.json"
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    if schedule["status"] != "frozen_encoder_sweep_schedule_no_model_runs_no_test_access":
        raise ValueError("Encoder schedule is not frozen")
    test_path = args.project / "dataset/author_shc/Gujarati_SHC_Test.csv"
    eval_path = args.project / "implementation/part1_2026-10-18/eval_manifest.json"
    manifest = json.loads(eval_path.read_text(encoding="utf-8"))
    if manifest["source_sha256"]["test"] != sha256(test_path):
        raise ValueError("Test file differs from clean evaluation manifest")
    test_rows = read_rows(test_path)
    official_idx = [i for i, row in enumerate(test_rows)
                    if row["text"] and row["labels"]]
    clean_idx = [int(i) for i in manifest["test_indices"]]
    if len(official_idx) != 3346 or len(clean_idx) != 3134:
        raise ValueError("Unexpected test population")
    if not set(clean_idx).issubset(official_idx):
        raise ValueError("Clean test indices contain unscorable rows")
    selected_rows = [test_rows[i] for i in official_idx]
    clean_positions = [official_idx.index(i) for i in clean_idx]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.job_root.mkdir(parents=True, exist_ok=True)

    # Preserve the declared ordering: each seed obtains a full learning curve.
    ordered = sorted((j for j in schedule["jobs"] if j["seed"] in args.seeds),
                     key=lambda j: (j["seed"], j["fraction"],
                                    j["model"] != "indicbertv2"))
    new_count = 0
    for job in ordered:
        stem = f"{job['model']}_seed{job['seed']}_budget{round(job['fraction']*100):03d}"
        if stem in args.skip_jobs:
            continue
        output_path = args.results_dir / f"{stem}_test.json"
        if output_path.exists():
            saved = json.loads(output_path.read_text(encoding="utf-8"))
            if saved["schedule_sha256"] != sha256(schedule_path):
                raise ValueError(f"Existing result uses another schedule: {output_path}")
            continue
        if new_count >= args.max_new_jobs:
            break
        print(f"START {stem}", flush=True)
        snapshot_download(repo_id=job["repo_id"], revision=job["revision"],
                          allow_patterns=["config.json", "tokenizer.json",
                                          "tokenizer_config.json", "special_tokens_map.json",
                                          "vocab.txt", "model.safetensors", "pytorch_model.bin"])
        command = [sys.executable, str(args.runner_dir / "run_scheduled_encoder_job.py"),
                   "--schedule", str(schedule_path), "--project", str(args.project),
                   "--audit", str(audit_path), "--model", job["model"],
                   "--seed", str(job["seed"]), "--fraction", str(job["fraction"]),
                   "--device", "cuda", "--out-root", str(args.job_root),
                   "--save-best-model"]
        subprocess.run(command, check=True, cwd=args.runner_dir)
        job_dir = args.job_root / stem
        validation_path = job_dir / "validation_metrics.json"
        metadata_path = job_dir / "scheduled_job_metadata.json"
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if validation["seed"] != job["seed"] or validation["fraction"] != job["fraction"]:
            raise ValueError("Completed validation run differs from declared job")
        names = validation["class_names"]
        checkpoint = job_dir / "best_model"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True).to("cuda")
        gold, pred = classify(model, tokenizer, selected_rows, names, 16,
                              torch.device("cuda"))
        clean_gold = [gold[position] for position in clean_positions]
        clean_pred = [pred[position] for position in clean_positions]
        result = {
            "status": "frozen_encoder_clean_test_evaluation",
            "model": job["model"], "seed": job["seed"],
            "fraction": job["fraction"], "train_rows": job["train_rows"],
            "selected_epoch": metadata["selected_epoch"],
            "selected_validation_macro_f1": metadata["selected_validation_macro_f1"],
            "clean_test": classification_metrics(clean_gold, clean_pred, names),
            "official_scorable_test": classification_metrics(gold, pred, names),
            "class_order": names,
            "schedule_sha256": sha256(schedule_path),
            "validation_metrics_sha256": sha256(validation_path),
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "test_csv_sha256": sha256(test_path),
            "test_rows_clean": len(clean_idx),
            "test_rows_official_scorable": len(official_idx),
            "complexity": validation["complexity"],
        }
        predictions_path = args.results_dir / f"{stem}_predictions.csv"
        clean_set = set(clean_idx)
        with predictions_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["original_test_index", "clean", "gold", "predicted"])
            for original, truth, guess in zip(official_idx, gold, pred):
                writer.writerow([original, int(original in clean_set),
                                 names[truth], names[guess]])
        result["predictions_sha256"] = sha256(predictions_path)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        shutil.copy2(validation_path, args.results_dir / f"{stem}_validation.json")
        shutil.copy2(metadata_path, args.results_dir / f"{stem}_metadata.json")
        print("RESULT", json.dumps({"job": stem,
                                    "macro_f1": result["clean_test"]["macro_f1"],
                                    "accuracy": result["clean_test"]["accuracy"],
                                    "selected_epoch": result["selected_epoch"]}),
              flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        if args.drop_checkpoint_after_test:
            if not checkpoint.resolve().is_relative_to(args.job_root.resolve()):
                raise ValueError("Checkpoint path leaves the generated job root")
            shutil.rmtree(checkpoint)
        new_count += 1
        make_bundle(args.results_dir, args.bundle)
        print(f"BUNDLE {args.bundle} {args.bundle.stat().st_size} bytes", flush=True)
    make_bundle(args.results_dir, args.bundle)
    print(f"COMPLETE_BATCH new_jobs={new_count} total_results="
          f"{len(list(args.results_dir.glob('*_test.json')))} bundle={args.bundle}",
          flush=True)


if __name__ == "__main__":
    main()
