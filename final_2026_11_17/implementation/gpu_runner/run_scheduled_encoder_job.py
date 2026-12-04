"""Run one declared encoder job and bind its output to the schedule hash.

Use --dry-run to inspect the exact command without loading any model.
The full clean-test evaluation is a separate stage after all protocols freeze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--model", choices=("indicbertv2", "mbert"), required=True)
    parser.add_argument("--seed", type=int, choices=(13, 42, 2025), required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-best-model", action="store_true")
    args = parser.parse_args()

    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    if schedule["status"] not in {
        "proposed_encoder_sweep_schedule_no_model_runs_no_test_access",
        "frozen_encoder_sweep_schedule_no_model_runs_no_test_access",
    }:
        raise ValueError("Unknown schedule status")
    train_path = args.project / "dataset/author_shc/Gujarati_SHC_Train.csv"
    subset_path = args.project / "implementation/part1_2026-10-18/subsets.json"
    hashes = schedule["source_sha256"]
    if hashes != {"train_csv": sha256(train_path),
                  "subsets": sha256(subset_path),
                  "tokenizer_audit": sha256(args.audit)}:
        raise ValueError("Training source, subset, or tokenizer audit changed")
    matches = [job for job in schedule["jobs"]
               if job["model"] == args.model and job["seed"] == args.seed
               and job["fraction"] == args.fraction]
    if len(matches) != 1:
        raise ValueError("Expected exactly one matching scheduled job")
    job = matches[0]
    out_dir = args.out_root / (f"{args.model}_seed{args.seed}_"
                                   f"budget{round(args.fraction*100):03d}")
    if (out_dir / "validation_metrics.json").exists():
        raise FileExistsError(f"Completed metrics already exist: {out_dir}")

    command = [sys.executable, str(Path(__file__).with_name("transformer_pilot.py")),
               "--project", str(args.project), "--audit", str(args.audit),
               "--model", args.model, "--seed", str(args.seed),
               "--fraction", str(args.fraction), "--epochs", str(job["epochs"]),
               "--micro-batch", str(job["micro_batch"]),
               "--grad-accum", str(job["gradient_accumulation"]),
               "--eval-batch", "16", "--learning-rate", "2e-5",
               "--device", args.device, "--out-dir", str(out_dir),
               "--run-kind", "scheduled_validation"]
    if args.save_best_model:
        command.append("--save-best-model")
    print(" ".join(command), flush=True)
    if args.dry_run:
        return
    if schedule["status"] != "frozen_encoder_sweep_schedule_no_model_runs_no_test_access":
        raise ValueError("Real jobs require a frozen schedule")
    if not args.save_best_model:
        raise ValueError("Save the selected checkpoint for later held-out evaluation")

    subprocess.run(command, check=True)
    metrics_path = out_dir / "validation_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (metrics["status"] != "scheduled_transformer_run_validation_only_no_test_access"
            or metrics["epochs"] != job["epochs"] or metrics["train_rows"] != job["train_rows"]
            or metrics["loaded_parameters"] != job["parameter_count"]):
        raise RuntimeError("Completed run disagrees with its declared job")
    checkpoint_path = out_dir / "best_model" / "model.safetensors"
    if not checkpoint_path.is_file():
        raise RuntimeError("The selected model checkpoint was not saved")
    metadata = {
        "status": "scheduled_encoder_job_validation_only_no_test_access",
        "schedule_sha256": sha256(args.schedule),
        "job": job,
        "metrics_sha256": sha256(metrics_path),
        "selected_epoch": metrics["best_epoch"],
        "selected_validation_macro_f1": metrics["best_validation_macro_f1"],
        "checkpoint_directory": str(out_dir / "best_model"),
        "checkpoint_sha256": sha256(checkpoint_path),
    }
    (out_dir / "scheduled_job_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_dir / "scheduled_job_metadata.json")


if __name__ == "__main__":
    main()
