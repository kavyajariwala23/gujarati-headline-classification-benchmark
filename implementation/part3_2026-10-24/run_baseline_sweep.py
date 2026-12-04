"""Run the pre-specified baseline grid on matched subsets, validation only.

This driver never reads the test CSV. Each child result records the dataset
hash, subset seed, budget, selected hyperparameters, and analytical complexity.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


FRACTIONS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True, help="Primary NLP_Research folder")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", choices=("svm", "fasttext"), nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=(13, 42, 2025))
    p.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS)
    p.add_argument("--fasttext-binary", type=Path)
    p.add_argument("--fasttext-source-revision", default="1142dc4c4ecbc19cc16eee5cdd28472e689267e6")
    a = p.parse_args()
    data = a.project / "dataset" / "author_shc"
    train = data / "Gujarati_SHC_Train.csv"
    validation = data / "Gujarati_SHC_Valid.csv"
    manifests = a.project / "implementation" / "part1_2026-10-18"
    for path in (train, validation, manifests / "subsets.json", manifests / "eval_manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for model in a.models:
        script = Path(__file__).with_name("run_sparse.py" if model == "svm" else "run_fasttext_cli.py")
        for seed in a.seeds:
            for fraction in a.fractions:
                budget = int(round(fraction * 100))
                output = a.out_dir / f"{model}_seed{seed}_budget{budget:03d}.json"
                if output.exists():
                    print(f"EXISTS {output}", flush=True)
                    continue
                cmd = [sys.executable, str(script), "--train", str(train),
                       "--validation", str(validation), "--text-column", "text",
                       "--label-column", "labels", "--subsets", str(manifests / "subsets.json"),
                       "--eval-manifest", str(manifests / "eval_manifest.json"),
                       "--seed", str(seed), "--fraction", str(fraction), "--out", str(output)]
                if model == "fasttext":
                    if a.fasttext_binary is None:
                        raise ValueError("--fasttext-binary is required for fastText runs")
                    cmd += ["--binary", str(a.fasttext_binary),
                            "--source-revision", a.fasttext_source_revision]
                print(f"RUN {model} seed={seed} budget={budget}%", flush=True)
                subprocess.run(cmd, check=True)
                result = json.loads(output.read_text(encoding="utf-8"))
                print(f"DONE {model} seed={seed} budget={budget}% val_MacroF1={result['best']['validation_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
