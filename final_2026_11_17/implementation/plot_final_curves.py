"""Render the four frozen clean-test learning curves as a vector PDF."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS = (
    ("svm", "TF--IDF + LinearSVC", "#2b4c7e", "o"),
    ("fasttext", "supervised fastText", "#b05a2a", "s"),
    ("indicbertv2", "IndicBERT v2", "#297a68", "D"),
    ("mbert", "mBERT", "#744f8c", "^"),
)
BUDGETS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--png-output", type=Path,
                    help="Optional high-resolution companion image for slides")
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if not summary["complete"]:
        raise SystemExit(f"Refusing final figure: {summary['completed_jobs']}/72 jobs")

    fig, ax = plt.subplots(figsize=(7.3, 4.2), constrained_layout=True)
    for key, label, color, marker in MODELS:
        groups = [summary["groups"][key][str(b)] for b in BUDGETS]
        if any(g["n"] != 3 for g in groups):
            raise ValueError(f"Incomplete seed group for {key}")
        ax.errorbar(range(6), [g["mean_macro_f1"] for g in groups],
                    yerr=[g["sample_sd_macro_f1"] for g in groups],
                    marker=marker, color=color, label=label, linewidth=1.8,
                    markersize=5, capsize=3)
    ax.set_xticks(range(6), ["1", "5", "10", "25", "50", "100"])
    ax.set_xlabel("Fraction of published training split (%)")
    ax.set_ylabel("Clean-test Macro-F1")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="pdf", metadata={"Title": "Gujarati SHC clean-test learning curves"})
    if args.png_output:
        args.png_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png_output, format="png", dpi=220)
    print(args.output)


if __name__ == "__main__":
    main()
