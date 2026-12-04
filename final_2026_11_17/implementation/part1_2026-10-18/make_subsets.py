"""Create nested, approximately stratified training-index orders without copying text."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)


def class_aware_order(labels: list[str], seed: int) -> list[int]:
    """Greedily choose the most underrepresented available class at each prefix."""
    rng = np.random.default_rng(seed)
    pools: dict[str, list[int]] = {}
    for label in sorted(set(labels)):
        idx = np.flatnonzero(np.asarray(labels) == label)
        pools[label] = rng.permutation(idx).astype(int).tolist()
    n = len(labels)
    proportions = {label: len(pool) / n for label, pool in pools.items()}
    used = Counter()
    order: list[int] = []
    for position in range(n):
        available = [label for label, pool in pools.items() if pool]
        chosen = max(available, key=lambda label: (proportions[label] * (position + 1) - used[label], -used[label], label))
        order.append(pools[chosen].pop())
        used[chosen] += 1
    return order


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--label-column", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2025])
    p.add_argument("--fractions", type=float, nargs="+", default=DEFAULT_FRACTIONS)
    a = p.parse_args()
    if sorted(set(a.fractions)) != list(a.fractions) or not all(0 < f <= 1 for f in a.fractions):
        raise ValueError("Fractions must be unique, ascending, and in (0,1]")
    frame = pd.read_csv(a.train, encoding="utf-8-sig")
    if a.label_column not in frame:
        raise ValueError(f"Missing label column: {a.label_column}")
    if frame[a.label_column].isna().any():
        raise ValueError("Missing training labels must be resolved before subset creation")
    labels = frame[a.label_column].astype(str).tolist()
    n = len(labels)
    if n == 0:
        raise ValueError("Training file is empty")
    file_hash = hashlib.sha256(a.train.read_bytes()).hexdigest()
    output: dict[str, object] = {
        "source_file_sha256": file_hash,
        "source_rows": n,
        "label_column": a.label_column,
        "fractions": a.fractions,
        "seeds": {},
        "note": "Indices are zero-based CSV data-row positions, excluding the header. Reuse the same manifest across every model.",
    }
    for seed in a.seeds:
        order = class_aware_order(labels, seed)
        budgets: dict[str, object] = {}
        for fraction in a.fractions:
            k = min(n, max(len(set(labels)), round(n * fraction)))
            indices = order[:k]
            counts = Counter(labels[i] for i in indices)
            budgets[str(fraction)] = {"n": k, "indices": indices, "label_counts": dict(sorted(counts.items()))}
        output["seeds"][str(seed)] = budgets
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "rows": n, "seeds": a.seeds, "fractions": a.fractions}, indent=2))


if __name__ == "__main__":
    main()
