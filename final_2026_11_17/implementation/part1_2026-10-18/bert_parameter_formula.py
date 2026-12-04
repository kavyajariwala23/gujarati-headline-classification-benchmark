"""Count standard BERT backbone parameters from an inspected checkpoint config.

This is an architecture count, not a count of pretrained Gujarati examples.
The pooler and task head may be newly initialized when loading an MLM checkpoint.
For the exact tensors loaded from a pinned revision, run inspect_checkpoint.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def counts(config: dict, classes: int = 10) -> dict[str, int]:
    h = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    layers = int(config["num_hidden_layers"])
    vocab = int(config["vocab_size"])
    positions = int(config["max_position_embeddings"])
    token_types = int(config.get("type_vocab_size", 2))

    embeddings = vocab * h + positions * h + token_types * h + 2 * h
    # Q/K/V projections, attention output, and two layer normalizations.
    attention = 4 * (h * h + h) + 2 * h
    feed_forward = (h * intermediate + intermediate) + (intermediate * h + h) + 2 * h
    transformer = layers * (attention + feed_forward)
    pooler = h * h + h
    classifier = h * classes + classes
    return {
        "embedding_parameters": embeddings,
        "transformer_block_parameters": transformer,
        "pooler_parameters": pooler,
        "bert_backbone_parameters_including_pooler": embeddings + transformer + pooler,
        "new_linear_classification_head_parameters": classifier,
        "ten_class_model_parameters_including_pooler": embeddings + transformer + pooler + classifier,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path, help="Downloaded Hugging Face config.json")
    p.add_argument("--classes", type=int, default=10)
    a = p.parse_args()
    config = json.loads(a.config.read_text(encoding="utf-8"))
    if config.get("model_type") != "bert":
        raise ValueError("This formula is for standard BERT only")
    print(json.dumps(counts(config, a.classes), indent=2))


if __name__ == "__main__":
    main()
