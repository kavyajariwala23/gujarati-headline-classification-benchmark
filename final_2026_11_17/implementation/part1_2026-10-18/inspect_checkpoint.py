"""Inspect a pinned Hugging Face encoder and count its loaded parameters exactly.

This command downloads model weights. Run once per selected revision after the
environment and the research protocol are frozen. It does not fine-tune.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True, help="Immutable commit SHA, not 'main'")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample-text", default="ગુજરાતી સમાચારનું શીર્ષક")
    a = p.parse_args()
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    config = AutoConfig.from_pretrained(a.model_id, revision=a.revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(a.model_id, revision=a.revision, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(a.model_id, revision=a.revision, trust_remote_code=False)
    encoder_count = sum(int(t.numel()) for t in encoder.parameters())
    del encoder
    classifier = AutoModelForSequenceClassification.from_pretrained(
        a.model_id, revision=a.revision, num_labels=10, trust_remote_code=False
    )
    classifier_count = sum(int(t.numel()) for t in classifier.parameters())
    trainable_count = sum(int(t.numel()) for t in classifier.parameters() if t.requires_grad)
    token_ids = tokenizer(a.sample_text, add_special_tokens=True, truncation=False)["input_ids"]
    result = {
        "model_id": a.model_id,
        "revision": a.revision,
        "architecture": config.model_type,
        "config": {
            name: getattr(config, name, None)
            for name in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                         "intermediate_size", "vocab_size", "max_position_embeddings")
        },
        "tokenizer_vocab_size": len(tokenizer),
        "token_count_for_sample_gujarati_text": len(token_ids),
        "encoder_parameters_loaded": encoder_count,
        "ten_class_model_parameters_loaded": classifier_count,
        "ten_class_model_trainable_parameters": trainable_count,
        "note": "Parameter counts describe this exact loaded revision, not pretraining row counts.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
