"""Emit symbolic time/space costs and explicit workload proxies, never timings.

Assumptions: linear one-vs-rest SVM with I effective sparse passes; flat softmax
fastText classifier with E epochs; dense BERT-style attention and FFN with E
epochs. Python/library constants, tokenizer work, caching and kernel effects are
not captured by Big-O. Numbers below are scale proxies, not measured FLOPs.
"""

from __future__ import annotations

import argparse
import json


def report(args: argparse.Namespace) -> dict[str, object]:
    n, c, e = args.examples, args.classes, args.epochs
    t, z, v = args.feature_occurrences, args.nnz, args.vocabulary
    l, h, m, heads = args.seq_len, args.hidden, args.layers, args.heads
    d, a, buckets = args.fasttext_dim, args.fasttext_active_features, args.fasttext_buckets
    p, batch = args.parameters, args.batch_size
    if any(x < 0 for x in (n, c, e, t, z, v, l, h, m, heads, d, a, buckets, p, batch)):
        raise ValueError("Workload values must be nonnegative")
    if min(n, c, e, l, h, m, heads, d, batch) == 0:
        raise ValueError("Examples, classes, epochs, sequence length, widths, layers, heads and batch must be positive")
    return {
        "status": "analytical_proxy_not_timing_or_exact_flops",
        "variables": vars(args),
        "tfidf_linear_svm": {
            "training_time": "O(T + I*Z*C), expected token processing plus solver-dependent passes",
            "training_space": "O(Z + V*C), sparse matrix plus one-vs-rest coefficients",
            "inference_time_per_example": "O(z_row*C), after vectorization",
            "proxy_vectorizer_occurrences": t,
            "proxy_svm_nonzero_class_products_per_pass": z * c,
            "solver_passes_known": args.svm_passes > 0,
            "proxy_svm_nonzero_class_products_total_if_passes_known": z * c * args.svm_passes if args.svm_passes > 0 else None,
        },
        "supervised_fasttext": {
            "training_time": "O(E*(A*d + N*C*d)), flat softmax approximation",
            "training_space": "O((V+K)*d + C*d), vocabulary/buckets and output layer",
            "inference_time_per_example": "O(a_row*d + C*d)",
            "proxy_feature_dimension_products": e * a * d if a else None,
            "proxy_output_dimension_products": e * n * c * d,
            "model_parameter_proxy": (v + buckets + c) * d if buckets else None,
        },
        "bert_style_encoder": {
            "training_time": "O(E*N*M*(L^2*h + L*h^2)), dense attention and FFN",
            "training_space": "O(P + B*M*(L*h + H*L^2)); optimizer states multiply P",
            "inference_time_per_example": "O(M*(L^2*h + L*h^2))",
            "proxy_attention_products": e * n * m * l * l * h,
            "proxy_feedforward_products": e * n * m * l * h * h,
            "proxy_activation_elements": batch * m * (l * h + heads * l * l),
            "parameter_count_supplied": p if p else None,
        },
        "limitations": [
            "Different tokenizers can produce different sequence lengths for the same headline.",
            "The two BERT-style encoders have the same asymptotic form; proxies do not rank wall-clock speed.",
            "SVM solver convergence passes are data- and tolerance-dependent.",
            "fastText's hierarchy, buckets and subword settings alter constants and potentially the output term.",
            "Parameter count must be measured from the exact loaded checkpoint, not inferred from a model name.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, required=True)
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--feature-occurrences", type=int, required=True)
    parser.add_argument("--nnz", type=int, required=True)
    parser.add_argument("--vocabulary", type=int, required=True)
    parser.add_argument("--svm-passes", type=int, default=0, help="Zero means unknown; formula keeps I symbolic")
    parser.add_argument("--fasttext-dim", type=int, default=100)
    parser.add_argument("--fasttext-active-features", type=int, default=0)
    parser.add_argument("--fasttext-buckets", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--parameters", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(report(args), indent=2))


if __name__ == "__main__":
    main()
