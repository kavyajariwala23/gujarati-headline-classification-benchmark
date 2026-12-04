# Gujarati headline classification: label efficiency and computational scaling

**Research paper:** [Read the final PDF](final_2026_11_17/research/main.pdf) · [LaTeX source](final_2026_11_17/research/main.tex)

This study compares four classifiers for the ten-category Gujarati Short Headlines Classification task: TF–IDF + Linear SVM, supervised fastText trained on the task data, IndicBERT v2, and multilingual BERT (mBERT). We measured how their performance changes when the number of labeled training examples changes, using matched 1%, 5%, 10%, 25%, 50%, and 100% subsets over three seeds (13, 42, 2025).

**Authors:** Tilaksinh Chauhan, Kavya Jariwala, Om Nathani, and Bhargav Panchal · Department of Computer Science and Engineering, Navrachana University · Natural Language Processing (CSE704), 2026.

## Main results

The primary metric is **Macro-F1 on a fixed clean test set of 3,134 headlines**. Values below are means across the three saved runs. All 72 planned model × budget × seed evaluations are present in the [result summary](final_2026_11_17/research/test_summary.json).

| Model | 1% labels | 100% labels |
|---|---:|---:|
| TF–IDF + Linear SVM | 0.569 | 0.906 |
| Supervised fastText | 0.171 | 0.905 |
| IndicBERT v2 | **0.762** | **0.945** |
| mBERT | 0.586 | 0.908 |

All four models improved between the endpoints. IndicBERT v2 had the highest mean at both endpoints. The original fastText protocol dipped at 5% labels; a separately reported validation-only sensitivity check found that longer training greatly improved that setting. That follow-up did **not** replace the frozen test result. The paper provides the complete learning curves, per-class metrics, hypotheses, complexity analysis, and limitations.

## Evaluation design

- The published train split contains **26,472 labeled headlines**. [Saved row-index manifests](final_2026_11_17/implementation/part1_2026-10-18/subsets.json) define nested, approximately class-stratified subsets for each seed. They contain indices, not headline text.
- [The evaluation manifest](final_2026_11_17/implementation/part1_2026-10-18/eval_manifest.json) fixes 3,203 validation and 3,134 test rows after excluding missing records and detected exact normalized headline overlaps. Semantic near-duplicates and possible overlap with the encoders' pretraining corpora remain unaudited.
- Training data alone fit preprocessing. Clean-validation Macro-F1 selected baseline settings and encoder checkpoints. The clean test set supplied the reported held-out scores.
- The research reports analytical time and space complexity with stated assumptions. It does not claim that Big-O notation is a measured runtime or an exact FLOP count.

## Repository map

| Path | Contents |
|---|---|
| [`final_2026_11_17/research/`](final_2026_11_17/research/) | Final paper, figures, summary and descriptive analysis |
| [`final_2026_11_17/implementation/`](final_2026_11_17/implementation/) | Audit, subset generation, training and evaluation code, frozen settings, metrics and prediction records |
| [`implementation/part3_2026-10-24/`](implementation/part3_2026-10-24/) | Original lightweight validation sweep code; downloaded fastText executable is omitted |

The published repository omits the original dataset CSVs, pretrained model weights, presentation files containing student IDs, temporary runtime bundles, and intermediate drafts. Saved result files include labels and predictions but no headline text. The encoder checkpoint paths in metadata refer to the original GPU runtimes; the weights themselves are not archived here.

## Data and quick verification

Obtain the Gujarati SHC CSV splits from the [L3Cube-IndicNews source repository](https://github.com/l3cube-pune/indic-nlp/tree/main/L3Cube-IndicNews). Its repository describes the resources as **CC BY-NC-SA 4.0** and for research use. The paper records the exact source revision and file hashes. Place the files at:

```text
dataset/author_shc/Gujarati_SHC_Train.csv
dataset/author_shc/Gujarati_SHC_Valid.csv
dataset/author_shc/Gujarati_SHC_Test.csv
```

With Python, `pandas`, `numpy`, and `scikit-learn` installed, run the small 1% validation demonstration from the repository root:

```powershell
python final_2026_11_17/implementation/demo_1pct/run_svm_demo.py --project-root .
```

It trains nine TF–IDF + SVM candidates on the saved seed-13 subset and checks that the selected validation Macro-F1 reproduces the frozen **0.554330** result. It does not read test examples. To audit saved encoder predictions and metrics without retraining:

```powershell
python final_2026_11_17/implementation/verify_encoder_results.py --results-dir final_2026_11_17/implementation/encoder_test_results
```

See [the code guide](final_2026_11_17/implementation/README_DEMO_CODE.md) and the paper's methodology for the full GPU training protocol and pinned checkpoint revisions. Reproducing all model fits requires the author dataset, the original fastText implementation, the specified pretrained checkpoints, and a suitable GPU environment.

## Attribution

Dataset: L3Cube-IndicNews, Mirashi et al.; [project and data-use terms](https://github.com/l3cube-pune/indic-nlp). Encoder checkpoints: [IndicBERT v2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only) and [mBERT cased](https://huggingface.co/google-bert/bert-base-multilingual-cased). The paper cites the research and documentation behind each system. Upstream data and model terms remain with their respective owners.

## License

The original software code in this repository is licensed under the [MIT License](LICENSE). The research paper and its text are © 2026 the authors and are provided for reading and citation; they are not covered by the software license. The dataset, pretrained models, and the included third-party fastText license retain their respective upstream terms.
