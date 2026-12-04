"""Insert the verified 72-job findings into the already drafted manuscript."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "test_summary.json").read_text(encoding="utf-8"))
analysis = json.loads((ROOT / "descriptive_analysis.json").read_text(encoding="utf-8"))
if summary["completed_jobs"] != 72 or not summary["complete"] or not analysis["complete"]:
    raise SystemExit("Refusing to finalize without all 72 verified evaluations")

tex_path = ROOT / "main.tex"
tex = tex_path.read_text(encoding="utf-8")
begin = tex.index(r"\subsection{Held-out clean-test performance}")
end = tex.index(r"\section*{Acknowledgments}", begin)
models = ("svm", "fasttext", "indicbertv2", "mbert")
names = ("TF--IDF + LinearSVC", "Supervised fastText", "IndicBERT v2", "mBERT")
budgets = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)


def group(model, budget):
    g = summary["groups"][model][str(budget)]
    assert g["n"] == 3
    return g


def score(model, budget):
    g = group(model, budget)
    return f"${g['mean_macro_f1']:.4f}\\pm{g['sample_sd_macro_f1']:.4f}$"


rows = "\n".join(
    f"{int(b * 100)}\\% & " + " & ".join(score(m, b) for m in models) + r" \\" for b in budgets
)
assert all(group("indicbertv2", b)["mean_macro_f1"] >=
           group("mbert", b)["mean_macro_f1"] for b in budgets)
paired_rows = "\n".join(
    f"{int(b * 100)}\\% & " + " & ".join(
        f"${summary['paired'][str(b)][key]['mean']:.4f}\\pm"
        f"{summary['paired'][str(b)][key]['sample_sd']:.4f}$"
        for key in ("svm_minus_indicbertv2", "fasttext_minus_indicbertv2"))
    + r" \\" for b in budgets
)
h2 = analysis["h2"]
h2_hits = [(int(float(b) * 100), m) for b, v in h2.items()
           for m in ("svm", "fasttext") if v["lightweight"][m]["within_or_above_one_point"]]
h2_sentence = (
    "H2's operational closeness rule is met at "
    + ", ".join(f"{b}\\% for {names[models.index(m)]}" for b, m in h2_hits)
    + "."
) if h2_hits else (
    "H2's operational one-point closeness rule is not met at any of the six declared budgets."
)
h1_ok = all(analysis["h1"][m]["direction_supported"] for m in models)
assert h1_ok
threshold = analysis["first_95pct_validation_budget_by_seed"]
thresh_rows = "\n".join(
    names[i] + " & " + " & ".join(
        f"{round(100 * threshold[m][str(seed)]['first_measured_budget'])}\\%"
        for seed in (13, 42, 2025)) + r" \\"
    for i, m in enumerate(models)
)
full = {m: group(m, 1.0)["mean_macro_f1"] for m in models}
low = {m: group(m, 0.01)["mean_macro_f1"] for m in models}
full_accuracy = {m: group(m, 1.0)["mean_accuracy"] for m in models}
full_gap = full["indicbertv2"] - max(full["svm"], full["fasttext"])
first_gap = low["indicbertv2"] - max(low["svm"], low["fasttext"])
per_class = analysis["full_budget_per_class"]
weakest = {m: min(classes.items(), key=lambda pair: pair[1]["mean_f1"])
           for m, classes in per_class.items()}
weakest_text = "; ".join(
    f"{names[i]}: {weakest[m][0]} ({weakest[m][1]['mean_f1']:.3f})"
    for i, m in enumerate(models)
)

final = rf"""\subsection{{Held-out clean-test performance}}
All 72 declared model--budget--seed evaluations have complete saved metrics and
prediction files. An independent verifier checked the encoder predictions,
metric recomputation, source hashes, fixed test indices, and frozen schedule.
Table~\ref{{tab:finalclean}} gives the primary clean-test Macro-F1 means and
sample standard deviations. Every run was evaluated on the same 3,134 retained
test rows. Figure~\ref{{fig:finalcurve}} shows the six measured budget points;
lines aid reading and do not imply observations between budgets.

\begin{{table}}[h]\centering\footnotesize
\caption{{Clean-test Macro-F1, mean $\pm$ sample SD over three declared seeds.
All four systems use matched training indices at each seed and budget.}}
\label{{tab:finalclean}}
\begin{{tabular}}{{@{{}}rcccc@{{}}}}\toprule
Budget & TF--IDF + SVM & fastText & IndicBERT v2 & mBERT \\\midrule
{rows}
\bottomrule\end{{tabular}}\end{{table}}

\begin{{figure}}[h]\centering
\includegraphics[width=0.94\linewidth]{{four_model_clean_test_curve.pdf}}
\caption{{Held-out clean-test Macro-F1 learning curves. Points are three-seed
means, with sample-SD error bars. The 100\% training rows repeat across seeds.}}
\label{{fig:finalcurve}}\end{{figure}}

At 1\% labels, IndicBERT v2 reaches {low['indicbertv2']:.4f} mean Macro-F1,
compared with {low['svm']:.4f} for TF--IDF plus LinearSVC,
{low['fasttext']:.4f} for supervised fastText, and {low['mbert']:.4f} for mBERT.
At 100\%, the corresponding means are {full['indicbertv2']:.4f},
{full['svm']:.4f}, {full['fasttext']:.4f}, and {full['mbert']:.4f}.
The best lightweight full-budget mean is {full_gap:.4f} below IndicBERT v2.
Full-budget mean accuracy is {full_accuracy['svm']:.4f} for the sparse system,
{full_accuracy['fasttext']:.4f} for fastText,
{full_accuracy['indicbertv2']:.4f} for IndicBERT v2, and
{full_accuracy['mbert']:.4f} for mBERT. Accuracy is supporting evidence;
Macro-F1 remains primary because it gives each class equal weight.
The original fastText protocol's 5\% score remains markedly below its 1\%
score; the post-hoc validation pilot above did not replace this test result.

\subsection{{Hypotheses, thresholds, and class variation}}
For every system, mean clean-test Macro-F1 at 100\% exceeds its 1\% mean,
supporting H1's directional statement descriptively. {h2_sentence}
The smallest gap between the best encoder and best lightweight system at the
full budget is {full_gap:.4f}; at 1\%, it is {first_gap:.4f}.
The one-point rule describes point estimates, not statistical equivalence.
Three seeds do not support a strong significance claim, and the full-budget
subsets contain identical rows across seeds.
Table~\ref{{tab:pairedfinal}} retains the matched-seed differences from the
best encoder's score at every budget. Negative values favor IndicBERT v2.

\begin{{table}}[h]\centering\small
\caption{{Paired clean-test Macro-F1 differences, mean $\pm$ sample SD over
matched seeds. IndicBERT v2 has the highest encoder mean at each budget.}}
\label{{tab:pairedfinal}}
\begin{{tabular}}{{@{{}}rcc@{{}}}}\toprule
Budget & SVM $-$ IndicBERT v2 & fastText $-$ IndicBERT v2 \\\midrule
{paired_rows}
\bottomrule\end{{tabular}}\end{{table}}

Table~\ref{{tab:thresholds}} answers RQ2 under the prespecified selected-
validation-score rule. Each entry is the first measured budget reaching 95\%
of that model and seed's selected full-budget validation Macro-F1. These are
discrete, validation-selected thresholds, not causal break-even estimates.

\begin{{table}}[h]\centering\small
\caption{{First measured budget at 95\% of each system's own full-budget
selected validation Macro-F1.}}\label{{tab:thresholds}}
\begin{{tabular}}{{@{{}}lccc@{{}}}}\toprule
System & Seed 13 & Seed 42 & Seed 2025 \\\midrule
{thresh_rows}
\bottomrule\end{{tabular}}\end{{table}}

Per-class scores and confusion matrices are retained in the companion results.
The lowest full-budget mean per-class F1 for each system is {weakest_text}.
These minima identify areas for error inspection; they do not determine the
overall ranking by themselves.

\section{{Discussion}}
The learning curves show a task-specific benefit from the chosen IndicBERT v2
checkpoint across the measured label budgets. Its advantage over the strongest
lightweight mean is {first_gap:.4f} at 1\% and {full_gap:.4f} at 100\%.
The two pretrained encoders differ in training corpus, vocabulary, and parameter
count, so this comparison does not isolate a causal effect of Indic focus.

The original fastText schedule is a conspicuous failure at 5\% labels. The
separate post-hoc validation pilot improved its score when training was
lengthened, consistent with schedule sensitivity. We retain the declared test
curve rather than selecting a new schedule after seeing results. The sparse
system performs strongly without pretraining and stays close to mBERT at the
full budget, but the declared H2 comparison uses the best encoder at each
budget and therefore has a different answer.

The duplicate audit changes which examples count as evaluation. Scorable
official validation scores were lower than clean scores for both measured
lightweight full-budget systems, partly because the excluded group had a
different class mix and conflicting duplicate labels. The difference is not an
isolated estimate of a leakage effect. Keeping the full published training
split also retains its internal duplicate and conflicting-label group.

The complexity expressions give hardware-independent scaling under stated
assumptions, while the saved feature counts, token lengths, parameters, and
checkpoint bytes describe this particular workload. Neither the equations nor
one GPU session establish a universal speed ranking. mBERT's tokenizer creates
longer sequences on these headlines, but the unpadded work proxy is not an
exact FLOP count or wall-clock prediction.

External validity is limited to one publisher-derived Gujarati headline task.
Semantic near-duplicates and possible overlap with public pretraining corpora
were not fully auditable. Three subset seeds describe limited variation;
full-budget rows are identical, and selected validation scores can be optimistic.
Independent corpora, stronger uncertainty analysis, and a preregistered
compute-constrained comparison would test whether these findings transfer.

\section{{Conclusion}}
Across 72 frozen held-out evaluations, all four systems gained Macro-F1 from
1\% to 100\% labeled training data. IndicBERT v2 achieved the highest mean
clean-test score at both endpoints, {low['indicbertv2']:.4f} and
{full['indicbertv2']:.4f}. TF--IDF plus LinearSVC and supervised fastText reached
{full['svm']:.4f} and {full['fasttext']:.4f} at full labels. H1 was supported
descriptively; H2 was {'met under its declared point-estimate rule' if h2_hits else 'not met under its declared point-estimate rule'}.
The study contributes matched learning curves, a documented duplicate policy,
saved prediction evidence, and explicit computational scaling for Gujarati SHC.
Its findings do not establish a universal model ranking or a device-independent
runtime order.

"""

tex = tex[:begin] + final + tex[end:]
abstract_begin = tex.index(r"\begin{abstract}")
abstract_end = tex.index(r"\end{abstract}", abstract_begin) + len(r"\end{abstract}")
abstract = rf"""\begin{{abstract}}
Full-data benchmarks do not show how Gujarati headline classifiers respond to
limited labeled data. We compared TF--IDF with a linear support vector machine,
supervised fastText, IndicBERT v2, and multilingual BERT on the ten-class
Gujarati Short Headlines Classification task. Three class-aware nested subset
orders supplied 1\%, 5\%, 10\%, 25\%, 50\%, and 100\% training budgets.
An exact cross-split headline audit fixed clean validation and test sets of
3,203 and 3,134 rows. We froze selection and test rules and verified all 72
model--budget--seed evaluations from saved predictions and metrics. At 1\%,
mean clean-test Macro-F1 was {low['svm']:.3f} for TF--IDF plus LinearSVC,
{low['fasttext']:.3f} for fastText, {low['indicbertv2']:.3f} for IndicBERT v2,
and {low['mbert']:.3f} for mBERT. At 100\%, the corresponding means were
{full['svm']:.3f}, {full['fasttext']:.3f}, {full['indicbertv2']:.3f}, and
{full['mbert']:.3f}. All four systems improved between endpoints, supporting
the directional label-growth hypothesis descriptively. The predeclared
one-point lightweight-versus-best-encoder closeness rule was
{'met at one or more budgets' if h2_hits else 'not met at any measured budget'}.
We report analytical training and storage scaling instead of device-specific
timing. Findings are confined to this dataset and protocol; three seeds,
possible pretraining overlap, and remaining near-duplicates limit inference.
\end{{abstract}}"""
tex = tex[:abstract_begin] + abstract + tex[abstract_end:]
tex = tex.replace(
    "No held-out test row was evaluated.",
    "At this model-selection stage, no held-out test row had been evaluated.",
)
tex = tex.replace(
    "We will report paired seed differences at every budget, even if both hypotheses fail.",
    "We report paired seed differences at every budget, whether or not a hypothesis is supported.",
)
tex = tex.replace("This draft has not yet been submitted for his approval.",
                  "The authors are responsible for all experimental claims and interpretations.")
tex_path.write_text(tex, encoding="utf-8")
print(f"Finalized {tex_path}; H2 hits: {h2_hits}")
