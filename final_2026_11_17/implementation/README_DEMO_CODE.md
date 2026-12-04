# Code to show during the Group 4 demonstration

Run commands from this final project folder. The source dataset remains in the
parent project `dataset/author_shc` folder; result files here contain metrics,
predictions, hashes, and schedules.

| Purpose | File |
|---|---|
| Source audit and clean evaluation manifest | `part1_2026-10-18/audit_dataset.py`, `make_eval_manifest.py`, `eval_manifest.json` |
| Three nested class-aware subset orders | `part1_2026-10-18/make_subsets.py`, `subsets.json` |
| TF-IDF + LinearSVC and supervised fastText held-out scoring | `evaluate_baselines_test.py` |
| Encoder training, checkpoint selection, metrics, and complexity | `gpu_runner/transformer_pilot.py`, `gpu_runner/run_scheduled_encoder_job.py` |
| Frozen 36-job encoder plan | `gpu_runner/encoder_sweep_schedule.json` |
| Separate analytical complexity and BERT parameter formulas | `part1_2026-10-18/complexity.py`, `bert_parameter_formula.py` |
| Independent encoder result verification | `verify_encoder_results.py` |
| Four-model result aggregation and analysis | `summarize_test_results.py`, `analyze_final_results.py` |

The fastest live check is:

```powershell
python implementation/verify_encoder_results.py --results-dir implementation/encoder_test_results
```

Then open `research/test_summary.json` and `research/main.pdf`. The saved
`*_test.json` and `*_predictions.csv` files let the professor inspect a single
run without retraining a transformer during the 20-minute slot.

The Big-O work and space formulas state assumptions. They are not exact
hardware-independent FLOP counts or timing measurements.
