# Stage 2 Issues

## Open

- Current split is peptide-disjoint by `reference_sequence`; hash split is stable, order split should be treated as diagnostic only.
- The shallow sklearn histogram-gradient boosting baseline uses only existing project dependencies. LightGBM / XGBoost remain intentionally unimplemented to avoid adding dependency and reproducibility risk before this small-sample signal is validated.
- The tuned strict HGB baseline selects hyperparameters on the calibration split only; held-out test remains untouched by model selection.
- The 5000-spectrum split still has recoverable non-top1 candidates (strict=124, I/L-merged=48).
- The held-out gain is small (top1_gain=0.010292, mrr_gain=0.006832); stage2_decision=passed.
