# Stage 2 Issues

## Open

- Current split is peptide-disjoint by `reference_sequence`, but still deterministic by row order; formal results should prefer hash split.
- The shallow sklearn histogram-gradient boosting baseline uses only existing project dependencies. LightGBM / XGBoost remain intentionally unimplemented to avoid adding dependency and reproducibility risk before this small-sample signal is validated.
- The tuned strict HGB baseline selects hyperparameters on the calibration split only; held-out test remains untouched by model selection.
- The 5000-spectrum split still has recoverable non-top1 candidates (strict=83, I/L-merged=38).
- The held-out gain is small (top1_gain=-0.001736, mrr_gain=-0.000969); stage2_decision=no-go.
