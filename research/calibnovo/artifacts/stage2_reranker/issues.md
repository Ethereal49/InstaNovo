# Stage 2 Issues

## Open

- LightGBM / XGBoost baseline is not implemented in this cheap first pass.
- Current split is deterministic by spectrum order; larger runs should use explicit train/validation/test split files.
- Candidate-set logistic does not beat raw top-1 on the 100-spectrum run, so Stage 3 calibration is not justified yet.
