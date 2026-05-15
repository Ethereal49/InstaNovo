# Stage 2 Issues

## Open

- Current train/calibration/test split is deterministic by spectrum order; larger runs should use persisted split files.
- The shallow sklearn histogram-gradient boosting baseline uses only existing project dependencies. LightGBM / XGBoost remain intentionally unimplemented to avoid adding dependency and reproducibility risk before this small-sample signal is validated.
- The only positive Stage 2 gain comes from training with I/L-merged labels; strict-label logistic and selective logistic remain flat on held-out top-1.
- 1000-spectrum split still has recoverable non-top1 candidates (strict=16, I/L-merged=10).
- The held-out gain is small (top1_gain=0.005000, mrr_gain=0.000417); Stage 3 may start only as exploratory calibration of this reranked score.
