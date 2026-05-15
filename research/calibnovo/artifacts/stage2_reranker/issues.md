# Stage 2 Issues

## Open

- LightGBM / XGBoost baseline is not implemented in this cheap first pass.
- Current train/calibration/test split is deterministic by spectrum order; larger runs should use persisted split files.
- 1000-spectrum split still has recoverable non-top1 candidates (strict=16, I/L-merged=10), but cheap logistic and selective reranking do not improve held-out top-1; this blocks the formal Stage 3 MVP claim.
