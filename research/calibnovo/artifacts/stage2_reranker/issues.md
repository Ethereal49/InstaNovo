# Stage 2 Issues

## Open

- LightGBM / XGBoost baseline is not implemented in this cheap first pass.
- Current split is deterministic by spectrum order; larger runs should use explicit train/validation/test split files.
- Strict-label recoverable candidates should be audited under I/L-merged labels before claiming reranking headroom.
