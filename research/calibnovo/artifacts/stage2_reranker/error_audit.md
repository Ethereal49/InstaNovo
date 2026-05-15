# Stage 2 Error Audit

## Scope

- split: held-out test
- rows: strict and I/L-merged recoverable non-top1 spectra
- strict_rows: 16
- i_l_merged_rows: 10
- hgb_i_l_merged_rows_reranked_to_top1: 2

## Files

- `error_audit.csv` contains per-spectrum raw top1, correct candidate rank, score margin, mass error, sequence similarity, and reranker scores.

## Interpretation

Recoverable non-top1 candidates exist under both strict and I/L-merged policies, but most remain below rank 1 after cheap reranking. The positive held-out signal is therefore small and tied to I/L ambiguity handling rather than a broad rescue pattern.
