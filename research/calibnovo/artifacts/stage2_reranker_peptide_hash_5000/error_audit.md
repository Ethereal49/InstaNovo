# Stage 2 Error Audit

## Scope

- split: held-out test
- rows: strict and I/L-merged recoverable non-top1 spectra
- strict_rows: 124
- i_l_merged_rows: 48
- hgb_i_l_merged_rows_reranked_to_top1: 3
- hgb_tuned_strict_rows_reranked_to_top1: 49
- hgb_tuned_strict_changed_top1: 247
- hgb_tuned_strict_rescued_top1: 33
- hgb_tuned_strict_harmed_top1: 21
- hgb_tuned_strict_net_top1_gain: 12

## Files

- `error_audit.csv` contains per-spectrum raw top1, correct candidate rank, score margin, mass error, sequence similarity, and reranker scores.

## Interpretation

Recoverable non-top1 candidates exist under both strict and I/L-merged policies. The tuned strict HGB reranker rescues more strict top-1 errors than it harms, but the gain remains modest and should be validated before broad claims.
