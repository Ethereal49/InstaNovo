# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`

## Metrics

- raw_top1_accuracy: 0.633333
- pointwise_logistic_top1_accuracy: 0.633333
- candidate_set_logistic_top1_accuracy: 0.633333
- strict_recoverable_non_top1: 1
- i_l_merged_recoverable_non_top1: 0
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw: False
- note: strict-label oracle gap collapses under I/L-merged labeling on this split, so this run does not justify Stage 3.

## interpretation

- Stage 2 is a no-go on the current 100-spectrum run.
- The apparent strict-label reranking headroom is one recoverable spectrum in the test split.
- That recoverable case disappears when I/L-equivalent peptides are treated as the same sequence.
- Calibration should not start until a larger run shows recoverable non-top1 candidates that survive I/L-merged labeling.
