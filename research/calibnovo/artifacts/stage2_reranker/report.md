# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`

## Metrics

- raw_top1_accuracy: 0.535000
- pointwise_logistic_top1_accuracy: 0.535000
- candidate_set_logistic_top1_accuracy: 0.535000
- selective_candidate_set_logistic_top1_accuracy: 0.535000
- strict_recoverable_non_top1: 16
- i_l_merged_recoverable_non_top1: 10
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000
- selective_candidate_set_gain_over_raw: 0.000000
- selective_threshold: 1.178372957126

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw_score: True
- selective_beats_raw: False
- i_l_merged_has_recoverable_non_top1: True
- ready_for_stage3_calibration: False
- note: Stage 3 is blocked for the formal MVP claim until Stage 2 shows held-out reranking gain over the raw/pointwise baselines.
