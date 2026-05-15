# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`

## Metrics

- raw_top1_accuracy: 0.535000
- pointwise_logistic_top1_accuracy: 0.535000
- candidate_set_logistic_top1_accuracy: 0.535000
- candidate_set_hgb_i_l_merged_top1_accuracy: 0.540000
- selective_candidate_set_logistic_top1_accuracy: 0.535000
- raw_top1_mrr: 0.568083
- candidate_set_hgb_i_l_merged_mrr: 0.568500
- strict_recoverable_non_top1: 16
- i_l_merged_recoverable_non_top1: 10
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000
- candidate_set_hgb_i_l_merged_gain_over_raw: 0.005000
- candidate_set_hgb_i_l_merged_mrr_gain_over_raw: 0.000417
- selective_candidate_set_gain_over_raw: 0.000000
- selective_threshold: 1.178372957126

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw_score: True
- candidate_set_hgb_i_l_merged_beats_raw: True
- candidate_set_hgb_i_l_merged_beats_pointwise: True
- candidate_set_hgb_i_l_merged_mrr_gain: 0.000417
- selective_beats_raw: False
- i_l_merged_has_recoverable_non_top1: True
- ready_for_stage3_calibration: True
- note: Stage 3 can start because the shallow histogram-gradient boosting reranker trained with I/L-merged labels improves held-out top-1 and MRR, and the I/L-merged audit still has recoverable non-top1 candidates. The gain is small and must be treated as exploratory.
