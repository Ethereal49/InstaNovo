# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table_5000/candidate_table.parquet`

## Metrics

- split_strategy: spectrum_order
- raw_top1_accuracy: 0.523000
- pointwise_logistic_top1_accuracy: 0.523000
- candidate_set_logistic_top1_accuracy: 0.523000
- candidate_set_hgb_i_l_merged_top1_accuracy: 0.501000
- candidate_set_hgb_tuned_strict_top1_accuracy: 0.519000
- selective_candidate_set_logistic_top1_accuracy: 0.523000
- raw_top1_mrr: 0.551200
- candidate_set_hgb_i_l_merged_mrr: 0.534300
- candidate_set_hgb_tuned_strict_mrr: 0.549167
- strict_recoverable_non_top1: 67
- i_l_merged_recoverable_non_top1: 36
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000
- candidate_set_hgb_i_l_merged_gain_over_raw: -0.022000
- candidate_set_hgb_i_l_merged_mrr_gain_over_raw: -0.016900
- candidate_set_hgb_tuned_strict_gain_over_raw: -0.004000
- candidate_set_hgb_tuned_strict_mrr_gain_over_raw: -0.002033
- selective_candidate_set_gain_over_raw: 0.000000
- selective_threshold: 0.204933673286
- hgb_tuned_strict_params: {'max_iter': 20, 'learning_rate': 0.05, 'max_leaf_nodes': 31, 'min_samples_leaf': 10, 'l2_regularization': 0.1}
- hgb_tuned_strict_rescued_top1: 5
- hgb_tuned_strict_harmed_top1: 9
- hgb_tuned_strict_net_top1_gain: -4

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw_score: True
- candidate_set_hgb_i_l_merged_beats_raw: False
- candidate_set_hgb_i_l_merged_beats_pointwise: False
- candidate_set_hgb_i_l_merged_mrr_gain: -0.016900
- candidate_set_hgb_tuned_strict_beats_raw: False
- candidate_set_hgb_tuned_strict_beats_pointwise: False
- candidate_set_hgb_tuned_strict_mrr_gain: -0.002033
- selective_beats_raw: False
- i_l_merged_has_recoverable_non_top1: True
- ready_for_stage3_calibration: False
- stage2_decision: no-go
- note: Stage 3 is blocked for the formal MVP claim until Stage 2 shows held-out reranking gain over the raw/pointwise baselines.
