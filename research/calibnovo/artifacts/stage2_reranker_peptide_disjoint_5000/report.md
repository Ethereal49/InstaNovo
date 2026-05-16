# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table_5000/candidate_table.parquet`

## Metrics

- split_strategy: peptide_disjoint
- raw_top1_accuracy: 0.458333
- pointwise_logistic_top1_accuracy: 0.458333
- candidate_set_logistic_top1_accuracy: 0.458333
- candidate_set_hgb_i_l_merged_top1_accuracy: 0.446181
- candidate_set_hgb_tuned_strict_top1_accuracy: 0.456597
- selective_candidate_set_logistic_top1_accuracy: 0.458333
- raw_top1_mrr: 0.488773
- candidate_set_hgb_i_l_merged_mrr: 0.479543
- candidate_set_hgb_tuned_strict_mrr: 0.487804
- strict_recoverable_non_top1: 83
- i_l_merged_recoverable_non_top1: 38
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000
- candidate_set_hgb_i_l_merged_gain_over_raw: -0.012153
- candidate_set_hgb_i_l_merged_mrr_gain_over_raw: -0.009230
- candidate_set_hgb_tuned_strict_gain_over_raw: -0.001736
- candidate_set_hgb_tuned_strict_mrr_gain_over_raw: -0.000969
- selective_candidate_set_gain_over_raw: 0.000000
- selective_threshold: 0.137416667514
- hgb_tuned_strict_params: {'max_iter': 20, 'learning_rate': 0.05, 'max_leaf_nodes': 15, 'min_samples_leaf': 10, 'l2_regularization': 0.1}
- hgb_tuned_strict_rescued_top1: 4
- hgb_tuned_strict_harmed_top1: 6
- hgb_tuned_strict_net_top1_gain: -2

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw_score: True
- candidate_set_hgb_i_l_merged_beats_raw: False
- candidate_set_hgb_i_l_merged_beats_pointwise: False
- candidate_set_hgb_i_l_merged_mrr_gain: -0.009230
- candidate_set_hgb_tuned_strict_beats_raw: False
- candidate_set_hgb_tuned_strict_beats_pointwise: False
- candidate_set_hgb_tuned_strict_mrr_gain: -0.000969
- selective_beats_raw: False
- i_l_merged_has_recoverable_non_top1: True
- ready_for_stage3_calibration: False
- stage2_decision: no-go
- note: Stage 3 is blocked for the formal MVP claim until Stage 2 shows held-out reranking gain over the raw/pointwise baselines.
