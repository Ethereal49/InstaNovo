# Stage 2 Reranker Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table_5000/candidate_table.parquet`

## Metrics

- split_strategy: peptide_hash_disjoint
- raw_top1_accuracy: 0.466552
- pointwise_logistic_top1_accuracy: 0.466552
- candidate_set_logistic_top1_accuracy: 0.466552
- candidate_set_hgb_i_l_merged_top1_accuracy: 0.445969
- candidate_set_hgb_tuned_strict_top1_accuracy: 0.476844
- selective_candidate_set_logistic_top1_accuracy: 0.466552
- raw_top1_mrr: 0.509463
- candidate_set_hgb_i_l_merged_mrr: 0.496055
- candidate_set_hgb_tuned_strict_mrr: 0.516295
- strict_recoverable_non_top1: 124
- i_l_merged_recoverable_non_top1: 48
- pointwise_gain_over_raw: 0.000000
- candidate_set_gain_over_raw: 0.000000
- candidate_set_hgb_i_l_merged_gain_over_raw: -0.020583
- candidate_set_hgb_i_l_merged_mrr_gain_over_raw: -0.013408
- candidate_set_hgb_tuned_strict_gain_over_raw: 0.010292
- candidate_set_hgb_tuned_strict_mrr_gain_over_raw: 0.006832
- selective_candidate_set_gain_over_raw: 0.000000
- selective_threshold: 0.090527830513
- hgb_tuned_strict_params: {'max_iter': 200, 'learning_rate': 0.05, 'max_leaf_nodes': 31, 'min_samples_leaf': 10, 'l2_regularization': 1.0}
- hgb_tuned_strict_rescued_top1: 33
- hgb_tuned_strict_harmed_top1: 21
- hgb_tuned_strict_net_top1_gain: 12

## judgment

- candidate_set_beats_pointwise: False
- candidate_set_beats_raw_score: True
- candidate_set_hgb_i_l_merged_beats_raw: False
- candidate_set_hgb_i_l_merged_beats_pointwise: False
- candidate_set_hgb_i_l_merged_mrr_gain: -0.013408
- candidate_set_hgb_tuned_strict_beats_raw: True
- candidate_set_hgb_tuned_strict_beats_pointwise: True
- candidate_set_hgb_tuned_strict_mrr_gain: 0.006832
- selective_beats_raw: False
- i_l_merged_has_recoverable_non_top1: True
- ready_for_stage3_calibration: True
- stage2_decision: passed
- note: Stage 3 can start because the calibration-selected strict HGB reranker improves held-out top-1, MRR, and oracle gap closure, while the I/L-merged audit still has recoverable non-top1 candidates. The gain is modest and must be treated as exploratory.
