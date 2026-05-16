# Stage 2 Hash Split Stability Audit

## Scope

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table_5000/candidate_table.parquet`
- split family: peptide-disjoint hash splits
- model selection: strict-label HGB hyperparameters selected on each calibration split only
- held-out test usage: evaluation only

## Results

| salt | test_spectra | raw_top1 | tuned_hgb_top1 | top1_gain | raw_mrr | tuned_hgb_mrr | mrr_gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 1166 | 0.466552 | 0.476844 | 0.010292 | 0.509463 | 0.516295 | 0.006832 |
| calibnovo-v1 | 958 | 0.397704 | 0.422756 | 0.025052 | 0.445268 | 0.464475 | 0.019207 |
| calibnovo-v2 | 961 | 0.378772 | 0.397503 | 0.018730 | 0.437270 | 0.450243 | 0.012973 |
| calibnovo-v3 | 1052 | 0.421103 | 0.436312 | 0.015209 | 0.479341 | 0.491524 | 0.012183 |
| calibnovo-v4 | 950 | 0.475789 | 0.487368 | 0.011579 | 0.530912 | 0.538035 | 0.007123 |
| calibnovo-v5 | 1112 | 0.504496 | 0.510791 | 0.006295 | 0.547212 | 0.554436 | 0.007224 |

## Judgment

- All checked peptide-disjoint hash splits have positive held-out top-1 gain.
- All checked peptide-disjoint hash splits have non-negative held-out MRR gain.
- The effect is modest but no longer a single-split artifact.
