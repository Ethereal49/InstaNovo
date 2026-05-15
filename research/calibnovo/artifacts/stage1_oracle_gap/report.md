# Stage 1 Oracle Gap Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`

## Metrics

- num_spectra: 1000
- raw_top1_accuracy: 0.515000
- top3_oracle_recall: 0.576000
- top5_oracle_recall: 0.595000
- top10_oracle_recall: 0.595000
- oracle_gap: 0.080000

## go/no-go

- judgment: go
- rationale: Top-K oracle recall improves over raw top-1 on a sufficient sample
