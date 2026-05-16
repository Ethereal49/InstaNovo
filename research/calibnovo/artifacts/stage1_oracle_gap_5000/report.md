# Stage 1 Oracle Gap Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table_5000/candidate_table.parquet`

## Metrics

- num_spectra: 5000
- raw_top1_accuracy: 0.463600
- top3_oracle_recall: 0.556600
- top5_oracle_recall: 0.584400
- top10_oracle_recall: 0.584400
- oracle_gap: 0.120800

## go/no-go

- judgment: go
- rationale: Top-K oracle recall improves over raw top-1 on a sufficient sample
