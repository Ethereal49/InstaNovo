# Stage 1 Oracle Gap Report

## Input

- candidate_table: `research/calibnovo/artifacts/stage0_candidate_table/candidate_table.parquet`

## Metrics

- num_spectra: 100
- raw_top1_accuracy: 0.570000
- top3_oracle_recall: 0.650000
- top5_oracle_recall: 0.670000
- top10_oracle_recall: 0.670000
- oracle_gap: 0.100000

## go/no-go

- judgment: provisional go
- rationale: sample size is below 1000 spectra, so this run is evidence for pipeline health rather than a final research decision
