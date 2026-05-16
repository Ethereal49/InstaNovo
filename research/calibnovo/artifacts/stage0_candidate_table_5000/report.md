# Stage 0 Candidate Table Report

## Input

- prediction_output: `research/calibnovo/artifacts/stage0_candidate_table_5000/instanovo_predictions.csv`

## Outputs

- `candidate_table.parquet`
- `data_manifest.csv`

## Summary

- num_spectra: 5000
- num_candidates: 25000
- missing_fields: none
- duplicate spectrum/rank pairs: 0
- null reference_sequence: 0
- null candidate_sequence: 0
- project_id: fallback to `experiment_name` / run_id because source metadata has no true project_id; not valid for project-disjoint splitting
