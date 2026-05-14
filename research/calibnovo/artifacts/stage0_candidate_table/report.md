# Stage 0 Candidate Table Report

## Input

- prediction_output: `research/calibnovo/artifacts/stage0_candidate_table/instanovo_predictions.csv`

## Outputs

- `candidate_table.parquet`
- `data_manifest.csv`

## Summary

- num_spectra: 100
- num_candidates: 500
- missing_fields: precursor_mass_error_ppm (400 nulls)
- duplicate spectrum/rank pairs: 0
- null reference_sequence: 0
- null candidate_sequence: 0
