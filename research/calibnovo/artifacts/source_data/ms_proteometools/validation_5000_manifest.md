# ms_proteometools subset manifest

- repo_id: `InstaDeepAI/ms_proteometools`
- split: `validation`
- rows: 5000
- method: first 5000 rows from local full validation parquet snapshot
- created_at: 2026-05-15 22:03:21 CST
- source: `research/calibnovo/artifacts/source_data/ms_proteometools/full/data/validation-00000-of-00001-e2c92248063d5aac.parquet`
- output: `research/calibnovo/artifacts/source_data/ms_proteometools/validation_5000.parquet`
- columns: experiment_name, evidence_index, scan_number, sequence, modified_sequence, precursor_mz, precursor_recalibrated_mz, precursor_mass, precursor_charge, retention_time, mz_array, intensity_array
