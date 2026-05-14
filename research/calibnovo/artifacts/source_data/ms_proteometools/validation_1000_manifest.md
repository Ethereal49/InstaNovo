# ms_proteometools subset manifest

- repo_id: `InstaDeepAI/ms_proteometools`
- split: `validation`
- rows: 1000
- method: Hugging Face datasets streaming `.take(1000)`
- created_at: 2026-05-14 15:16:48 CST
- output: `research/calibnovo/artifacts/source_data/ms_proteometools/validation_1000.parquet`
- columns: experiment_name, evidence_index, scan_number, sequence, modified_sequence, precursor_mz, precursor_recalibrated_mz, precursor_mass, precursor_charge, retention_time, mz_array, intensity_array
