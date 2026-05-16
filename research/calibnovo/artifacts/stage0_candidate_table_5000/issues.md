# Stage 0 Issues

## Open

- `project_id` falls back to `experiment_name` / `run_id`; project-disjoint evaluation is not valid until true project metadata exists.

## Resolved During This Run

- Initial 5000-spectrum Stage 0 normalization failed because the denovo prediction CSV dropped `targets`; fixed by enriching missing `targets` from source `sequence` via metadata join.
- After reference recovery, Stage 0 validation found reused scan-level `spectrum_id` values across different `evidence_index` rows; fixed by normalizing candidate-set identifiers to PSM-level `spectrum_id:evidence:<evidence_index>`.
