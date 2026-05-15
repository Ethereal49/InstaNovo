from __future__ import annotations

import polars as pl

REQUIRED_CANDIDATE_FIELDS = (
    "spectrum_id",
    "run_id",
    "project_id",
    "base_model",
    "candidate_rank",
    "candidate_sequence",
    "candidate_score",
    "token_logprob_mean",
    "token_logprob_min",
    "token_logprob_std",
    "precursor_mz",
    "charge",
    "precursor_mass_error_ppm",
    "peptide_length",
    "observed_rt",
    "reference_sequence",
    "y_correct",
)


class CandidateTableValidationError(ValueError):
    """Raised when a candidate table violates the Stage 0 schema contract."""


def validate_candidate_table(table: pl.DataFrame) -> None:
    """Validate the minimum Stage 0 candidate table contract."""
    missing_fields = [field for field in REQUIRED_CANDIDATE_FIELDS if field not in table.columns]
    if missing_fields:
        raise CandidateTableValidationError(f"candidate table missing required fields: {', '.join(missing_fields)}")

    if table.is_empty():
        raise CandidateTableValidationError("candidate table must contain at least one candidate")

    duplicate_ranks = table.group_by(["spectrum_id", "candidate_rank"]).len().filter(pl.col("len") > 1)
    if not duplicate_ranks.is_empty():
        examples = duplicate_ranks.select(["spectrum_id", "candidate_rank"]).head(5).to_dicts()
        raise CandidateTableValidationError(f"candidate_rank must be unique within each spectrum_id; duplicate examples: {examples}")

    null_references = table.filter(pl.col("reference_sequence").is_null())
    if not null_references.is_empty():
        raise CandidateTableValidationError("reference_sequence is required for Stage 0 label traceability")
