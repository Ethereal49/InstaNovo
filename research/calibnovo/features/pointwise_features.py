from __future__ import annotations

import polars as pl

POINTWISE_FEATURE_COLUMNS = [
    "candidate_score",
    "candidate_rank",
    "rank_inverse",
    "token_logprob_mean",
    "token_logprob_min",
    "token_logprob_std",
    "peptide_length",
    "mass_error_abs_ppm",
    "mass_error_missing",
]


def add_pointwise_features(table: pl.DataFrame) -> pl.DataFrame:
    """Add candidate-local features that do not use other candidates in the same spectrum."""
    return table.with_columns(
        (1.0 / pl.col("candidate_rank").cast(pl.Float64)).alias("rank_inverse"),
        pl.min_horizontal(pl.col("precursor_mass_error_ppm").abs(), pl.lit(1000.0)).alias("mass_error_abs_ppm"),
        pl.col("precursor_mass_error_ppm").is_null().cast(pl.Int8).alias("mass_error_missing"),
    )
