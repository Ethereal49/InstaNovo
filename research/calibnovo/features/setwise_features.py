from __future__ import annotations

import polars as pl

SETWISE_FEATURE_COLUMNS = [
    "candidate_score_delta_to_best",
    "candidate_score_set_mean",
    "candidate_score_set_std",
    "candidate_score_gap_to_next",
    "candidate_set_size",
]


def add_setwise_features(table: pl.DataFrame) -> pl.DataFrame:
    """Add features that describe each candidate relative to its Top-K set."""
    return (
        table.sort(["spectrum_id", "candidate_rank"])
        .with_columns(
            pl.col("candidate_score").max().over("spectrum_id").alias("candidate_score_set_best"),
            pl.col("candidate_score").mean().over("spectrum_id").alias("candidate_score_set_mean"),
            pl.col("candidate_score").std().over("spectrum_id").fill_null(0.0).alias("candidate_score_set_std"),
            pl.len().over("spectrum_id").alias("candidate_set_size"),
            pl.col("candidate_score").shift(-1).over("spectrum_id").alias("next_candidate_score"),
        )
        .with_columns(
            (pl.col("candidate_score") - pl.col("candidate_score_set_best")).alias("candidate_score_delta_to_best"),
            (pl.col("candidate_score") - pl.col("next_candidate_score")).fill_null(0.0).alias("candidate_score_gap_to_next"),
        )
        .drop(["candidate_score_set_best", "next_candidate_score"])
    )
