from __future__ import annotations

import polars as pl

CONSENSUS_FEATURE_COLUMNS = [
    "candidate_sequence_count",
    "candidate_sequence_fraction",
]


def add_consensus_features(table: pl.DataFrame) -> pl.DataFrame:
    """Add lightweight consensus features based on repeated sequences within a candidate set."""
    return table.with_columns(
        pl.len().over(["spectrum_id", "candidate_sequence"]).alias("candidate_sequence_count"),
        (pl.len().over(["spectrum_id", "candidate_sequence"]) / pl.len().over("spectrum_id")).alias("candidate_sequence_fraction"),
    )
