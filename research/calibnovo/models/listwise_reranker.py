from __future__ import annotations

import polars as pl


def assign_reranked_rank(table: pl.DataFrame, score_column: str, output_rank_column: str = "reranked_rank") -> pl.DataFrame:
    """Rank candidates within each spectrum by a reranker score column."""
    return table.sort(["spectrum_id", score_column, "candidate_rank"], descending=[False, True, False]).with_columns(
        pl.col(score_column).rank(method="ordinal", descending=True).over("spectrum_id").cast(pl.Int64).alias(output_rank_column)
    )


def add_mass_error_score(table: pl.DataFrame, output_column: str = "mass_error_score") -> pl.DataFrame:
    """Score candidates by mass error when available, falling back to raw candidate score."""
    return table.with_columns(
        pl.when(pl.col("mass_error_missing") == 0)
        .then(-pl.col("mass_error_abs_ppm"))
        .otherwise(pl.col("candidate_score") - 1_000_000.0)
        .alias(output_column)
    )
