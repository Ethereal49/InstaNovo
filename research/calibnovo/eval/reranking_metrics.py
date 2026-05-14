from __future__ import annotations

from typing import Any

import polars as pl


def evaluate_ranking(table: pl.DataFrame, rank_column: str = "candidate_rank") -> dict[str, Any]:
    """Compute top-1 accuracy, MRR, NDCG, and oracle recall for a ranked candidate table."""
    per_spectrum = (
        table.group_by("spectrum_id")
        .agg(
            pl.col(rank_column).filter(pl.col("y_correct") == 1).min().alias("correct_rank"),
            pl.len().alias("candidate_set_size"),
        )
        .with_columns(
            (pl.col("correct_rank") == 1).fill_null(False).alias("top1_success"),
            pl.col("correct_rank").is_not_null().alias("has_correct"),
            (1.0 / pl.col("correct_rank")).fill_null(0.0).alias("reciprocal_rank"),
            (1.0 / (pl.col("correct_rank") + 1).log(base=2)).fill_null(0.0).alias("ndcg"),
        )
    )
    return {
        "num_spectra": per_spectrum.height,
        "num_top1_success": int(per_spectrum["top1_success"].sum()),
        "num_oracle_success": int(per_spectrum["has_correct"].sum()),
        "num_recoverable_non_top1": int((per_spectrum["has_correct"] & ~per_spectrum["top1_success"]).sum()),
        "top1_accuracy": per_spectrum["top1_success"].mean(),
        "mrr": per_spectrum["reciprocal_rank"].mean(),
        "ndcg": per_spectrum["ndcg"].mean(),
        "oracle_recall": per_spectrum["has_correct"].mean(),
    }


def compute_oracle_gap_closure(raw_top1: float, oracle_recall: float, reranked_top1: float) -> float | None:
    """Measure how much of the oracle gap a reranker closes."""
    denominator = oracle_recall - raw_top1
    if denominator <= 0:
        return None
    return (reranked_top1 - raw_top1) / denominator
