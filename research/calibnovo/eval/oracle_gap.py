from __future__ import annotations

from typing import Any

import polars as pl


def compute_oracle_gap(table: pl.DataFrame) -> tuple[dict[str, Any], pl.DataFrame]:
    """Compute raw top-1 accuracy and Top-K oracle recall from a labeled candidate table."""
    required_fields = {"spectrum_id", "candidate_rank", "y_correct"}
    missing_fields = required_fields.difference(table.columns)
    if missing_fields:
        raise ValueError(f"missing fields for oracle gap analysis: {', '.join(sorted(missing_fields))}")

    per_spectrum = (
        table.group_by("spectrum_id")
        .agg(
            pl.when((pl.col("candidate_rank") == 1) & (pl.col("y_correct") == 1)).then(1).otherwise(0).max().alias("raw_top1_success"),
            pl.col("candidate_rank").filter(pl.col("y_correct") == 1).min().alias("correct_candidate_rank"),
        )
        .with_columns(
            pl.col("correct_candidate_rank").is_not_null().alias("has_correct_in_topk"),
            (pl.col("correct_candidate_rank") <= 3).fill_null(False).alias("top3_success"),
            (pl.col("correct_candidate_rank") <= 5).fill_null(False).alias("top5_success"),
            (pl.col("correct_candidate_rank") <= 10).fill_null(False).alias("top10_success"),
        )
    )

    num_spectra = per_spectrum.height
    raw_top1_accuracy = per_spectrum["raw_top1_success"].mean()
    top3_oracle_recall = per_spectrum["top3_success"].mean()
    top5_oracle_recall = per_spectrum["top5_success"].mean()
    top10_oracle_recall = per_spectrum["top10_success"].mean()

    metrics: dict[str, Any] = {
        "num_spectra": num_spectra,
        "raw_top1_accuracy": raw_top1_accuracy,
        "top3_oracle_recall": top3_oracle_recall,
        "top5_oracle_recall": top5_oracle_recall,
        "top10_oracle_recall": top10_oracle_recall,
        "oracle_gap": top10_oracle_recall - raw_top1_accuracy,
    }

    rank_distribution = (
        per_spectrum.filter(pl.col("correct_candidate_rank").is_not_null())
        .group_by("correct_candidate_rank")
        .len(name="num_spectra")
        .sort("correct_candidate_rank")
    )

    return metrics, rank_distribution
