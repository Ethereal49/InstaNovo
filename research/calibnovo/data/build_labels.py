from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class LabelConfig:
    """Controls peptide matching rules for candidate correctness labels."""

    merge_i_l: bool = False


def build_correctness_labels(table: pl.DataFrame, config: LabelConfig | None = None) -> pl.DataFrame:
    """Add candidate-level y_correct labels without hiding missing references."""
    config = config or LabelConfig()
    required_fields = {"candidate_sequence", "reference_sequence"}
    missing_fields = required_fields.difference(table.columns)
    if missing_fields:
        raise ValueError(f"missing fields for label building: {', '.join(sorted(missing_fields))}")

    if table.filter(pl.col("reference_sequence").is_null()).height > 0:
        raise ValueError("reference_sequence contains null values; missing references must be resolved or recorded explicitly")

    candidate = pl.col("candidate_sequence")
    reference = pl.col("reference_sequence")
    if config.merge_i_l:
        candidate = candidate.str.replace_all("I", "L")
        reference = reference.str.replace_all("I", "L")

    return table.with_columns((candidate == reference).cast(pl.Int8).alias("y_correct"))
