from __future__ import annotations

from typing import Any

import polars as pl

SEQUENCE_FEATURE_COLUMNS = [
    "edit_distance_to_top1",
    "edit_distance_to_best_mass",
    "min_edit_distance_to_other",
    "mean_edit_distance_to_other",
    "mass_error_delta_to_top1",
    "mass_error_delta_to_best",
    "is_top1_sequence",
    "is_best_mass_sequence",
]


def add_sequence_features(table: pl.DataFrame) -> pl.DataFrame:
    """Add sequence disagreement features inside each candidate set."""
    rows: list[dict[str, Any]] = []
    for spectrum in table.partition_by("spectrum_id", maintain_order=True):
        group = spectrum.sort("candidate_rank")
        row_dicts = group.to_dicts()
        top1 = row_dicts[0]
        best_mass = min(row_dicts, key=lambda row: abs(float(row["precursor_mass_error_ppm"])))
        sequences = [str(row["candidate_sequence"]) for row in row_dicts]

        for row in row_dicts:
            sequence = str(row["candidate_sequence"])
            other_distances = [_levenshtein(sequence, other) for other in sequences if other != sequence]
            mass_error = abs(float(row["precursor_mass_error_ppm"]))
            rows.append(
                {
                    "spectrum_id": row["spectrum_id"],
                    "candidate_rank": row["candidate_rank"],
                    "edit_distance_to_top1": _levenshtein(sequence, str(top1["candidate_sequence"])),
                    "edit_distance_to_best_mass": _levenshtein(sequence, str(best_mass["candidate_sequence"])),
                    "min_edit_distance_to_other": min(other_distances) if other_distances else 0,
                    "mean_edit_distance_to_other": sum(other_distances) / len(other_distances) if other_distances else 0.0,
                    "mass_error_delta_to_top1": mass_error - abs(float(top1["precursor_mass_error_ppm"])),
                    "mass_error_delta_to_best": mass_error - abs(float(best_mass["precursor_mass_error_ppm"])),
                    "is_top1_sequence": int(sequence == str(top1["candidate_sequence"])),
                    "is_best_mass_sequence": int(sequence == str(best_mass["candidate_sequence"])),
                }
            )

    features = pl.DataFrame(rows)
    return table.join(features, on=["spectrum_id", "candidate_rank"], how="left")


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left

    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            insert_cost = current[right_index - 1] + 1
            delete_cost = previous[right_index] + 1
            replace_cost = previous[right_index - 1] + int(left_char != right_char)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]
