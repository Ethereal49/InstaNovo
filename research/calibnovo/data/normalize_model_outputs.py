from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from instanovo.utils.residues import ResidueSet
from research.calibnovo.data.build_candidate_table import REQUIRED_CANDIDATE_FIELDS, validate_candidate_table
from research.calibnovo.data.build_labels import LabelConfig, build_correctness_labels

_BEAM_PATTERN = re.compile(r"^(?P<sequence_prefix>instanovo_predictions|diffusion_predictions|predictions)_beam_(?P<index>\d+)$")
_REPO_ROOT = Path(__file__).resolve().parents[3]

_COLUMN_FAMILIES = {
    "instanovo_predictions": {
        "sequence": "instanovo_predictions",
        "score": "instanovo_log_probabilities",
        "token_logprobs": "instanovo_token_log_probabilities",
    },
    "predictions": {
        "sequence": "predictions",
        "score": "predictions_log_probability",
        "token_logprobs": "predictions_token_log_probabilities",
    },
    "diffusion_predictions": {
        "sequence": "diffusion_predictions",
        "score": "diffusion_log_probabilities",
        "token_logprobs": "diffusion_token_log_probabilities",
    },
}


def normalize_instanovo_topk_output(
    predictions: pl.DataFrame,
    *,
    base_model: str = "instanovo",
    reference_column: str = "targets",
    label_config: LabelConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Expand InstaNovo beam prediction output into the Stage 0 candidate table schema."""
    column_family, beam_indices = _select_column_family(predictions.columns)

    rows: list[dict[str, Any]] = []
    for prediction in predictions.iter_rows(named=True):
        for rank, beam_index in enumerate(beam_indices, start=1):
            candidate_sequence = _candidate_value(prediction, column_family["sequence"], beam_index, fallback="predictions")
            if candidate_sequence is None:
                continue

            token_logprobs = _parse_token_logprobs(
                _candidate_value(
                    prediction,
                    column_family["token_logprobs"],
                    beam_index,
                    fallback="token_log_probs",
                )
            )
            rows.append(
                {
                    "spectrum_id": _candidate_spectrum_id(prediction),
                    "run_id": prediction.get("experiment_name"),
                    "project_id": _project_id(prediction),
                    "base_model": base_model,
                    "candidate_rank": rank,
                    "candidate_sequence": candidate_sequence,
                    "candidate_score": _candidate_value(
                        prediction,
                        column_family["score"],
                        beam_index,
                        fallback="log_probs",
                    ),
                    "token_logprob_mean": _mean(token_logprobs),
                    "token_logprob_min": min(token_logprobs) if token_logprobs else None,
                    "token_logprob_std": _std(token_logprobs),
                    "precursor_mz": prediction.get("precursor_mz"),
                    "charge": prediction.get("precursor_charge"),
                    "precursor_mass_error_ppm": _beam_mass_error(prediction, beam_index),
                    "peptide_length": len(str(candidate_sequence)),
                    "observed_rt": _first_present(prediction, ("observed_rt", "retention_time", "rt")),
                    "reference_sequence": prediction.get(reference_column),
                }
            )

    table = build_correctness_labels(pl.DataFrame(rows), label_config)
    table = _add_computed_mass_errors(table)
    table = table.select(REQUIRED_CANDIDATE_FIELDS)
    validate_candidate_table(table)
    return table, _build_manifest(table, predictions.columns)


def enrich_predictions_with_source_metadata(predictions: pl.DataFrame, source_data_path: Path) -> pl.DataFrame:
    """Attach source metadata needed by CalibNovo without changing InstaNovo internals."""
    source = _read_source_metadata(source_data_path)
    join_keys = [
        key for key in ("spectrum_id", "experiment_name", "scan_number", "evidence_index") if key in predictions.columns and key in source.columns
    ]
    if not join_keys:
        return predictions

    metadata_columns = [column for column in ("observed_rt", "precursor_mass") if column in source.columns and column not in predictions.columns]
    if "targets" not in predictions.columns and "sequence" in source.columns:
        source = source.with_columns(pl.col("sequence").alias("targets"))
        metadata_columns.append("targets")
    if not metadata_columns:
        return predictions

    metadata = source.select([*join_keys, *metadata_columns]).unique(subset=join_keys, keep="first")
    return predictions.join(metadata, on=join_keys, how="left")


def _select_column_family(columns: list[str]) -> tuple[dict[str, str], list[int | None]]:
    beam_indices_by_prefix: dict[str, list[int]] = {}
    for column in columns:
        match = _BEAM_PATTERN.match(column)
        if match:
            beam_indices_by_prefix.setdefault(match.group("sequence_prefix"), []).append(int(match.group("index")))

    for sequence_prefix in ("instanovo_predictions", "predictions", "diffusion_predictions"):
        if sequence_prefix in beam_indices_by_prefix:
            beam_indices: list[int | None] = []
            beam_indices.extend(sorted(beam_indices_by_prefix[sequence_prefix]))
            return _COLUMN_FAMILIES[sequence_prefix], beam_indices

    for sequence_prefix in ("instanovo_predictions", "predictions", "diffusion_predictions"):
        if sequence_prefix in columns:
            return _COLUMN_FAMILIES[sequence_prefix], [None]

    raise ValueError("prediction output does not contain supported InstaNovo prediction columns")


def _candidate_value(row: dict[str, Any], prefix: str, beam_index: int | None, *, fallback: str) -> Any:
    if beam_index is not None:
        return row.get(f"{prefix}_beam_{beam_index}")
    return row.get(fallback) if row.get(fallback) is not None else row.get(prefix)


def _candidate_spectrum_id(row: dict[str, Any]) -> Any:
    spectrum_id = row.get("spectrum_id")
    evidence_index = row.get("evidence_index")
    if spectrum_id is None or evidence_index is None:
        return spectrum_id
    return f"{spectrum_id}:evidence:{evidence_index}"


def _beam_mass_error(row: dict[str, Any], beam_index: int | None) -> Any:
    if beam_index is None:
        return row.get("delta_mass_ppm")
    value = _first_present(row, (f"delta_mass_ppm_beam_{beam_index}", f"mass_error_ppm_beam_{beam_index}"))
    if value is None and beam_index == 0:
        return row.get("delta_mass_ppm")
    return value


def _add_computed_mass_errors(table: pl.DataFrame) -> pl.DataFrame:
    mass_errors = [_compute_candidate_mass_error(row) for row in table.iter_rows(named=True)]
    return table.with_columns(pl.Series("precursor_mass_error_ppm", mass_errors))


def _compute_candidate_mass_error(row: dict[str, Any]) -> float | None:
    precursor_mz = row.get("precursor_mz")
    charge = row.get("charge")
    sequence = row.get("candidate_sequence")
    if precursor_mz is None or charge is None or sequence is None:
        return _optional_float(row.get("precursor_mass_error_ppm"))
    try:
        residue_set = _default_residue_set()
        candidate_mz = residue_set.get_sequence_mass(residue_set.tokenize(str(sequence)), int(charge))
        precursor_mz_value = float(precursor_mz)
        return float((candidate_mz - precursor_mz_value) / precursor_mz_value * 1_000_000.0)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return _optional_float(row.get("precursor_mass_error_ppm"))


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


@lru_cache(maxsize=1)
def _default_residue_set() -> ResidueSet:
    residues_path = _REPO_ROOT / "instanovo" / "configs" / "residues" / "pride_extended.yaml"
    inference_path = _REPO_ROOT / "instanovo" / "configs" / "inference" / "default.yaml"
    residue_config = yaml.safe_load(residues_path.read_text())
    inference_config = yaml.safe_load(inference_path.read_text())
    return ResidueSet(
        residue_masses=residue_config["residues"],
        residue_remapping=inference_config.get("residue_remapping", {}),
    )


def _read_source_metadata(source_data_path: Path) -> pl.DataFrame:
    suffix = source_data_path.suffix.lower()
    if suffix == ".parquet":
        source = pl.read_parquet(source_data_path)
    elif suffix == ".csv":
        source = pl.read_csv(source_data_path)
    else:
        raise ValueError(f"unsupported source metadata format: {source_data_path}")

    columns = [
        column
        for column in (
            "spectrum_id",
            "experiment_name",
            "scan_number",
            "evidence_index",
            "retention_time",
            "precursor_mass",
            "sequence",
            "modified_sequence",
        )
        if column in source.columns
    ]
    source = source.select(columns)
    if "retention_time" in source.columns and "observed_rt" not in source.columns:
        source = source.rename({"retention_time": "observed_rt"})
    return source


def _parse_token_logprobs(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, list):
        return [float(item) for item in value]
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [float(item) for item in parsed]
    raise ValueError(f"unsupported token log probability value: {value!r}")


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _std(values: list[float]) -> float | None:
    if not values:
        return None
    mean = _mean(values)
    if mean is None:
        return None
    return float((sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5)


def _first_present(row: dict[str, Any], columns: tuple[str, ...]) -> Any:
    for column in columns:
        if column in row:
            return row[column]
    return None


def _project_id(row: dict[str, Any]) -> Any:
    return _first_present(row, ("project_id", "project", "dataset_id", "dataset", "experiment_name"))


def _build_manifest(table: pl.DataFrame, source_columns: list[str]) -> pl.DataFrame:
    rows = []
    project_id_note = _project_id_manifest_note(source_columns)
    for field in REQUIRED_CANDIDATE_FIELDS:
        has_nulls = table[field].null_count() > 0
        rows.append(
            {
                "field": field,
                "status": "missing" if has_nulls else "present",
                "num_nulls": table[field].null_count(),
                "notes": project_id_note if field == "project_id" else "field contains explicit nulls from missing source data" if has_nulls else "",
            }
        )
    return pl.DataFrame(rows)


def _project_id_manifest_note(source_columns: list[str]) -> str:
    for column in ("project_id", "project", "dataset_id", "dataset"):
        if column in source_columns:
            return f"derived from source `{column}`"
    return "fallback to `experiment_name` / run_id because source metadata has no true project_id; not valid for project-disjoint splitting"
