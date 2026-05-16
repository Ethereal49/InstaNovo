from pathlib import Path

import polars as pl
import pytest

from research.calibnovo.data.build_candidate_table import CandidateTableValidationError, validate_candidate_table
from research.calibnovo.data.build_labels import LabelConfig, build_correctness_labels
from research.calibnovo.data.normalize_model_outputs import enrich_predictions_with_source_metadata, normalize_instanovo_topk_output
from research.calibnovo.scripts.stage0_candidate_table import run_stage0_candidate_table


def test_candidate_table_requires_unique_rank_per_spectrum() -> None:
    table = pl.DataFrame(
        {
            "spectrum_id": ["scan-1", "scan-1"],
            "run_id": ["run-a", "run-a"],
            "project_id": ["run-a", "run-a"],
            "base_model": ["instanovo", "instanovo"],
            "candidate_rank": [1, 1],
            "candidate_sequence": ["PEPTIDE", "PEPTLDE"],
            "candidate_score": [0.9, 0.8],
            "token_logprob_mean": [-0.1, -0.2],
            "token_logprob_min": [-0.4, -0.5],
            "token_logprob_std": [0.02, 0.03],
            "precursor_mz": [500.0, 500.0],
            "charge": [2, 2],
            "precursor_mass_error_ppm": [1.2, -3.4],
            "peptide_length": [7, 7],
            "observed_rt": [12.5, 12.5],
            "reference_sequence": ["PEPTIDE", "PEPTIDE"],
            "y_correct": [1, 0],
        }
    )

    with pytest.raises(CandidateTableValidationError, match="candidate_rank"):
        validate_candidate_table(table)


def test_candidate_table_missing_required_fields_fails_loudly() -> None:
    table = pl.DataFrame({"spectrum_id": ["scan-1"], "candidate_rank": [1]})

    with pytest.raises(CandidateTableValidationError, match="reference_sequence"):
        validate_candidate_table(table)


def test_build_correctness_labels_keeps_reference_missing_explicit() -> None:
    table = pl.DataFrame(
        {
            "candidate_sequence": ["PEPTIDE"],
            "reference_sequence": [None],
        }
    )

    with pytest.raises(ValueError, match="reference_sequence"):
        build_correctness_labels(table)


def test_build_correctness_labels_can_merge_i_and_l_when_configured() -> None:
    table = pl.DataFrame(
        {
            "candidate_sequence": ["PEPTIDE", "PEPTLDE", "PEPTIDE"],
            "reference_sequence": ["PEPTIDE", "PEPTIDE", "PEPTLDE"],
        }
    )

    strict = build_correctness_labels(table, LabelConfig(merge_i_l=False))
    merged = build_correctness_labels(table, LabelConfig(merge_i_l=True))

    assert strict["y_correct"].to_list() == [1, 0, 0]
    assert merged["y_correct"].to_list() == [1, 1, 1]


def test_normalize_instanovo_topk_output_expands_beams_without_hiding_missing_rt() -> None:
    predictions = pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "spectrum_id": ["scan-1"],
            "targets": ["PEPTIDE"],
            "precursor_mz": [500.2],
            "precursor_charge": [2],
            "instanovo_predictions_beam_0": ["PEPTLDE"],
            "instanovo_log_probabilities_beam_0": [-0.2],
            "instanovo_token_log_probabilities_beam_0": ["[-0.1, -0.2, -0.3]"],
            "instanovo_predictions_beam_1": ["PEPTIDE"],
            "instanovo_log_probabilities_beam_1": [-0.4],
            "instanovo_token_log_probabilities_beam_1": ["[-0.2, -0.4]"],
            "delta_mass_ppm": [1.5],
        }
    )

    table, manifest = normalize_instanovo_topk_output(predictions)

    assert table.select(["spectrum_id", "candidate_rank", "candidate_sequence", "candidate_score", "y_correct"]).to_dicts() == [
        {
            "spectrum_id": "scan-1",
            "candidate_rank": 1,
            "candidate_sequence": "PEPTLDE",
            "candidate_score": -0.2,
            "y_correct": 0,
        },
        {
            "spectrum_id": "scan-1",
            "candidate_rank": 2,
            "candidate_sequence": "PEPTIDE",
            "candidate_score": -0.4,
            "y_correct": 1,
        },
    ]
    assert table["token_logprob_mean"].to_list() == pytest.approx([-0.2, -0.3])
    assert table["token_logprob_min"].to_list() == pytest.approx([-0.3, -0.4])
    assert table["precursor_mass_error_ppm"].null_count() == 0
    assert table["observed_rt"].to_list() == [None, None]
    assert table["project_id"].to_list() == ["run-a", "run-a"]
    assert manifest.filter((pl.col("field") == "observed_rt") & (pl.col("status") == "missing")).height == 1
    assert "fallback" in manifest.filter(pl.col("field") == "project_id")["notes"].item()

    validate_candidate_table(table)


def test_enrich_predictions_with_source_metadata_adds_retention_time(tmp_path: Path) -> None:
    source_path = tmp_path / "source.parquet"
    pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "scan_number": [42],
            "evidence_index": [7],
            "retention_time": [123.4],
            "precursor_mass": [999.1],
        }
    ).write_parquet(source_path)
    predictions = pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "scan_number": [42],
            "evidence_index": [7],
            "spectrum_id": ["run-a:42"],
        }
    )

    enriched = enrich_predictions_with_source_metadata(predictions, source_path)

    assert enriched["observed_rt"].to_list() == [123.4]
    assert enriched["precursor_mass"].to_list() == [999.1]


def test_enrich_predictions_with_source_metadata_adds_targets_when_denovo_output_drops_them(tmp_path: Path) -> None:
    source_path = tmp_path / "source.parquet"
    pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "scan_number": [42],
            "evidence_index": [7],
            "sequence": ["PEPTIDE"],
        }
    ).write_parquet(source_path)
    predictions = pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "scan_number": [42],
            "evidence_index": [7],
            "spectrum_id": ["run-a:42"],
        }
    )

    enriched = enrich_predictions_with_source_metadata(predictions, source_path)

    assert enriched["targets"].to_list() == ["PEPTIDE"]


def test_normalize_instanovo_transformer_predictor_output_uses_native_beam_columns() -> None:
    predictions = pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "spectrum_id": ["scan-1"],
            "targets": ["DDCA"],
            "precursor_mz": [430.2],
            "precursor_charge": [2],
            "predictions_beam_0": ["CADD"],
            "predictions_log_probability_beam_0": [-2.01],
            "predictions_token_log_probabilities_beam_0": ["[-0.5, -0.7]"],
            "predictions_beam_1": ["DDCA"],
            "predictions_log_probability_beam_1": [-2.5],
            "predictions_token_log_probabilities_beam_1": ["[-0.8, -0.9]"],
            "delta_mass_ppm": [3.1],
        }
    )

    table, _ = normalize_instanovo_topk_output(predictions)

    assert table.select(["candidate_rank", "candidate_sequence", "candidate_score", "y_correct"]).to_dicts() == [
        {"candidate_rank": 1, "candidate_sequence": "CADD", "candidate_score": -2.01, "y_correct": 0},
        {"candidate_rank": 2, "candidate_sequence": "DDCA", "candidate_score": -2.5, "y_correct": 1},
    ]


def test_normalize_instanovo_topk_output_uses_evidence_index_to_disambiguate_reused_scan_ids() -> None:
    predictions = pl.DataFrame(
        {
            "experiment_name": ["run-a", "run-a"],
            "scan_number": [42, 42],
            "evidence_index": [7, 8],
            "spectrum_id": ["run-a:42", "run-a:42"],
            "targets": ["PEPTIDE", "AAAA"],
            "precursor_mz": [500.2, 600.2],
            "precursor_charge": [2, 2],
            "predictions_beam_0": ["PEPTIDE", "AAAA"],
            "predictions_log_probability_beam_0": [-2.01, -2.02],
            "predictions_token_log_probabilities_beam_0": ["[-0.5, -0.7]", "[-0.5, -0.7]"],
        }
    )

    table, _ = normalize_instanovo_topk_output(predictions)

    assert table.select(["spectrum_id", "candidate_rank"]).to_dicts() == [
        {"spectrum_id": "run-a:42:evidence:7", "candidate_rank": 1},
        {"spectrum_id": "run-a:42:evidence:8", "candidate_rank": 1},
    ]
    validate_candidate_table(table)


def test_stage0_script_writes_candidate_table_manifest_and_logs(tmp_path: Path) -> None:
    input_path = tmp_path / "instanovo_predictions.csv"
    output_dir = tmp_path / "stage0_candidate_table"
    pl.DataFrame(
        {
            "experiment_name": ["run-a"],
            "spectrum_id": ["scan-1"],
            "targets": ["PEPTIDE"],
            "precursor_mz": [500.2],
            "precursor_charge": [2],
            "instanovo_predictions_beam_0": ["PEPTLDE"],
            "instanovo_log_probabilities_beam_0": [-0.2],
            "instanovo_token_log_probabilities_beam_0": ["[-0.1, -0.2, -0.3]"],
            "instanovo_predictions_beam_1": ["PEPTIDE"],
            "instanovo_log_probabilities_beam_1": [-0.4],
            "instanovo_token_log_probabilities_beam_1": ["[-0.2, -0.4]"],
            "delta_mass_ppm": [1.5],
        }
    ).write_csv(input_path)

    run_stage0_candidate_table(input_path, output_dir)

    candidate_table = pl.read_parquet(output_dir / "candidate_table.parquet")
    manifest = pl.read_csv(output_dir / "data_manifest.csv")

    assert candidate_table.height == 2
    assert candidate_table["project_id"].to_list() == ["run-a", "run-a"]
    assert manifest.filter(pl.col("field") == "observed_rt")["status"].item() == "missing"
    assert "fallback" in manifest.filter(pl.col("field") == "project_id")["notes"].item()
    assert "candidate_table.parquet" in (output_dir / "report.md").read_text()
    assert "project_id" in (output_dir / "report.md").read_text()
    assert "project-disjoint" in (output_dir / "issues.md").read_text()
    assert "command=" in (output_dir / "run.log").read_text()
