from pathlib import Path

import polars as pl

from research.calibnovo.eval.reranking_metrics import evaluate_ranking
from research.calibnovo.features.build_features import build_candidate_features
from research.calibnovo.scripts.stage2_train_reranker import run_stage2_reranker


def _stage2_fixture() -> pl.DataFrame:
    rows = []
    for index in range(10):
        spectrum_id = f"scan-{index}"
        rows.extend(
            [
                {
                    "spectrum_id": spectrum_id,
                    "run_id": "run-a",
                    "base_model": "instanovo",
                    "candidate_rank": 1,
                    "candidate_sequence": "WRONG",
                    "candidate_score": -0.10,
                    "token_logprob_mean": -0.10,
                    "token_logprob_min": -0.20,
                    "token_logprob_std": 0.01,
                    "precursor_mz": 500.0,
                    "charge": 2,
                    "precursor_mass_error_ppm": 20.0,
                    "peptide_length": 5,
                    "observed_rt": 10.0,
                    "reference_sequence": "RIGHT",
                    "y_correct": 0,
                },
                {
                    "spectrum_id": spectrum_id,
                    "run_id": "run-a",
                    "base_model": "instanovo",
                    "candidate_rank": 2,
                    "candidate_sequence": "RIGHT",
                    "candidate_score": -0.20,
                    "token_logprob_mean": -0.20,
                    "token_logprob_min": -0.30,
                    "token_logprob_std": 0.01,
                    "precursor_mz": 500.0,
                    "charge": 2,
                    "precursor_mass_error_ppm": 0.1,
                    "peptide_length": 5,
                    "observed_rt": 10.0,
                    "reference_sequence": "RIGHT",
                    "y_correct": 1,
                },
            ]
        )
    return pl.DataFrame(rows)


def test_build_candidate_features_adds_pointwise_and_setwise_features() -> None:
    features = build_candidate_features(_stage2_fixture())

    assert "mass_error_abs_ppm" in features.columns
    assert "candidate_score_delta_to_best" in features.columns
    assert "candidate_sequence_fraction" in features.columns
    assert "edit_distance_to_top1" in features.columns
    assert "mass_error_delta_to_best" in features.columns


def test_evaluate_ranking_reports_mrr_and_top1_accuracy() -> None:
    metrics = evaluate_ranking(_stage2_fixture())

    assert metrics["num_spectra"] == 10
    assert metrics["num_top1_success"] == 0
    assert metrics["num_recoverable_non_top1"] == 10
    assert metrics["top1_accuracy"] == 0.0
    assert metrics["mrr"] == 0.5


def test_stage2_script_writes_reranker_artifacts(tmp_path: Path) -> None:
    candidate_table = tmp_path / "candidate_table.parquet"
    output_dir = tmp_path / "stage2"
    _stage2_fixture().write_parquet(candidate_table)

    metrics = run_stage2_reranker(candidate_table, output_dir)

    assert metrics["candidate_set_logistic"]["top1_accuracy"] >= metrics["raw_top1"]["top1_accuracy"]
    assert metrics["selective_candidate_set_logistic"]["top1_accuracy"] >= metrics["raw_top1"]["top1_accuracy"]
    assert "candidate_set_hgb_i_l_merged" in metrics
    assert "label_policy_audit" in metrics
    assert "stage3_gate" in metrics
    assert (output_dir / "features.parquet").exists()
    assert (output_dir / "reranked_candidates.parquet").exists()
    assert (output_dir / "error_audit.csv").exists()
    assert (output_dir / "error_audit.md").exists()
    assert (output_dir / "reranking_metrics.json").exists()
    assert "ready_for_stage3_calibration" in (output_dir / "report.md").read_text()
