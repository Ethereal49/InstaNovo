from pathlib import Path

import polars as pl
import pytest

from research.calibnovo.eval.oracle_gap import compute_oracle_gap
from research.calibnovo.scripts.stage1_oracle_gap import run_stage1_oracle_gap


def test_oracle_gap_measures_recoverable_non_top1_candidates() -> None:
    table = pl.DataFrame(
        {
            "spectrum_id": ["scan-1", "scan-1", "scan-2", "scan-2", "scan-3", "scan-3"],
            "candidate_rank": [1, 2, 1, 2, 1, 2],
            "y_correct": [0, 1, 1, 0, 0, 0],
        }
    )

    metrics, rank_distribution = compute_oracle_gap(table)

    assert metrics["num_spectra"] == 3
    assert metrics["raw_top1_accuracy"] == pytest.approx(1 / 3)
    assert metrics["top3_oracle_recall"] == pytest.approx(2 / 3)
    assert metrics["top5_oracle_recall"] == pytest.approx(2 / 3)
    assert metrics["top10_oracle_recall"] == pytest.approx(2 / 3)
    assert metrics["oracle_gap"] == pytest.approx(1 / 3)
    assert rank_distribution.to_dicts() == [
        {"correct_candidate_rank": 1, "num_spectra": 1},
        {"correct_candidate_rank": 2, "num_spectra": 1},
    ]


def test_stage1_script_writes_metrics_distribution_and_report(tmp_path: Path) -> None:
    table_path = tmp_path / "candidate_table.parquet"
    output_dir = tmp_path / "stage1_oracle_gap"
    pl.DataFrame(
        {
            "spectrum_id": ["scan-1", "scan-1", "scan-2", "scan-2"],
            "candidate_rank": [1, 2, 1, 2],
            "y_correct": [0, 1, 1, 0],
        }
    ).write_parquet(table_path)

    run_stage1_oracle_gap(table_path, output_dir)

    assert (output_dir / "oracle_metrics.json").exists()
    assert (output_dir / "correct_rank_distribution.csv").exists()
    assert "go/no-go" in (output_dir / "report.md").read_text()
    assert "command=" in (output_dir / "run.log").read_text()
