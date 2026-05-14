from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_stage1_oracle_gap(candidate_table_path: Path, output_dir: Path) -> dict[str, Any]:
    """Run Stage 1 oracle gap analysis and write the required artifacts."""
    from research.calibnovo.eval.oracle_gap import compute_oracle_gap

    output_dir.mkdir(parents=True, exist_ok=True)
    table = pl.read_parquet(candidate_table_path)
    metrics, rank_distribution = compute_oracle_gap(table)

    (output_dir / "oracle_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    rank_distribution.write_csv(output_dir / "correct_rank_distribution.csv")
    _write_report(output_dir / "report.md", candidate_table_path, metrics)
    _write_issues(output_dir / "issues.md")
    _write_run_log(output_dir / "run.log", candidate_table_path, output_dir, metrics)
    return metrics


def _write_report(path: Path, candidate_table_path: Path, metrics: dict[str, Any]) -> None:
    judgment = _judge_oracle_gap(metrics)
    path.write_text(
        "\n".join(
            [
                "# Stage 1 Oracle Gap Report",
                "",
                "## Input",
                "",
                f"- candidate_table: `{candidate_table_path}`",
                "",
                "## Metrics",
                "",
                f"- num_spectra: {metrics['num_spectra']}",
                f"- raw_top1_accuracy: {metrics['raw_top1_accuracy']:.6f}",
                f"- top3_oracle_recall: {metrics['top3_oracle_recall']:.6f}",
                f"- top5_oracle_recall: {metrics['top5_oracle_recall']:.6f}",
                f"- top10_oracle_recall: {metrics['top10_oracle_recall']:.6f}",
                f"- oracle_gap: {metrics['oracle_gap']:.6f}",
                "",
                "## go/no-go",
                "",
                f"- judgment: {judgment}",
                f"- rationale: {_judgment_rationale(metrics)}",
                "",
            ]
        )
    )


def _write_issues(path: Path) -> None:
    path.write_text("# Stage 1 Issues\n\n## Open\n\n- Review go/no-go judgment against real dataset scale and label quality.\n")


def _judge_oracle_gap(metrics: dict[str, Any]) -> str:
    if metrics["oracle_gap"] <= 0 or metrics["top10_oracle_recall"] <= metrics["raw_top1_accuracy"]:
        return "no-go"
    if metrics["num_spectra"] < 1000:
        return "provisional go"
    return "go"


def _judgment_rationale(metrics: dict[str, Any]) -> str:
    if metrics["num_spectra"] < 1000:
        return "sample size is below 1000 spectra, so this run is evidence for pipeline health rather than a final research decision"
    if metrics["oracle_gap"] <= 0:
        return "Top-K oracle recall does not improve over raw top-1"
    return "Top-K oracle recall improves over raw top-1 on a sufficient sample"


def _write_run_log(path: Path, candidate_table_path: Path, output_dir: Path, metrics: dict[str, Any]) -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    path.write_text(
        "\n".join(
            [
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                f"git_commit={git_commit}",
                "stage=stage1_oracle_gap",
                f"command=python research/calibnovo/scripts/stage1_oracle_gap.py --candidate-table {candidate_table_path} --output-dir {output_dir}",
                f"num_spectra={metrics['num_spectra']}",
                f"raw_top1_accuracy={metrics['raw_top1_accuracy']}",
                f"top10_oracle_recall={metrics['top10_oracle_recall']}",
                f"oracle_gap={metrics['oracle_gap']}",
                "",
            ]
        )
    )


def main() -> None:
    """Parse CLI arguments and run Stage 1 oracle gap analysis."""
    parser = argparse.ArgumentParser(description="Run CalibNovo Stage 1 oracle gap analysis.")
    parser.add_argument("--candidate-table", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_stage1_oracle_gap(args.candidate_table, args.output_dir)


if __name__ == "__main__":
    main()
