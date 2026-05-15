from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_stage0_candidate_table(input_path: Path, output_dir: Path) -> None:
    """Build Stage 0 candidate table artifacts from an InstaNovo prediction output file."""
    from research.calibnovo.data.normalize_model_outputs import normalize_instanovo_topk_output

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = _read_predictions(input_path)
    candidate_table, manifest = normalize_instanovo_topk_output(predictions)

    candidate_table.write_parquet(output_dir / "candidate_table.parquet")
    manifest.write_csv(output_dir / "data_manifest.csv")
    _write_report(output_dir / "report.md", input_path, candidate_table, manifest)
    _write_issues(output_dir / "issues.md", manifest)
    _write_run_log(output_dir / "run.log", input_path, output_dir, candidate_table)


def _read_predictions(input_path: Path) -> pl.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(input_path)
    if suffix == ".parquet":
        return pl.read_parquet(input_path)
    raise ValueError(f"unsupported prediction output format: {input_path}")


def _write_report(path: Path, input_path: Path, candidate_table: pl.DataFrame, manifest: pl.DataFrame) -> None:
    num_spectra = candidate_table.select(pl.col("spectrum_id").n_unique()).item()
    missing_fields = manifest.filter(pl.col("status") == "missing").select(["field", "num_nulls"]).to_dicts()
    project_id_note = _manifest_note(manifest, "project_id")
    path.write_text(
        "\n".join(
            [
                "# Stage 0 Candidate Table Report",
                "",
                "## Input",
                "",
                f"- prediction_output: `{input_path}`",
                "",
                "## Outputs",
                "",
                "- `candidate_table.parquet`",
                "- `data_manifest.csv`",
                "",
                "## Summary",
                "",
                f"- num_spectra: {num_spectra}",
                f"- num_candidates: {candidate_table.height}",
                f"- missing_fields: {_format_missing_fields(missing_fields)}",
                f"- duplicate spectrum/rank pairs: {_count_duplicate_ranks(candidate_table)}",
                f"- null reference_sequence: {candidate_table['reference_sequence'].null_count()}",
                f"- null candidate_sequence: {candidate_table['candidate_sequence'].null_count()}",
                f"- project_id: {project_id_note}",
                "",
            ]
        )
    )


def _write_issues(path: Path, manifest: pl.DataFrame) -> None:
    missing_fields = manifest.filter(pl.col("status") == "missing")["field"].to_list()
    project_id_note = _manifest_note(manifest, "project_id")
    project_id_is_fallback = "fallback" in project_id_note
    if not missing_fields and not project_id_is_fallback:
        path.write_text("# Stage 0 Issues\n\n## Open\n\n- None recorded for this run.\n")
        return

    lines = ["# Stage 0 Issues", "", "## Open", ""]
    lines.extend(f"- `{field}` is missing in at least one candidate and was kept as explicit null." for field in missing_fields)
    if project_id_is_fallback:
        lines.append(
            "- `project_id` falls back to `experiment_name` / `run_id`; project-disjoint evaluation is not valid until true project metadata exists."
        )
    path.write_text("\n".join(lines) + "\n")


def _write_run_log(path: Path, input_path: Path, output_dir: Path, candidate_table: pl.DataFrame) -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    path.write_text(
        "\n".join(
            [
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                f"git_commit={git_commit}",
                "stage=stage0_candidate_table",
                f"command=python research/calibnovo/scripts/stage0_candidate_table.py --input-path {input_path} --output-dir {output_dir}",
                f"num_candidates={candidate_table.height}",
                "",
            ]
        )
    )


def _format_missing_fields(missing_fields: list[dict[str, object]]) -> str:
    if not missing_fields:
        return "none"
    return ", ".join(f"{row['field']} ({row['num_nulls']} nulls)" for row in missing_fields)


def _count_duplicate_ranks(candidate_table: pl.DataFrame) -> int:
    return int(candidate_table.group_by(["spectrum_id", "candidate_rank"]).len().filter(pl.col("len") > 1).height)


def _manifest_note(manifest: pl.DataFrame, field: str) -> str:
    values = manifest.filter(pl.col("field") == field)["notes"].to_list()
    return str(values[0]) if values else "not recorded"


def main() -> None:
    """Parse CLI arguments and run Stage 0 artifact generation."""
    parser = argparse.ArgumentParser(description="Build CalibNovo Stage 0 candidate table artifacts.")
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_stage0_candidate_table(args.input_path, args.output_dir)


if __name__ == "__main__":
    main()
