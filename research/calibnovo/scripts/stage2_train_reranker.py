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

from research.calibnovo.eval.reranking_metrics import compute_oracle_gap_closure, evaluate_ranking  # noqa: E402
from research.calibnovo.features.build_features import (  # noqa: E402
    CANDIDATE_SET_MODEL_FEATURES,
    POINTWISE_MODEL_FEATURES,
    build_candidate_features,
)
from research.calibnovo.models.listwise_reranker import add_mass_error_score, assign_reranked_rank  # noqa: E402
from research.calibnovo.models.pointwise_baselines import fit_logistic_reranker, score_with_model  # noqa: E402


def run_stage2_reranker(candidate_table_path: Path, output_dir: Path, *, train_fraction: float = 0.7) -> dict[str, Any]:
    """Train cheap reranking baselines and write Stage 2 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_table = pl.read_parquet(candidate_table_path)
    features = _assign_split(build_candidate_features(candidate_table), train_fraction)
    features.write_parquet(output_dir / "features.parquet")

    train = features.filter(pl.col("split") == "train")
    test = features.filter(pl.col("split") == "test")
    if train.is_empty() or test.is_empty():
        raise ValueError("Stage 2 requires non-empty train and test splits")

    scored = add_mass_error_score(features)
    pointwise_model = fit_logistic_reranker(train, POINTWISE_MODEL_FEATURES)
    setwise_model = fit_logistic_reranker(train, CANDIDATE_SET_MODEL_FEATURES)
    scored = score_with_model(scored, pointwise_model, "pointwise_logistic_score")
    scored = score_with_model(scored, setwise_model, "candidate_set_logistic_score")

    reranked = _add_all_ranks(scored)
    reranked.write_parquet(output_dir / "reranked_candidates.parquet")

    metrics = _build_metrics(reranked.filter(pl.col("split") == "test"))
    (output_dir / "reranking_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    _write_report(output_dir / "report.md", candidate_table_path, metrics)
    _write_issues(output_dir / "issues.md")
    _write_run_log(output_dir / "run.log", candidate_table_path, output_dir, metrics)
    return metrics


def _assign_split(table: pl.DataFrame, train_fraction: float) -> pl.DataFrame:
    spectra = table.select("spectrum_id").unique(maintain_order=True).with_row_index("spectrum_index")
    num_train = max(1, int(spectra.height * train_fraction))
    spectra = spectra.with_columns(pl.when(pl.col("spectrum_index") < num_train).then(pl.lit("train")).otherwise(pl.lit("test")).alias("split"))
    return table.join(spectra.select(["spectrum_id", "split"]), on="spectrum_id", how="left")


def _add_all_ranks(table: pl.DataFrame) -> pl.DataFrame:
    ranked = assign_reranked_rank(table, "candidate_score", "raw_score_rank")
    ranked = assign_reranked_rank(ranked, "mass_error_score", "mass_error_rank")
    ranked = assign_reranked_rank(ranked, "pointwise_logistic_score", "pointwise_logistic_rank")
    return assign_reranked_rank(ranked, "candidate_set_logistic_score", "candidate_set_logistic_rank")


def _build_metrics(test_table: pl.DataFrame) -> dict[str, Any]:
    raw = evaluate_ranking(test_table, "candidate_rank")
    raw_score = evaluate_ranking(test_table, "raw_score_rank")
    mass_error = evaluate_ranking(test_table, "mass_error_rank")
    pointwise = evaluate_ranking(test_table, "pointwise_logistic_rank")
    candidate_set = evaluate_ranking(test_table, "candidate_set_logistic_rank")
    oracle_recall = raw["oracle_recall"]
    raw_top1 = raw["top1_accuracy"]
    candidate_set["oracle_gap_closure"] = compute_oracle_gap_closure(raw_top1, oracle_recall, candidate_set["top1_accuracy"])
    pointwise["oracle_gap_closure"] = compute_oracle_gap_closure(raw_top1, oracle_recall, pointwise["top1_accuracy"])
    return {
        "raw_top1": raw,
        "raw_score_reranking": raw_score,
        "mass_error_reranking": mass_error,
        "pointwise_logistic": pointwise,
        "candidate_set_logistic": candidate_set,
        "label_policy_audit": _build_label_policy_audit(test_table),
    }


def _build_label_policy_audit(test_table: pl.DataFrame) -> dict[str, Any]:
    strict = evaluate_ranking(test_table, "candidate_rank")
    il_merged_table = test_table.with_columns(
        (pl.col("candidate_sequence").str.replace_all("I", "L") == pl.col("reference_sequence").str.replace_all("I", "L"))
        .cast(pl.Int8)
        .alias("y_correct")
    )
    il_merged = evaluate_ranking(il_merged_table, "candidate_rank")
    return {
        "strict_raw_top1": strict["top1_accuracy"],
        "strict_oracle_recall": strict["oracle_recall"],
        "strict_recoverable_non_top1": strict["num_recoverable_non_top1"],
        "i_l_merged_raw_top1": il_merged["top1_accuracy"],
        "i_l_merged_oracle_recall": il_merged["oracle_recall"],
        "i_l_merged_recoverable_non_top1": il_merged["num_recoverable_non_top1"],
    }


def _write_report(path: Path, candidate_table_path: Path, metrics: dict[str, Any]) -> None:
    candidate_gain = metrics["candidate_set_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    pointwise_gain = metrics["pointwise_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    label_policy = metrics["label_policy_audit"]
    path.write_text(
        "\n".join(
            [
                "# Stage 2 Reranker Report",
                "",
                "## Input",
                "",
                f"- candidate_table: `{candidate_table_path}`",
                "",
                "## Metrics",
                "",
                f"- raw_top1_accuracy: {metrics['raw_top1']['top1_accuracy']:.6f}",
                f"- pointwise_logistic_top1_accuracy: {metrics['pointwise_logistic']['top1_accuracy']:.6f}",
                f"- candidate_set_logistic_top1_accuracy: {metrics['candidate_set_logistic']['top1_accuracy']:.6f}",
                f"- strict_recoverable_non_top1: {metrics['raw_top1']['num_recoverable_non_top1']}",
                f"- i_l_merged_recoverable_non_top1: {label_policy['i_l_merged_recoverable_non_top1']}",
                f"- pointwise_gain_over_raw: {pointwise_gain:.6f}",
                f"- candidate_set_gain_over_raw: {candidate_gain:.6f}",
                "",
                "## judgment",
                "",
                "- candidate_set_beats_pointwise: "
                f"{metrics['candidate_set_logistic']['top1_accuracy'] > metrics['pointwise_logistic']['top1_accuracy']}",
                f"- candidate_set_beats_raw: {metrics['candidate_set_logistic']['top1_accuracy'] > metrics['raw_top1']['top1_accuracy']}",
                "- note: strict-label oracle gap collapses under I/L-merged labeling on this split, so this run does not justify Stage 3.",
                "",
            ]
        )
    )


def _write_issues(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Stage 2 Issues",
                "",
                "## Open",
                "",
                "- LightGBM / XGBoost baseline is not implemented in this cheap first pass.",
                "- Current split is deterministic by spectrum order; larger runs should use explicit train/validation/test split files.",
                "- Strict-label recoverable candidates should be audited under I/L-merged labels before claiming reranking headroom.",
                "",
            ]
        )
    )


def _write_run_log(path: Path, candidate_table_path: Path, output_dir: Path, metrics: dict[str, Any]) -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    path.write_text(
        "\n".join(
            [
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                f"git_commit={git_commit}",
                "stage=stage2_reranker",
                "command=python research/calibnovo/scripts/stage2_train_reranker.py "
                f"--candidate-table {candidate_table_path} --output-dir {output_dir}",
                f"raw_top1_accuracy={metrics['raw_top1']['top1_accuracy']}",
                f"candidate_set_logistic_top1_accuracy={metrics['candidate_set_logistic']['top1_accuracy']}",
                "",
            ]
        )
    )


def main() -> None:
    """Parse CLI arguments and run Stage 2 cheap reranker baselines."""
    parser = argparse.ArgumentParser(description="Train CalibNovo Stage 2 cheap reranker baselines.")
    parser.add_argument("--candidate-table", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-fraction", default=0.7, type=float)
    args = parser.parse_args()
    run_stage2_reranker(args.candidate_table, args.output_dir, train_fraction=args.train_fraction)


if __name__ == "__main__":
    main()
