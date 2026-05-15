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


def run_stage2_reranker(
    candidate_table_path: Path,
    output_dir: Path,
    *,
    train_fraction: float = 0.6,
    calibration_fraction: float = 0.2,
) -> dict[str, Any]:
    """Train cheap reranking baselines and write Stage 2 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_table = pl.read_parquet(candidate_table_path)
    features = _assign_split(build_candidate_features(candidate_table), train_fraction, calibration_fraction)
    features.write_parquet(output_dir / "features.parquet")

    train = features.filter(pl.col("split") == "train")
    calibration = features.filter(pl.col("split") == "calibration")
    test = features.filter(pl.col("split") == "test")
    if train.is_empty() or calibration.is_empty() or test.is_empty():
        raise ValueError("Stage 2 requires non-empty train, calibration, and test splits")

    scored = add_mass_error_score(features)
    pointwise_model = fit_logistic_reranker(train, POINTWISE_MODEL_FEATURES)
    setwise_model = fit_logistic_reranker(train, CANDIDATE_SET_MODEL_FEATURES)
    scored = score_with_model(scored, pointwise_model, "pointwise_logistic_score")
    scored = score_with_model(scored, setwise_model, "candidate_set_logistic_score")

    selection = _tune_selective_threshold(scored.filter(pl.col("split") == "calibration"))
    reranked = _add_all_ranks(scored, selection["threshold"])
    reranked.write_parquet(output_dir / "reranked_candidates.parquet")

    metrics = _build_metrics(reranked.filter(pl.col("split") == "test"), selection)
    (output_dir / "reranking_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    _write_report(output_dir / "report.md", candidate_table_path, metrics)
    _write_issues(output_dir / "issues.md", metrics)
    _write_run_log(output_dir / "run.log", candidate_table_path, output_dir, metrics)
    return metrics


def _assign_split(table: pl.DataFrame, train_fraction: float, calibration_fraction: float) -> pl.DataFrame:
    if train_fraction <= 0 or calibration_fraction < 0 or train_fraction + calibration_fraction >= 1:
        raise ValueError("train_fraction and calibration_fraction must leave a non-empty test split")
    spectra = table.select("spectrum_id").unique(maintain_order=True).with_row_index("spectrum_index")
    num_train = max(1, int(spectra.height * train_fraction))
    num_calibration = max(1, int(spectra.height * calibration_fraction))
    spectra = spectra.with_columns(
        pl.when(pl.col("spectrum_index") < num_train)
        .then(pl.lit("train"))
        .when(pl.col("spectrum_index") < num_train + num_calibration)
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
    return table.join(spectra.select(["spectrum_id", "split"]), on="spectrum_id", how="left")


def _add_all_ranks(table: pl.DataFrame, selective_threshold: float) -> pl.DataFrame:
    ranked = assign_reranked_rank(table, "candidate_score", "raw_score_rank")
    ranked = assign_reranked_rank(ranked, "mass_error_score", "mass_error_rank")
    ranked = assign_reranked_rank(ranked, "pointwise_logistic_score", "pointwise_logistic_rank")
    ranked = assign_reranked_rank(ranked, "candidate_set_logistic_score", "candidate_set_logistic_rank")
    return _add_selective_candidate_set_rank(ranked, selective_threshold)


def _tune_selective_threshold(calibration_table: pl.DataFrame) -> dict[str, Any]:
    selection_table = _candidate_set_selection_table(calibration_table)
    margins = selection_table.filter(pl.col("best_candidate_rank") != 1)["candidate_set_logistic_margin"].to_list()
    finite_margins = [float(margin) for margin in margins if margin is not None]
    no_rerank_threshold = (max(finite_margins) + 1.0) if finite_margins else 1.0
    thresholds = [no_rerank_threshold, *sorted(set(finite_margins), reverse=True)]

    best_threshold = no_rerank_threshold
    best_metrics = evaluate_ranking(_add_selective_candidate_set_rank(calibration_table, best_threshold), "selective_candidate_set_logistic_rank")
    for threshold in thresholds:
        metrics = evaluate_ranking(_add_selective_candidate_set_rank(calibration_table, threshold), "selective_candidate_set_logistic_rank")
        candidate_key = (
            metrics["top1_accuracy"],
            metrics["mrr"],
            threshold,
        )
        best_key = (
            best_metrics["top1_accuracy"],
            best_metrics["mrr"],
            best_threshold,
        )
        if candidate_key > best_key:
            best_threshold = threshold
            best_metrics = metrics

    return {
        "threshold": best_threshold,
        "calibration_metrics": best_metrics,
        "num_thresholds_tested": len(thresholds),
    }


def _candidate_set_selection_table(table: pl.DataFrame) -> pl.DataFrame:
    return (
        table.sort(["spectrum_id", "candidate_set_logistic_score", "candidate_rank"], descending=[False, True, False])
        .group_by("spectrum_id", maintain_order=True)
        .agg(
            pl.first("candidate_set_logistic_score").alias("best_candidate_set_logistic_score"),
            pl.first("candidate_rank").alias("best_candidate_rank"),
            pl.col("candidate_set_logistic_score").filter(pl.col("candidate_rank") == 1).first().alias("top1_candidate_set_logistic_score"),
        )
        .with_columns(
            (pl.col("best_candidate_set_logistic_score") - pl.col("top1_candidate_set_logistic_score"))
            .fill_null(0.0)
            .alias("candidate_set_logistic_margin")
        )
    )


def _add_selective_candidate_set_rank(table: pl.DataFrame, threshold: float) -> pl.DataFrame:
    selection = _candidate_set_selection_table(table).with_columns(
        ((pl.col("best_candidate_rank") != 1) & (pl.col("candidate_set_logistic_margin") >= threshold)).alias("use_candidate_set_logistic_rerank")
    )
    scored = table.join(
        selection.select(["spectrum_id", "candidate_set_logistic_margin", "use_candidate_set_logistic_rerank"]),
        on="spectrum_id",
        how="left",
    ).with_columns(
        pl.when(pl.col("use_candidate_set_logistic_rerank").fill_null(False))
        .then(pl.col("candidate_set_logistic_score"))
        .otherwise(-pl.col("candidate_rank").cast(pl.Float64))
        .alias("selective_candidate_set_logistic_score")
    )
    return assign_reranked_rank(scored, "selective_candidate_set_logistic_score", "selective_candidate_set_logistic_rank")


def _build_metrics(test_table: pl.DataFrame, selection: dict[str, Any]) -> dict[str, Any]:
    raw = evaluate_ranking(test_table, "candidate_rank")
    raw_score = evaluate_ranking(test_table, "raw_score_rank")
    mass_error = evaluate_ranking(test_table, "mass_error_rank")
    pointwise = evaluate_ranking(test_table, "pointwise_logistic_rank")
    candidate_set = evaluate_ranking(test_table, "candidate_set_logistic_rank")
    selective_candidate_set = evaluate_ranking(test_table, "selective_candidate_set_logistic_rank")
    oracle_recall = raw["oracle_recall"]
    raw_top1 = raw["top1_accuracy"]
    candidate_set["oracle_gap_closure"] = compute_oracle_gap_closure(raw_top1, oracle_recall, candidate_set["top1_accuracy"])
    pointwise["oracle_gap_closure"] = compute_oracle_gap_closure(raw_top1, oracle_recall, pointwise["top1_accuracy"])
    selective_candidate_set["oracle_gap_closure"] = compute_oracle_gap_closure(
        raw_top1,
        oracle_recall,
        selective_candidate_set["top1_accuracy"],
    )
    label_policy_audit = _build_label_policy_audit(test_table)
    return {
        "raw_top1": raw,
        "raw_score_reranking": raw_score,
        "mass_error_reranking": mass_error,
        "pointwise_logistic": pointwise,
        "candidate_set_logistic": candidate_set,
        "selective_candidate_set_logistic": selective_candidate_set,
        "selective_threshold": selection,
        "label_policy_audit": label_policy_audit,
        "stage3_gate": _build_stage3_gate(raw, raw_score, pointwise, candidate_set, selective_candidate_set, label_policy_audit),
    }


def _build_stage3_gate(
    raw: dict[str, Any],
    raw_score: dict[str, Any],
    pointwise: dict[str, Any],
    candidate_set: dict[str, Any],
    selective_candidate_set: dict[str, Any],
    label_policy_audit: dict[str, Any],
) -> dict[str, Any]:
    selective_gain = selective_candidate_set["top1_accuracy"] - raw["top1_accuracy"]
    return {
        "candidate_set_beats_raw_score": candidate_set["top1_accuracy"] > raw_score["top1_accuracy"],
        "candidate_set_beats_pointwise": candidate_set["top1_accuracy"] > pointwise["top1_accuracy"],
        "selective_beats_raw": selective_gain > 0.0,
        "i_l_merged_has_recoverable_non_top1": label_policy_audit["i_l_merged_recoverable_non_top1"] > 0,
        "ready_for_stage3_calibration": (
            selective_gain > 0.0
            and candidate_set["top1_accuracy"] > raw_score["top1_accuracy"]
            and candidate_set["top1_accuracy"] > pointwise["top1_accuracy"]
            and label_policy_audit["i_l_merged_recoverable_non_top1"] > 0
        ),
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
    selective_gain = metrics["selective_candidate_set_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    pointwise_gain = metrics["pointwise_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    label_policy = metrics["label_policy_audit"]
    stage3_gate = metrics["stage3_gate"]
    stage3_note = (
        "Stage 3 can start because the selective candidate-set reranker improves held-out top-1 "
        "and the I/L-merged audit still has recoverable non-top1 candidates."
        if stage3_gate["ready_for_stage3_calibration"]
        else "Stage 3 is blocked for the formal MVP claim until Stage 2 shows held-out reranking gain over the raw/pointwise baselines."
    )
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
                f"- selective_candidate_set_logistic_top1_accuracy: {metrics['selective_candidate_set_logistic']['top1_accuracy']:.6f}",
                f"- strict_recoverable_non_top1: {metrics['raw_top1']['num_recoverable_non_top1']}",
                f"- i_l_merged_recoverable_non_top1: {label_policy['i_l_merged_recoverable_non_top1']}",
                f"- pointwise_gain_over_raw: {pointwise_gain:.6f}",
                f"- candidate_set_gain_over_raw: {candidate_gain:.6f}",
                f"- selective_candidate_set_gain_over_raw: {selective_gain:.6f}",
                f"- selective_threshold: {metrics['selective_threshold']['threshold']:.12f}",
                "",
                "## judgment",
                "",
                f"- candidate_set_beats_pointwise: {stage3_gate['candidate_set_beats_pointwise']}",
                f"- candidate_set_beats_raw_score: {stage3_gate['candidate_set_beats_raw_score']}",
                f"- selective_beats_raw: {stage3_gate['selective_beats_raw']}",
                f"- i_l_merged_has_recoverable_non_top1: {stage3_gate['i_l_merged_has_recoverable_non_top1']}",
                f"- ready_for_stage3_calibration: {stage3_gate['ready_for_stage3_calibration']}",
                f"- note: {stage3_note}",
                "",
            ]
        )
    )


def _write_issues(path: Path, metrics: dict[str, Any]) -> None:
    path.write_text(
        "\n".join(
            [
                "# Stage 2 Issues",
                "",
                "## Open",
                "",
                "- LightGBM / XGBoost baseline is not implemented in this cheap first pass.",
                "- Current train/calibration/test split is deterministic by spectrum order; larger runs should use persisted split files.",
                "- 1000-spectrum split still has recoverable non-top1 candidates "
                f"(strict={metrics['label_policy_audit']['strict_recoverable_non_top1']}, "
                f"I/L-merged={metrics['label_policy_audit']['i_l_merged_recoverable_non_top1']}), "
                "but cheap logistic and selective reranking do not improve held-out top-1; this blocks the formal Stage 3 MVP claim.",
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
    parser.add_argument("--train-fraction", default=0.6, type=float)
    parser.add_argument("--calibration-fraction", default=0.2, type=float)
    args = parser.parse_args()
    run_stage2_reranker(
        args.candidate_table,
        args.output_dir,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
    )


if __name__ == "__main__":
    main()
