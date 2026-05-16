from __future__ import annotations

import argparse
import hashlib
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
from research.calibnovo.models.pointwise_baselines import fit_hist_gradient_boosting_reranker, fit_logistic_reranker, score_with_model  # noqa: E402

_HGB_STRICT_TUNING_GRID: list[dict[str, Any]] = [
    {
        "max_iter": max_iter,
        "learning_rate": learning_rate,
        "max_leaf_nodes": max_leaf_nodes,
        "min_samples_leaf": 10,
        "l2_regularization": l2_regularization,
    }
    for max_iter in (20, 50, 100, 200)
    for learning_rate in (0.03, 0.05, 0.1)
    for max_leaf_nodes in (7, 15, 31)
    for l2_regularization in (0.1, 1.0)
]


def run_stage2_reranker(
    candidate_table_path: Path,
    output_dir: Path,
    *,
    train_fraction: float = 0.6,
    calibration_fraction: float = 0.2,
    split_strategy: str = "spectrum_order",
) -> dict[str, Any]:
    """Train cheap reranking baselines and write Stage 2 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_table = pl.read_parquet(candidate_table_path)
    features = _assign_split(
        _add_i_l_merged_label(build_candidate_features(candidate_table)),
        train_fraction,
        calibration_fraction,
        split_strategy=split_strategy,
    )
    features.write_parquet(output_dir / "features.parquet")

    train = features.filter(pl.col("split") == "train")
    calibration = features.filter(pl.col("split") == "calibration")
    test = features.filter(pl.col("split") == "test")
    if train.is_empty() or calibration.is_empty() or test.is_empty():
        raise ValueError("Stage 2 requires non-empty train, calibration, and test splits")

    scored = add_mass_error_score(features)
    pointwise_model = fit_logistic_reranker(train, POINTWISE_MODEL_FEATURES)
    setwise_model = fit_logistic_reranker(train, CANDIDATE_SET_MODEL_FEATURES)
    hgb_i_l_merged_model = fit_hist_gradient_boosting_reranker(train, CANDIDATE_SET_MODEL_FEATURES, label_column="y_correct_i_l_merged")
    hgb_tuned_strict_model, hgb_tuned_strict_selection = _fit_tuned_hgb_strict_reranker(train, calibration)
    scored = score_with_model(scored, pointwise_model, "pointwise_logistic_score")
    scored = score_with_model(scored, setwise_model, "candidate_set_logistic_score")
    scored = score_with_model(scored, hgb_i_l_merged_model, "candidate_set_hgb_i_l_merged_score")
    scored = score_with_model(scored, hgb_tuned_strict_model, "candidate_set_hgb_tuned_strict_score")

    selection = _tune_selective_threshold(scored.filter(pl.col("split") == "calibration"))
    reranked = _add_all_ranks(scored, selection["threshold"])
    reranked.write_parquet(output_dir / "reranked_candidates.parquet")
    _write_error_audit(reranked.filter(pl.col("split") == "test"), output_dir)

    metrics = _build_metrics(
        reranked.filter(pl.col("split") == "test"),
        selection,
        split_strategy=split_strategy,
        hgb_tuned_strict_selection=hgb_tuned_strict_selection,
    )
    (output_dir / "reranking_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    _write_report(output_dir / "report.md", candidate_table_path, metrics)
    _write_issues(output_dir / "issues.md", metrics)
    _write_run_log(output_dir / "run.log", candidate_table_path, output_dir, metrics)
    return metrics


def _assign_split(table: pl.DataFrame, train_fraction: float, calibration_fraction: float, *, split_strategy: str) -> pl.DataFrame:
    if train_fraction <= 0 or calibration_fraction < 0 or train_fraction + calibration_fraction >= 1:
        raise ValueError("train_fraction and calibration_fraction must leave a non-empty test split")
    if split_strategy == "spectrum_order":
        return _assign_spectrum_order_split(table, train_fraction, calibration_fraction)
    if split_strategy == "peptide_disjoint":
        return _assign_peptide_disjoint_split(table, train_fraction, calibration_fraction)
    if split_strategy == "peptide_hash_disjoint":
        return _assign_peptide_hash_disjoint_split(table, train_fraction, calibration_fraction)
    raise ValueError(f"unsupported split_strategy: {split_strategy}")


def _assign_spectrum_order_split(table: pl.DataFrame, train_fraction: float, calibration_fraction: float) -> pl.DataFrame:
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


def _assign_peptide_disjoint_split(table: pl.DataFrame, train_fraction: float, calibration_fraction: float) -> pl.DataFrame:
    peptides = table.select("reference_sequence").unique(maintain_order=True).with_row_index("peptide_index")
    num_train = max(1, int(peptides.height * train_fraction))
    num_calibration = max(1, int(peptides.height * calibration_fraction))
    peptides = peptides.with_columns(
        pl.when(pl.col("peptide_index") < num_train)
        .then(pl.lit("train"))
        .when(pl.col("peptide_index") < num_train + num_calibration)
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
    return table.join(peptides.select(["reference_sequence", "split"]), on="reference_sequence", how="left")


def _assign_peptide_hash_disjoint_split(table: pl.DataFrame, train_fraction: float, calibration_fraction: float) -> pl.DataFrame:
    train_cutoff = int(train_fraction * 10_000)
    calibration_cutoff = int((train_fraction + calibration_fraction) * 10_000)
    peptides = (
        table.select("reference_sequence")
        .unique()
        .with_columns(pl.col("reference_sequence").map_elements(_stable_bucket, return_dtype=pl.Int64).alias("split_bucket"))
    )
    peptides = peptides.with_columns(
        pl.when(pl.col("split_bucket") < train_cutoff)
        .then(pl.lit("train"))
        .when(pl.col("split_bucket") < calibration_cutoff)
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
    return table.join(peptides.select(["reference_sequence", "split"]), on="reference_sequence", how="left")


def _stable_bucket(value: str) -> int:
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8], 16) % 10_000


def _add_i_l_merged_label(table: pl.DataFrame) -> pl.DataFrame:
    return table.with_columns(
        (pl.col("candidate_sequence").str.replace_all("I", "L") == pl.col("reference_sequence").str.replace_all("I", "L"))
        .cast(pl.Int8)
        .alias("y_correct_i_l_merged")
    )


def _add_all_ranks(table: pl.DataFrame, selective_threshold: float) -> pl.DataFrame:
    ranked = assign_reranked_rank(table, "candidate_score", "raw_score_rank")
    ranked = assign_reranked_rank(ranked, "mass_error_score", "mass_error_rank")
    ranked = assign_reranked_rank(ranked, "pointwise_logistic_score", "pointwise_logistic_rank")
    ranked = assign_reranked_rank(ranked, "candidate_set_logistic_score", "candidate_set_logistic_rank")
    ranked = assign_reranked_rank(ranked, "candidate_set_hgb_i_l_merged_score", "candidate_set_hgb_i_l_merged_rank")
    ranked = assign_reranked_rank(ranked, "candidate_set_hgb_tuned_strict_score", "candidate_set_hgb_tuned_strict_rank")
    return _add_selective_candidate_set_rank(ranked, selective_threshold)


def _fit_tuned_hgb_strict_reranker(train: pl.DataFrame, calibration: pl.DataFrame) -> tuple[Any, dict[str, Any]]:
    best_model = None
    best_params = None
    best_metrics = None
    for params in _HGB_STRICT_TUNING_GRID:
        model = fit_hist_gradient_boosting_reranker(
            train,
            CANDIDATE_SET_MODEL_FEATURES,
            label_column="y_correct",
            **params,
        )
        ranked = assign_reranked_rank(
            score_with_model(calibration, model, "candidate_set_hgb_tuned_strict_score"),
            "candidate_set_hgb_tuned_strict_score",
            "candidate_set_hgb_tuned_strict_rank",
        )
        metrics = evaluate_ranking(ranked, "candidate_set_hgb_tuned_strict_rank")
        candidate_key = (metrics["top1_accuracy"], metrics["mrr"], -params["max_iter"])
        best_key: tuple[float, float, int] | None = (
            (
                best_metrics["top1_accuracy"],
                best_metrics["mrr"],
                -best_params["max_iter"],
            )
            if best_metrics is not None and best_params is not None
            else None
        )
        if best_key is None or candidate_key > best_key:
            best_model = model
            best_params = params
            best_metrics = metrics

    if best_model is None or best_params is None or best_metrics is None:
        raise ValueError("strict HGB tuning did not produce a model")
    return best_model, {
        "params": best_params,
        "calibration_metrics": best_metrics,
        "num_parameter_sets_tested": len(_HGB_STRICT_TUNING_GRID),
    }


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


def _build_metrics(
    test_table: pl.DataFrame,
    selection: dict[str, Any],
    *,
    split_strategy: str,
    hgb_tuned_strict_selection: dict[str, Any],
) -> dict[str, Any]:
    raw = evaluate_ranking(test_table, "candidate_rank")
    raw_score = evaluate_ranking(test_table, "raw_score_rank")
    mass_error = evaluate_ranking(test_table, "mass_error_rank")
    pointwise = evaluate_ranking(test_table, "pointwise_logistic_rank")
    candidate_set = evaluate_ranking(test_table, "candidate_set_logistic_rank")
    candidate_set_hgb_i_l_merged = evaluate_ranking(test_table, "candidate_set_hgb_i_l_merged_rank")
    candidate_set_hgb_tuned_strict = evaluate_ranking(test_table, "candidate_set_hgb_tuned_strict_rank")
    selective_candidate_set = evaluate_ranking(test_table, "selective_candidate_set_logistic_rank")
    oracle_recall = raw["oracle_recall"]
    raw_top1 = raw["top1_accuracy"]
    candidate_set["oracle_gap_closure"] = compute_oracle_gap_closure(raw_top1, oracle_recall, candidate_set["top1_accuracy"])
    candidate_set_hgb_i_l_merged["oracle_gap_closure"] = compute_oracle_gap_closure(
        raw_top1,
        oracle_recall,
        candidate_set_hgb_i_l_merged["top1_accuracy"],
    )
    candidate_set_hgb_tuned_strict["oracle_gap_closure"] = compute_oracle_gap_closure(
        raw_top1,
        oracle_recall,
        candidate_set_hgb_tuned_strict["top1_accuracy"],
    )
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
        "candidate_set_hgb_i_l_merged": candidate_set_hgb_i_l_merged,
        "candidate_set_hgb_tuned_strict": candidate_set_hgb_tuned_strict,
        "selective_candidate_set_logistic": selective_candidate_set,
        "selective_threshold": selection,
        "hgb_tuned_strict_selection": hgb_tuned_strict_selection,
        "label_policy_audit": label_policy_audit,
        "transition_audit": _build_transition_audit(test_table),
        "split_strategy": split_strategy,
        "stage3_gate": _build_stage3_gate(
            raw,
            raw_score,
            pointwise,
            candidate_set,
            candidate_set_hgb_i_l_merged,
            candidate_set_hgb_tuned_strict,
            selective_candidate_set,
            label_policy_audit,
        ),
    }


def _build_stage3_gate(
    raw: dict[str, Any],
    raw_score: dict[str, Any],
    pointwise: dict[str, Any],
    candidate_set: dict[str, Any],
    candidate_set_hgb_i_l_merged: dict[str, Any],
    candidate_set_hgb_tuned_strict: dict[str, Any],
    selective_candidate_set: dict[str, Any],
    label_policy_audit: dict[str, Any],
) -> dict[str, Any]:
    selective_gain = selective_candidate_set["top1_accuracy"] - raw["top1_accuracy"]
    hgb_i_l_merged_gain = candidate_set_hgb_i_l_merged["top1_accuracy"] - raw["top1_accuracy"]
    hgb_tuned_strict_gain = candidate_set_hgb_tuned_strict["top1_accuracy"] - raw["top1_accuracy"]
    return {
        "candidate_set_beats_raw_score": candidate_set["top1_accuracy"] > raw_score["top1_accuracy"],
        "candidate_set_beats_pointwise": candidate_set["top1_accuracy"] > pointwise["top1_accuracy"],
        "candidate_set_hgb_i_l_merged_beats_raw": hgb_i_l_merged_gain > 0.0,
        "candidate_set_hgb_i_l_merged_beats_pointwise": candidate_set_hgb_i_l_merged["top1_accuracy"] > pointwise["top1_accuracy"],
        "candidate_set_hgb_i_l_merged_mrr_gain": candidate_set_hgb_i_l_merged["mrr"] - raw["mrr"],
        "candidate_set_hgb_tuned_strict_beats_raw": hgb_tuned_strict_gain > 0.0,
        "candidate_set_hgb_tuned_strict_beats_pointwise": candidate_set_hgb_tuned_strict["top1_accuracy"] > pointwise["top1_accuracy"],
        "candidate_set_hgb_tuned_strict_mrr_gain": candidate_set_hgb_tuned_strict["mrr"] - raw["mrr"],
        "selective_beats_raw": selective_gain > 0.0,
        "i_l_merged_has_recoverable_non_top1": label_policy_audit["i_l_merged_recoverable_non_top1"] > 0,
        "ready_for_stage3_calibration": (
            hgb_tuned_strict_gain > 0.0
            and candidate_set_hgb_tuned_strict["top1_accuracy"] > raw_score["top1_accuracy"]
            and candidate_set_hgb_tuned_strict["top1_accuracy"] > pointwise["top1_accuracy"]
            and candidate_set_hgb_tuned_strict["mrr"] > raw["mrr"]
            and candidate_set_hgb_tuned_strict.get("oracle_gap_closure", 0.0) is not None
            and candidate_set_hgb_tuned_strict["oracle_gap_closure"] > 0.0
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


def _build_transition_audit(test_table: pl.DataFrame) -> dict[str, Any]:
    raw = (
        test_table.filter(pl.col("candidate_rank") == 1)
        .select(["spectrum_id", "candidate_sequence", "y_correct"])
        .rename({"candidate_sequence": "raw_sequence", "y_correct": "raw_correct"})
    )
    tuned = (
        test_table.filter(pl.col("candidate_set_hgb_tuned_strict_rank") == 1)
        .select(["spectrum_id", "candidate_sequence", "candidate_rank", "y_correct"])
        .rename(
            {
                "candidate_sequence": "tuned_sequence",
                "candidate_rank": "tuned_original_rank",
                "y_correct": "tuned_correct",
            }
        )
    )
    changed = raw.join(tuned, on="spectrum_id").filter(pl.col("raw_sequence") != pl.col("tuned_sequence"))
    rescued = changed.filter((pl.col("raw_correct") == 0) & (pl.col("tuned_correct") == 1))
    harmed = changed.filter((pl.col("raw_correct") == 1) & (pl.col("tuned_correct") == 0))
    return {
        "hgb_tuned_strict_changed_top1": changed.height,
        "hgb_tuned_strict_rescued_top1": rescued.height,
        "hgb_tuned_strict_harmed_top1": harmed.height,
        "hgb_tuned_strict_neutral_changes": changed.height - rescued.height - harmed.height,
        "hgb_tuned_strict_net_top1_gain": rescued.height - harmed.height,
    }


def _write_error_audit(test_table: pl.DataFrame, output_dir: Path) -> None:
    rows = _build_error_audit_rows(test_table)
    audit_table = pl.DataFrame(rows) if rows else pl.DataFrame()
    audit_table.write_csv(output_dir / "error_audit.csv")
    _write_error_audit_report(output_dir / "error_audit.md", audit_table, _build_transition_audit(test_table))


def _build_error_audit_rows(test_table: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spectrum in test_table.partition_by("spectrum_id", maintain_order=True):
        group = spectrum.sort("candidate_rank")
        raw_top1 = group.filter(pl.col("candidate_rank") == 1).row(0, named=True)
        for policy, label_column in [("strict", "y_correct"), ("i_l_merged", "y_correct_i_l_merged")]:
            correct_candidates = group.filter(pl.col(label_column) == 1).sort("candidate_rank")
            if correct_candidates.is_empty():
                continue
            correct = correct_candidates.row(0, named=True)
            if int(correct["candidate_rank"]) == 1:
                continue
            rows.append(_build_error_audit_row(policy, raw_top1, correct))
    return rows


def _build_error_audit_row(policy: str, raw_top1: dict[str, Any], correct: dict[str, Any]) -> dict[str, Any]:
    reference_sequence = str(correct["reference_sequence"])
    raw_top1_sequence = str(raw_top1["candidate_sequence"])
    correct_sequence = str(correct["candidate_sequence"])
    return {
        "policy": policy,
        "spectrum_id": correct["spectrum_id"],
        "raw_top1_sequence": raw_top1_sequence,
        "raw_top1_score": raw_top1["candidate_score"],
        "raw_top1_mass_error_abs_ppm": abs(float(raw_top1["precursor_mass_error_ppm"])),
        "raw_top1_to_reference_similarity": _sequence_similarity(raw_top1_sequence, reference_sequence),
        "correct_candidate_rank": correct["candidate_rank"],
        "correct_candidate_sequence": correct_sequence,
        "correct_candidate_score": correct["candidate_score"],
        "candidate_score_margin": float(correct["candidate_score"]) - float(raw_top1["candidate_score"]),
        "correct_mass_error_abs_ppm": abs(float(correct["precursor_mass_error_ppm"])),
        "correct_to_reference_similarity": _sequence_similarity(correct_sequence, reference_sequence),
        "pointwise_logistic_score": correct["pointwise_logistic_score"],
        "candidate_set_logistic_score": correct["candidate_set_logistic_score"],
        "candidate_set_hgb_i_l_merged_score": correct["candidate_set_hgb_i_l_merged_score"],
        "candidate_set_hgb_tuned_strict_score": correct["candidate_set_hgb_tuned_strict_score"],
        "pointwise_logistic_rank": correct["pointwise_logistic_rank"],
        "candidate_set_logistic_rank": correct["candidate_set_logistic_rank"],
        "candidate_set_hgb_i_l_merged_rank": correct["candidate_set_hgb_i_l_merged_rank"],
        "candidate_set_hgb_tuned_strict_rank": correct["candidate_set_hgb_tuned_strict_rank"],
    }


def _write_error_audit_report(path: Path, audit_table: pl.DataFrame, transition_audit: dict[str, Any]) -> None:
    if audit_table.is_empty():
        path.write_text("# Stage 2 Error Audit\n\nNo recoverable non-top1 spectra were found in the held-out test split.\n")
        return

    policy_counts = {row["policy"]: row["count"] for row in audit_table.group_by("policy").agg(pl.len().alias("count")).sort("policy").to_dicts()}
    hgb_rescued = int((audit_table["candidate_set_hgb_i_l_merged_rank"] == 1).sum())
    tuned_hgb_rescued = int((audit_table["candidate_set_hgb_tuned_strict_rank"] == 1).sum())
    path.write_text(
        "\n".join(
            [
                "# Stage 2 Error Audit",
                "",
                "## Scope",
                "",
                "- split: held-out test",
                "- rows: strict and I/L-merged recoverable non-top1 spectra",
                f"- strict_rows: {policy_counts.get('strict', 0)}",
                f"- i_l_merged_rows: {policy_counts.get('i_l_merged', 0)}",
                f"- hgb_i_l_merged_rows_reranked_to_top1: {hgb_rescued}",
                f"- hgb_tuned_strict_rows_reranked_to_top1: {tuned_hgb_rescued}",
                f"- hgb_tuned_strict_changed_top1: {transition_audit['hgb_tuned_strict_changed_top1']}",
                f"- hgb_tuned_strict_rescued_top1: {transition_audit['hgb_tuned_strict_rescued_top1']}",
                f"- hgb_tuned_strict_harmed_top1: {transition_audit['hgb_tuned_strict_harmed_top1']}",
                f"- hgb_tuned_strict_net_top1_gain: {transition_audit['hgb_tuned_strict_net_top1_gain']}",
                "",
                "## Files",
                "",
                "- `error_audit.csv` contains per-spectrum raw top1, correct candidate rank, score margin, mass error, "
                "sequence similarity, and reranker scores.",
                "",
                "## Interpretation",
                "",
                "Recoverable non-top1 candidates exist under both strict and I/L-merged policies. The tuned strict HGB "
                "reranker rescues more strict top-1 errors than it harms, but the gain remains modest and should be "
                "validated before broad claims.",
                "",
            ]
        )
    )


def _sequence_similarity(left: str, right: str) -> float:
    denominator = max(len(left), len(right), 1)
    return 1.0 - (_levenshtein(left, right) / denominator)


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


def _write_report(path: Path, candidate_table_path: Path, metrics: dict[str, Any]) -> None:
    candidate_gain = metrics["candidate_set_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    hgb_i_l_merged_gain = metrics["candidate_set_hgb_i_l_merged"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    hgb_i_l_merged_mrr_gain = metrics["candidate_set_hgb_i_l_merged"]["mrr"] - metrics["raw_top1"]["mrr"]
    hgb_tuned_strict_gain = metrics["candidate_set_hgb_tuned_strict"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    hgb_tuned_strict_mrr_gain = metrics["candidate_set_hgb_tuned_strict"]["mrr"] - metrics["raw_top1"]["mrr"]
    selective_gain = metrics["selective_candidate_set_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    pointwise_gain = metrics["pointwise_logistic"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    label_policy = metrics["label_policy_audit"]
    stage3_gate = metrics["stage3_gate"]
    stage2_decision = _stage2_decision(metrics)
    stage3_note = (
        "Stage 3 can start because the calibration-selected strict HGB reranker improves held-out top-1, MRR, and oracle gap closure, "
        "while the I/L-merged audit still has recoverable non-top1 candidates. The gain is modest and must be treated as exploratory."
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
                f"- split_strategy: {metrics['split_strategy']}",
                f"- raw_top1_accuracy: {metrics['raw_top1']['top1_accuracy']:.6f}",
                f"- pointwise_logistic_top1_accuracy: {metrics['pointwise_logistic']['top1_accuracy']:.6f}",
                f"- candidate_set_logistic_top1_accuracy: {metrics['candidate_set_logistic']['top1_accuracy']:.6f}",
                f"- candidate_set_hgb_i_l_merged_top1_accuracy: {metrics['candidate_set_hgb_i_l_merged']['top1_accuracy']:.6f}",
                f"- candidate_set_hgb_tuned_strict_top1_accuracy: {metrics['candidate_set_hgb_tuned_strict']['top1_accuracy']:.6f}",
                f"- selective_candidate_set_logistic_top1_accuracy: {metrics['selective_candidate_set_logistic']['top1_accuracy']:.6f}",
                f"- raw_top1_mrr: {metrics['raw_top1']['mrr']:.6f}",
                f"- candidate_set_hgb_i_l_merged_mrr: {metrics['candidate_set_hgb_i_l_merged']['mrr']:.6f}",
                f"- candidate_set_hgb_tuned_strict_mrr: {metrics['candidate_set_hgb_tuned_strict']['mrr']:.6f}",
                f"- strict_recoverable_non_top1: {metrics['raw_top1']['num_recoverable_non_top1']}",
                f"- i_l_merged_recoverable_non_top1: {label_policy['i_l_merged_recoverable_non_top1']}",
                f"- pointwise_gain_over_raw: {pointwise_gain:.6f}",
                f"- candidate_set_gain_over_raw: {candidate_gain:.6f}",
                f"- candidate_set_hgb_i_l_merged_gain_over_raw: {hgb_i_l_merged_gain:.6f}",
                f"- candidate_set_hgb_i_l_merged_mrr_gain_over_raw: {hgb_i_l_merged_mrr_gain:.6f}",
                f"- candidate_set_hgb_tuned_strict_gain_over_raw: {hgb_tuned_strict_gain:.6f}",
                f"- candidate_set_hgb_tuned_strict_mrr_gain_over_raw: {hgb_tuned_strict_mrr_gain:.6f}",
                f"- selective_candidate_set_gain_over_raw: {selective_gain:.6f}",
                f"- selective_threshold: {metrics['selective_threshold']['threshold']:.12f}",
                f"- hgb_tuned_strict_params: {metrics['hgb_tuned_strict_selection']['params']}",
                f"- hgb_tuned_strict_rescued_top1: {metrics['transition_audit']['hgb_tuned_strict_rescued_top1']}",
                f"- hgb_tuned_strict_harmed_top1: {metrics['transition_audit']['hgb_tuned_strict_harmed_top1']}",
                f"- hgb_tuned_strict_net_top1_gain: {metrics['transition_audit']['hgb_tuned_strict_net_top1_gain']}",
                "",
                "## judgment",
                "",
                f"- candidate_set_beats_pointwise: {stage3_gate['candidate_set_beats_pointwise']}",
                f"- candidate_set_beats_raw_score: {stage3_gate['candidate_set_beats_raw_score']}",
                f"- candidate_set_hgb_i_l_merged_beats_raw: {stage3_gate['candidate_set_hgb_i_l_merged_beats_raw']}",
                f"- candidate_set_hgb_i_l_merged_beats_pointwise: {stage3_gate['candidate_set_hgb_i_l_merged_beats_pointwise']}",
                f"- candidate_set_hgb_i_l_merged_mrr_gain: {stage3_gate['candidate_set_hgb_i_l_merged_mrr_gain']:.6f}",
                f"- candidate_set_hgb_tuned_strict_beats_raw: {stage3_gate['candidate_set_hgb_tuned_strict_beats_raw']}",
                f"- candidate_set_hgb_tuned_strict_beats_pointwise: {stage3_gate['candidate_set_hgb_tuned_strict_beats_pointwise']}",
                f"- candidate_set_hgb_tuned_strict_mrr_gain: {stage3_gate['candidate_set_hgb_tuned_strict_mrr_gain']:.6f}",
                f"- selective_beats_raw: {stage3_gate['selective_beats_raw']}",
                f"- i_l_merged_has_recoverable_non_top1: {stage3_gate['i_l_merged_has_recoverable_non_top1']}",
                f"- ready_for_stage3_calibration: {stage3_gate['ready_for_stage3_calibration']}",
                f"- stage2_decision: {stage2_decision}",
                f"- note: {stage3_note}",
                "",
            ]
        )
    )


def _write_issues(path: Path, metrics: dict[str, Any]) -> None:
    split_issue = (
        "- Current split is deterministic by spectrum order; larger runs should use persisted split files."
        if metrics["split_strategy"] == "spectrum_order"
        else ("- Current split is peptide-disjoint by `reference_sequence`; hash split is stable, order split should be treated as diagnostic only.")
        if metrics["split_strategy"] == "peptide_hash_disjoint"
        else (
            "- Current split is peptide-disjoint by `reference_sequence`, but still deterministic by row order; "
            "formal results should prefer hash split."
        )
    )
    path.write_text(
        "\n".join(
            [
                "# Stage 2 Issues",
                "",
                "## Open",
                "",
                split_issue,
                "- The shallow sklearn histogram-gradient boosting baseline uses only existing project dependencies. "
                "LightGBM / XGBoost remain intentionally unimplemented "
                "to avoid adding dependency and reproducibility risk before this small-sample signal is validated.",
                "- The tuned strict HGB baseline selects hyperparameters on the calibration split only; "
                "held-out test remains untouched by model selection.",
                "- The 5000-spectrum split still has recoverable non-top1 candidates "
                f"(strict={metrics['label_policy_audit']['strict_recoverable_non_top1']}, "
                f"I/L-merged={metrics['label_policy_audit']['i_l_merged_recoverable_non_top1']}).",
                "- The held-out gain is small "
                f"(top1_gain={metrics['candidate_set_hgb_tuned_strict']['top1_accuracy'] - metrics['raw_top1']['top1_accuracy']:.6f}, "
                f"mrr_gain={metrics['candidate_set_hgb_tuned_strict']['mrr'] - metrics['raw_top1']['mrr']:.6f}); "
                f"stage2_decision={_stage2_decision(metrics)}.",
                "",
            ]
        )
    )


def _stage2_decision(metrics: dict[str, Any]) -> str:
    hgb_top1_gain = metrics["candidate_set_hgb_tuned_strict"]["top1_accuracy"] - metrics["raw_top1"]["top1_accuracy"]
    hgb_mrr_gain = metrics["candidate_set_hgb_tuned_strict"]["mrr"] - metrics["raw_top1"]["mrr"]
    if (
        hgb_top1_gain > 0.0
        and hgb_mrr_gain >= 0.0
        and metrics["candidate_set_hgb_tuned_strict"]["top1_accuracy"] > metrics["pointwise_logistic"]["top1_accuracy"]
        and metrics["candidate_set_hgb_tuned_strict"].get("oracle_gap_closure", 0.0) is not None
        and metrics["candidate_set_hgb_tuned_strict"]["oracle_gap_closure"] > 0.0
        and metrics["label_policy_audit"]["i_l_merged_recoverable_non_top1"] > 0
    ):
        return "passed"
    return "no-go"


def _write_run_log(path: Path, candidate_table_path: Path, output_dir: Path, metrics: dict[str, Any]) -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    path.write_text(
        "\n".join(
            [
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                f"git_commit={git_commit}",
                "stage=stage2_reranker",
                "command=python research/calibnovo/scripts/stage2_train_reranker.py "
                f"--candidate-table {candidate_table_path} --output-dir {output_dir} --split-strategy {metrics['split_strategy']}",
                f"raw_top1_accuracy={metrics['raw_top1']['top1_accuracy']}",
                f"candidate_set_logistic_top1_accuracy={metrics['candidate_set_logistic']['top1_accuracy']}",
                f"candidate_set_hgb_i_l_merged_top1_accuracy={metrics['candidate_set_hgb_i_l_merged']['top1_accuracy']}",
                f"candidate_set_hgb_i_l_merged_mrr={metrics['candidate_set_hgb_i_l_merged']['mrr']}",
                f"candidate_set_hgb_tuned_strict_top1_accuracy={metrics['candidate_set_hgb_tuned_strict']['top1_accuracy']}",
                f"candidate_set_hgb_tuned_strict_mrr={metrics['candidate_set_hgb_tuned_strict']['mrr']}",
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
    parser.add_argument("--split-strategy", choices=["spectrum_order", "peptide_disjoint", "peptide_hash_disjoint"], default="spectrum_order")
    args = parser.parse_args()
    run_stage2_reranker(
        args.candidate_table,
        args.output_dir,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
        split_strategy=args.split_strategy,
    )


if __name__ == "__main__":
    main()
