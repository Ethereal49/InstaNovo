from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from instanovo.scripts.run_ms_proteometools_ablation import (
    build_dataloaders,
    build_model,
    build_residue_set,
    run_experiment,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for multi-seed ms_proteometools validation."""
    parser = argparse.ArgumentParser(description="Validate ms_proteometools ablations across multiple random seeds.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ms_proteometools"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ms_proteometools_multiseed"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dim-model", type=int, default=96)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--feature-dropout", type=float, default=0.05)
    parser.add_argument("--residue-feature-scale-init", type=float, default=0.15)
    parser.add_argument("--prefix-feature-scale-init", type=float, default=0.05)
    parser.add_argument("--residue-feature-set", type=str, default="v1")
    parser.add_argument("--prefix-feature-set", type=str, default="v1")
    parser.add_argument("--mass-constraint-strength", type=float, default=8.0)
    parser.add_argument("--mass-constraint-tolerance", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 29])
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=[
            "baseline",
            "mass_constraint",
            "residue_features",
            "residue_features_mass_constraint",
            "residue_and_prefix_features",
            "residue_and_prefix_features_mass_constraint",
        ],
        default=["baseline", "residue_features", "residue_and_prefix_features"],
    )
    return parser.parse_args()


def aggregate(metrics: list[float]) -> dict[str, float]:
    """Aggregate a list of scalar metrics into summary statistics."""
    return {
        "mean": mean(metrics),
        "std": pstdev(metrics) if len(metrics) > 1 else 0.0,
        "min": min(metrics),
        "max": max(metrics),
    }


def resolve_device(device_arg: str) -> torch.device:
    """Resolve a requested device string, preferring MPS on Apple silicon for auto mode."""
    normalized = device_arg.lower()
    if normalized == "auto":
        if torch.backends.mps.is_available():
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if normalized == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return torch.device(normalized)


def main() -> None:
    """Run multi-seed public-data validation and persist the summary artifacts."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    residue_set = build_residue_set()
    train_loader, valid_loader = build_dataloaders(args.data_dir, residue_set, args.batch_size)
    device = resolve_device(args.device)

    config_map = {
        "baseline": ("baseline", False, False, False),
        "mass_constraint": ("mass_constraint", False, False, True),
        "residue_features": ("residue_features", True, False, False),
        "residue_features_mass_constraint": ("residue_features_mass_constraint", True, False, True),
        "residue_and_prefix_features": ("residue_and_prefix_features", True, True, False),
        "residue_and_prefix_features_mass_constraint": ("residue_and_prefix_features_mass_constraint", True, True, True),
    }
    configs = [config_map[name] for name in args.configs]

    per_seed_results: list[dict[str, object]] = []
    config_metrics: dict[str, dict[str, list[float]]] = {name: {"validation_loss": [], "validation_token_accuracy": []} for name, *_ in configs}
    comparison_names = [name for name, *_ in configs if name != "baseline"]
    win_counts = {name: {"accuracy": 0, "loss": 0} for name in comparison_names}

    for seed in args.seeds:
        set_seed(seed)
        seed_results = []
        for name, use_residue_features, use_prefix_features, use_mass_constraint_bias in configs:
            set_seed(seed)
            model = build_model(
                residue_set=residue_set,
                dim_model=args.dim_model,
                num_heads=args.num_heads,
                num_layers=args.num_layers,
                use_residue_features=use_residue_features,
                use_prefix_features=use_prefix_features,
                feature_dropout=args.feature_dropout,
                residue_feature_scale_init=args.residue_feature_scale_init,
                prefix_feature_scale_init=args.prefix_feature_scale_init,
                residue_feature_set=args.residue_feature_set,
                prefix_feature_set=args.prefix_feature_set,
                use_mass_constraint_bias=use_mass_constraint_bias,
                mass_constraint_strength=args.mass_constraint_strength,
                mass_constraint_tolerance=args.mass_constraint_tolerance,
            )
            result = run_experiment(
                name=name,
                model=model,
                train_loader=train_loader,
                valid_loader=valid_loader,
                device=device,
                steps=args.steps,
                learning_rate=args.learning_rate,
            )
            seed_results.append(result)
            config_metrics[name]["validation_loss"].append(result["validation_loss"])
            config_metrics[name]["validation_token_accuracy"].append(result["validation_token_accuracy"])

        baseline = next(item for item in seed_results if item["name"] == "baseline")
        for name in comparison_names:
            candidate = next(item for item in seed_results if item["name"] == name)
            if candidate["validation_token_accuracy"] > baseline["validation_token_accuracy"]:
                win_counts[name]["accuracy"] += 1
            if candidate["validation_loss"] < baseline["validation_loss"]:
                win_counts[name]["loss"] += 1

        per_seed_results.append(
            {
                "seed": seed,
                "results": seed_results,
            }
        )

    summary = {
        "seeds": args.seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "device": str(device),
        "train_rows": len(train_loader.dataset),
        "validation_rows": len(valid_loader.dataset),
        "aggregate": {
            name: {
                "validation_loss": aggregate(metrics["validation_loss"]),
                "validation_token_accuracy": aggregate(metrics["validation_token_accuracy"]),
            }
            for name, metrics in config_metrics.items()
        },
        "win_counts_vs_baseline": win_counts,
        "per_seed_results": per_seed_results,
    }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_lines = ["name,metric,mean,std,min,max"]
    for name, metric_groups in summary["aggregate"].items():
        for metric_name, metric_values in metric_groups.items():
            csv_lines.append(
                f"{name},{metric_name},{metric_values['mean']:.6f},{metric_values['std']:.6f},{metric_values['min']:.6f},{metric_values['max']:.6f}"
            )
    (args.output_dir / "aggregate.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
