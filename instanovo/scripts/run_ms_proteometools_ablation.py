from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import TypedDict

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet

DEFAULT_RESIDUES = {
    "A": 71.03711,
    "R": 156.10111,
    "N": 114.04293,
    "D": 115.02694,
    "C": 103.00919,
    "E": 129.04259,
    "Q": 128.05858,
    "G": 57.02146,
    "H": 137.05891,
    "I": 113.08406,
    "L": 113.08406,
    "K": 128.09496,
    "M": 131.04049,
    "F": 147.06841,
    "P": 97.05276,
    "S": 87.03203,
    "T": 101.04768,
    "W": 186.07931,
    "Y": 163.06333,
    "V": 99.06841,
}


class ExperimentMetrics(TypedDict):
    """Structured metrics emitted by one ms_proteometools experiment."""

    name: str
    train_loss_start: float
    train_loss_end: float
    train_loss_min: float
    train_loss_history: list[float]
    validation_loss: float
    validation_token_accuracy: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the public-data ablation benchmark."""
    parser = argparse.ArgumentParser(description="Run a compact baseline vs feature-fusion comparison on ms_proteometools parquet exports.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ms_proteometools"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ms_proteometools_ablation"))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dim-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--feature-dropout", type=float, default=0.05)
    parser.add_argument("--residue-feature-scale-init", type=float, default=0.15)
    parser.add_argument("--prefix-feature-scale-init", type=float, default=0.05)
    parser.add_argument("--residue-feature-set", type=str, default="v1")
    parser.add_argument("--prefix-feature-set", type=str, default="v1")
    parser.add_argument("--mass-constraint-strength", type=float, default=8.0)
    parser.add_argument("--mass-constraint-tolerance", type=float, default=0.5)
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


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch for repeatable ablation runs."""
    random.seed(seed)
    torch.manual_seed(seed)


def build_residue_set() -> ResidueSet:
    """Build the canonical residue set used by the transformer experiments."""
    return ResidueSet(DEFAULT_RESIDUES)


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


def build_dataloaders(
    data_dir: Path,
    residue_set: ResidueSet,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    """Load parquet splits and convert them into transformer dataloaders."""
    train_sdf = SpectrumDataFrame.load(str(data_dir / "train.parquet"), is_annotated=True, lazy=False)
    valid_sdf = SpectrumDataFrame.load(str(data_dir / "validation.parquet"), is_annotated=True, lazy=False)

    processor = TransformerDataProcessor(
        residue_set=residue_set,
        n_peaks=200,
        min_mz=50.0,
        max_mz=2500.0,
        min_intensity=0.01,
        remove_precursor_tol=2.0,
        reverse_peptide=True,
        annotated=True,
        return_str=False,
        use_spectrum_utils=False,
    )
    train_ds = processor.process_dataset(train_sdf.to_dataset(in_memory=True))
    valid_ds = processor.process_dataset(valid_sdf.to_dataset(in_memory=True))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=processor.collate_fn, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, collate_fn=processor.collate_fn, num_workers=0)
    return train_loader, valid_loader


def build_model(
    residue_set: ResidueSet,
    dim_model: int,
    num_heads: int,
    num_layers: int,
    use_residue_features: bool,
    use_prefix_features: bool,
    feature_dropout: float,
    residue_feature_scale_init: float,
    prefix_feature_scale_init: float,
    residue_feature_set: str,
    prefix_feature_set: str,
    use_mass_constraint_bias: bool,
    mass_constraint_strength: float,
    mass_constraint_tolerance: float,
) -> InstaNovo:
    """Construct one model variant for the ablation comparison."""
    return InstaNovo(
        residue_set=residue_set,
        dim_model=dim_model,
        n_head=num_heads,
        dim_feedforward=dim_model * 4,
        encoder_layers=num_layers,
        decoder_layers=num_layers,
        dropout=0.1,
        max_charge=10,
        peak_embedding_dtype="float32",
        use_residue_features=use_residue_features,
        use_prefix_features=use_prefix_features,
        feature_dropout=feature_dropout,
        residue_feature_scale_init=residue_feature_scale_init,
        prefix_feature_scale_init=prefix_feature_scale_init,
        residue_feature_set=residue_feature_set,
        prefix_feature_set=prefix_feature_set,
        use_mass_constraint_bias=use_mass_constraint_bias,
        mass_constraint_strength=mass_constraint_strength,
        mass_constraint_tolerance=mass_constraint_tolerance,
    )


def evaluate(model: InstaNovo, valid_loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate a model on the validation loader."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    with torch.no_grad():
        for batch in valid_loader:
            logits = model(
                x=batch["spectra"].to(device),
                p=batch["precursors"].to(device),
                y=batch["peptides"].to(device),
                x_mask=batch["spectra_mask"].to(device),
                y_mask=batch["peptides_mask"].to(device),
            )
            targets = batch["peptides"].to(device)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=model.residue_set.PAD_INDEX,
            )
            total_loss += float(loss) * targets.shape[0]

            predictions = logits[:, :-1].argmax(dim=-1).cpu()
            valid_mask = ~batch["peptides_mask"]
            correct_tokens += int((predictions[valid_mask] == batch["peptides"][valid_mask]).sum())
            total_tokens += int(valid_mask.sum())

    return {
        "validation_loss": total_loss / max(len(valid_loader.dataset), 1),
        "validation_token_accuracy": correct_tokens / max(total_tokens, 1),
    }


def run_experiment(
    name: str,
    model: InstaNovo,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    steps: int,
    learning_rate: float,
) -> ExperimentMetrics:
    """Train one ablation variant for a fixed step budget and evaluate it."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_iter = iter(train_loader)
    train_losses: list[float] = []

    for _ in range(steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        model.train()
        logits = model(
            x=batch["spectra"].to(device),
            p=batch["precursors"].to(device),
            y=batch["peptides"].to(device),
            x_mask=batch["spectra_mask"].to(device),
            y_mask=batch["peptides_mask"].to(device),
        )
        targets = batch["peptides"].to(device)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=model.residue_set.PAD_INDEX,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach().cpu()))

    validation_metrics = evaluate(model, valid_loader, device)
    return {
        "name": name,
        "train_loss_start": train_losses[0],
        "train_loss_end": train_losses[-1],
        "train_loss_min": min(train_losses),
        "train_loss_history": train_losses,
        "validation_loss": validation_metrics["validation_loss"],
        "validation_token_accuracy": validation_metrics["validation_token_accuracy"],
    }


def main() -> None:
    """Run the ms_proteometools baseline-vs-feature ablation and write summaries."""
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = resolve_device(args.device)
    residue_set = build_residue_set()
    train_loader, valid_loader = build_dataloaders(args.data_dir, residue_set, args.batch_size)

    config_map = {
        "baseline": ("baseline", False, False, False),
        "mass_constraint": ("mass_constraint", False, False, True),
        "residue_features": ("residue_features", True, False, False),
        "residue_features_mass_constraint": ("residue_features_mass_constraint", True, False, True),
        "residue_and_prefix_features": ("residue_and_prefix_features", True, True, False),
        "residue_and_prefix_features_mass_constraint": ("residue_and_prefix_features_mass_constraint", True, True, True),
    }
    configs = [config_map[name] for name in args.configs]

    results = []
    for name, use_residue_features, use_prefix_features, use_mass_constraint_bias in configs:
        set_seed(args.seed)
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
        results.append(
            run_experiment(
                name=name,
                model=model,
                train_loader=train_loader,
                valid_loader=valid_loader,
                device=device,
                steps=args.steps,
                learning_rate=args.learning_rate,
            )
        )

    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "device": str(device),
        "train_rows": len(train_loader.dataset),
        "validation_rows": len(valid_loader.dataset),
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_lines = ["name,train_loss_start,train_loss_end,train_loss_min,validation_loss,validation_token_accuracy"]
    for result in results:
        csv_lines.append(
            (
                f"{result['name']},{result['train_loss_start']:.6f},{result['train_loss_end']:.6f},"
                f"{result['train_loss_min']:.6f},{result['validation_loss']:.6f},{result['validation_token_accuracy']:.6f}"
            )
        )
    (output_dir / "summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
