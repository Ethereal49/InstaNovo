from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypedDict

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from instanovo.constants import MASS_SCALE, MAX_MASS, PrecursorDimension
from instanovo.inference import BeamSearchDecoder, Decoder, GreedyDecoder, Knapsack, KnapsackBeamSearchDecoder
from instanovo.scripts.run_ms_proteometools_ablation import (
    build_dataloaders,
    build_model,
    build_residue_set,
    set_seed,
)
from instanovo.utils.metrics import Metrics


class DecodingMetrics(TypedDict):
    """Structured decoding metrics emitted by one experiment configuration."""

    name: str
    teacher_forcing_loss: float
    aa_er: float
    aa_prec: float
    aa_recall: float
    pep_prec: float
    pep_recall: float
    auc: float
    fdr_recall_5: float
    fdr_threshold_5: float
    meets_precursor_rate: float
    decoded_rows: int
    decoder_type: str
    beam_size: int


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for decoding-level validation on public data."""
    parser = argparse.ArgumentParser(description="Evaluate decoding metrics for ms_proteometools model variants.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ms_proteometools_large"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ms_proteometools_decoding_eval"))
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--decode-limit", type=int, default=512)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dim-model", type=int, default=96)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--feature-dropout", type=float, default=0.05)
    parser.add_argument("--residue-feature-scale-init", type=float, default=0.15)
    parser.add_argument("--prefix-feature-scale-init", type=float, default=0.05)
    parser.add_argument("--residue-feature-set", type=str, default="mass_charge")
    parser.add_argument("--prefix-feature-set", type=str, default="v1")
    parser.add_argument("--mass-constraint-strength", type=float, default=4.0)
    parser.add_argument("--mass-constraint-tolerance", type=float, default=0.5)
    parser.add_argument("--precursor-tol-ppm", type=float, default=20.0)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument(
        "--decoder-types",
        nargs="+",
        choices=["greedy", "beam", "knapsack_beam"],
        default=["greedy", "beam"],
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=[
            "baseline",
            "mass_constraint",
            "residue_features_mass_constraint",
            "residue_and_prefix_features_mass_constraint",
        ],
        default=["baseline", "mass_constraint", "residue_and_prefix_features_mass_constraint"],
    )
    return parser.parse_args()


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


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    steps: int,
    learning_rate: float,
) -> torch.nn.Module:
    """Train a model for a fixed step budget on the compact public split."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_iter = iter(train_loader)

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

    return model


def setup_knapsack(model: torch.nn.Module, max_isotope: int = 2) -> Knapsack:
    """Construct a knapsack chart for paper-style constrained decoding."""
    residue_masses = dict(model.residue_set.residue_masses.copy())
    for special_residue in list(model.residue_set.residue_to_index.keys())[:3]:
        residue_masses[special_residue] = 0
    return Knapsack.construct_knapsack(
        residue_masses=residue_masses,
        residue_indices=model.residue_set.residue_to_index,
        max_mass=MAX_MASS,
        mass_scale=MASS_SCALE,
        max_isotope=max_isotope,
    )


def evaluate_teacher_forcing_loss(model: torch.nn.Module, valid_loader: DataLoader, device: torch.device, row_limit: int) -> float:
    """Measure validation loss on a bounded number of rows for comparability."""
    model.eval()
    total_loss = 0.0
    total_rows = 0

    with torch.no_grad():
        for batch in valid_loader:
            remaining = row_limit - total_rows
            if remaining <= 0:
                break
            row_count = min(batch["spectra"].shape[0], remaining)
            logits = model(
                x=batch["spectra"][:row_count].to(device),
                p=batch["precursors"][:row_count].to(device),
                y=batch["peptides"][:row_count].to(device),
                x_mask=batch["spectra_mask"][:row_count].to(device),
                y_mask=batch["peptides_mask"][:row_count].to(device),
            )
            targets = batch["peptides"][:row_count].to(device)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=model.residue_set.PAD_INDEX,
            )
            total_loss += float(loss) * row_count
            total_rows += row_count

    return total_loss / max(total_rows, 1)


def evaluate_decoding(
    name: str,
    model: torch.nn.Module,
    valid_loader: DataLoader,
    device: torch.device,
    row_limit: int,
    decoder_type: str,
    beam_size: int,
    max_length: int,
    precursor_tol_ppm: float,
) -> DecodingMetrics:
    """Decode a bounded validation subset and compute sequence-level metrics."""
    metrics = Metrics(model.residue_set)
    teacher_forcing_loss = evaluate_teacher_forcing_loss(model, valid_loader, device, row_limit)
    float_dtype = torch.float32 if device.type in {"cpu", "mps"} else torch.float64
    decoder: Decoder
    if decoder_type == "greedy":
        decoder = GreedyDecoder(model=model, float_dtype=float_dtype)
    elif decoder_type == "beam":
        decoder = BeamSearchDecoder(model=model, float_dtype=float_dtype)
    else:
        decoder = KnapsackBeamSearchDecoder(model=model, knapsack=setup_knapsack(model), float_dtype=float_dtype)

    predictions: list[list[str]] = []
    targets: list[list[str]] = []
    log_probs: list[float] = []
    precursor_matches: list[bool] = []
    decoded_rows = 0

    model.eval()
    with torch.no_grad():
        for batch in valid_loader:
            remaining = row_limit - decoded_rows
            if remaining <= 0:
                break

            row_count = min(batch["spectra"].shape[0], remaining)
            spectra = batch["spectra"][:row_count].to(device)
            precursors = batch["precursors"][:row_count].to(device)
            outputs = decoder.decode(
                spectra=spectra,
                precursors=precursors,
                beam_size=beam_size,
                max_length=max_length,
            )

            batch_targets = [model.residue_set.decode(seq, reverse=True) for seq in batch["peptides"][:row_count]]
            predictions.extend(outputs["predictions"])
            targets.extend(batch_targets)
            log_probs.extend(outputs["prediction_log_probability"])

            for seq, precursor in zip(outputs["predictions"], precursors.cpu(), strict=False):
                matches, _ = metrics.matches_precursor(
                    seq=seq,
                    prec_mz=float(precursor[PrecursorDimension.PRECURSOR_MZ.value]),
                    prec_charge=int(precursor[PrecursorDimension.PRECURSOR_CHARGE.value]),
                    prec_tol=precursor_tol_ppm,
                )
                precursor_matches.append(matches)

            decoded_rows += row_count

    aa_prec, aa_recall, pep_recall, pep_prec = metrics.compute_precision_recall(targets, predictions)
    aa_er = metrics.compute_aa_er(targets, predictions)
    conf_array = np.exp(np.array(log_probs, dtype=np.float64))
    conf = pd.Series(conf_array)
    if len(conf) > 0 and np.all(np.isfinite(conf_array)):
        auc = metrics.calc_auc(targets, predictions, conf)
        fdr_recall_5, fdr_threshold_5 = metrics.find_recall_at_fdr(targets, predictions, conf_array, fdr=0.05)
    else:
        auc = float("nan")
        fdr_recall_5, fdr_threshold_5 = float("nan"), float("nan")

    return {
        "name": name,
        "teacher_forcing_loss": teacher_forcing_loss,
        "aa_er": aa_er,
        "aa_prec": aa_prec,
        "aa_recall": aa_recall,
        "pep_prec": pep_prec,
        "pep_recall": pep_recall,
        "auc": auc,
        "fdr_recall_5": fdr_recall_5,
        "fdr_threshold_5": fdr_threshold_5,
        "meets_precursor_rate": sum(precursor_matches) / max(len(precursor_matches), 1),
        "decoded_rows": decoded_rows,
        "decoder_type": decoder_type,
        "beam_size": 1 if decoder_type == "greedy" else beam_size,
    }


def main() -> None:
    """Train requested variants and evaluate them with greedy and beam decoding metrics."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    residue_set = build_residue_set()
    train_loader, valid_loader = build_dataloaders(args.data_dir, residue_set, args.batch_size)
    device = resolve_device(args.device)

    config_map = {
        "baseline": ("baseline", False, False, False),
        "mass_constraint": ("mass_constraint", False, False, True),
        "residue_features_mass_constraint": ("residue_features_mass_constraint", True, False, True),
        "residue_and_prefix_features_mass_constraint": ("residue_and_prefix_features_mass_constraint", True, True, True),
    }

    results: list[DecodingMetrics] = []
    for config_name in args.configs:
        name, use_residue_features, use_prefix_features, use_mass_constraint_bias = config_map[config_name]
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
        model = train_model(model, train_loader, device, args.steps, args.learning_rate)

        for decoder_type in args.decoder_types:
            results.append(
                evaluate_decoding(
                    name=name,
                    model=model,
                    valid_loader=valid_loader,
                    device=device,
                    row_limit=args.decode_limit,
                    decoder_type=decoder_type,
                    beam_size=args.beam_size,
                    max_length=args.max_length,
                    precursor_tol_ppm=args.precursor_tol_ppm,
                )
            )

    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "decode_limit": args.decode_limit,
        "data_dir": str(args.data_dir.resolve()),
        "results": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_lines = [
        "name,decoder_type,beam_size,decoded_rows,teacher_forcing_loss,aa_er,aa_prec,aa_recall,pep_prec,pep_recall,auc,fdr_recall_5,fdr_threshold_5,meets_precursor_rate"
    ]
    for result in results:
        csv_lines.append(
            f"{result['name']},{result['decoder_type']},{result['beam_size']},{result['decoded_rows']},"
            f"{result['teacher_forcing_loss']:.6f},{result['aa_er']:.6f},{result['aa_prec']:.6f},"
            f"{result['aa_recall']:.6f},{result['pep_prec']:.6f},{result['pep_recall']:.6f},"
            f"{result['auc']:.6f},{result['fdr_recall_5']:.6f},{result['fdr_threshold_5']:.6f},{result['meets_precursor_rate']:.6f}"
        )
    (args.output_dir / "summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
