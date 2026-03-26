from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import torch
import torch.nn.functional as F

from instanovo.constants import PROTON_MASS_AMU
from instanovo.transformer.model import InstaNovo
from instanovo.utils.residue_features import build_residue_feature_table_raw
from instanovo.utils.residues import ResidueSet


@dataclass
class SyntheticBatch:
    """Container for a synthetic batch used in feature-fusion smoke tests."""

    spectra: torch.Tensor
    precursors: torch.Tensor
    spectra_mask: torch.Tensor
    peptides: torch.Tensor
    peptides_mask: torch.Tensor


class AblationResult(TypedDict):
    """Structured metrics emitted by the synthetic ablation script."""

    name: str
    final_loss: float
    min_loss: float
    token_accuracy: float
    loss_history: list[float]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the synthetic ablation run."""
    parser = argparse.ArgumentParser(description="Run a small overfit/ablation check for decoder-side feature fusion.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/feature_fusion_ablation"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dataset-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def build_residue_set() -> ResidueSet:
    """Build the minimal residue set used by the synthetic benchmark."""
    return ResidueSet(
        {
            "A": 71.03711,
            "D": 115.02694,
            "K": 128.09496,
            "F": 147.06841,
        }
    )


def build_synthetic_batch(
    residue_set: ResidueSet,
    dataset_size: int,
    max_length: int,
    seed: int,
) -> SyntheticBatch:
    """Create a deterministic toy dataset for fast feature-fusion overfit checks."""
    random.seed(seed)
    torch.manual_seed(seed)

    feature_table = build_residue_feature_table_raw(residue_set)
    vocab_tokens = ["A", "D", "K", "F"]
    token_to_idx = residue_set.residue_to_index

    peptide_tensors = []
    spectra_tensors = []
    precursor_tensors = []

    for _ in range(dataset_size):
        seq_len = random.randint(2, max_length - 1)
        sequence = [random.choice(vocab_tokens) for _ in range(seq_len)]
        encoded = residue_set.encode(sequence[::-1], add_eos=True, return_tensor="pt")
        peptide_tensors.append(encoded)

        charge = 2.0
        precursor_mass = residue_set.get_sequence_mass(sequence, charge=None)
        precursor_mz = precursor_mass / charge + PROTON_MASS_AMU
        precursor_tensors.append(torch.tensor([precursor_mass, charge, precursor_mz], dtype=torch.float32))

        peaks = []
        for i, residue in enumerate(sequence):
            idx = token_to_idx[residue]
            raw = feature_table[idx]
            mass = raw[0].item()
            hydrophobicity = raw[1].item()
            polarity = raw[2].item()
            mz_base = 80.0 + i * 35.0
            peaks.extend(
                [
                    [mz_base + mass * 0.1, 0.9 - 0.1 * i],
                    [mz_base + 8.0 + hydrophobicity * 2.0, 0.5],
                    [mz_base + 16.0 + polarity * 0.5, 0.3],
                ]
            )
        peaks.append([precursor_mz, 0.2])
        spectra_tensors.append(torch.tensor(peaks, dtype=torch.float32))

    spectra, spectra_mask = _pad_and_mask(spectra_tensors, padding_value=0.0)
    peptides, peptides_mask = _pad_and_mask(peptide_tensors, padding_value=float(residue_set.PAD_INDEX), dtype=torch.long)
    precursors = torch.stack(precursor_tensors, dim=0)

    return SyntheticBatch(
        spectra=spectra,
        precursors=precursors,
        spectra_mask=spectra_mask,
        peptides=peptides,
        peptides_mask=peptides_mask,
    )


def _pad_and_mask(
    tensors: list[torch.Tensor],
    padding_value: float,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length tensors and return their padding mask."""
    lengths = torch.tensor([tensor.shape[0] for tensor in tensors], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=padding_value)
    if dtype is not None:
        padded = padded.to(dtype)
    mask = torch.arange(padded.shape[1], dtype=torch.long)[None, :] >= lengths[:, None]
    return padded, mask


def make_model(
    residue_set: ResidueSet,
    use_residue_features: bool,
    use_prefix_features: bool,
) -> InstaNovo:
    """Build a compact InstaNovo model for synthetic ablation experiments."""
    return InstaNovo(
        residue_set=residue_set,
        dim_model=64,
        n_head=4,
        dim_feedforward=128,
        encoder_layers=2,
        decoder_layers=2,
        dropout=0.0,
        max_charge=3,
        use_residue_features=use_residue_features,
        use_prefix_features=use_prefix_features,
    )


def run_experiment(
    name: str,
    model: InstaNovo,
    batch: SyntheticBatch,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> AblationResult:
    """Train on the synthetic batch and report compact evaluation metrics."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_history: list[float] = []
    indices = list(range(batch.spectra.shape[0]))

    for step in range(steps):
        sample_ids = [indices[(step * batch_size + i) % len(indices)] for i in range(batch_size)]
        sample_ids_tensor = torch.tensor(sample_ids, dtype=torch.long)
        logits = model(
            x=batch.spectra[sample_ids_tensor].to(device),
            p=batch.precursors[sample_ids_tensor].to(device),
            y=batch.peptides[sample_ids_tensor].to(device),
            x_mask=batch.spectra_mask[sample_ids_tensor].to(device),
            y_mask=batch.peptides_mask[sample_ids_tensor].to(device),
        )
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            batch.peptides[sample_ids_tensor].to(device).reshape(-1),
            ignore_index=model.residue_set.PAD_INDEX,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu()))

    model.eval()
    with torch.no_grad():
        logits = model(
            x=batch.spectra.to(device),
            p=batch.precursors.to(device),
            y=batch.peptides.to(device),
            x_mask=batch.spectra_mask.to(device),
            y_mask=batch.peptides_mask.to(device),
        )
        predictions = logits[:, :-1].argmax(dim=-1).cpu()
        targets = batch.peptides
        valid = ~batch.peptides_mask
        token_accuracy = (predictions[valid] == targets[valid]).float().mean().item()

    return {
        "name": name,
        "final_loss": loss_history[-1],
        "min_loss": min(loss_history),
        "token_accuracy": token_accuracy,
        "loss_history": loss_history,
    }


def main() -> None:
    """Run the synthetic ablation benchmark and write summary artifacts."""
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    residue_set = build_residue_set()
    batch = build_synthetic_batch(
        residue_set=residue_set,
        dataset_size=args.dataset_size,
        max_length=5,
        seed=args.seed,
    )

    experiments = [
        ("baseline", make_model(residue_set, False, False)),
        ("residue_features", make_model(residue_set, True, False)),
        ("residue_and_prefix_features", make_model(residue_set, True, True)),
    ]

    results = [
        run_experiment(
            name=name,
            model=model,
            batch=batch,
            steps=args.steps,
            batch_size=args.batch_size,
            device=device,
        )
        for name, model in experiments
    ]

    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "dataset_size": args.dataset_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_lines = ["name,final_loss,min_loss,token_accuracy"]
    for result in results:
        csv_lines.append(f"{result['name']},{result['final_loss']:.6f},{result['min_loss']:.6f},{result['token_accuracy']:.6f}")
    (output_dir / "summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
