from __future__ import annotations

import re
from typing import Final

import torch

from instanovo.utils.residues import ResidueSet

RESIDUE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "mass",
    "hydrophobicity",
    "polarity",
    "isoelectric_point",
    "pka_acidic",
    "pka_basic",
    "side_chain_charge_indicator",
    "aromatic_indicator",
)

RESIDUE_FEATURE_SETS: Final[dict[str, tuple[int, ...]]] = {
    "v1": tuple(range(len(RESIDUE_FEATURE_NAMES))),
    "mass_only": (0,),
    "mass_charge": (0, 6),
}


# Values are approximate canonical amino-acid descriptors used to build a
# stable, fixed-size feature table for every residue token in the vocabulary.
CANONICAL_AA_FEATURES: Final[dict[str, dict[str, float]]] = {
    "A": {
        "hydrophobicity": 1.8,
        "polarity": 8.1,
        "isoelectric_point": 6.0,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "R": {
        "hydrophobicity": -4.5,
        "polarity": 10.5,
        "isoelectric_point": 10.76,
        "pka_acidic": 0.0,
        "pka_basic": 12.48,
        "side_chain_charge_indicator": 1.0,
        "aromatic_indicator": 0.0,
    },
    "N": {
        "hydrophobicity": -3.5,
        "polarity": 11.6,
        "isoelectric_point": 5.41,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "D": {
        "hydrophobicity": -3.5,
        "polarity": 13.0,
        "isoelectric_point": 2.77,
        "pka_acidic": 3.65,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": -1.0,
        "aromatic_indicator": 0.0,
    },
    "C": {
        "hydrophobicity": 2.5,
        "polarity": 5.5,
        "isoelectric_point": 5.07,
        "pka_acidic": 8.18,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "E": {
        "hydrophobicity": -3.5,
        "polarity": 12.3,
        "isoelectric_point": 3.22,
        "pka_acidic": 4.25,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": -1.0,
        "aromatic_indicator": 0.0,
    },
    "Q": {
        "hydrophobicity": -3.5,
        "polarity": 10.5,
        "isoelectric_point": 5.65,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "G": {
        "hydrophobicity": -0.4,
        "polarity": 9.0,
        "isoelectric_point": 5.97,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "H": {
        "hydrophobicity": -3.2,
        "polarity": 10.4,
        "isoelectric_point": 7.59,
        "pka_acidic": 0.0,
        "pka_basic": 6.0,
        "side_chain_charge_indicator": 0.5,
        "aromatic_indicator": 1.0,
    },
    "I": {
        "hydrophobicity": 4.5,
        "polarity": 5.2,
        "isoelectric_point": 6.02,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "L": {
        "hydrophobicity": 3.8,
        "polarity": 4.9,
        "isoelectric_point": 5.98,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "K": {
        "hydrophobicity": -3.9,
        "polarity": 11.3,
        "isoelectric_point": 9.74,
        "pka_acidic": 0.0,
        "pka_basic": 10.53,
        "side_chain_charge_indicator": 1.0,
        "aromatic_indicator": 0.0,
    },
    "M": {
        "hydrophobicity": 1.9,
        "polarity": 5.7,
        "isoelectric_point": 5.74,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "F": {
        "hydrophobicity": 2.8,
        "polarity": 5.2,
        "isoelectric_point": 5.48,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 1.0,
    },
    "P": {
        "hydrophobicity": -1.6,
        "polarity": 8.0,
        "isoelectric_point": 6.3,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "S": {
        "hydrophobicity": -0.8,
        "polarity": 9.2,
        "isoelectric_point": 5.68,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "T": {
        "hydrophobicity": -0.7,
        "polarity": 8.6,
        "isoelectric_point": 5.6,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
    "W": {
        "hydrophobicity": -0.9,
        "polarity": 5.4,
        "isoelectric_point": 5.89,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 1.0,
    },
    "Y": {
        "hydrophobicity": -1.3,
        "polarity": 6.2,
        "isoelectric_point": 5.66,
        "pka_acidic": 10.07,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 1.0,
    },
    "V": {
        "hydrophobicity": 4.2,
        "polarity": 5.9,
        "isoelectric_point": 5.96,
        "pka_acidic": 0.0,
        "pka_basic": 0.0,
        "side_chain_charge_indicator": 0.0,
        "aromatic_indicator": 0.0,
    },
}

_MASS_MEAN = 118.8865
_MASS_STD = 30.2195

FEATURE_MEANS: Final[dict[str, float]] = {
    "mass": _MASS_MEAN,
    "hydrophobicity": -0.49,
    "polarity": 8.47,
    "isoelectric_point": 6.03,
    "pka_acidic": 1.31,
    "pka_basic": 1.45,
    "side_chain_charge_indicator": 0.025,
    "aromatic_indicator": 0.2,
}

FEATURE_STDS: Final[dict[str, float]] = {
    "mass": _MASS_STD,
    "hydrophobicity": 2.91,
    "polarity": 2.64,
    "isoelectric_point": 1.88,
    "pka_acidic": 2.8,
    "pka_basic": 3.45,
    "side_chain_charge_indicator": 0.47,
    "aromatic_indicator": 0.4,
}


def get_residue_feature_dim() -> int:
    """Return the size of the residue physicochemical feature vector."""
    return len(RESIDUE_FEATURE_NAMES)


def get_residue_feature_indices(feature_set: str = "v1") -> tuple[int, ...]:
    """Return column indices for a named residue feature subset."""
    if feature_set not in RESIDUE_FEATURE_SETS:
        raise ValueError(f"Unsupported residue feature set '{feature_set}'.")
    return RESIDUE_FEATURE_SETS[feature_set]


def build_residue_feature_table(residue_set: ResidueSet) -> torch.Tensor:
    """Build a normalized feature table aligned with the residue vocabulary."""
    return build_residue_feature_table_raw(residue_set, normalize=True)


def build_residue_feature_table_raw(residue_set: ResidueSet, normalize: bool = False) -> torch.Tensor:
    """Build a feature table aligned with the residue vocabulary."""
    feature_rows = [torch.tensor(_build_feature_vector(token, residue_set, normalize=normalize), dtype=torch.float32) for token in residue_set.vocab]
    return torch.stack(feature_rows, dim=0)


def _build_feature_vector(token: str, residue_set: ResidueSet, normalize: bool = True) -> list[float]:
    if token in residue_set.special_tokens or token.startswith("[") or token.startswith("("):
        return [0.0] * len(RESIDUE_FEATURE_NAMES)

    base_residue = _extract_base_residue(token)
    if base_residue is None or base_residue not in CANONICAL_AA_FEATURES:
        return [0.0] * len(RESIDUE_FEATURE_NAMES)

    raw_features = dict(CANONICAL_AA_FEATURES[base_residue])
    raw_features["mass"] = float(residue_set.get_mass(token))
    if normalize:
        return [_normalize_feature(name, raw_features[name]) for name in RESIDUE_FEATURE_NAMES]
    return [raw_features[name] for name in RESIDUE_FEATURE_NAMES]


def _extract_base_residue(token: str) -> str | None:
    match = re.search(r"[A-Z]", token)
    if not match:
        return None
    return match.group(0)


def _normalize_feature(name: str, value: float) -> float:
    return (value - FEATURE_MEANS[name]) / FEATURE_STDS[name]
