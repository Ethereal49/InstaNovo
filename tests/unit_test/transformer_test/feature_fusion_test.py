from __future__ import annotations

import torch

from instanovo.constants import MAX_SEQUENCE_LENGTH
from instanovo.transformer.model import InstaNovo
from instanovo.utils.residues import ResidueSet


def test_feature_fusion_forward_and_prefix_features_are_self_contained() -> None:
    """Feature fusion should preserve shapes and build deterministic prefix features."""
    residue_set = ResidueSet(
        {
            "A": 71.03711,
            "D": 115.02694,
            "K": 128.09496,
            "F": 147.06841,
        }
    )
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        encoder_layers=2,
        decoder_layers=2,
        dropout=0.0,
        max_charge=3,
        use_residue_features=True,
        use_prefix_features=True,
    )
    model.eval()

    spectra = torch.tensor(
        [
            [[100.0, 0.7], [200.0, 0.3], [0.0, 0.0]],
            [[110.0, 0.6], [210.0, 0.4], [310.0, 0.2]],
        ],
        dtype=torch.float32,
    )
    spectra_mask = torch.tensor(
        [
            [False, False, True],
            [False, False, False],
        ]
    )
    precursors = torch.tensor(
        [
            [500.0, 2.0, 251.0],
            [650.0, 3.0, 217.0],
        ],
        dtype=torch.float32,
    )
    peptides = torch.tensor(
        [
            [residue_set.residue_to_index["A"], residue_set.residue_to_index["D"], residue_set.EOS_INDEX],
            [residue_set.residue_to_index["K"], residue_set.residue_to_index["F"], residue_set.EOS_INDEX],
        ]
    )
    peptides_mask = torch.tensor(
        [
            [False, False, False],
            [False, False, False],
        ]
    )

    logits = model(
        x=spectra,
        p=precursors,
        y=peptides,
        x_mask=spectra_mask,
        y_mask=peptides_mask,
    )
    assert logits.shape == torch.Size([2, 4, len(residue_set)])

    decoder_inputs = model._build_decoder_inputs(peptides, precursors)
    assert decoder_inputs.shape == torch.Size([2, 3, 32])

    prefix_features = model._build_prefix_features(peptides, precursors)
    assert prefix_features.shape == torch.Size([2, 3, 10])
    assert torch.equal(prefix_features[:, 0, 0], torch.zeros(2))
    expected_remaining_ratio = (precursors[:, 0] - 18.0106) / precursors[:, 0]
    assert torch.allclose(prefix_features[:, 0, 8], expected_remaining_ratio)
    assert torch.allclose(prefix_features[:, 0, 9], precursors[:, 1] / 10.0)
    assert torch.allclose(prefix_features[:, 1, 0], torch.full((2,), 1.0 / MAX_SEQUENCE_LENGTH))


def test_feature_fusion_supports_decoder_without_precursors() -> None:
    """Prefix features should safely fall back to zeros when precursors are absent."""
    residue_set = ResidueSet({"A": 71.03711, "D": 115.02694})
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=16,
        n_head=4,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=2,
        use_residue_features=True,
        use_prefix_features=True,
    )
    y = torch.tensor([[residue_set.residue_to_index["A"], residue_set.EOS_INDEX]])
    prefix_features = model._build_prefix_features(y, None)
    assert torch.allclose(prefix_features, torch.zeros_like(prefix_features))
