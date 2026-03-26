from __future__ import annotations

import os
from typing import Any

import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from instanovo.constants import MASS_SCALE, MAX_SEQUENCE_LENGTH
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.layers import MultiScalePeakEmbedding, PositionalEncoding
from instanovo.transformer.model import InstaNovo
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet


def test_model_init(instanovo_config: DictConfig, dir_paths: tuple[Any, Any]) -> None:
    """Test InstaNovo model initialisation and methods."""
    residue_set = ResidueSet(
        residue_masses=instanovo_config.residues["residues"],
        residue_remapping=instanovo_config.residues.get("residue_remapping", {}),
    )

    model = InstaNovo(
        residue_set=residue_set,
        dim_model=instanovo_config.model["dim_model"],
        n_head=instanovo_config.model["n_head"],
        dim_feedforward=instanovo_config.model["dim_feedforward"],
        encoder_layers=instanovo_config.model["n_layers"],
        decoder_layers=instanovo_config.model["n_layers"],
        dropout=instanovo_config.model["dropout"],
        max_charge=instanovo_config.model["max_charge"],
    )

    assert model.residue_set.residue_masses == instanovo_config.residues["residues"]
    assert model.residue_set.residue_remapping == instanovo_config.residues.get("residue_remapping", {})
    assert model.vocab_size == 8

    assert isinstance(model.latent_spectrum, nn.Parameter)
    assert isinstance(model.peak_encoder, MultiScalePeakEmbedding)
    assert isinstance(model.encoder, nn.TransformerEncoder)
    assert isinstance(model.aa_embed, nn.Embedding)
    assert isinstance(model.aa_pos_embed, PositionalEncoding)
    assert isinstance(model.decoder, nn.TransformerDecoder)
    assert isinstance(model.head, nn.Linear)
    assert isinstance(model.charge_encoder, nn.Embedding)

    assert model._get_causal_mask(seq_len=instanovo_config.model["max_length"]).shape == torch.Size([6, 6])

    _, data_dir = dir_paths
    df = pl.read_ipc(os.path.join(data_dir, "test.ipc"))
    sdf = SpectrumDataFrame(df=df, is_annotated=True)
    ds = sdf.to_dataset(in_memory=True)
    processor = TransformerDataProcessor(
        residue_set=residue_set,
        n_peaks=instanovo_config.model["n_peaks"],
        min_mz=instanovo_config.model["min_mz"],
        max_mz=instanovo_config.model["max_mz"],
    )
    ds = ds.map(processor.process_row)
    ds.set_format(type="torch", columns=processor.get_expected_columns())

    batch = [ds[i] for i in range(3)]
    # spectra, precursors, spectra_mask, peptides, peptides_mask = collate_batch(batch)
    batch = processor.collate_fn(batch)

    assert batch["spectra"].shape == torch.Size([3, 10, 2])
    assert batch["precursors"].shape == torch.Size([3, 3])
    assert batch["spectra_mask"].shape == torch.Size([3, 10])

    if isinstance(batch["peptides"], torch.Tensor):
        assert batch["peptides"].shape == torch.Size([3, 7])
    assert batch["peptides_mask"].shape == torch.Size([3, 7])

    assert model.forward(x=batch["spectra"], p=batch["precursors"], y=batch["peptides"], add_bos=True).shape == torch.Size([3, 8, 8])

    (x, x_mask), probs = model.init(spectra=batch["spectra"], precursors=batch["precursors"], spectra_mask=batch["spectra_mask"])

    assert x.shape == torch.Size([3, 12, 320])
    assert x_mask.shape == torch.Size([3, 12])
    assert probs.shape == torch.Size([3, 8])

    assert model.score_candidates(
        sequences=batch["peptides"],
        precursor_mass_charge=batch["precursors"],
        spectra=x,
        spectra_mask=x_mask,
    ).shape == torch.Size([3, 8])

    assert torch.allclose(
        model.get_residue_masses(MASS_SCALE),
        torch.tensor([0, 0, 0, 105000, 207500, 156800, 182500, 123300]),
    )

    assert model.get_eos_index() == 2
    assert model.get_empty_index() == 0


def test_model_with_feature_fusion(instanovo_config: DictConfig, dir_paths: tuple[Any, Any]) -> None:
    """Feature-enabled model should preserve public tensor shapes."""
    residue_set = ResidueSet(
        residue_masses=instanovo_config.residues["residues"],
        residue_remapping=instanovo_config.residues.get("residue_remapping", {}),
    )
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=instanovo_config.model["dim_model"],
        n_head=instanovo_config.model["n_head"],
        dim_feedforward=instanovo_config.model["dim_feedforward"],
        encoder_layers=instanovo_config.model["n_layers"],
        decoder_layers=instanovo_config.model["n_layers"],
        dropout=instanovo_config.model["dropout"],
        max_charge=instanovo_config.model["max_charge"],
        use_residue_features=True,
        use_prefix_features=True,
    )
    batch = {
        "spectra": torch.tensor(
            [
                [[100.0, 0.7], [200.0, 0.3], [0.0, 0.0]],
                [[110.0, 0.6], [210.0, 0.4], [310.0, 0.2]],
            ]
        ),
        "precursors": torch.tensor(
            [
                [500.0, 2.0, 251.0],
                [650.0, 3.0, 217.0],
            ]
        ),
        "spectra_mask": torch.tensor(
            [
                [False, False, True],
                [False, False, False],
            ]
        ),
        "peptides": torch.tensor(
            [
                [3, 4, 2],
                [7, 6, 2],
            ]
        ),
        "peptides_mask": torch.tensor(
            [
                [False, False, False],
                [False, False, False],
            ]
        ),
    }

    logits = model.forward(
        x=batch["spectra"],
        p=batch["precursors"],
        y=batch["peptides"],
        x_mask=batch["spectra_mask"],
        y_mask=batch["peptides_mask"],
    )
    assert logits.shape == torch.Size([2, 4, 8])

    decoder_inputs = model._build_decoder_inputs(batch["peptides"], batch["precursors"])
    assert decoder_inputs.shape == torch.Size([2, 3, instanovo_config.model["dim_model"]])

    prefix_features = model._build_prefix_features(batch["peptides"], batch["precursors"])
    assert prefix_features.shape == torch.Size([2, 3, 10])
    assert torch.allclose(prefix_features[:, 0, :8], torch.zeros_like(prefix_features[:, 0, :8]))
    expected_remaining_ratio = (batch["precursors"][:, 0] - 18.0106) / batch["precursors"][:, 0]
    assert torch.allclose(prefix_features[:, 0, 8], expected_remaining_ratio)
    assert torch.allclose(prefix_features[:, 0, 9], batch["precursors"][:, 1] / 10.0)
    assert torch.allclose(prefix_features[:, 1, 0], torch.full((2,), 1.0 / MAX_SEQUENCE_LENGTH))

    init_state, init_probs = model.init(batch["spectra"], batch["precursors"], batch["spectra_mask"])
    assert init_state[0].shape == torch.Size([2, 5, instanovo_config.model["dim_model"]])
    assert init_probs.shape == torch.Size([2, 8])

    scores = model.score_candidates(batch["peptides"], batch["precursors"], init_state[0], init_state[1])
    assert scores.shape == torch.Size([2, 8])
