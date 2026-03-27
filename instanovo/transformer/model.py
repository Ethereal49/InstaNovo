from __future__ import annotations

import json
import os
from importlib import resources
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlsplit

import torch
from jaxtyping import Bool, Float, Integer
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import Tensor, nn

from instanovo.__init__ import console
from instanovo.constants import H2O_MASS, LEGACY_PTM_TO_UNIMOD, MAX_SEQUENCE_LENGTH
from instanovo.inference import Decodable
from instanovo.transformer.layers import (
    ConvPeakEmbedding,
    MultiScalePeakEmbedding,
    PositionalEncoding,
)
from instanovo.types import (
    DiscretizedMass,
    Peptide,
    PeptideMask,
    PrecursorFeatures,
    ResidueLogits,
    ResidueLogProbabilities,
    Spectrum,
    SpectrumEmbedding,
    SpectrumMask,
)
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.file_downloader import download_file
from instanovo.utils.residue_features import (
    build_residue_feature_table,
    build_residue_feature_table_raw,
    get_residue_feature_indices,
)
from instanovo.utils.residues import ResidueSet

MODEL_TYPE = "transformer"
PREFIX_FEATURE_SETS = {
    "v1": (
        "prefix_length_ratio",
        "prefix_mass_ratio",
        "avg_hydrophobicity",
        "avg_polarity",
        "acidic_fraction",
        "basic_fraction",
        "aromatic_fraction",
        "charge_mean",
        "remaining_ratio",
        "precursor_charge_ratio",
    ),
    "mass_only": ("prefix_length_ratio", "prefix_mass_ratio", "remaining_ratio", "precursor_charge_ratio"),
}


logger = ColorLog(console, __name__).logger


class InstaNovo(nn.Module, Decodable):
    """The Instanovo model."""

    def __init__(
        self,
        residue_set: ResidueSet,
        dim_model: int = 768,
        n_head: int = 16,
        dim_feedforward: int = 2048,
        encoder_layers: int = 9,
        decoder_layers: int = 9,
        dropout: float = 0.1,
        max_charge: int = 5,
        use_flash_attention: bool = False,
        conv_peak_encoder: bool = False,
        peak_embedding_dtype: torch.dtype | str = torch.float64,
        use_residue_features: bool = False,
        use_prefix_features: bool = False,
        feature_dropout: float = 0.1,
        feature_fusion: str = "add",
        residue_feature_set: str = "v1",
        prefix_feature_set: str = "v1",
        residue_feature_scale_init: float = 0.15,
        prefix_feature_scale_init: float = 0.05,
        use_mass_constraint_bias: bool = False,
        mass_constraint_strength: float = 8.0,
        mass_constraint_tolerance: float = 0.5,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.vocab_size = len(residue_set)
        self.use_flash_attention = use_flash_attention
        self.conv_peak_encoder = conv_peak_encoder
        self.use_residue_features = use_residue_features
        self.use_prefix_features = use_prefix_features
        self.residue_feature_set = residue_feature_set
        self.prefix_feature_set = prefix_feature_set
        if self.prefix_feature_set not in PREFIX_FEATURE_SETS:
            raise ValueError(f"Unsupported prefix_feature_set '{self.prefix_feature_set}'.")
        self.prefix_feature_names = PREFIX_FEATURE_SETS[self.prefix_feature_set]
        self.prefix_feature_dim = len(self.prefix_feature_names)
        self.residue_feature_indices = get_residue_feature_indices(self.residue_feature_set)
        self.residue_feature_dim = len(self.residue_feature_indices)

        if feature_fusion != "add":
            raise ValueError(f"Unsupported feature_fusion '{feature_fusion}'. Only 'add' is supported.")
        self.feature_fusion = feature_fusion
        self.residue_feature_scale_init = residue_feature_scale_init
        self.prefix_feature_scale_init = prefix_feature_scale_init
        self.use_mass_constraint_bias = use_mass_constraint_bias
        self.mass_constraint_strength = mass_constraint_strength
        self.mass_constraint_tolerance = mass_constraint_tolerance

        self.latent_spectrum = nn.Parameter(torch.randn(1, 1, dim_model))

        if self.use_flash_attention:
            # All input spectra are padded to some max length
            # Pad spectrum replaces zeros in input spectra
            # This is for flash attention (no masks allowed)
            self.pad_spectrum = nn.Parameter(torch.randn(1, 1, dim_model))

        # Encoder
        self.peak_encoder = MultiScalePeakEmbedding(dim_model, dropout=dropout, float_dtype=peak_embedding_dtype)
        if self.conv_peak_encoder:
            self.conv_encoder = ConvPeakEmbedding(dim_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0 if self.use_flash_attention else dropout,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=encoder_layers,
            # enable_nested_tensor=False, TODO: Figure out the correct way to handle this
        )

        # Decoder
        self.aa_embed = nn.Embedding(self.vocab_size, dim_model, padding_idx=0)
        full_residue_feature_table = build_residue_feature_table(residue_set)
        self.register_buffer("residue_feature_table", full_residue_feature_table[:, self.residue_feature_indices])
        self.register_buffer("residue_feature_table_raw", build_residue_feature_table_raw(residue_set))
        self.register_buffer("residue_mass_lookup", self.residue_feature_table_raw[:, 0])
        self.register_buffer("residue_hydrophobicity_lookup", self.residue_feature_table_raw[:, 1])
        self.register_buffer("residue_polarity_lookup", self.residue_feature_table_raw[:, 2])
        self.register_buffer("residue_charge_indicator_lookup", self.residue_feature_table_raw[:, 6])
        self.register_buffer("residue_aromatic_lookup", self.residue_feature_table_raw[:, 7])
        self.residue_feature_proj = nn.Linear(self.residue_feature_dim, dim_model)
        self.prefix_feature_proj = nn.Linear(self.prefix_feature_dim, dim_model)
        self.residue_feature_norm = nn.LayerNorm(dim_model)
        self.prefix_feature_norm = nn.LayerNorm(dim_model)
        self.residue_feature_scale = nn.Parameter(torch.tensor(float(residue_feature_scale_init), dtype=torch.float32))
        self.prefix_feature_scale = nn.Parameter(torch.tensor(float(prefix_feature_scale_init), dtype=torch.float32))
        self.feature_dropout_layer = nn.Dropout(feature_dropout)
        nn.init.zeros_(self.residue_feature_proj.weight)
        nn.init.zeros_(self.residue_feature_proj.bias)
        nn.init.zeros_(self.prefix_feature_proj.weight)
        nn.init.zeros_(self.prefix_feature_proj.bias)

        self.aa_pos_embed = PositionalEncoding(dim_model, dropout, max_len=MAX_SEQUENCE_LENGTH)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0 if self.use_flash_attention else dropout,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers,
        )

        self.head = nn.Linear(dim_model, self.vocab_size)
        self.charge_encoder = nn.Embedding(max_charge, dim_model)
        positive_residue_masses = self.residue_mass_lookup[self.residue_mass_lookup > 0]
        min_residue_mass = float(positive_residue_masses.min().item()) if positive_residue_masses.numel() else 0.0
        self.register_buffer("min_residue_mass", torch.tensor(min_residue_mass, dtype=torch.float32))

    @property
    def residue_set(self) -> ResidueSet:
        """Every model must have a `residue_set` attribute."""
        return self._residue_set

    @staticmethod
    def _get_causal_mask(seq_len: int, return_float: bool = False) -> PeptideMask:
        mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1)
        if return_float:
            return mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
        return ~mask.bool()

    @staticmethod
    def get_pretrained() -> list[str]:
        """Get a list of pretrained model ids."""
        # Load the models.json file
        with resources.files("instanovo").joinpath("models.json").open("r", encoding="utf-8") as f:
            models_config = json.load(f)

        if MODEL_TYPE not in models_config:
            return []

        return list(models_config[MODEL_TYPE].keys())

    @classmethod
    def load(
        cls, path: str, update_residues_to_unimod: bool = True, override_config: DictConfig | dict | None = None
    ) -> tuple["InstaNovo", "DictConfig"]:
        """Load model from checkpoint path.

        Args:
            path (str): Path to checkpoint file.
            update_residues_to_unimod (bool): Update residues to unimod, defaults to True.
            override_config (DictConfig | dict | None): Optional override config values with a DictConfig or dict, defaults to None.

        Returns:
            tuple[InstaNovo, DictConfig]: Tuple of model and config.
        """
        # Add to allow list
        _whitelist_torch_omegaconf()
        ckpt = torch.load(path, map_location="cpu", weights_only=True)

        config = ckpt["config"]

        if override_config is not None:
            if not isinstance(config, DictConfig):
                config = OmegaConf.create(config)
            with open_dict(config):
                config.update(override_config)

        # TODO: Remove
        if "state_dict" not in ckpt:
            ckpt["state_dict"] = ckpt["model"]

        # check if PTL checkpoint
        if all(x.startswith("model") for x in ckpt["state_dict"].keys()):
            ckpt["state_dict"] = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}

        if "residues" not in ckpt:
            # Legacy format
            residues = dict(config["residues"])
        else:
            # TODO: Remove
            # residues = dict(ckpt["residues"].get("residues", {}))
            residues = ckpt["residues"]

        if update_residues_to_unimod:
            residues = {LEGACY_PTM_TO_UNIMOD[k] if k in LEGACY_PTM_TO_UNIMOD else k: v for k, v in residues.items()}

        residue_set = ResidueSet(residues)

        model = cls(
            residue_set=residue_set,
            dim_model=config["dim_model"],
            n_head=config["n_head"],
            dim_feedforward=config["dim_feedforward"],
            encoder_layers=config.get("encoder_layers", config.get("n_layers", 9)),
            decoder_layers=config.get("decoder_layers", config.get("n_layers", 9)),
            dropout=config["dropout"],
            max_charge=config["max_charge"],
            use_flash_attention=config.get("use_flash_attention", False),
            conv_peak_encoder=config.get("conv_peak_encoder", False),
            peak_embedding_dtype=config.get("peak_embedding_dtype", torch.float64),
            use_residue_features=config.get("use_residue_features", False),
            use_prefix_features=config.get("use_prefix_features", False),
            feature_dropout=config.get("feature_dropout", 0.1),
            feature_fusion=config.get("feature_fusion", "add"),
            residue_feature_set=config.get("residue_feature_set", "v1"),
            prefix_feature_set=config.get("prefix_feature_set", "v1"),
            residue_feature_scale_init=config.get("residue_feature_scale_init", 0.15),
            prefix_feature_scale_init=config.get("prefix_feature_scale_init", 0.05),
            use_mass_constraint_bias=config.get("use_mass_constraint_bias", False),
            mass_constraint_strength=config.get("mass_constraint_strength", 8.0),
            mass_constraint_tolerance=config.get("mass_constraint_tolerance", 0.5),
        )
        missing_keys, unexpected_keys = model.load_state_dict(ckpt["state_dict"], strict=False)
        allowed_missing_prefixes = (
            "residue_feature_table",
            "residue_feature_table_raw",
            "residue_mass_lookup",
            "residue_hydrophobicity_lookup",
            "residue_polarity_lookup",
            "residue_charge_indicator_lookup",
            "residue_aromatic_lookup",
            "min_residue_mass",
            "residue_feature_proj",
            "prefix_feature_proj",
            "residue_feature_norm",
            "prefix_feature_norm",
            "residue_feature_scale",
            "prefix_feature_scale",
        )
        disallowed_missing_keys = [key for key in missing_keys if not key.startswith(allowed_missing_prefixes)]
        if disallowed_missing_keys:
            raise RuntimeError(f"Unexpected missing keys when loading checkpoint: {disallowed_missing_keys}")
        if unexpected_keys:
            raise RuntimeError(f"Unexpected keys when loading checkpoint: {unexpected_keys}")

        return model, config

    @classmethod
    def from_pretrained(
        cls, model_id: str, update_residues_to_unimod: bool = True, override_config: DictConfig | dict | None = None
    ) -> tuple["InstaNovo", "DictConfig"]:
        """Download and load by model id or model path.

        Args:
            model_id (str): Model id or model path.
            update_residues_to_unimod (bool): Update residues to unimod, defaults to True.
            override_config (DictConfig | dict | None): Optional override config values with a DictConfig or dict, defaults to None.

        Returns:
            tuple[InstaNovo, DictConfig]: Tuple of model and config.
        """
        # TODO Refactor to use across methods
        # Check if model_id is a local file path
        if "/" in model_id or "\\" in model_id or model_id.endswith(".ckpt"):
            if os.path.isfile(model_id):
                return cls.load(model_id, update_residues_to_unimod=update_residues_to_unimod, override_config=override_config)
            else:
                raise FileNotFoundError(f"No file found at path: {model_id}")

        # Load the models.json file
        with resources.files("instanovo").joinpath("models.json").open("r", encoding="utf-8") as f:
            models_config = json.load(f)

        # Find the model in the config
        if MODEL_TYPE not in models_config or model_id not in models_config[MODEL_TYPE]:
            raise ValueError(f"Model {model_id} not found in models.json, options are [{', '.join(models_config[MODEL_TYPE].keys())}]")

        model_info = models_config[MODEL_TYPE][model_id]
        url = model_info["remote"]

        # Create cache directory if it doesn't exist
        cache_dir = Path.home() / ".cache" / "instanovo"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Generate a filename for the cached model
        file_name = urlsplit(url).path.split("/")[-1]
        cached_file = cache_dir / file_name

        # Check if the file is already cached
        if not cached_file.exists():
            download_file(url, cached_file, model_id, file_name)

        else:
            logger.info(f"Model {model_id} already cached at {cached_file}")

        try:
            # Load and return the model
            logger.info(f"Loading model {model_id} (remote)")
            return cls.load(str(cached_file), update_residues_to_unimod=update_residues_to_unimod, override_config=override_config)
        except Exception as e:
            logger.warning(f"Failed to load cached model {model_id}, it may be corrupted. Deleting and re-downloading. Error: {e}")
            if cached_file.exists():
                cached_file.unlink()

            download_file(url, cached_file, model_id, file_name)
            logger.info(f"Loading newly downloaded model {model_id}")
            return cls.load(str(cached_file), update_residues_to_unimod=update_residues_to_unimod, override_config=override_config)

    def forward(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"],
        y: Integer[Peptide, " batch"],
        x_mask: Optional[Bool[SpectrumMask, " batch"]] = None,
        y_mask: Optional[Bool[PeptideMask, " batch"]] = None,
        add_bos: bool = True,
        return_encoder_output: bool = False,
    ) -> Float[ResidueLogits, "batch token+1"]:
        """Model forward pass.

        Args:
            x: Spectra, float Tensor (batch, n_peaks, 2)
            p: Precursors, float Tensor (batch, 3)
            y: Peptide, long Tensor (batch, seq_len, vocab)
            x_mask: Spectra padding mask, True for padded indices, bool Tensor (batch, n_peaks)
            y_mask: Peptide padding mask, bool Tensor (batch, seq_len)
            add_bos: Force add a <s> prefix to y, bool

        Returns:
            logits: float Tensor (batch, n, vocab_size),
            (batch, n+1, vocab_size) if add_bos==True.
        """
        if self.use_flash_attention:
            x, x_mask = self._flash_encoder(x, p, x_mask)
            return self._flash_decoder(x, y, x_mask, y_mask, add_bos, precursors=p)

        x, x_mask = self._encoder(x, p, x_mask)
        y = self._decoder(x, y, x_mask, y_mask, add_bos, precursors=p)
        if return_encoder_output:
            return y, x
        return y

    def init(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        spectra_mask: Optional[Bool[SpectrumMask, " batch"]] = None,
    ) -> Tuple[
        Tuple[Float[Spectrum, " batch"], Bool[SpectrumMask, " batch"]],
        Float[ResidueLogProbabilities, "batch token"],
    ]:
        """Initialise model encoder."""
        if self.use_flash_attention:
            spectra, _ = self._encoder(spectra, precursors, None)
            logits = self._decoder(spectra, None, None, None, add_bos=False, precursors=precursors)
            return (
                spectra,
                torch.zeros(spectra.shape[0], spectra.shape[1]).to(spectra.device),
            ), torch.log_softmax(logits[:, -1, :], -1)

        spectra, spectra_mask = self._encoder(spectra, precursors, spectra_mask)
        logits = self._decoder(spectra, None, spectra_mask, None, add_bos=False, precursors=precursors)
        return (spectra, spectra_mask), torch.log_softmax(logits[:, -1, :], -1)

    def score_candidates(
        self,
        sequences: Integer[Peptide, " batch"],
        precursor_mass_charge: Float[PrecursorFeatures, " batch"],
        spectra: Float[Spectrum, " batch"],
        spectra_mask: Bool[SpectrumMask, " batch"],
    ) -> Float[ResidueLogProbabilities, "batch token"]:
        """Score a set of candidate sequences."""
        if self.use_flash_attention:
            logits = self._flash_decoder(spectra, sequences, None, None, add_bos=True, precursors=precursor_mass_charge)
        else:
            logits = self._decoder(spectra, sequences, spectra_mask, None, add_bos=True, precursors=precursor_mass_charge)

        return torch.log_softmax(logits[:, -1, :], -1)

    def get_residue_masses(self, mass_scale: int) -> Integer[DiscretizedMass, " residue"]:
        """Get the scaled masses of all residues."""
        residue_masses = torch.zeros(len(self.residue_set), dtype=torch.int64)
        for index, residue in self.residue_set.index_to_residue.items():
            if residue in self.residue_set.residue_masses:
                residue_masses[index] = round(mass_scale * self.residue_set.get_mass(residue))
        return residue_masses

    def get_eos_index(self) -> int:
        """Get the EOS token ID."""
        return int(self.residue_set.EOS_INDEX)

    def get_empty_index(self) -> int:
        """Get the PAD token ID."""
        return int(self.residue_set.PAD_INDEX)

    def decode(self, sequence: Peptide) -> list[str]:
        """Decode a single sequence of AA IDs."""
        # Note: Sequence is reversed as InstaNovo predicts right-to-left.
        # We reverse the sequence again when decoding to ensure
        # the decoder outputs forward sequences.
        return self.residue_set.decode(sequence, reverse=True)  # type: ignore

    def idx_to_aa(self, idx: Peptide) -> list[str]:
        """Decode a single sample of indices to aa list."""
        idx = idx.cpu().numpy()
        t = []
        for i in idx:
            if i == self.eos_id:
                break
            if i == self.bos_id or i == self.pad_id:
                continue
            t.append(i)
        return [self.i2s[x.item()] for x in t]

    def batch_idx_to_aa(self, idx: Integer[Peptide, " batch"], reverse: bool) -> list[list[str]]:
        """Decode a batch of indices to aa lists."""
        return [self.residue_set.decode(i, reverse=reverse) for i in idx]

    def score_sequences(
        self,
        peptides: Integer[Peptide, " batch"] | list[str] | list[list[str]],
        peptides_mask: Bool[PeptideMask, " batch"] | None = None,
        spectra: Float[Spectrum, " batch"] | None = None,
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
        spectra_mask: Bool[SpectrumMask, " batch"] | None = None,
        spectra_embedding: Float[SpectrumEmbedding, " batch"] | None = None,
        max_batch_size: int = 256,
    ) -> Float[ResidueLogProbabilities, "batch token"]:
        """Score a set of peptides."""
        if (spectra is None and precursors is None) and spectra_embedding is None:
            raise ValueError("Either spectra and precursors or spectra_embedding must be provided")

        if not isinstance(peptides, Tensor):
            peptides = [
                self.residue_set.encode(
                    self.residue_set.tokenize(x)[::-1],  # type: ignore # ensure reversed
                    add_eos=True,
                    return_tensor="pt",
                )
                for x in peptides
            ]

            ll = torch.tensor([x.shape[0] for x in peptides], dtype=torch.long)  # type: ignore
            peptides = nn.utils.rnn.pad_sequence(peptides, batch_first=True)
            peptides_mask = (
                torch.arange(peptides.shape[1], dtype=torch.long)[None, :] >= ll[:, None]  # type: ignore
            )

            device = spectra.device if spectra is not None else spectra_embedding.device  # type: ignore

            peptides = peptides.to(device)
            peptides_mask = peptides_mask.to(device)

        # Automatically handle batching if the number of peptides is too large
        if peptides.shape[0] > max_batch_size:
            sequence_scores = []
            for i in range(0, peptides.shape[0], max_batch_size):
                sub_batch = (
                    x[i : i + max_batch_size] if x is not None else None
                    for x in (
                        peptides,
                        peptides_mask,
                        spectra,
                        precursors,
                        spectra_mask,
                        spectra_embedding,
                    )
                )
                sequence_scores.append(self.score_sequences(*sub_batch))  # type: ignore
            return torch.cat(sequence_scores, dim=0)

        with torch.no_grad():
            if spectra_embedding is None:
                if self.use_flash_attention:
                    spectra_embedding, spectra_mask = self._flash_encoder(spectra, precursors, spectra_mask)
                else:
                    spectra_embedding, spectra_mask = self._encoder(spectra, precursors, spectra_mask)

            if self.use_flash_attention:
                logits = self._flash_decoder(
                    spectra_embedding,
                    peptides,
                    spectra_mask,
                    peptides_mask,
                    add_bos=True,
                    precursors=precursors,
                )
            else:
                logits = self._decoder(
                    spectra_embedding,
                    peptides,
                    spectra_mask,
                    peptides_mask,
                    add_bos=True,
                    precursors=precursors,
                )

        # Get log probabilities for all positions
        log_probs = torch.log_softmax(logits, -1)

        # Gather log probabilities for each token in the sequence
        sequence_log_prob = torch.gather(log_probs, -1, peptides.unsqueeze(-1)).squeeze(-1)

        # Zero out masked positions
        if peptides_mask is not None:
            sequence_log_prob = sequence_log_prob.masked_fill(peptides_mask, 0.0)

        # Sum log probabilities across sequence length
        sequence_log_prob = sequence_log_prob.sum(dim=-1)

        return sequence_log_prob.cpu()

    def _encoder(
        self,
        x: Float[Spectrum, " batch"],
        p: Float[PrecursorFeatures, " batch"] | None = None,
        x_mask: Optional[Bool[SpectrumMask, " batch"]] = None,
    ) -> Tuple[Float[SpectrumEmbedding, " batch"], Bool[SpectrumMask, " batch"]]:
        if self.conv_peak_encoder:
            x = self.conv_encoder(x)
            x_mask = torch.zeros((x.shape[0], x.shape[1]), device=x.device).bool()
        else:
            if x_mask is None:
                x_mask = ~x.sum(dim=2).bool()
            x = self.peak_encoder(x)

        # Self-attention on latent spectra AND peaks
        latent_spectra = self.latent_spectrum.expand(x.shape[0], -1, -1)
        x = torch.cat([latent_spectra, x], dim=1)
        latent_mask = torch.zeros((x_mask.shape[0], 1), dtype=bool, device=x_mask.device)
        x_mask = torch.cat([latent_mask, x_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=x_mask)

        # Prepare precursors
        if p is not None:
            masses = self.peak_encoder.encode_mass(p[:, None, [0]])
            charges = self.charge_encoder(p[:, 1].int() - 1)
            precursors = masses + charges[:, None, :]

            # Concatenate precursors
            x = torch.cat([precursors, x], dim=1)
            prec_mask = torch.zeros((x_mask.shape[0], 1), dtype=bool, device=x_mask.device)
            x_mask = torch.cat([prec_mask, x_mask], dim=1)

        return x, x_mask

    def _decoder(
        self,
        x: Float[Spectrum, " batch"],
        y: Integer[Peptide, " batch"],
        x_mask: Bool[SpectrumMask, " batch"],
        y_mask: Optional[Bool[PeptideMask, " batch"]] = None,
        add_bos: bool = True,
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
    ) -> Float[ResidueLogits, " batch"]:
        if y is None:
            y = torch.full((x.shape[0], 1), self.residue_set.SOS_INDEX, device=x.device)
        elif add_bos:
            bos = torch.ones((y.shape[0], 1), dtype=y.dtype, device=y.device) * self.residue_set.SOS_INDEX
            y = torch.cat([bos, y], dim=1)

            if y_mask is not None:
                bos_mask = torch.zeros((y_mask.shape[0], 1), dtype=bool, device=y_mask.device)
                y_mask = torch.cat([bos_mask, y_mask], dim=1)

        y_tokens = y
        y = self._build_decoder_inputs(y_tokens, precursors)
        if y_mask is None:
            y_mask = ~y.sum(axis=2).bool()

        # concat bos
        y = self.aa_pos_embed(y)

        c_mask = self._get_causal_mask(y.shape[1]).to(y.device)

        y_hat = self.decoder(
            y,
            x,
            tgt_mask=c_mask,
            tgt_key_padding_mask=y_mask,
            memory_key_padding_mask=x_mask,
        )

        logits = self.head(y_hat)
        if self.use_mass_constraint_bias:
            logits = logits + self._build_mass_constraint_bias(y_tokens, precursors)
        return logits

    def _build_decoder_inputs(
        self,
        y: Integer[Peptide, " batch"],
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
    ) -> Tensor:
        decoder_input = self.aa_embed(y)
        has_feature_terms = False
        if self.use_residue_features:
            residue_features = self.residue_feature_table[y]
            residue_bias = self.residue_feature_norm(self.residue_feature_proj(residue_features))
            decoder_input = decoder_input + self.residue_feature_scale * residue_bias
            has_feature_terms = True
        if self.use_prefix_features:
            prefix_features = self._build_prefix_features(y, precursors)
            prefix_bias = self.prefix_feature_norm(self.prefix_feature_proj(prefix_features))
            decoder_input = decoder_input + self.prefix_feature_scale * prefix_bias
            has_feature_terms = True
        if has_feature_terms:
            return self.feature_dropout_layer(decoder_input)
        return decoder_input

    def _build_prefix_features(
        self,
        y: Integer[Peptide, " batch"],
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
    ) -> Tensor:
        batch_size, seq_len = y.shape
        device = y.device
        dtype = self.aa_embed.weight.dtype

        if precursors is None:
            return torch.zeros((batch_size, seq_len, self.prefix_feature_dim), device=device, dtype=dtype)

        valid_tokens = ((y != self.residue_set.PAD_INDEX) & (y != self.residue_set.SOS_INDEX) & (y != self.residue_set.EOS_INDEX)).to(dtype)
        prefix_mask = torch.cat([torch.zeros((batch_size, 1), device=device, dtype=dtype), valid_tokens[:, :-1]], dim=1)

        residue_mass = self.residue_mass_lookup[y] * prefix_mask
        hydrophobicity = self.residue_hydrophobicity_lookup[y] * prefix_mask
        polarity = self.residue_polarity_lookup[y] * prefix_mask
        charge_indicator = self.residue_charge_indicator_lookup[y] * prefix_mask
        aromatic_indicator = self.residue_aromatic_lookup[y] * prefix_mask

        prefix_length = torch.cumsum(prefix_mask, dim=1)
        prefix_mass = torch.cumsum(residue_mass, dim=1)
        prefix_hydrophobicity_sum = torch.cumsum(hydrophobicity, dim=1)
        prefix_polarity_sum = torch.cumsum(polarity, dim=1)
        acidic_count = torch.cumsum((charge_indicator < 0).to(dtype) * prefix_mask, dim=1)
        basic_count = torch.cumsum((charge_indicator > 0).to(dtype) * prefix_mask, dim=1)
        aromatic_count = torch.cumsum(aromatic_indicator, dim=1)
        charge_sum = torch.cumsum(charge_indicator, dim=1)

        safe_length = torch.clamp(prefix_length, min=1.0)
        avg_hydrophobicity = prefix_hydrophobicity_sum / safe_length
        avg_polarity = prefix_polarity_sum / safe_length
        avg_hydrophobicity = torch.where(prefix_length > 0, avg_hydrophobicity, torch.zeros_like(avg_hydrophobicity))
        avg_polarity = torch.where(prefix_length > 0, avg_polarity, torch.zeros_like(avg_polarity))

        precursor_mass = precursors[:, 0].to(dtype).unsqueeze(1)
        precursor_charge = precursors[:, 1].to(dtype).unsqueeze(1)
        safe_precursor_mass = torch.clamp(precursor_mass, min=1e-6)
        remaining_mass = precursor_mass - H2O_MASS - prefix_mass
        prefix_length_ratio = prefix_length / float(MAX_SEQUENCE_LENGTH)
        prefix_mass_ratio = prefix_mass / safe_precursor_mass
        acidic_fraction = acidic_count / safe_length
        basic_fraction = basic_count / safe_length
        aromatic_fraction = aromatic_count / safe_length
        charge_mean = charge_sum / safe_length
        hydrophobicity_scale = 5.0
        polarity_scale = 13.0
        avg_hydrophobicity = avg_hydrophobicity / hydrophobicity_scale
        avg_polarity = avg_polarity / polarity_scale
        acidic_fraction = torch.where(prefix_length > 0, acidic_fraction, torch.zeros_like(acidic_fraction))
        basic_fraction = torch.where(prefix_length > 0, basic_fraction, torch.zeros_like(basic_fraction))
        aromatic_fraction = torch.where(prefix_length > 0, aromatic_fraction, torch.zeros_like(aromatic_fraction))
        charge_mean = torch.where(prefix_length > 0, charge_mean, torch.zeros_like(charge_mean))
        remaining_ratio = remaining_mass / safe_precursor_mass
        precursor_charge_ratio = precursor_charge / 10.0

        feature_map = {
            "prefix_length_ratio": prefix_length_ratio,
            "prefix_mass_ratio": prefix_mass_ratio,
            "avg_hydrophobicity": avg_hydrophobicity,
            "avg_polarity": avg_polarity,
            "acidic_fraction": acidic_fraction,
            "basic_fraction": basic_fraction,
            "aromatic_fraction": aromatic_fraction,
            "charge_mean": charge_mean,
            "remaining_ratio": remaining_ratio,
            "precursor_charge_ratio": precursor_charge_ratio.expand_as(remaining_ratio),
        }
        return torch.stack([feature_map[name] for name in self.prefix_feature_names], dim=-1)

    def _build_mass_constraint_bias(
        self,
        y: Integer[Peptide, " batch"],
        precursors: Float[PrecursorFeatures, " batch"] | None = None,
    ) -> Tensor:
        batch_size, seq_len = y.shape
        device = y.device
        dtype = self.aa_embed.weight.dtype
        if precursors is None:
            return torch.zeros((batch_size, seq_len, self.vocab_size), device=device, dtype=dtype)

        valid_tokens = ((y != self.residue_set.PAD_INDEX) & (y != self.residue_set.SOS_INDEX) & (y != self.residue_set.EOS_INDEX)).to(dtype)
        prefix_mask = torch.cat([torch.zeros((batch_size, 1), device=device, dtype=dtype), valid_tokens[:, :-1]], dim=1)
        prefix_mass = torch.cumsum(self.residue_mass_lookup[y] * prefix_mask, dim=1)

        precursor_mass = precursors[:, 0].to(dtype).unsqueeze(1)
        remaining_mass = precursor_mass - H2O_MASS - prefix_mass
        candidate_masses = self.residue_mass_lookup.to(dtype).view(1, 1, -1)
        post_remaining = remaining_mass.unsqueeze(-1) - candidate_masses
        tolerance = torch.tensor(self.mass_constraint_tolerance, device=device, dtype=dtype)
        min_mass = self.min_residue_mass.to(device=device, dtype=dtype)

        valid_finish = post_remaining.abs() <= tolerance
        valid_continue = post_remaining >= (min_mass - tolerance)
        valid_residue = (candidate_masses > 0) & (post_remaining >= -tolerance) & (valid_finish | valid_continue)

        bias = torch.zeros((batch_size, seq_len, self.vocab_size), device=device, dtype=dtype)
        invalid_penalty = torch.tensor(-self.mass_constraint_strength, device=device, dtype=dtype)
        bias = torch.where(valid_residue, bias, invalid_penalty)

        eos_valid = remaining_mass.abs() <= tolerance
        bias[:, :, self.residue_set.EOS_INDEX] = torch.where(eos_valid, torch.zeros_like(remaining_mass), invalid_penalty)
        bias[:, :, self.residue_set.PAD_INDEX] = invalid_penalty
        bias[:, :, self.residue_set.SOS_INDEX] = invalid_penalty
        return bias

    def _flash_encoder(self, x: Tensor, p: Tensor, x_mask: Tensor = None) -> tuple[Tensor, Tensor]:
        # Special mask for zero-indices
        # One is padded, zero is normal
        x_mask = (~x.sum(dim=2).bool()).float()

        x = self.peak_encoder(x[:, :, [0]], x[:, :, [1]])
        pad_spectrum = self.pad_spectrum.expand(x.shape[0], x.shape[1], -1)

        # torch.compile doesn't allow dynamic sizes (returned by mask indexing)
        # x[x_mask] = pad_spectrum[x_mask].to(x.dtype)
        x = x * (1 - x_mask[:, :, None]) + pad_spectrum * (x_mask[:, :, None])

        # Self-attention on latent spectra AND peaks
        latent_spectra = self.latent_spectrum.expand(x.shape[0], -1, -1)
        x = torch.cat([latent_spectra, x], dim=1).contiguous()

        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            raise ImportError(
                "Training InstaNovo with Flash attention enabled requires at least pytorch v2.3. Please upgrade your pytorch version"
            ) from None

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            x = self.encoder(x)

        # Prepare precursors
        masses = self.peak_encoder.encode_mass(p[:, None, [0]])
        charges = self.charge_encoder(p[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]

        # Concatenate precursors
        x = torch.cat([precursors, x], dim=1).contiguous()

        return x, None

    def _flash_decoder(
        self,
        x: Tensor,
        y: Tensor,
        x_mask: Tensor,
        y_mask: Tensor = None,
        add_bos: bool = True,
        precursors: Tensor | None = None,
    ) -> Tensor:
        if y is None:
            y = torch.full((x.shape[0], 1), self.residue_set.SOS_INDEX, device=x.device)
        elif add_bos:
            bos = torch.ones((y.shape[0], 1), dtype=y.dtype, device=y.device) * self.residue_set.SOS_INDEX
            y = torch.cat([bos, y], dim=1)

        y = self._build_decoder_inputs(y, precursors)

        # concat bos
        y = self.aa_pos_embed(y)

        c_mask = self._get_causal_mask(y.shape[1]).to(y.device)

        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            raise ImportError(
                "Training InstaNovo with Flash attention enabled requires at least pytorch v2.3. Please upgrade your pytorch version"
            ) from None

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y_hat = self.decoder(y, x, tgt_mask=c_mask)

        return self.head(y_hat)


def _whitelist_torch_omegaconf() -> None:
    """Whitelist specific modules for loading configs from checkpoints."""
    # This is done to safeguard against arbitrary code execution from checkpoints.
    from collections import defaultdict
    from typing import Any

    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    torch.serialization.add_safe_globals(
        [
            DictConfig,
            ContainerMetadata,
            Metadata,
            ListConfig,
            AnyNode,
            Any,  # Only used for type hinting in omegaconf.
            defaultdict,
            dict,
            list,
            int,
        ]
    )
