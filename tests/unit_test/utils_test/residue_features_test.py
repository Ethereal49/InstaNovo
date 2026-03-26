from __future__ import annotations

import torch

from instanovo.utils.residue_features import build_residue_feature_table, build_residue_feature_table_raw
from instanovo.utils.residues import ResidueSet


def test_build_residue_feature_table_handles_special_and_modified_tokens() -> None:
    """Special tokens should map to zeros while modified residues keep base descriptors."""
    residue_set = ResidueSet(
        {
            "A": 71.03711,
            "K": 128.09496,
            "M[UNIMOD:35]": 147.0354,
            "[UNIMOD:1]": 42.01056,
        }
    )

    normalized = build_residue_feature_table(residue_set)
    raw = build_residue_feature_table_raw(residue_set)

    assert normalized.shape == torch.Size([len(residue_set), 8])
    assert torch.allclose(normalized[residue_set.PAD_INDEX], torch.zeros(8))
    assert torch.allclose(normalized[residue_set.SOS_INDEX], torch.zeros(8))
    assert torch.allclose(normalized[residue_set.EOS_INDEX], torch.zeros(8))

    a_idx = residue_set.residue_to_index["A"]
    mod_idx = residue_set.residue_to_index["M[UNIMOD:35]"]
    nterm_idx = residue_set.residue_to_index["[UNIMOD:1]"]

    assert not torch.allclose(normalized[a_idx], torch.zeros(8))
    assert raw[mod_idx, 0] == torch.tensor(residue_set.get_mass("M[UNIMOD:35]"), dtype=torch.float32)
    assert raw[mod_idx, 1] == torch.tensor(1.9, dtype=torch.float32)
    assert torch.allclose(raw[nterm_idx], torch.zeros(8))
