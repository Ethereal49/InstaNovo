from __future__ import annotations

import torch

from instanovo.scripts.feature_fusion_ablation import (
    build_residue_set,
    build_synthetic_batch,
    make_model,
    run_experiment,
)


def test_feature_fusion_ablation_script_helpers_run() -> None:
    """Synthetic ablation helpers should produce a valid smoke-test result."""
    residue_set = build_residue_set()
    batch = build_synthetic_batch(residue_set=residue_set, dataset_size=8, max_length=5, seed=7)
    assert batch.spectra.shape[0] == 8
    assert batch.precursors.shape == torch.Size([8, 3])

    result = run_experiment(
        name="smoke",
        model=make_model(residue_set, use_residue_features=True, use_prefix_features=True),
        batch=batch,
        steps=3,
        batch_size=4,
        device=torch.device("cpu"),
    )
    assert result["name"] == "smoke"
    loss_history = result["loss_history"]
    final_loss = result["final_loss"]
    token_accuracy = result["token_accuracy"]
    assert len(loss_history) == 3
    assert isinstance(final_loss, float)
    assert 0.0 <= token_accuracy <= 1.0
