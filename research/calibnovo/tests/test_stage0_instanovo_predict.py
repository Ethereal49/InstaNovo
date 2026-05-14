from pathlib import Path
from typing import Any

import polars as pl
from omegaconf import OmegaConf

from research.calibnovo.scripts.stage0_instanovo_predict import run_instanovo_prediction_to_stage0


def test_run_instanovo_prediction_to_stage0_uses_transformer_predictor_and_can_run_stage1(tmp_path: Path) -> None:
    calls: list[Any] = []

    class FakeTransformerPredictor:
        def __init__(self, config: Any) -> None:
            calls.append(config)

        def predict(self) -> None:
            output_path = Path(calls[0].output_path)
            pl.DataFrame(
                {
                    "experiment_name": ["run-a"],
                    "spectrum_id": ["scan-1"],
                    "targets": ["DDCA"],
                    "precursor_mz": [430.2],
                    "precursor_charge": [2],
                    "predictions_beam_0": ["CADD"],
                    "predictions_log_probability_beam_0": [-2.01],
                    "predictions_token_log_probabilities_beam_0": ["[-0.5, -0.7]"],
                    "predictions_beam_1": ["DDCA"],
                    "predictions_log_probability_beam_1": [-2.5],
                    "predictions_token_log_probabilities_beam_1": ["[-0.8, -0.9]"],
                }
            ).write_csv(output_path)

    config = OmegaConf.create({"output_path": None, "num_beams": 1, "save_all_predictions": False})

    run_instanovo_prediction_to_stage0(config, tmp_path / "stage0", stage1_output_dir=tmp_path / "stage1", predictor_cls=FakeTransformerPredictor)

    assert calls
    assert calls[0].num_beams == 5
    assert calls[0].save_all_predictions is True
    assert (tmp_path / "stage0" / "instanovo_predictions.csv").exists()
    assert pl.read_parquet(tmp_path / "stage0" / "candidate_table.parquet").height == 2
    assert (tmp_path / "stage1" / "oracle_metrics.json").exists()
