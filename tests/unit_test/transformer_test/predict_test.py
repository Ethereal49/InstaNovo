import copy
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.device_handler import apply_device_config, check_device
from instanovo.utils.residues import ResidueSet


def test_preds_with_beam(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with beam search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    apply_device_config(temp_config, "cpu")

    # Test beam search
    temp_config["save_all_predictions"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    assert pred_df["log_probs"][0] == pytest.approx(-2.01, rel=1e-1)
    assert pred_df[f"predictions_beam_{0}"][0] == "CADD"
    assert pred_df[f"predictions_log_probability_beam_{0}"][0] == pytest.approx(-2.01, rel=1e-1)


def test_preds_with_knapsack(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with knapsack beam search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    apply_device_config(temp_config, "cpu")

    # Test knapsack beam search
    temp_config["save_all_predictions"] = False
    temp_config["use_knapsack"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    assert pred_df["log_probs"][0] == pytest.approx(-2.01, rel=1e-1)


def test_preds_with_greedy(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with greedy search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    apply_device_config(temp_config, "cpu")

    # Test greedy search
    temp_config["use_knapsack"] = False
    temp_config["num_beams"] = 1

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    assert pred_df["log_probs"][0] == pytest.approx(-2.01, rel=1e-1)


def test_row_drop(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference when dropping a row."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    apply_device_config(temp_config, "cpu")

    _, data_dir = dir_paths

    # Test dropping rows
    temp_config["data_path"] = (
        data_dir + "/test_sample_2.ipc"  # contains an invalid sequence
    )
    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


def test_parquet_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference for parquet input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    sdf = SpectrumDataFrame(file_paths=data_dir + "/test_sample.mgf")
    sdf.save(Path(data_dir), partition="example_parquet")

    # Test prediction on parquet file
    temp_config["data_path"] = data_dir + "/dataset-ms-example_parquet-0000-0001.parquet"
    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert pred_df["targets"][0] == "DDCA"


def test_mzml_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference for mzML input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    # Test prediction on mzml file
    temp_config["data_path"] = data_dir + "/example.mzML"
    temp_config["denovo"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


def test_mzxml_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference for mzxml input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    # Test prediction on mzxml file
    temp_config["data_path"] = data_dir + "/example.mzxml"
    temp_config["denovo"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


def test_preds_with_feature_fusion_smoke(
    instanovo_inference_config: DictConfig,
    tmp_path: Path,
) -> None:
    """Feature-enabled inference should still emit the standard prediction columns."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    with open_dict(temp_config):
        temp_config["data_path"] = str(tmp_path / "feature_test.parquet")
        temp_config["output_path"] = str(tmp_path / "feature_test_predictions.csv")
        temp_config["denovo"] = True
        temp_config["batch_size"] = 1
        temp_config["num_workers"] = 0
        temp_config["force_cpu"] = True
        temp_config["fp16"] = False
        temp_config["mps"] = False
        temp_config["use_knapsack"] = False
        temp_config["num_beams"] = 1
        temp_config["use_residue_features"] = True
        temp_config["use_prefix_features"] = True
        temp_config["feature_fusion"] = "add"

    apply_device_config(temp_config, "cpu")

    pl.DataFrame(
        {
            "precursor_mz": [251.0],
            "precursor_charge": [2],
            "mz_array": [[100.0, 150.0, 200.0]],
            "intensity_array": [[0.7, 0.2, 0.1]],
        }
    ).write_parquet(temp_config["data_path"])

    residue_set = ResidueSet({"A": 71.03711, "D": 115.02694, "K": 128.09496, "F": 147.06841})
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
    model_config = OmegaConf.create(
        {
            "n_peaks": 10,
            "min_mz": 50.0,
            "max_mz": 2500.0,
            "min_intensity": 0.01,
            "remove_precursor_tol": 2.0,
            "max_charge": 3,
            "use_residue_features": True,
            "use_prefix_features": True,
            "feature_fusion": "add",
        }
    )

    with patch.object(TransformerPredictor, "load_model", return_value=(model, model_config)):
        TransformerPredictor(temp_config).predict()

    pred_df = pl.read_csv(temp_config["output_path"])

    assert len(pred_df) == 1
    assert "predictions" in pred_df.columns
    assert "log_probs" in pred_df.columns
    assert pred_df["predictions"][0] is not None
