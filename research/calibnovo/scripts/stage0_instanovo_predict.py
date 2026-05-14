from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.calibnovo.scripts.stage0_candidate_table import run_stage0_candidate_table  # noqa: E402
from research.calibnovo.scripts.stage1_oracle_gap import run_stage1_oracle_gap  # noqa: E402


def run_instanovo_prediction_to_stage0(
    config: DictConfig,
    output_dir: Path,
    *,
    stage1_output_dir: Path | None = None,
    predictor_cls: type | None = None,
) -> None:
    """Run existing InstaNovo transformer prediction code, then build Stage 0 artifacts."""
    if predictor_cls is None:
        from instanovo.transformer.predict import TransformerPredictor

        predictor_cls = TransformerPredictor

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_output_path = output_dir / "instanovo_predictions.csv"

    config.output_path = str(prediction_output_path)
    config.save_all_predictions = True
    if config.get("num_beams", 1) < 2:
        config.num_beams = 5

    predictor_cls(config).predict()
    if config.get("data_path"):
        _enrich_prediction_output(prediction_output_path, Path(config.data_path))
    run_stage0_candidate_table(prediction_output_path, output_dir)
    if stage1_output_dir is not None:
        run_stage1_oracle_gap(output_dir / "candidate_table.parquet", stage1_output_dir)


def compose_instanovo_inference_config(config_name: str, overrides: list[str]) -> DictConfig:
    """Compose an InstaNovo inference config from the existing config directory."""
    from hydra import compose, initialize_config_dir

    config_dir = REPO_ROOT / "instanovo" / "configs" / "inference"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name=config_name, overrides=overrides)


def _enrich_prediction_output(prediction_output_path: Path, source_data_path: Path) -> None:
    """Persist prediction output enriched with source metadata for Stage 0 normalization."""
    import polars as pl

    from research.calibnovo.data.normalize_model_outputs import enrich_predictions_with_source_metadata

    predictions = pl.read_csv(prediction_output_path)
    enriched = enrich_predictions_with_source_metadata(predictions, source_data_path)
    if enriched.columns != predictions.columns:
        enriched.write_csv(prediction_output_path)


def main() -> None:
    """Parse CLI arguments and run InstaNovo prediction plus CalibNovo Stage 0."""
    parser = argparse.ArgumentParser(description="Run InstaNovo prediction and build CalibNovo Stage 0 artifacts.")
    parser.add_argument("--config-name", default="default")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage1-output-dir", type=Path)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as data_path=... instanovo_model=... denovo=False")
    args = parser.parse_args()

    config = compose_instanovo_inference_config(args.config_name, args.overrides)
    run_instanovo_prediction_to_stage0(config, args.output_dir, stage1_output_dir=args.stage1_output_dir)


if __name__ == "__main__":
    main()
