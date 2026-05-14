from __future__ import annotations

import polars as pl

from research.calibnovo.features.consensus_features import CONSENSUS_FEATURE_COLUMNS, add_consensus_features
from research.calibnovo.features.pointwise_features import POINTWISE_FEATURE_COLUMNS, add_pointwise_features
from research.calibnovo.features.sequence_features import SEQUENCE_FEATURE_COLUMNS, add_sequence_features
from research.calibnovo.features.setwise_features import SETWISE_FEATURE_COLUMNS, add_setwise_features

POINTWISE_MODEL_FEATURES = POINTWISE_FEATURE_COLUMNS
CANDIDATE_SET_MODEL_FEATURES = POINTWISE_FEATURE_COLUMNS + SETWISE_FEATURE_COLUMNS + CONSENSUS_FEATURE_COLUMNS + SEQUENCE_FEATURE_COLUMNS


def build_candidate_features(candidate_table: pl.DataFrame) -> pl.DataFrame:
    """Build the Stage 2 pointwise, setwise, and consensus feature table."""
    featured = add_pointwise_features(candidate_table)
    featured = add_setwise_features(featured)
    featured = add_consensus_features(featured)
    return add_sequence_features(featured)
