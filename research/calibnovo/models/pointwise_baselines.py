from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class LogisticReranker:
    """Small deterministic logistic regression scorer for candidate-level baselines."""

    feature_columns: list[str]
    mean: FloatArray
    scale: FloatArray
    weights: FloatArray
    bias: float

    def predict_proba(self, table: pl.DataFrame) -> FloatArray:
        """Predict candidate correctness probability."""
        x = (_to_numpy(table, self.feature_columns) - self.mean) / self.scale
        return _sigmoid(_linear_score(x, self.weights, self.bias))


@dataclass(frozen=True)
class SklearnProbabilityReranker:
    """Thin wrapper for sklearn classifiers used as cheap candidate scorers."""

    feature_columns: list[str]
    estimator: Any
    positive_class_index: int

    def predict_proba(self, table: pl.DataFrame) -> FloatArray:
        """Predict candidate correctness probability."""
        probabilities = self.estimator.predict_proba(_to_numpy(table, self.feature_columns))
        return cast(FloatArray, probabilities[:, self.positive_class_index].astype(np.float64))


def fit_logistic_reranker(train_table: pl.DataFrame, feature_columns: list[str]) -> LogisticReranker:
    """Fit a logistic regression candidate scorer on numeric candidate features."""
    y = np.asarray(train_table["y_correct"].to_list(), dtype=np.float64)
    if len(set(y.tolist())) < 2:
        raise ValueError("logistic reranker requires both positive and negative candidates in the train split")

    x_raw = _to_numpy(train_table, feature_columns)
    mean = x_raw.mean(axis=0)
    scale = x_raw.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    x = (x_raw - mean) / scale

    positive_weight = len(y) / (2.0 * max(float(y.sum()), 1.0))
    negative_weight = len(y) / (2.0 * max(float((1.0 - y).sum()), 1.0))
    sample_weight = np.where(y == 1.0, positive_weight, negative_weight)

    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    learning_rate = 0.01
    l2 = 0.001
    for _ in range(500):
        probabilities = _sigmoid(_linear_score(x, weights, bias))
        residual = (probabilities - y) * sample_weight
        gradient = (x * residual[:, np.newaxis]).mean(axis=0) + l2 * weights
        weights -= learning_rate * np.clip(gradient, -10.0, 10.0)
        weights = np.clip(weights, -20.0, 20.0)
        bias -= learning_rate * float(np.clip(residual.mean(), -10.0, 10.0))
        bias = float(np.clip(bias, -20.0, 20.0))

    return LogisticReranker(feature_columns=feature_columns, mean=mean, scale=scale, weights=weights, bias=bias)


def fit_hist_gradient_boosting_reranker(
    train_table: pl.DataFrame,
    feature_columns: list[str],
    *,
    label_column: str = "y_correct",
    random_state: int = 7,
    max_iter: int = 30,
    learning_rate: float = 0.03,
    max_leaf_nodes: int = 3,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
) -> SklearnProbabilityReranker:
    """Fit a deterministic shallow histogram-gradient boosting reranker."""
    y = np.asarray(train_table[label_column].to_list(), dtype=np.int64)
    if len(set(y.tolist())) < 2:
        raise ValueError("hist-gradient boosting reranker requires both positive and negative candidates in the train split")

    estimator = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=random_state,
    )
    estimator.fit(_to_numpy(train_table, feature_columns), y, sample_weight=compute_sample_weight("balanced", y))
    positive_class_index = list(estimator.classes_).index(1)
    return SklearnProbabilityReranker(
        feature_columns=feature_columns,
        estimator=estimator,
        positive_class_index=positive_class_index,
    )


def score_with_model(table: pl.DataFrame, model: LogisticReranker | SklearnProbabilityReranker, output_column: str) -> pl.DataFrame:
    """Add model probability scores for candidate correctness."""
    return table.with_columns(pl.Series(output_column, model.predict_proba(table)))


def _to_numpy(table: pl.DataFrame, feature_columns: list[str]) -> FloatArray:
    values = table.select(feature_columns).to_numpy().astype(np.float64)
    return cast(FloatArray, np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0))


def _sigmoid(values: FloatArray) -> FloatArray:
    clipped = np.clip(values, -40.0, 40.0)
    return cast(FloatArray, 1.0 / (1.0 + np.exp(-clipped)))


def _linear_score(x: FloatArray, weights: FloatArray, bias: float) -> FloatArray:
    return cast(FloatArray, (x * weights).sum(axis=1) + bias)
