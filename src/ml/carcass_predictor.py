from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Literal
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.synthetic_generator import SyntheticPopulation
from src.ml.validation import (
    CohortSplit,
    CohortValidationMetrics,
    evaluate_cohort_predictions,
)


FEATURE_NAMES: tuple[str, ...] = (
    "sex",
    "finishing_system",
    "angus_fraction",
    "heterosis",
    "body_weight_yearling_kg",
    "average_daily_gain_kg",
    "dry_matter_intake_kg",
    "days_on_feed",
    "ultrasound_rea_cm2",
    "ultrasound_rib_fat_mm",
    "ultrasound_imf_pct",
    "gebv_carcass_weight",
    "gebv_marbling",
    "gebv_tenderness",
)


@dataclass(frozen=True, slots=True)
class MultiTraitCarcassResults:
    backend_used: str
    feature_names: tuple[str, ...]
    models: dict[str, Pipeline]
    predicted_carcass_weight_kg: NDArray[np.float64]
    predicted_marbling_score: NDArray[np.float64]
    predicted_tenderness_wbsf_kg: NDArray[np.float64]
    validation_metrics: dict[str, CohortValidationMetrics]
    feature_importances: dict[str, dict[str, float]]


def _resolve_lgbm_class() -> Any | None:
    try:
        module = importlib.import_module("lightgbm")
        return getattr(module, "LGBMRegressor", None)
    except Exception:
        return None


def build_tabular_feature_matrix(
    population: SyntheticPopulation,
    gebv_carcass_weight: NDArray[np.float64],
    gebv_marbling: NDArray[np.float64],
    gebv_tenderness: NDArray[np.float64],
) -> NDArray[np.float64]:
    n_animals = population.n_animals
    if (
        gebv_carcass_weight.size != n_animals
        or gebv_marbling.size != n_animals
        or gebv_tenderness.size != n_animals
    ):
        raise ValueError("All GEBV vectors must have length equal to population.n_animals.")

    columns = [
        population.sex.astype(np.float64),
        population.finishing_system.astype(np.float64),
        population.angus_fraction,
        population.heterosis,
        population.body_weight_yearling_kg,
        population.average_daily_gain_kg,
        population.dry_matter_intake_kg,
        population.days_on_feed,
        population.ultrasound_rea_cm2,
        population.ultrasound_rib_fat_mm,
        population.ultrasound_imf_pct,
        gebv_carcass_weight,
        gebv_marbling,
        gebv_tenderness,
    ]
    return np.column_stack(columns).astype(np.float64, copy=False)


def _create_regressor_pipeline(
    n_train: int,
    seed: int,
    backend: Literal["auto", "lightgbm", "hist_gbdt"],
) -> tuple[Pipeline, str]:
    lgbm_cls = _resolve_lgbm_class() if backend in ("auto", "lightgbm") else None
    if backend == "lightgbm" and lgbm_cls is None:
        raise RuntimeError("LightGBM backend requested but lightgbm is unavailable.")

    min_leaf = max(8, min(40, n_train // 35))
    if lgbm_cls is not None:
        estimator = lgbm_cls(
            n_estimators=160,
            learning_rate=0.05,
            num_leaves=23,
            max_depth=5,
            min_child_samples=min_leaf,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.90,
            reg_alpha=0.10,
            reg_lambda=1.00,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        backend_name = "lightgbm"
    else:
        estimator = HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.05,
            max_leaf_nodes=23,
            max_depth=5,
            min_samples_leaf=min_leaf,
            l2_regularization=1.0,
            random_state=seed,
        )
        backend_name = "hist_gbdt"

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )
    return pipeline, backend_name


def _extract_feature_importance(
    pipeline: Pipeline,
    x_val: NDArray[np.float64],
) -> dict[str, float]:
    regressor = pipeline.named_steps["regressor"]
    raw_imp = getattr(regressor, "feature_importances_", None)
    if raw_imp is not None:
        arr = np.asarray(raw_imp, dtype=np.float64)
    else:
        scaler = pipeline.named_steps["scaler"]
        x_scaled = scaler.transform(x_val)
        base_pred = regressor.predict(x_scaled)
        arr = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        for col_idx in range(len(FEATURE_NAMES)):
            x_perm = x_scaled.copy()
            x_perm[:, col_idx] = 0.0
            arr[col_idx] = float(np.mean(np.abs(base_pred - regressor.predict(x_perm))))

    total = float(np.sum(arr))
    norm_arr = arr / total if total > 1e-12 else np.zeros_like(arr)
    return {
        feat_name: float(val)
        for feat_name, val in zip(FEATURE_NAMES, norm_arr, strict=True)
    }


def train_and_validate_carcass_models(
    feature_matrix: NDArray[np.float64],
    hot_carcass_weight_kg: NDArray[np.float64],
    marbling_score: NDArray[np.float64],
    tenderness_shear_force_kg: NDArray[np.float64],
    cohort_split: CohortSplit,
    seed: int = 42,
    backend: Literal["auto", "lightgbm", "hist_gbdt"] = "auto",
) -> MultiTraitCarcassResults:
    n_samples, n_features = feature_matrix.shape
    if n_features != len(FEATURE_NAMES):
        raise ValueError("feature_matrix column count does not match FEATURE_NAMES.")

    train_idx = cohort_split.train_indices
    test_idx = cohort_split.test_indices
    if bool(np.any(cohort_split.train_mask & cohort_split.test_mask)):
        raise RuntimeError("Data leakage guard triggered: train and test masks overlap.")

    x_train = np.array(feature_matrix[train_idx], dtype=np.float64, copy=True)
    x_test = np.array(feature_matrix[test_idx], dtype=np.float64, copy=True)
    n_train = int(train_idx.size)

    targets: dict[str, NDArray[np.float64]] = {
        "hot_carcass_weight_kg": hot_carcass_weight_kg,
        "marbling_score": marbling_score,
        "tenderness_shear_force_kg": tenderness_shear_force_kg,
    }

    models: dict[str, Pipeline] = {}
    predictions_all: dict[str, NDArray[np.float64]] = {}
    metrics_map: dict[str, CohortValidationMetrics] = {}
    importances_map: dict[str, dict[str, float]] = {}
    backend_used = "lightgbm"

    for offset, (trait_name, target_vec) in enumerate(targets.items()):
        if target_vec.size != n_samples:
            raise ValueError(f"Target {trait_name} length mismatch.")
        y_train = np.array(target_vec[train_idx], dtype=np.float64, copy=True)
        y_test = np.array(target_vec[test_idx], dtype=np.float64, copy=True)

        pipe, backend_used = _create_regressor_pipeline(
            n_train=n_train,
            seed=seed + offset * 17,
            backend=backend,
        )
        pipe.fit(x_train, y_train)

        y_test_pred = np.asarray(pipe.predict(x_test), dtype=np.float64)
        y_all_pred = np.asarray(pipe.predict(feature_matrix), dtype=np.float64)

        val_metrics = evaluate_cohort_predictions(
            trait_name=trait_name,
            y_true=y_test,
            y_pred=y_test_pred,
            n_train=n_train,
            n_bins=5,
        )

        models[trait_name] = pipe
        predictions_all[trait_name] = y_all_pred
        metrics_map[trait_name] = val_metrics
        importances_map[trait_name] = _extract_feature_importance(pipe, x_test)

    return MultiTraitCarcassResults(
        backend_used=backend_used,
        feature_names=FEATURE_NAMES,
        models=models,
        predicted_carcass_weight_kg=predictions_all["hot_carcass_weight_kg"],
        predicted_marbling_score=predictions_all["marbling_score"],
        predicted_tenderness_wbsf_kg=predictions_all["tenderness_shear_force_kg"],
        validation_metrics=metrics_map,
        feature_importances=importances_map,
    )
