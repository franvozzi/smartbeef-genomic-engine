from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    bin_index: int
    count: int
    mean_predicted: float
    mean_observed: float


@dataclass(frozen=True, slots=True)
class CohortValidationMetrics:
    trait_name: str
    n_train: int
    n_test: int
    rmse: float
    mae: float
    r2: float
    pearson_r: float
    regression_slope_b1: float
    regression_intercept_b0: float
    mean_calibration_bias: float
    calibration_error: float
    calibration_bins: tuple[CalibrationBin, ...]


@dataclass(frozen=True, slots=True)
class CohortSplit:
    train_mask: NDArray[np.bool_]
    test_mask: NDArray[np.bool_]
    train_indices: NDArray[np.int32]
    test_indices: NDArray[np.int32]
    train_cohorts: tuple[int, ...]
    test_cohort: int


def split_cohorts_temporal(generation: NDArray[np.int32]) -> CohortSplit:
    if generation.ndim != 1 or generation.size == 0:
        raise ValueError("generation must be a non-empty 1D array.")

    unique_cohorts = np.unique(generation)
    if unique_cohorts.size < 2:
        raise ValueError("At least two distinct cohorts are required for temporal validation.")

    youngest_cohort = int(unique_cohorts[-1])
    train_mask = np.asarray(generation < youngest_cohort, dtype=np.bool_)
    test_mask = np.asarray(generation == youngest_cohort, dtype=np.bool_)

    if bool(np.any(train_mask & test_mask)):
        raise RuntimeError("Cohort split overlap detected.")

    train_indices = np.flatnonzero(train_mask).astype(np.int32)
    test_indices = np.flatnonzero(test_mask).astype(np.int32)
    if train_indices.size == 0 or test_indices.size == 0:
        raise ValueError("Both train and test cohort partitions must be non-empty.")

    if int(np.max(generation[train_indices])) >= int(np.min(generation[test_indices])):
        raise RuntimeError("Temporal ordering violated between train and test cohorts.")

    train_cohorts = tuple(int(c) for c in unique_cohorts[:-1])
    return CohortSplit(
        train_mask=train_mask,
        test_mask=test_mask,
        train_indices=train_indices,
        test_indices=test_indices,
        train_cohorts=train_cohorts,
        test_cohort=youngest_cohort,
    )


def evaluate_cohort_predictions(
    trait_name: str,
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    n_train: int,
    n_bins: int = 5,
) -> CohortValidationMetrics:
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of identical length.")
    n_test = int(y_true.size)
    if n_test < 2:
        raise ValueError("At least two test observations are required for validation metrics.")

    obs = y_true.astype(np.float64, copy=False)
    pred = y_pred.astype(np.float64, copy=False)
    errors = pred - obs

    rmse = float(np.sqrt(np.mean(errors * errors)))
    mae = float(np.mean(np.abs(errors)))

    obs_mean = float(np.mean(obs))
    pred_mean = float(np.mean(pred))
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs_mean) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    obs_centered = obs - obs_mean
    pred_centered = pred - pred_mean
    var_pred = float(np.mean(pred_centered * pred_centered))
    var_obs = float(np.mean(obs_centered * obs_centered))
    cov_obs_pred = float(np.mean(obs_centered * pred_centered))

    if var_pred > 1e-12:
        slope_b1 = cov_obs_pred / var_pred
    else:
        slope_b1 = 0.0
    intercept_b0 = obs_mean - slope_b1 * pred_mean

    denom_corr = float(np.sqrt(var_obs * var_pred))
    pearson_r = cov_obs_pred / denom_corr if denom_corr > 1e-12 else 0.0
    mean_bias = pred_mean - obs_mean

    effective_bins = max(1, min(n_bins, n_test))
    order = np.argsort(pred, kind="mergesort")
    index_chunks = np.array_split(order, effective_bins)

    bins_list: list[CalibrationBin] = []
    weighted_cal_error = 0.0
    for bin_idx, chunk in enumerate(index_chunks):
        if chunk.size == 0:
            continue
        b_pred = float(np.mean(pred[chunk]))
        b_obs = float(np.mean(obs[chunk]))
        b_count = int(chunk.size)
        weighted_cal_error += (b_count / float(n_test)) * abs(b_pred - b_obs)
        bins_list.append(
            CalibrationBin(
                bin_index=bin_idx,
                count=b_count,
                mean_predicted=b_pred,
                mean_observed=b_obs,
            )
        )

    return CohortValidationMetrics(
        trait_name=trait_name,
        n_train=n_train,
        n_test=n_test,
        rmse=rmse,
        mae=mae,
        r2=r2,
        pearson_r=pearson_r,
        regression_slope_b1=slope_b1,
        regression_intercept_b0=intercept_b0,
        mean_calibration_bias=mean_bias,
        calibration_error=weighted_cal_error,
        calibration_bins=tuple(bins_list),
    )
