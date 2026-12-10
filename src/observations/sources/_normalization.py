"""Shared lookup and validation of model normalization statistics."""

from __future__ import annotations

import numpy as np
import xarray as xr


def surface_normalization_stats(
    dataset: xr.Dataset, variable: str
) -> tuple[float, float]:
    """Return a surface variable's spatially reduced mean and standard deviation."""
    if variable not in dataset:
        raise KeyError(f"Normalization variable {variable!r} is missing.")
    statistics = np.asarray(dataset[variable].values, dtype=np.float64)
    if statistics.ndim == 0 or statistics.shape[0] < 2:
        raise ValueError(
            f"Normalization statistics for {variable!r} must contain mean and std."
        )
    mean = float(np.nanmean(statistics[0]))
    standard_deviation = float(np.nanmean(statistics[1]))
    _validate_normalization(variable, mean, standard_deviation)
    return mean, standard_deviation


def pressure_normalization_stats(
    dataset: xr.Dataset, variable: str, level_index: int
) -> tuple[float, float]:
    """Return a pressure variable's mean/std at one canonical level index."""
    if variable not in dataset:
        raise KeyError(f"Normalization variable {variable!r} is missing.")
    statistics = np.asarray(dataset[variable].values, dtype=np.float64)
    if statistics.ndim == 1:
        values = statistics
    elif statistics.ndim >= 2:
        if not 0 <= level_index < statistics.shape[1]:
            raise IndexError(
                f"Normalization variable {variable!r} has no level index "
                f"{level_index}."
            )
        values = statistics[:, level_index]
    else:
        raise ValueError(f"Normalization variable {variable!r} has invalid shape.")
    if values.size < 2:
        raise ValueError(f"Normalization variable {variable!r} has invalid shape.")
    mean, standard_deviation = float(values[0]), float(values[1])
    _validate_normalization(variable, mean, standard_deviation)
    return mean, standard_deviation


def _validate_normalization(
    variable: str, mean: float, standard_deviation: float
) -> None:
    if (
        not np.isfinite(mean)
        or not np.isfinite(standard_deviation)
        or standard_deviation <= 0.0
    ):
        raise ValueError(
            f"Normalization mean/std for {variable!r} must be finite and std positive."
        )
