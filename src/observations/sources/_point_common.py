"""Shared validation and array helpers for point-observation sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ..schema import PointObservationSet


def surface_normalization_stats(
    dataset: xr.Dataset, variable: str
) -> tuple[float, float]:
    """Return surface mean/std using the plotting inverse's reduction semantics."""
    if variable not in dataset:
        raise KeyError(f"Normalization variable {variable!r} is missing.")
    statistics = np.asarray(dataset[variable].values, dtype=np.float64)
    if statistics.ndim == 0 or statistics.shape[0] < 2:
        raise ValueError(f"Normalization variable {variable!r} has invalid shape.")
    mean = float(np.nanmean(statistics[0]))
    standard_deviation = float(np.nanmean(statistics[1]))
    _validate_normalization(variable, mean, standard_deviation)
    return mean, standard_deviation


def pressure_normalization_stats(
    dataset: xr.Dataset, variable: str, level_index: int
) -> tuple[float, float]:
    """Return pressure-level mean/std from a canonical level index."""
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
        raise ValueError(f"Invalid normalization statistics for {variable!r}.")


def resolve_error_stddevs(
    options: Mapping[str, Any],
    variables: Sequence[str],
    *,
    label: str,
    default: float | None = None,
) -> dict[str, float]:
    """Validate configured physical-space error standard deviations."""
    configured = options.get("error_stddevs", {})
    if not isinstance(configured, Mapping):
        raise ValueError(f"{label} error_stddevs must be an object.")
    missing = sorted(set(variables) - set(configured))
    if missing and default is None:
        raise ValueError(f"{label} is missing error stddevs for {missing}.")
    errors: dict[str, float] = {}
    for variable in variables:
        value = float(configured.get(variable, default))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"{label} error stddev for {variable!r} must be finite and positive."
            )
        errors[variable] = value
    return errors


def normalized_point_arrays(
    physical_values: np.ndarray,
    mean: float,
    standard_deviation: float,
    error_stddev: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize one point channel and convert physical errors to variances."""
    physical = np.asarray(physical_values, dtype=np.float32)
    errors = np.asarray(error_stddev, dtype=np.float64)
    normalized = ((physical - mean) / standard_deviation)[None, :].astype(
        np.float32
    )
    variances = np.broadcast_to(
        np.square(errors / standard_deviation), physical.shape
    )[None, :].astype(np.float32, copy=True)
    return normalized, variances


def save_point_observations(
    observations: PointObservationSet, output_path: str | Path
) -> Path:
    """Create the destination directory and serialize point observations."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(path)
    return path
