"""Shared validation and array helpers for point-observation sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import PointObservationSet


def nearest_time_key(
    observation_time: datetime,
    analysis_time: datetime,
    *tie_breakers: object,
) -> tuple[object, ...]:
    """Order observations by distance to analysis, then earlier valid time.

    Additional values provide deterministic source-specific tie breakers.  They
    are considered only when two reports have the same valid time.
    """
    return (
        abs((observation_time - analysis_time).total_seconds()),
        observation_time,
        *tie_breakers,
    )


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
