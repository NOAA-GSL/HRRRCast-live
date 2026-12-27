"""Shared validation and array helpers for point-observation sources."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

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


def resolve_default_variance(value: float | None, *, label: str) -> float:
    """Require one finite positive normalized-space variance for a source."""
    if value is None:
        raise ValueError(f"{label} configuration must define default_variance.")
    variance = float(value)
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError(f"{label} default_variance must be finite and positive.")
    return variance


def normalized_point_arrays(
    physical_values: np.ndarray,
    mean: float,
    standard_deviation: float,
    normalized_variance: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize one point channel and attach normalized-space variances."""
    physical = np.asarray(physical_values, dtype=np.float32)
    variance = np.asarray(normalized_variance, dtype=np.float32)
    normalized = ((physical - mean) / standard_deviation)[None, :].astype(
        np.float32
    )
    variances = np.broadcast_to(
        variance, physical.shape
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
