"""Small, format-level helpers shared by MADIS observation sources.

Source-specific selection, quality control, and physical conversions stay in
their source modules.  Only mechanics of the common MADIS NetCDF format belong
here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Collection

import numpy as np
import xarray as xr

from ..config import ObservationSourceConfig
from ..schema import ObservationKind


def validate_point_source(
    config: ObservationSourceConfig,
    expected_source_type: str,
    label: str,
    operation: str,
) -> None:
    """Require the expected MADIS source type and point representation."""
    if config.source_type != expected_source_type:
        raise ValueError(
            f"{label} {operation} requires source_type={expected_source_type!r}."
        )
    if config.representation is not ObservationKind.POINT:
        raise ValueError(f"{label} observations must use the point representation.")


def decode_strings(values: Any) -> np.ndarray:
    """Decode fixed-width or character-array MADIS strings and trim padding."""
    array = np.asarray(values)
    if array.ndim > 1 and array.dtype.kind in "SU":
        if array.dtype.kind == "S":
            return np.asarray(
                [
                    b"".join(row.tolist()).decode("utf-8", errors="replace").strip()
                    for row in array
                ]
            )
        return np.asarray(["".join(row.tolist()).strip() for row in array])
    if array.dtype.kind == "S":
        return np.char.strip(np.char.decode(array, "utf-8", errors="replace"))
    return np.char.strip(array.astype(str))


def numbers(
    dataset: xr.Dataset,
    name: str,
    size: int,
    default: float = np.nan,
) -> np.ndarray:
    """Read one-dimensional numeric values and replace MADIS fill values."""
    if name not in dataset:
        return np.full(size, default, dtype=np.float64)
    values = np.asarray(dataset[name].values, dtype=np.float64)
    if values.shape != (size,):
        raise ValueError(f"MADIS variable {name!r} must have shape ({size},).")
    values = values.copy()
    values[~np.isfinite(values) | (np.abs(values) >= 9.0e30)] = np.nan
    return values


def strings(dataset: xr.Dataset, name: str, size: int) -> np.ndarray:
    """Read one-dimensional string values, returning blanks when absent."""
    if name not in dataset:
        return np.full(size, "", dtype=str)
    values = decode_strings(dataset[name].values)
    if values.shape != (size,):
        raise ValueError(f"MADIS variable {name!r} must have {size} records.")
    return values.astype(str)


def qc_passes(
    descriptor: str,
    rejected: Collection[str],
    *,
    case_sensitive: bool = False,
) -> bool:
    """Return whether a trimmed MADIS summary-QC descriptor is accepted."""
    value = descriptor.strip()
    if not case_sensitive:
        value = value.upper()
    return value not in rejected


def epoch_time(value: float) -> datetime | None:
    """Convert a finite Unix timestamp to UTC, or return ``None`` if invalid."""
    if not np.isfinite(value):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None