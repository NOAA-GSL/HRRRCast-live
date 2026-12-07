"""Observation overlays for HRRRCast forecast plots.

Prepared observations are stored in normalized model space.  This module loads
canonical point and dense NPZ archives, converts matching channels back to
physical units, and draws them without coupling the observation schemas to
Matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib.colors as mcolors
import numpy as np
import xarray as xr

from transform import inverse_log_transform_array, inverse_neg_log_transform_array

from .schema import DenseObservationSet, ObservationKind, PointObservationSet, as_utc


LOGGER = logging.getLogger(__name__)

DEFAULT_NORMALIZATION_FILE = (
    Path(__file__).resolve().parents[2] / "net-diffusion" / "normalize-stats.nc"
)

PL_VARS = ("UGRD", "VGRD", "VVEL", "TMP", "HGT", "SPFH")
SFC_VARS = (
    "PRES", "MSLMA", "REFC", "T2M", "UGRD10M", "VGRD10M",
    "UGRD80M", "VGRD80M", "D2M", "TCDC", "LCDC", "MCDC",
    "HCDC", "VIS", "APCP", "HGTCC", "CAPE", "CIN",
)
LEVELS = (200, 300, 350, 400, 450, 500, 550, 600, 650, 700,
          750, 800, 825, 850, 875, 900, 925, 950, 975, 1000)
_POINT_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<", ">")


def _archive_kind(path: Path) -> ObservationKind:
    with np.load(path, allow_pickle=False) as archive:
        if "kind" not in archive:
            raise ValueError(f"Observation archive {path} has no 'kind' header.")
        value = str(np.asarray(archive["kind"]).reshape(()).item())
    try:
        return ObservationKind(value)
    except ValueError as exc:
        raise ValueError(f"Observation archive {path} has unknown kind {value!r}.") from exc


def _channel_for_variable(var_name: str, level: int | float | None) -> int | None:
    if level is not None and var_name in PL_VARS:
        try:
            level_index = LEVELS.index(int(level))
        except ValueError:
            return None
        return PL_VARS.index(var_name) * len(LEVELS) + level_index
    if level is None and var_name in SFC_VARS:
        return len(PL_VARS) * len(LEVELS) + SFC_VARS.index(var_name)
    return None


def fractional_grid_to_lat_lon(
    locations: np.ndarray,
    grid_latitudes: np.ndarray,
    grid_longitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample HRRR latitude/longitude at fractional ``(y, x)`` points."""
    locations = np.asarray(locations, dtype=np.float64)
    latitudes = np.asarray(grid_latitudes, dtype=np.float64)
    longitudes = np.asarray(grid_longitudes, dtype=np.float64)
    if locations.ndim != 2 or locations.shape[1] < 2:
        raise ValueError("Point locations must have shape (observations, >=2).")
    if latitudes.ndim != 2 or longitudes.shape != latitudes.shape:
        raise ValueError("HRRR latitude/longitude grids must be matching rank-2 arrays.")

    y = locations[:, 0]
    x = locations[:, 1]
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(x)):
        raise ValueError("Point grid coordinates must be finite.")
    if np.any((y < 0) | (y > latitudes.shape[0] - 1)) or np.any(
        (x < 0) | (x > latitudes.shape[1] - 1)
    ):
        raise ValueError("Point grid coordinates lie outside the HRRR grid.")

    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, latitudes.shape[0] - 1)
    x1 = np.minimum(x0 + 1, latitudes.shape[1] - 1)
    wy = y - y0
    wx = x - x0

    def interpolate(field: np.ndarray) -> np.ndarray:
        return (
            field[y0, x0] * (1.0 - wy) * (1.0 - wx)
            + field[y0, x1] * (1.0 - wy) * wx
            + field[y1, x0] * wy * (1.0 - wx)
            + field[y1, x1] * wy * wx
        )

    return interpolate(latitudes), interpolate(longitudes)


class _NormalizationCache:
    def __init__(self, override_path: str | Path | None = None):
        self.override_path = Path(override_path) if override_path else None
        self._stats: dict[tuple[Path, str, int | None], tuple[float, float]] = {}

    def physical_values(
        self,
        values: np.ndarray,
        metadata: Any,
        variable: str,
        level: int | float | None,
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if metadata.normalized:
            configured_path = metadata.attributes.get("normalization_file")
            recorded_path = Path(configured_path) if configured_path else None
            if self.override_path is not None:
                path = self.override_path
            elif recorded_path is not None and recorded_path.is_file():
                path = recorded_path
            else:
                path = DEFAULT_NORMALIZATION_FILE
                if recorded_path is not None:
                    LOGGER.warning(
                        "Recorded normalization file %s is unavailable; using %s.",
                        recorded_path,
                        path,
                    )
            key = (path, variable, int(level) if level is not None else None)
            if key not in self._stats:
                if not path.is_file():
                    raise FileNotFoundError(f"Observation normalization file not found: {path}")
                with xr.open_dataset(path) as dataset:
                    if variable not in dataset:
                        raise KeyError(
                            f"Normalization file {path} has no variable {variable!r}."
                        )
                    statistics = np.asarray(dataset[variable].values)
                if statistics.ndim == 0 or statistics.shape[0] < 2:
                    raise ValueError(f"Malformed normalization statistics for {variable!r}.")
                if level is not None:
                    try:
                        level_index = LEVELS.index(int(level))
                    except ValueError as exc:
                        raise ValueError(f"Unsupported model pressure level {level}.") from exc
                    if statistics.ndim < 2 or level_index >= statistics.shape[1]:
                        raise ValueError(
                            f"Normalization statistics for {variable!r} do not include {level} hPa."
                        )
                    mean = float(statistics[0, level_index])
                    std = float(statistics[1, level_index])
                else:
                    mean = float(np.nanmean(statistics[0]))
                    std = float(np.nanmean(statistics[1]))
                if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
                    raise ValueError(f"Invalid normalization statistics for {variable!r}.")
                self._stats[key] = (mean, std)
            mean, std = self._stats[key]
            values = values * np.float32(std) + np.float32(mean)

        transforms = metadata.attributes.get("transforms", {})
        if not isinstance(transforms, dict):
            raise ValueError("Observation transforms metadata must be an object.")
        transform = transforms.get(variable, metadata.attributes.get("transform"))
        if (
            transform in (None, "none")
            and variable == "VIS"
            and "log1p" in str(metadata.attributes.get("visibility_processing", ""))
        ):
            # Compatibility with METAR VIS archives written before the
            # per-variable transforms metadata was added.
            transform = "log1p"
        if transform in (None, "none"):
            return values
        if transform == "log1p":
            return np.asarray(inverse_log_transform_array(values), dtype=np.float32)
        if transform in {"signed_log1p", "neg_log1p"}:
            return np.asarray(inverse_neg_log_transform_array(values), dtype=np.float32)
        raise ValueError(f"Unsupported observation transform {transform!r}.")


@dataclass(frozen=True)
class _LoadedObservation:
    path: Path
    data: PointObservationSet | DenseObservationSet


class ObservationOverlay:
    """A collection of prepared observations that can be drawn on forecast axes."""

    def __init__(
        self,
        observations: Sequence[_LoadedObservation],
        normalization_file: str | Path | None = None,
    ) -> None:
        self.observations = tuple(observations)
        self._normalization = _NormalizationCache(normalization_file)

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        analysis_time: datetime,
        *,
        normalization_file: str | Path | None = None,
    ) -> "ObservationOverlay":
        directory = Path(directory)
        expected_time = as_utc(analysis_time)
        loaded: list[_LoadedObservation] = []
        for path in sorted(directory.glob("*_obs.npz")):
            try:
                kind = _archive_kind(path)
                data: PointObservationSet | DenseObservationSet
                if kind is ObservationKind.POINT:
                    data = PointObservationSet.load_npz(path)
                else:
                    data = DenseObservationSet.load_npz(path)
                if data.metadata.analysis_time != expected_time:
                    LOGGER.warning(
                        "Skipping observation archive %s for analysis %s (expected %s).",
                        path,
                        data.metadata.analysis_time,
                        expected_time,
                    )
                    continue
                loaded.append(_LoadedObservation(path, data))
            except (KeyError, OSError, TypeError, ValueError):
                LOGGER.warning("Skipping invalid observation archive %s.", path, exc_info=True)
        if not loaded:
            LOGGER.warning("No prepared observation archives found in %s.", directory)
        else:
            LOGGER.info("Loaded %d observation archives from %s.", len(loaded), directory)
        return cls(loaded, normalization_file)

    def add_to_axes(
        self,
        ax: Any,
        *,
        var_name: str,
        level: int | float | None,
        grid_latitudes: np.ndarray,
        grid_longitudes: np.ndarray,
        cmap: Any,
        norm: mcolors.Normalize | None,
        vmin: float | None,
        vmax: float | None,
        batch_index: int = 0,
    ) -> int:
        """Draw observations matching one forecast variable and return value count."""
        channel = _channel_for_variable(var_name, level)
        count = 0
        point_source_index = 0
        for loaded in self.observations:
            data = loaded.data
            try:
                if isinstance(data, PointObservationSet):
                    if channel is None or channel not in data.channels:
                        continue
                    if not 0 <= batch_index < data.values[channel].shape[0]:
                        raise IndexError(
                            f"Batch {batch_index} is unavailable in {loaded.path}."
                        )
                    values = self._normalization.physical_values(
                        data.values[channel][batch_index], data.metadata, var_name, level
                    )
                    latitudes, longitudes = fractional_grid_to_lat_lon(
                        data.locations[channel], grid_latitudes, grid_longitudes
                    )
                    finite = np.isfinite(values) & np.isfinite(latitudes) & np.isfinite(longitudes)
                    if not np.any(finite):
                        continue
                    ax.scatter(
                        longitudes[finite],
                        latitudes[finite],
                        c=values[finite],
                        s=24,
                        marker=_POINT_MARKERS[point_source_index % len(_POINT_MARKERS)],
                        cmap=cmap,
                        norm=norm,
                        vmin=None if norm is not None else vmin,
                        vmax=None if norm is not None else vmax,
                        edgecolors="black",
                        linewidths=0.45,
                        zorder=8,
                        label=f"{data.metadata.source_id} obs",
                    )
                    point_source_index += 1
                    count += int(np.count_nonzero(finite))
                else:
                    variables = data.metadata.attributes.get("variables")
                    if variables is None:
                        single_variable = data.metadata.attributes.get("variable")
                        variables = [single_variable] if single_variable else []
                    variables = [str(value) for value in variables]
                    if var_name not in variables or level is not None:
                        continue
                    dense_channel = variables.index(var_name)
                    if dense_channel >= data.values.shape[-1]:
                        raise ValueError(
                            f"Dense channel metadata in {loaded.path} does not match its values."
                        )
                    if not 0 <= batch_index < data.values.shape[0]:
                        raise IndexError(
                            f"Batch {batch_index} is unavailable in {loaded.path}."
                        )
                    values = self._normalization.physical_values(
                        data.values[batch_index, :, :, dense_channel],
                        data.metadata,
                        var_name,
                        None,
                    )
                    valid = np.broadcast_to(data.valid_mask, data.values.shape)[
                        batch_index, :, :, dense_channel
                    ]
                    values = np.where(valid & np.isfinite(values), values, np.nan)
                    valid_count = int(np.count_nonzero(np.isfinite(values)))
                    if valid_count == 0:
                        continue
                    latitudes = data.latitudes if data.latitudes is not None else grid_latitudes
                    longitudes = data.longitudes if data.longitudes is not None else grid_longitudes
                    if latitudes.shape != values.shape or longitudes.shape != values.shape:
                        raise ValueError(
                            f"Dense observation grid in {loaded.path} does not match its values."
                        )
                    if norm is not None and hasattr(norm, "boundaries"):
                        levels = np.asarray(norm.boundaries, dtype=float)
                        levels = levels[(levels >= np.nanmin(values)) & (levels <= np.nanmax(values))]
                    else:
                        low = max(float(np.nanmin(values)), float(vmin)) if vmin is not None else float(np.nanmin(values))
                        high = min(float(np.nanmax(values)), float(vmax)) if vmax is not None else float(np.nanmax(values))
                        levels = np.linspace(low, high, 8) if high > low else np.asarray([])
                    if levels.size:
                        contours = ax.contour(
                            longitudes,
                            latitudes,
                            values,
                            levels=levels,
                            colors="black",
                            linewidths=0.7,
                            linestyles="dashed",
                            alpha=0.8,
                            zorder=7,
                        )
                        ax.clabel(contours, inline=True, fontsize=5, fmt="%g")
                        # A proxy artist gives dense contours a useful legend entry.
                        ax.plot([], [], color="black", linestyle="dashed", linewidth=0.8,
                                label=f"{data.metadata.source_id} obs")
                    count += valid_count
            except (IndexError, KeyError, OSError, TypeError, ValueError):
                LOGGER.warning(
                    "Could not overlay %s observations from %s on %s.",
                    data.metadata.source_id,
                    loaded.path,
                    var_name,
                    exc_info=True,
                )
        if count:
            ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
        return count
