"""Shared grid loading, coordinate transforms, and dense regridding utilities."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import numpy as np


_EARTH_RADIUS_KM = 6371.0088
_HRRR_STANDARD_PARALLEL_DEGREES = 38.5
_HRRR_CENTRAL_LONGITUDE_DEGREES = -97.5
_HRRR_LATITUDE_OF_ORIGIN_DEGREES = 38.5


def find_hrrr_grid_file(
    base_directory: str | Path,
    analysis_time: datetime,
) -> Path:
    """Find an IC GRIB file that carries the canonical HRRR grid definition."""
    cycle_directory = (
        Path(base_directory)
        / analysis_time.strftime("%Y%m%d")
        / analysis_time.strftime("%H")
    )
    file_date = analysis_time.strftime("%Y%m%d_%H")
    candidates = [
        *sorted(cycle_directory.glob(f"hrrrcast_{file_date}_f??.grib2")),
        cycle_directory / f"hrrr_{file_date}_surface.grib2",
        cycle_directory / f"hrrr_{file_date}_pressure.grib2",
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        "No HRRRCast or HRRR IC GRIB file is available to provide the target "
        f"grid in {cycle_directory}. Run get_ics.py before grid-dependent "
        "preparation."
    )


def load_hrrr_grid(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the HRRR latitude/longitude grid from GRIB2 or an NPZ archive."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "lats" not in archive or "lons" not in archive:
                raise ValueError("HRRR grid NPZ must contain 'lats' and 'lons'.")
            latitudes = np.asarray(archive["lats"], dtype=np.float32)
            longitudes = np.asarray(archive["lons"], dtype=np.float32)
    else:
        try:
            import pygrib
        except ImportError as exc:
            raise ImportError(
                "Loading an HRRR GRIB grid requires the 'pygrib' package."
            ) from exc
        messages = pygrib.open(str(path))
        try:
            latitudes, longitudes = messages[1].latlons()
        finally:
            messages.close()
        latitudes = np.asarray(latitudes, dtype=np.float32)
        longitudes = np.asarray(longitudes, dtype=np.float32)

    _validate_grid(latitudes, longitudes, "HRRR")
    if not np.all(np.isfinite(latitudes)) or not np.all(np.isfinite(longitudes)):
        raise ValueError("HRRR latitude/longitude grids must be finite.")
    return latitudes, longitudes


def load_hrrr_orography(path: str | Path) -> np.ndarray:
    """Load model-surface geopotential height in metres from HRRR input data."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = next(
                (name for name in ("OROG_raw", "orog", "OROG") if name in archive),
                None,
            )
            if key is None:
                raise ValueError(
                    "HRRR grid NPZ must contain 'OROG_raw', 'orog', or 'OROG' "
                    "for station-pressure elevation adjustment."
                )
            orography = np.asarray(archive[key], dtype=np.float32)
    else:
        try:
            import pygrib
        except ImportError as exc:
            raise ImportError(
                "Loading HRRR orography requires the 'pygrib' package."
            ) from exc
        candidate_paths = [path]
        combined_match = re.fullmatch(
            r"hrrrcast_(\d{8}_\d{2})_f\d+\.grib2", path.name
        )
        if combined_match:
            candidate_paths.append(
                path.with_name(f"hrrr_{combined_match.group(1)}_surface.grib2")
            )
        elif path.name.endswith("_pressure.grib2"):
            candidate_paths.append(
                path.with_name(path.name.replace("_pressure.grib2", "_surface.grib2"))
            )

        orography = None
        for candidate in candidate_paths:
            if not candidate.is_file():
                continue
            messages = pygrib.open(str(candidate))
            try:
                try:
                    matches = messages.select(shortName="orog")
                except ValueError:
                    matches = []
                if matches:
                    orography = np.asarray(matches[0].values, dtype=np.float32)
                    break
            finally:
                messages.close()
        if orography is None:
            raise ValueError(
                f"HRRR GRIB file {path} and its matching surface file contain "
                "no orography field."
            )

    if orography.ndim != 2:
        raise ValueError("HRRR orography must be a rank-2 grid.")
    if not np.all(np.isfinite(orography)):
        raise ValueError("HRRR orography must contain only finite values.")
    return orography


def sample_grid_bilinear(
    field: np.ndarray,
    fractional_coordinates: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample a rank-2 field at fractional ``(y, x)`` coordinates."""
    field = np.asarray(field, dtype=np.float64)
    coordinates = np.asarray(fractional_coordinates, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError("Bilinear source field must be rank 2.")
    if coordinates.ndim != 2 or coordinates.shape[1] < 2:
        raise ValueError("Fractional coordinates must have shape (points, >=2).")
    y = coordinates[:, 0]
    x = coordinates[:, 1]
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(x)):
        raise ValueError("Fractional coordinates must be finite.")
    if np.any((y < 0.0) | (y > field.shape[0] - 1)) or np.any(
        (x < 0.0) | (x > field.shape[1] - 1)
    ):
        raise ValueError("Fractional coordinates lie outside the source grid.")

    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, field.shape[0] - 1)
    x1 = np.minimum(x0 + 1, field.shape[1] - 1)
    wy = y - y0
    wx = x - x0
    return (
        field[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + field[y0, x1] * (1.0 - wy) * wx
        + field[y1, x0] * wy * (1.0 - wx)
        + field[y1, x1] * wy * wx
    )


@lru_cache(maxsize=16)
def _hrrr_lambert_parameters(path: str | Path) -> tuple[float, float]:
    """Return the target grid's Lambert cone constant and orientation longitude."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        standard_parallel = _HRRR_STANDARD_PARALLEL_DEGREES
        central_longitude = _HRRR_CENTRAL_LONGITUDE_DEGREES
    else:
        try:
            import pygrib
        except ImportError as exc:
            raise ImportError(
                "Reading HRRR Lambert parameters requires the 'pygrib' package."
            ) from exc
        messages = pygrib.open(str(path))
        try:
            message = messages[1]
            if str(message["gridType"]).lower() != "lambert":
                raise ValueError("HRRR wind rotation requires a Lambert target grid.")
            standard_parallel = float(message["Latin1InDegrees"])
            central_longitude = float(message["LoVInDegrees"])
        finally:
            messages.close()

    central_longitude = (central_longitude + 180.0) % 360.0 - 180.0
    if not np.isfinite(standard_parallel) or not -90.0 < standard_parallel < 90.0:
        raise ValueError("HRRR Lambert standard parallel is invalid.")
    if not np.isfinite(central_longitude):
        raise ValueError("HRRR Lambert orientation longitude is invalid.")
    return float(np.sin(np.deg2rad(standard_parallel))), central_longitude


def rotate_earth_winds_to_hrrr_grid(
    u_eastward: np.ndarray | float,
    v_northward: np.ndarray | float,
    longitudes: np.ndarray | float,
    hrrr_grid_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate earth-relative east/north winds onto the target HRRR grid axes.

    The target GRIB's Lambert standard parallel and orientation longitude are
    used when available. NPZ grid archives contain only latitude/longitude, so
    they use the canonical HRRR Lambert parameters used by this module.
    """
    u_values, v_values, longitude_values = np.broadcast_arrays(
        np.asarray(u_eastward, dtype=np.float64),
        np.asarray(v_northward, dtype=np.float64),
        np.asarray(longitudes, dtype=np.float64),
    )
    cone_constant, central_longitude = _hrrr_lambert_parameters(hrrr_grid_path)
    longitude_delta = (
        longitude_values - central_longitude + 180.0
    ) % 360.0 - 180.0
    convergence = cone_constant * np.deg2rad(longitude_delta)
    cosine = np.cos(convergence)
    sine = np.sin(convergence)
    return (
        u_values * cosine - v_values * sine,
        u_values * sine + v_values * cosine,
    )


def match_longitude_convention(
    source_longitudes: np.ndarray,
    target_longitudes: np.ndarray,
) -> np.ndarray:
    """Express source longitudes in the target grid's longitude convention."""
    source_longitudes = np.asarray(source_longitudes, dtype=np.float32)
    target_longitudes = np.asarray(target_longitudes, dtype=np.float32)
    finite_target = target_longitudes[np.isfinite(target_longitudes)]
    if finite_target.size == 0:
        raise ValueError("Target longitude grid contains no finite coordinates.")
    if np.nanmin(finite_target) >= 0.0 and np.nanmax(finite_target) > 180.0:
        return np.mod(source_longitudes, np.float32(360.0)).astype(np.float32)
    return (
        np.mod(source_longitudes + np.float32(180.0), np.float32(360.0))
        - np.float32(180.0)
    ).astype(np.float32)


def _validate_grid(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    name: str,
) -> None:
    if latitudes.ndim != 2 or longitudes.shape != latitudes.shape:
        raise ValueError(
            f"{name} latitude/longitude grids must be matching rank-2 arrays."
        )


def _hrrr_lambert_coordinates(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project geographic coordinates onto HRRR's spherical Lambert plane."""
    latitude_radians = np.deg2rad(np.asarray(latitudes, dtype=np.float64))
    longitude_delta = np.deg2rad(
        (
            np.asarray(longitudes, dtype=np.float64)
            - _HRRR_CENTRAL_LONGITUDE_DEGREES
            + 180.0
        )
        % 360.0
        - 180.0
    )
    standard_parallel = np.deg2rad(_HRRR_STANDARD_PARALLEL_DEGREES)
    latitude_of_origin = np.deg2rad(_HRRR_LATITUDE_OF_ORIGIN_DEGREES)
    cone_constant = np.sin(standard_parallel)
    scale_constant = (
        np.cos(standard_parallel)
        * np.tan(np.pi / 4.0 + standard_parallel / 2.0) ** cone_constant
        / cone_constant
    )
    radius = (
        _EARTH_RADIUS_KM
        * scale_constant
        / np.tan(np.pi / 4.0 + latitude_radians / 2.0) ** cone_constant
    )
    origin_radius = (
        _EARTH_RADIUS_KM
        * scale_constant
        / np.tan(np.pi / 4.0 + latitude_of_origin / 2.0) ** cone_constant
    )
    angle = cone_constant * longitude_delta
    return radius * np.sin(angle), origin_radius - radius * np.cos(angle)


def lat_lon_to_hrrr_fractional_coordinates(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    hrrr_latitudes: np.ndarray,
    hrrr_longitudes: np.ndarray,
    *,
    boundary_tolerance: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fractional HRRR ``(y, x)`` coordinates and an in-domain mask."""
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    if latitudes.shape != longitudes.shape or latitudes.ndim != 1:
        raise ValueError("Point latitude/longitude arrays must be matching rank-1 arrays.")
    if not np.all(np.isfinite(latitudes)) or not np.all(np.isfinite(longitudes)):
        raise ValueError("Point latitude/longitude arrays must be finite.")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance < 0.0:
        raise ValueError("boundary_tolerance must be finite and non-negative.")

    hrrr_latitudes = np.asarray(hrrr_latitudes)
    hrrr_longitudes = np.asarray(hrrr_longitudes)
    _validate_grid(hrrr_latitudes, hrrr_longitudes, "HRRR")
    if not np.all(np.isfinite(hrrr_latitudes)) or not np.all(
        np.isfinite(hrrr_longitudes)
    ):
        raise ValueError("HRRR latitude/longitude grids must be finite.")

    center_y = hrrr_latitudes.shape[0] // 2
    center_x = hrrr_latitudes.shape[1] // 2
    x_axis, _ = _hrrr_lambert_coordinates(
        hrrr_latitudes[center_y, :], hrrr_longitudes[center_y, :]
    )
    _, y_axis = _hrrr_lambert_coordinates(
        hrrr_latitudes[:, center_x], hrrr_longitudes[:, center_x]
    )
    x_spacing = float(np.median(np.diff(x_axis)))
    y_spacing = float(np.median(np.diff(y_axis)))
    if (
        not np.isfinite(x_spacing)
        or not np.isfinite(y_spacing)
        or x_spacing <= 0.0
        or y_spacing <= 0.0
    ):
        raise ValueError("HRRR grid must increase in projected x and y.")
    if not np.allclose(np.diff(x_axis), x_spacing, rtol=1e-3, atol=1e-6):
        raise ValueError("HRRR projected x coordinates are not regularly spaced.")
    if not np.allclose(np.diff(y_axis), y_spacing, rtol=1e-3, atol=1e-6):
        raise ValueError("HRRR projected y coordinates are not regularly spaced.")

    point_x, point_y = _hrrr_lambert_coordinates(latitudes, longitudes)
    fractional_x = (point_x - x_axis[0]) / x_spacing
    fractional_y = (point_y - y_axis[0]) / y_spacing
    coordinates = np.column_stack((fractional_y, fractional_x))
    in_domain = (
        (fractional_y >= -boundary_tolerance)
        & (fractional_y <= hrrr_latitudes.shape[0] - 1 + boundary_tolerance)
        & (fractional_x >= -boundary_tolerance)
        & (fractional_x <= hrrr_latitudes.shape[1] - 1 + boundary_tolerance)
    )
    coordinates[:, 0] = np.clip(
        coordinates[:, 0], 0.0, hrrr_latitudes.shape[0] - 1
    )
    coordinates[:, 1] = np.clip(
        coordinates[:, 1], 0.0, hrrr_latitudes.shape[1] - 1
    )
    return coordinates.astype(np.float32), in_domain


def make_xesmf_regridder(
    source_latitudes: np.ndarray,
    source_longitudes: np.ndarray,
    target_latitudes: np.ndarray,
    target_longitudes: np.ndarray,
    *,
    method: str,
    weights_path: str | Path,
) -> Any:
    """Create a reusable xESMF regridder between two curvilinear grids."""
    try:
        import xarray as xr
        import xesmf as xe
    except ImportError as exc:
        raise ImportError("Dense regridding requires 'xarray' and 'xesmf'.") from exc

    source_latitudes = np.asarray(source_latitudes)
    source_longitudes = np.asarray(source_longitudes)
    target_latitudes = np.asarray(target_latitudes)
    target_longitudes = np.asarray(target_longitudes)
    _validate_grid(source_latitudes, source_longitudes, "Source")
    _validate_grid(target_latitudes, target_longitudes, "Target")
    source_grid = xr.Dataset(
        coords={
            "lat": (("y", "x"), source_latitudes),
            "lon": (("y", "x"), source_longitudes),
        }
    )
    target_grid = xr.Dataset(
        coords={
            "lat": (("y", "x"), target_latitudes),
            "lon": (("y", "x"), target_longitudes),
        }
    )
    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return xe.Regridder(
        source_grid,
        target_grid,
        method,
        filename=str(weights_path),
        reuse_weights=weights_path.exists(),
    )


def regrid_masked(
    values: np.ndarray,
    valid_mask: np.ndarray,
    regridder: Any,
    *,
    minimum_coverage: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid valid values and retain targets meeting a coverage threshold."""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("Masked dense regridding requires 'xarray'.") from exc
    values = np.asarray(values, dtype=np.float32)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if values.ndim != 2 or valid_mask.shape != values.shape:
        raise ValueError("Values and valid_mask must be matching rank-2 arrays.")
    if not np.isfinite(minimum_coverage) or not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be between zero and one.")

    numerator = regridder(
        xr.DataArray(
            np.where(valid_mask, values, 0.0).astype(np.float32), dims=("y", "x")
        )
    )
    coverage = regridder(
        xr.DataArray(valid_mask.astype(np.float32), dims=("y", "x"))
    )
    coverage_values = np.asarray(coverage.values, dtype=np.float32)
    target_valid = np.isfinite(coverage_values) & (
        coverage_values >= np.float32(minimum_coverage)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        target_values = np.asarray(numerator.values, dtype=np.float32) / coverage_values
    target_values = np.where(target_valid, target_values, np.nan).astype(np.float32)
    return target_values, target_valid
