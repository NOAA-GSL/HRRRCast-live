"""MADIS profiler wind retrieval and pressure-channel preparation.

The public MADIS archive publishes hourly gzip-compressed NetCDF files under
``LDAD/profiler/netCDF``. Native levels are geometric metres above the station,
so this source maps winds to pressure channels only through an explicit
configured model-level MSL-height table; it never invents pressure from a
standard atmosphere. RASS virtual temperature is intentionally not assimilated
because the current model observation operator compares actual temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import xarray as xr

from ..channels import (
    PRESSURE_LEVELS_HPA,
    pressure_channel,
    pressure_channel_components,
    pressure_level_height_pairs,
)
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import ObservationKind, ObservationMetadata, PointObservationSet, as_utc, format_utc
from ._normalization import pressure_normalization_stats
from ._point_common import (
    nearest_time_key,
    normalized_point_arrays,
    resolve_error_stddevs,
)
from ._madis_archive import (
    download_hourly_archive,
    explicit_archive_file,
    find_local_hourly_archive,
)

LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "LDAD/profiler/netCDF"
_DEFAULT_PROVIDER = "NOAA MADIS public profiler archive"
_REJECTED_QC = frozenset({"X", "Q", "B", "k"})
_KNOTS_TO_MPS = 0.5144444444444445


class MadisProfilerAvailabilityError(RuntimeError):
    """No hourly profiler file was available in the requested window."""


class MadisProfilerRequestError(RuntimeError):
    """A permanent MADIS profiler request failure."""


@dataclass(frozen=True)
class MadisProfilerAsset:
    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if not self.paths or len(self.paths) != len(self.request_urls):
            raise ValueError("MADIS profiler asset paths and URLs must be non-empty and equal length.")
        object.__setattr__(self, "paths", tuple(Path(path) for path in self.paths))
        object.__setattr__(self, "retrieved_at", as_utc(self.retrieved_at))

    @property
    def path(self) -> Path:
        return self.paths[0]


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "madis_profiler":
        raise ValueError(f"MADIS profiler {operation} requires source_type='madis_profiler'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("MADIS profiler observations must use the point representation.")


def download_madis_profiler(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str, str | None, str | None], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisProfilerAsset:
    """Download all hourly profiler archives intersecting the window."""
    _validate_source(config, "retrieval")
    result = download_hourly_archive(
        analysis_time,
        output_directory,
        config,
        file_prefix="madis_profiler",
        label="MADIS profiler",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
        default_user_agent="HRRRCast/1.0 (MADIS profiler ingestion)",
        request_error=MadisProfilerRequestError,
        availability_error=MadisProfilerAvailabilityError,
        http_get=http_get,
        now=now,
        cached_retrieved_at="now",
        logger=LOGGER,
    )
    return MadisProfilerAsset(result.paths, result.request_urls, result.retrieved_at)


def find_local_madis_profiler(directory: str | Path, analysis_time: datetime, config: ObservationSourceConfig) -> MadisProfilerAsset:
    _validate_source(config, "local discovery")
    result = find_local_hourly_archive(
        directory, analysis_time, config,
        file_prefix="madis_profiler",
        label="MADIS profiler",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
    )
    return MadisProfilerAsset(result.paths, result.request_urls, result.retrieved_at)


def madis_profiler_asset_from_path(path: str | Path) -> MadisProfilerAsset:
    result = explicit_archive_file(path, label="MADIS profiler")
    return MadisProfilerAsset(result.paths, result.request_urls, result.retrieved_at)


def _qc_values(dataset: xr.Dataset, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in dataset:
        return np.full(shape, "", dtype="U1")
    values = np.asarray(dataset[name].values)
    if values.dtype.kind == "S":
        values = np.char.decode(values, "ascii", errors="ignore")
    return values.astype("U1")


def _read_nearest_profiles(paths: Sequence[Path], analysis: datetime, config: ObservationSourceConfig) -> list[dict[str, object]]:
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    nearest: dict[str, dict[str, object]] = {}
    for path in paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
            required = {"observationTime", "providerId", "latitude", "longitude", "elevation", "levels", "uComponent", "vComponent"}
            missing = sorted(required - set(dataset.variables))
            if missing:
                raise KeyError(f"MADIS profiler file {path} is missing variables: {missing}.")
            times = np.asarray(dataset["observationTime"].values, dtype=np.float64)
            latitudes = np.asarray(dataset["latitude"].values, dtype=np.float64)
            longitudes = np.asarray(dataset["longitude"].values, dtype=np.float64)
            elevations = np.asarray(dataset["elevation"].values, dtype=np.float64)
            heights = np.asarray(dataset["levels"].values, dtype=np.float64)
            u_winds = np.asarray(dataset["uComponent"].values, dtype=np.float64) * _KNOTS_TO_MPS
            v_winds = np.asarray(dataset["vComponent"].values, dtype=np.float64) * _KNOTS_TO_MPS
            u_qc = _qc_values(dataset, "uComponentDD", u_winds.shape)
            v_qc = _qc_values(dataset, "vComponentDD", v_winds.shape)
            station_types = np.asarray(dataset["stationType"].values) if "stationType" in dataset else np.full(times.shape, -1)
            providers = np.asarray(dataset["providerId"].values)
            if providers.dtype.kind == "S":
                providers = np.char.decode(providers, "ascii", errors="ignore")
            for index, timestamp in enumerate(times):
                if not np.isfinite(timestamp):
                    continue
                observed = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
                if not start <= observed <= end:
                    continue
                station = str(providers[index]).strip() or f"record-{index}"
                if not all(np.isfinite(value) for value in (latitudes[index], longitudes[index], elevations[index])):
                    continue
                record = {
                    "station": station,
                    "time": observed,
                    "latitude": float(latitudes[index]),
                    "longitude": float(longitudes[index]),
                    "elevation": float(elevations[index]),
                    "heights_agl": heights[index],
                    "u": u_winds[index],
                    "v": v_winds[index],
                    "u_qc": u_qc[index],
                    "v_qc": v_qc[index],
                    "station_type": int(station_types[index]),
                }
                previous = nearest.get(station)
                if previous is None or nearest_time_key(
                    observed,
                    analysis,
                ) < nearest_time_key(previous["time"], analysis):
                    nearest[station] = record
    return [nearest[key] for key in sorted(nearest)]


def prepare_madis_profiler_observations(
    asset: MadisProfilerAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Map QC-passing profiler U/V winds through explicit MSL model heights."""
    _validate_source(config, "preparation")
    level_height_pairs = pressure_level_height_pairs(
        config.options.get("model_level_heights_msl_m", {})
    )
    levels = np.asarray([level for level, _ in level_height_pairs], dtype=np.int32)
    model_heights = np.asarray(
        [height for _, height in level_height_pairs], dtype=np.float64
    )
    canonical_level_indices = np.asarray(
        [PRESSURE_LEVELS_HPA.index(int(level)) for level in levels], dtype=np.int32
    )
    if config.options.get("native_altitude_reference") != "agl_plus_station_elevation_to_msl":
        raise ValueError("MADIS profiler native_altitude_reference must be 'agl_plus_station_elevation_to_msl'.")
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - {"UGRD", "VGRD"}:
        raise ValueError(f"Unsupported MADIS profiler variables: {variables}.")
    tolerance = float(config.options.get("maximum_height_difference_m", 300.0))
    if tolerance <= 0:
        raise ValueError("MADIS profiler maximum_height_difference_m must be positive.")
    error_stddevs = resolve_error_stddevs(
        config.options, variables, label="MADIS profiler", default=3.0
    )

    analysis = as_utc(analysis_time)
    profiles = _read_nearest_profiles(asset.paths, analysis, config)
    if not profiles:
        raise ValueError("No MADIS profiler records are in the assimilation window.")
    grid_latitudes, grid_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        np.asarray([record["latitude"] for record in profiles]),
        np.asarray([record["longitude"] for record in profiles]),
        grid_latitudes,
        grid_longitudes,
    )
    locations: dict[int, list[list[float]]] = {}
    values: dict[int, list[float]] = {}
    native_heights: dict[int, list[float]] = {}
    times: dict[int, list[str]] = {}
    used_profiles: list[dict[str, object]] = []
    for profile_index, profile in enumerate(profiles):
        if not on_grid[profile_index]:
            continue
        heights_msl = np.asarray(profile["heights_agl"], dtype=np.float64) + float(profile["elevation"])
        u_winds = np.asarray(profile["u"], dtype=np.float64)
        v_winds = np.asarray(profile["v"], dtype=np.float64)
        u_qc = np.asarray(profile["u_qc"]).astype("U1")
        v_qc = np.asarray(profile["v_qc"]).astype("U1")
        added = False
        for configured_level_index, model_height in enumerate(model_heights):
            level = int(levels[configured_level_index])
            level_index = int(canonical_level_indices[configured_level_index])
            differences = np.abs(heights_msl - model_height)
            order = np.argsort(np.where(np.isfinite(differences), differences, np.inf))
            selected: int | None = None
            for native_index in order:
                if differences[native_index] > tolerance:
                    break
                if (
                    np.isfinite(u_winds[native_index])
                    and np.isfinite(v_winds[native_index])
                    and abs(u_winds[native_index]) <= 200.0
                    and abs(v_winds[native_index]) <= 200.0
                    and u_qc[native_index] not in _REJECTED_QC
                    and v_qc[native_index] not in _REJECTED_QC
                ):
                    selected = int(native_index)
                    break
            if selected is None:
                continue
            for variable, physical in (("UGRD", u_winds[selected]), ("VGRD", v_winds[selected])):
                if variable not in variables:
                    continue
                channel = pressure_channel(variable, level)
                locations.setdefault(channel, []).append([float(coordinates[profile_index, 0]), float(coordinates[profile_index, 1]), float(level_index)])
                values.setdefault(channel, []).append(float(physical))
                native_heights.setdefault(channel, []).append(float(heights_msl[selected]))
                times.setdefault(channel, []).append(format_utc(profile["time"]))
                added = True
        if added:
            used_profiles.append(profile)
    if not values:
        raise ValueError("No QC-passing MADIS profiler winds mapped to model levels.")

    normalized_values: dict[int, np.ndarray] = {}
    normalized_variances: dict[int, np.ndarray] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for channel, physical_values in values.items():
            variable, level_index = pressure_channel_components(channel)
            mean, standard_deviation = pressure_normalization_stats(
                normalization, variable, level_index
            )
            array = np.asarray(physical_values, dtype=np.float32)
            normalized_values[channel], normalized_variances[channel] = (
                normalized_point_arrays(
                    array,
                    mean,
                    standard_deviation,
                    error_stddevs[variable],
                )
            )
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis,
        observation_time=max(profile["time"] for profile in used_profiles),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "dataset": "MADIS integrated profiler winds",
            "raw_files": [str(path) for path in asset.paths],
            "request_urls": list(asset.request_urls),
            "retrieved_at": format_utc(asset.retrieved_at),
            "stations": [profile["station"] for profile in used_profiles],
            "station_types": [profile["station_type"] for profile in used_profiles],
            "variables": list(variables),
            "pressure_levels_hpa": list(PRESSURE_LEVELS_HPA),
            "model_level_heights_msl_m": {
                str(int(level)): float(height)
                for level, height in zip(levels, model_heights)
            },
            "vertical_mapping": "nearest_explicit_model_height_msl",
            "native_altitude_reference": "instrument_level_agl_plus_station_elevation_msl",
            "maximum_height_difference_m": tolerance,
            "madis_qc_rejected_descriptors": sorted(_REJECTED_QC),
            "observation_times": {str(key): value for key, value in times.items()},
            "native_heights_msl_m": {str(key): value for key, value in native_heights.items()},
            "rass_temperature_policy": "not_assimilated_requires_virtual_temperature_operator",
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(
        metadata=metadata,
        locations={key: np.asarray(value, dtype=np.float32) for key, value in locations.items()},
        values=normalized_values,
        variances=normalized_variances,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(output_path)
    return observations
