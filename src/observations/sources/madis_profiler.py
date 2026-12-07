"""MADIS profiler wind retrieval and pressure-channel preparation.

The public MADIS archive publishes hourly gzip-compressed NetCDF files under
``LDAD/profiler/netCDF``. Native levels are geometric metres above the station,
so this source maps winds to pressure channels only through an explicit
configured model-level MSL-height table; it never invents pressure from a
standard atmosphere. RASS virtual temperature is intentionally not assimilated
because the current model observation operator compares actual temperature.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import logging
import os
from pathlib import Path
import time
from typing import Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import xarray as xr

from ..channels import (
    PRESSURE_LEVELS_HPA,
    PRESSURE_VARIABLES,
    pressure_channel,
    pressure_level_height_pairs,
)
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import ObservationKind, ObservationMetadata, PointObservationSet, as_utc, format_utc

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


def _hours_in_window(analysis_time: datetime, config: ObservationSourceConfig) -> tuple[datetime, ...]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    cursor = start.replace(minute=0, second=0, microsecond=0)
    hours: list[datetime] = []
    while cursor <= end:
        hours.append(cursor)
        cursor += timedelta(hours=1)
    return tuple(hours)


def _request_url(hour: datetime, config: ObservationSourceConfig) -> str:
    endpoint = str(config.options.get("endpoint", _DEFAULT_ENDPOINT)).rstrip("/")
    root = str(config.options.get("archive_root", _DEFAULT_ARCHIVE_ROOT)).strip("/")
    dataset = str(config.options.get("dataset_path", _DEFAULT_DATASET_PATH)).strip("/")
    if not endpoint or not root or not dataset:
        raise ValueError("MADIS profiler endpoint, archive root, and dataset path must not be empty.")
    return f"{endpoint}/{root}/{hour:%Y/%m/%d}/{dataset}/{hour:%Y%m%d_%H00}.gz"


def _default_http_get(url: str, timeout: float, user_agent: str, username: str | None, password: str | None) -> bytes:
    headers = {"Accept": "application/gzip,application/octet-stream", "User-Agent": user_agent}
    if username:
        token = base64.b64encode(f"{username}:{password or ''}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (404, 408, 429):
            raise MadisProfilerRequestError(f"MADIS returned permanent HTTP {exc.code} for {url}.") from exc
        raise


def _decode_payload(payload: bytes, url: str) -> bytes:
    try:
        decoded = gzip.decompress(payload)
    except (EOFError, OSError) as exc:
        raise ValueError(f"MADIS profiler payload from {url} is not valid gzip data.") from exc
    if not decoded.startswith((b"CDF", b"\x89HDF")):
        raise ValueError(f"MADIS profiler payload from {url} is not NetCDF.")
    return decoded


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
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    timeout = float(config.options.get("request_timeout_seconds", 60.0))
    if attempts < 1 or retry_seconds < 0 or timeout <= 0:
        raise ValueError("Invalid MADIS profiler retry or timeout settings.")
    username = os.environ.get(str(config.options.get("username_env", "MADIS_USERNAME")))
    password = os.environ.get(str(config.options.get("password_env", "MADIS_PASSWORD")))
    user_agent = str(config.options.get("user_agent", "HRRRCast/1.0 (MADIS profiler ingestion)"))
    transport = http_get or _default_http_get
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    urls: list[str] = []
    for hour in _hours_in_window(analysis_time, config):
        url = _request_url(hour, config)
        path = directory / f"madis_profiler_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path); urls.append(url); continue
        temporary = path.with_suffix(path.suffix + ".part")
        unavailable = False
        for attempt in range(1, attempts + 1):
            try:
                temporary.write_bytes(_decode_payload(transport(url, timeout, user_agent, username, password), url))
                os.replace(temporary, path)
                paths.append(path); urls.append(url)
                break
            except HTTPError as exc:
                temporary.unlink(missing_ok=True)
                if exc.code == 404:
                    unavailable = True
                    break
                if attempt == attempts:
                    raise RuntimeError(f"Failed to download MADIS profiler file {url}.") from exc
            except (OSError, URLError, ValueError) as exc:
                temporary.unlink(missing_ok=True)
                if attempt == attempts:
                    raise RuntimeError(f"Failed to download MADIS profiler file {url}.") from exc
            if retry_seconds:
                time.sleep(retry_seconds)
        temporary.unlink(missing_ok=True)
        if unavailable:
            LOGGER.info("MADIS profiler hour is unavailable: %s", url)
    if not paths:
        raise MadisProfilerAvailabilityError("No MADIS profiler archive files are available in the assimilation window.")
    retrieved = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    return MadisProfilerAsset(tuple(paths), tuple(urls), retrieved)


def find_local_madis_profiler(directory: str | Path, analysis_time: datetime, config: ObservationSourceConfig) -> MadisProfilerAsset:
    _validate_source(config, "local discovery")
    paths: list[Path] = []
    urls: list[str] = []
    for hour in _hours_in_window(analysis_time, config):
        path = Path(directory) / f"madis_profiler_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path); urls.append(_request_url(hour, config))
    if not paths:
        raise FileNotFoundError(f"No cached MADIS profiler files found in {directory}.")
    retrieved = datetime.fromtimestamp(max(path.stat().st_mtime for path in paths), tz=timezone.utc)
    return MadisProfilerAsset(tuple(paths), tuple(urls), retrieved)


def madis_profiler_asset_from_path(path: str | Path) -> MadisProfilerAsset:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"MADIS profiler file does not exist or is empty: {path}.")
    return MadisProfilerAsset((path,), (path.as_uri(),), datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc))


def _qc_values(dataset: xr.Dataset, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in dataset:
        return np.full(shape, "", dtype="U1")
    values = np.asarray(dataset[name].values)
    if values.dtype.kind == "S":
        values = np.char.decode(values, "ascii", errors="ignore")
    return values.astype("U1")


def _normalization_stats(dataset: xr.Dataset, variable: str, level_index: int) -> tuple[float, float]:
    if variable not in dataset:
        raise KeyError(f"Normalization variable {variable!r} is missing.")
    values = np.asarray(dataset[variable].values, dtype=np.float64)
    stats = values if values.ndim == 1 else values[:, level_index]
    mean, standard_deviation = float(stats[0]), float(stats[1])
    if not np.isfinite(mean) or not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"Invalid normalization statistics for {variable!r}.")
    return mean, standard_deviation


def _read_latest_profiles(paths: Sequence[Path], analysis: datetime, config: ObservationSourceConfig) -> list[dict[str, object]]:
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    latest: dict[str, dict[str, object]] = {}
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
                previous = latest.get(station)
                if previous is None or observed > previous["time"]:
                    latest[station] = record
    return list(latest.values())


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
    error_stddevs = config.options.get("error_stddevs", {})
    if not isinstance(error_stddevs, Mapping):
        raise ValueError("MADIS profiler error_stddevs must be an object.")

    analysis = as_utc(analysis_time)
    profiles = _read_latest_profiles(asset.paths, analysis, config)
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
            variable_index, level_index = divmod(channel, len(PRESSURE_LEVELS_HPA))
            variable = PRESSURE_VARIABLES[variable_index]
            mean, standard_deviation = _normalization_stats(normalization, variable, level_index)
            array = np.asarray(physical_values, dtype=np.float32)
            error = float(error_stddevs.get(variable, 3.0))
            if not np.isfinite(error) or error <= 0:
                raise ValueError(f"Invalid MADIS profiler error standard deviation for {variable}.")
            normalized_values[channel] = ((array - mean) / standard_deviation)[None, :]
            normalized_variances[channel] = np.full((1, array.size), (error / standard_deviation) ** 2, dtype=np.float32)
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
