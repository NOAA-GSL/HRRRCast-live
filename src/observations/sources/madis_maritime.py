"""MADIS public maritime reports for broader buoy and ship coverage."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import logging
import math
import os
from pathlib import Path
import time
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import xarray as xr

from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import ObservationKind, ObservationMetadata, PointObservationSet, as_utc, format_utc

LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "point/maritime/netcdf"
_DEFAULT_PROVIDER = "NOAA MADIS public maritime archive"
_SUPPORTED_VARIABLES = frozenset({"T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"})
_REJECTED_QC = frozenset({"X", "Q", "B", "k"})
_SOURCE_FIELDS = {"T2M": ("temperature", "temperatureDD"), "D2M": ("dewpoint", "dewpointDD"), "MSLMA": ("seaLevelPress", "seaLevelPressDD")}


class MadisMaritimeAvailabilityError(RuntimeError):
    """No MADIS maritime files exist in the requested window."""


class MadisMaritimeRequestError(RuntimeError):
    """A permanent MADIS maritime request failure."""


@dataclass(frozen=True)
class MadisMaritimeAsset:
    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if not self.paths or len(self.paths) != len(self.request_urls):
            raise ValueError("MADIS maritime paths and URLs must be non-empty and equal length.")
        object.__setattr__(self, "paths", tuple(Path(path) for path in self.paths))
        object.__setattr__(self, "retrieved_at", as_utc(self.retrieved_at))

    @property
    def path(self) -> Path:
        return self.paths[0]


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "madis_maritime":
        raise ValueError(f"MADIS maritime {operation} requires source_type='madis_maritime'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("MADIS maritime observations must use the point representation.")


def _hours(analysis_time: datetime, config: ObservationSourceConfig) -> tuple[datetime, ...]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    cursor = start.replace(minute=0, second=0, microsecond=0)
    result: list[datetime] = []
    while cursor <= end:
        result.append(cursor); cursor += timedelta(hours=1)
    return tuple(result)


def _url(hour: datetime, config: ObservationSourceConfig) -> str:
    endpoint = str(config.options.get("endpoint", _DEFAULT_ENDPOINT)).rstrip("/")
    root = str(config.options.get("archive_root", _DEFAULT_ARCHIVE_ROOT)).strip("/")
    dataset = str(config.options.get("dataset_path", _DEFAULT_DATASET_PATH)).strip("/")
    return f"{endpoint}/{root}/{hour:%Y/%m/%d}/{dataset}/{hour:%Y%m%d_%H00}.gz"


def _http_get(url: str, timeout: float, user_agent: str, username: str | None, password: str | None) -> bytes:
    headers = {"User-Agent": user_agent, "Accept": "application/gzip,application/octet-stream"}
    if username:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{username}:{password or ''}".encode()).decode()
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (404, 408, 429):
            raise MadisMaritimeRequestError(f"MADIS returned permanent HTTP {exc.code} for {url}.") from exc
        raise


def download_madis_maritime(
    analysis_time: datetime, output_directory: str | Path, config: ObservationSourceConfig, *,
    http_get: Callable[[str, float, str, str | None, str | None], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisMaritimeAsset:
    _validate_source(config, "retrieval")
    attempts = int(config.options.get("download_attempts", 3)); retry = float(config.options.get("download_retry_seconds", 5)); timeout = float(config.options.get("request_timeout_seconds", 60))
    if attempts < 1 or retry < 0 or timeout <= 0:
        raise ValueError("Invalid MADIS maritime retry or timeout settings.")
    username = os.environ.get(str(config.options.get("username_env", "MADIS_USERNAME")))
    password = os.environ.get(str(config.options.get("password_env", "MADIS_PASSWORD")))
    user_agent = str(config.options.get("user_agent", "HRRRCast/1.0 (MADIS maritime ingestion)"))
    transport = http_get or _http_get
    directory = Path(output_directory); directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []; urls: list[str] = []
    for hour in _hours(analysis_time, config):
        url = _url(hour, config); path = directory / f"madis_maritime_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path); urls.append(url); continue
        temporary = path.with_suffix(path.suffix + ".part")
        unavailable = False
        for attempt in range(1, attempts + 1):
            try:
                decoded = gzip.decompress(transport(url, timeout, user_agent, username, password))
                if not decoded.startswith((b"CDF", b"\x89HDF")):
                    raise ValueError(f"MADIS maritime payload from {url} is not NetCDF.")
                temporary.write_bytes(decoded); os.replace(temporary, path); paths.append(path); urls.append(url); break
            except HTTPError as exc:
                temporary.unlink(missing_ok=True)
                if exc.code == 404:
                    unavailable = True; break
                if attempt == attempts: raise RuntimeError(f"Failed to download {url}.") from exc
            except (OSError, URLError, ValueError) as exc:
                temporary.unlink(missing_ok=True)
                if attempt == attempts: raise RuntimeError(f"Failed to download {url}.") from exc
            if retry: time.sleep(retry)
        temporary.unlink(missing_ok=True)
        if unavailable: LOGGER.info("MADIS maritime hour unavailable: %s", url)
    if not paths:
        raise MadisMaritimeAvailabilityError("No MADIS maritime files are available in the assimilation window.")
    return MadisMaritimeAsset(tuple(paths), tuple(urls), as_utc((now or (lambda: datetime.now(timezone.utc)))()))


def find_local_madis_maritime(directory: str | Path, analysis_time: datetime, config: ObservationSourceConfig) -> MadisMaritimeAsset:
    _validate_source(config, "local discovery")
    pairs = [(Path(directory) / f"madis_maritime_{hour:%Y%m%dT%H0000Z}.nc", _url(hour, config)) for hour in _hours(analysis_time, config)]
    pairs = [(path, url) for path, url in pairs if path.is_file() and path.stat().st_size > 0]
    if not pairs: raise FileNotFoundError(f"No cached MADIS maritime files found in {directory}.")
    return MadisMaritimeAsset(tuple(path for path, _ in pairs), tuple(url for _, url in pairs), datetime.fromtimestamp(max(path.stat().st_mtime for path, _ in pairs), tz=timezone.utc))


def madis_maritime_asset_from_path(path: str | Path) -> MadisMaritimeAsset:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0: raise FileNotFoundError(f"MADIS maritime file is missing or empty: {path}.")
    return MadisMaritimeAsset((path,), (path.as_uri(),), datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc))


def _text(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "S": values = np.char.decode(values, "ascii", errors="ignore")
    return values.astype(str)


def _normalization(dataset: xr.Dataset, variable: str) -> tuple[float, float]:
    if variable not in dataset: raise KeyError(f"Normalization variable {variable!r} is missing.")
    values = np.asarray(dataset[variable].values, dtype=np.float64).reshape(-1)
    mean, standard_deviation = float(values[0]), float(values[1])
    if not np.isfinite(mean) or not np.isfinite(standard_deviation) or standard_deviation <= 0: raise ValueError(f"Invalid normalization statistics for {variable!r}.")
    return mean, standard_deviation


def prepare_madis_maritime_observations(
    asset: MadisMaritimeAsset, analysis_time: datetime, hrrr_grid_path: str | Path,
    normalization_path: str | Path, output_path: str | Path, config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare receipt-time-causal moving and fixed maritime surface reports."""
    _validate_source(config, "preparation")
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES: raise ValueError(f"Unsupported MADIS maritime variables: {variables}.")
    channels = config.options.get("channel_indices", {}); errors = config.options.get("error_stddevs", {})
    if not isinstance(channels, Mapping) or not isinstance(errors, Mapping): raise ValueError("MADIS maritime channels and errors must be objects.")
    analysis = as_utc(analysis_time); start = analysis - timedelta(minutes=config.assimilation_window.before_minutes); end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    selected: dict[tuple[str, int], dict[str, object]] = {}
    for path in asset.paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
            required = {"stationName", "latitude", "longitude", "timeObs", "timeReceived", "windSpeed", "windDir"}
            missing = sorted(required - set(dataset.variables))
            if missing: raise KeyError(f"MADIS maritime file {path} is missing variables: {missing}.")
            names = _text(np.asarray(dataset.stationName.values)); times = np.asarray(dataset.timeObs.values, dtype=float); received = np.asarray(dataset.timeReceived.values, dtype=float)
            latitudes = np.asarray(dataset.latitude.values, dtype=float); longitudes = np.asarray(dataset.longitude.values, dtype=float)
            platform = np.asarray(dataset.dataPlatformType.values) if "dataPlatformType" in dataset else np.full(times.shape, -1)
            speed = np.asarray(dataset.windSpeed.values, dtype=float); direction = np.asarray(dataset.windDir.values, dtype=float)
            speed_qc = _text(np.asarray(dataset.windSpeedDD.values)) if "windSpeedDD" in dataset else np.full(times.shape, "")
            direction_qc = _text(np.asarray(dataset.windDirDD.values)) if "windDirDD" in dataset else np.full(times.shape, "")
            source_arrays = {variable: (np.asarray(dataset[field].values, dtype=float), _text(np.asarray(dataset[qc].values)) if qc in dataset else np.full(times.shape, "")) for variable, (field, qc) in _SOURCE_FIELDS.items() if field in dataset}
            for index, timestamp in enumerate(times):
                if not np.isfinite(timestamp) or not np.isfinite(received[index]): continue
                observed = datetime.fromtimestamp(float(timestamp), tz=timezone.utc); receipt = datetime.fromtimestamp(float(received[index]), tz=timezone.utc)
                if not start <= observed <= end or receipt > analysis: continue
                if not np.isfinite(latitudes[index]) or not np.isfinite(longitudes[index]): continue
                report: dict[str, object] = {"station": str(names[index]).strip(), "time": observed, "received": receipt, "latitude": float(latitudes[index]), "longitude": float(longitudes[index]), "platform": int(platform[index]), "values": {}}
                report_values = report["values"]
                for variable, (array, qc) in source_arrays.items():
                    value = float(array[index])
                    if np.isfinite(value) and str(qc[index]) not in _REJECTED_QC:
                        if variable in {"T2M", "D2M"} and 150 <= value <= 340: report_values[variable] = value
                        elif variable == "MSLMA" and 80000 <= value <= 110000: report_values[variable] = value
                if np.isfinite(speed[index]) and 0 <= speed[index] <= 100 and str(speed_qc[index]) not in _REJECTED_QC and np.isfinite(direction[index]) and 0 <= direction[index] <= 360 and str(direction_qc[index]) not in _REJECTED_QC:
                    radians = math.radians(direction[index]); report_values["UGRD10M"] = -speed[index] * math.sin(radians); report_values["VGRD10M"] = -speed[index] * math.cos(radians)
                if not report_values: continue
                key = (str(report["station"]), int(observed.timestamp()))
                if key not in selected or receipt > selected[key]["received"]: selected[key] = report
    reports = list(selected.values())
    if not reports: raise ValueError("No causally available MADIS maritime reports are in the window.")
    grid_latitudes, grid_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(np.asarray([r["latitude"] for r in reports]), np.asarray([r["longitude"] for r in reports]), grid_latitudes, grid_longitudes)
    reports = [report for report, keep in zip(reports, on_grid) if keep]; coordinates = coordinates[on_grid]
    if not reports: raise ValueError("No MADIS maritime reports are inside the HRRR domain.")
    locations: dict[int, list[list[float]]] = {}; physical: dict[int, list[float]] = {}; times_by_channel: dict[int, list[str]] = {}
    for index, report in enumerate(reports):
        for variable in variables:
            if variable not in report["values"]: continue
            channel = int(channels[variable]); locations.setdefault(channel, []).append([float(coordinates[index, 0]), float(coordinates[index, 1]), float(config.options.get("surface_level", 20))]); physical.setdefault(channel, []).append(float(report["values"][variable])); times_by_channel.setdefault(channel, []).append(format_utc(report["time"]))
    values: dict[int, np.ndarray] = {}; variances: dict[int, np.ndarray] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            channel = int(channels[variable])
            if channel not in physical: continue
            mean, standard_deviation = _normalization(normalization, variable); array = np.asarray(physical[channel], dtype=np.float32); error = float(errors[variable])
            values[channel] = ((array - mean) / standard_deviation)[None, :]; variances[channel] = np.full((1, array.size), (error / standard_deviation) ** 2, dtype=np.float32)
    metadata = ObservationMetadata(config.source_id, analysis, max(report["time"] for report in reports), str(config.options.get("grid_id", "hrrr-conus")), True, {
        "provider": asset.provider, "dataset": "MADIS maritime", "raw_files": [str(path) for path in asset.paths], "request_urls": list(asset.request_urls), "retrieved_at": format_utc(asset.retrieved_at),
        "variables": list(variables), "stations": [report["station"] for report in reports], "platform_types": [report["platform"] for report in reports], "observation_times": {str(key): value for key, value in times_by_channel.items()},
        "time_policy": "observation_in_window_and_received_no_later_than_analysis", "madis_qc_rejected_descriptors": sorted(_REJECTED_QC), "normalization_file": str(normalization_path),
    })
    observations = PointObservationSet(metadata, {key: np.asarray(value, dtype=np.float32) for key, value in locations.items()}, values, variances)
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True); observations.save_npz(output_path); return observations
