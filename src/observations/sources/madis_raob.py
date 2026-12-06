"""MADIS radiosonde retrieval and pressure-level point preparation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import base64
import gzip
import logging
import math
import os
from pathlib import Path
import time
from typing import Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import xarray as xr

from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import (
    ObservationKind,
    ObservationMetadata,
    PointObservationSet,
    as_utc,
    format_utc,
)


LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "point/raob/netcdf"
_PRESSURE_VARIABLE_ORDER = ("UGRD", "VGRD", "VVEL", "TMP", "HGT", "SPFH")
_SUPPORTED_VARIABLES = frozenset({"UGRD", "VGRD", "TMP", "HGT", "SPFH"})
_REJECTED_QC = frozenset({"X", "Q", "B"})


class MadisRadiosondeAvailabilityError(RuntimeError):
    """No MADIS radiosonde file exists in the configured time window."""


@dataclass(frozen=True)
class MadisRadiosondeAsset:
    """Locally cached MADIS hourly radiosonde files and their provenance."""

    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime

    @property
    def path(self) -> Path:
        """Return the first path for generic asset logging."""
        return self.paths[0]


def _hours_in_window(
    analysis_time: datetime, config: ObservationSourceConfig
) -> tuple[datetime, ...]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    cursor = start.replace(minute=0, second=0, microsecond=0)
    hours = []
    while cursor <= end:
        hours.append(cursor)
        cursor += timedelta(hours=1)
    return tuple(hours)


def _request_url(hour: datetime, config: ObservationSourceConfig) -> str:
    endpoint = str(config.options.get("endpoint", _DEFAULT_ENDPOINT)).rstrip("/")
    archive_root = str(
        config.options.get("archive_root", _DEFAULT_ARCHIVE_ROOT)
    ).strip("/")
    dataset_path = str(
        config.options.get("dataset_path", _DEFAULT_DATASET_PATH)
    ).strip("/")
    return (
        f"{endpoint}/{archive_root}/{hour:%Y/%m/%d}/{dataset_path}/"
        f"{hour:%Y%m%d_%H00}.gz"
    )


def _default_http_get(
    url: str,
    timeout_seconds: float,
    user_agent: str,
    username: str | None,
    password: str | None,
) -> bytes:
    headers = {"Accept": "application/gzip,application/octet-stream", "User-Agent": user_agent}
    if username:
        token = base64.b64encode(f"{username}:{password or ''}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout_seconds) as response:
        status = int(getattr(response, "status", response.getcode()))
        if status != 200:
            raise OSError(f"MADIS returned HTTP {status} for {url}.")
        return response.read()


def download_madis_radiosondes(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str, str | None, str | None], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisRadiosondeAsset:
    """Download every MADIS hourly radiosonde file intersecting the window."""
    if config.source_type != "madis_raob":
        raise ValueError("MADIS radiosonde retrieval requires source_type='madis_raob'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("MADIS radiosondes must use the point representation.")

    options = config.options
    attempts = int(options.get("download_attempts", 3))
    retry_seconds = float(options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(options.get("request_timeout_seconds", 60.0))
    if attempts < 1 or retry_seconds < 0 or timeout_seconds <= 0:
        raise ValueError("Invalid MADIS retry or timeout settings.")
    user_agent = str(options.get("user_agent", "HRRRCast/1.0 (MADIS radiosonde ingestion)"))
    username = os.environ.get(str(options.get("username_env", "MADIS_USERNAME")))
    password = os.environ.get(str(options.get("password_env", "MADIS_PASSWORD")))
    transport = http_get or _default_http_get
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    urls: list[str] = []
    for hour in _hours_in_window(analysis_time, config):
        url = _request_url(hour, config)
        path = output_directory / f"madis_raob_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(url)
            continue
        temporary_path = path.with_suffix(".nc.part")
        missing = False
        for attempt in range(1, attempts + 1):
            try:
                compressed = transport(
                    url, timeout_seconds, user_agent, username, password
                )
                decoded = gzip.decompress(compressed)
                if not decoded.startswith((b"CDF", b"\x89HDF")):
                    raise ValueError(f"MADIS payload from {url} is not NetCDF.")
                temporary_path.write_bytes(decoded)
                os.replace(temporary_path, path)
                paths.append(path)
                urls.append(url)
                break
            except HTTPError as exc:
                temporary_path.unlink(missing_ok=True)
                if exc.code == 404:
                    missing = True
                    break
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise RuntimeError(f"MADIS returned HTTP {exc.code} for {url}.") from exc
                if attempt == attempts:
                    raise RuntimeError(f"Failed to download MADIS radiosondes from {url}.") from exc
            except (URLError, OSError, EOFError, ValueError) as exc:
                temporary_path.unlink(missing_ok=True)
                if attempt == attempts:
                    raise RuntimeError(f"Failed to download MADIS radiosondes from {url}.") from exc
            if attempt < attempts:
                time.sleep(retry_seconds)
        if missing:
            LOGGER.info("No MADIS radiosonde file published for %s.", hour.isoformat())

    if not paths:
        raise MadisRadiosondeAvailabilityError(
            "No MADIS radiosonde files were available inside the assimilation window."
        )
    retrieved_at = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    return MadisRadiosondeAsset(tuple(paths), tuple(urls), retrieved_at)


def find_local_madis_radiosondes(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisRadiosondeAsset:
    """Find cached MADIS radiosonde files intersecting the window."""
    paths = []
    urls = []
    directory = Path(directory)
    for hour in _hours_in_window(analysis_time, config):
        path = directory / f"madis_raob_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(_request_url(hour, config))
    if not paths:
        raise FileNotFoundError(f"No cached MADIS radiosondes found in {directory}.")
    retrieved_at = datetime.fromtimestamp(
        max(path.stat().st_mtime for path in paths), tz=timezone.utc
    )
    return MadisRadiosondeAsset(tuple(paths), tuple(urls), retrieved_at)


def madis_radiosonde_asset_from_path(path: str | Path) -> MadisRadiosondeAsset:
    """Construct an asset from one explicit MADIS NetCDF file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MADIS radiosonde NetCDF does not exist: {path}.")
    return MadisRadiosondeAsset(
        (path,), (path.as_uri(),), datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    )


def _decode_strings(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "S":
        return np.char.decode(array, "ascii", errors="ignore")
    return array.astype(str)


def _valid(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.isfinite(array) & (np.abs(array) < 9.0e4)


def _qc_valid(dataset: xr.Dataset, name: str) -> np.ndarray:
    if name not in dataset:
        return np.ones(dataset["prMan"].shape, dtype=bool)
    descriptors = _decode_strings(dataset[name].values)
    return ~np.isin(np.char.upper(descriptors), tuple(_REJECTED_QC))


def _normalization_stats(
    dataset: xr.Dataset, variable_name: str, level_index: int
) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(f"Normalization variable {variable_name!r} is missing.")
    values = np.asarray(dataset[variable_name].values, dtype=np.float64)
    if values.ndim == 1:
        stats = values
    elif values.ndim >= 2:
        if level_index >= values.shape[1]:
            raise IndexError(
                f"Normalization variable {variable_name!r} has no level index {level_index}."
            )
        stats = values[:, level_index]
    else:
        raise ValueError(f"Normalization variable {variable_name!r} has invalid shape.")
    mean, standard_deviation = float(stats[0]), float(stats[1])
    if not np.isfinite(mean) or not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"Invalid normalization statistics for {variable_name!r}.")
    return mean, standard_deviation


def _specific_humidity(dewpoint_kelvin: np.ndarray, pressure_hpa: np.ndarray) -> np.ndarray:
    """Return specific humidity in kg/kg from dewpoint and pressure in hPa."""
    dewpoint_celsius = dewpoint_kelvin - 273.15
    vapor_pressure = 6.112 * np.exp(
        17.67 * dewpoint_celsius / np.maximum(dewpoint_celsius + 243.5, 1.0)
    )
    return 0.622 * vapor_pressure / np.maximum(pressure_hpa - 0.378 * vapor_pressure, 1.0)


def _dewpoint_kelvin(
    temperature_kelvin: np.ndarray,
    moisture_values: np.ndarray,
    moisture_long_name: object,
) -> np.ndarray:
    """Decode MADIS ``tdMan`` as dewpoint or dewpoint depression."""
    temperature = np.asarray(temperature_kelvin, dtype=np.float64)
    moisture = np.asarray(moisture_values, dtype=np.float64)
    long_name = str(moisture_long_name or "").strip().lower()
    if "depression" in long_name:
        return temperature - moisture
    if "dew point" in long_name or "dewpoint" in long_name:
        return moisture
    raise ValueError(
        "Cannot determine whether MADIS tdMan contains dewpoint temperature or "
        f"dewpoint depression from long_name={moisture_long_name!r}."
    )


def _pressure_hpa(values: np.ndarray, units: object) -> np.ndarray:
    """Convert MADIS pressure values to the hPa convention used by model levels."""
    pressure = np.asarray(values, dtype=np.float64)
    normalized_units = str(units or "").strip().lower().replace(" ", "")
    if normalized_units in {"pa", "pascal", "pascals"}:
        return pressure / 100.0
    if normalized_units in {"hpa", "hectopascal", "hectopascals", "mb", "mbar"}:
        return pressure
    if not normalized_units:
        finite = pressure[np.isfinite(pressure) & (np.abs(pressure) < 9.0e8)]
        if finite.size and float(np.nanmedian(np.abs(finite))) > 2_000.0:
            return pressure / 100.0
        return pressure
    raise ValueError(f"Unsupported MADIS radiosonde pressure units: {units!r}.")


def _interpolate_profile(
    pressure: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    target_pressure: float,
    max_gap_hpa: float,
) -> float | None:
    keep = _valid(pressure) & _valid(values) & valid
    pressure = np.asarray(pressure[keep], dtype=np.float64)
    values = np.asarray(values[keep], dtype=np.float64)
    if pressure.size == 0:
        return None
    unique_pressure, unique_indices = np.unique(pressure, return_index=True)
    values = values[unique_indices]
    order = np.argsort(unique_pressure)
    pressure = unique_pressure[order]
    values = values[order]
    exact = np.flatnonzero(np.isclose(pressure, target_pressure, atol=0.1))
    if exact.size:
        return float(values[exact[0]])
    upper = np.searchsorted(pressure, target_pressure)
    if upper == 0 or upper == pressure.size:
        return None
    lower = upper - 1
    if pressure[upper] - pressure[lower] > max_gap_hpa:
        return None
    weight = (
        (math.log(target_pressure) - math.log(pressure[lower]))
        / (math.log(pressure[upper]) - math.log(pressure[lower]))
    )
    return float(values[lower] + weight * (values[upper] - values[lower]))


def _channel_index(variable: str, level_index: int, level_count: int) -> int:
    return _PRESSURE_VARIABLE_ORDER.index(variable) * level_count + level_index


def _read_soundings(
    paths: Iterable[Path],
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> list[Mapping[str, object]]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    selected: dict[str, Mapping[str, object]] = {}
    for path in paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
            required = {"staName", "staLat", "staLon", "synTime", "prMan"}
            missing = required - set(dataset.variables)
            if missing:
                raise ValueError(f"MADIS radiosonde file {path} is missing {sorted(missing)}.")
            names = _decode_strings(dataset["staName"].values)
            if names.ndim > 1:
                names = np.asarray(["".join(row).strip() for row in names])
            times = np.asarray(dataset["synTime"].values, dtype=np.float64)
            pressure_units = dataset["prMan"].attrs.get("units", "")
            moisture_long_name = (
                dataset["tdMan"].attrs.get("long_name", "") if "tdMan" in dataset else ""
            )
            for record_index in range(times.size):
                if not np.isfinite(times[record_index]):
                    continue
                observation_time = datetime.fromtimestamp(times[record_index], tz=timezone.utc)
                if not start <= observation_time <= end:
                    continue
                station_id = str(names[record_index]).strip() or f"record-{record_index}"
                latitude = float(dataset["staLat"].values[record_index])
                longitude = float(dataset["staLon"].values[record_index])
                if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                    continue
                record: dict[str, object] = {
                    "station_id": station_id,
                    "time": observation_time,
                    "latitude": latitude,
                    "longitude": longitude,
                    "pressure": _pressure_hpa(
                        dataset["prMan"].values[record_index], pressure_units
                    ),
                }
                for name in ("tpMan", "tdMan", "htMan", "wdMan", "wsMan"):
                    if name in dataset:
                        record[name] = np.asarray(dataset[name].values[record_index])
                        record[f"{name}Valid"] = _qc_valid(dataset, f"{name}DD")[record_index]
                if "tdMan" in record:
                    if "tpMan" not in record:
                        raise ValueError(
                            f"MADIS radiosonde file {path} contains tdMan without tpMan."
                        )
                    record["tdMan"] = _dewpoint_kelvin(
                        np.asarray(record["tpMan"]),
                        np.asarray(record["tdMan"]),
                        moisture_long_name,
                    )
                    record["tdManValid"] = np.asarray(record["tdManValid"]) & np.asarray(
                        record["tpManValid"]
                    )
                previous = selected.get(station_id)
                if previous is None or observation_time > previous["time"]:
                    selected[station_id] = record
    return [selected[key] for key in sorted(selected)]


def prepare_madis_radiosonde_observations(
    asset: MadisRadiosondeAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Interpolate QC-passing soundings to model pressure levels and serialize."""
    levels = tuple(float(value) for value in config.options.get("pressure_levels_hpa", ()))
    if not levels or any(not np.isfinite(value) or value <= 0 for value in levels):
        raise ValueError("MADIS radiosonde pressure_levels_hpa must contain positive values.")
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported MADIS radiosonde variables: {variables}.")
    error_stddevs = config.options.get("error_stddevs", {})
    if not isinstance(error_stddevs, Mapping):
        raise ValueError("MADIS radiosonde error_stddevs must be an object.")
    max_gap_hpa = float(config.options.get("maximum_interpolation_gap_hpa", 100.0))
    if not np.isfinite(max_gap_hpa) or max_gap_hpa <= 0:
        raise ValueError("maximum_interpolation_gap_hpa must be positive.")

    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    soundings = _read_soundings(asset.paths, analysis_time, config)
    if not soundings:
        raise ValueError("MADIS radiosonde files contain no soundings in the window.")
    latitudes = np.asarray([row["latitude"] for row in soundings], dtype=np.float64)
    longitudes = np.asarray([row["longitude"] for row in soundings], dtype=np.float64)
    fractional_coordinates, inside = lat_lon_to_hrrr_fractional_coordinates(
        latitudes, longitudes, target_latitudes, target_longitudes
    )

    locations: dict[int, list[list[float]]] = {}
    physical_values: dict[int, list[float]] = {}
    station_ids: dict[int, list[str]] = {}
    observation_times: dict[int, list[str]] = {}
    with xr.open_dataset(normalization_path) as normalization:
        normalized_values: dict[int, np.ndarray] = {}
        normalized_variances: dict[int, np.ndarray] = {}
        for record_index, record in enumerate(soundings):
            if not inside[record_index]:
                continue
            pressure = np.asarray(record["pressure"])
            direction = np.asarray(record.get("wdMan", np.full_like(pressure, np.nan)))
            speed = np.asarray(record.get("wsMan", np.full_like(pressure, np.nan)))
            radians = np.deg2rad(direction)
            source_values = {
                "TMP": np.asarray(record.get("tpMan", np.full_like(pressure, np.nan))),
                "HGT": np.asarray(record.get("htMan", np.full_like(pressure, np.nan))),
                "SPFH": _specific_humidity(
                    np.asarray(record.get("tdMan", np.full_like(pressure, np.nan))), pressure
                ),
                "UGRD": -speed * np.sin(radians),
                "VGRD": -speed * np.cos(radians),
            }
            source_valid = {
                "TMP": np.asarray(record.get("tpManValid", np.zeros_like(pressure, dtype=bool))),
                "HGT": np.asarray(record.get("htManValid", np.zeros_like(pressure, dtype=bool))),
                "SPFH": np.asarray(record.get("tdManValid", np.zeros_like(pressure, dtype=bool))),
                "UGRD": np.asarray(record.get("wdManValid", False)) & np.asarray(record.get("wsManValid", False)),
                "VGRD": np.asarray(record.get("wdManValid", False)) & np.asarray(record.get("wsManValid", False)),
            }
            for variable in variables:
                for level_index, level in enumerate(levels):
                    value = _interpolate_profile(
                        pressure, source_values[variable], source_valid[variable], level, max_gap_hpa
                    )
                    if value is None:
                        continue
                    channel = _channel_index(variable, level_index, len(levels))
                    locations.setdefault(channel, []).append(
                        [
                            float(fractional_coordinates[record_index, 0]),
                            float(fractional_coordinates[record_index, 1]),
                            float(level_index),
                        ]
                    )
                    physical_values.setdefault(channel, []).append(value)
                    station_ids.setdefault(channel, []).append(str(record["station_id"]))
                    observation_times.setdefault(channel, []).append(format_utc(record["time"]))

        for channel, values_list in physical_values.items():
            variable_index, level_index = divmod(channel, len(levels))
            variable = _PRESSURE_VARIABLE_ORDER[variable_index]
            mean, standard_deviation = _normalization_stats(normalization, variable, level_index)
            values = np.asarray(values_list, dtype=np.float32)
            normalized_values[channel] = ((values - mean) / standard_deviation)[None, :].astype(np.float32)
            error = float(error_stddevs.get(variable, 1.0))
            if not np.isfinite(error) or error <= 0:
                raise ValueError(f"Invalid error standard deviation for {variable}.")
            normalized_variances[channel] = np.full(
                (1, values.size), (error / standard_deviation) ** 2, dtype=np.float32
            )

    if not physical_values:
        raise ValueError("No QC-passing MADIS radiosonde values mapped to model levels.")
    point_locations = {
        channel: np.asarray(channel_locations, dtype=np.float32)
        for channel, channel_locations in locations.items()
    }
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=as_utc(analysis_time),
        observation_time=max(row["time"] for row in soundings),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": "NOAA MADIS",
            "dataset": "radiosonde",
            "raw_files": [str(path) for path in asset.paths],
            "request_urls": list(asset.request_urls),
            "retrieved_at": format_utc(asset.retrieved_at),
            "pressure_levels_hpa": list(levels),
            "physical_units": {"SPFH": "kg kg-1"},
            "variables": list(variables),
            "station_ids": {str(key): value for key, value in station_ids.items()},
            "observation_times": {str(key): value for key, value in observation_times.items()},
            "qc_rejected_descriptors": sorted(_REJECTED_QC),
            "moisture_conversion": "tdMan dewpoint depression subtracted from tpMan",
            "vertical_interpolation": "linear_in_log_pressure",
            "maximum_interpolation_gap_hpa": max_gap_hpa,
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(
        metadata=metadata,
        locations=point_locations,
        values=normalized_values,
        variances=normalized_variances,
    )
    observations.save_npz(output_path)
    return observations
