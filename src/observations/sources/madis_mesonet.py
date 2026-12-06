"""MADIS integrated mesonet hourly archive retrieval and point preparation.

The public MADIS archive stores one gzip-compressed NetCDF file per hour under
``LDAD/mesonet/netCDF``.  This module caches the uncompressed NetCDF
atomically, selects causally available surface reports, applies MADIS summary
QC descriptors, and maps only directly compatible surface quantities to model
channels.  In particular, ``totalColumnPWV`` is retained as GPS-Met provenance
and is never interpreted as pressure-level specific humidity.
"""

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
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings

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
_DEFAULT_DATASET_PATH = "LDAD/mesonet/netCDF"
_DEFAULT_PROVIDER = "NOAA MADIS public integrated mesonet archive"
_SUPPORTED_VARIABLES = frozenset({"T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"})
_REJECTED_QC = frozenset({"X", "Q", "B", "k"})
_SOURCE_FIELDS = {
    "T2M": ("temperature", "temperatureDD"),
    "D2M": ("dewpoint", "dewpointDD"),
    "MSLMA": ("seaLevelPressure", "seaLevelPressureDD"),
}
_RESTRICTION_DESCRIPTIONS = {
    0: "no restrictions",
    1: "road variables restricted",
    2: "all data restricted - r",
    3: "all data restricted - r2",
    4: "all data restricted - g",
    5: "all data restricted - n",
    6: "all data restricted - a",
}


class MadisMesonetAvailabilityError(RuntimeError):
    """No MADIS integrated mesonet archive exists in the requested window."""


class MadisMesonetRequestError(RuntimeError):
    """A permanent MADIS archive request failure that should not be retried."""


@dataclass(frozen=True)
class MadisMesonetAsset:
    """Locally cached hourly MADIS mesonet files and retrieval provenance."""

    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if not self.paths:
            raise ValueError("A MADIS mesonet asset must contain at least one path.")
        if len(self.paths) != len(self.request_urls):
            raise ValueError("MADIS mesonet paths and request URLs must have equal length.")

    @property
    def path(self) -> Path:
        """Return the first path for generic asset logging."""
        return self.paths[0]


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "madis_mesonet":
        raise ValueError(
            f"MADIS mesonet {operation} requires source_type='madis_mesonet'."
        )
    if config.representation is not ObservationKind.POINT:
        raise ValueError("MADIS mesonet observations must use the point representation.")


def _hours_in_window(
    analysis_time: datetime, config: ObservationSourceConfig
) -> tuple[datetime, ...]:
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
    archive_root = str(
        config.options.get("archive_root", _DEFAULT_ARCHIVE_ROOT)
    ).strip("/")
    dataset_path = str(
        config.options.get("dataset_path", _DEFAULT_DATASET_PATH)
    ).strip("/")
    if not endpoint or not archive_root or not dataset_path:
        raise ValueError("MADIS endpoint, archive_root, and dataset_path must not be empty.")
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
    headers = {
        "Accept": "application/gzip,application/octet-stream",
        "User-Agent": user_agent,
    }
    if username:
        token = base64.b64encode(f"{username}:{password or ''}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", response.getcode()))
            if status != 200:
                raise OSError(f"MADIS returned HTTP {status} for {url}.")
            return response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (404, 408, 429):
            raise MadisMesonetRequestError(
                f"MADIS returned permanent HTTP {exc.code} for {url}."
            ) from exc
        raise


def _decode_netcdf_payload(payload: bytes, url: str) -> bytes:
    try:
        decoded = gzip.decompress(payload)
    except (EOFError, OSError) as exc:
        raise ValueError(f"MADIS payload from {url} is not valid gzip data.") from exc
    if not decoded.startswith((b"CDF", b"\x89HDF")):
        raise ValueError(f"MADIS payload from {url} is not NetCDF.")
    return decoded


def download_madis_mesonet(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str, str | None, str | None], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisMesonetAsset:
    """Download and atomically cache all hourly files intersecting the window."""
    _validate_source(config, "retrieval")
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(config.options.get("request_timeout_seconds", 60.0))
    if attempts < 1 or retry_seconds < 0.0 or timeout_seconds <= 0.0:
        raise ValueError("Invalid MADIS mesonet retry or timeout settings.")
    user_agent = str(
        config.options.get(
            "user_agent", "HRRRCast/1.0 (MADIS integrated mesonet ingestion)"
        )
    ).strip()
    if not user_agent:
        raise ValueError("MADIS mesonet user_agent must not be empty.")
    username = os.environ.get(str(config.options.get("username_env", "MADIS_USERNAME")))
    password = os.environ.get(str(config.options.get("password_env", "MADIS_PASSWORD")))
    transport = http_get or _default_http_get

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    urls: list[str] = []
    downloaded_any = False
    for hour in _hours_in_window(analysis_time, config):
        url = _request_url(hour, config)
        path = directory / f"madis_mesonet_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(url)
            continue

        temporary_path = path.with_suffix(path.suffix + ".part")
        unavailable = False
        for attempt in range(1, attempts + 1):
            try:
                payload = transport(url, timeout_seconds, user_agent, username, password)
                decoded = _decode_netcdf_payload(payload, url)
                temporary_path.write_bytes(decoded)
                os.replace(temporary_path, path)
                paths.append(path)
                urls.append(url)
                downloaded_any = True
                break
            except HTTPError as exc:
                temporary_path.unlink(missing_ok=True)
                if exc.code == 404:
                    unavailable = True
                    break
                if 400 <= exc.code < 500 and exc.code not in (408, 429):
                    raise MadisMesonetRequestError(
                        f"MADIS returned permanent HTTP {exc.code} for {url}."
                    ) from exc
                if attempt == attempts:
                    raise RuntimeError(
                        f"Failed to download MADIS mesonet data from {url}."
                    ) from exc
            except MadisMesonetRequestError:
                temporary_path.unlink(missing_ok=True)
                raise
            except (URLError, OSError, ValueError) as exc:
                temporary_path.unlink(missing_ok=True)
                if attempt == attempts:
                    raise RuntimeError(
                        f"Failed to download MADIS mesonet data from {url}."
                    ) from exc
            if attempt < attempts:
                time.sleep(retry_seconds)
        if unavailable:
            LOGGER.info("No MADIS mesonet archive was published for %s.", hour.isoformat())

    if not paths:
        raise MadisMesonetAvailabilityError(
            "No MADIS integrated mesonet files were available inside the assimilation window."
        )
    if downloaded_any:
        retrieved_at = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    else:
        retrieved_at = datetime.fromtimestamp(
            max(path.stat().st_mtime for path in paths), tz=timezone.utc
        )
    return MadisMesonetAsset(tuple(paths), tuple(urls), retrieved_at)


def find_local_madis_mesonet(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisMesonetAsset:
    """Find non-empty cached hourly files intersecting the configured window."""
    _validate_source(config, "discovery")
    paths: list[Path] = []
    urls: list[str] = []
    directory = Path(directory)
    for hour in _hours_in_window(analysis_time, config):
        path = directory / f"madis_mesonet_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(_request_url(hour, config))
    if not paths:
        raise FileNotFoundError(f"No cached MADIS mesonet files found in {directory}.")
    retrieved_at = datetime.fromtimestamp(
        max(path.stat().st_mtime for path in paths), tz=timezone.utc
    )
    return MadisMesonetAsset(tuple(paths), tuple(urls), retrieved_at)


def madis_mesonet_asset_from_path(path: str | Path) -> MadisMesonetAsset:
    """Construct an asset from one explicit MADIS mesonet NetCDF file."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"MADIS mesonet NetCDF does not exist or is empty: {path}.")
    return MadisMesonetAsset(
        (path,),
        (path.resolve().as_uri(),),
        datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
    )


def _decode_strings(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim > 1 and array.dtype.kind in "SU":
        if array.dtype.kind == "S":
            return np.asarray(
                [b"".join(row.tolist()).decode("utf-8", errors="replace").strip() for row in array]
            )
        return np.asarray(["".join(row.tolist()).strip() for row in array])
    if array.dtype.kind == "S":
        return np.char.strip(np.char.decode(array, "utf-8", errors="replace"))
    return np.char.strip(array.astype(str))


def _numbers(dataset: xr.Dataset, name: str, size: int, default: float = np.nan) -> np.ndarray:
    if name not in dataset:
        return np.full(size, default, dtype=np.float64)
    values = np.asarray(dataset[name].values, dtype=np.float64)
    if values.shape != (size,):
        raise ValueError(f"MADIS variable {name!r} must have shape ({size},).")
    values = values.copy()
    values[~np.isfinite(values) | (np.abs(values) >= 9.0e30)] = np.nan
    return values


def _strings(dataset: xr.Dataset, name: str, size: int) -> np.ndarray:
    if name not in dataset:
        return np.full(size, "", dtype=str)
    values = _decode_strings(dataset[name].values)
    if values.shape != (size,):
        raise ValueError(f"MADIS variable {name!r} must have {size} records.")
    return values.astype(str)


def _qc_passes(descriptor: str) -> bool:
    return descriptor.strip() not in _REJECTED_QC


def _epoch_time(value: float) -> datetime | None:
    if not np.isfinite(value):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _restriction_level(value: float) -> int | None:
    if not np.isfinite(value):
        return None
    level = int(value)
    return level if math.isclose(value, level) else None


def _record_identity(provider: str, provider_id: str, station_id: str, index: int) -> str:
    identifier = provider_id.strip() or station_id.strip() or f"record-{index}"
    return f"{provider.strip()}:{identifier}" if provider.strip() else identifier


def _read_reports(
    paths: Iterable[Path],
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    require_received = bool(config.options.get("require_received_time", True))
    allow_restricted = bool(config.options.get("allow_restricted_data", False))
    selected: dict[str, dict[str, Any]] = {}
    licenses: set[str] = set()
    pwv_metadata: dict[str, Any] = {
        "source_variable": "totalColumnPWV",
        "long_name": "Total column precipitable water vapor",
        "units": "centimeters",
        "standard_name": "atmosphere_water_vapor_content",
        "mapped_to_model_channel": False,
        "mapping_note": (
            "Column-integrated GPS-Met water vapor is retained as metadata only; "
            "it is not pressure-level specific humidity (SPFH)."
        ),
    }

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"MADIS mesonet NetCDF does not exist: {path}.")
        # Public MADIS mesonet files commonly declare both the legacy -9999
        # sentinel and the NetCDF type fill value. Xarray intentionally masks
        # both values but emits one SerializationWarning per variable.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"variable .* has multiple fill values .* decoding all values to NaN\.",
                category=xr.SerializationWarning,
            )
            with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
                required = {"latitude", "longitude", "observationTime"}
                missing = required - set(dataset.variables)
                if missing:
                    raise ValueError(f"MADIS mesonet file {path} is missing {sorted(missing)}.")
                if "recNum" not in dataset.sizes:
                    raise ValueError(f"MADIS mesonet file {path} has no recNum dimension.")
                size = int(dataset.sizes["recNum"])
                latitude = _numbers(dataset, "latitude", size)
                longitude = _numbers(dataset, "longitude", size)
                elevation = _numbers(dataset, "elevation", size)
                observation_epoch = _numbers(dataset, "observationTime", size)
                received_epoch = _numbers(dataset, "receivedTime", size)
                report_epoch = _numbers(dataset, "reportTime", size)
                provider_ids = _strings(dataset, "providerId", size)
                station_ids = _strings(dataset, "stationId", size)
                providers = _strings(dataset, "dataProvider", size)
                station_types = _strings(dataset, "stationType", size)
                restrictions = _numbers(dataset, "restrictedDataLevel", size)
                pwv = _numbers(dataset, "totalColumnPWV", size)

                source_values = {
                    name: _numbers(dataset, source_name, size)
                    for name, (source_name, _) in _SOURCE_FIELDS.items()
                }
                source_qc = {
                    name: _strings(dataset, qc_name, size)
                    for name, (_, qc_name) in _SOURCE_FIELDS.items()
                }
                wind_speed = _numbers(dataset, "windSpeed", size)
                wind_direction = _numbers(dataset, "windDir", size)
                wind_speed_qc = _strings(dataset, "windSpeedDD", size)
                wind_direction_qc = _strings(dataset, "windDirDD", size)

                license_text = str(dataset.attrs.get("license", "")).strip()
                if license_text:
                    licenses.add(license_text)
                if "totalColumnPWV" in dataset:
                    variable = dataset["totalColumnPWV"]
                    for key in ("long_name", "units", "standard_name"):
                        if key in variable.attrs:
                            pwv_metadata[key] = str(variable.attrs[key])

                for index in range(size):
                    observation_time = _epoch_time(observation_epoch[index])
                    if observation_time is None or not start <= observation_time <= end:
                        continue
                    received_time = _epoch_time(received_epoch[index])
                    if require_received and (received_time is None or received_time > end):
                        continue
                    report_time = _epoch_time(report_epoch[index])
                    level = _restriction_level(restrictions[index])
                    if not allow_restricted and level is not None and level > 0:
                        continue
                    if not (
                        np.isfinite(latitude[index])
                        and np.isfinite(longitude[index])
                        and -90.0 <= latitude[index] <= 90.0
                        and -180.0 <= longitude[index] <= 180.0
                    ):
                        continue

                    values: dict[str, float] = {}
                    qc: dict[str, str] = {}
                    temperature = source_values["T2M"][index]
                    if (
                        np.isfinite(temperature)
                        and 180.0 <= temperature <= 340.0
                        and _qc_passes(source_qc["T2M"][index])
                    ):
                        values["T2M"] = float(temperature)
                        qc["T2M"] = source_qc["T2M"][index]
                    dewpoint = source_values["D2M"][index]
                    if (
                        np.isfinite(dewpoint)
                        and 170.0 <= dewpoint <= 330.0
                        and _qc_passes(source_qc["D2M"][index])
                    ):
                        values["D2M"] = float(dewpoint)
                        qc["D2M"] = source_qc["D2M"][index]
                    pressure = source_values["MSLMA"][index]
                    if (
                        np.isfinite(pressure)
                        and 80000.0 <= pressure <= 110000.0
                        and _qc_passes(source_qc["MSLMA"][index])
                    ):
                        values["MSLMA"] = float(pressure)
                        qc["MSLMA"] = source_qc["MSLMA"][index]

                    speed = wind_speed[index]
                    direction = wind_direction[index]
                    speed_ok = (
                        np.isfinite(speed)
                        and 0.0 <= speed <= 150.0
                        and _qc_passes(wind_speed_qc[index])
                    )
                    direction_ok = (
                        np.isfinite(direction)
                        and 0.0 <= direction <= 360.0
                        and _qc_passes(wind_direction_qc[index])
                    )
                    if speed_ok and (direction_ok or speed == 0.0):
                        radians = np.deg2rad(direction if direction_ok else 0.0)
                        values["UGRD10M"] = float(-speed * np.sin(radians))
                        values["VGRD10M"] = float(-speed * np.cos(radians))
                        qc["UGRD10M"] = f"speed:{wind_speed_qc[index]},direction:{wind_direction_qc[index]}"
                        qc["VGRD10M"] = qc["UGRD10M"]

                    identity = _record_identity(
                        providers[index], provider_ids[index], station_ids[index], index
                    )
                    record = {
                        "identity": identity,
                        "provider": providers[index],
                        "provider_id": provider_ids[index],
                        "station_id": station_ids[index],
                        "station_type": station_types[index],
                        "latitude": float(latitude[index]),
                        "longitude": float(longitude[index]),
                        "elevation_m": float(elevation[index]) if np.isfinite(elevation[index]) else None,
                        "observation_time": observation_time,
                        "report_time": report_time,
                        "received_time": received_time,
                        "restricted_data_level": level,
                        "values": values,
                        "qc": qc,
                        "total_column_pwv_cm": float(pwv[index]) if np.isfinite(pwv[index]) and pwv[index] >= 0.0 else None,
                    }
                    previous = selected.get(identity)
                    ordering = (observation_time, received_time or observation_time)
                    if previous is None:
                        selected[identity] = record
                    else:
                        previous_ordering = (
                            previous["observation_time"],
                            previous["received_time"] or previous["observation_time"],
                        )
                        if ordering > previous_ordering:
                            selected[identity] = record

    provenance = {
        "licenses": sorted(licenses),
        "gps_met_total_column_pwv": pwv_metadata,
    }
    return [selected[key] for key in sorted(selected)], provenance


def _normalization_stats(dataset: xr.Dataset, variable_name: str) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(
            f"Normalization file does not contain MADIS mesonet variable {variable_name!r}."
        )
    statistics = np.asarray(dataset[variable_name].values, dtype=np.float64)
    if statistics.ndim == 0 or statistics.shape[0] < 2:
        raise ValueError(
            f"Normalization statistics for {variable_name!r} must contain mean and std."
        )
    mean = float(np.nanmean(statistics[0]))
    standard_deviation = float(np.nanmean(statistics[1]))
    if not np.isfinite(mean):
        raise ValueError(f"Normalization mean for {variable_name!r} must be finite.")
    if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError(
            f"Normalization std for {variable_name!r} must be finite and positive."
        )
    return mean, standard_deviation


def _configured_variables(
    config: ObservationSourceConfig,
) -> tuple[tuple[str, ...], dict[str, int], dict[str, float]]:
    raw_variables = config.options.get("variables")
    if not isinstance(raw_variables, Sequence) or isinstance(raw_variables, (str, bytes)):
        raise ValueError("MADIS mesonet options.variables must be a sequence.")
    variables = tuple(str(value) for value in raw_variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("MADIS mesonet variables must be non-empty and unique.")
    unsupported = sorted(set(variables) - _SUPPORTED_VARIABLES)
    if unsupported:
        if "SPFH" in unsupported:
            raise ValueError(
                "MADIS mesonet totalColumnPWV is column-integrated water vapor and "
                "cannot be mapped to SPFH."
            )
        raise ValueError(f"Unsupported MADIS mesonet variables: {unsupported}.")

    raw_channels = config.options.get("channel_indices")
    raw_errors = config.options.get("error_stddevs")
    if not isinstance(raw_channels, Mapping) or not isinstance(raw_errors, Mapping):
        raise ValueError("MADIS mesonet channel_indices and error_stddevs must be objects.")
    channel_indices = {str(key): int(value) for key, value in raw_channels.items()}
    error_stddevs = {str(key): float(value) for key, value in raw_errors.items()}
    missing_channels = sorted(set(variables) - channel_indices.keys())
    missing_errors = sorted(set(variables) - error_stddevs.keys())
    if missing_channels or missing_errors:
        raise ValueError(
            "MADIS mesonet mappings are incomplete; missing channels "
            f"{missing_channels}, missing error stddevs {missing_errors}."
        )
    if any(channel_indices[name] < 0 for name in variables):
        raise ValueError("MADIS mesonet channel indices must be non-negative.")
    if len({channel_indices[name] for name in variables}) != len(variables):
        raise ValueError("MADIS mesonet variables must use unique channel indices.")
    if any(
        not np.isfinite(error_stddevs[name]) or error_stddevs[name] <= 0.0
        for name in variables
    ):
        raise ValueError("MADIS mesonet error stddevs must be finite and positive.")
    return variables, channel_indices, error_stddevs


def prepare_madis_mesonet_observations(
    asset: MadisMesonetAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare QC-passing surface fields as normalized HRRR point observations."""
    _validate_source(config, "preparation")
    variables, channel_indices, error_stddevs = _configured_variables(config)
    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level) or surface_level < 0.0:
        raise ValueError("MADIS mesonet surface_level must be finite and non-negative.")

    reports, file_provenance = _read_reports(asset.paths, analysis_time, config)
    if not reports:
        raise ValueError("No causally available MADIS mesonet reports are in the window.")
    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    latitudes = np.asarray([report["latitude"] for report in reports], dtype=np.float64)
    longitudes = np.asarray([report["longitude"] for report in reports], dtype=np.float64)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        latitudes, longitudes, target_latitudes, target_longitudes
    )
    reports = [report for report, keep in zip(reports, on_grid) if keep]
    coordinates = coordinates[on_grid]
    if not reports:
        raise ValueError("No selected MADIS mesonet stations are inside the HRRR domain.")

    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    records_by_channel: dict[str, list[dict[str, Any]]] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            indices = [
                index for index, report in enumerate(reports) if variable in report["values"]
            ]
            if not indices:
                LOGGER.warning("No selected MADIS mesonet reports contain %s.", variable)
                continue
            channel = channel_indices[variable]
            mean, standard_deviation = _normalization_stats(normalization, variable)
            physical = np.asarray(
                [reports[index]["values"][variable] for index in indices],
                dtype=np.float32,
            )
            locations[channel] = np.column_stack(
                (
                    coordinates[indices, 0],
                    coordinates[indices, 1],
                    np.full(len(indices), surface_level, dtype=np.float32),
                )
            ).astype(np.float32)
            values[channel] = ((physical - mean) / standard_deviation)[None, :].astype(
                np.float32
            )
            variances[channel] = np.full(
                values[channel].shape,
                (error_stddevs[variable] / standard_deviation) ** 2,
                dtype=np.float32,
            )
            records_by_channel[str(channel)] = [
                {
                    "provider": reports[index]["provider"],
                    "provider_id": reports[index]["provider_id"],
                    "station_id": reports[index]["station_id"],
                    "station_type": reports[index]["station_type"],
                    "observation_time": format_utc(reports[index]["observation_time"]),
                    "report_time": (
                        format_utc(reports[index]["report_time"])
                        if reports[index]["report_time"] is not None
                        else None
                    ),
                    "received_time": (
                        format_utc(reports[index]["received_time"])
                        if reports[index]["received_time"] is not None
                        else None
                    ),
                    "restricted_data_level": reports[index]["restricted_data_level"],
                    "restricted_data_description": _RESTRICTION_DESCRIPTIONS.get(
                        reports[index]["restricted_data_level"], "unknown/not supplied"
                    ),
                    "qc_descriptor": reports[index]["qc"][variable],
                }
                for index in indices
            ]

    if not locations:
        raise ValueError("Selected MADIS mesonet reports contain no configured variables.")
    pwv_records = [
        {
            "provider": report["provider"],
            "provider_id": report["provider_id"],
            "station_id": report["station_id"],
            "station_type": report["station_type"],
            "observation_time": format_utc(report["observation_time"]),
            "restricted_data_level": report["restricted_data_level"],
            "total_column_pwv_cm": report["total_column_pwv_cm"],
        }
        for report in reports
        if report["total_column_pwv_cm"] is not None
    ]
    gps_met = dict(file_provenance["gps_met_total_column_pwv"])
    gps_met["records"] = pwv_records
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=as_utc(analysis_time),
        observation_time=max(report["observation_time"] for report in reports),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "dataset": "LDAD integrated mesonet",
            "archive_dataset_path": str(
                config.options.get("dataset_path", _DEFAULT_DATASET_PATH)
            ),
            "raw_files": [str(path) for path in asset.paths],
            "request_urls": list(asset.request_urls),
            "retrieved_at": format_utc(asset.retrieved_at),
            "licenses": file_provenance["licenses"],
            "variables": list(variables),
            "channel_indices": {name: channel_indices[name] for name in variables},
            "records_by_channel": records_by_channel,
            "restriction_policy": (
                "preserve_all_levels" if config.options.get("allow_restricted_data", False)
                else "exclude_records_with_restrictedDataLevel_greater_than_zero"
            ),
            "restriction_levels": {
                str(key): value for key, value in _RESTRICTION_DESCRIPTIONS.items()
            },
            "madis_qc_rejected_descriptors": sorted(_REJECTED_QC),
            "gps_met": gps_met,
            "normalization_file": str(normalization_path),
            "time_selection": "newest_per_provider_station_received_before_window_end",
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(output_path)
    LOGGER.info(
        "Saved %d MADIS mesonet values across %d channels to %s.",
        sum(array.shape[1] for array in values.values()),
        len(values),
        output_path,
    )
    return observations
