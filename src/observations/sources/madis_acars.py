"""MADIS archived ACARS retrieval and pressure-level point preparation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
import warnings

import numpy as np
import xarray as xr

from ..channels import (
    PRESSURE_LEVELS_HPA,
    pressure_channel,
    pressure_channel_components,
)
from ..config import ObservationSourceConfig
from ..grids import (
    lat_lon_to_hrrr_fractional_coordinates,
    load_hrrr_grid,
    rotate_earth_winds_to_hrrr_grid,
)
from ..schema import (
    ObservationKind,
    ObservationMetadata,
    PointObservationSet,
    as_utc,
    format_utc,
)
from ._normalization import pressure_normalization_stats
from ._point_common import (
    nearest_time_key,
    normalized_point_arrays,
)
from ._madis_archive import (
    download_hourly_archive,
    explicit_archive_file,
    find_local_hourly_archive,
)


LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "point/acars/netcdf"
_DEFAULT_PROVIDER = "NOAA MADIS public ACARS archive"
_SUPPORTED_VARIABLES = frozenset({"UGRD", "VGRD", "TMP", "SPFH"})
_REJECTED_QC = frozenset({"X", "Q", "B"})


class MadisAcarsAvailabilityError(RuntimeError):
    """No MADIS ACARS files were available for the requested window."""


class MadisAcarsRequestError(RuntimeError):
    """A permanent MADIS ACARS request failure that should not be retried."""


@dataclass(frozen=True)
class MadisAcarsAsset:
    """Locally cached hourly MADIS ACARS files and retrieval provenance."""

    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if not self.paths:
            raise ValueError("A MADIS ACARS asset must contain at least one path.")
        if len(self.paths) != len(self.request_urls):
            raise ValueError("MADIS ACARS paths and request URLs must have equal length.")

    @property
    def path(self) -> Path:
        """Return the first path for generic asset logging."""
        return self.paths[0]


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "madis_acars":
        raise ValueError(f"MADIS ACARS {operation} requires source_type='madis_acars'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("MADIS ACARS observations must use the point representation.")


def download_madis_acars(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str, str | None, str | None], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisAcarsAsset:
    """Download and atomically cache all hourly ACARS files in the window."""
    _validate_source(config, "retrieval")
    result = download_hourly_archive(
        analysis_time,
        output_directory,
        config,
        file_prefix="madis_acars",
        label="MADIS ACARS data",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
        default_user_agent="HRRRCast/1.0 (MADIS ACARS ingestion)",
        request_error=MadisAcarsRequestError,
        availability_error=MadisAcarsAvailabilityError,
        http_get=http_get,
        now=now,
        logger=LOGGER,
    )
    return MadisAcarsAsset(result.paths, result.request_urls, result.retrieved_at)


def find_local_madis_acars(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisAcarsAsset:
    """Find non-empty cached MADIS ACARS files intersecting the window."""
    _validate_source(config, "discovery")
    result = find_local_hourly_archive(
        directory,
        analysis_time,
        config,
        file_prefix="madis_acars",
        label="MADIS ACARS",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
    )
    return MadisAcarsAsset(result.paths, result.request_urls, result.retrieved_at)


def madis_acars_asset_from_path(path: str | Path) -> MadisAcarsAsset:
    """Construct an asset from one explicit MADIS ACARS NetCDF file."""
    result = explicit_archive_file(path, label="MADIS ACARS NetCDF")
    return MadisAcarsAsset(result.paths, result.request_urls, result.retrieved_at)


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
    return descriptor.strip().upper() not in _REJECTED_QC


def _epoch_time(value: float) -> datetime | None:
    if not np.isfinite(value):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _pressure_from_pressure_altitude_meters(altitude_m: float) -> float:
    """Convert ICAO pressure altitude to static pressure in pascals."""
    if not np.isfinite(altitude_m):
        return float("nan")
    altitude_m = float(altitude_m)
    if altitude_m < -500.0 or altitude_m > 47000.0:
        return float("nan")
    if altitude_m <= 11000.0:
        base = 1.0 - 2.25577e-5 * altitude_m
        if base <= 0.0:
            return float("nan")
        return 101325.0 * (base ** 5.25588)
    p11 = 22632.06
    return p11 * math.exp(-0.000157688 * (altitude_m - 11000.0))


def _specific_humidity(dewpoint_kelvin: float, pressure_hpa: float) -> float:
    dewpoint_celsius = dewpoint_kelvin - 273.15
    vapor_pressure = 6.112 * math.exp(
        17.67 * dewpoint_celsius / max(dewpoint_celsius + 243.5, 1.0)
    )
    return 0.622 * vapor_pressure / max(pressure_hpa - 0.378 * vapor_pressure, 1.0)


def _nearest_level_index(
    pressure_hpa: float,
    levels_hpa: Sequence[float],
    maximum_log_pressure_distance: float | None,
    maximum_pressure_difference_hpa: float | None,
) -> int | None:
    levels = np.asarray(levels_hpa, dtype=np.float64)
    log_distance = np.abs(np.log(levels) - math.log(pressure_hpa))
    nearest = int(np.argmin(log_distance))
    nearest_pressure = float(levels[nearest])
    pressure_difference = abs(nearest_pressure - pressure_hpa)
    passes_log = (
        maximum_log_pressure_distance is not None
        and log_distance[nearest] <= maximum_log_pressure_distance
    )
    passes_hpa = (
        maximum_pressure_difference_hpa is not None
        and pressure_difference <= maximum_pressure_difference_hpa
    )
    if passes_log or passes_hpa:
        return nearest
    return None


def _read_reports(
    paths: Iterable[Path],
    analysis_time: datetime,
    config: ObservationSourceConfig,
    pressure_levels_hpa: Sequence[float],
    maximum_log_pressure_distance: float | None,
    maximum_pressure_difference_hpa: float | None,
) -> list[dict[str, Any]]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    require_received = bool(config.options.get("require_received_time", True))
    selected: dict[str, dict[str, Any]] = {}

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"MADIS ACARS NetCDF does not exist: {path}.")
        # Public MADIS ACARS files can define both 0 and 99999 as fill values
        # for vertAccel. Xarray correctly masks both but otherwise emits this
        # benign warning once for every hourly file.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"variable 'vertAccel' has multiple fill values .* decoding all values to NaN\.",
                category=xr.SerializationWarning,
            )
            dataset = xr.open_dataset(path, decode_times=False, mask_and_scale=True)
        with dataset:
            required = {
                "latitude",
                "longitude",
                "altitude",
                "timeObs",
                "temperature",
                "dewpoint",
                "windDir",
                "windSpeed",
            }
            missing = required - set(dataset.variables)
            if missing:
                raise ValueError(f"MADIS ACARS file {path} is missing {sorted(missing)}.")
            if require_received and not ({"timeReceived", "fileTimeFSL"} & set(dataset.variables)):
                raise ValueError(
                    f"MADIS ACARS file {path} has neither timeReceived nor fileTimeFSL."
                )
            if "recNum" not in dataset.sizes:
                raise ValueError(f"MADIS ACARS file {path} has no recNum dimension.")
            size = int(dataset.sizes["recNum"])

            latitude = _numbers(dataset, "latitude", size)
            longitude = _numbers(dataset, "longitude", size)
            altitude = _numbers(dataset, "altitude", size)
            observed_epoch = _numbers(dataset, "timeObs", size)
            received_epoch = _numbers(dataset, "timeReceived", size)
            file_received_epoch = _numbers(dataset, "fileTimeFSL", size)
            received_epoch = np.where(
                np.isfinite(received_epoch), received_epoch, file_received_epoch
            )
            temperature = _numbers(dataset, "temperature", size)
            dewpoint = _numbers(dataset, "dewpoint", size)
            wind_dir = _numbers(dataset, "windDir", size)
            wind_speed = _numbers(dataset, "windSpeed", size)

            altitude_dd = _strings(dataset, "altitudeDD", size)
            temperature_dd = _strings(dataset, "temperatureDD", size)
            dewpoint_dd = _strings(dataset, "dewpointDD", size)
            wind_dir_dd = _strings(dataset, "windDirDD", size)
            wind_speed_dd = _strings(dataset, "windSpeedDD", size)

            for index in range(size):
                observation_time = _epoch_time(observed_epoch[index])
                if observation_time is None or not start <= observation_time <= end:
                    continue
                received_time = _epoch_time(received_epoch[index])
                if require_received and (received_time is None or received_time > end):
                    continue
                if not (
                    np.isfinite(latitude[index])
                    and np.isfinite(longitude[index])
                    and -90.0 <= latitude[index] <= 90.0
                    and -180.0 <= longitude[index] <= 180.0
                ):
                    continue

                if not _qc_passes(altitude_dd[index]):
                    continue
                pressure_pa = _pressure_from_pressure_altitude_meters(altitude[index])
                pressure_hpa = pressure_pa * 0.01
                if not np.isfinite(pressure_hpa) or pressure_hpa <= 0.0:
                    continue
                level_index = _nearest_level_index(
                    pressure_hpa,
                    pressure_levels_hpa,
                    maximum_log_pressure_distance,
                    maximum_pressure_difference_hpa,
                )
                if level_index is None:
                    continue

                values: dict[str, float] = {}
                qc: dict[str, str] = {}
                if (
                    np.isfinite(temperature[index])
                    and 170.0 <= temperature[index] <= 340.0
                    and _qc_passes(temperature_dd[index])
                ):
                    values["TMP"] = float(temperature[index])
                    qc["TMP"] = temperature_dd[index]

                if (
                    np.isfinite(dewpoint[index])
                    and 150.0 <= dewpoint[index] <= 330.0
                    and _qc_passes(dewpoint_dd[index])
                ):
                    values["SPFH"] = float(_specific_humidity(float(dewpoint[index]), pressure_hpa))
                    qc["SPFH"] = dewpoint_dd[index]

                speed_ok = (
                    np.isfinite(wind_speed[index])
                    and 0.0 <= wind_speed[index] <= 200.0
                    and _qc_passes(wind_speed_dd[index])
                )
                direction_ok = (
                    np.isfinite(wind_dir[index])
                    and 0.0 <= wind_dir[index] <= 360.0
                    and _qc_passes(wind_dir_dd[index])
                )
                if speed_ok and (direction_ok or wind_speed[index] == 0.0):
                    radians = math.radians(wind_dir[index] if direction_ok else 0.0)
                    values["UGRD"] = float(-wind_speed[index] * math.sin(radians))
                    values["VGRD"] = float(-wind_speed[index] * math.cos(radians))
                    qc["UGRD"] = f"speed:{wind_speed_dd[index]},direction:{wind_dir_dd[index]}"
                    qc["VGRD"] = qc["UGRD"]

                if not values:
                    continue

                identity = (
                    f"{observation_time.timestamp():.0f}:"
                    f"{latitude[index]:.4f}:{longitude[index]:.4f}:{pressure_hpa:.1f}"
                )
                record = {
                    "identity": identity,
                    "observation_time": observation_time,
                    "received_time": received_time,
                    "latitude": float(latitude[index]),
                    "longitude": float(longitude[index]),
                    "pressure_hpa": float(pressure_hpa),
                    "level_index": int(level_index),
                    "values": values,
                    "qc": qc,
                }
                previous = selected.get(identity)
                ordering = nearest_time_key(
                    observation_time,
                    analysis,
                    received_time or observation_time,
                )
                if previous is None:
                    selected[identity] = record
                else:
                    previous_ordering = nearest_time_key(
                        previous["observation_time"],
                        analysis,
                        previous["received_time"] or previous["observation_time"],
                    )
                    if ordering < previous_ordering:
                        selected[identity] = record

    return [selected[key] for key in sorted(selected)]


def prepare_madis_acars_observations(
    asset: MadisAcarsAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare QC-passing ACARS reports as normalized pressure-level points."""
    _validate_source(config, "preparation")

    levels = PRESSURE_LEVELS_HPA

    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported MADIS ACARS variables: {variables}.")

    log_tolerance_raw = config.options.get("maximum_log_pressure_distance", 0.06)
    hpa_tolerance_raw = config.options.get("maximum_pressure_difference_hpa", 35.0)
    maximum_log_pressure_distance = (
        None if log_tolerance_raw is None else float(log_tolerance_raw)
    )
    maximum_pressure_difference_hpa = (
        None if hpa_tolerance_raw is None else float(hpa_tolerance_raw)
    )
    if maximum_log_pressure_distance is not None and (
        not np.isfinite(maximum_log_pressure_distance) or maximum_log_pressure_distance <= 0
    ):
        raise ValueError("maximum_log_pressure_distance must be positive when provided.")
    if maximum_pressure_difference_hpa is not None and (
        not np.isfinite(maximum_pressure_difference_hpa) or maximum_pressure_difference_hpa <= 0
    ):
        raise ValueError("maximum_pressure_difference_hpa must be positive when provided.")
    if (
        maximum_log_pressure_distance is None
        and maximum_pressure_difference_hpa is None
    ):
        raise ValueError("Configure at least one pressure-level tolerance for MADIS ACARS.")

    reports = _read_reports(
        asset.paths,
        analysis_time,
        config,
        levels,
        maximum_log_pressure_distance,
        maximum_pressure_difference_hpa,
    )
    if not reports:
        raise MadisAcarsAvailabilityError(
            "No causally available MADIS ACARS reports passed time, QC, and "
            "pressure-level selection."
        )

    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    latitudes = np.asarray([report["latitude"] for report in reports], dtype=np.float64)
    longitudes = np.asarray([report["longitude"] for report in reports], dtype=np.float64)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        latitudes, longitudes, target_latitudes, target_longitudes
    )
    reports = [report for report, keep in zip(reports, on_grid) if keep]
    longitudes = np.asarray(
        [report["longitude"] for report in reports], dtype=np.float64
    )
    coordinates = coordinates[on_grid]
    if not reports:
        raise MadisAcarsAvailabilityError(
            "No selected MADIS ACARS reports are inside the HRRR domain."
        )

    wind_indices = [
        index
        for index, report in enumerate(reports)
        if "UGRD" in report["values"] and "VGRD" in report["values"]
    ]
    if wind_indices:
        u_grid, v_grid = rotate_earth_winds_to_hrrr_grid(
            [reports[index]["values"]["UGRD"] for index in wind_indices],
            [reports[index]["values"]["VGRD"] for index in wind_indices],
            longitudes[wind_indices],
            hrrr_grid_path,
        )
        for output_index, report_index in enumerate(wind_indices):
            reports[report_index]["values"]["UGRD"] = float(u_grid[output_index])
            reports[report_index]["values"]["VGRD"] = float(v_grid[output_index])

    locations: dict[int, list[list[float]]] = {}
    physical_values: dict[int, list[float]] = {}
    observation_times: dict[int, list[str]] = {}

    with xr.open_dataset(normalization_path) as normalization:
        normalized_values: dict[int, np.ndarray] = {}
        for record_index, report in enumerate(reports):
            level_index = int(report["level_index"])
            for variable in variables:
                value = report["values"].get(variable)
                if value is None:
                    continue
                channel = pressure_channel(variable, levels[level_index])
                locations.setdefault(channel, []).append(
                    [
                        float(coordinates[record_index, 0]),
                        float(coordinates[record_index, 1]),
                        float(level_index),
                    ]
                )
                physical_values.setdefault(channel, []).append(float(value))
                observation_times.setdefault(channel, []).append(
                    format_utc(report["observation_time"])
                )

        for channel, values_list in physical_values.items():
            variable, level_index = pressure_channel_components(channel)
            mean, standard_deviation = pressure_normalization_stats(
                normalization, variable, level_index
            )
            values = np.asarray(values_list, dtype=np.float32)
            normalized_values[channel] = normalized_point_arrays(
                values,
                mean,
                standard_deviation,
            )

    if not physical_values:
        raise MadisAcarsAvailabilityError(
            "No QC-passing MADIS ACARS values mapped to model levels."
        )

    point_locations = {
        channel: np.asarray(channel_locations, dtype=np.float32)
        for channel, channel_locations in locations.items()
    }
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=as_utc(analysis_time),
        observation_time=max(report["observation_time"] for report in reports),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "dataset": "ACARS aircraft",
            "archive_dataset_path": str(
                config.options.get("dataset_path", _DEFAULT_DATASET_PATH)
            ),
            "raw_files": [str(path) for path in asset.paths],
            "request_urls": list(asset.request_urls),
            "retrieved_at": format_utc(asset.retrieved_at),
            "pressure_levels_hpa": list(PRESSURE_LEVELS_HPA),
            "variables": list(variables),
            "wind_reference_frame": "hrrr_grid_relative",
            "observation_times": {str(key): value for key, value in observation_times.items()},
            "madis_qc_rejected_descriptors": sorted(_REJECTED_QC),
            "vertical_mapping": "nearest_model_level_with_log_or_hpa_tolerance",
            "maximum_log_pressure_distance": maximum_log_pressure_distance,
            "maximum_pressure_difference_hpa": maximum_pressure_difference_hpa,
            "require_received_time": bool(config.options.get("require_received_time", True)),
            "received_time_selection": "timeReceived_fallback_to_fileTimeFSL",
            "time_selection": "nearest_to_analysis_record_per_time_location_pressure",
            "provenance_privacy": "tail_number_and_flight_identifiers_are_not_exposed",
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(
        metadata=metadata,
        locations=point_locations,
        values=normalized_values,
        variances=None,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(output_path)
    return observations