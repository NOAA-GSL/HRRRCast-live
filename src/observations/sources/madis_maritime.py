"""MADIS public maritime reports for broader buoy and ship coverage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
from typing import Callable

import numpy as np
import xarray as xr

from transform import log_transform_array

from ..channels import surface_channel_indices
from ..config import ObservationSourceConfig
from ..grids import (
    lat_lon_to_hrrr_fractional_coordinates,
    load_hrrr_grid,
    load_hrrr_orography,
    rotate_earth_winds_to_hrrr_grid,
    sample_grid_bilinear,
)
from ..schema import ObservationKind, ObservationMetadata, PointObservationSet, as_utc, format_utc
from ._madis_archive import (
    HttpGet,
    download_hourly_archive,
    explicit_archive_file,
    find_local_hourly_archive,
)
from ._normalization import surface_normalization_stats
from ._point_common import (
    nearest_time_key,
    normalized_point_arrays,
    save_point_observations,
)
from ._surface_pressure import adjust_station_pressure_to_model_surface

LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "point/maritime/netcdf"
_DEFAULT_PROVIDER = "NOAA MADIS public maritime archive"
_SUPPORTED_VARIABLES = frozenset(
    {"PRES", "T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "TCDC", "VIS"}
)
_REJECTED_QC = frozenset({"X", "Q", "B", "k"})
_SOURCE_FIELDS = {
    "PRES": ("stationPress", "stationPressDD"),
    "T2M": ("temperature", "temperatureDD"),
    "D2M": ("dewpoint", "dewpointDD"),
    "MSLMA": ("seaLevelPress", "seaLevelPressDD"),
    "TCDC": ("totalCloudCover", "totalCloudCoverDD"),
    "VIS": ("visibility", "visibilityDD"),
}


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


def download_madis_maritime(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: HttpGet | None = None,
    now: Callable[[], datetime] | None = None,
) -> MadisMaritimeAsset:
    _validate_source(config, "retrieval")
    result = download_hourly_archive(
        analysis_time,
        output_directory,
        config,
        file_prefix="madis_maritime",
        label="MADIS maritime",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
        default_user_agent="HRRRCast/1.0 (MADIS maritime ingestion)",
        request_error=MadisMaritimeRequestError,
        availability_error=MadisMaritimeAvailabilityError,
        http_get=http_get,
        now=now,
        cached_retrieved_at="now",
        logger=LOGGER,
    )
    return MadisMaritimeAsset(
        result.paths, result.request_urls, result.retrieved_at
    )


def find_local_madis_maritime(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisMaritimeAsset:
    _validate_source(config, "local discovery")
    result = find_local_hourly_archive(
        directory,
        analysis_time,
        config,
        file_prefix="madis_maritime",
        label="MADIS maritime",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
    )
    return MadisMaritimeAsset(
        result.paths, result.request_urls, result.retrieved_at
    )


def madis_maritime_asset_from_path(path: str | Path) -> MadisMaritimeAsset:
    result = explicit_archive_file(path, label="MADIS maritime")
    return MadisMaritimeAsset(
        result.paths, result.request_urls, result.retrieved_at
    )


def _text(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "S":
        values = np.char.decode(values, "ascii", errors="ignore")
    return values.astype(str)


def prepare_madis_maritime_observations(
    asset: MadisMaritimeAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare receipt-time-causal moving and fixed maritime surface reports."""
    _validate_source(config, "preparation")
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported MADIS maritime variables: {variables}.")
    channels = surface_channel_indices(variables)
    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level):
        raise ValueError("MADIS maritime surface_level must be finite.")
    maximum_elevation_difference = float(
        config.options.get("maximum_station_model_elevation_difference_m", 1500.0)
    )
    if not np.isfinite(maximum_elevation_difference) or maximum_elevation_difference <= 0.0:
        raise ValueError(
            "MADIS maritime maximum_station_model_elevation_difference_m must be positive."
        )

    analysis = as_utc(analysis_time)
    start = analysis - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    end = analysis + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    selected: dict[tuple[str, int], dict[str, object]] = {}
    for path in asset.paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
            required = {
                "stationName",
                "latitude",
                "longitude",
                "timeObs",
                "timeReceived",
                "windSpeed",
                "windDir",
            }
            missing = sorted(required - set(dataset.variables))
            if missing:
                raise KeyError(
                    f"MADIS maritime file {path} is missing variables: {missing}."
                )
            names = _text(np.asarray(dataset.stationName.values))
            times = np.asarray(dataset.timeObs.values, dtype=float)
            received = np.asarray(dataset.timeReceived.values, dtype=float)
            latitudes = np.asarray(dataset.latitude.values, dtype=float)
            longitudes = np.asarray(dataset.longitude.values, dtype=float)
            elevations = (
                np.asarray(dataset.elevation.values, dtype=float)
                if "elevation" in dataset
                else np.full(times.shape, np.nan)
            )
            platform = (
                np.asarray(dataset.dataPlatformType.values)
                if "dataPlatformType" in dataset
                else np.full(times.shape, -1)
            )
            speed = np.asarray(dataset.windSpeed.values, dtype=float)
            direction = np.asarray(dataset.windDir.values, dtype=float)
            speed_qc = (
                _text(np.asarray(dataset.windSpeedDD.values))
                if "windSpeedDD" in dataset
                else np.full(times.shape, "")
            )
            direction_qc = (
                _text(np.asarray(dataset.windDirDD.values))
                if "windDirDD" in dataset
                else np.full(times.shape, "")
            )
            source_arrays = {
                variable: (
                    np.asarray(dataset[field].values, dtype=float),
                    _text(np.asarray(dataset[qc].values))
                    if qc in dataset
                    else np.full(times.shape, ""),
                )
                for variable, (field, qc) in _SOURCE_FIELDS.items()
                if field in dataset
            }
            for index, timestamp in enumerate(times):
                if not np.isfinite(timestamp) or not np.isfinite(received[index]):
                    continue
                observed = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
                receipt = datetime.fromtimestamp(float(received[index]), tz=timezone.utc)
                if not start <= observed <= end or receipt > end:
                    continue
                if not np.isfinite(latitudes[index]) or not np.isfinite(
                    longitudes[index]
                ):
                    continue
                report_values: dict[str, float] = {}
                for variable, (array, qc) in source_arrays.items():
                    value = float(array[index])
                    if not np.isfinite(value) or str(qc[index]) in _REJECTED_QC:
                        continue
                    if variable in {"T2M", "D2M"} and 150 <= value <= 340:
                        report_values[variable] = value
                    elif variable == "MSLMA" and 80000 <= value <= 110000:
                        report_values[variable] = value
                    elif variable == "PRES" and 80000 <= value <= 110000:
                        report_values[variable] = value
                    elif variable == "TCDC" and 0.0 <= value <= 10.0:
                        report_values[variable] = value * 10.0
                    elif variable == "VIS" and value >= 0.0:
                        report_values[variable] = value
                wind_is_valid = (
                    np.isfinite(speed[index])
                    and 0 <= speed[index] <= 100
                    and str(speed_qc[index]) not in _REJECTED_QC
                    and np.isfinite(direction[index])
                    and 0 <= direction[index] <= 360
                    and str(direction_qc[index]) not in _REJECTED_QC
                )
                if wind_is_valid:
                    radians = math.radians(direction[index])
                    report_values["UGRD10M"] = -speed[index] * math.sin(radians)
                    report_values["VGRD10M"] = -speed[index] * math.cos(radians)
                if not report_values:
                    continue
                station = str(names[index]).strip()
                report: dict[str, object] = {
                    "station": station,
                    "time": observed,
                    "received": receipt,
                    "latitude": float(latitudes[index]),
                    "longitude": float(longitudes[index]),
                    "elevation_m": (
                        float(elevations[index])
                        if np.isfinite(elevations[index])
                        else None
                    ),
                    "platform": int(platform[index]),
                    "values": report_values,
                }
                key = station or (
                    f"anonymous:{int(platform[index])}:"
                    f"{float(latitudes[index]):.4f}:{float(longitudes[index]):.4f}"
                )
                existing = selected.get(key)
                if existing is None or nearest_time_key(
                    observed,
                    analysis,
                    receipt,
                ) < nearest_time_key(
                    existing["time"],
                    analysis,
                    existing["received"],
                ):
                    selected[key] = report
    reports = list(selected.values())
    if not reports:
        raise ValueError(
            "No causally available MADIS maritime reports are in the window."
        )
    grid_latitudes, grid_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        np.asarray([report["latitude"] for report in reports]),
        np.asarray([report["longitude"] for report in reports]),
        grid_latitudes,
        grid_longitudes,
    )
    reports = [report for report, keep in zip(reports, on_grid) if keep]
    coordinates = coordinates[on_grid]
    if not reports:
        raise ValueError("No MADIS maritime reports are inside the HRRR domain.")

    if "PRES" in variables:
        model_orography = load_hrrr_orography(hrrr_grid_path)
        if model_orography.shape != grid_latitudes.shape:
            raise ValueError(
                "HRRR orography and latitude/longitude grids must have matching shapes."
            )
        model_elevations = sample_grid_bilinear(model_orography, coordinates)
        for index, report in enumerate(reports):
            if "PRES" not in report["values"]:
                continue
            station_elevation = report["elevation_m"]
            temperature = report["values"].get("T2M")
            if (
                station_elevation is None
                or temperature is None
                or not -500.0 <= station_elevation <= 10000.0
                or abs(model_elevations[index] - station_elevation)
                > maximum_elevation_difference
            ):
                del report["values"]["PRES"]
                continue
            station_pressure = float(report["values"]["PRES"])
            adjusted_pressure = adjust_station_pressure_to_model_surface(
                station_pressure,
                station_elevation,
                float(model_elevations[index]),
                float(temperature),
                report["values"].get("D2M"),
            )
            if not np.isfinite(adjusted_pressure) or not 45000.0 <= adjusted_pressure <= 110000.0:
                del report["values"]["PRES"]
                continue
            report["station_pressure_pa"] = station_pressure
            report["model_surface_pressure_pa"] = adjusted_pressure
            report["model_elevation_m"] = float(model_elevations[index])
            report["values"]["PRES"] = adjusted_pressure

    wind_reports = [
        report
        for report in reports
        if "UGRD10M" in report["values"] and "VGRD10M" in report["values"]
    ]
    if wind_reports:
        u_grid, v_grid = rotate_earth_winds_to_hrrr_grid(
            [report["values"]["UGRD10M"] for report in wind_reports],
            [report["values"]["VGRD10M"] for report in wind_reports],
            [report["longitude"] for report in wind_reports],
            hrrr_grid_path,
        )
        for index, report in enumerate(wind_reports):
            report["values"]["UGRD10M"] = float(u_grid[index])
            report["values"]["VGRD10M"] = float(v_grid[index])

    locations: dict[int, list[list[float]]] = {}
    physical: dict[int, list[float]] = {}
    times_by_channel: dict[int, list[str]] = {}
    for index, report in enumerate(reports):
        report_values = report["values"]
        for variable in variables:
            if variable not in report_values:
                continue
            channel = int(channels[variable])
            locations.setdefault(channel, []).append(
                [
                    float(coordinates[index, 0]),
                    float(coordinates[index, 1]),
                    surface_level,
                ]
            )
            physical.setdefault(channel, []).append(float(report_values[variable]))
            times_by_channel.setdefault(channel, []).append(
                format_utc(report["time"])
            )

    values: dict[int, np.ndarray] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            channel = int(channels[variable])
            if channel not in physical:
                continue
            mean, standard_deviation = surface_normalization_stats(
                normalization, variable
            )
            physical_values = np.asarray(physical[channel], dtype=np.float32)
            model_values = (
                log_transform_array(physical_values).astype(np.float32)
                if variable == "VIS"
                else physical_values
            )
            values[channel] = normalized_point_arrays(
                model_values,
                mean,
                standard_deviation,
            )

    metadata = ObservationMetadata(
        config.source_id,
        analysis,
        max(report["time"] for report in reports),
        str(config.options.get("grid_id", "hrrr-conus")),
        True,
        {
            "provider": asset.provider,
            "dataset": "MADIS maritime",
            "raw_files": [str(path) for path in asset.paths],
            "request_urls": list(asset.request_urls),
            "retrieved_at": format_utc(asset.retrieved_at),
            "variables": list(variables),
            "wind_reference_frame": "hrrr_grid_relative",
            "stations": [report["station"] for report in reports],
            "platform_types": [report["platform"] for report in reports],
            "observation_times": {
                str(key): value for key, value in times_by_channel.items()
            },
            "time_policy": (
                "nearest_to_analysis_per_station_in_window_and_received_no_later_than_window_end"
            ),
            "madis_qc_rejected_descriptors": sorted(_REJECTED_QC),
            "transforms": {"VIS": "log1p"} if "VIS" in variables else {},
            "cloud_cover_processing": (
                {
                    "source_variable": "totalCloudCover",
                    "source_units": "tenths",
                    "model_units": "percent",
                    "conversion": "multiply_by_10",
                    "summary_qc": "not_provided_by_MADIS_maritime",
                }
                if "TCDC" in variables
                else None
            ),
            "surface_pressure_adjustment": (
                {
                    "method": "hypsometric_constant_station_virtual_temperature",
                    "station_elevation_source": "MADIS elevation",
                    "model_elevation_source": "bilinearly_sampled_HRRR_OROG",
                    "maximum_station_model_elevation_difference_m": maximum_elevation_difference,
                    "records": [
                        {
                            "station": report["station"],
                            "station_elevation_m": report["elevation_m"],
                            "model_elevation_m": report["model_elevation_m"],
                            "station_pressure_pa": report["station_pressure_pa"],
                            "model_surface_pressure_pa": report["model_surface_pressure_pa"],
                        }
                        for report in reports
                        if "model_surface_pressure_pa" in report
                    ],
                }
                if "PRES" in variables
                else None
            ),
            "visibility_processing": (
                "MADIS maritime visibility in metres with non-negative values "
                "passing summary QC, then log1p"
            ),
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(
        metadata,
        {
            key: np.asarray(value, dtype=np.float32)
            for key, value in locations.items()
        },
        values,
        variances=None,
    )
    save_point_observations(observations, output_path)
    return observations
