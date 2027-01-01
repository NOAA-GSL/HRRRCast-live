"""MADIS integrated mesonet hourly archive retrieval and point preparation.

The public MADIS archive stores one gzip-compressed NetCDF file per hour under
``LDAD/mesonet/netCDF``.  This module caches the uncompressed NetCDF
atomically, selects causally available surface reports, applies MADIS summary
QC descriptors, and maps only directly compatible surface quantities to model
channels.  In particular, ``totalColumnPWV`` is retained as GPS-Met provenance
and is never interpreted as pressure-level specific humidity.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
import warnings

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
from ..schema import (
    ObservationKind,
    ObservationMetadata,
    PointObservationSet,
    as_utc,
    format_utc,
)
from ._madis_archive import (
    download_hourly_archive,
    explicit_archive_file,
    find_local_hourly_archive,
)
from ._normalization import surface_normalization_stats
from ._point_common import nearest_time_key
from ._surface_pressure import adjust_station_pressure_to_model_surface


LOGGER = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "https://madis-data.ncep.noaa.gov"
_DEFAULT_ARCHIVE_ROOT = "/madisPublic1/data/archive"
_DEFAULT_DATASET_PATH = "LDAD/mesonet/netCDF"
_DEFAULT_PROVIDER = "NOAA MADIS public integrated mesonet archive"
_DEFAULT_VISIBILITY_CENSORED_VALUES_METERS = (
    1931.0,
    2000.0,
    16093.44,
    20000.0,
    100000.0,
)
_DEFAULT_VISIBILITY_CENSORED_VALUE_TOLERANCE_METERS = 10.0
_SUPPORTED_VARIABLES = frozenset(
    {"PRES", "T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "HGTCC", "VIS"}
)
_REJECTED_QC = frozenset({"X", "Q", "B", "k"})
_SOURCE_FIELDS = {
    "PRES": ("stationPressure", "stationPressureDD"),
    "T2M": ("temperature", "temperatureDD"),
    "D2M": ("dewpoint", "dewpointDD"),
    "MSLMA": ("seaLevelPressure", "seaLevelPressureDD"),
    "VIS": ("visibility", "visibilityDD"),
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
_GEOPOTENTIAL_EARTH_RADIUS_M = 6_356_766.0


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
    result = download_hourly_archive(
        analysis_time,
        output_directory,
        config,
        file_prefix="madis_mesonet",
        label="MADIS mesonet data",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
        default_user_agent="HRRRCast/1.0 (MADIS integrated mesonet ingestion)",
        request_error=MadisMesonetRequestError,
        availability_error=MadisMesonetAvailabilityError,
        http_get=http_get,
        now=now,
        logger=LOGGER,
    )
    return MadisMesonetAsset(result.paths, result.request_urls, result.retrieved_at)


def find_local_madis_mesonet(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisMesonetAsset:
    """Find non-empty cached hourly files intersecting the configured window."""
    _validate_source(config, "discovery")
    result = find_local_hourly_archive(
        directory,
        analysis_time,
        config,
        file_prefix="madis_mesonet",
        label="MADIS mesonet",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
    )
    return MadisMesonetAsset(result.paths, result.request_urls, result.retrieved_at)


def madis_mesonet_asset_from_path(path: str | Path) -> MadisMesonetAsset:
    """Construct an asset from one explicit MADIS mesonet NetCDF file."""
    result = explicit_archive_file(path, label="MADIS mesonet NetCDF")
    return MadisMesonetAsset(result.paths, result.request_urls, result.retrieved_at)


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


def _cloud_ceiling_height_gpm(
    sky_cover: np.ndarray,
    layer_base_agl_m: np.ndarray,
    number_of_layers: float,
    station_elevation_m: float,
) -> float | None:
    """Return the lowest BKN/OVC/VV layer as geopotential metres MSL."""
    if not np.isfinite(station_elevation_m) or not -500.0 <= station_elevation_m <= 10000.0:
        return None
    covers = np.asarray(sky_cover).astype(str)
    bases = np.asarray(layer_base_agl_m, dtype=np.float64)
    if covers.ndim != 1 or bases.shape != covers.shape:
        raise ValueError("MADIS mesonet sky-cover codes and layer bases must align.")
    layer_count = covers.size
    if np.isfinite(number_of_layers):
        layer_count = min(layer_count, max(0, int(number_of_layers)))
    ceiling_heights = [
        float(station_elevation_m + bases[index])
        for index in range(layer_count)
        if covers[index].strip().upper() in {"BKN", "OVC", "VV"}
        and np.isfinite(bases[index])
        and 0.0 <= bases[index] <= 20000.0
        and 0.0 <= station_elevation_m + bases[index] <= 20000.0
    ]
    if not ceiling_heights:
        return None
    geometric_height = min(ceiling_heights)
    return float(
        _GEOPOTENTIAL_EARTH_RADIUS_M
        * geometric_height
        / (_GEOPOTENTIAL_EARTH_RADIUS_M + geometric_height)
    )


def _configured_visibility_censoring(
    config: ObservationSourceConfig,
) -> tuple[tuple[float, ...], float]:
    raw_values = config.options.get(
        "visibility_censored_values_meters",
        _DEFAULT_VISIBILITY_CENSORED_VALUES_METERS,
    )
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        raise ValueError(
            "MADIS mesonet visibility_censored_values_meters must be a sequence."
        )
    censored_values = tuple(float(value) for value in raw_values)
    if any(not np.isfinite(value) or value < 0.0 for value in censored_values):
        raise ValueError(
            "MADIS mesonet visibility censored values must be finite and "
            "non-negative."
        )
    tolerance = float(
        config.options.get(
            "visibility_censored_value_tolerance_meters",
            _DEFAULT_VISIBILITY_CENSORED_VALUE_TOLERANCE_METERS,
        )
    )
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            "MADIS mesonet visibility_censored_value_tolerance_meters must be "
            "finite and non-negative."
        )
    return censored_values, tolerance


def _visibility_is_censored(
    visibility: float,
    censored_values: Sequence[float],
    tolerance: float,
) -> bool:
    return any(
        abs(visibility - censored_value) <= tolerance
        for censored_value in censored_values
    )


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
    visibility_censored_values, visibility_censored_tolerance = (
        _configured_visibility_censoring(config)
    )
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
                number_of_sky_layers = _numbers(dataset, "numSkyCoverObs", size)
                maximum_sky_layers = int(dataset.sizes.get("maxSkyCover", 0))
                if "skyCvr" in dataset and "skyCovLayerBase" in dataset:
                    sky_cover = np.asarray(dataset["skyCvr"].values)
                    if sky_cover.dtype.kind == "S":
                        sky_cover = np.char.decode(sky_cover, "ascii", errors="ignore")
                    sky_cover = np.char.strip(sky_cover.astype(str))
                    sky_layer_bases = np.asarray(
                        dataset["skyCovLayerBase"].values, dtype=np.float64
                    )
                    expected_sky_shape = (size, maximum_sky_layers)
                    if sky_cover.shape != expected_sky_shape or sky_layer_bases.shape != expected_sky_shape:
                        raise ValueError(
                            "MADIS mesonet skyCvr and skyCovLayerBase dimensions are invalid."
                        )
                else:
                    sky_cover = np.full((size, 0), "", dtype=str)
                    sky_layer_bases = np.empty((size, 0), dtype=np.float64)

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
                    station_pressure = source_values["PRES"][index]
                    if (
                        np.isfinite(station_pressure)
                        and 45000.0 <= station_pressure <= 110000.0
                        and _qc_passes(source_qc["PRES"][index])
                    ):
                        values["PRES"] = float(station_pressure)
                        qc["PRES"] = source_qc["PRES"][index]
                    ceiling_height = _cloud_ceiling_height_gpm(
                        sky_cover[index],
                        sky_layer_bases[index],
                        number_of_sky_layers[index],
                        elevation[index],
                    )
                    if ceiling_height is not None:
                        values["HGTCC"] = ceiling_height
                        qc["HGTCC"] = "not_provided"

                    provider = providers[index].replace("\x00", "").strip()
                    visibility = source_values["VIS"][index]
                    if (
                        np.isfinite(visibility)
                        and visibility >= 0.0
                        and not _visibility_is_censored(
                            visibility,
                            visibility_censored_values,
                            visibility_censored_tolerance,
                        )
                        and _qc_passes(source_qc["VIS"][index])
                    ):
                        values["VIS"] = float(visibility)
                        qc["VIS"] = source_qc["VIS"][index]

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
                        provider, provider_ids[index], station_ids[index], index
                    )
                    record = {
                        "identity": identity,
                        "provider": provider,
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

    provenance = {
        "licenses": sorted(licenses),
        "gps_met_total_column_pwv": pwv_metadata,
    }
    return [selected[key] for key in sorted(selected)], provenance


def _configured_variables(
    config: ObservationSourceConfig,
) -> tuple[tuple[str, ...], dict[str, int]]:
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

    channel_indices = surface_channel_indices(variables)
    return variables, channel_indices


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
    variables, channel_indices = _configured_variables(config)
    visibility_censored_values, visibility_censored_tolerance = (
        _configured_visibility_censoring(config)
    )
    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level) or surface_level < 0.0:
        raise ValueError("MADIS mesonet surface_level must be finite and non-negative.")
    maximum_elevation_difference = float(
        config.options.get("maximum_station_model_elevation_difference_m", 1500.0)
    )
    if not np.isfinite(maximum_elevation_difference) or maximum_elevation_difference <= 0.0:
        raise ValueError(
            "MADIS mesonet maximum_station_model_elevation_difference_m must be positive."
        )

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
    longitudes = np.asarray(
        [report["longitude"] for report in reports], dtype=np.float64
    )
    coordinates = coordinates[on_grid]
    if not reports:
        raise ValueError("No selected MADIS mesonet stations are inside the HRRR domain.")

    if "PRES" in variables:
        model_orography = load_hrrr_orography(hrrr_grid_path)
        if model_orography.shape != target_latitudes.shape:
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
                report["qc"].pop("PRES", None)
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
                report["qc"].pop("PRES", None)
                continue
            report["station_pressure_pa"] = station_pressure
            report["model_surface_pressure_pa"] = adjusted_pressure
            report["model_elevation_m"] = float(model_elevations[index])
            report["values"]["PRES"] = adjusted_pressure

    wind_indices = [
        index
        for index, report in enumerate(reports)
        if "UGRD10M" in report["values"] and "VGRD10M" in report["values"]
    ]
    if wind_indices:
        u_grid, v_grid = rotate_earth_winds_to_hrrr_grid(
            [reports[index]["values"]["UGRD10M"] for index in wind_indices],
            [reports[index]["values"]["VGRD10M"] for index in wind_indices],
            longitudes[wind_indices],
            hrrr_grid_path,
        )
        for output_index, report_index in enumerate(wind_indices):
            reports[report_index]["values"]["UGRD10M"] = float(u_grid[output_index])
            reports[report_index]["values"]["VGRD10M"] = float(v_grid[output_index])

    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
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
            mean, standard_deviation = surface_normalization_stats(
                normalization, variable
            )
            physical = np.asarray(
                [reports[index]["values"][variable] for index in indices],
                dtype=np.float32,
            )
            model_space = (
                log_transform_array(physical).astype(np.float32)
                if variable in {"VIS", "HGTCC"}
                else physical
            )
            locations[channel] = np.column_stack(
                (
                    coordinates[indices, 0],
                    coordinates[indices, 1],
                    np.full(len(indices), surface_level, dtype=np.float32),
                )
            ).astype(np.float32)
            values[channel] = ((model_space - mean) / standard_deviation)[
                None, :
            ].astype(np.float32)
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
                    **(
                        {
                            "station_elevation_m": reports[index]["elevation_m"],
                            "model_elevation_m": reports[index]["model_elevation_m"],
                            "station_pressure_pa": reports[index]["station_pressure_pa"],
                            "model_surface_pressure_pa": reports[index]["model_surface_pressure_pa"],
                        }
                        if variable == "PRES"
                        else {}
                    ),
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
            "wind_reference_frame": "hrrr_grid_relative",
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
            "transforms": {
                variable: "log1p"
                for variable in variables
                if variable in {"VIS", "HGTCC"}
            },
            "cloud_ceiling_processing": (
                {
                    "source_cover_variable": "skyCvr",
                    "source_base_variable": "skyCovLayerBase",
                    "ceiling_cover_codes": ["BKN", "OVC", "VV"],
                    "source_base_reference": "metres_AGL",
                    "model_height_reference": "geopotential_metres_MSL",
                    "conversion": "lowest_ceiling_layer_base_plus_station_elevation_then_geopotential_height",
                    "summary_qc": "not_provided_by_MADIS_mesonet",
                }
                if "HGTCC" in variables
                else None
            ),
            "surface_pressure_adjustment": (
                {
                    "method": "hypsometric_constant_station_virtual_temperature",
                    "station_elevation_source": "MADIS elevation",
                    "model_elevation_source": "bilinearly_sampled_HRRR_OROG",
                    "maximum_station_model_elevation_difference_m": maximum_elevation_difference,
                }
                if "PRES" in variables
                else None
            ),
            "visibility_processing": (
                "MADIS visibility in metres excluding configured censored "
                "values within an absolute tolerance, then log1p"
            ),
            "visibility_censored_values_meters": list(
                visibility_censored_values
            ),
            "visibility_censored_value_tolerance_meters": (
                visibility_censored_tolerance
            ),
            "gps_met": gps_met,
            "normalization_file": str(normalization_path),
            "time_selection": "nearest_to_analysis_per_provider_station_received_before_window_end",
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances=None)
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
