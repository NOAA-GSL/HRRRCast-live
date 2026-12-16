"""MADIS radiosonde retrieval and pressure-level point preparation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import xarray as xr

from ..channels import (
    PRESSURE_LEVELS_HPA,
    pressure_channel,
    pressure_channel_components,
)
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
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
_DEFAULT_DATASET_PATH = "point/raob/netcdf"
_SUPPORTED_VARIABLES = frozenset({"UGRD", "VGRD", "TMP", "HGT", "SPFH"})
_REJECTED_QC = frozenset({"X", "Q", "B"})


class MadisRadiosondeAvailabilityError(RuntimeError):
    """No MADIS radiosonde file exists in the configured time window."""


class MadisRadiosondeRequestError(RuntimeError):
    """A permanent MADIS radiosonde request failure."""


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

    result = download_hourly_archive(
        analysis_time,
        output_directory,
        config,
        file_prefix="madis_raob",
        label="MADIS radiosonde",
        default_endpoint=_DEFAULT_ENDPOINT,
        default_archive_root=_DEFAULT_ARCHIVE_ROOT,
        default_dataset_path=_DEFAULT_DATASET_PATH,
        default_user_agent="HRRRCast/1.0 (MADIS radiosonde ingestion)",
        request_error=MadisRadiosondeRequestError,
        availability_error=MadisRadiosondeAvailabilityError,
        http_get=http_get,
        now=now,
        cached_retrieved_at="now",
        logger=LOGGER,
    )
    return MadisRadiosondeAsset(result.paths, result.request_urls, result.retrieved_at)


def find_local_madis_radiosondes(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MadisRadiosondeAsset:
    """Find cached MADIS radiosonde files intersecting the window."""
    try:
        result = find_local_hourly_archive(
            directory,
            analysis_time,
            config,
            file_prefix="madis_raob",
            label="MADIS radiosonde",
            default_endpoint=_DEFAULT_ENDPOINT,
            default_archive_root=_DEFAULT_ARCHIVE_ROOT,
            default_dataset_path=_DEFAULT_DATASET_PATH,
        )
    except FileNotFoundError as exc:
        raise MadisRadiosondeAvailabilityError(str(exc)) from exc
    return MadisRadiosondeAsset(result.paths, result.request_urls, result.retrieved_at)


def madis_radiosonde_asset_from_path(path: str | Path) -> MadisRadiosondeAsset:
    """Construct an asset from one explicit MADIS NetCDF file."""
    result = explicit_archive_file(path, label="MADIS radiosonde NetCDF")
    return MadisRadiosondeAsset(result.paths, result.request_urls, result.retrieved_at)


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
                if previous is None or nearest_time_key(
                    observation_time,
                    analysis,
                ) < nearest_time_key(previous["time"], analysis):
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
    levels = PRESSURE_LEVELS_HPA
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported MADIS radiosonde variables: {variables}.")
    error_stddevs = resolve_error_stddevs(
        config.options, variables, label="MADIS radiosonde", default=1.0
    )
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
                    channel = pressure_channel(variable, level)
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
            variable, level_index = pressure_channel_components(channel)
            mean, standard_deviation = pressure_normalization_stats(
                normalization, variable, level_index
            )
            values = np.asarray(values_list, dtype=np.float32)
            normalized_values[channel], normalized_variances[channel] = (
                normalized_point_arrays(
                    values,
                    mean,
                    standard_deviation,
                    error_stddevs[variable],
                )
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
            "pressure_levels_hpa": list(PRESSURE_LEVELS_HPA),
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
