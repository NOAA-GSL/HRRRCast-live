"""GOES-R ABI Derived Motion Winds retrieval and point preparation.

The NOAA GOES public S3 buckets publish one ``ABI-L2-DMWF`` NetCDF file per
spectral band and full-disk scan.  This module selects one causal scan, downloads
its configured bands, retains only DQF=0 wind vectors, maps their retrieved
pressures to model levels, and writes normalized U/V point observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Protocol, Sequence

import numpy as np
import xarray as xr

from ..channels import PRESSURE_LEVELS_HPA, pressure_channel
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import (
    ObservationKind,
    ObservationMetadata,
    PointObservationSet,
    as_utc,
    format_utc,
)
from ._availability import availability_cutoff, publication_time
from ._normalization import pressure_normalization_stats
from .goes import operational_satellite, satellite_from_path, scan_start_from_path


LOGGER = logging.getLogger(__name__)
_DEFAULT_PRODUCT = "ABI-L2-DMWF"
_DEFAULT_PROVIDER = "NOAA GOES-R public AWS archive"
_BAND_PATTERN = re.compile(r"-M\d+C(?P<band>\d{2})_")
_SUPPORTED_VARIABLES = ("UGRD", "VGRD")
_J2000_EPOCH = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


class ObjectStore(Protocol):
    """Minimal anonymous object-store interface used by retrieval and tests."""

    def ls(self, path: str) -> Sequence[str]: ...

    def open(self, path: str, mode: str): ...

    def info(self, path: str) -> dict[str, Any]: ...


class GoesWindsAvailabilityError(RuntimeError):
    """No complete configured GOES DMW scan exists in the source window."""


@dataclass(frozen=True)
class GoesWindsAsset:
    """Downloaded GOES DMW band files belonging to one scan."""

    paths: tuple[Path, ...]
    object_keys: tuple[str, ...]
    scan_time: datetime
    satellite: int
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if not self.paths:
            raise ValueError("A GOES winds asset must contain at least one path.")
        if len(self.paths) != len(self.object_keys):
            raise ValueError("GOES winds paths and object keys must have equal length.")

    @property
    def path(self) -> Path:
        """Return the first path for generic asset logging."""
        return self.paths[0]


def band_from_path(path: str | Path) -> int:
    """Parse the ABI band number from a DMW object name."""
    match = _BAND_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse GOES DMW band from {path}.")
    return int(match.group("band"))


def _as_utc_naive(value: datetime) -> datetime:
    value = as_utc(value)
    return value.replace(tzinfo=None)


def _hours_covering(start: datetime, end: datetime) -> tuple[datetime, ...]:
    cursor = start.replace(minute=0, second=0, microsecond=0)
    final = end.replace(minute=0, second=0, microsecond=0)
    hours: list[datetime] = []
    while cursor <= final:
        hours.append(cursor)
        cursor += timedelta(hours=1)
    return tuple(hours)


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "goes_winds":
        raise ValueError(f"GOES winds {operation} requires source_type='goes_winds'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("GOES winds must use the point representation.")


def _configured_bands(config: ObservationSourceConfig) -> tuple[int, ...]:
    bands = tuple(int(value) for value in config.options.get("bands", ()))
    if not bands or len(set(bands)) != len(bands) or any(not 1 <= band <= 16 for band in bands):
        raise ValueError("GOES winds bands must be unique ABI band numbers from 1 through 16.")
    return bands


def find_nearest_wind_files(
    filesystem: ObjectStore,
    analysis_time: datetime,
    *,
    product: str,
    satellite: int,
    bands: Sequence[int],
    before_minutes: int,
    after_minutes: int,
    allow_partial_bands: bool = False,
    publication_cutoff: datetime | None = None,
    require_publication_time: bool = False,
) -> tuple[tuple[str, ...], datetime]:
    """Select the closest scan containing configured DMW band files."""
    analysis = _as_utc_naive(analysis_time)
    start = analysis - timedelta(minutes=before_minutes)
    end = analysis + timedelta(minutes=after_minutes)
    requested = tuple(int(value) for value in bands)
    candidates: dict[datetime, dict[int, str]] = {}
    bucket = f"noaa-goes{satellite}"
    for hour in _hours_covering(start, end):
        prefix = f"{bucket}/{product}/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/"
        try:
            paths = filesystem.ls(prefix)
        except (FileNotFoundError, OSError):
            continue
        for raw_path in paths:
            path = str(raw_path)
            if not path.endswith(".nc"):
                continue
            try:
                scan_time = scan_start_from_path(path)
                band = band_from_path(path)
            except ValueError:
                continue
            if not (start <= scan_time <= end and band in requested):
                continue
            published = None
            if publication_cutoff is not None or require_publication_time:
                try:
                    info = filesystem.info(path)
                except (FileNotFoundError, OSError):
                    continue
                published = publication_time(info, reference=analysis)
            if require_publication_time and published is None:
                continue
            if (
                publication_cutoff is not None
                and published is not None
                and published > publication_cutoff
            ):
                continue
            candidates.setdefault(scan_time, {})[band] = path

    eligible = [
        (scan_time, found)
        for scan_time, found in candidates.items()
        if found and (allow_partial_bands or all(band in found for band in requested))
    ]
    if not eligible:
        qualifier = "any" if allow_partial_bands else "all configured"
        raise GoesWindsAvailabilityError(
            f"No {product} scan containing {qualifier} bands was found from "
            f"{start:%Y-%m-%d %H:%M:%S} through {end:%Y-%m-%d %H:%M:%S} UTC."
        )
    scan_time, found = min(
        eligible, key=lambda item: (abs(item[0] - analysis), item[0])
    )
    keys = tuple(found[band] for band in requested if band in found)
    return keys, scan_time


def download_goes_winds(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
) -> GoesWindsAsset:
    """Download or reuse configured GOES DMW files for the nearest scan."""
    _validate_source(config, "retrieval")
    options = config.options
    bands = _configured_bands(config)
    product = str(options.get("product", _DEFAULT_PRODUCT)).strip()
    if not product:
        raise ValueError("GOES winds product must not be empty.")
    sector = str(options.get("sector", "east"))
    configured_satellite = options.get("satellite")
    satellite = (
        int(configured_satellite)
        if configured_satellite is not None
        else operational_satellite(analysis_time, sector)
    )
    if satellite not in {16, 17, 18, 19}:
        raise ValueError("GOES satellite must be one of 16, 17, 18, or 19.")
    if filesystem is None:
        try:
            import s3fs
        except ImportError as exc:
            raise ImportError("Downloading GOES winds requires the 's3fs' package.") from exc
        filesystem = s3fs.S3FileSystem(anon=True)

    object_keys, scan_time = find_nearest_wind_files(
        filesystem,
        analysis_time,
        product=product,
        satellite=satellite,
        bands=bands,
        before_minutes=config.assimilation_window.before_minutes,
        after_minutes=config.assimilation_window.after_minutes,
        allow_partial_bands=bool(options.get("allow_partial_bands", False)),
        publication_cutoff=availability_cutoff(
            as_utc(analysis_time).replace(tzinfo=None),
            options,
            default_before_minutes=None,
        ),
        require_publication_time=bool(
            options.get("require_publication_time", False)
        ),
    )
    attempts = int(options.get("download_attempts", 3))
    retry_seconds = float(options.get("download_retry_seconds", 5.0))
    if attempts < 1 or retry_seconds < 0:
        raise ValueError("Invalid GOES winds retry settings.")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for object_key in object_keys:
        path = directory / Path(object_key).name
        info = filesystem.info(object_key)
        remote_size = info.get("size", info.get("Size"))
        if (
            path.is_file()
            and path.stat().st_size > 0
            and (remote_size is None or path.stat().st_size == int(remote_size))
        ):
            paths.append(path)
            continue
        temporary_path = path.with_suffix(path.suffix + ".part")
        for attempt in range(1, attempts + 1):
            try:
                with filesystem.open(object_key, "rb") as source, temporary_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if remote_size is not None and temporary_path.stat().st_size != int(remote_size):
                    raise OSError(
                        f"Incomplete GOES winds download for {object_key}: got "
                        f"{temporary_path.stat().st_size} of {remote_size} bytes."
                    )
                os.replace(temporary_path, path)
                break
            except (OSError, RuntimeError) as exc:
                temporary_path.unlink(missing_ok=True)
                if attempt == attempts:
                    raise RuntimeError(
                        f"Failed to download GOES winds after {attempts} attempts: {object_key}."
                    ) from exc
                time.sleep(retry_seconds)
            finally:
                temporary_path.unlink(missing_ok=True)
        paths.append(path)
    return GoesWindsAsset(tuple(paths), object_keys, scan_time, satellite)


def find_local_goes_winds(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> GoesWindsAsset:
    """Find one complete locally cached GOES DMW scan."""
    _validate_source(config, "discovery")
    analysis = _as_utc_naive(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    bands = _configured_bands(config)
    candidates: dict[datetime, dict[int, Path]] = {}
    for path in Path(directory).glob("*ABI-L2-DMW*.nc"):
        try:
            scan_time = scan_start_from_path(path)
            band = band_from_path(path)
        except ValueError:
            continue
        if path.stat().st_size > 0 and start <= scan_time <= end and band in bands:
            candidates.setdefault(scan_time, {})[band] = path
    allow_partial = bool(config.options.get("allow_partial_bands", False))
    eligible = [
        (scan_time, found)
        for scan_time, found in candidates.items()
        if found and (allow_partial or all(band in found for band in bands))
    ]
    if not eligible:
        raise FileNotFoundError(f"No complete cached GOES winds scan found in {directory}.")
    scan_time, found = min(eligible, key=lambda item: (abs(item[0] - analysis), item[0]))
    paths = tuple(found[band] for band in bands if band in found)
    return GoesWindsAsset(
        paths,
        tuple(path.name for path in paths),
        scan_time,
        satellite_from_path(paths[0]),
    )


def goes_winds_asset_from_path(path: str | Path) -> GoesWindsAsset:
    """Construct a single-band asset from an explicit DMW NetCDF path."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"GOES winds file does not exist or is empty: {path}.")
    return GoesWindsAsset(
        (path,), (path.name,), scan_start_from_path(path), satellite_from_path(path)
    )


def _observation_times(dataset: xr.Dataset) -> np.ndarray:
    if "time" not in dataset:
        raise ValueError("GOES winds file is missing time.")
    values = np.asarray(dataset["time"].values, dtype=np.float64)
    units = str(dataset["time"].attrs.get("units", ""))
    if "seconds since 2000-01-01 12:00:00" not in units:
        raise ValueError(f"Unsupported GOES winds time units: {units!r}.")
    epoch = _J2000_EPOCH.timestamp()
    return values + epoch


def _read_vectors(
    asset: GoesWindsAsset,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> dict[str, np.ndarray]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    minimum_pressure = float(config.options.get("minimum_pressure_hpa", 100.0))
    maximum_pressure = float(config.options.get("maximum_pressure_hpa", 1100.0))
    pieces: dict[str, list[np.ndarray]] = {
        name: [] for name in ("latitude", "longitude", "pressure", "speed", "direction", "time", "band")
    }
    required = {"lat", "lon", "time", "pressure", "wind_speed", "wind_direction", "DQF"}
    for path in asset.paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
            missing = required - set(dataset.variables)
            if missing:
                raise ValueError(f"GOES winds file {path} is missing {sorted(missing)}.")
            latitude = np.asarray(dataset["lat"].values, dtype=np.float64)
            longitude = np.asarray(dataset["lon"].values, dtype=np.float64)
            pressure = np.asarray(dataset["pressure"].values, dtype=np.float64)
            speed = np.asarray(dataset["wind_speed"].values, dtype=np.float64)
            direction = np.asarray(dataset["wind_direction"].values, dtype=np.float64)
            quality = np.asarray(dataset["DQF"].values)
            timestamps = _observation_times(dataset)
            count = latitude.size
            if any(array.size != count for array in (longitude, pressure, speed, direction, quality, timestamps)):
                raise ValueError(f"GOES winds vectors have inconsistent dimensions in {path}.")
            valid = (
                np.isfinite(latitude)
                & np.isfinite(longitude)
                & np.isfinite(pressure)
                & np.isfinite(speed)
                & np.isfinite(direction)
                & np.isfinite(timestamps)
                & (quality == 0)
                & (latitude >= -90)
                & (latitude <= 90)
                & (longitude >= -180)
                & (longitude <= 180)
                & (pressure >= minimum_pressure)
                & (pressure <= maximum_pressure)
                & (speed >= 0)
                & (speed <= 155)
                & (direction >= 0)
                & (direction <= 360)
                & (timestamps >= start.timestamp())
                & (timestamps <= end.timestamp())
            )
            if not np.any(valid):
                continue
            try:
                band = band_from_path(path)
            except ValueError:
                if "band_id" not in dataset or np.asarray(dataset["band_id"].values).size != 1:
                    raise ValueError(
                        f"Cannot determine the GOES DMW band from filename or band_id in {path}."
                    )
                band = int(np.asarray(dataset["band_id"].values).reshape(()))
            for name, array in (
                ("latitude", latitude), ("longitude", longitude), ("pressure", pressure),
                ("speed", speed), ("direction", direction), ("time", timestamps),
            ):
                pieces[name].append(array[valid])
            pieces["band"].append(np.full(np.count_nonzero(valid), band, dtype=np.int16))
    if not pieces["latitude"]:
        raise ValueError("GOES winds files contain no DQF=0 vectors inside the assimilation window.")
    return {name: np.concatenate(arrays) for name, arrays in pieces.items()}


def prepare_goes_winds_observations(
    asset: GoesWindsAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """QC, pressure-map, normalize, and serialize GOES DMW vectors."""
    _validate_source(config, "preparation")
    levels = PRESSURE_LEVELS_HPA
    variables = tuple(str(value) for value in config.options.get("variables", _SUPPORTED_VARIABLES))
    if not variables or set(variables) - set(_SUPPORTED_VARIABLES):
        raise ValueError(f"Unsupported GOES winds variables: {variables}.")
    maximum_difference = float(config.options.get("maximum_pressure_difference_hpa", 35.0))
    if not np.isfinite(maximum_difference) or maximum_difference <= 0:
        raise ValueError("maximum_pressure_difference_hpa must be positive.")
    error_stddevs = config.options.get("error_stddevs", {})
    if not isinstance(error_stddevs, dict):
        raise ValueError("GOES winds error_stddevs must be an object.")

    vectors = _read_vectors(asset, analysis_time, config)
    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        vectors["latitude"], vectors["longitude"], target_latitudes, target_longitudes
    )
    pressure = vectors["pressure"]
    level_array = np.asarray(levels, dtype=np.float64)
    nearest_level = np.argmin(np.abs(pressure[:, None] - level_array[None, :]), axis=1)
    pressure_difference = np.abs(pressure - level_array[nearest_level])
    keep = on_grid & (pressure_difference <= maximum_difference)
    if not np.any(keep):
        raise ValueError("No GOES wind vectors mapped to the HRRR domain and model levels.")

    direction_radians = np.deg2rad(vectors["direction"])
    physical = {
        "UGRD": -vectors["speed"] * np.sin(direction_radians),
        "VGRD": -vectors["speed"] * np.cos(direction_radians),
    }
    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    channel_bands: dict[str, list[int]] = {}
    channel_times: dict[str, list[str]] = {}
    channel_pressures: dict[str, list[float]] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            error = float(error_stddevs.get(variable, 4.0))
            if not np.isfinite(error) or error <= 0:
                raise ValueError(f"Invalid error standard deviation for {variable}.")
            for level_index in range(len(levels)):
                selected = keep & (nearest_level == level_index)
                if not np.any(selected):
                    continue
                channel = pressure_channel(variable, levels[level_index])
                mean, standard_deviation = pressure_normalization_stats(
                    normalization, variable, level_index
                )
                locations[channel] = np.column_stack(
                    (
                        coordinates[selected, 0],
                        coordinates[selected, 1],
                        np.full(np.count_nonzero(selected), level_index),
                    )
                ).astype(np.float32)
                values[channel] = (
                    (physical[variable][selected] - mean) / standard_deviation
                )[None, :].astype(np.float32)
                variances[channel] = np.full(
                    values[channel].shape,
                    (error / standard_deviation) ** 2,
                    dtype=np.float32,
                )
                key = str(channel)
                channel_bands[key] = vectors["band"][selected].astype(int).tolist()
                channel_times[key] = [
                    format_utc(datetime.fromtimestamp(timestamp, tz=timezone.utc))
                    for timestamp in vectors["time"][selected]
                ]
                channel_pressures[key] = pressure[selected].astype(float).tolist()

    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=as_utc(analysis_time),
        observation_time=datetime.fromtimestamp(float(np.max(vectors["time"][keep])), tz=timezone.utc),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "product": str(config.options.get("product", _DEFAULT_PRODUCT)),
            "satellite": asset.satellite,
            "scan_time": format_utc(asset.scan_time),
            "raw_files": [str(path) for path in asset.paths],
            "object_keys": list(asset.object_keys),
            "bands": sorted(set(vectors["band"].astype(int).tolist())),
            "variables": list(variables),
            "pressure_levels_hpa": list(PRESSURE_LEVELS_HPA),
            "maximum_pressure_difference_hpa": maximum_difference,
            "quality_policy": "DQF equals zero",
            "channel_bands": channel_bands,
            "channel_observation_times": channel_times,
            "channel_observed_pressures_hpa": channel_pressures,
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances)
    observations.save_npz(output_path)
    return observations
