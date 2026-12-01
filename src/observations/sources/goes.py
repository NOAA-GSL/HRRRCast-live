"""GOES ABI retrieval and dense observation preparation.

The retrieval path selects the nearest ABI scan inside the configured
assimilation window. Preparation computes ABI geolocation, bilinearly regrids
bands 7--16 to an HRRR grid, applies training normalization, and writes the
result through :class:`~observations.schema.DenseObservationSet`.

Heavy optional dependencies are imported inside the operations that require
them so the observation configuration and schemas remain usable independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Protocol, Sequence

import numpy as np

from ..config import ObservationSourceConfig
from ..schema import DenseObservationSet, ObservationKind, ObservationMetadata


LOGGER = logging.getLogger(__name__)
_SCAN_START_PATTERN = re.compile(
    r"_s(?P<year>\d{4})(?P<day>\d{3})(?P<hour>\d{2})"
    r"(?P<minute>\d{2})(?P<second>\d{2})"
)
_SATELLITE_PATTERN = re.compile(r"_G(?P<satellite>\d{2})_")


class ObjectStore(Protocol):
    """Small filesystem protocol used by nearest-scan discovery and tests."""

    def ls(self, path: str) -> Sequence[str]: ...

    def open(self, path: str, mode: str): ...

    def info(self, path: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class GoesScanAsset:
    """One downloaded GOES scan and its source provenance."""

    path: Path
    object_key: str
    scan_time: datetime
    satellite: int


def _as_utc_naive(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def scan_start_from_path(path: str | Path) -> datetime:
    """Parse the ABI scan-start timestamp embedded in an object name."""
    match = _SCAN_START_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse GOES scan start time from {path}.")
    return datetime.strptime(
        f"{match.group('year')} {match.group('day')} "
        f"{match.group('hour')}:{match.group('minute')}:{match.group('second')}",
        "%Y %j %H:%M:%S",
    )


def satellite_from_path(path: str | Path) -> int:
    """Parse the GOES platform number embedded in an ABI object name."""
    match = _SATELLITE_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse GOES satellite number from {path}.")
    return int(match.group("satellite"))


def operational_satellite(
    target_time: datetime,
    sector: str = "east",
) -> int:
    """Return the operational GOES platform for an analysis date and sector."""
    target_time = _as_utc_naive(target_time)
    sector = sector.lower()
    if sector not in {"east", "west"}:
        raise ValueError("GOES sector must be 'east' or 'west'.")
    if sector == "east":
        if target_time < datetime(2017, 12, 18):
            raise ValueError("GOES-East ABI data starts on 2017-12-18.")
        return 19 if target_time >= datetime(2025, 4, 7) else 16
    if target_time < datetime(2019, 2, 12):
        raise ValueError("GOES-West ABI data starts on 2019-02-12.")
    return 17 if target_time < datetime(2023, 1, 10) else 18


def _hours_covering(start: datetime, end: datetime) -> list[datetime]:
    current = start.replace(minute=0, second=0, microsecond=0)
    final = end.replace(minute=0, second=0, microsecond=0)
    hours = []
    while current <= final:
        hours.append(current)
        current += timedelta(hours=1)
    return hours


def find_nearest_scan(
    filesystem: ObjectStore,
    analysis_time: datetime,
    *,
    product: str,
    satellite: int,
    before_minutes: int,
    after_minutes: int,
) -> tuple[str, datetime]:
    """Find the closest ABI scan within an asymmetric assimilation window."""
    analysis_time = _as_utc_naive(analysis_time)
    window_start = analysis_time - timedelta(minutes=before_minutes)
    window_end = analysis_time + timedelta(minutes=after_minutes)
    bucket = f"noaa-goes{satellite}"
    candidates: list[tuple[datetime, str]] = []

    for hour in _hours_covering(window_start, window_end):
        prefix = (
            f"{bucket}/{product}/{hour:%Y}/"
            f"{hour.timetuple().tm_yday:03d}/{hour:%H}/"
        )
        try:
            paths = filesystem.ls(prefix)
        except (FileNotFoundError, OSError):
            continue
        for path in paths:
            path = str(path)
            if not path.endswith(".nc"):
                continue
            try:
                scan_time = scan_start_from_path(path)
            except ValueError:
                continue
            if window_start <= scan_time <= window_end:
                candidates.append((scan_time, path))

    if not candidates:
        raise FileNotFoundError(
            f"No {product} scan was found within {before_minutes} minutes before "
            f"or {after_minutes} minutes after {analysis_time:%Y-%m-%d %H:%M:%S} UTC."
        )

    scan_time, object_key = min(
        candidates,
        key=lambda item: (abs(item[0] - analysis_time), item[0]),
    )
    return object_key, scan_time


def download_nearest_scan(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
) -> GoesScanAsset:
    """Download or reuse the nearest configured GOES ABI scan."""
    if config.source_type != "goes_abi":
        raise ValueError("GOES retrieval requires source_type='goes_abi'.")
    if config.representation is not ObservationKind.DENSE:
        raise ValueError("GOES ABI must use the dense observation representation.")

    options = config.options
    product = str(options.get("product", "ABI-L2-MCMIPC"))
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
            raise ImportError(
                "Downloading GOES observations requires the 's3fs' package."
            ) from exc
        filesystem = s3fs.S3FileSystem(anon=True)

    object_key, scan_time = find_nearest_scan(
        filesystem,
        analysis_time,
        product=product,
        satellite=satellite,
        before_minutes=config.assimilation_window.before_minutes,
        after_minutes=config.assimilation_window.after_minutes,
    )
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / Path(object_key).name
    remote_info = filesystem.info(object_key)
    remote_size = remote_info.get("size", remote_info.get("Size"))
    if (
        output_path.exists()
        and output_path.stat().st_size > 0
        and (remote_size is None or output_path.stat().st_size == int(remote_size))
    ):
        LOGGER.info("Using existing GOES scan %s.", output_path)
        return GoesScanAsset(output_path, object_key, scan_time, satellite)

    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    attempts = int(options.get("download_attempts", 3))
    retry_seconds = float(options.get("download_retry_seconds", 5.0))
    if attempts < 1 or retry_seconds < 0.0:
        raise ValueError(
            "download_attempts must be positive and download_retry_seconds "
            "must be non-negative."
        )
    for attempt in range(1, attempts + 1):
        try:
            with filesystem.open(object_key, "rb") as source, temporary_path.open(
                "wb"
            ) as target:
                shutil.copyfileobj(source, target)
            if (
                remote_size is not None
                and temporary_path.stat().st_size != int(remote_size)
            ):
                raise OSError(
                    f"Incomplete GOES download for {object_key}: got "
                    f"{temporary_path.stat().st_size} of {remote_size} bytes."
                )
            os.replace(temporary_path, output_path)
            break
        except (OSError, RuntimeError) as exc:
            temporary_path.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(
                    f"Failed to download GOES scan after {attempts} attempts: "
                    f"{object_key}."
                ) from exc
            LOGGER.warning(
                "GOES download attempt %d/%d failed for %s: %s; retrying.",
                attempt,
                attempts,
                object_key,
                exc,
            )
            time.sleep(retry_seconds)
        finally:
            temporary_path.unlink(missing_ok=True)

    LOGGER.info(
        "Downloaded GOES-%d scan at %s for analysis %s.",
        satellite,
        scan_time,
        _as_utc_naive(analysis_time),
    )
    return GoesScanAsset(output_path, object_key, scan_time, satellite)


def geostationary_lat_lon(
    x: np.ndarray,
    y: np.ndarray,
    projection: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate latitude/longitude from ABI fixed-grid scan angles."""
    required = (
        "perspective_point_height",
        "semi_major_axis",
        "semi_minor_axis",
        "longitude_of_projection_origin",
    )
    missing = [name for name in required if name not in projection]
    if missing:
        raise ValueError(f"GOES projection metadata is missing: {missing}.")

    height = float(projection["perspective_point_height"])
    semi_major = float(projection["semi_major_axis"])
    semi_minor = float(projection["semi_minor_axis"])
    satellite_distance = height + semi_major
    origin_lon = np.deg2rad(float(projection["longitude_of_projection_origin"]))

    scan_x, scan_y = np.meshgrid(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    sin_x, cos_x = np.sin(scan_x), np.cos(scan_x)
    sin_y, cos_y = np.sin(scan_y), np.cos(scan_y)
    axis_ratio = semi_major**2 / semi_minor**2
    quadratic_a = sin_x**2 + cos_x**2 * (
        cos_y**2 + axis_ratio * sin_y**2
    )
    quadratic_b = -2.0 * satellite_distance * cos_x * cos_y
    quadratic_c = satellite_distance**2 - semi_major**2
    discriminant = quadratic_b**2 - 4.0 * quadratic_a * quadratic_c

    with np.errstate(invalid="ignore", divide="ignore"):
        distance = (-quadratic_b - np.sqrt(discriminant)) / (2.0 * quadratic_a)
        sx = distance * cos_x * cos_y
        sy = -distance * sin_x
        sz = distance * cos_x * sin_y
        latitude = np.arctan(
            axis_ratio
            * sz
            / np.sqrt((satellite_distance - sx) ** 2 + sy**2)
        )
        longitude = origin_lon - np.arctan2(sy, satellite_distance - sx)

    return (
        np.rad2deg(latitude).astype(np.float32),
        np.rad2deg(longitude).astype(np.float32),
    )


def match_longitude_convention(
    source_longitudes: np.ndarray,
    target_longitudes: np.ndarray,
) -> np.ndarray:
    """Express source longitudes in the target grid's longitude convention."""
    source_longitudes = np.asarray(source_longitudes, dtype=np.float32)
    target_longitudes = np.asarray(target_longitudes, dtype=np.float32)
    finite_target = target_longitudes[np.isfinite(target_longitudes)]
    if finite_target.size == 0:
        raise ValueError("Target longitude grid contains no finite coordinates.")
    if np.nanmin(finite_target) >= 0.0 and np.nanmax(finite_target) > 180.0:
        return np.mod(source_longitudes, np.float32(360.0)).astype(np.float32)
    return (
        np.mod(source_longitudes + np.float32(180.0), np.float32(360.0))
        - np.float32(180.0)
    ).astype(np.float32)


def load_hrrr_grid(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the HRRR latitude/longitude grid from GRIB2 or an NPZ archive."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "lats" not in archive or "lons" not in archive:
                raise ValueError("HRRR grid NPZ must contain 'lats' and 'lons'.")
            latitudes = np.asarray(archive["lats"], dtype=np.float32)
            longitudes = np.asarray(archive["lons"], dtype=np.float32)
    else:
        try:
            import pygrib
        except ImportError as exc:
            raise ImportError(
                "Loading an HRRR GRIB grid requires the 'pygrib' package."
            ) from exc
        messages = pygrib.open(str(path))
        try:
            latitudes, longitudes = messages[1].latlons()
        finally:
            messages.close()
        latitudes = np.asarray(latitudes, dtype=np.float32)
        longitudes = np.asarray(longitudes, dtype=np.float32)

    if latitudes.ndim != 2 or longitudes.shape != latitudes.shape:
        raise ValueError("HRRR latitude/longitude grids must be matching rank-2 arrays.")
    if not np.all(np.isfinite(latitudes)) or not np.all(np.isfinite(longitudes)):
        raise ValueError("HRRR latitude/longitude grids must be finite.")
    return latitudes, longitudes


def _normalization_stats(dataset, variable_name: str) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(
            f"Normalization file does not contain GOES variable {variable_name!r}."
        )
    statistics = np.asarray(dataset[variable_name].values)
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


def prepare_goes_observations(
    asset: GoesScanAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
    weights_path: str | Path | None = None,
) -> DenseObservationSet:
    """Regrid and normalize one ABI scan into a dense GOES NPZ artifact."""
    if config.source_type != "goes_abi":
        raise ValueError("GOES preparation requires source_type='goes_abi'.")
    if config.default_variance is None:
        raise ValueError("GOES configuration must define default_variance.")
    if not asset.path.is_file():
        raise FileNotFoundError(f"GOES scan does not exist: {asset.path}.")
    analysis_time_naive = _as_utc_naive(analysis_time)
    scan_time_naive = _as_utc_naive(asset.scan_time)
    window_start = analysis_time_naive - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis_time_naive + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    if not window_start <= scan_time_naive <= window_end:
        raise ValueError(
            f"GOES scan time {scan_time_naive} is outside the configured "
            f"assimilation window [{window_start}, {window_end}]."
        )

    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("GOES preparation requires the 'xarray' package.") from exc
    try:
        import xesmf as xe
    except ImportError as exc:
        raise ImportError("GOES regridding requires the 'xesmf' package.") from exc

    bands = tuple(int(band) for band in config.options.get("bands", range(7, 17)))
    if not bands or len(set(bands)) != len(bands):
        raise ValueError("GOES bands must be a non-empty sequence of unique integers.")
    variable_names = tuple(f"CMI_C{band:02d}" for band in bands)
    configured_variables = config.options.get("normalization_variables")
    normalization_variables = (
        tuple(str(name) for name in configured_variables)
        if configured_variables is not None
        else variable_names
    )
    if len(normalization_variables) != len(variable_names):
        raise ValueError("normalization_variables must contain one name per GOES band.")

    raw_state_indices = config.options.get("state_channel_indices")
    if raw_state_indices is None:
        raise ValueError("GOES configuration must define state_channel_indices.")
    state_channel_indices = np.asarray(raw_state_indices, dtype=np.int32)
    if state_channel_indices.shape != (len(variable_names),):
        raise ValueError("state_channel_indices must contain one index per GOES band.")

    hrrr_latitudes, hrrr_longitudes = load_hrrr_grid(hrrr_grid_path)
    with xr.open_dataset(asset.path) as source_dataset:
        missing = [name for name in variable_names if name not in source_dataset]
        if missing:
            raise KeyError(f"GOES scan is missing configured variables: {missing}.")
        if "goes_imager_projection" not in source_dataset:
            raise ValueError("GOES scan is missing goes_imager_projection metadata.")
        if "x" not in source_dataset.coords or "y" not in source_dataset.coords:
            raise ValueError("GOES scan is missing ABI fixed-grid x/y coordinates.")

        source_latitudes, source_longitudes = geostationary_lat_lon(
            source_dataset["x"].values,
            source_dataset["y"].values,
            dict(source_dataset["goes_imager_projection"].attrs),
        )
        source_longitudes = match_longitude_convention(
            source_longitudes, hrrr_longitudes
        )
        source = source_dataset[list(variable_names)].assign_coords(
            lat=(("y", "x"), source_latitudes),
            lon=(("y", "x"), source_longitudes),
        )
        target = xr.Dataset(
            coords={
                "lat": (("y", "x"), hrrr_latitudes),
                "lon": (("y", "x"), hrrr_longitudes),
            }
        )
        if weights_path is None:
            weights_path = Path(output_path).with_name("goes_to_hrrr_weights.nc")
        weights_path = Path(weights_path)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        regridder = xe.Regridder(
            source,
            target,
            str(config.options.get("regrid_method", "bilinear")),
            filename=str(weights_path),
            reuse_weights=weights_path.exists(),
        )
        try:
            regridded = regridder(source, keep_attrs=True).load()
        finally:
            if hasattr(regridder, "_grid_in"):
                # Let xESMF own its internal ESMF objects; this branch only keeps
                # compatibility with versions that expose explicit cleanup.
                del regridder

    normalized_channels = []
    with xr.open_dataset(normalization_path) as normalization_dataset:
        for variable_name, normalization_name in zip(
            variable_names, normalization_variables
        ):
            mean, standard_deviation = _normalization_stats(
                normalization_dataset, normalization_name
            )
            normalized_channels.append(
                (np.asarray(regridded[variable_name].values, dtype=np.float32) - mean)
                / standard_deviation
            )

    values = np.stack(normalized_channels, axis=-1)[np.newaxis, ...]
    # All GOES bands share one spatial mask. A pixel is usable only when every
    # channel is finite, allowing the singleton mask to broadcast over bands.
    valid_mask = np.all(np.isfinite(values), axis=-1, keepdims=True)
    values = np.where(valid_mask, values, np.nan).astype(np.float32)
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis_time,
        observation_time=asset.scan_time,
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "satellite": f"GOES-{asset.satellite}",
            "product": str(config.options.get("product", "ABI-L2-MCMIPC")),
            "source_object": asset.object_key,
            "source_file": asset.path.name,
            "bands": list(bands),
            "variables": list(variable_names),
            "normalization_file": str(normalization_path),
            "regrid_method": str(config.options.get("regrid_method", "bilinear")),
            "time_offset_seconds": (
                _as_utc_naive(asset.scan_time) - _as_utc_naive(analysis_time)
            ).total_seconds(),
        },
    )
    observations = DenseObservationSet(
        metadata=metadata,
        values=values,
        variances=np.asarray(config.default_variance, dtype=np.float32),
        state_channel_indices=state_channel_indices,
        valid_mask=valid_mask,
        latitudes=hrrr_latitudes,
        longitudes=hrrr_longitudes,
    )
    observations.save_npz(output_path)
    LOGGER.info("Saved prepared GOES observations to %s.", output_path)
    return observations


def find_local_scan(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> GoesScanAsset:
    """Find the nearest already-downloaded ABI scan in a local directory."""
    directory = Path(directory)
    analysis_time = _as_utc_naive(analysis_time)
    start = analysis_time - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    end = analysis_time + timedelta(minutes=config.assimilation_window.after_minutes)
    candidates = []
    for path in directory.glob("*.nc"):
        try:
            scan_time = scan_start_from_path(path)
            satellite = satellite_from_path(path)
        except ValueError:
            continue
        if start <= scan_time <= end:
            candidates.append((scan_time, path, satellite))
    if not candidates:
        raise FileNotFoundError(
            f"No downloaded GOES scan found in {directory} inside the configured window."
        )
    scan_time, path, satellite = min(
        candidates,
        key=lambda item: (abs(item[0] - analysis_time), item[0]),
    )
    bucket = f"noaa-goes{satellite}"
    product = str(config.options.get("product", "ABI-L2-MCMIPC"))
    object_key = (
        f"{bucket}/{product}/{scan_time:%Y}/"
        f"{scan_time.timetuple().tm_yday:03d}/{scan_time:%H}/{path.name}"
    )
    return GoesScanAsset(path, object_key, scan_time, satellite)
