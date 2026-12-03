"""MRMS retrieval and dense reflectivity-observation preparation.

The source selects a low-latency CONUS MRMS composite within the configured
causal window, optionally downloads the matching Radar Quality Index (RQI),
and regrids both products to the model grid. The prepared artifact preserves
four distinct concepts: normalized reflectivity values, a validity/coverage
mask, quality-adjusted variances plus the original quality field, and
observation age.

Heavy optional dependencies are imported only by operations that require them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Sequence

import numpy as np

from ..config import ObservationSourceConfig
from ..schema import DenseObservationSet, ObservationKind, ObservationMetadata
from .goes import ObjectStore, load_hrrr_grid, match_longitude_convention


LOGGER = logging.getLogger(__name__)
_BUCKET = "noaa-mrms-pds"
_TIMESTAMP_PATTERN = re.compile(r"_(?P<date>\d{8})-(?P<time>\d{6})\.grib2(?:\.gz)?$")


@dataclass(frozen=True)
class MrmsAsset:
    """Downloaded MRMS reflectivity and optional quality-grid provenance."""

    path: Path
    object_key: str
    observation_time: datetime
    publication_time: datetime | None = None
    quality_path: Path | None = None
    quality_object_key: str | None = None
    quality_time: datetime | None = None
    quality_publication_time: datetime | None = None


def _as_utc_naive(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def mrms_time_from_path(path: str | Path) -> datetime:
    """Parse the UTC product timestamp embedded in an MRMS object name."""
    match = _TIMESTAMP_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse MRMS product time from {path}.")
    return datetime.strptime(
        f"{match.group('date')}{match.group('time')}", "%Y%m%d%H%M%S"
    )


def _publication_time(info: dict[str, Any]) -> datetime | None:
    value = info.get("LastModified", info.get("last_modified"))
    if value is None:
        return None
    if isinstance(value, datetime):
        return _as_utc_naive(value)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        return _as_utc_naive(datetime.fromisoformat(text))
    except ValueError:
        return None


def _dates_covering(start: datetime, end: datetime) -> list[datetime]:
    current = start.replace(hour=0, minute=0, second=0, microsecond=0)
    final = end.replace(hour=0, minute=0, second=0, microsecond=0)
    dates = []
    while current <= final:
        dates.append(current)
        current += timedelta(days=1)
    return dates


def find_nearest_product(
    filesystem: ObjectStore,
    analysis_time: datetime,
    *,
    product: str,
    before_minutes: int,
    after_minutes: int,
    availability_cutoff: datetime | None = None,
    require_publication_time: bool = False,
) -> tuple[str, datetime, datetime | None]:
    """Find the nearest available MRMS object in an asymmetric time window.

    When object-store metadata exposes a publication timestamp, candidates
    published after ``availability_cutoff`` are rejected. This supports causal
    retrospective replay rather than selecting a file that was unavailable at
    the operational cutoff.
    """
    analysis_time = _as_utc_naive(analysis_time)
    window_start = analysis_time - timedelta(minutes=before_minutes)
    window_end = analysis_time + timedelta(minutes=after_minutes)
    cutoff = (
        _as_utc_naive(availability_cutoff)
        if availability_cutoff is not None
        else None
    )
    candidates: list[tuple[datetime, str, datetime | None]] = []

    for day in _dates_covering(window_start, window_end):
        prefix = f"{_BUCKET}/CONUS/{product}/{day:%Y%m%d}/"
        try:
            paths: Sequence[str] = filesystem.ls(prefix)
        except (FileNotFoundError, OSError):
            continue
        for raw_path in paths:
            path = str(raw_path)
            if not (path.endswith(".grib2.gz") or path.endswith(".grib2")):
                continue
            try:
                observation_time = mrms_time_from_path(path)
            except ValueError:
                continue
            if not window_start <= observation_time <= window_end:
                continue
            try:
                info = filesystem.info(path)
            except (FileNotFoundError, OSError):
                continue
            published = _publication_time(info)
            if require_publication_time and published is None:
                continue
            if cutoff is not None and published is not None and published > cutoff:
                continue
            candidates.append((observation_time, path, published))

    if not candidates:
        raise FileNotFoundError(
            f"No {product} object was found within {before_minutes} minutes before "
            f"or {after_minutes} minutes after "
            f"{analysis_time:%Y-%m-%d %H:%M:%S} UTC."
        )

    observation_time, object_key, published = min(
        candidates,
        key=lambda item: (abs(item[0] - analysis_time), item[0]),
    )
    return object_key, observation_time, published


def _download_object(
    filesystem: ObjectStore,
    object_key: str,
    output_directory: Path,
    *,
    attempts: int,
    retry_seconds: float,
) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / Path(object_key).name
    remote_info = filesystem.info(object_key)
    remote_size = remote_info.get("size", remote_info.get("Size"))
    if (
        output_path.exists()
        and output_path.stat().st_size > 0
        and (remote_size is None or output_path.stat().st_size == int(remote_size))
    ):
        return output_path

    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with filesystem.open(object_key, "rb") as source, temporary_path.open(
                "wb"
            ) as target:
                shutil.copyfileobj(source, target)
            if remote_size is not None and temporary_path.stat().st_size != int(
                remote_size
            ):
                raise OSError(
                    f"Incomplete MRMS download for {object_key}: got "
                    f"{temporary_path.stat().st_size} of {remote_size} bytes."
                )
            os.replace(temporary_path, output_path)
            return output_path
        except (OSError, RuntimeError) as exc:
            temporary_path.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(
                    f"Failed to download MRMS object after {attempts} attempts: "
                    f"{object_key}."
                ) from exc
            LOGGER.warning(
                "MRMS download attempt %d/%d failed for %s: %s; retrying.",
                attempt,
                attempts,
                object_key,
                exc,
            )
            time.sleep(retry_seconds)
        finally:
            temporary_path.unlink(missing_ok=True)
    raise AssertionError("MRMS download retry loop terminated unexpectedly.")


def download_nearest_mrms(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
) -> MrmsAsset:
    """Download or reuse the nearest causally available MRMS composite."""
    if config.source_type != "mrms":
        raise ValueError("MRMS retrieval requires source_type='mrms'.")
    if config.representation is not ObservationKind.DENSE:
        raise ValueError("MRMS must use the dense observation representation.")

    options = config.options
    attempts = int(options.get("download_attempts", 3))
    retry_seconds = float(options.get("download_retry_seconds", 5.0))
    if attempts < 1 or retry_seconds < 0.0:
        raise ValueError(
            "download_attempts must be positive and download_retry_seconds "
            "must be non-negative."
        )
    if filesystem is None:
        try:
            import s3fs
        except ImportError as exc:
            raise ImportError(
                "Downloading MRMS observations requires the 's3fs' package."
            ) from exc
        filesystem = s3fs.S3FileSystem(anon=True)

    analysis_time_naive = _as_utc_naive(analysis_time)
    cutoff_minutes = float(
        options.get("availability_cutoff_minutes_before_analysis", 0.0)
    )
    if cutoff_minutes < 0.0:
        raise ValueError(
            "availability_cutoff_minutes_before_analysis must be non-negative."
        )
    availability_cutoff = analysis_time_naive - timedelta(minutes=cutoff_minutes)
    product = str(
        options.get("product", "MergedReflectivityQCComposite_00.50")
    )
    object_key, observation_time, publication_time = find_nearest_product(
        filesystem,
        analysis_time_naive,
        product=product,
        before_minutes=config.assimilation_window.before_minutes,
        after_minutes=config.assimilation_window.after_minutes,
        availability_cutoff=availability_cutoff,
        require_publication_time=bool(
            options.get("require_publication_time", False)
        ),
    )
    output_directory = Path(output_directory)
    path = _download_object(
        filesystem,
        object_key,
        output_directory,
        attempts=attempts,
        retry_seconds=retry_seconds,
    )

    quality_path = None
    quality_object_key = None
    quality_time = None
    quality_publication_time = None
    quality_product = options.get("quality_product", "RadarQualityIndex_00.00")
    if quality_product:
        tolerance_seconds = int(options.get("quality_time_tolerance_seconds", 120))
        if tolerance_seconds < 0:
            raise ValueError("quality_time_tolerance_seconds must be non-negative.")
        tolerance_minutes = int(np.ceil(tolerance_seconds / 60.0))
        try:
            (
                quality_object_key,
                quality_time,
                quality_publication_time,
            ) = find_nearest_product(
                filesystem,
                observation_time,
                product=str(quality_product),
                before_minutes=tolerance_minutes,
                after_minutes=tolerance_minutes,
                availability_cutoff=availability_cutoff,
                require_publication_time=bool(
                    options.get("require_publication_time", False)
                ),
            )
            if abs((quality_time - observation_time).total_seconds()) > tolerance_seconds:
                raise FileNotFoundError("No temporally matching RQI product was found.")
            quality_path = _download_object(
                filesystem,
                quality_object_key,
                output_directory,
                attempts=attempts,
                retry_seconds=retry_seconds,
            )
        except FileNotFoundError:
            if bool(options.get("quality_required", False)):
                raise
            LOGGER.warning(
                "No matching MRMS Radar Quality Index was available; using "
                "the configured default quality."
            )

    return MrmsAsset(
        path=path,
        object_key=object_key,
        observation_time=observation_time,
        publication_time=publication_time,
        quality_path=quality_path,
        quality_object_key=quality_object_key,
        quality_time=quality_time,
        quality_publication_time=quality_publication_time,
    )


def _read_grib(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import pygrib
    except ImportError as exc:
        raise ImportError("Reading MRMS observations requires 'pygrib'.") from exc

    if path.name.endswith(".gz"):
        with gzip.open(path, "rb") as stream:
            message = pygrib.fromstring(stream.read())
        close = None
    else:
        messages = pygrib.open(str(path))
        message = messages[1]
        close = messages.close
    try:
        raw_values = message.values
        if np.ma.isMaskedArray(raw_values):
            values = np.asarray(raw_values.filled(np.nan), dtype=np.float32)
        else:
            values = np.asarray(raw_values, dtype=np.float32)
        latitudes, longitudes = message.latlons()
    finally:
        if close is not None:
            close()
    return (
        values,
        np.asarray(latitudes, dtype=np.float32),
        np.asarray(longitudes, dtype=np.float32),
    )


def classify_reflectivity(
    raw_values: np.ndarray,
    *,
    no_echo_value: float = -99.0,
    missing_value: float = -999.0,
    clear_air_floor_dbz: float = -10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate physical echoes, valid no-echo cells, and missing coverage."""
    raw_values = np.asarray(raw_values, dtype=np.float32)
    missing = np.isclose(raw_values, np.float32(missing_value), atol=0.01)
    no_echo = np.isclose(raw_values, np.float32(no_echo_value), atol=0.01)
    valid = np.isfinite(raw_values) & ~missing & (
        no_echo | (raw_values > np.float32(no_echo_value))
    )
    values = np.where(no_echo, np.float32(clear_air_floor_dbz), raw_values)
    values = np.where(valid, values, np.nan).astype(np.float32)
    echo = valid & ~no_echo
    return values, valid, echo


def _make_regridder(
    source_latitudes: np.ndarray,
    source_longitudes: np.ndarray,
    target_latitudes: np.ndarray,
    target_longitudes: np.ndarray,
    *,
    method: str,
    weights_path: Path,
):
    try:
        import xarray as xr
        import xesmf as xe
    except ImportError as exc:
        raise ImportError("MRMS regridding requires 'xarray' and 'xesmf'.") from exc
    source_grid = xr.Dataset(
        coords={
            "lat": (("y", "x"), source_latitudes),
            "lon": (("y", "x"), source_longitudes),
        }
    )
    target_grid = xr.Dataset(
        coords={
            "lat": (("y", "x"), target_latitudes),
            "lon": (("y", "x"), target_longitudes),
        }
    )
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return xe.Regridder(
        source_grid,
        target_grid,
        method,
        filename=str(weights_path),
        reuse_weights=weights_path.exists(),
    )


def _regrid_masked(
    values: np.ndarray,
    valid: np.ndarray,
    regridder,
    *,
    minimum_coverage: float,
) -> tuple[np.ndarray, np.ndarray]:
    import xarray as xr

    valid_float = valid.astype(np.float32)
    numerator = regridder(
        xr.DataArray(
            np.where(valid, values, 0.0).astype(np.float32), dims=("y", "x")
        )
    )
    coverage = regridder(xr.DataArray(valid_float, dims=("y", "x")))
    coverage_values = np.asarray(coverage.values, dtype=np.float32)
    target_valid = np.isfinite(coverage_values) & (
        coverage_values >= np.float32(minimum_coverage)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        target_values = np.asarray(numerator.values, dtype=np.float32) / coverage_values
    target_values = np.where(target_valid, target_values, np.nan).astype(np.float32)
    return target_values, target_valid


def _normalization_stats(dataset, variable_name: str) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(
            f"Normalization file does not contain MRMS variable {variable_name!r}."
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


def prepare_mrms_observations(
    asset: MrmsAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
    weights_path: str | Path | None = None,
) -> DenseObservationSet:
    """Regrid one MRMS composite into a quality-aware dense observation set."""
    if config.source_type != "mrms":
        raise ValueError("MRMS preparation requires source_type='mrms'.")
    if config.representation is not ObservationKind.DENSE:
        raise ValueError("MRMS must use the dense observation representation.")
    if config.default_variance is None:
        raise ValueError("MRMS configuration must define default_variance.")
    if not asset.path.is_file():
        raise FileNotFoundError(f"MRMS reflectivity file does not exist: {asset.path}.")

    analysis_time_naive = _as_utc_naive(analysis_time)
    observation_time = _as_utc_naive(asset.observation_time)
    window_start = analysis_time_naive - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis_time_naive + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    if not window_start <= observation_time <= window_end:
        raise ValueError(
            f"MRMS observation time {observation_time} is outside the configured "
            f"assimilation window [{window_start}, {window_end}]."
        )

    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("MRMS preparation requires 'xarray'.") from exc

    options = config.options
    raw_reflectivity, source_latitudes, source_longitudes = _read_grib(asset.path)
    reflectivity, source_valid, _ = classify_reflectivity(
        raw_reflectivity,
        no_echo_value=float(options.get("no_echo_value", -99.0)),
        missing_value=float(options.get("missing_value", -999.0)),
        clear_air_floor_dbz=float(options.get("clear_air_floor_dbz", -10.0)),
    )
    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    source_longitudes = match_longitude_convention(
        source_longitudes, target_longitudes
    )
    method = str(options.get("regrid_method", "nearest_s2d"))
    if weights_path is None:
        weights_path = Path(output_path).with_name("mrms_to_hrrr_weights.nc")
    weights_path = Path(weights_path)
    regridder = _make_regridder(
        source_latitudes,
        source_longitudes,
        target_latitudes,
        target_longitudes,
        method=method,
        weights_path=weights_path,
    )
    minimum_coverage = float(options.get("minimum_coverage_fraction", 0.5))
    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage_fraction must be in (0, 1].")
    regridded_reflectivity, valid_mask_2d = _regrid_masked(
        reflectivity,
        source_valid,
        regridder,
        minimum_coverage=minimum_coverage,
    )

    quality_source = "configured_default"
    default_quality = float(options.get("default_quality", 1.0))
    if not 0.0 <= default_quality <= 1.0:
        raise ValueError("default_quality must be between zero and one.")
    quality = np.full(target_latitudes.shape, default_quality, dtype=np.float32)
    if asset.quality_path is not None:
        if not asset.quality_path.is_file():
            raise FileNotFoundError(
                f"MRMS quality file does not exist: {asset.quality_path}."
            )
        raw_quality, quality_latitudes, quality_longitudes = _read_grib(
            asset.quality_path
        )
        quality_longitudes = match_longitude_convention(
            quality_longitudes, target_longitudes
        )
        quality_valid = np.isfinite(raw_quality) & (raw_quality >= 0.0) & (
            raw_quality <= 1.0
        )
        same_grid = (
            quality_latitudes.shape == source_latitudes.shape
            and np.allclose(quality_latitudes, source_latitudes, atol=1e-5)
            and np.allclose(quality_longitudes, source_longitudes, atol=1e-5)
        )
        if same_grid:
            quality_regridder = regridder
        else:
            quality_weights_path = weights_path.with_name(
                f"{weights_path.stem}_quality{weights_path.suffix}"
            )
            quality_regridder = _make_regridder(
                quality_latitudes,
                quality_longitudes,
                target_latitudes,
                target_longitudes,
                method=method,
                weights_path=quality_weights_path,
            )
        quality, regridded_quality_valid = _regrid_masked(
            raw_quality,
            quality_valid,
            quality_regridder,
            minimum_coverage=minimum_coverage,
        )
        valid_mask_2d &= regridded_quality_valid
        quality_source = "RadarQualityIndex"

    minimum_quality = float(options.get("minimum_quality", 0.0))
    if not 0.0 <= minimum_quality <= 1.0:
        raise ValueError("minimum_quality must be between zero and one.")
    valid_mask_2d &= np.isfinite(quality) & (quality >= minimum_quality)

    clear_air_floor = float(options.get("clear_air_floor_dbz", -10.0))
    clear_air_stride = int(options.get("clear_air_stride", 8))
    if clear_air_stride < 1:
        raise ValueError("clear_air_stride must be a positive integer.")
    if clear_air_stride > 1:
        rows, columns = np.indices(valid_mask_2d.shape)
        clear_air = valid_mask_2d & np.isclose(
            regridded_reflectivity, clear_air_floor, atol=0.01
        )
        keep_clear = (rows % clear_air_stride == 0) & (
            columns % clear_air_stride == 0
        )
        valid_mask_2d &= ~clear_air | keep_clear

    normalization_variable = str(options.get("normalization_variable", "REFC"))
    with xr.open_dataset(normalization_path) as normalization_dataset:
        mean, standard_deviation = _normalization_stats(
            normalization_dataset, normalization_variable
        )
    normalized = (
        (regridded_reflectivity - np.float32(mean))
        / np.float32(standard_deviation)
    ).astype(np.float32)
    normalized = np.where(valid_mask_2d, normalized, np.nan).astype(np.float32)

    quality_floor = float(options.get("quality_variance_floor", 0.1))
    if not 0.0 < quality_floor <= 1.0:
        raise ValueError("quality_variance_floor must be in (0, 1].")
    variances = (
        np.float32(config.default_variance)
        / np.maximum(quality, np.float32(quality_floor))
    ).astype(np.float32)
    variances = np.where(valid_mask_2d, variances, np.nan)

    age_minutes = (analysis_time_naive - observation_time).total_seconds() / 60.0
    values = normalized[np.newaxis, ..., np.newaxis]
    valid_mask = valid_mask_2d[np.newaxis, ..., np.newaxis]
    quality_array = np.where(valid_mask_2d, quality, np.nan)[
        np.newaxis, ..., np.newaxis
    ].astype(np.float32)
    variance_array = variances[np.newaxis, ..., np.newaxis]
    age_array = np.full(values.shape, np.float32(age_minutes), dtype=np.float32)
    age_array = np.where(valid_mask, age_array, np.nan).astype(np.float32)

    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis_time,
        observation_time=asset.observation_time,
        grid_id=str(options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "product": str(
                options.get("product", "MergedReflectivityQCComposite_00.50")
            ),
            "quality_product": (
                str(options.get("quality_product", "RadarQualityIndex_00.00"))
                if asset.quality_path is not None
                else None
            ),
            "quality_source": quality_source,
            "source_object": asset.object_key,
            "source_file": asset.path.name,
            "quality_source_object": asset.quality_object_key,
            "quality_source_file": (
                asset.quality_path.name if asset.quality_path is not None else None
            ),
            "publication_time": (
                asset.publication_time.isoformat() + "Z"
                if asset.publication_time is not None
                else None
            ),
            "variable": normalization_variable,
            "normalization_file": str(normalization_path),
            "regrid_method": method,
            "no_echo_value": float(options.get("no_echo_value", -99.0)),
            "missing_value": float(options.get("missing_value", -999.0)),
            "clear_air_floor_dbz": clear_air_floor,
            "clear_air_stride": clear_air_stride,
            "time_offset_seconds": (
                observation_time - analysis_time_naive
            ).total_seconds(),
            "observation_age_minutes": age_minutes,
        },
    )
    observations = DenseObservationSet(
        metadata=metadata,
        values=values,
        variances=variance_array,
        valid_mask=valid_mask,
        latitudes=target_latitudes,
        longitudes=target_longitudes,
        quality=quality_array,
        observation_age_minutes=age_array,
    )
    observations.save_npz(output_path)
    LOGGER.info("Saved prepared MRMS observations to %s.", output_path)
    return observations


def find_local_mrms(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MrmsAsset:
    """Find the nearest downloaded MRMS composite and matching local RQI."""
    directory = Path(directory)
    analysis_time = _as_utc_naive(analysis_time)
    start = analysis_time - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    end = analysis_time + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    product = str(
        config.options.get("product", "MergedReflectivityQCComposite_00.50")
    )
    candidates: list[tuple[datetime, Path]] = []
    for path in directory.glob(f"MRMS_{product}_*.grib2*"):
        try:
            observation_time = mrms_time_from_path(path)
        except ValueError:
            continue
        if start <= observation_time <= end:
            candidates.append((observation_time, path))
    if not candidates:
        raise FileNotFoundError(
            f"No downloaded MRMS composite found in {directory} inside the "
            "configured window."
        )
    observation_time, path = min(
        candidates,
        key=lambda item: (abs(item[0] - analysis_time), item[0]),
    )

    quality_path = None
    quality_time = None
    quality_product = config.options.get(
        "quality_product", "RadarQualityIndex_00.00"
    )
    if quality_product:
        quality_candidates = []
        for candidate in directory.glob(f"MRMS_{quality_product}_*.grib2*"):
            try:
                candidate_time = mrms_time_from_path(candidate)
            except ValueError:
                continue
            quality_candidates.append((candidate_time, candidate))
        if quality_candidates:
            quality_time, quality_path = min(
                quality_candidates,
                key=lambda item: (abs(item[0] - observation_time), item[0]),
            )
            tolerance = int(
                config.options.get("quality_time_tolerance_seconds", 120)
            )
            if abs((quality_time - observation_time).total_seconds()) > tolerance:
                quality_path = None
                quality_time = None
        if quality_path is None and bool(
            config.options.get("quality_required", False)
        ):
            raise FileNotFoundError(
                f"No matching MRMS quality grid found in {directory}."
            )

    return MrmsAsset(
        path=path,
        object_key=path.name,
        observation_time=observation_time,
        quality_path=quality_path,
        quality_object_key=(quality_path.name if quality_path is not None else None),
        quality_time=quality_time,
    )
