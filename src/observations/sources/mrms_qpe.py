"""MRMS one-hour QPE retrieval and dense-observation preparation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any

import numpy as np

from transform import log_transform_array

from ..config import ObservationSourceConfig
from ..grids import (
    load_hrrr_grid,
    make_xesmf_regridder,
    match_longitude_convention,
    regrid_masked,
)
from ..schema import DenseObservationSet, ObservationKind, ObservationMetadata
from .goes import ObjectStore
from ._normalization import surface_normalization_stats
from .mrms import (
    _as_utc_naive,
    _download_object,
    _read_grib,
    find_nearest_product,
    mrms_time_from_path,
)


LOGGER = logging.getLogger(__name__)
_DEFAULT_PRODUCT = "RadarOnly_QPE_01H_00.00"
_DEFAULT_QUALITY_PRODUCT = "RadarAccumulationQualityIndex_01H_00.00"


@dataclass(frozen=True)
class MrmsQpeAsset:
    """Downloaded MRMS QPE and optional accumulation-quality provenance."""

    path: Path
    object_key: str
    observation_time: datetime
    publication_time: datetime | None = None
    quality_path: Path | None = None
    quality_object_key: str | None = None
    quality_time: datetime | None = None
    quality_publication_time: datetime | None = None


def classify_qpe(
    raw_values: np.ndarray,
    *,
    maximum_precipitation_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nonnegative finite QPE and validity, preserving valid zeroes."""
    raw_values = np.asarray(raw_values, dtype=np.float32)
    valid = np.isfinite(raw_values) & (raw_values >= 0.0)
    if maximum_precipitation_mm is not None:
        if not np.isfinite(maximum_precipitation_mm) or maximum_precipitation_mm <= 0:
            raise ValueError("maximum_precipitation_mm must be finite and positive.")
        valid &= raw_values <= np.float32(maximum_precipitation_mm)
    return np.where(valid, raw_values, np.nan).astype(np.float32), valid


def _validate_config(config: ObservationSourceConfig) -> None:
    if config.source_type != "mrms_qpe":
        raise ValueError("MRMS QPE requires source_type='mrms_qpe'.")
    if config.representation is not ObservationKind.DENSE:
        raise ValueError("MRMS QPE must use the dense observation representation.")


def download_nearest_mrms_qpe(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
) -> MrmsQpeAsset:
    """Download or reuse the nearest causally available one-hour MRMS QPE."""
    _validate_config(config)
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
                "Downloading MRMS QPE requires the 's3fs' package."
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
    product = str(options.get("product", _DEFAULT_PRODUCT))
    object_key, observation_time, publication_time = find_nearest_product(
        filesystem,
        analysis_time_naive,
        product=product,
        before_minutes=config.assimilation_window.before_minutes,
        after_minutes=config.assimilation_window.after_minutes,
        availability_cutoff=availability_cutoff,
        require_publication_time=bool(options.get("require_publication_time", False)),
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
    quality_product = options.get("quality_product", _DEFAULT_QUALITY_PRODUCT)
    if quality_product:
        tolerance_seconds = int(options.get("quality_time_tolerance_seconds", 120))
        if tolerance_seconds < 0:
            raise ValueError("quality_time_tolerance_seconds must be non-negative.")
        tolerance_minutes = int(np.ceil(tolerance_seconds / 60.0))
        try:
            quality_object_key, quality_time, quality_publication_time = (
                find_nearest_product(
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
            )
            if abs((quality_time - observation_time).total_seconds()) > tolerance_seconds:
                raise FileNotFoundError(
                    "No temporally matching MRMS accumulation-quality product was found."
                )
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
                "No matching MRMS accumulation-quality product was available; "
                "using the configured default quality."
            )

    return MrmsQpeAsset(
        path=path,
        object_key=object_key,
        observation_time=observation_time,
        publication_time=publication_time,
        quality_path=quality_path,
        quality_object_key=quality_object_key,
        quality_time=quality_time,
        quality_publication_time=quality_publication_time,
    )


def find_local_mrms_qpe(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MrmsQpeAsset:
    """Find the nearest downloaded QPE and matching local quality grid."""
    _validate_config(config)
    directory = Path(directory)
    analysis_time = _as_utc_naive(analysis_time)
    start = analysis_time - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    end = analysis_time + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    product = str(config.options.get("product", _DEFAULT_PRODUCT))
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
            f"No downloaded MRMS QPE found in {directory} inside the configured window."
        )
    observation_time, path = min(
        candidates, key=lambda item: (abs(item[0] - analysis_time), item[0])
    )

    quality_path = None
    quality_time = None
    quality_product = config.options.get("quality_product", _DEFAULT_QUALITY_PRODUCT)
    if quality_product:
        quality_candidates: list[tuple[datetime, Path]] = []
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
        if quality_path is None and bool(config.options.get("quality_required", False)):
            raise FileNotFoundError(
                f"No matching MRMS QPE quality grid found in {directory}."
            )

    return MrmsQpeAsset(
        path=path,
        object_key=path.name,
        observation_time=observation_time,
        quality_path=quality_path,
        quality_object_key=quality_path.name if quality_path is not None else None,
        quality_time=quality_time,
    )


def mrms_qpe_asset_from_path(
    path: str | Path,
    config: ObservationSourceConfig,
) -> MrmsQpeAsset:
    """Build an explicit-path QPE asset and discover colocated quality data."""
    raw_path = Path(path)
    observation_time = mrms_time_from_path(raw_path)
    local = find_local_mrms_qpe(raw_path.parent, observation_time, config)
    return MrmsQpeAsset(
        path=raw_path,
        object_key=raw_path.name,
        observation_time=observation_time,
        quality_path=local.quality_path,
        quality_object_key=local.quality_object_key,
        quality_time=local.quality_time,
    )


def prepare_mrms_qpe_observations(
    asset: MrmsQpeAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
    weights_path: str | Path | None = None,
) -> DenseObservationSet:
    """Regrid one-hour QPE and normalize it for the model APCP channel."""
    _validate_config(config)
    if config.default_variance is None or config.default_variance <= 0.0:
        raise ValueError("MRMS QPE configuration must define positive default_variance.")
    if not asset.path.is_file():
        raise FileNotFoundError(f"MRMS QPE file does not exist: {asset.path}.")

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
            f"MRMS QPE time {observation_time} is outside the configured "
            f"assimilation window [{window_start}, {window_end}]."
        )

    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("MRMS QPE preparation requires 'xarray'.") from exc

    options = config.options
    raw_qpe, source_latitudes, source_longitudes = _read_grib(asset.path)
    maximum = options.get("maximum_precipitation_mm")
    qpe, source_valid = classify_qpe(
        raw_qpe,
        maximum_precipitation_mm=float(maximum) if maximum is not None else None,
    )
    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    source_longitudes = match_longitude_convention(
        source_longitudes, target_longitudes
    )
    method = str(options.get("regrid_method", "bilinear"))
    if weights_path is None:
        weights_path = Path("mrms_qpe_to_hrrr_weights.nc")
    weights_path = Path(weights_path)
    regridder = make_xesmf_regridder(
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
    regridded_qpe, valid_mask_2d = regrid_masked(
        qpe, source_valid, regridder, minimum_coverage=minimum_coverage
    )
    regridded_qpe = np.maximum(regridded_qpe, 0.0).astype(np.float32)

    quality_source = "configured_default"
    default_quality = float(options.get("default_quality", 1.0))
    if not 0.0 <= default_quality <= 1.0:
        raise ValueError("default_quality must be between zero and one.")
    quality = np.full(target_latitudes.shape, default_quality, dtype=np.float32)
    if asset.quality_path is not None:
        if not asset.quality_path.is_file():
            raise FileNotFoundError(
                f"MRMS QPE quality file does not exist: {asset.quality_path}."
            )
        raw_quality, quality_latitudes, quality_longitudes = _read_grib(
            asset.quality_path
        )
        quality_longitudes = match_longitude_convention(
            quality_longitudes, target_longitudes
        )
        quality_valid = (
            np.isfinite(raw_quality) & (raw_quality >= 0.0) & (raw_quality <= 1.0)
        )
        same_grid = (
            quality_latitudes.shape == source_latitudes.shape
            and np.allclose(quality_latitudes, source_latitudes, atol=1e-5)
            and np.allclose(quality_longitudes, source_longitudes, atol=1e-5)
        )
        quality_regridder: Any = regridder
        if not same_grid:
            quality_weights_path = weights_path.with_name(
                f"{weights_path.stem}_quality{weights_path.suffix}"
            )
            quality_regridder = make_xesmf_regridder(
                quality_latitudes,
                quality_longitudes,
                target_latitudes,
                target_longitudes,
                method=method,
                weights_path=quality_weights_path,
            )
        quality, quality_valid_target = regrid_masked(
            raw_quality,
            quality_valid,
            quality_regridder,
            minimum_coverage=minimum_coverage,
        )
        valid_mask_2d &= quality_valid_target
        quality_source = "RadarAccumulationQualityIndex"

    minimum_quality = float(options.get("minimum_quality", 0.0))
    if not 0.0 <= minimum_quality <= 1.0:
        raise ValueError("minimum_quality must be between zero and one.")
    valid_mask_2d &= np.isfinite(quality) & (quality >= minimum_quality)

    normalization_variable = str(options.get("normalization_variable", "APCP"))
    transformed = log_transform_array(regridded_qpe).astype(np.float32)
    with xr.open_dataset(normalization_path) as normalization_dataset:
        mean, standard_deviation = surface_normalization_stats(
            normalization_dataset, normalization_variable
        )
    normalized = (
        (transformed - np.float32(mean)) / np.float32(standard_deviation)
    ).astype(np.float32)
    normalized = np.where(valid_mask_2d, normalized, np.nan).astype(np.float32)

    quality_floor = float(options.get("quality_variance_floor", 0.1))
    if not 0.0 < quality_floor <= 1.0:
        raise ValueError("quality_variance_floor must be in (0, 1].")
    variances = (
        np.float32(config.default_variance)
        / np.maximum(quality, np.float32(quality_floor))
    ).astype(np.float32)
    variances = np.where(valid_mask_2d, variances, np.nan).astype(np.float32)

    accumulation_hours = float(options.get("accumulation_hours", 1.0))
    if not np.isfinite(accumulation_hours) or accumulation_hours <= 0.0:
        raise ValueError("accumulation_hours must be finite and positive.")
    accumulation_start = observation_time - timedelta(hours=accumulation_hours)
    age_minutes = (analysis_time_naive - observation_time).total_seconds() / 60.0
    values = normalized[np.newaxis, ..., np.newaxis]
    valid_mask = valid_mask_2d[np.newaxis, ..., np.newaxis]
    quality_array = np.where(valid_mask_2d, quality, np.nan)[
        np.newaxis, ..., np.newaxis
    ].astype(np.float32)
    variance_array = variances[np.newaxis, ..., np.newaxis]
    age_array = np.where(
        valid_mask,
        np.full(values.shape, np.float32(age_minutes), dtype=np.float32),
        np.nan,
    ).astype(np.float32)

    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis_time,
        observation_time=asset.observation_time,
        grid_id=str(options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "product": str(options.get("product", _DEFAULT_PRODUCT)),
            "quality_product": (
                str(options.get("quality_product", _DEFAULT_QUALITY_PRODUCT))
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
            "units": "mm",
            "transform": "log1p",
            "accumulation_hours": accumulation_hours,
            "accumulation_start": accumulation_start.isoformat() + "Z",
            "accumulation_end": observation_time.isoformat() + "Z",
            "normalization_file": str(normalization_path),
            "regrid_method": method,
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
    LOGGER.info("Saved prepared MRMS QPE observations to %s.", output_path)
    return observations
