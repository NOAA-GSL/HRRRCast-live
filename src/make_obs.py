#!/usr/bin/env python3
"""Prepare raw observations for data assimilation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from observations import (
    DEFAULT_OBSERVATION_CONFIG,
    ObservationPipelineConfig,
    ObservationSourceConfig,
    find_hrrr_grid_file,
)
from observations.sources import (
    AscatAvailabilityError,
    MadisAcarsAvailabilityError,
    MadisRadiosondeAvailabilityError,
    NdbcAvailabilityError,
    ascat_asset_from_path,
    GoesScanAsset,
    find_local_goes_winds,
    MrmsAsset,
    find_local_madis_acars,
    find_local_madis_profiler,
    find_local_madis_maritime,
    find_local_ascat_observations,
    find_local_madis_radiosondes,
    find_local_madis_mesonet,
    find_local_ndbc_observations,
    find_local_vwp,
    find_local_metar,
    find_local_mrms,
    find_local_mrms_qpe,
    find_local_scan,
    metar_asset_from_path,
    goes_winds_asset_from_path,
    madis_radiosonde_asset_from_path,
    madis_mesonet_asset_from_path,
    madis_acars_asset_from_path,
    madis_profiler_asset_from_path,
    madis_maritime_asset_from_path,
    ndbc_asset_from_path,
    vwp_asset_from_path,
    mrms_time_from_path,
    mrms_qpe_asset_from_path,
    prepare_goes_observations,
    prepare_goes_winds_observations,
    prepare_metar_observations,
    prepare_madis_radiosonde_observations,
    prepare_madis_mesonet_observations,
    prepare_madis_acars_observations,
    prepare_madis_profiler_observations,
    prepare_madis_maritime_observations,
    prepare_ascat_observations,
    prepare_ndbc_observations,
    prepare_nexrad_vwp_observations,
    prepare_mrms_observations,
    prepare_mrms_qpe_observations,
    satellite_from_path,
    scan_start_from_path,
)
import utils
from utils import setup_logging


LOGGER = logging.getLogger(__name__)

_DEFAULT_REGRID_WEIGHTS = {
    "goes_abi": "goes_to_hrrr_weights.nc",
    "mrms": "mrms_to_hrrr_weights.nc",
    "mrms_qpe": "mrms_qpe_to_hrrr_weights.nc",
}


def _selected_sources(
    pipeline_config: ObservationPipelineConfig,
    source_ids: Sequence[str] | None,
) -> tuple[ObservationSourceConfig, ...]:
    """Resolve explicit source IDs or all enabled sources in config order."""
    if source_ids is None:
        return pipeline_config.enabled_sources
    return tuple(pipeline_config.get_source(source_id) for source_id in source_ids)


def _prepare_source(
    *,
    source_config: ObservationSourceConfig,
    analysis_time,
    input_directory: Path,
    output_path: Path,
    hrrr_grid_path: str | Path,
    normalization_file: str | Path,
    raw_file: str | Path | None,
    weights_file: str | Path | None,
) -> None:
    """Prepare one configured source on the HRRR grid."""
    if source_config.source_type == "goes_abi":
        if raw_file is None:
            asset = find_local_scan(input_directory, analysis_time, source_config)
        else:
            raw_path = Path(raw_file)
            asset = GoesScanAsset(
                path=raw_path,
                object_key=raw_path.name,
                scan_time=scan_start_from_path(raw_path),
                satellite=satellite_from_path(raw_path),
            )
        prepare_goes_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
            weights_path=weights_file,
        )
        return

    if source_config.source_type == "goes_winds":
        asset = (
            find_local_goes_winds(input_directory, analysis_time, source_config)
            if raw_file is None
            else goes_winds_asset_from_path(raw_file)
        )
        prepare_goes_winds_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "mrms":
        if raw_file is None:
            mrms_asset = find_local_mrms(
                input_directory, analysis_time, source_config
            )
        else:
            raw_path = Path(raw_file)
            local_asset = find_local_mrms(
                raw_path.parent, analysis_time, source_config
            )
            mrms_asset = MrmsAsset(
                path=raw_path,
                object_key=raw_path.name,
                observation_time=mrms_time_from_path(raw_path),
                quality_path=local_asset.quality_path,
                quality_object_key=local_asset.quality_object_key,
                quality_time=local_asset.quality_time,
            )
        prepare_mrms_observations(
            asset=mrms_asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
            weights_path=weights_file,
        )
        return

    if source_config.source_type == "mrms_qpe":
        asset = (
            find_local_mrms_qpe(input_directory, analysis_time, source_config)
            if raw_file is None
            else mrms_qpe_asset_from_path(raw_file, source_config)
        )
        prepare_mrms_qpe_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
            weights_path=weights_file,
        )
        return

    if source_config.source_type == "awc_metar":
        asset = (
            find_local_metar(input_directory, analysis_time, source_config)
            if raw_file is None
            else metar_asset_from_path(raw_file)
        )
        prepare_metar_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "madis_raob":
        asset = (
            find_local_madis_radiosondes(
                input_directory, analysis_time, source_config
            )
            if raw_file is None
            else madis_radiosonde_asset_from_path(raw_file)
        )
        prepare_madis_radiosonde_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "madis_mesonet":
        asset = (
            find_local_madis_mesonet(input_directory, analysis_time, source_config)
            if raw_file is None
            else madis_mesonet_asset_from_path(raw_file)
        )
        prepare_madis_mesonet_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "madis_acars":
        asset = (
            find_local_madis_acars(input_directory, analysis_time, source_config)
            if raw_file is None
            else madis_acars_asset_from_path(raw_file)
        )
        prepare_madis_acars_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "madis_profiler":
        asset = (
            find_local_madis_profiler(input_directory, analysis_time, source_config)
            if raw_file is None
            else madis_profiler_asset_from_path(raw_file)
        )
        prepare_madis_profiler_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "madis_maritime":
        asset = (
            find_local_madis_maritime(input_directory, analysis_time, source_config)
            if raw_file is None
            else madis_maritime_asset_from_path(raw_file)
        )
        prepare_madis_maritime_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type == "ascat":
        asset = (
            find_local_ascat_observations(input_directory, analysis_time, source_config)
            if raw_file is None
            else ascat_asset_from_path(raw_file)
        )
        prepare_ascat_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type in {"ndbc", "ndbc_buoy"}:
        asset = (
            find_local_ndbc_observations(input_directory, analysis_time, source_config)
            if raw_file is None
            else ndbc_asset_from_path(raw_file)
        )
        prepare_ndbc_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    if source_config.source_type in {"nexrad_vwp", "nexrad_vad"}:
        asset = (
            find_local_vwp(input_directory, analysis_time, source_config)
            if raw_file is None
            else vwp_asset_from_path(raw_file)
        )
        prepare_nexrad_vwp_observations(
            asset=asset,
            analysis_time=analysis_time,
            hrrr_grid_path=hrrr_grid_path,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
        )
        return

    raise NotImplementedError(
        f"Preparation is not implemented for source type "
        f"{source_config.source_type!r}."
    )


def prepare_observations(
    normalization_file: str | Path,
    inittime: str,
    *,
    source_ids: Sequence[str] | None = None,
    base_dir: str | Path = ".",
    output_dir: str | Path = ".",
    config_path: str | Path = DEFAULT_OBSERVATION_CONFIG,
    raw_file: str | Path | None = None,
    weights_file: str | Path | None = None,
) -> dict[str, Path]:
    """Prepare selected sources, or every enabled source by default."""
    analysis_time, year, month, day, hour = utils.validate_datetime(inittime)
    pipeline_config = ObservationPipelineConfig.load_json(config_path)
    selected_sources = _selected_sources(pipeline_config, source_ids)
    if not selected_sources:
        LOGGER.warning("No observation sources are enabled or selected.")
        return {}
    hrrr_grid_path = find_hrrr_grid_file(base_dir, analysis_time)
    LOGGER.info("Using IC grid definition from %s", hrrr_grid_path)
    if len(selected_sources) != 1 and (
        raw_file is not None or weights_file is not None
    ):
        raise ValueError(
            "--raw_file and --weights_file require exactly one selected source."
        )

    input_directory = Path(base_dir) / f"{year}{month}{day}" / hour
    prepared_directory = Path(output_dir) / f"{year}{month}{day}" / hour
    prepared_directory.mkdir(parents=True, exist_ok=True)

    output_paths = {}
    for source_config in selected_sources:
        LOGGER.info(
            "Preparing %s observation for %s",
            source_config.source_id,
            analysis_time.isoformat(),
        )
        output_path = prepared_directory / f"{source_config.source_id}_obs.npz"
        source_weights_file = weights_file
        if source_weights_file is None:
            weights_name = _DEFAULT_REGRID_WEIGHTS.get(source_config.source_type)
            if weights_name is not None:
                source_weights_file = Path(output_dir) / weights_name
        try:
            _prepare_source(
                source_config=source_config,
                analysis_time=analysis_time,
                input_directory=input_directory,
                output_path=output_path,
                hrrr_grid_path=hrrr_grid_path,
                normalization_file=normalization_file,
                raw_file=raw_file,
                weights_file=source_weights_file,
            )
        except (
            AscatAvailabilityError,
            MadisAcarsAvailabilityError,
            MadisRadiosondeAvailabilityError,
            NdbcAvailabilityError,
        ) as exc:
            if source_config.required or source_ids is not None:
                raise
            output_path.unlink(missing_ok=True)
            LOGGER.warning(
                "Skipping optional observation source %s: %s",
                source_config.source_id,
                exc,
            )
            continue
        except Exception:
            if source_config.required or source_ids is not None:
                raise
            output_path.unlink(missing_ok=True)
            LOGGER.warning(
                "Skipping optional observation source %s after preparation failed.",
                source_config.source_id,
                exc_info=True,
            )
            continue
        output_paths[source_config.source_id] = output_path
        LOGGER.info(
            "%s prepared observations available at %s",
            source_config.source_id,
            output_path,
        )
    return output_paths


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regrid and normalize observations for data assimilation."
    )
    parser.add_argument("norm_file", help="Training normalization NetCDF file.")
    parser.add_argument(
        "inittime",
        help="Analysis time in YYYY-MM-DDTHH format.",
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help=(
            "Observation source ID from the configuration. May be repeated. "
            "By default, every enabled source is prepared."
        ),
    )
    parser.add_argument(
        "--base_dir",
        default=".",
        help="Base directory containing downloaded observations.",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Base directory for prepared observation NPZ files.",
    )
    parser.add_argument(
        "--raw_file",
        default=None,
        help="Optional explicit raw observation file.",
    )
    parser.add_argument(
        "--weights_file",
        default=None,
        help="Optional reusable xESMF weight file.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_OBSERVATION_CONFIG),
        help="Observation configuration JSON.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    setup_logging(args.log_level)
    prepare_observations(
        args.norm_file,
        args.inittime,
        source_ids=args.sources,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        raw_file=args.raw_file,
        weights_file=args.weights_file,
    )


if __name__ == "__main__":
    main()
