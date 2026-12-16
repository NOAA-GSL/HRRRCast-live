#!/usr/bin/env python3
"""Download raw observations selected by the observation configuration."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from observations import (
    DEFAULT_OBSERVATION_CONFIG,
    ObservationPipelineConfig,
    ObservationSourceConfig,
)
from observations.sources import (
    AscatAuthenticationError,
    AscatAvailabilityError,
    GoesWindsAvailabilityError,
    MadisAcarsAvailabilityError,
    MadisMesonetAvailabilityError,
    MadisProfilerAvailabilityError,
    MadisMaritimeAvailabilityError,
    MetarAvailabilityError,
    MadisRadiosondeAvailabilityError,
    NdbcAvailabilityError,
    NexradVwpAvailabilityError,
    download_madis_acars,
    download_madis_profiler,
    download_madis_maritime,
    download_ascat_observations,
    download_metar_reports,
    download_goes_winds,
    download_madis_radiosondes,
    download_madis_mesonet,
    download_ndbc_observations,
    download_nexrad_vwp,
    download_nearest_mrms,
    download_nearest_mrms_qpe,
    download_nearest_scan,
)
import utils
from utils import setup_logging


LOGGER = logging.getLogger(__name__)


def _download_source(analysis_time, output_directory, source_config):
    """Download one configured observation source."""
    if source_config.source_type == "goes_abi":
        return download_nearest_scan(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "goes_winds":
        return download_goes_winds(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "mrms":
        return download_nearest_mrms(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "mrms_qpe":
        return download_nearest_mrms_qpe(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "awc_metar":
        return download_metar_reports(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "madis_raob":
        return download_madis_radiosondes(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "madis_mesonet":
        return download_madis_mesonet(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "madis_acars":
        return download_madis_acars(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "madis_profiler":
        return download_madis_profiler(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "madis_maritime":
        return download_madis_maritime(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type == "ascat":
        return download_ascat_observations(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type in {"ndbc", "ndbc_buoy"}:
        return download_ndbc_observations(
            analysis_time,
            output_directory,
            source_config,
        )
    if source_config.source_type in {"nexrad_vwp", "nexrad_vad"}:
        return download_nexrad_vwp(
            analysis_time,
            output_directory,
            source_config,
        )
    raise NotImplementedError(
        f"Raw retrieval is not implemented for source type "
        f"{source_config.source_type!r}."
    )


def _selected_sources(
    pipeline_config: ObservationPipelineConfig,
    source_ids: Sequence[str] | None,
) -> tuple[ObservationSourceConfig, ...]:
    """Resolve explicit source IDs or all enabled sources in config order."""
    if source_ids is None:
        return pipeline_config.enabled_sources
    return tuple(pipeline_config.get_source(source_id) for source_id in source_ids)


def download_observations(
    inittime: str,
    *,
    source_ids: Sequence[str] | None = None,
    base_dir: str | Path = ".",
    config_path: str | Path = DEFAULT_OBSERVATION_CONFIG,
) -> dict[str, object]:
    """Download selected sources, or every enabled source by default."""
    analysis_time, year, month, day, hour = utils.validate_datetime(inittime)
    pipeline_config = ObservationPipelineConfig.load_json(config_path)
    output_directory = Path(base_dir) / f"{year}{month}{day}" / hour
    selected_sources = _selected_sources(pipeline_config, source_ids)
    if not selected_sources:
        LOGGER.warning("No observation sources are enabled or selected.")
        return {}

    assets = {}
    for source_config in selected_sources:
        LOGGER.info(
            "Downloading %s observation for %s",
            source_config.source_id,
            analysis_time.isoformat(),
        )
        try:
            asset = _download_source(
                analysis_time, output_directory, source_config
            )
        except Exception as exc:
            if source_config.required or source_ids is not None:
                raise
            if isinstance(
                exc,
                (
                    MetarAvailabilityError,
                    MadisRadiosondeAvailabilityError,
                    MadisMesonetAvailabilityError,
                    MadisAcarsAvailabilityError,
                    MadisProfilerAvailabilityError,
                    MadisMaritimeAvailabilityError,
                    AscatAuthenticationError,
                    AscatAvailabilityError,
                    GoesWindsAvailabilityError,
                    NdbcAvailabilityError,
                    NexradVwpAvailabilityError,
                ),
            ):
                LOGGER.warning(
                    "Skipping optional observation source %s: %s",
                    source_config.source_id,
                    exc,
                )
                continue
            LOGGER.warning(
                "Skipping optional observation source %s after retrieval failed.",
                source_config.source_id,
                exc_info=True,
            )
            continue
        assets[source_config.source_id] = asset
        asset_paths = tuple(getattr(asset, "paths", ()))
        if asset_paths:
            LOGGER.info(
                "%s observation available in %d raw file(s): %s",
                source_config.source_id,
                len(asset_paths),
                ", ".join(str(path) for path in asset_paths),
            )
        else:
            LOGGER.info(
                "%s observation available at %s",
                source_config.source_id,
                asset.path,
            )
    return assets


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download configured observations for data assimilation."
    )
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
            "By default, every enabled source is downloaded."
        ),
    )
    parser.add_argument(
        "--base_dir",
        default=".",
        help="Base directory for downloaded observations.",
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
    download_observations(
        args.inittime,
        source_ids=args.sources,
        base_dir=args.base_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
