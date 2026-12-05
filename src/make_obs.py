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
)
from observations.sources import (
    GoesScanAsset,
    MrmsAsset,
    find_local_metar,
    find_local_mrms,
    find_local_scan,
    metar_asset_from_path,
    mrms_time_from_path,
    prepare_goes_observations,
    prepare_metar_observations,
    prepare_mrms_observations,
    satellite_from_path,
    scan_start_from_path,
)
import utils
from utils import setup_logging


LOGGER = logging.getLogger(__name__)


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
    hrrr_grid_file: str | Path,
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
            hrrr_grid_path=hrrr_grid_file,
            normalization_path=normalization_file,
            output_path=output_path,
            config=source_config,
            weights_path=weights_file,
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
            hrrr_grid_path=hrrr_grid_file,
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
            hrrr_grid_path=hrrr_grid_file,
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
    hrrr_grid_file: str | Path,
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
        try:
            _prepare_source(
                source_config=source_config,
                analysis_time=analysis_time,
                input_directory=input_directory,
                output_path=output_path,
                hrrr_grid_file=hrrr_grid_file,
                normalization_file=normalization_file,
                raw_file=raw_file,
                weights_file=weights_file,
            )
        except Exception:
            if source_config.required or source_ids is not None:
                raise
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
        "--hrrr_grid_file",
        required=True,
        help="HRRR GRIB2 or NPZ file providing the target latitude/longitude grid.",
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
        hrrr_grid_file=args.hrrr_grid_file,
        source_ids=args.sources,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        raw_file=args.raw_file,
        weights_file=args.weights_file,
    )


if __name__ == "__main__":
    main()
