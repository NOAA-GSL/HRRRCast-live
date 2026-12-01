#!/usr/bin/env python3
"""Prepare raw observations for data assimilation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from observations import DEFAULT_OBSERVATION_CONFIG, ObservationPipelineConfig
from observations.sources import (
    GoesScanAsset,
    find_local_scan,
    prepare_goes_observations,
    satellite_from_path,
    scan_start_from_path,
)
import utils
from utils import setup_logging


LOGGER = logging.getLogger(__name__)


def prepare_observations(
    normalization_file: str | Path,
    inittime: str,
    *,
    hrrr_grid_file: str | Path,
    source_id: str = "goes_abi",
    base_dir: str | Path = ".",
    output_dir: str | Path = ".",
    config_path: str | Path = DEFAULT_OBSERVATION_CONFIG,
    raw_file: str | Path | None = None,
    weights_file: str | Path | None = None,
) -> Path:
    """Prepare a configured observation source on the HRRR grid."""
    analysis_time, year, month, day, hour = utils.validate_datetime(inittime)
    pipeline_config = ObservationPipelineConfig.load_json(config_path)
    source_config = pipeline_config.get_source(source_id)
    if source_config.source_type != "goes_abi":
        raise NotImplementedError(
            f"Preparation is not implemented for source type "
            f"{source_config.source_type!r}."
        )

    input_directory = Path(base_dir) / f"{year}{month}{day}" / hour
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

    prepared_directory = Path(output_dir) / f"{year}{month}{day}" / hour
    prepared_directory.mkdir(parents=True, exist_ok=True)
    output_path = prepared_directory / f"{source_id}_obs.npz"
    prepare_goes_observations(
        asset=asset,
        analysis_time=analysis_time,
        hrrr_grid_path=hrrr_grid_file,
        normalization_path=normalization_file,
        output_path=output_path,
        config=source_config,
        weights_path=weights_file,
    )
    LOGGER.info("Prepared observations available at %s", output_path)
    return output_path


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
        default="goes_abi",
        help="Observation source ID from the configuration.",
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
        help="Optional explicit raw GOES NetCDF file.",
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
        source_id=args.source,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        raw_file=args.raw_file,
        weights_file=args.weights_file,
    )


if __name__ == "__main__":
    main()
