#!/usr/bin/env python3
"""Download raw observations selected by the observation configuration."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from observations import DEFAULT_OBSERVATION_CONFIG, ObservationPipelineConfig
from observations.sources import download_nearest_mrms, download_nearest_scan
import utils
from utils import setup_logging


LOGGER = logging.getLogger(__name__)


def download_observations(
    inittime: str,
    *,
    source_id: str = "goes_abi",
    base_dir: str | Path = ".",
    config_path: str | Path = DEFAULT_OBSERVATION_CONFIG,
):
    """Download the configured raw observation nearest to an analysis time."""
    analysis_time, year, month, day, hour = utils.validate_datetime(inittime)
    pipeline_config = ObservationPipelineConfig.load_json(config_path)
    source_config = pipeline_config.get_source(source_id)
    output_directory = Path(base_dir) / f"{year}{month}{day}" / hour
    if source_config.source_type == "goes_abi":
        asset = download_nearest_scan(
            analysis_time,
            output_directory,
            source_config,
        )
    elif source_config.source_type == "mrms":
        asset = download_nearest_mrms(
            analysis_time,
            output_directory,
            source_config,
        )
    else:
        raise NotImplementedError(
            f"Raw retrieval is not implemented for source type "
            f"{source_config.source_type!r}."
        )
    LOGGER.info("%s observation available at %s", source_id, asset.path)
    return asset


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the nearest configured observation for data assimilation."
    )
    parser.add_argument(
        "inittime",
        help="Analysis time in YYYY-MM-DDTHH format.",
    )
    parser.add_argument(
        "--source",
        default="goes_abi",
        help="Observation source ID from the configuration.",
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
        source_id=args.source,
        base_dir=args.base_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
