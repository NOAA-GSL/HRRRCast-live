#!/usr/bin/env python3
"""Download HRRRCast/HRRR GRIB2 initial-condition backgrounds."""

import argparse
import logging
import sys
from datetime import timedelta
from pathlib import Path
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import utils
from utils import setup_logging, create_output_directory, download_file_with_retry

# -------------------------------
# Configuration
# -------------------------------
class Config:
    """Configuration for HRRRCast and HRRR downloads."""
    
    # Base URLs
    HRRR_BASE_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
    HRRRCAST_BASE_URL = "https://noaa-gsl-experimental-pds.s3.amazonaws.com/HRRRCast"
    
    # File types (forecast hour is appended when constructing the URL)
    HRRR_FILE_TYPES = {
        'pressure': 'wrfprs',
        'surface': 'wrfsfc'
    }
    
    # Retry settings
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # seconds
    TIMEOUT = 300    # seconds


# -------------------------------
# HRRRCast/HRRR Download Functions
# -------------------------------
def get_hrrr_urls(year: str, month: str, day: str, hour: str,
                  forecast_hour: int = 0, output_date: Optional[str] = None,
                  output_hour: Optional[str] = None) -> List[Tuple[str, str]]:
    """Generate HRRR URLs and filenames for an analysis or forecast hour."""
    urls = []
    date_str = f"{year}{month}{day}"
    output_date = output_date or date_str
    output_hour = output_hour or hour
    
    for file_type, file_prefix in Config.HRRR_FILE_TYPES.items():
        file_suffix = f"{file_prefix}f{forecast_hour:02d}.grib2"
        url = f"{Config.HRRR_BASE_URL}/hrrr.{date_str}/conus/hrrr.t{hour}z.{file_suffix}"
        filename = f"hrrr_{output_date}_{output_hour}_{file_type}.grib2"
        urls.append((url, filename))
    
    return urls


def get_hrrrcast_url(year: str, month: str, day: str, hour: str,
                     forecast_hour: int = 1, output_date: Optional[str] = None,
                     output_hour: Optional[str] = None) -> Tuple[str, str]:
    """Generate the URL and local name for one combined HRRRCast member file."""
    date_str = f"{year}{month}{day}"
    output_date = output_date or date_str
    output_hour = output_hour or hour
    remote_name = f"hrrrcast.m00.t{hour}z.pgrb2.f{forecast_hour:02d}"
    url = f"{Config.HRRRCAST_BASE_URL}/{date_str}/{hour}/{remote_name}"
    filename = f"hrrrcast_{output_date}_{output_hour}_f{forecast_hour:02d}.grib2"
    return url, filename


def download_hrrrcast_file(year: str, month: str, day: str, hour: str,
                           output_dir: Path, forecast_hour: int = 1,
                           output_date: Optional[str] = None,
                           output_hour: Optional[str] = None) -> bool:
    """Download one combined HRRRCast deterministic-member GRIB2 file."""
    logger = logging.getLogger(__name__)
    url, filename = get_hrrrcast_url(
        year, month, day, hour, forecast_hour, output_date, output_hour
    )
    result = download_file_with_retry(
        url, str(output_dir / filename), log_progress=False
    )
    if result:
        logger.info(
            "Found remote HRRRCast m00 f%02d background from the "
            "%s-%s-%s %s:00 UTC cycle: %s",
            forecast_hour, year, month, day, hour, filename,
        )
    else:
        (output_dir / filename).unlink(missing_ok=True)
    return result


def copy_local_hrrrcast_f01(source_dt, local_base_dir: str,
                            output_dir: Path, output_date: str,
                            output_hour: str,
                            forecast_hour: int = 1) -> bool:
    """Link a local HRRRCast m00 forecast into the IC directory."""
    logger = logging.getLogger(__name__)
    source_date = source_dt.strftime('%Y%m%d')
    source_hour = source_dt.strftime('%H')
    source = (
        Path(local_base_dir)
        / source_date
        / source_hour
        / f"hrrrcast.m00.t{source_hour}z.pgrb2.f{forecast_hour:02d}"
    )
    _, destination_name = get_hrrrcast_url(
        source_dt.strftime('%Y'),
        source_dt.strftime('%m'),
        source_dt.strftime('%d'),
        source_hour,
        forecast_hour=forecast_hour,
        output_date=output_date,
        output_hour=output_hour,
    )
    destination = output_dir / destination_name
    temporary = destination.with_suffix(f"{destination.suffix}.part")

    if not source.is_file() or source.stat().st_size == 0:
        logger.debug(f"Local HRRRCast background not found: {source}")
        return False

    try:
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(source.resolve())
        temporary.replace(destination)
        logger.info(f"Found local HRRRCast background: {source} -> {destination}")
        return True
    except OSError as e:
        temporary.unlink(missing_ok=True)
        logger.warning(f"Failed to link local HRRRCast background {source}: {e}")
        return False


def download_hrrr_files(year: str, month: str, day: str, hour: str,
                        output_dir: Path, forecast_hour: int = 0,
                        output_date: Optional[str] = None,
                        output_hour: Optional[str] = None) -> List[bool]:
    """Download HRRR GRIB2 files."""
    logger = logging.getLogger(__name__)
    data_kind = "analysis" if forecast_hour == 0 else f"f{forecast_hour:02d} forecast"
    logger.info(
        f"Downloading HRRR {data_kind} from the {year}-{month}-{day} "
        f"{hour}:00 UTC cycle"
    )
    
    urls = get_hrrr_urls(
        year, month, day, hour, forecast_hour, output_date, output_hour
    )
    results = []
    
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_to_url = {
            executor.submit(download_file_with_retry, url, str(output_dir / filename)): (url, filename)
            for url, filename in urls
        }
        
        for future in as_completed(future_to_url):
            url, filename = future_to_url[future]
            try:
                result = future.result()
                results.append(result)
                if result:
                    logger.info(f"Downloaded: {filename}")
            except Exception as e:
                logger.error(f"Error downloading {filename}: {e}")
                results.append(False)
    
    logger.info(f"HRRR downloads completed: {sum(results)}/{len(results)} successful")
    return results

# -------------------------------
# Main Functions
# -------------------------------
def download_hrrr_data(datetime_str: str, base_dir: str = "{DATAROOT}/",
                       forecast_background: bool = False,
                       hrrrcast_lookback_hours: int = 6,
                       local_hrrrcast_dir: Optional[str] = None) -> dict:
    """Download an analysis or a forecast background valid at initialization.

    Forecast backgrounds search local and remote HRRRCast cycles from t-1
    through the configured lookback limit, using the corresponding forecast
    lead so every candidate is valid at t. HRRR pressure/surface f01 files are
    the final fallback.
    """
    logger = logging.getLogger(__name__)

    if hrrrcast_lookback_hours < 1:
        raise ValueError("hrrrcast_lookback_hours must be at least 1")
    
    # Validate inputs
    init_datetime, year, month, day, hour = utils.validate_datetime(datetime_str)
    date_str = f"{year}{month}{day}/{hour}"
    
    # Create output directory
    output_dir = create_output_directory(base_dir, date_str)
    logger.info(f"Output directory: {output_dir}")
    
    results = {
        'hrrr': [],
        'hrrrcast': [],
        'hrrrcast_forecast_hour': None,
        'hrrrcast_origin': None,
        'source': None,
        'prev_hour_surface_f01': False,
        'prev_hour_pressure_f01': False,
    }
    
    # Download the preferred background source.
    try:
        source_dt = init_datetime - timedelta(hours=1) if forecast_background else init_datetime
        source_year = source_dt.strftime('%Y')
        source_month = source_dt.strftime('%m')
        source_day = source_dt.strftime('%d')
        source_hour = source_dt.strftime('%H')
        forecast_hour = 1 if forecast_background else 0

        if forecast_background:
            hrrrcast_result = False
            for lead_hour in range(1, hrrrcast_lookback_hours + 1):
                candidate_dt = init_datetime - timedelta(hours=lead_hour)
                hrrrcast_result = copy_local_hrrrcast_f01(
                    candidate_dt,
                    local_hrrrcast_dir or base_dir,
                    output_dir,
                    f"{year}{month}{day}",
                    hour,
                    forecast_hour=lead_hour,
                )
                origin = 'local'
                if not hrrrcast_result:
                    hrrrcast_result = download_hrrrcast_file(
                        candidate_dt.strftime('%Y'),
                        candidate_dt.strftime('%m'),
                        candidate_dt.strftime('%d'),
                        candidate_dt.strftime('%H'),
                        output_dir,
                        forecast_hour=lead_hour,
                        output_date=f"{year}{month}{day}",
                        output_hour=hour,
                    )
                    origin = 'remote'
                if hrrrcast_result:
                    results['hrrrcast'] = [True]
                    results['hrrrcast_forecast_hour'] = lead_hour
                    results['hrrrcast_origin'] = origin
                    break
        else:
            hrrrcast_result = False

        if hrrrcast_result:
            results['source'] = 'hrrrcast'
            logger.info(
                "Using %s HRRRCast m00 f%02d as the forecast background",
                results['hrrrcast_origin'],
                results['hrrrcast_forecast_hour'],
            )
        else:
            if forecast_background:
                logger.warning(
                    "No HRRRCast background was available within %d hours; "
                    "falling back to HRRR f01",
                    hrrrcast_lookback_hours,
                )

        if not hrrrcast_result:
            hrrr_results = download_hrrr_files(
                source_year, source_month, source_day, source_hour, output_dir,
                forecast_hour=forecast_hour,
                output_date=f"{year}{month}{day}",
                output_hour=hour
            )
            results['hrrr'] = hrrr_results
            if all(hrrr_results):
                results['source'] = 'hrrr'
    except Exception as e:
        logger.error(f"Error downloading background data: {e}")
        if not results['hrrr'] and not results['hrrrcast']:
            results['hrrr'] = [False, False]

    # Analysis APCP is replaced downstream with the previous cycle's f01 APCP.
    # In forecast-background mode the main file is already valid at initialization.
    if not forecast_background:

        # Also download previous hour cycle's 1h surface forecast (wrfsfcf01.grib2)
        try:
            prev_cycle_dt = init_datetime - timedelta(hours=1)
            _, prev_year, prev_month, prev_day, prev_hour = utils.validate_datetime(prev_cycle_dt.strftime('%Y-%m-%dT%H'))
            # Keep file naming with original cycle timestamp but store in current output_dir
            prev_cycle_date = f"{prev_year}{prev_month}{prev_day}"
            prev_url = f"{Config.HRRR_BASE_URL}/hrrr.{prev_cycle_date}/conus/hrrr.t{prev_hour}z.wrfsfcf01.grib2"
            prev_filename = f"hrrr_{prev_cycle_date}_{prev_hour}_surface_f01.grib2"
            prev_path = output_dir / prev_filename
            if not prev_path.exists():
                logger.info(f"Downloading previous hour surface 1h forecast (APCP source) into current directory from {prev_url}")
                results['prev_hour_surface_f01'] = download_file_with_retry(prev_url, str(prev_path))
            else:
                logger.info(f"Previous hour surface 1h forecast already present in current directory: {prev_path}")
                results['prev_hour_surface_f01'] = True
        except Exception as e:
            logger.error(f"Failed downloading previous hour surface f01 file: {e}")
            results['prev_hour_surface_f01'] = False

        # Also download previous hour cycle's 1h pressure level forecast (wrfprsf01.grib2) for VVEL
        try:
            prev_cycle_dt = init_datetime - timedelta(hours=1)
            _, prev_year, prev_month, prev_day, prev_hour = utils.validate_datetime(prev_cycle_dt.strftime('%Y-%m-%dT%H'))
            # Keep file naming with original cycle timestamp but store in current output_dir
            prev_cycle_date = f"{prev_year}{prev_month}{prev_day}"
            prev_prs_url = f"{Config.HRRR_BASE_URL}/hrrr.{prev_cycle_date}/conus/hrrr.t{prev_hour}z.wrfprsf01.grib2"
            prev_prs_filename = f"hrrr_{prev_cycle_date}_{prev_hour}_pressure_f01.grib2"
            prev_prs_path = output_dir / prev_prs_filename
            if not prev_prs_path.exists():
                logger.info(f"Downloading previous hour pressure 1h forecast (VVEL source) into current directory from {prev_prs_url}")
                results['prev_hour_pressure_f01'] = download_file_with_retry(prev_prs_url, str(prev_prs_path))
            else:
                logger.info(f"Previous hour pressure 1h forecast already present in current directory: {prev_prs_path}")
                results['prev_hour_pressure_f01'] = True
        except Exception as e:
            logger.error(f"Failed downloading previous hour pressure f01 file: {e}")
            results['prev_hour_pressure_f01'] = False
    
    return results

def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Download HRRRCast/HRRR initial conditions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python get_ics.py 2024-01-15T12
  python get_ics.py 2024-01-15T12 --forecast-background
  python get_ics.py 2024-01-15T12 --base_dir /data/weather
  python get_ics.py 2024-01-15T12 --log_level DEBUG
        """
    )
    
    parser.add_argument('inittime',
                       help='Forecast initialization time in format YYYY-MM-DDTHH (e.g., "2024-05-06T23")')
    parser.add_argument('--base_dir', default='./', help='Base directory for downloads (default: ./)')
    parser.add_argument('--forecast-background', '--forecast_background', action='store_true',
                       help='Prefer a recent HRRRCast background, with HRRR f01 fallback')
    parser.add_argument(
        '--hrrrcast-lookback-hours', type=int, default=6, metavar='HOURS',
        help='Oldest HRRRCast cycle to try for a forecast background (default: 6)',
    )
    parser.add_argument(
        '--local-hrrrcast-dir', '--local_hrrrcast_dir', default=None, metavar='DIR',
        help='Local HRRRCast cycle archive to check first (default: base_dir)',
    )
    parser.add_argument('--log_level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Set logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    
    try:
        # Download the preferred background source.
        results = download_hrrr_data(
            args.inittime,
            args.base_dir,
            args.forecast_background,
            args.hrrrcast_lookback_hours,
            args.local_hrrrcast_dir,
        )
        
        # Summary
        if args.forecast_background and results['source'] == 'hrrrcast':
            download_results = results['hrrrcast']
        elif args.forecast_background and results['source'] == 'hrrr':
            download_results = results['hrrr']
        else:
            download_results = (
                results['hrrr']
                + [results['prev_hour_surface_f01'], results['prev_hour_pressure_f01']]
            )
        total_successful = sum(download_results)
        total_attempted = len(download_results)

        logger.info(f"Download summary: {total_successful}/{total_attempted} files successful")
        if results['source']:
            logger.info(f"Selected background source: {results['source'].upper()}")

        if total_successful == 0:
            logger.error("No files were downloaded successfully")
            sys.exit(1)
        elif total_successful < total_attempted:
            logger.warning("Some downloads failed")
            sys.exit(2)
        else:
            logger.info("All downloads completed successfully")
            sys.exit(0)
            
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)

# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    main()
