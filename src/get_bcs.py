#!/usr/bin/env python3
"""
GFS Lateral Boundary Conditions Downloader
Downloads GFS GRIB2 files for lateral boundary conditions.
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import utils
from utils import setup_logging, create_output_directory, download_file_with_retry

# -------------------------------
# Configuration
# -------------------------------
class Config:
    """Configuration class for GFS data downloader."""
    
    # Base URLs
    GFS_BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
    GFS_CYCLE_DELAY_HOURS = 0
    
    # Retry settings
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # seconds
    TIMEOUT = 300    # seconds


# -------------------------------
# GFS Download Functions
# -------------------------------
def get_gfs_urls(
    year: str,
    month: str,
    day: str,
    hour: str,
    lead_hours: int,
    cycle_delay_hours: int = Config.GFS_CYCLE_DELAY_HOURS,
) -> List[Tuple[str, str]]:
    """Generate GFS download URLs and filenames for boundary conditions, skipping the 0th hour."""
    if cycle_delay_hours < 0:
        raise ValueError("GFS cycle delay hours must be non-negative.")

    urls = []
    requested_init = datetime(int(year), int(month), int(day), int(hour))
    cycle_hours = [0, 6, 12, 18]

    # Select the most recent synoptic cycle no later than the requested
    # initialization time minus the configured publication delay.
    available_time = requested_init - timedelta(hours=cycle_delay_hours)
    init_cycle = max(cycle for cycle in cycle_hours if cycle <= available_time.hour)
    init_dt = available_time.replace(
        hour=init_cycle,
        minute=0,
        second=0,
        microsecond=0,
    )
    init_date_str = init_dt.strftime("%Y%m%d")
    cycle_str = f"{init_cycle:02d}"

    # Offset forecast hours so downloaded files remain valid at the requested
    # initialization time and its subsequent forecast hours.
    start_forecast_hour = int(
        (requested_init - init_dt).total_seconds() // 3600
    )
    
    # Generate URLs for all forecast hours from start to start + lead_hours, skipping 0th hour
    for fh_ in range(1, lead_hours + 1):
        fh = fh_ + start_forecast_hour
        forecast_str = f"{fh:03d}"
        url = f"{Config.GFS_BASE_URL}/gfs.{init_date_str}/{cycle_str}/atmos/gfs.t{cycle_str}z.pgrb2.0p25.f{forecast_str}"
        
        # Calculate valid time for this forecast hour
        valid_dt = init_dt + timedelta(hours=fh)
        valid_str = valid_dt.strftime("%Y%m%d_%H")
        
        filename = f"gfs_{valid_str}.grib2"
        urls.append((url, filename))

        if fh_ == lead_hours:
            # if valid_dt is not a synoptic hour, also get the next synoptic hour file
            if valid_dt.hour not in cycle_hours:
                next_syn_hour = min([c for c in cycle_hours if c > valid_dt.hour], default=0)
                if next_syn_hour == 0:
                    next_syn_dt = valid_dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
                else:
                    next_syn_dt = valid_dt.replace(hour=next_syn_hour, minute=0, second=0, microsecond=0)
                
                next_fh = int((next_syn_dt - init_dt).total_seconds() // 3600)
                next_forecast_str = f"{next_fh:03d}"
                next_url = f"{Config.GFS_BASE_URL}/gfs.{init_date_str}/{cycle_str}/atmos/gfs.t{cycle_str}z.pgrb2.0p25.f{next_forecast_str}"
                next_valid_str = next_syn_dt.strftime("%Y%m%d_%H")
                next_filename = f"gfs_{next_valid_str}.grib2"
                urls.append((next_url, next_filename))
    
    return urls

def download_gfs_files(
    year: str,
    month: str,
    day: str,
    hour: str,
    lead_hours: int,
    output_dir: Path,
    cycle_delay_hours: int = Config.GFS_CYCLE_DELAY_HOURS,
) -> List[bool]:
    """Download GFS GRIB2 files for boundary conditions."""
    logger = logging.getLogger(__name__)
    
    if lead_hours == 0:
        logger.info(f"Downloading GFS data for {year}-{month}-{day} {hour}:00 UTC")
    else:
        logger.info(f"Downloading GFS boundary conditions: {year}-{month}-{day} {hour}:00 UTC + {lead_hours} hours")
    
    urls = get_gfs_urls(
        year,
        month,
        day,
        hour,
        lead_hours,
        cycle_delay_hours,
    )
    logging.info(f"Total files to download: {len(urls)}")
    for url in urls:
        logger.info(f"{url[0]} -> {url[1]}")
        
    results = []
    
    # Use ThreadPoolExecutor for multiple files
    with ThreadPoolExecutor(max_workers=4) as executor:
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
    
    logger.info(f"GFS downloads completed: {sum(results)}/{len(results)} successful")
    return results

# -------------------------------
# Main Functions
# -------------------------------
def download_gfs_data(
    datetime_str: str,
    lead_hours: int,
    base_dir: str = "./",
    cycle_delay_hours: int = Config.GFS_CYCLE_DELAY_HOURS,
) -> dict:
    """Download GFS boundary condition data for specified date and time."""
    logger = logging.getLogger(__name__)
    
    # Validate inputs
    init_datetime, year, month, day, hour = utils.validate_datetime(datetime_str)
    date_str = f"{year}{month}{day}/{hour}"
    
    # Create output directory
    output_dir = create_output_directory(base_dir, date_str)
    logger.info(f"Output directory: {output_dir}")
    
    results = {'gfs': []}
    
    # Download GFS data
    try:
        gfs_results = download_gfs_files(
            year,
            month,
            day,
            hour,
            lead_hours,
            output_dir,
            cycle_delay_hours,
        )
        results['gfs'] = gfs_results
    except Exception as e:
        logger.error(f"Error downloading GFS data: {e}")
        results['gfs'] = [False]
    
    return results

def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Download GFS lateral boundary conditions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python get_lbcs.py 2024-01-15T12 0    # Single file
  python get_lbcs.py 2024-01-15T12 24   # 24-hour boundary conditions
  python get_lbcs.py 2024-01-15T12 48 --base_dir /data/weather
  python get_lbcs.py 2024-01-15T12 36 --log_level DEBUG
        """
    )
    
    parser.add_argument('inittime',
                       help='Forecast initialization time in format YYYY-MM-DDTHH (e.g., "2024-05-06T23")')
    parser.add_argument('lead_hours', type=int, help='Lead time in hours for boundary conditions')
    parser.add_argument('--base_dir', default='./', help='Base directory for downloads (default: ./)')
    parser.add_argument(
        '--cycle_delay_hours',
        type=int,
        default=Config.GFS_CYCLE_DELAY_HOURS,
        help=(
            'Select the latest GFS cycle at or before initialization time '
            'minus this many hours (default: 0)'
        ),
    )
    parser.add_argument('--log_level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Set logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    
    # Validate lead_hours
    if args.lead_hours < 0:
        logger.error("Lead hours must be >= 0")
        sys.exit(1)
    if args.cycle_delay_hours < 0:
        logger.error("GFS cycle delay hours must be >= 0")
        sys.exit(1)
    
    try:
        # Download GFS data
        results = download_gfs_data(
            args.inittime,
            args.lead_hours,
            args.base_dir,
            args.cycle_delay_hours,
        )
        
        # Summary
        total_successful = sum(results['gfs'])
        total_attempted = len(results['gfs'])
        
        logger.info(f"Download summary: {total_successful}/{total_attempted} files successful")
        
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
