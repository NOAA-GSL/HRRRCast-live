"""Official NOAA NDBC surface observations for HRRR point assimilation.

Station metadata are obtained from the NDBC active-stations feed and standard
meteorological observations from the public ``realtime2`` feed, with yearly
historical-file fallback for analysis times outside its retention period.
Retrieval writes a self-describing JSON cache atomically. Preparation selects
the nearest observation to analysis time per station inside the configured, inclusive assimilation window,
applies conservative physical range checks, projects stations to fractional
HRRR coordinates, and emits a :class:`PointObservationSet`.

NDBC ``WSPD`` is already metres per second.  ``ATMP`` and ``DEWP`` are degrees
Celsius.  NOAA defines the standard-meteorological ``PRES`` field as sea-level
pressure in hPa, so it is mapped to ``MSLMA`` after conversion to Pa.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np
import xarray as xr

from ..channels import surface_channel_indices
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import (
    ObservationKind,
    ObservationMetadata,
    PointObservationSet,
    as_utc,
    format_utc,
    parse_datetime,
)
from ._normalization import surface_normalization_stats
from ._point_common import nearest_time_key


LOGGER = logging.getLogger(__name__)
_DEFAULT_STATION_ENDPOINT = "https://www.ndbc.noaa.gov/activestations.xml"
_DEFAULT_DATA_ENDPOINT = "https://www.ndbc.noaa.gov/data/realtime2"
_DEFAULT_HISTORICAL_DATA_ENDPOINT = "https://www.ndbc.noaa.gov/data/historical/stdmet"
_DEFAULT_PROVIDER = "NOAA National Data Buoy Center"
_CACHE_SCHEMA = "noaa-ndbc-surface-cache-v1"
_SUPPORTED_VARIABLES = frozenset({"T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"})
_MISSING_TOKENS = frozenset({"", "MM", "M", "NA", "N/A", "NULL", "NAN", "-"})
_EXPLICIT_MSL_COLUMNS = (
    "PRES",
    "MSLP",
    "SLP",
    "MSLPRES",
    "SEA_LEVEL_PRESSURE",
    "SEALEVELPRESSURE",
    "BAR",
    "BARO",
)


class NdbcAvailabilityError(RuntimeError):
    """No NDBC observations were available for the requested window."""


class NdbcRequestError(RuntimeError):
    """A permanent NDBC request failure that should not be retried."""


@dataclass(frozen=True)
class NdbcAsset:
    """One cached NDBC surface response and retrieval provenance."""

    path: Path
    request_url: str
    retrieved_at: datetime
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "retrieved_at", as_utc(self.retrieved_at))


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type not in {"ndbc", "ndbc_buoy"}:
        raise ValueError(
            f"NDBC {operation} requires source_type='ndbc' or 'ndbc_buoy'."
        )
    if config.representation is not ObservationKind.POINT:
        raise ValueError("NDBC surface observations must use the point representation.")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str) and value.strip().upper() in _MISSING_TOKENS:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _validated_bbox(config: ObservationSourceConfig) -> tuple[float, float, float, float]:
    raw = config.options.get("bbox", [20.0, -130.0, 55.0, -60.0])
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 4:
        raise ValueError("NDBC bbox must contain [lat0, lon0, lat1, lon1].")
    bbox = tuple(float(value) for value in raw)
    lat0, lon0, lat1, lon1 = bbox
    if not all(np.isfinite(bbox)) or not (
        -90.0 <= lat0 < lat1 <= 90.0 and -180.0 <= lon0 < lon1 <= 180.0
    ):
        raise ValueError(
            "NDBC bbox must be finite and satisfy lat0 < lat1 and lon0 < lon1."
        )
    return lat0, lon0, lat1, lon1


def parse_ndbc_station_list(payload: bytes | str) -> list[dict[str, Any]]:
    """Parse an official NDBC XML or delimited text station listing.

    The XML active-stations feed is preferred.  The text fallback accepts rows
    beginning with station ID, latitude, and longitude, separated by whitespace,
    commas, or pipes.
    """
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("NDBC station listing is not valid UTF-8.") from exc
    else:
        text = payload
    if not text.strip():
        raise ValueError("NDBC station listing is empty.")

    stations: dict[str, dict[str, Any]] = {}
    if text.lstrip().startswith("<"):
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise ValueError("NDBC active-stations XML is malformed.") from exc
        for element in root.iter():
            station_id = str(element.attrib.get("id", "")).strip().upper()
            latitude = _finite_number(element.attrib.get("lat"))
            longitude = _finite_number(element.attrib.get("lon"))
            if not station_id or latitude is None or longitude is None:
                continue
            if -90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0:
                stations[station_id] = {
                    "station_id": station_id,
                    "latitude": latitude,
                    "longitude": longitude,
                    "name": str(element.attrib.get("name", "")).strip(),
                    "owner": str(element.attrib.get("owner", "")).strip(),
                    "type": str(element.attrib.get("type", "")).strip(),
                }
    else:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = [part.strip() for part in line.replace("|", ",").split(",")]
            if len(fields) < 3:
                fields = line.split()
            if len(fields) < 3:
                continue
            station_id = fields[0].upper()
            latitude = _finite_number(fields[1])
            longitude = _finite_number(fields[2])
            if (
                station_id
                and latitude is not None
                and longitude is not None
                and -90.0 <= latitude <= 90.0
                and -180.0 <= longitude <= 180.0
            ):
                stations[station_id] = {
                    "station_id": station_id,
                    "latitude": latitude,
                    "longitude": longitude,
                    "name": fields[3] if len(fields) > 3 else "",
                    "owner": "",
                    "type": "",
                }
    if not stations:
        raise ValueError("NDBC station listing contains no valid stations.")
    return [stations[key] for key in sorted(stations)]


def _header_tokens(line: str) -> list[str]:
    return [token.strip().upper() for token in line.lstrip("#").split()]


def _observation_time(row: Mapping[str, Any]) -> datetime | None:
    try:
        year = int(str(row["YY"]))
        if year < 100:
            year += 2000 if year < 70 else 1900
        return datetime(
            year,
            int(str(row["MM"])),
            int(str(row["DD"])),
            int(str(row["HH"])),
            int(str(row.get("MMIN", row.get("MN", 0)))),
            tzinfo=timezone.utc,
        )
    except (KeyError, TypeError, ValueError):
        return None


def parse_ndbc_realtime(
    payload: bytes | str,
    station: Mapping[str, Any],
    *,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Parse an NDBC real-time or historical standard-meteorological file."""
    start = as_utc(start_time) if start_time is not None else None
    end = as_utc(end_time) if end_time is not None else None
    if isinstance(payload, bytes):
        if payload.startswith(b"\x1f\x8b"):
            try:
                payload = gzip.decompress(payload)
            except OSError as exc:
                raise ValueError("NDBC historical observation file is invalid gzip.") from exc
        try:
            text = payload.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("NDBC realtime observation file is not ASCII.") from exc
    else:
        text = payload
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("NDBC realtime observation file is empty.")

    header: list[str] | None = None
    data_start = 0
    for index, line in enumerate(lines):
        if not line.startswith("#"):
            continue
        candidate = _header_tokens(line)
        if {"YY", "MM", "DD", "HH"}.issubset(candidate):
            # NDBC uses MM for both month and minute in old files.  Rename the
            # second occurrence so dictionary construction remains lossless.
            seen_month = False
            normalized: list[str] = []
            for token in candidate:
                if token == "MM":
                    if seen_month:
                        token = "MMIN"
                    seen_month = True
                normalized.append(token)
            header = normalized
            data_start = index + 1
            break
    if header is None:
        raise ValueError("NDBC realtime file has no recognizable column header.")

    station_id = str(station.get("station_id", station.get("id", ""))).strip().upper()
    latitude = _finite_number(station.get("latitude", station.get("lat")))
    longitude = _finite_number(station.get("longitude", station.get("lon")))
    if not station_id or latitude is None or longitude is None:
        raise ValueError("NDBC station metadata requires ID, latitude, and longitude.")

    reports: list[dict[str, Any]] = []
    for line in lines[data_start:]:
        if line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < len(header):
            continue
        row = dict(zip(header, fields))
        observed_at = _observation_time(row)
        if observed_at is None:
            continue
        if (start is not None and observed_at < start) or (
            end is not None and observed_at > end
        ):
            continue
        report: dict[str, Any] = {
            "station_id": station_id,
            "latitude": latitude,
            "longitude": longitude,
            "observation_time": format_utc(observed_at),
            "station_name": str(station.get("name", "")),
            "station_type": str(station.get("type", "")),
            "ATMP": row.get("ATMP"),
            "DEWP": row.get("DEWP"),
            "WSPD": row.get("WSPD"),
            "WDIR": row.get("WDIR"),
            "GST": row.get("GST"),
        }
        explicit_column = next((name for name in _EXPLICIT_MSL_COLUMNS if name in row), None)
        if explicit_column is not None:
            report["sea_level_pressure_hpa"] = row[explicit_column]
            report["sea_level_pressure_source_column"] = explicit_column
        reports.append(report)
    if not reports:
        raise ValueError(f"NDBC realtime file for {station_id} contains no valid rows.")
    return reports


# Backward-friendly explicit name for callers that prefer the product name.
parse_ndbc_standard_meteorological = parse_ndbc_realtime


def wind_components(
    speed_meters_per_second: Any,
    direction_degrees: Any,
) -> tuple[float, float] | None:
    """Convert NDBC meteorological wind to eastward/northward components."""
    speed = _finite_number(speed_meters_per_second)
    if speed is None or not 0.0 <= speed <= 100.0:
        return None
    if speed == 0.0 and _finite_number(direction_degrees) is None:
        return 0.0, 0.0
    direction = _finite_number(direction_degrees)
    if direction is None or not 0.0 <= direction <= 360.0:
        return None
    radians = np.deg2rad(direction)
    return float(-speed * np.sin(radians)), float(-speed * np.cos(radians))


def _physical_values(report: Mapping[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    temperature = _finite_number(report.get("ATMP"))
    if temperature is not None and -90.0 <= temperature <= 60.0:
        values["T2M"] = temperature + 273.15
    dewpoint = _finite_number(report.get("DEWP"))
    if (
        dewpoint is not None
        and -100.0 <= dewpoint <= 60.0
        and (temperature is None or dewpoint <= temperature + 1.0)
    ):
        values["D2M"] = dewpoint + 273.15
    components = wind_components(report.get("WSPD"), report.get("WDIR"))
    if components is not None:
        values["UGRD10M"], values["VGRD10M"] = components
    sea_level_pressure = _finite_number(report.get("sea_level_pressure_hpa"))
    source_column = str(report.get("sea_level_pressure_source_column", "")).upper()
    if (
        source_column in _EXPLICIT_MSL_COLUMNS
        and sea_level_pressure is not None
        and 800.0 <= sea_level_pressure <= 1100.0
    ):
        values["MSLMA"] = sea_level_pressure * 100.0
    return values


def select_ndbc_reports(
    reports: Sequence[Mapping[str, Any]],
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> list[dict[str, Any]]:
    """Keep the nearest report to analysis per station in the inclusive window."""
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    selected: dict[str, tuple[tuple[object, ...], dict[str, Any]]] = {}
    for raw_report in reports:
        report = dict(raw_report)
        station_id = str(report.get("station_id", "")).strip().upper()
        if not station_id:
            continue
        try:
            observed_at = parse_datetime(str(report.get("observation_time", "")))
        except (TypeError, ValueError):
            continue
        if not start <= observed_at <= end:
            continue
        selection_key = nearest_time_key(observed_at, analysis)
        previous = selected.get(station_id)
        if previous is None or selection_key < previous[0]:
            selected[station_id] = (selection_key, report)
    return [selected[key][1] for key in sorted(selected)]


def _default_http_get(url: str, timeout_seconds: float, user_agent: str) -> bytes:
    request = Request(
        url,
        headers={"Accept": "text/plain,application/xml;q=0.9,*/*;q=0.1", "User-Agent": user_agent},
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", response.getcode()))
            if status != 200:
                raise OSError(f"NDBC returned HTTP {status} for {url}.")
            return response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (404, 408, 429):
            raise NdbcRequestError(f"NDBC returned permanent HTTP {exc.code} for {url}.") from exc
        raise


def _fetch_with_retry(
    url: str,
    transport: Callable[[str, float, str], bytes],
    attempts: int,
    retry_seconds: float,
    timeout_seconds: float,
    user_agent: str,
) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            return transport(url, timeout_seconds, user_agent)
        except NdbcRequestError:
            raise
        except HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(url) from exc
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise NdbcRequestError(
                    f"NDBC returned permanent HTTP {exc.code} for {url}."
                ) from exc
            error: Exception = exc
        except (URLError, OSError, ValueError) as exc:
            error = exc
        if attempt == attempts:
            raise RuntimeError(f"Failed to download NDBC data from {url}.") from error
        if retry_seconds:
            time.sleep(retry_seconds)
    raise AssertionError("NDBC retry loop terminated unexpectedly.")


def _read_cache(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid cached NDBC JSON: {path}.") from exc
    if not isinstance(payload, dict) or payload.get("schema") != _CACHE_SCHEMA:
        raise ValueError(f"Cached NDBC JSON does not use schema {_CACHE_SCHEMA!r}.")
    reports = payload.get("reports")
    if not isinstance(reports, list) or any(not isinstance(item, dict) for item in reports):
        raise ValueError("Cached NDBC JSON reports must be an array of objects.")
    return [dict(item) for item in reports], payload


def download_ndbc_observations(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> NdbcAsset:
    """Download official NDBC station histories and atomically cache provenance."""
    _validate_source(config, "retrieval")
    bbox = _validated_bbox(config)
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(config.options.get("request_timeout_seconds", 30.0))
    if attempts < 1 or retry_seconds < 0.0 or timeout_seconds <= 0.0:
        raise ValueError("Invalid NDBC retry or timeout settings.")
    user_agent = str(
        config.options.get("user_agent", "HRRRCast/1.0 (NOAA NDBC ingestion)")
    ).strip()
    if not user_agent:
        raise ValueError("NDBC user_agent must not be empty.")
    station_endpoint = str(
        config.options.get("station_list_endpoint", _DEFAULT_STATION_ENDPOINT)
    ).strip()
    data_endpoint = str(config.options.get("endpoint", _DEFAULT_DATA_ENDPOINT)).rstrip("/")
    historical_endpoint = str(
        config.options.get(
            "historical_endpoint", _DEFAULT_HISTORICAL_DATA_ENDPOINT
        )
    ).rstrip("/")
    historical_fallback = bool(
        config.options.get("historical_fallback_enabled", True)
    )
    realtime_retention_days = int(
        config.options.get("realtime_retention_days", 45)
    )
    historical_download_workers = int(
        config.options.get("historical_download_workers", 4)
    )
    realtime_download_workers = int(
        config.options.get("realtime_download_workers", 4)
    )
    if realtime_retention_days < 1:
        raise ValueError("NDBC realtime_retention_days must be positive.")
    if not 1 <= historical_download_workers <= 32:
        raise ValueError("NDBC historical_download_workers must be between 1 and 32.")
    if not 1 <= realtime_download_workers <= 32:
        raise ValueError("NDBC realtime_download_workers must be between 1 and 32.")
    if not station_endpoint or not data_endpoint or (
        historical_fallback and not historical_endpoint
    ):
        raise ValueError("NDBC station-list and data endpoints must not be empty.")

    analysis = as_utc(analysis_time)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"ndbc_{analysis:%Y%m%dT%H%M%SZ}.json"
    if output_path.is_file() and output_path.stat().st_size > 0:
        _, payload = _read_cache(output_path)
        return NdbcAsset(
            output_path,
            str(payload.get("station_list_url", station_endpoint)),
            parse_datetime(str(payload["retrieved_at"])),
            str(payload.get("provider", _DEFAULT_PROVIDER)),
        )

    transport = http_get or _default_http_get
    retrieved_at = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    station_payload = _fetch_with_retry(
        station_endpoint, transport, attempts, retry_seconds, timeout_seconds, user_agent
    )
    stations = parse_ndbc_station_list(station_payload)
    lat0, lon0, lat1, lon1 = bbox
    stations = [
        station
        for station in stations
        if lat0 <= station["latitude"] <= lat1 and lon0 <= station["longitude"] <= lon1
    ]
    configured_ids = config.options.get("station_ids")
    if configured_ids is not None:
        if not isinstance(configured_ids, Sequence) or isinstance(configured_ids, (str, bytes)):
            raise ValueError("NDBC station_ids must be a sequence when supplied.")
        wanted = {str(value).strip().upper() for value in configured_ids}
        stations = [station for station in stations if station["station_id"] in wanted]
    max_stations = config.options.get("max_stations")
    if max_stations is not None:
        limit = int(max_stations)
        if limit < 1:
            raise ValueError("NDBC max_stations must be positive when supplied.")
        stations = stations[:limit]
    if not stations:
        raise NdbcAvailabilityError("No active NDBC stations are inside the configured bbox.")

    reports: list[dict[str, Any]] = []
    station_urls: list[str] = []
    failures: dict[str, str] = {}
    window_start = analysis - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    use_realtime = (
        not historical_fallback
        or window_end >= retrieved_at - timedelta(days=realtime_retention_days)
    )
    if use_realtime:
        def fetch_realtime(
            station: dict[str, Any],
        ) -> tuple[str, str, list[dict[str, Any]], Exception | None]:
            station_id = station["station_id"]
            url = f"{data_endpoint}/{station_id.lower()}h.txt"
            try:
                body = _fetch_with_retry(
                    url,
                    transport,
                    attempts,
                    retry_seconds,
                    timeout_seconds,
                    user_agent,
                )
                station_reports = parse_ndbc_realtime(
                    body,
                    station,
                    start_time=window_start,
                    end_time=window_end,
                )
                return station_id, url, station_reports, None
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                return station_id, url, [], exc

        with ThreadPoolExecutor(max_workers=realtime_download_workers) as executor:
            for station_id, url, station_reports, error in executor.map(
                fetch_realtime, stations
            ):
                if error is None:
                    reports.extend(station_reports)
                    station_urls.append(url)
                    continue
                failures[station_id] = str(error)
                LOGGER.debug("Skipping NDBC station %s: %s", station_id, error)
    selected = select_ndbc_reports(reports, analysis, config)
    retrieval_mode = "realtime"
    if not selected and historical_fallback:
        years = range(window_start.year, window_end.year + 1)
        historical_reports: list[dict[str, Any]] = []
        station_years = [
            (station, year) for station in stations for year in years
        ]

        def fetch_historical(
            station_year: tuple[dict[str, Any], int],
        ) -> tuple[str, int, str, list[dict[str, Any]], Exception | None]:
            station, year = station_year
            station_id = station["station_id"]
            url = f"{historical_endpoint}/{station_id.lower()}h{year}.txt.gz"
            try:
                body = _fetch_with_retry(
                    url,
                    transport,
                    attempts,
                    retry_seconds,
                    timeout_seconds,
                    user_agent,
                )
                station_reports = parse_ndbc_realtime(
                    body,
                    station,
                    start_time=window_start,
                    end_time=window_end,
                )
                return station_id, year, url, station_reports, None
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                return station_id, year, url, [], exc

        with ThreadPoolExecutor(max_workers=historical_download_workers) as executor:
            for station_id, year, url, station_reports, error in executor.map(
                fetch_historical, station_years
            ):
                if error is None:
                    historical_reports.extend(station_reports)
                    station_urls.append(url)
                else:
                    failures[f"{station_id}:{year}"] = str(error)
                    LOGGER.debug(
                        "Skipping historical NDBC station %s for %s: %s",
                        station_id,
                        year,
                        error,
                    )
        reports = historical_reports
        selected = select_ndbc_reports(reports, analysis, config)
        retrieval_mode = "historical"
        if selected:
            # A yearly file can contain tens of thousands of rows per station.
            # This cache is analysis-specific, so retain only the selected rows.
            reports = selected
    if not selected:
        raise NdbcAvailabilityError(
            "No NDBC real-time or historical reports are inside the configured "
            "assimilation window."
        )

    cache_payload = {
        "schema": _CACHE_SCHEMA,
        "provider": _DEFAULT_PROVIDER,
        "station_list_url": station_endpoint,
        "data_endpoint": data_endpoint,
        "historical_data_endpoint": historical_endpoint,
        "retrieval_mode": retrieval_mode,
        "request_urls": station_urls,
        "retrieved_at": format_utc(retrieved_at),
        "analysis_time": format_utc(analysis),
        "bbox": list(bbox),
        "stations_considered": len(stations),
        "stations_with_data": len({report["station_id"] for report in reports}),
        "station_failures": failures,
        "pressure_policy": (
            "NOAA NDBC standard-met PRES is sea-level pressure in hPa and is "
            "mapped to MSLMA in Pa"
        ),
        "reports": reports,
    }
    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    try:
        temporary_path.write_text(
            json.dumps(cache_payload, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return NdbcAsset(output_path, station_endpoint, retrieved_at)


def find_local_ndbc_observations(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> NdbcAsset:
    """Find and validate the cache for one analysis time."""
    _validate_source(config, "discovery")
    analysis = as_utc(analysis_time)
    path = Path(directory) / f"ndbc_{analysis:%Y%m%dT%H%M%SZ}.json"
    if not path.is_file() or path.stat().st_size == 0:
        raise NdbcAvailabilityError(
            f"No cached NDBC response found at {path}."
        )
    _, payload = _read_cache(path)
    return NdbcAsset(
        path,
        str(payload.get("station_list_url", "")),
        parse_datetime(str(payload["retrieved_at"])),
        str(payload.get("provider", _DEFAULT_PROVIDER)),
    )


def ndbc_asset_from_path(path: str | Path) -> NdbcAsset:
    """Construct a validated NDBC asset from an explicit cache path."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"NDBC cache does not exist or is empty: {path}.")
    _, payload = _read_cache(path)
    return NdbcAsset(
        path,
        str(payload.get("station_list_url", "")),
        parse_datetime(str(payload["retrieved_at"])),
        str(payload.get("provider", _DEFAULT_PROVIDER)),
    )


def _configured_variables(
    config: ObservationSourceConfig,
) -> tuple[tuple[str, ...], dict[str, int], dict[str, float]]:
    raw_variables = config.options.get("variables")
    if not isinstance(raw_variables, Sequence) or isinstance(raw_variables, (str, bytes)):
        raise ValueError("NDBC options.variables must be a sequence.")
    variables = tuple(str(value) for value in raw_variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("NDBC variables must be non-empty and unique.")
    unsupported = sorted(set(variables) - _SUPPORTED_VARIABLES)
    if unsupported:
        raise ValueError(f"Unsupported NDBC variables: {unsupported}.")
    raw_errors = config.options.get("error_stddevs")
    if not isinstance(raw_errors, Mapping):
        raise ValueError("NDBC error_stddevs must be an object.")
    channels = surface_channel_indices(variables)
    errors = {str(key): float(value) for key, value in raw_errors.items()}
    missing_errors = sorted(set(variables) - errors.keys())
    if missing_errors:
        raise ValueError(
            f"NDBC error_stddevs is incomplete; missing error stddevs {missing_errors}."
        )
    if any(not np.isfinite(errors[name]) or errors[name] <= 0.0 for name in variables):
        raise ValueError("NDBC physical error stddevs must be finite and positive.")
    return variables, channels, errors


def prepare_ndbc_observations(
    asset: NdbcAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """QC, normalize, project, and serialize NDBC surface observations."""
    _validate_source(config, "preparation")
    if not asset.path.is_file():
        raise FileNotFoundError(f"NDBC cache does not exist: {asset.path}.")
    variables, channels, error_stddevs = _configured_variables(config)
    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level) or surface_level < 0.0:
        raise ValueError("NDBC surface_level must be finite and non-negative.")

    reports, cache = _read_cache(asset.path)
    selected = select_ndbc_reports(reports, analysis_time, config)
    if not selected:
        raise ValueError("No causally available NDBC reports are inside the window.")
    latitudes = np.asarray([_finite_number(item.get("latitude")) for item in selected], dtype=np.float64)
    longitudes = np.asarray([_finite_number(item.get("longitude")) for item in selected], dtype=np.float64)
    valid = np.isfinite(latitudes) & np.isfinite(longitudes)
    valid &= (latitudes >= -90.0) & (latitudes <= 90.0)
    valid &= (longitudes >= -180.0) & (longitudes <= 180.0)
    selected = [report for report, keep in zip(selected, valid) if keep]
    latitudes = latitudes[valid]
    longitudes = longitudes[valid]
    if not selected:
        raise ValueError("Selected NDBC reports contain no valid station coordinates.")

    grid_latitudes, grid_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        latitudes, longitudes, grid_latitudes, grid_longitudes
    )
    selected = [report for report, keep in zip(selected, on_grid) if keep]
    coordinates = coordinates[on_grid]
    if not selected:
        raise ValueError("No selected NDBC stations are inside the HRRR domain.")

    physical = [_physical_values(report) for report in selected]
    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    records_by_channel: dict[str, list[dict[str, Any]]] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            indices = [index for index, item in enumerate(physical) if variable in item]
            if not indices:
                LOGGER.warning("No selected NDBC reports contain %s.", variable)
                continue
            channel = channels[variable]
            mean, standard_deviation = surface_normalization_stats(
                normalization, variable
            )
            raw_values = np.asarray([physical[index][variable] for index in indices], dtype=np.float32)
            locations[channel] = np.column_stack(
                (
                    coordinates[indices, 0],
                    coordinates[indices, 1],
                    np.full(len(indices), surface_level, dtype=np.float32),
                )
            ).astype(np.float32)
            values[channel] = ((raw_values - mean) / standard_deviation)[None, :].astype(np.float32)
            # Configured errors are physical standard deviations.  The output
            # contract requires variance in normalized model space.
            normalized_variance = (error_stddevs[variable] / standard_deviation) ** 2
            variances[channel] = np.full(values[channel].shape, normalized_variance, dtype=np.float32)
            records_by_channel[str(channel)] = [
                {
                    "station_id": str(selected[index]["station_id"]),
                    "observation_time": str(selected[index]["observation_time"]),
                    "latitude": float(selected[index]["latitude"]),
                    "longitude": float(selected[index]["longitude"]),
                    "fractional_y": round(float(coordinates[index, 0]), 4),
                    "fractional_x": round(float(coordinates[index, 1]), 4),
                    "source_field": (
                        str(selected[index].get("sea_level_pressure_source_column"))
                        if variable == "MSLMA"
                        else {"T2M": "ATMP", "D2M": "DEWP", "UGRD10M": "WSPD+WDIR", "VGRD10M": "WSPD+WDIR"}[variable]
                    ),
                }
                for index in indices
            ]
    if not locations:
        raise ValueError("Selected NDBC reports contain none of the configured variables.")

    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=as_utc(analysis_time),
        observation_time=max(parse_datetime(str(item["observation_time"])) for item in selected),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "cache_schema": _CACHE_SCHEMA,
            "source_file": asset.path.name,
            "station_list_url": str(cache.get("station_list_url", asset.request_url)),
            "data_endpoint": str(cache.get("data_endpoint", "")),
            "request_urls": list(cache.get("request_urls", [])),
            "retrieved_at": format_utc(asset.retrieved_at),
            "variables": list(variables),
            "channel_indices": {name: channels[name] for name in variables},
            "records_by_channel": records_by_channel,
            "normalization_file": str(normalization_path),
            "time_selection": "nearest_to_analysis_per_station_inside_inclusive_assimilation_window",
            "causality_note": (
                f"NDBC {cache.get('retrieval_mode', 'realtime')} data supplies "
                "observation times but not receipt times; no observation later "
                "than the window end is selected."
            ),
            "pressure_policy": (
                "NOAA NDBC standard-met PRES is sea-level pressure in hPa; "
                "it is converted to Pa for MSLMA."
            ),
            "physical_error_interpretation": "configured error_stddevs squared after normalization",
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(destination)
    return observations
