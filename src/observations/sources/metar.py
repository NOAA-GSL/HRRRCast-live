"""Operational and historical METAR retrieval and point preparation.

Recent decoded reports come from the NOAA Aviation Weather Center Data API;
older reports fall back to the Iowa Environmental Mesonet ASOS archive.
Preparation keeps reports observed inside the configured assimilation window.
AWC receipt timestamps enforce operational causality, while IEM reports use the
observation time as an explicitly documented receipt-time estimate. The nearest
eligible report to analysis time per station is converted to model units, projected to fractional
HRRR grid coordinates, normalized, and serialized as a
:class:`~observations.schema.PointObservationSet`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from transform import log_transform_array

from ..channels import surface_channel_indices
from ..config import ObservationSourceConfig
from ..grids import (
    lat_lon_to_hrrr_fractional_coordinates,
    load_hrrr_grid,
    load_hrrr_orography,
    rotate_earth_winds_to_hrrr_grid,
    sample_grid_bilinear,
)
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
from ._surface_pressure import adjust_station_pressure_to_model_surface


LOGGER = logging.getLogger(__name__)
_AWC_METAR_ENDPOINT = "https://aviationweather.gov/api/data/metar"
_IEM_ASOS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_KNOTS_TO_METERS_PER_SECOND = 0.5144444444444445
_STATUTE_MILES_TO_METERS = 1609.344
_FEET_TO_METERS = 0.3048
_INCHES_MERCURY_TO_HECTOPASCALS = 33.8638866667
_STANDARD_PRESSURE_HPA = 1013.25
_STANDARD_TEMPERATURE_K = 288.15
_STANDARD_LAPSE_RATE_K_M = 0.0065
_ALTIMETER_EXPONENT = 287.05 * _STANDARD_LAPSE_RATE_K_M / 9.80665
_GEOPOTENTIAL_EARTH_RADIUS_M = 6_356_766.0
_DEFAULT_MAXIMUM_ASSIMILATED_VISIBILITY_MILES = 10.0
_SUPPORTED_VARIABLES = frozenset(
    {
        "PRES",
        "T2M",
        "D2M",
        "UGRD10M",
        "VGRD10M",
        "MSLMA",
        "TCDC",
        "VIS",
        "HGTCC",
    }
)


class MetarAvailabilityError(RuntimeError):
    """The requested analysis time is outside the configured providers' history."""


class MetarRequestError(RuntimeError):
    """A permanent METAR provider request failure that should not be retried."""


@dataclass(frozen=True)
class MetarAsset:
    """One cached decoded METAR response and its provenance."""

    path: Path
    request_url: str
    retrieved_at: datetime
    provider: str = "NOAA Aviation Weather Center"


def parse_awc_time(value: Any) -> datetime:
    """Parse an AWC ISO timestamp and return a timezone-aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("AWC timestamp must be a non-empty string.")
    return parse_datetime(value.replace(" ", "T"))


def _default_http_get(url: str, timeout_seconds: float, user_agent: str) -> bytes:
    request = Request(
        url,
        headers={
            "Accept": "application/json,text/csv;q=0.9,*/*;q=0.1",
            "User-Agent": user_agent,
        },
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", response.getcode()))
            if status != 200:
                raise OSError(f"METAR provider returned HTTP {status} for {url}.")
            return response.read()
    except HTTPError as exc:
        try:
            response_body = exc.read().decode("utf-8", errors="replace").strip()
        except OSError:
            response_body = ""
        detail = f": {response_body}" if response_body else ""
        message = f"METAR provider returned HTTP {exc.code}{detail}"
        if 400 <= exc.code < 500 and exc.code != 429:
            raise MetarRequestError(message) from exc
        raise OSError(message) from exc


def _validate_reports(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("NOAA AWC METAR response must be a JSON array.")
    reports = []
    for index, report in enumerate(value):
        if not isinstance(report, dict):
            raise ValueError(f"NOAA AWC METAR report {index} is not an object.")
        reports.append(dict(report))
    return reports


def _read_cached_response(path: Path) -> tuple[list[dict[str, Any]], str, datetime]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid cached NOAA AWC METAR JSON: {path}.") from exc

    if isinstance(payload, list):
        reports = _validate_reports(payload)
        retrieved_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        return reports, "", retrieved_at
    if not isinstance(payload, dict) or "reports" not in payload:
        raise ValueError(
            "Cached NOAA AWC METAR JSON must be an API array or a cache object "
            "containing 'reports'."
        )
    reports = _validate_reports(payload["reports"])
    request_url = str(payload.get("request_url", ""))
    retrieved_at = parse_awc_time(
        payload.get(
            "retrieved_at",
            datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
        )
    )
    return reports, request_url, retrieved_at


def _provider_from_request_url(request_url: str) -> str:
    if "mesonet.agron.iastate.edu" in request_url:
        return "Iowa Environmental Mesonet ASOS archive"
    return "NOAA Aviation Weather Center"


def _parse_iem_asos_csv(body: bytes, bbox: Sequence[float]) -> list[dict[str, Any]]:
    """Convert IEM ASOS CSV rows to the decoded AWC report fields we consume."""
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("IEM ASOS response is not valid UTF-8 CSV.") from exc
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if not lines:
        raise ValueError("IEM ASOS returned an empty response.")

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    required_columns = {
        "station", "valid", "lon", "lat", "elevation", "tmpf", "dwpf",
        "drct", "sknt", "mslp", "alti", "vsby", "skyc1", "skyl1",
        "skyc2", "skyl2", "skyc3", "skyl3", "skyc4", "skyl4",
    }
    if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
        raise ValueError(
            "IEM ASOS response is missing required columns: "
            f"{sorted(required_columns - set(reader.fieldnames or ())) }."
        )

    lat0, lon0, lat1, lon1 = (float(value) for value in bbox)
    reports: list[dict[str, Any]] = []
    for row in reader:
        station_id = str(row.get("station", "")).strip().upper()
        latitude = _finite_number(row.get("lat"))
        longitude = _finite_number(row.get("lon"))
        if (
            not station_id
            or latitude is None
            or longitude is None
            or not lat0 <= latitude <= lat1
            or not lon0 <= longitude <= lon1
        ):
            continue
        try:
            observation_time = parse_awc_time(row.get("valid"))
        except (TypeError, ValueError):
            continue

        report: dict[str, Any] = {
            "icaoId": station_id,
            "obsTime": int(observation_time.timestamp()),
            # IEM does not preserve the original feed receipt time. Use the
            # observation time and record this limitation in output provenance.
            "receiptTime": format_utc(observation_time),
            "receiptTimeEstimated": True,
            "lat": latitude,
            "lon": longitude,
        }
        elevation = _finite_number(row.get("elevation"))
        if elevation is not None:
            report["elev"] = elevation
        altimeter_inches = _finite_number(row.get("alti"))
        if altimeter_inches is not None:
            report["altim"] = (
                altimeter_inches * _INCHES_MERCURY_TO_HECTOPASCALS
            )
        clouds: list[dict[str, Any]] = []
        for layer in range(1, 5):
            cover = str(row.get(f"skyc{layer}", "")).strip().upper()
            if not cover or cover == "///":
                continue
            base = _finite_number(row.get(f"skyl{layer}"))
            cloud: dict[str, Any] = {"cover": cover}
            if base is not None:
                cloud["base"] = base
            clouds.append(cloud)
            if cover in {"VV", "OVX"} and base is not None:
                report["vertVis"] = base
        if clouds:
            report["clouds"] = clouds
        for source_name, target_name in (
            ("drct", "wdir"),
            ("sknt", "wspd"),
            ("mslp", "slp"),
            ("vsby", "visib"),
        ):
            value = _finite_number(row.get(source_name))
            if value is not None:
                report[target_name] = value
        for source_name, target_name in (("tmpf", "temp"), ("dwpf", "dewp")):
            value = _finite_number(row.get(source_name))
            if value is not None:
                report[target_name] = (value - 32.0) * (5.0 / 9.0)
        reports.append(report)
    if not reports:
        raise ValueError("IEM ASOS returned no METAR reports inside the configured bbox.")
    return reports


def _iem_request_url(
    endpoint: str,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> str:
    window_start = analysis_time - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis_time + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    # IEM treats the end timestamp as exclusive. One extra minute retains an
    # observation stamped exactly at the configured inclusive window end.
    request_end = window_end + timedelta(minutes=1)
    if request_end - window_start > timedelta(hours=24):
        raise ValueError("IEM ASOS requests without station IDs cannot exceed 24 hours.")
    parameters = [
        ("data", "tmpf"),
        ("data", "dwpf"),
        ("data", "drct"),
        ("data", "sknt"),
        ("data", "mslp"),
        ("data", "alti"),
        ("data", "vsby"),
        ("data", "skyc1"),
        ("data", "skyl1"),
        ("data", "skyc2"),
        ("data", "skyl2"),
        ("data", "skyc3"),
        ("data", "skyl3"),
        ("data", "skyc4"),
        ("data", "skyl4"),
        ("sts", format_utc(window_start)),
        ("ets", format_utc(request_end)),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "yes"),
        ("elev", "yes"),
        ("missing", "empty"),
        ("trace", "empty"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
    ]
    return f"{endpoint}?{urlencode(parameters)}"


def download_metar_reports(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    http_get: Callable[[str, float, str], bytes] | None = None,
    now: Callable[[], datetime] | None = None,
) -> MetarAsset:
    """Download decoded METARs from AWC or the IEM historical fallback."""
    if config.source_type != "awc_metar":
        raise ValueError("METAR retrieval requires source_type='awc_metar'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("NOAA AWC METAR must use the point representation.")

    options = config.options
    endpoint = str(options.get("endpoint", _AWC_METAR_ENDPOINT))
    bbox = options.get("bbox", [20.0, -130.0, 55.0, -60.0])
    if (
        not isinstance(bbox, Sequence)
        or isinstance(bbox, (str, bytes))
        or len(bbox) != 4
    ):
        raise ValueError("METAR bbox must contain [lat0, lon0, lat1, lon1].")
    bbox_values = tuple(float(value) for value in bbox)
    if not all(np.isfinite(bbox_values)):
        raise ValueError("METAR bbox coordinates must be finite.")
    lat0, lon0, lat1, lon1 = bbox_values
    if not (-90 <= lat0 < lat1 <= 90 and -180 <= lon0 < lon1 <= 180):
        raise ValueError("METAR bbox must satisfy lat0 < lat1 and lon0 < lon1.")

    analysis = as_utc(analysis_time)
    query_time = analysis + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    search_minutes = (
        config.assimilation_window.before_minutes
        + config.assimilation_window.after_minutes
    )
    hours = max(1, int(math.ceil(search_minutes / 60.0)) + 1)
    parameters = {
        "bbox": ",".join(f"{value:.3f}" for value in bbox_values),
        "format": "json",
        "hours": str(hours),
        "date": query_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    request_url = f"{endpoint}?{urlencode(parameters)}"

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"awc_metar_{analysis:%Y%m%dT%H%M%SZ}.json"
    if output_path.is_file() and output_path.stat().st_size > 0:
        _, cached_url, retrieved_at = _read_cached_response(output_path)
        provider = _provider_from_request_url(cached_url or request_url)
        LOGGER.info("Using cached %s METAR response %s.", provider, output_path)
        return MetarAsset(output_path, cached_url or request_url, retrieved_at, provider)

    clock = now or (lambda: datetime.now(timezone.utc))
    request_time = as_utc(clock())
    max_history_days = float(options.get("max_history_days", 30.0))
    if not np.isfinite(max_history_days) or max_history_days <= 0.0:
        raise ValueError("METAR max_history_days must be finite and positive.")
    oldest_available_time = request_time - timedelta(days=max_history_days)
    provider = "NOAA Aviation Weather Center"
    response_parser: Callable[[bytes], list[dict[str, Any]]] = lambda body: _validate_reports(
        json.loads(body.decode("utf-8"))
    )
    cache_schema = "noaa-awc-metar-cache-v1"
    if query_time < oldest_available_time:
        if not bool(options.get("historical_fallback_enabled", False)):
            raise MetarAvailabilityError(
                "NOAA AWC only retains the previous 30 days of METAR data; "
                f"analysis time {format_utc(analysis)} is outside that window as of "
                f"{format_utc(request_time)}. Historical fallback is disabled."
            )
        historical_endpoint = str(
            options.get("historical_endpoint", _IEM_ASOS_ENDPOINT)
        ).strip()
        if not historical_endpoint:
            raise ValueError("METAR historical_endpoint must not be empty.")
        request_url = _iem_request_url(historical_endpoint, analysis, config)
        provider = "Iowa Environmental Mesonet ASOS archive"
        response_parser = lambda body: _parse_iem_asos_csv(body, bbox_values)
        cache_schema = "iem-asos-metar-cache-v1"

    attempts = int(options.get("download_attempts", 3))
    retry_seconds = float(options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(options.get("request_timeout_seconds", 30.0))
    if attempts < 1 or retry_seconds < 0.0 or timeout_seconds <= 0.0:
        raise ValueError(
            "download_attempts and request_timeout_seconds must be positive; "
            "download_retry_seconds must be non-negative."
        )
    user_agent = str(
        options.get("user_agent", "HRRRCast/1.0 (NOAA AWC METAR ingestion)")
    ).strip()
    if not user_agent:
        raise ValueError("METAR user_agent must not be empty.")
    transport = http_get or _default_http_get
    temporary_path = output_path.with_suffix(output_path.suffix + ".part")

    for attempt in range(1, attempts + 1):
        try:
            body = transport(request_url, timeout_seconds, user_agent)
            reports = response_parser(body)
            if not reports:
                raise ValueError(f"{provider} returned no METAR reports.")
            retrieved_at = request_time
            cache_payload = {
                "schema": cache_schema,
                "provider": provider,
                "request_url": request_url,
                "retrieved_at": format_utc(retrieved_at),
                "reports": reports,
            }
            temporary_path.write_text(
                json.dumps(cache_payload, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, output_path)
            LOGGER.info(
                "Downloaded %d %s METAR reports to %s.",
                len(reports),
                provider,
                output_path,
            )
            return MetarAsset(output_path, request_url, retrieved_at, provider)
        except MetarRequestError:
            temporary_path.unlink(missing_ok=True)
            raise
        except (HTTPError, URLError, OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            temporary_path.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(
                    f"Failed to download {provider} METAR reports after {attempts} attempts."
                ) from exc
            LOGGER.warning(
                "%s METAR download attempt %d/%d failed: %s; retrying.",
                provider,
                attempt,
                attempts,
                exc,
            )
            time.sleep(retry_seconds)
        finally:
            temporary_path.unlink(missing_ok=True)
    raise AssertionError("METAR download retry loop terminated unexpectedly.")


def find_local_metar(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> MetarAsset:
    """Find and validate the cached METAR response for an analysis time."""
    if config.source_type != "awc_metar":
        raise ValueError("METAR discovery requires source_type='awc_metar'.")
    analysis = as_utc(analysis_time)
    path = Path(directory) / f"awc_metar_{analysis:%Y%m%dT%H%M%SZ}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No cached NOAA AWC METAR response found at {path}.")
    _, request_url, retrieved_at = _read_cached_response(path)
    return MetarAsset(
        path,
        request_url,
        retrieved_at,
        _provider_from_request_url(request_url),
    )


def metar_asset_from_path(path: str | Path) -> MetarAsset:
    """Construct a validated asset from an explicit raw JSON path."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"METAR JSON does not exist: {path}.")
    _, request_url, retrieved_at = _read_cached_response(path)
    return MetarAsset(
        path,
        request_url,
        retrieved_at,
        _provider_from_request_url(request_url),
    )


def _report_time(report: Mapping[str, Any]) -> datetime:
    raw_time = report.get("obsTime")
    if isinstance(raw_time, bool):
        raise ValueError("obsTime must be a UNIX timestamp.")
    try:
        epoch = float(raw_time)
    except (TypeError, ValueError) as exc:
        raise ValueError("obsTime must be a UNIX timestamp.") from exc
    if not np.isfinite(epoch):
        raise ValueError("obsTime must be finite.")
    return datetime.fromtimestamp(epoch, tz=timezone.utc)


def select_metar_reports(
    reports: Sequence[Mapping[str, Any]],
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> list[dict[str, Any]]:
    """Select the nearest causally available report for every ICAO station."""
    analysis = as_utc(analysis_time)
    window_start = analysis - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    require_receipt = bool(config.options.get("require_receipt_time", True))
    selected: dict[str, tuple[tuple[object, ...], dict[str, Any]]] = {}

    for raw_report in reports:
        report = dict(raw_report)
        station_id = str(report.get("icaoId", "")).strip().upper()
        if not station_id:
            continue
        try:
            observation_time = _report_time(report)
        except (ValueError, OverflowError, OSError):
            continue
        if not window_start <= observation_time <= window_end:
            continue
        try:
            receipt_time = parse_awc_time(report.get("receiptTime"))
        except (TypeError, ValueError):
            if require_receipt:
                continue
            receipt_time = observation_time
        if receipt_time > window_end:
            continue

        selection_key = nearest_time_key(
            observation_time,
            analysis,
            receipt_time,
        )
        previous = selected.get(station_id)
        if previous is None or selection_key < previous[0]:
            selected[station_id] = (selection_key, report)

    return [selected[key][1] for key in sorted(selected)]


def wind_components(
    speed_knots: Any,
    direction_degrees: Any,
) -> tuple[float, float] | None:
    """Convert meteorological wind speed/direction to eastward/northward m/s."""
    try:
        speed = float(speed_knots)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(speed) or speed < 0.0:
        return None
    if speed == 0.0 and direction_degrees in (None, "", "VRB"):
        return 0.0, 0.0
    try:
        direction = float(direction_degrees)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(direction) or not 0.0 <= direction <= 360.0:
        return None
    radians = np.deg2rad(direction)
    speed_mps = speed * _KNOTS_TO_METERS_PER_SECOND
    return (
        float(-speed_mps * np.sin(radians)),
        float(-speed_mps * np.cos(radians)),
    )


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _visibility_meters(
    value: Any,
    maximum_assimilated_miles: float = _DEFAULT_MAXIMUM_ASSIMILATED_VISIBILITY_MILES,
) -> float | None:
    """Convert uncensored METAR visibility below the reporting ceiling to metres."""
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("+"):
            value = value[:-1]
    visibility_miles = _finite_number(value)
    if (
        visibility_miles is None
        or visibility_miles < 0.0
        or visibility_miles >= maximum_assimilated_miles
    ):
        return None
    return visibility_miles * _STATUTE_MILES_TO_METERS


def _station_pressure_from_altimeter(
    altimeter_hpa: Any,
    station_elevation_m: Any,
) -> float | None:
    """Reverse the METAR standard-atmosphere reduction to station pressure."""
    altimeter = _finite_number(altimeter_hpa)
    elevation = _finite_number(station_elevation_m)
    if (
        altimeter is None
        or elevation is None
        or not 800.0 <= altimeter <= 1100.0
        or not -500.0 <= elevation <= 10000.0
    ):
        return None
    reduced_term = (
        altimeter**_ALTIMETER_EXPONENT
        - _STANDARD_PRESSURE_HPA**_ALTIMETER_EXPONENT
        * _STANDARD_LAPSE_RATE_K_M
        * elevation
        / _STANDARD_TEMPERATURE_K
    )
    if reduced_term <= 0.0:
        return None
    pressure_hpa = reduced_term ** (1.0 / _ALTIMETER_EXPONENT)
    return pressure_hpa * 100.0 if 450.0 <= pressure_hpa <= 1100.0 else None


def _cloud_layers(report: Mapping[str, Any]) -> tuple[tuple[str, float | None], ...]:
    raw_clouds = report.get("clouds")
    if not isinstance(raw_clouds, Sequence) or isinstance(raw_clouds, (str, bytes)):
        return ()
    layers: list[tuple[str, float | None]] = []
    for raw_cloud in raw_clouds:
        if not isinstance(raw_cloud, Mapping):
            continue
        cover = str(raw_cloud.get("cover", "")).strip().upper()
        if not cover:
            continue
        layers.append((cover, _finite_number(raw_cloud.get("base"))))
    return tuple(layers)


def _total_cloud_cover_percent(report: Mapping[str, Any]) -> float | None:
    """Map the greatest reported non-clear METAR cloud amount to percent."""
    cover_percent = {
        "SKC": 0.0,
        "FEW": 18.75,
        "SCT": 43.75,
        "BKN": 75.0,
        "OVC": 100.0,
        "OVX": 100.0,
        "VV": 100.0,
    }
    values = [
        cover_percent[cover]
        for cover, _ in _cloud_layers(report)
        if cover in cover_percent
    ]
    if _finite_number(report.get("vertVis")) is not None:
        values.append(100.0)
    return max(values) if values else None


def _cloud_ceiling_height_gpm(report: Mapping[str, Any]) -> float | None:
    """Return the lowest BKN/OVC/VV ceiling as geopotential metres MSL."""
    station_elevation = _finite_number(report.get("elev"))
    if station_elevation is None or not -500.0 <= station_elevation <= 10000.0:
        return None
    bases_feet = [
        base
        for cover, base in _cloud_layers(report)
        if cover in {"BKN", "OVC", "OVX", "VV"}
        and base is not None
        and 0.0 <= base <= 60000.0
    ]
    vertical_visibility = _finite_number(report.get("vertVis"))
    if vertical_visibility is not None and 0.0 <= vertical_visibility <= 60000.0:
        bases_feet.append(vertical_visibility)
    if not bases_feet:
        return None
    geometric_height_m = station_elevation + min(bases_feet) * _FEET_TO_METERS
    if not 0.0 <= geometric_height_m <= 20000.0:
        return None
    return (
        _GEOPOTENTIAL_EARTH_RADIUS_M
        * geometric_height_m
        / (_GEOPOTENTIAL_EARTH_RADIUS_M + geometric_height_m)
    )


def _physical_values(
    report: Mapping[str, Any],
    maximum_assimilated_visibility_miles: float = (
        _DEFAULT_MAXIMUM_ASSIMILATED_VISIBILITY_MILES
    ),
) -> dict[str, float]:
    values: dict[str, float] = {}
    temperature = _finite_number(report.get("temp"))
    if temperature is not None and -100.0 <= temperature <= 60.0:
        values["T2M"] = temperature + 273.15
    dewpoint = _finite_number(report.get("dewp"))
    if dewpoint is not None and -110.0 <= dewpoint <= 60.0:
        values["D2M"] = dewpoint + 273.15
    components = wind_components(report.get("wspd"), report.get("wdir"))
    if components is not None and float(report.get("wspd")) <= 200.0:
        values["UGRD10M"], values["VGRD10M"] = components
    sea_level_pressure = _finite_number(report.get("slp"))
    if sea_level_pressure is not None and 800.0 <= sea_level_pressure <= 1100.0:
        values["MSLMA"] = sea_level_pressure * 100.0
    station_pressure = _station_pressure_from_altimeter(
        report.get("altim"), report.get("elev")
    )
    if station_pressure is not None:
        values["PRES"] = station_pressure
    total_cloud_cover = _total_cloud_cover_percent(report)
    if total_cloud_cover is not None:
        values["TCDC"] = total_cloud_cover
    visibility = _visibility_meters(
        report.get("visib"), maximum_assimilated_visibility_miles
    )
    if visibility is not None:
        values["VIS"] = visibility
    cloud_ceiling = _cloud_ceiling_height_gpm(report)
    if cloud_ceiling is not None:
        values["HGTCC"] = cloud_ceiling
    return values


def prepare_metar_observations(
    asset: MetarAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare decoded METAR reports as normalized HRRR point observations."""
    if config.source_type != "awc_metar":
        raise ValueError("METAR preparation requires source_type='awc_metar'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("METAR must use the point representation.")
    if not asset.path.is_file():
        raise FileNotFoundError(f"METAR JSON does not exist: {asset.path}.")

    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("METAR preparation requires xarray.") from exc

    raw_reports, cached_url, retrieved_at = _read_cached_response(asset.path)
    selected_reports = select_metar_reports(raw_reports, analysis_time, config)
    if not selected_reports:
        raise ValueError("No causally available METAR reports are inside the assimilation window.")

    if "variables" not in config.options:
        raise ValueError("METAR configuration must define options.variables.")
    variables = tuple(str(value) for value in config.options["variables"])
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("METAR variables must be a non-empty sequence of unique names.")
    unsupported = sorted(set(variables) - _SUPPORTED_VARIABLES)
    if unsupported:
        raise ValueError(f"Unsupported METAR variables: {unsupported}.")
    channel_indices = surface_channel_indices(variables)

    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level) or surface_level < 0.0:
        raise ValueError("METAR surface_level must be finite and non-negative.")
    maximum_assimilated_visibility_miles = float(
        config.options.get(
            "maximum_assimilated_visibility_miles",
            _DEFAULT_MAXIMUM_ASSIMILATED_VISIBILITY_MILES,
        )
    )
    if (
        not np.isfinite(maximum_assimilated_visibility_miles)
        or maximum_assimilated_visibility_miles <= 0.0
    ):
        raise ValueError(
            "METAR maximum_assimilated_visibility_miles must be finite and positive."
        )
    maximum_elevation_difference = float(
        config.options.get("maximum_station_model_elevation_difference_m", 1500.0)
    )
    if not np.isfinite(maximum_elevation_difference) or maximum_elevation_difference <= 0.0:
        raise ValueError(
            "METAR maximum_station_model_elevation_difference_m must be positive."
        )

    hrrr_latitudes, hrrr_longitudes = load_hrrr_grid(hrrr_grid_path)
    station_latitudes = np.asarray(
        [
            value if (value := _finite_number(report.get("lat"))) is not None else np.nan
            for report in selected_reports
        ],
        dtype=np.float64,
    )
    station_longitudes = np.asarray(
        [
            value if (value := _finite_number(report.get("lon"))) is not None else np.nan
            for report in selected_reports
        ],
        dtype=np.float64,
    )
    finite_locations = np.isfinite(station_latitudes) & np.isfinite(station_longitudes)
    finite_locations &= (station_latitudes >= -90.0) & (station_latitudes <= 90.0)
    finite_locations &= (station_longitudes >= -180.0) & (station_longitudes <= 180.0)
    selected_reports = [report for report, keep in zip(selected_reports, finite_locations) if keep]
    station_latitudes = station_latitudes[finite_locations]
    station_longitudes = station_longitudes[finite_locations]
    if not selected_reports:
        raise ValueError("Selected METAR reports contain no valid station coordinates.")

    fractional_coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        station_latitudes,
        station_longitudes,
        hrrr_latitudes,
        hrrr_longitudes,
    )
    selected_reports = [report for report, keep in zip(selected_reports, on_grid) if keep]
    station_longitudes = np.asarray(
        [float(report["lon"]) for report in selected_reports], dtype=np.float64
    )
    fractional_coordinates = fractional_coordinates[on_grid]
    if not selected_reports:
        raise ValueError("No selected METAR stations are inside the HRRR grid domain.")
    y_coordinates = fractional_coordinates[:, 0]
    x_coordinates = fractional_coordinates[:, 1]

    physical_by_report = [
        _physical_values(report, maximum_assimilated_visibility_miles)
        for report in selected_reports
    ]
    pressure_details: dict[int, dict[str, float]] = {}
    if "PRES" in variables:
        model_orography = load_hrrr_orography(hrrr_grid_path)
        if model_orography.shape != hrrr_latitudes.shape:
            raise ValueError(
                "HRRR orography and latitude/longitude grids must have matching shapes."
            )
        model_elevations = sample_grid_bilinear(
            model_orography, fractional_coordinates
        )
        for index, (report, report_values) in enumerate(
            zip(selected_reports, physical_by_report)
        ):
            station_pressure = report_values.get("PRES")
            station_elevation = _finite_number(report.get("elev"))
            temperature = report_values.get("T2M")
            if (
                station_pressure is None
                or station_elevation is None
                or temperature is None
                or abs(model_elevations[index] - station_elevation)
                > maximum_elevation_difference
            ):
                report_values.pop("PRES", None)
                continue
            adjusted_pressure = adjust_station_pressure_to_model_surface(
                station_pressure,
                station_elevation,
                float(model_elevations[index]),
                temperature,
                report_values.get("D2M"),
            )
            if not np.isfinite(adjusted_pressure) or not 45000.0 <= adjusted_pressure <= 110000.0:
                report_values.pop("PRES", None)
                continue
            report_values["PRES"] = adjusted_pressure
            pressure_details[index] = {
                "station_elevation_m": station_elevation,
                "model_elevation_m": float(model_elevations[index]),
                "station_pressure_pa": station_pressure,
                "model_surface_pressure_pa": adjusted_pressure,
            }
    wind_indices = [
        index
        for index, report_values in enumerate(physical_by_report)
        if "UGRD10M" in report_values and "VGRD10M" in report_values
    ]
    if wind_indices:
        u_grid, v_grid = rotate_earth_winds_to_hrrr_grid(
            [physical_by_report[index]["UGRD10M"] for index in wind_indices],
            [physical_by_report[index]["VGRD10M"] for index in wind_indices],
            station_longitudes[wind_indices],
            hrrr_grid_path,
        )
        for output_index, report_index in enumerate(wind_indices):
            physical_by_report[report_index]["UGRD10M"] = float(u_grid[output_index])
            physical_by_report[report_index]["VGRD10M"] = float(v_grid[output_index])
    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    station_ids_by_channel: dict[str, list[str]] = {}
    observation_times_by_channel: dict[str, list[str]] = {}
    receipt_times_by_channel: dict[str, list[str]] = {}
    grid_coordinates_by_channel: dict[str, list[list[float]]] = {}
    pressure_details_by_channel: dict[str, list[dict[str, float]]] = {}

    with xr.open_dataset(normalization_path) as normalization_dataset:
        for variable in variables:
            channel = channel_indices[variable]
            mean, standard_deviation = surface_normalization_stats(
                normalization_dataset, variable
            )
            report_indices = [
                index
                for index, report_values in enumerate(physical_by_report)
                if variable in report_values
            ]
            if not report_indices:
                LOGGER.warning("No selected METAR reports contain %s.", variable)
                continue
            physical = np.asarray(
                [physical_by_report[index][variable] for index in report_indices],
                dtype=np.float32,
            )
            model_space = (
                log_transform_array(physical).astype(np.float32)
                if variable in {"VIS", "HGTCC"}
                else physical
            )
            locations[channel] = np.column_stack(
                (
                    y_coordinates[report_indices],
                    x_coordinates[report_indices],
                    np.full(len(report_indices), surface_level, dtype=np.float32),
                )
            ).astype(np.float32)
            values[channel] = (
                (model_space - mean) / standard_deviation
            )[np.newaxis, :].astype(np.float32)
            key = str(channel)
            station_ids_by_channel[key] = [
                str(selected_reports[index]["icaoId"]).upper() for index in report_indices
            ]
            observation_times_by_channel[key] = [
                format_utc(_report_time(selected_reports[index]))
                for index in report_indices
            ]
            receipt_times_by_channel[key] = []
            for index in report_indices:
                try:
                    receipt_time = parse_awc_time(
                        selected_reports[index].get("receiptTime")
                    )
                except (TypeError, ValueError):
                    receipt_time = _report_time(selected_reports[index])
                receipt_times_by_channel[key].append(format_utc(receipt_time))
            grid_coordinates_by_channel[key] = [
                [
                    round(float(y_coordinates[index]), 4),
                    round(float(x_coordinates[index]), 4),
                ]
                for index in report_indices
            ]
            if variable == "PRES":
                pressure_details_by_channel[key] = [
                    pressure_details[index] for index in report_indices
                ]

    if not locations:
        raise ValueError("Selected METAR reports contain none of the configured variables.")
    observation_times = [_report_time(report) for report in selected_reports]
    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis_time,
        observation_time=max(observation_times),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "endpoint": (asset.request_url or cached_url).partition("?")[0],
            "request_url": asset.request_url or cached_url,
            "retrieved_at": format_utc(asset.retrieved_at or retrieved_at),
            "source_file": asset.path.name,
            "variables": list(variables),
            "wind_reference_frame": "hrrr_grid_relative",
            "channel_indices": {variable: channel_indices[variable] for variable in variables},
            "station_ids_by_channel": station_ids_by_channel,
            "observation_times_by_channel": observation_times_by_channel,
            "receipt_times_by_channel": receipt_times_by_channel,
            "fractional_grid_coordinates_by_channel": grid_coordinates_by_channel,
            "surface_pressure_details_by_channel": pressure_details_by_channel,
            "normalization_file": str(normalization_path),
            "transforms": {
                variable: "log1p"
                for variable in variables
                if variable in {"VIS", "HGTCC"}
            },
            "visibility_processing": (
                "AWC visib/IEM vsby statute miles strictly below the configured "
                "reporting ceiling converted to metres, then log1p"
            ),
            "maximum_assimilated_visibility_miles": (
                maximum_assimilated_visibility_miles
            ),
            "surface_pressure_processing": (
                "AWC altim hPa or IEM alti inches Hg converted to altimeter hPa, "
                "reversed through the standard-atmosphere elevation reduction to "
                "station pressure, then hydrostatically translated with observed "
                "virtual temperature to bilinearly sampled HRRR model terrain"
            ),
            "maximum_station_model_elevation_difference_m": maximum_elevation_difference,
            "cloud_cover_processing": (
                "greatest SKC/FEW/SCT/BKN/OVC/VV layer mapped to midpoint percent; "
                "automated or threshold-based clear/no-cloud-detected codes omitted "
                "as right-censored"
            ),
            "cloud_ceiling_processing": (
                "lowest BKN/OVC/OVX/VV base in feet AGL plus station elevation, "
                "converted from geometric MSL height to geopotential metres and log1p"
            ),
            "time_selection": (
                "nearest_to_analysis_per_station_with_estimated_receipt_at_observation_time"
                if asset.provider == "Iowa Environmental Mesonet ASOS archive"
                else "nearest_to_analysis_per_station_with_receipt_before_window_end"
            ),
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances=None)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(output_path)
    LOGGER.info(
        "Saved %d METAR point values across %d channels to %s.",
        sum(array.shape[1] for array in values.values()),
        len(values),
        output_path,
    )
    return observations
