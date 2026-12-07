"""Operational and historical METAR retrieval and point preparation.

Recent decoded reports come from the NOAA Aviation Weather Center Data API;
older reports fall back to the Iowa Environmental Mesonet ASOS archive.
Preparation keeps reports observed inside the configured assimilation window.
AWC receipt timestamps enforce operational causality, while IEM reports use the
observation time as an explicitly documented receipt-time estimate. The newest
eligible report per station is converted to model units, projected to fractional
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


LOGGER = logging.getLogger(__name__)
_AWC_METAR_ENDPOINT = "https://aviationweather.gov/api/data/metar"
_IEM_ASOS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_KNOTS_TO_METERS_PER_SECOND = 0.5144444444444445
_STATUTE_MILES_TO_METERS = 1609.344
_SUPPORTED_VARIABLES = frozenset(
    {"T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"}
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
        "station", "valid", "lon", "lat", "tmpf", "dwpf", "drct", "sknt", "mslp", "vsby"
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
        ("data", "vsby"),
        ("sts", format_utc(window_start)),
        ("ets", format_utc(request_end)),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "yes"),
        ("elev", "no"),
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
    """Select the newest causally available report for every ICAO station."""
    analysis = as_utc(analysis_time)
    window_start = analysis - timedelta(
        minutes=config.assimilation_window.before_minutes
    )
    window_end = analysis + timedelta(
        minutes=config.assimilation_window.after_minutes
    )
    require_receipt = bool(config.options.get("require_receipt_time", True))
    selected: dict[str, tuple[datetime, datetime, dict[str, Any]]] = {}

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

        previous = selected.get(station_id)
        candidate = (observation_time, receipt_time, report)
        if previous is None or candidate[:2] > previous[:2]:
            selected[station_id] = candidate

    return [selected[key][2] for key in sorted(selected)]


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


def _normalization_stats(dataset: Any, variable_name: str) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(
            f"Normalization file does not contain METAR variable {variable_name!r}."
        )
    statistics = np.asarray(dataset[variable_name].values)
    if statistics.ndim == 0 or statistics.shape[0] < 2:
        raise ValueError(
            f"Normalization statistics for {variable_name!r} must contain mean and std."
        )
    mean = float(np.nanmean(statistics[0]))
    standard_deviation = float(np.nanmean(statistics[1]))
    if not np.isfinite(mean):
        raise ValueError(f"Normalization mean for {variable_name!r} must be finite.")
    if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError(
            f"Normalization std for {variable_name!r} must be finite and positive."
        )
    return mean, standard_deviation


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _visibility_meters(value: Any) -> float | None:
    """Convert decoded METAR visibility in statute miles to metres."""
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("+"):
            value = value[:-1]
    visibility_miles = _finite_number(value)
    if visibility_miles is None or visibility_miles < 0.0:
        return None
    visibility_meters = visibility_miles * _STATUTE_MILES_TO_METERS
    return visibility_meters if visibility_meters <= 100_000.0 else None


def _physical_values(report: Mapping[str, Any]) -> dict[str, float]:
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
    visibility = _visibility_meters(report.get("visib"))
    if visibility is not None:
        values["VIS"] = visibility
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
    if "channel_indices" not in config.options:
        raise ValueError("METAR configuration must define options.channel_indices.")
    channel_indices = {
        str(key): int(value)
        for key, value in dict(config.options["channel_indices"]).items()
    }
    missing_channels = sorted(set(variables) - channel_indices.keys())
    if missing_channels:
        raise ValueError(
            "METAR channel_indices is missing configured variables: "
            f"{missing_channels}."
        )
    if any(channel_indices[variable] < 0 for variable in variables):
        raise ValueError("METAR channel indices must be non-negative.")
    if len({channel_indices[variable] for variable in variables}) != len(variables):
        raise ValueError("Configured METAR variables must use unique channel indices.")

    if "error_stddevs" not in config.options:
        raise ValueError("METAR configuration must define options.error_stddevs.")
    error_stddevs = {
        str(key): float(value)
        for key, value in dict(config.options["error_stddevs"]).items()
    }
    missing_errors = sorted(set(variables) - error_stddevs.keys())
    if missing_errors:
        raise ValueError(
            "METAR error_stddevs is missing configured variables: "
            f"{missing_errors}."
        )
    for variable in variables:
        if not np.isfinite(error_stddevs[variable]) or error_stddevs[variable] <= 0.0:
            raise ValueError(f"METAR error stddev for {variable} must be finite and positive.")
    surface_level = float(config.options.get("surface_level", 20.0))
    if not np.isfinite(surface_level) or surface_level < 0.0:
        raise ValueError("METAR surface_level must be finite and non-negative.")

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
    fractional_coordinates = fractional_coordinates[on_grid]
    if not selected_reports:
        raise ValueError("No selected METAR stations are inside the HRRR grid domain.")
    y_coordinates = fractional_coordinates[:, 0]
    x_coordinates = fractional_coordinates[:, 1]

    physical_by_report = [_physical_values(report) for report in selected_reports]
    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    station_ids_by_channel: dict[str, list[str]] = {}
    observation_times_by_channel: dict[str, list[str]] = {}
    receipt_times_by_channel: dict[str, list[str]] = {}
    grid_coordinates_by_channel: dict[str, list[list[float]]] = {}

    with xr.open_dataset(normalization_path) as normalization_dataset:
        for variable in variables:
            channel = channel_indices[variable]
            mean, standard_deviation = _normalization_stats(normalization_dataset, variable)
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
                if variable == "VIS"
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
            if variable == "VIS":
                # First-order propagation through log(1 + visibility) keeps
                # the configured error in physical metres while matching the
                # model's transformed visibility channel.
                transformed_error = error_stddevs[variable] / (1.0 + physical)
                variances[channel] = np.square(
                    transformed_error / standard_deviation
                )[np.newaxis, :].astype(np.float32)
            else:
                normalized_variance = (
                    error_stddevs[variable] / standard_deviation
                ) ** 2
                variances[channel] = np.full(
                    values[channel].shape, normalized_variance, dtype=np.float32
                )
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
            "channel_indices": {variable: channel_indices[variable] for variable in variables},
            "station_ids_by_channel": station_ids_by_channel,
            "observation_times_by_channel": observation_times_by_channel,
            "receipt_times_by_channel": receipt_times_by_channel,
            "fractional_grid_coordinates_by_channel": grid_coordinates_by_channel,
            "normalization_file": str(normalization_path),
            "transforms": {"VIS": "log1p"} if "VIS" in variables else {},
            "visibility_processing": (
                "AWC visib/IEM vsby statute miles converted to metres, then log1p"
            ),
            "time_selection": (
                "newest_per_station_with_estimated_receipt_at_observation_time"
                if asset.provider == "Iowa Environmental Mesonet ASOS archive"
                else "newest_per_station_with_receipt_before_window_end"
            ),
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances)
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
