"""Shared retrieval helpers for hourly MADIS gzip-compressed NetCDF files."""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import logging
import os
from pathlib import Path
import time
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..config import ObservationSourceConfig
from ..schema import as_utc


HttpGet = Callable[[str, float, str, str | None, str | None], bytes]


@dataclass(frozen=True)
class HourlyArchiveFiles:
    """Local files and provenance returned by shared MADIS retrieval helpers."""

    paths: tuple[Path, ...]
    request_urls: tuple[str, ...]
    retrieved_at: datetime


def hours_in_window(
    analysis_time: datetime, config: ObservationSourceConfig
) -> tuple[datetime, ...]:
    """Return UTC hours intersecting a source's assimilation window."""
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    cursor = start.replace(minute=0, second=0, microsecond=0)
    hours: list[datetime] = []
    while cursor <= end:
        hours.append(cursor)
        cursor += timedelta(hours=1)
    return tuple(hours)


def request_url(
    hour: datetime,
    config: ObservationSourceConfig,
    *,
    default_endpoint: str,
    default_archive_root: str,
    default_dataset_path: str,
) -> str:
    """Build and validate one MADIS hourly archive URL."""
    endpoint = str(config.options.get("endpoint", default_endpoint)).rstrip("/")
    archive_root = str(
        config.options.get("archive_root", default_archive_root)
    ).strip("/")
    dataset_path = str(
        config.options.get("dataset_path", default_dataset_path)
    ).strip("/")
    if not endpoint or not archive_root or not dataset_path:
        raise ValueError(
            "MADIS endpoint, archive_root, and dataset_path must not be empty."
        )
    return (
        f"{endpoint}/{archive_root}/{hour:%Y/%m/%d}/{dataset_path}/"
        f"{hour:%Y%m%d_%H00}.gz"
    )


def request_urls(
    hour: datetime,
    config: ObservationSourceConfig,
    *,
    default_endpoint: str,
    default_archive_root: str,
    default_dataset_path: str,
) -> tuple[str, ...]:
    """Return archive and optional rolling real-time URLs for one hour."""
    archive_url = request_url(
        hour,
        config,
        default_endpoint=default_endpoint,
        default_archive_root=default_archive_root,
        default_dataset_path=default_dataset_path,
    )
    realtime_root_option = config.options.get("realtime_root")
    if realtime_root_option is None:
        return (archive_url,)

    endpoint = str(config.options.get("endpoint", default_endpoint)).rstrip("/")
    realtime_root = str(realtime_root_option).strip("/")
    dataset_path = str(
        config.options.get("dataset_path", default_dataset_path)
    ).strip("/")
    if not realtime_root:
        raise ValueError("MADIS realtime_root must not be empty when configured.")
    realtime_url = (
        f"{endpoint}/{realtime_root}/{dataset_path}/{hour:%Y%m%d_%H00}.gz"
    )
    if realtime_url == archive_url:
        return (archive_url,)
    return archive_url, realtime_url


def _provenance_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".url")


def _cached_request_url(path: Path, fallback_url: str) -> str:
    provenance_path = _provenance_path(path)
    if provenance_path.is_file():
        cached_url = provenance_path.read_text(encoding="utf-8").strip()
        if cached_url:
            return cached_url
    return fallback_url


def default_http_get(
    url: str,
    timeout_seconds: float,
    user_agent: str,
    username: str | None,
    password: str | None,
    *,
    request_error: type[RuntimeError],
) -> bytes:
    """Fetch one archive and classify permanent HTTP failures."""
    headers = {
        "Accept": "application/gzip,application/octet-stream",
        "User-Agent": user_agent,
    }
    if username:
        token = base64.b64encode(f"{username}:{password or ''}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", response.getcode()))
            if status != 200:
                raise OSError(f"MADIS returned HTTP {status} for {url}.")
            return response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (404, 408, 429):
            raise request_error(
                f"MADIS returned permanent HTTP {exc.code} for {url}."
            ) from exc
        raise


def decode_netcdf_payload(payload: bytes, url: str) -> bytes:
    """Decompress and minimally identify a NetCDF payload."""
    try:
        decoded = gzip.decompress(payload)
    except (EOFError, OSError) as exc:
        raise ValueError(f"MADIS payload from {url} is not valid gzip data.") from exc
    if not decoded.startswith((b"CDF", b"\x89HDF")):
        raise ValueError(f"MADIS payload from {url} is not NetCDF.")
    return decoded


def download_hourly_archive(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    file_prefix: str,
    label: str,
    default_endpoint: str,
    default_archive_root: str,
    default_dataset_path: str,
    default_user_agent: str,
    request_error: type[RuntimeError],
    availability_error: type[RuntimeError],
    http_get: HttpGet | None = None,
    now: Callable[[], datetime] | None = None,
    cached_retrieved_at: Literal["mtime", "now"] = "mtime",
    logger: logging.Logger | None = None,
) -> HourlyArchiveFiles:
    """Download and atomically cache all hourly files intersecting the window."""
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(config.options.get("request_timeout_seconds", 60.0))
    if attempts < 1 or retry_seconds < 0.0 or timeout_seconds <= 0.0:
        raise ValueError(f"Invalid {label} retry or timeout settings.")

    user_agent = str(config.options.get("user_agent", default_user_agent)).strip()
    if not user_agent:
        raise ValueError(f"{label} user_agent must not be empty.")
    username = os.environ.get(str(config.options.get("username_env", "MADIS_USERNAME")))
    password = os.environ.get(str(config.options.get("password_env", "MADIS_PASSWORD")))
    if http_get is None:
        transport: HttpGet = lambda url, timeout, agent, user, secret: default_http_get(
            url,
            timeout,
            agent,
            user,
            secret,
            request_error=request_error,
        )
    else:
        transport = http_get

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    urls: list[str] = []
    downloaded_any = False
    for hour in hours_in_window(analysis_time, config):
        candidate_urls = request_urls(
            hour,
            config,
            default_endpoint=default_endpoint,
            default_archive_root=default_archive_root,
            default_dataset_path=default_dataset_path,
        )
        path = directory / f"{file_prefix}_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(_cached_request_url(path, candidate_urls[0]))
            continue

        temporary_path = path.with_suffix(path.suffix + ".part")
        provenance_path = _provenance_path(path)
        temporary_provenance_path = provenance_path.with_suffix(
            provenance_path.suffix + ".part"
        )
        downloaded = False
        try:
            for url in candidate_urls:
                unavailable = False
                for attempt in range(1, attempts + 1):
                    try:
                        payload = transport(
                            url, timeout_seconds, user_agent, username, password
                        )
                        temporary_path.write_bytes(decode_netcdf_payload(payload, url))
                        temporary_provenance_path.write_text(
                            url + "\n", encoding="utf-8"
                        )
                        os.replace(temporary_path, path)
                        os.replace(temporary_provenance_path, provenance_path)
                        paths.append(path)
                        urls.append(url)
                        downloaded_any = True
                        downloaded = True
                        break
                    except HTTPError as exc:
                        if exc.code == 404:
                            unavailable = True
                            break
                        if 400 <= exc.code < 500 and exc.code not in (408, 429):
                            raise request_error(
                                f"MADIS returned permanent HTTP {exc.code} for {url}."
                            ) from exc
                        if attempt == attempts:
                            raise RuntimeError(
                                f"Failed to download {label} from {url}."
                            ) from exc
                    except request_error:
                        raise
                    except (URLError, OSError, ValueError) as exc:
                        if attempt == attempts:
                            raise RuntimeError(
                                f"Failed to download {label} from {url}."
                            ) from exc
                    finally:
                        temporary_path.unlink(missing_ok=True)
                    if attempt < attempts:
                        time.sleep(retry_seconds)
                if downloaded:
                    break
                if not unavailable:
                    break
        finally:
            temporary_path.unlink(missing_ok=True)
            temporary_provenance_path.unlink(missing_ok=True)
        if not downloaded and logger is not None:
            logger.info("No %s file was published for %s.", label, hour.isoformat())

    if not paths:
        raise availability_error(
            f"No {label} files were available inside the assimilation window."
        )
    if downloaded_any or cached_retrieved_at == "now":
        retrieved_at = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    else:
        retrieved_at = datetime.fromtimestamp(
            max(path.stat().st_mtime for path in paths), tz=timezone.utc
        )
    return HourlyArchiveFiles(tuple(paths), tuple(urls), retrieved_at)


def find_local_hourly_archive(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
    *,
    file_prefix: str,
    label: str,
    default_endpoint: str,
    default_archive_root: str,
    default_dataset_path: str,
) -> HourlyArchiveFiles:
    """Find non-empty cached hourly files intersecting a configured window."""
    paths: list[Path] = []
    urls: list[str] = []
    directory = Path(directory)
    for hour in hours_in_window(analysis_time, config):
        path = directory / f"{file_prefix}_{hour:%Y%m%dT%H0000Z}.nc"
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            urls.append(
                _cached_request_url(
                    path,
                    request_url(
                        hour,
                        config,
                        default_endpoint=default_endpoint,
                        default_archive_root=default_archive_root,
                        default_dataset_path=default_dataset_path,
                    ),
                )
            )
    if not paths:
        raise FileNotFoundError(f"No cached {label} files found in {directory}.")
    retrieved_at = datetime.fromtimestamp(
        max(path.stat().st_mtime for path in paths), tz=timezone.utc
    )
    return HourlyArchiveFiles(tuple(paths), tuple(urls), retrieved_at)


def explicit_archive_file(path: str | Path, *, label: str) -> HourlyArchiveFiles:
    """Construct shared provenance for one explicit, non-empty archive file."""
    resolved = Path(path).resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise FileNotFoundError(f"{label} file does not exist or is empty: {path}.")
    return HourlyArchiveFiles(
        (resolved,),
        (resolved.as_uri(),),
        datetime.fromtimestamp(resolved.stat().st_mtime, tz=timezone.utc),
    )
