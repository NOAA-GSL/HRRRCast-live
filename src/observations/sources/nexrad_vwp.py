"""Public NOAA NEXRAD Level III VAD Wind Profile observations.

The operational VAD Wind Profile is NEXRAD Level III product 48 and uses the
``NVW`` archive mnemonic.  Unidata publishes the native binary products in the
public, anonymous ``unidata-nexrad-level3`` S3 bucket using flat keys such as
``JAX_NVW_2024_05_06_23_31_42``.  This module performs time-windowed,
publication-time-causal discovery, retrying atomic downloads, and writes JSON
provenance beside every cached object. Native products are decoded with
``metpy.io.Level3File``. The VAD algorithm table supplies component winds and
RMS residuals at geometric altitudes; pressure channels are assigned only
through an explicit configured model-level height mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import importlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np
import xarray as xr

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
_BUCKET = "unidata-nexrad-level3"
_PRODUCT = "NVW"
_PROVIDER = "NOAA NEXRAD via Unidata NODD"
_PROVENANCE_SCHEMA = "noaa-nexrad-level3-vwp-cache-v1"
_PRESSURE_VARIABLE_ORDER = ("UGRD", "VGRD", "VVEL", "TMP", "HGT", "SPFH")
_SUPPORTED_VARIABLES = frozenset({"UGRD", "VGRD"})
_KNOTS_TO_METERS_PER_SECOND = 0.5144444444444445
_HUNDRED_FEET_TO_METERS = 30.48
_KEY_PATTERN = re.compile(
    r"(?:^|/)(?P<radar>[A-Z0-9]{3})_NVW_"
    r"(?P<year>\d{4})_(?P<month>\d{2})_(?P<day>\d{2})_"
    r"(?P<hour>\d{2})_(?P<minute>\d{2})_(?P<second>\d{2})$",
    re.IGNORECASE,
)


class ObjectStore(Protocol):
    """Minimal anonymous object-store interface used by retrieval."""

    def ls(self, path: str, detail: bool = False) -> Sequence[Any]: ...

    def info(self, path: str) -> Mapping[str, Any]: ...

    def open(self, path: str, mode: str = "rb") -> Any: ...


class _PublicS3HttpsStore:
    """Minimal public-S3 client using direct, bounded HTTPS requests."""

    def __init__(self, bucket: str, timeout_seconds: float) -> None:
        self.bucket = bucket
        self.timeout_seconds = timeout_seconds
        self.endpoint = f"https://{bucket}.s3.amazonaws.com"

    def _key(self, path: str) -> str:
        prefix = f"{self.bucket}/"
        return path[len(prefix) :] if path.startswith(prefix) else path.lstrip("/")

    def _request(self, url: str, *, method: str = "GET") -> Any:
        request = Request(
            url,
            method=method,
            headers={"User-Agent": "HRRRCast-live NEXRAD VWP retrieval"},
        )
        try:
            return urlopen(request, timeout=self.timeout_seconds)
        except HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(url) from exc
            raise OSError(f"Public S3 request failed with HTTP {exc.code}: {url}") from exc
        except URLError as exc:
            raise OSError(f"Unable to connect to public S3 endpoint {url}: {exc.reason}") from exc

    def ls(self, path: str, detail: bool = False) -> Sequence[Any]:
        prefix = self._key(path)
        entries: list[dict[str, Any]] = []
        continuation: str | None = None
        while True:
            parameters = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if continuation is not None:
                parameters["continuation-token"] = continuation
            url = f"{self.endpoint}/?{urlencode(parameters)}"
            with self._request(url) as response:
                try:
                    root = ET.fromstring(response.read())
                except ET.ParseError as exc:
                    raise OSError(f"Invalid XML returned by public S3 listing {url}.") from exc
            namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            for item in root.findall("s3:Contents", namespace):
                key = item.findtext("s3:Key", namespaces=namespace)
                if key is None:
                    continue
                entries.append(
                    {
                        "name": f"{self.bucket}/{key}",
                        "LastModified": item.findtext("s3:LastModified", namespaces=namespace),
                        "Size": int(item.findtext("s3:Size", "0", namespace)),
                        "ETag": item.findtext("s3:ETag", namespaces=namespace),
                    }
                )
            if root.findtext("s3:IsTruncated", "false", namespace).lower() != "true":
                break
            continuation = root.findtext("s3:NextContinuationToken", namespaces=namespace)
            if not continuation:
                raise OSError("Truncated public S3 listing omitted its continuation token.")
        if detail:
            return entries
        return [str(entry["name"]) for entry in entries]

    def info(self, path: str) -> Mapping[str, Any]:
        key = self._key(path)
        url = f"{self.endpoint}/{quote(key, safe='/')}"
        with self._request(url, method="HEAD") as response:
            return {
                "name": f"{self.bucket}/{key}",
                "LastModified": response.headers.get("Last-Modified"),
                "Size": int(response.headers.get("Content-Length", "0")),
                "ETag": response.headers.get("ETag"),
            }

    def open(self, path: str, mode: str = "rb") -> Any:
        if mode != "rb":
            raise ValueError("The public NEXRAD S3 store supports only binary reads.")
        key = self._key(path)
        return self._request(f"{self.endpoint}/{quote(key, safe='/')}")


class NexradVwpAvailabilityError(RuntimeError):
    """No causally available VWP object exists in the requested window."""


class NexradVwpDecodingError(RuntimeError):
    """A native Level III VWP cannot be decoded safely in this environment."""


# More descriptive alias for preparation callers.
NexradVwpPreparationError = NexradVwpDecodingError


@dataclass(frozen=True)
class NexradVwpAsset:
    """A set of cached native VWP products and complete retrieval provenance."""

    paths: tuple[Path, ...]
    object_keys: tuple[str, ...]
    radar_ids: tuple[str, ...]
    observation_times: tuple[datetime, ...]
    publication_times: tuple[datetime | None, ...]
    retrieved_at: datetime
    manifest_path: Path | None = None
    provider: str = _PROVIDER

    def __post_init__(self) -> None:
        count = len(self.paths)
        if count == 0:
            raise ValueError("A NEXRAD VWP asset must contain at least one product.")
        if any(
            len(values) != count
            for values in (
                self.object_keys,
                self.radar_ids,
                self.observation_times,
                self.publication_times,
            )
        ):
            raise ValueError("NEXRAD VWP asset fields must have equal lengths.")
        object.__setattr__(self, "paths", tuple(Path(path) for path in self.paths))
        object.__setattr__(
            self, "observation_times", tuple(as_utc(value) for value in self.observation_times)
        )
        object.__setattr__(
            self,
            "publication_times",
            tuple(as_utc(value) if value is not None else None for value in self.publication_times),
        )
        object.__setattr__(self, "retrieved_at", as_utc(self.retrieved_at))
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path))

    @property
    def path(self) -> Path:
        """Return the first path for generic asset logging."""
        return self.paths[0]

    @property
    def observation_time(self) -> datetime:
        """Return the newest product time represented by this asset."""
        return max(self.observation_times)


@dataclass(frozen=True)
class _Candidate:
    object_key: str
    radar_id: str
    observation_time: datetime
    publication_time: datetime | None
    size: int | None
    etag: str | None


@dataclass(frozen=True)
class NexradVwpLevel:
    """One row from the native Product 48 VAD algorithm output table."""

    height_msl_m: float
    u_wind_mps: float
    v_wind_mps: float
    direction_degrees: float
    speed_knots: float
    rms_knots: float


@dataclass(frozen=True)
class _DecodedVwp:
    radar_id: str
    latitude: float
    longitude: float
    radar_height_m: float
    observation_time: datetime
    generation_time: datetime
    levels: tuple[NexradVwpLevel, ...]


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type not in {"nexrad_vwp", "nexrad_vad"}:
        raise ValueError(
            f"NEXRAD VWP {operation} requires source_type='nexrad_vwp' "
            "or 'nexrad_vad'."
        )
    if config.representation is not ObservationKind.POINT:
        raise ValueError("NEXRAD VWP observations must use the point representation.")


def _radar_id(value: object) -> tuple[str, str]:
    supplied = str(value).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{3,4}", supplied):
        raise ValueError(f"Invalid NEXRAD radar ID {value!r}; expected ABC or KABC.")
    archive_id = supplied[-3:]
    canonical = supplied if len(supplied) == 4 else supplied
    return canonical, archive_id


def _configured_radars(config: ObservationSourceConfig) -> tuple[tuple[str, str], ...]:
    values = config.options.get("radar_ids")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError("NEXRAD VWP options.radar_ids must be a non-empty sequence.")
    radars = tuple(_radar_id(value) for value in values)
    archives = [archive for _, archive in radars]
    if len(set(archives)) != len(archives):
        raise ValueError("NEXRAD VWP radar_ids must be unique after archive normalization.")
    return radars


def _vad_time_from_path(path: str | Path) -> datetime:
    """Parse the UTC product time from an official NVW object key."""
    match = _KEY_PATTERN.search(str(path))
    if match is None:
        raise ValueError(f"Not a NEXRAD Level III NVW object key: {path}.")
    try:
        return datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp in NEXRAD NVW object key: {path}.") from exc


def _vad_radar_from_path(path: str | Path) -> str:
    """Parse the three-character archive radar ID from an NVW object key."""
    match = _KEY_PATTERN.search(str(path))
    if match is None:
        raise ValueError(f"Not a NEXRAD Level III NVW object key: {path}.")
    return match.group("radar").upper()


# Public spellings that name the actual Level III product.
vwp_time_from_path = _vad_time_from_path
vwp_radar_from_path = _vad_radar_from_path


def _metadata_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return as_utc(value)
    if value is None:
        return None
    try:
        return parse_datetime(str(value))
    except (TypeError, ValueError):
        return None


def _publication_time(info: Mapping[str, Any]) -> datetime | None:
    for key in ("LastModified", "last_modified", "mtime", "updated"):
        parsed = _metadata_time(info.get(key))
        if parsed is not None:
            return parsed
    return None


def _object_name(info: Mapping[str, Any]) -> str | None:
    for key in ("name", "Key", "key"):
        value = info.get(key)
        if value:
            return str(value)
    return None


def _object_size(info: Mapping[str, Any]) -> int | None:
    value = info.get("size", info.get("Size"))
    if value is None:
        return None
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def _object_etag(info: Mapping[str, Any]) -> str | None:
    value = info.get("ETag", info.get("etag"))
    return str(value).strip('"') if value is not None else None


def _dates_covering(start: datetime, end: datetime) -> tuple[datetime, ...]:
    cursor = start.replace(hour=0, minute=0, second=0, microsecond=0)
    final = end.replace(hour=0, minute=0, second=0, microsecond=0)
    days: list[datetime] = []
    while cursor <= final:
        days.append(cursor)
        cursor += timedelta(days=1)
    return tuple(days)


def _listing(filesystem: ObjectStore, prefix: str) -> Sequence[Any]:
    try:
        return filesystem.ls(prefix, detail=True)
    except TypeError:
        # Small test doubles and some fsspec implementations expose only ls(path).
        return filesystem.ls(prefix)


def _create_anonymous_s3_filesystem(timeout_seconds: float) -> ObjectStore:
    """Create anonymous S3 access with bounded connection and read waits."""
    try:
        s3fs = importlib.import_module("s3fs")
    except ImportError as exc:
        raise ImportError(
            "NEXRAD VWP retrieval requires 's3fs' (install s3fs); access is "
            "anonymous and needs no AWS credentials."
        ) from exc
    return s3fs.S3FileSystem(
        anon=True,
        config_kwargs={
            "connect_timeout": timeout_seconds,
            "read_timeout": timeout_seconds,
            # The caller owns retries. Avoid multiplying each configured
            # attempt by botocore's otherwise invisible retry loop.
            "retries": {"max_attempts": 0},
        },
    )


def find_nearest_vwp(
    filesystem: ObjectStore,
    analysis_time: datetime,
    *,
    radar_id: str,
    before_minutes: int,
    after_minutes: int,
    availability_cutoff: datetime | None = None,
    require_publication_time: bool = True,
) -> tuple[str, datetime, datetime | None]:
    """Find one radar's nearest causally published product-48 object.

    Product times are restricted to the inclusive assimilation window.  When a
    cutoff is supplied, objects with a known S3 ``LastModified`` later than the
    cutoff are excluded.  If ``require_publication_time`` is true, candidates
    without that metadata are excluded rather than treated as causally safe.
    """
    if before_minutes < 0 or after_minutes < 0:
        raise ValueError("NEXRAD VWP discovery windows must be non-negative.")
    _, archive_id = _radar_id(radar_id)
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=before_minutes)
    end = analysis + timedelta(minutes=after_minutes)
    cutoff = as_utc(availability_cutoff) if availability_cutoff is not None else None
    candidates: list[_Candidate] = []

    for day in _dates_covering(start, end):
        prefix = f"{_BUCKET}/{archive_id}_{_PRODUCT}_{day:%Y_%m_%d}"
        try:
            listed = _listing(filesystem, prefix)
        except FileNotFoundError:
            continue
        for item in listed:
            if isinstance(item, Mapping):
                info = item
                key = _object_name(info)
            else:
                key = str(item)
                try:
                    info = filesystem.info(key)
                except (FileNotFoundError, OSError):
                    continue
            if key is None:
                continue
            if not key.startswith(f"{_BUCKET}/"):
                key = f"{_BUCKET}/{key.lstrip('/')}"
            try:
                observed = _vad_time_from_path(key)
            except ValueError:
                continue
            if not start <= observed <= end or _vad_radar_from_path(key) != archive_id:
                continue
            published = _publication_time(info)
            if require_publication_time and published is None:
                continue
            if cutoff is not None and published is not None and published > cutoff:
                continue
            candidates.append(
                _Candidate(
                    key,
                    archive_id,
                    observed,
                    published,
                    _object_size(info),
                    _object_etag(info),
                )
            )

    if not candidates:
        raise NexradVwpAvailabilityError(
            f"No causally available {_PRODUCT} product for radar {radar_id!r} "
            f"within {before_minutes} minutes before or {after_minutes} minutes "
            f"after {format_utc(analysis)}."
        )
    selected = min(
        candidates,
        key=lambda item: (
            abs(item.observation_time - analysis),
            item.observation_time,
            item.object_key,
        ),
    )
    return selected.object_key, selected.observation_time, selected.publication_time


# VAD is the algorithm; VWP/NVW is the distributed product.
find_nearest_vad = find_nearest_vwp


def _candidate_from_key(
    filesystem: ObjectStore,
    key: str,
    radar_id: str,
    observation_time: datetime,
    publication_time: datetime | None,
) -> _Candidate:
    try:
        info = filesystem.info(key)
    except (FileNotFoundError, OSError) as exc:
        raise NexradVwpAvailabilityError(f"NEXRAD VWP object disappeared: {key}.") from exc
    return _Candidate(
        key,
        radar_id,
        observation_time,
        publication_time if publication_time is not None else _publication_time(info),
        _object_size(info),
        _object_etag(info),
    )


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        temporary.write_text(
            json.dumps(dict(payload), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _download_candidate(
    filesystem: ObjectStore,
    candidate: _Candidate,
    output_directory: Path,
    *,
    attempts: int,
    retry_seconds: float,
    retrieved_at: datetime,
) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / Path(candidate.object_key).name
    sidecar = output_path.with_name(output_path.name + ".provenance.json")
    if output_path.is_file() and output_path.stat().st_size > 0:
        size_matches = candidate.size is None or output_path.stat().st_size == candidate.size
        if size_matches and sidecar.is_file():
            try:
                provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                provenance = None
            if (
                isinstance(provenance, dict)
                and provenance.get("schema") == _PROVENANCE_SCHEMA
                and provenance.get("object_key") == candidate.object_key
                and (candidate.etag is None or provenance.get("etag") == candidate.etag)
            ):
                return output_path

    temporary = output_path.with_name(output_path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with filesystem.open(candidate.object_key, "rb") as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            downloaded_size = temporary.stat().st_size
            if downloaded_size == 0:
                raise OSError(f"Downloaded empty NEXRAD VWP object {candidate.object_key}.")
            if candidate.size is not None and downloaded_size != candidate.size:
                raise OSError(
                    f"Incomplete NEXRAD VWP download for {candidate.object_key}: "
                    f"got {downloaded_size} of {candidate.size} bytes."
                )
            os.replace(temporary, output_path)
            _atomic_json(
                sidecar,
                {
                    "schema": _PROVENANCE_SCHEMA,
                    "provider": _PROVIDER,
                    "bucket": _BUCKET,
                    "product_code": 48,
                    "product_mnemonic": _PRODUCT,
                    "object_key": candidate.object_key,
                    "object_url": f"https://{_BUCKET}.s3.amazonaws.com/{Path(candidate.object_key).name}",
                    "radar_id": candidate.radar_id,
                    "observation_time": format_utc(candidate.observation_time),
                    "publication_time": (
                        format_utc(candidate.publication_time)
                        if candidate.publication_time is not None
                        else None
                    ),
                    "retrieved_at": format_utc(retrieved_at),
                    "size": downloaded_size,
                    "etag": candidate.etag,
                    "format": "native binary NEXRAD Level III Product 48 (NVW)",
                },
            )
            return output_path
        except (OSError, RuntimeError) as exc:
            temporary.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(
                    f"Failed to download NEXRAD VWP object after {attempts} attempts: "
                    f"{candidate.object_key}."
                ) from exc
            LOGGER.warning(
                "NEXRAD VWP download attempt %d/%d failed for %s: %s; retrying.",
                attempt,
                attempts,
                candidate.object_key,
                exc,
            )
            if retry_seconds:
                time.sleep(retry_seconds)
        finally:
            temporary.unlink(missing_ok=True)
    raise AssertionError("NEXRAD VWP retry loop terminated unexpectedly.")


def download_nexrad_vwp(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
    *,
    now: Any | None = None,
) -> NexradVwpAsset:
    """Download the nearest causally available NVW product for each radar."""
    _validate_source(config, "retrieval")
    radars = _configured_radars(config)
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    timeout_seconds = float(config.options.get("request_timeout_seconds", 30.0))
    cutoff_minutes = float(
        config.options.get("availability_cutoff_minutes_before_analysis", 0.0)
    )
    if (
        attempts < 1
        or not np.isfinite(retry_seconds)
        or retry_seconds < 0.0
        or not np.isfinite(timeout_seconds)
        or timeout_seconds <= 0.0
        or not np.isfinite(cutoff_minutes)
        or cutoff_minutes < 0.0
    ):
        raise ValueError(
            "NEXRAD VWP retry delays and availability cutoffs must be finite and "
            "non-negative; request_timeout_seconds must be finite and positive."
        )
    if filesystem is None:
        backend = str(config.options.get("object_store_backend", "https")).lower()
        if backend == "https":
            filesystem = _PublicS3HttpsStore(_BUCKET, timeout_seconds)
        elif backend == "s3fs":
            filesystem = _create_anonymous_s3_filesystem(timeout_seconds)
        else:
            raise ValueError(
                "NEXRAD VWP object_store_backend must be 'https' or 's3fs'."
            )

    analysis = as_utc(analysis_time)
    cutoff = analysis - timedelta(minutes=cutoff_minutes)
    require_publication = bool(config.options.get("require_publication_time", True))
    allow_partial = bool(config.options.get("allow_partial_radars", True))
    selected: list[_Candidate] = []
    missing: list[str] = []
    for configured_id, archive_id in radars:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                key, observed, published = find_nearest_vwp(
                    filesystem,
                    analysis,
                    radar_id=archive_id,
                    before_minutes=config.assimilation_window.before_minutes,
                    after_minutes=config.assimilation_window.after_minutes,
                    availability_cutoff=cutoff,
                    require_publication_time=require_publication,
                )
                selected.append(
                    _candidate_from_key(filesystem, key, configured_id, observed, published)
                )
                break
            except NexradVwpAvailabilityError as exc:
                last_error = exc
                # Absence is deterministic after a successful listing; do not retry it.
                break
            except (OSError, RuntimeError) as exc:
                last_error = exc
                if attempt == attempts:
                    raise RuntimeError(
                        f"Unable to query the NEXRAD VWP S3 archive for radar "
                        f"{configured_id} after {attempts} attempts. Check outbound "
                        f"HTTPS access to {_BUCKET}.s3.amazonaws.com."
                    ) from exc
                if retry_seconds:
                    time.sleep(retry_seconds)
        else:
            pass
        if not any(item.radar_id == configured_id for item in selected):
            missing.append(configured_id)
            if not allow_partial and last_error is not None:
                raise NexradVwpAvailabilityError(str(last_error)) from last_error

    if not selected:
        raise NexradVwpAvailabilityError(
            "No configured radar had a causally available NEXRAD Level III NVW "
            f"product; unavailable radars: {', '.join(missing)}."
        )

    retrieved_at = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    directory = Path(output_directory)
    paths = tuple(
        _download_candidate(
            filesystem,
            candidate,
            directory,
            attempts=attempts,
            retry_seconds=retry_seconds,
            retrieved_at=retrieved_at,
        )
        for candidate in selected
    )
    manifest_path = directory / f"nexrad_vwp_{analysis:%Y%m%dT%H%M%SZ}.json"
    _atomic_json(
        manifest_path,
        {
            "schema": _PROVENANCE_SCHEMA,
            "provider": _PROVIDER,
            "analysis_time": format_utc(analysis),
            "availability_cutoff": format_utc(cutoff),
            "retrieved_at": format_utc(retrieved_at),
            "require_publication_time": require_publication,
            "configured_radars": [radar for radar, _ in radars],
            "unavailable_radars": missing,
            "objects": [
                {
                    "path": path.name,
                    "object_key": candidate.object_key,
                    "radar_id": candidate.radar_id,
                    "observation_time": format_utc(candidate.observation_time),
                    "publication_time": (
                        format_utc(candidate.publication_time)
                        if candidate.publication_time is not None
                        else None
                    ),
                    "size": candidate.size,
                    "etag": candidate.etag,
                }
                for path, candidate in zip(paths, selected)
            ],
        },
    )
    return NexradVwpAsset(
        paths,
        tuple(item.object_key for item in selected),
        tuple(item.radar_id for item in selected),
        tuple(item.observation_time for item in selected),
        tuple(item.publication_time for item in selected),
        retrieved_at,
        manifest_path,
    )


def _asset_from_manifest(path: Path) -> NexradVwpAsset:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid NEXRAD VWP manifest: {path}.") from exc
    if not isinstance(payload, dict) or payload.get("schema") != _PROVENANCE_SCHEMA:
        raise ValueError(f"NEXRAD VWP manifest does not use schema {_PROVENANCE_SCHEMA!r}.")
    objects = payload.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("NEXRAD VWP manifest objects must be a non-empty array.")
    paths: list[Path] = []
    keys: list[str] = []
    radars: list[str] = []
    times: list[datetime] = []
    publications: list[datetime | None] = []
    for item in objects:
        if not isinstance(item, Mapping):
            raise ValueError("NEXRAD VWP manifest object entries must be objects.")
        object_path = path.parent / str(item["path"])
        if not object_path.is_file() or object_path.stat().st_size == 0:
            raise FileNotFoundError(f"Cached NEXRAD VWP object is missing or empty: {object_path}.")
        paths.append(object_path)
        keys.append(str(item["object_key"]))
        radars.append(str(item["radar_id"]))
        times.append(parse_datetime(str(item["observation_time"])))
        raw_publication = item.get("publication_time")
        publications.append(
            parse_datetime(str(raw_publication)) if raw_publication is not None else None
        )
    return NexradVwpAsset(
        tuple(paths),
        tuple(keys),
        tuple(radars),
        tuple(times),
        tuple(publications),
        parse_datetime(str(payload["retrieved_at"])),
        path,
        str(payload.get("provider", _PROVIDER)),
    )


def find_local_vad(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> NexradVwpAsset:
    """Load a validated retrieval manifest for one analysis time."""
    _validate_source(config, "local discovery")
    analysis = as_utc(analysis_time)
    path = Path(directory) / f"nexrad_vwp_{analysis:%Y%m%dT%H%M%SZ}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No cached NEXRAD VWP manifest found at {path}.")
    asset = _asset_from_manifest(path)
    wanted = {radar for radar, _ in _configured_radars(config)}
    if not set(asset.radar_ids).issubset(wanted):
        raise ValueError("Cached NEXRAD VWP manifest contains an unconfigured radar.")
    return asset


find_local_vwp = find_local_vad


def vad_asset_from_path(path: str | Path) -> NexradVwpAsset:
    """Construct an asset from a manifest or one explicit native NVW file."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"NEXRAD VWP cache does not exist or is empty: {path}.")
    if path.suffix.lower() == ".json":
        return _asset_from_manifest(path)
    observed = _vad_time_from_path(path.name)
    radar = _vad_radar_from_path(path.name)
    sidecar = path.with_name(path.name + ".provenance.json")
    publication: datetime | None = None
    retrieved = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    object_key = f"{_BUCKET}/{path.name}"
    if sidecar.is_file():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid NEXRAD VWP provenance sidecar: {sidecar}.") from exc
        if payload.get("schema") != _PROVENANCE_SCHEMA:
            raise ValueError("NEXRAD VWP provenance sidecar has an unsupported schema.")
        object_key = str(payload.get("object_key", object_key))
        publication = _metadata_time(payload.get("publication_time"))
        retrieved = parse_datetime(str(payload["retrieved_at"]))
        radar = str(payload.get("radar_id", radar))
    return NexradVwpAsset(
        (path,), (object_key,), (radar,), (observed,), (publication,), retrieved
    )


vwp_asset_from_path = vad_asset_from_path


def _parse_vad_table(pages: Sequence[str]) -> tuple[NexradVwpLevel, ...]:
    """Parse Product 48 VAD rows: altitude is 100 ft MSL and U/V are m/s."""
    levels: list[NexradVwpLevel] = []
    for page in pages:
        for line in str(page).splitlines():
            fields = line.split()
            if len(fields) != 10 or len(fields[0]) != 3 or not fields[0].isdigit():
                continue
            try:
                values = (
                    int(fields[0]) * _HUNDRED_FEET_TO_METERS,
                    float(fields[1]),
                    float(fields[2]),
                    float(fields[4]),
                    float(fields[5]),
                    float(fields[6]),
                )
            except ValueError:
                continue
            height, u_wind, v_wind, direction, speed, rms = values
            if not all(np.isfinite(value) for value in values):
                continue
            if (
                height < 0.0
                or not 0.0 <= direction <= 360.0
                or not 0.0 <= speed <= 250.0
                or not 0.0 <= rms <= 250.0
                or abs(u_wind) > 200.0
                or abs(v_wind) > 200.0
            ):
                continue
            if abs(np.hypot(u_wind, v_wind) - speed * _KNOTS_TO_METERS_PER_SECOND) > 2.0:
                continue
            levels.append(NexradVwpLevel(height, u_wind, v_wind, direction, speed, rms))
    if not levels:
        raise NexradVwpDecodingError(
            "NEXRAD Product 48 contains no valid VAD algorithm output rows."
        )
    return tuple(levels)


def _decode_vwp(path: Path) -> _DecodedVwp:
    try:
        from metpy.io import Level3File
    except ImportError as exc:
        raise NexradVwpDecodingError(
            "NEXRAD VWP preparation requires metpy>=1.6 (metpy.io.Level3File)."
        ) from exc
    try:
        product = Level3File(str(path))
    except Exception as exc:
        raise NexradVwpDecodingError(
            f"Unable to decode native NEXRAD Level III Product 48 file {path}."
        ) from exc
    if int(getattr(getattr(product, "header", None), "code", -1)) != 48:
        raise NexradVwpDecodingError(f"NEXRAD file is not Product 48 (NVW): {path}.")
    pages = getattr(product, "tab_pages", None)
    if not isinstance(pages, Sequence) or isinstance(pages, (str, bytes)):
        raise NexradVwpDecodingError(f"NEXRAD Product 48 has no tabular VAD output: {path}.")
    metadata = getattr(product, "metadata", {})
    try:
        observation_time = as_utc(metadata["vol_time"])
        generation_time = as_utc(metadata["prod_time"])
        latitude = float(product.lat)
        longitude = float(product.lon)
        radar_height = float(product.height)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise NexradVwpDecodingError(
            f"NEXRAD Product 48 is missing radar coordinates or product times: {path}."
        ) from exc
    if not all(np.isfinite(value) for value in (latitude, longitude, radar_height)):
        raise NexradVwpDecodingError(f"NEXRAD Product 48 has invalid site metadata: {path}.")
    radar_id = getattr(product, "siteID", None)
    if not radar_id:
        radar_id = _vad_radar_from_path(path.name)
    return _DecodedVwp(
        str(radar_id).upper(),
        latitude,
        longitude,
        radar_height,
        observation_time,
        generation_time,
        _parse_vad_table(pages),
    )


def _normalization_stats(
    dataset: xr.Dataset, variable_name: str, level_index: int
) -> tuple[float, float]:
    if variable_name not in dataset:
        raise KeyError(f"Normalization variable {variable_name!r} is missing.")
    values = np.asarray(dataset[variable_name].values, dtype=np.float64)
    if values.ndim == 1:
        stats = values
    elif values.ndim >= 2:
        if level_index >= values.shape[1]:
            raise IndexError(
                f"Normalization variable {variable_name!r} has no level index {level_index}."
            )
        stats = values[:, level_index]
    else:
        raise ValueError(f"Normalization variable {variable_name!r} has invalid shape.")
    mean, standard_deviation = float(stats[0]), float(stats[1])
    if not np.isfinite(mean) or not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"Invalid normalization statistics for {variable_name!r}.")
    return mean, standard_deviation


def prepare_nexrad_vwp_observations(
    asset: NexradVwpAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Decode and prepare QC-passing VWP winds as normalized point data."""
    _validate_source(config, "preparation")
    missing = [str(path) for path in asset.paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"NEXRAD VWP native files are missing or empty: {missing}.")

    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported NEXRAD VWP variables: {variables}.")
    pressure_levels = np.asarray(config.options.get("pressure_levels_hpa", ()), dtype=np.float64)
    model_heights = np.asarray(
        config.options.get("model_level_heights_msl_m", ()), dtype=np.float64
    )
    if (
        pressure_levels.ndim != 1
        or pressure_levels.size == 0
        or model_heights.shape != pressure_levels.shape
        or not np.all(np.isfinite(pressure_levels))
        or not np.all(np.isfinite(model_heights))
        or np.any(pressure_levels <= 0.0)
        or np.any(model_heights < 0.0)
    ):
        raise ValueError(
            "NEXRAD VWP requires equal-length positive pressure_levels_hpa and "
            "finite model_level_heights_msl_m arrays."
        )
    if np.any(np.diff(pressure_levels) <= 0.0) or np.any(np.diff(model_heights) >= 0.0):
        raise ValueError(
            "NEXRAD VWP pressure levels must increase while configured MSL heights decrease."
        )
    if config.options.get("native_altitude_reference") != "msl":
        raise ValueError("NEXRAD VWP native_altitude_reference must explicitly be 'msl'.")

    maximum_height_difference = float(config.options.get("maximum_height_difference_m", 300.0))
    maximum_rms = float(config.options.get("maximum_rms_knots", 8.0))
    if maximum_height_difference <= 0.0 or maximum_rms <= 0.0:
        raise ValueError("NEXRAD VWP height tolerance and RMS threshold must be positive.")
    error_stddevs = config.options.get("error_stddevs", {})
    if not isinstance(error_stddevs, Mapping):
        raise ValueError("NEXRAD VWP error_stddevs must be an object.")

    analysis = as_utc(analysis_time)
    window_start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    window_end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    decoded = [_decode_vwp(path) for path in asset.paths]
    decoded = [profile for profile in decoded if window_start <= profile.observation_time <= window_end]
    if not decoded:
        raise ValueError("No decoded NEXRAD VWP profiles are in the assimilation window.")

    target_latitudes, target_longitudes = load_hrrr_grid(hrrr_grid_path)
    radar_latitudes = np.asarray([profile.latitude for profile in decoded], dtype=np.float64)
    radar_longitudes = np.asarray([profile.longitude for profile in decoded], dtype=np.float64)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(
        radar_latitudes, radar_longitudes, target_latitudes, target_longitudes
    )

    locations: dict[int, list[list[float]]] = {}
    physical_values: dict[int, list[float]] = {}
    physical_errors: dict[int, list[float]] = {}
    observation_times: dict[int, list[str]] = {}
    mapped_heights: dict[int, list[float]] = {}
    rms_values: dict[int, list[float]] = {}
    included_profiles: list[_DecodedVwp] = []
    include_rms = bool(config.options.get("include_rms_in_variance", True))

    for profile_index, profile in enumerate(decoded):
        if not on_grid[profile_index]:
            continue
        candidates: dict[int, NexradVwpLevel] = {}
        for level in profile.levels:
            if level.rms_knots > maximum_rms:
                continue
            differences = np.abs(model_heights - level.height_msl_m)
            level_index = int(np.argmin(differences))
            if differences[level_index] > maximum_height_difference:
                continue
            previous = candidates.get(level_index)
            if previous is None or (
                differences[level_index], level.rms_knots, level.height_msl_m
            ) < (
                abs(model_heights[level_index] - previous.height_msl_m),
                previous.rms_knots,
                previous.height_msl_m,
            ):
                candidates[level_index] = level
        if not candidates:
            continue
        included_profiles.append(profile)
        for level_index, level in candidates.items():
            for variable, value in (("UGRD", level.u_wind_mps), ("VGRD", level.v_wind_mps)):
                if variable not in variables:
                    continue
                channel = _PRESSURE_VARIABLE_ORDER.index(variable) * pressure_levels.size + level_index
                locations.setdefault(channel, []).append(
                    [
                        float(coordinates[profile_index, 0]),
                        float(coordinates[profile_index, 1]),
                        float(level_index),
                    ]
                )
                physical_values.setdefault(channel, []).append(float(value))
                base_error = float(error_stddevs.get(variable, 3.0))
                if not np.isfinite(base_error) or base_error <= 0.0:
                    raise ValueError(f"Invalid error standard deviation for {variable}.")
                rms_mps = level.rms_knots * _KNOTS_TO_METERS_PER_SECOND
                physical_errors.setdefault(channel, []).append(
                    float(np.hypot(base_error, rms_mps)) if include_rms else base_error
                )
                observation_times.setdefault(channel, []).append(format_utc(profile.observation_time))
                mapped_heights.setdefault(channel, []).append(level.height_msl_m)
                rms_values.setdefault(channel, []).append(level.rms_knots)

    if not physical_values:
        raise ValueError("No QC-passing NEXRAD VWP winds mapped to configured model levels.")

    normalized_values: dict[int, np.ndarray] = {}
    normalized_variances: dict[int, np.ndarray] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for channel, values_list in physical_values.items():
            variable_index, level_index = divmod(channel, pressure_levels.size)
            variable = _PRESSURE_VARIABLE_ORDER[variable_index]
            mean, standard_deviation = _normalization_stats(normalization, variable, level_index)
            values = np.asarray(values_list, dtype=np.float32)
            errors = np.asarray(physical_errors[channel], dtype=np.float32)
            normalized_values[channel] = ((values - mean) / standard_deviation)[None, :]
            normalized_variances[channel] = ((errors / standard_deviation) ** 2)[None, :]

    metadata = ObservationMetadata(
        source_id=config.source_id,
        analysis_time=analysis,
        observation_time=max(profile.observation_time for profile in included_profiles),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")),
        normalized=True,
        attributes={
            "provider": asset.provider,
            "dataset": "NEXRAD Level III Product 48 VAD Wind Profile",
            "raw_files": [str(path) for path in asset.paths],
            "object_keys": list(asset.object_keys),
            "radar_ids": [profile.radar_id for profile in included_profiles],
            "product_generation_times": [format_utc(profile.generation_time) for profile in included_profiles],
            "pressure_levels_hpa": pressure_levels.tolist(),
            "model_level_heights_msl_m": model_heights.tolist(),
            "vertical_mapping": "nearest_explicit_configured_model_level_height_msl",
            "native_altitude_reference": "msl",
            "maximum_height_difference_m": maximum_height_difference,
            "maximum_rms_knots": maximum_rms,
            "include_rms_in_variance": include_rms,
            "variables": list(variables),
            "observation_times": {str(key): value for key, value in observation_times.items()},
            "native_heights_msl_m": {str(key): value for key, value in mapped_heights.items()},
            "fit_rms_knots": {str(key): value for key, value in rms_values.items()},
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(
        metadata=metadata,
        locations={
            channel: np.asarray(channel_locations, dtype=np.float32)
            for channel, channel_locations in locations.items()
        },
        values=normalized_values,
        variances=normalized_variances,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations.save_npz(output_path)
    return observations


# Common VAD spelling retained for source dispatchers.
prepare_nexrad_vad_observations = prepare_nexrad_vwp_observations
