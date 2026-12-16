"""NASA PO.DAAC ASCAT Level-2 ocean-surface wind observations.

Granules are discovered through the public Earthdata CMR API. Native NetCDF
payloads are protected by Earthdata Login and are downloaded with a bearer
token read from the configured private ``token_file``.
ASCAT neutral-equivalent 10 m wind vectors map directly to the existing model
10 m U/V point channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import warnings

import numpy as np
import xarray as xr

from ..channels import surface_channel_indices
from ..config import ObservationSourceConfig
from ..grids import lat_lon_to_hrrr_fractional_coordinates, load_hrrr_grid
from ..schema import ObservationKind, ObservationMetadata, PointObservationSet, as_utc, format_utc, parse_datetime
from ._normalization import surface_normalization_stats

LOGGER = logging.getLogger(__name__)
_DEFAULT_CMR_ENDPOINT = "https://cmr.earthdata.nasa.gov/search/granules.json"
_DEFAULT_PROVIDER = "NASA JPL PO.DAAC / EUMETSAT ASCAT"
_MANIFEST_SCHEMA = "hrrrcast-ascat-cmr-cache-v1"
_SUPPORTED_VARIABLES = frozenset({"UGRD10M", "VGRD10M"})


class AscatAvailabilityError(RuntimeError):
    """No ASCAT granules overlap the requested window and region."""


class AscatAuthenticationError(RuntimeError):
    """Earthdata credentials are unavailable or rejected."""


@dataclass(frozen=True)
class AscatAsset:
    paths: tuple[Path, ...]
    urls: tuple[str, ...]
    granule_ids: tuple[str, ...]
    start_times: tuple[datetime, ...]
    end_times: tuple[datetime, ...]
    retrieved_at: datetime
    manifest_path: Path | None = None
    provider: str = _DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        count = len(self.paths)
        if count == 0 or any(len(values) != count for values in (self.urls, self.granule_ids, self.start_times, self.end_times)):
            raise ValueError("ASCAT asset fields must be non-empty and equal length.")
        object.__setattr__(self, "paths", tuple(Path(path) for path in self.paths))
        object.__setattr__(self, "start_times", tuple(as_utc(value) for value in self.start_times))
        object.__setattr__(self, "end_times", tuple(as_utc(value) for value in self.end_times))
        object.__setattr__(self, "retrieved_at", as_utc(self.retrieved_at))
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path))

    @property
    def path(self) -> Path:
        return self.paths[0]


@dataclass(frozen=True)
class _Granule:
    granule_id: str
    url: str
    start_time: datetime
    end_time: datetime
    updated: datetime | None


def _validate_source(config: ObservationSourceConfig, operation: str) -> None:
    if config.source_type != "ascat":
        raise ValueError(f"ASCAT {operation} requires source_type='ascat'.")
    if config.representation is not ObservationKind.POINT:
        raise ValueError("ASCAT observations must use the point representation.")


def _cmr_urls(analysis_time: datetime, config: ObservationSourceConfig) -> tuple[str, ...]:
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    short_names = config.options.get("short_names", ["ASCATB-L2-25km", "ASCATC-L2-25km"])
    if not isinstance(short_names, Sequence) or isinstance(short_names, (str, bytes)) or not short_names:
        raise ValueError("ASCAT short_names must be a non-empty sequence.")
    west, south, east, north = (float(value) for value in config.options.get("bounding_box", [-130, 20, -60, 55]))
    common_parameters: list[tuple[str, str]] = [
        ("temporal", f"{format_utc(start)},{format_utc(end)}"),
        ("bounding_box", f"{west},{south},{east},{north}"),
        ("page_size", str(int(config.options.get("cmr_page_size", 200)))),
    ]
    endpoint = str(config.options.get("cmr_endpoint", _DEFAULT_CMR_ENDPOINT))
    return tuple(
        endpoint + "?" + urlencode(common_parameters + [("short_name", str(short_name))])
        for short_name in short_names
    )


def _default_json_get(url: str, timeout: float, user_agent: str) -> Mapping[str, Any]:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": user_agent})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Earthdata CMR response is not a JSON object.")
    return payload


def _download(url: str, output: Path, token: str, timeout: float, user_agent: str) -> None:
    request = Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": user_agent})
    try:
        with urlopen(request, timeout=timeout) as response, output.open("wb") as target:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise AscatAuthenticationError("Earthdata rejected the ASCAT bearer token.") from exc
        raise


def _parse_granules(payload: Mapping[str, Any]) -> tuple[_Granule, ...]:
    entries = payload.get("feed", {}).get("entry", []) if isinstance(payload.get("feed"), Mapping) else []
    granules: list[_Granule] = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, Mapping):
            continue
        links = entry.get("links", [])
        url = next(
            (
                str(link["href"])
                for link in links
                if isinstance(link, Mapping)
                and str(link.get("href", "")).endswith(".nc")
                and "cumulus-protected" in str(link.get("href", ""))
            ),
            None,
        )
        if url is None:
            continue
        try:
            start = parse_datetime(str(entry["time_start"]))
            end = parse_datetime(str(entry.get("time_end", entry["time_start"])))
        except (KeyError, ValueError):
            continue
        updated_raw = entry.get("updated")
        updated = parse_datetime(str(updated_raw)) if updated_raw else None
        granules.append(_Granule(str(entry.get("title", Path(url).name)), url, start, end, updated))
    unique = {granule.url: granule for granule in granules}
    return tuple(sorted(unique.values(), key=lambda value: (value.start_time, value.granule_id)))


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(dict(value), sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _earthdata_token(config: ObservationSourceConfig) -> str:
    """Read an Earthdata token from its configured private file."""
    token_file_value = str(
        config.options.get(
            "token_file", "~/earthdata_token.txt"
        )
    )
    token_path = Path(token_file_value).expanduser()
    if not token_path.is_file():
        raise AscatAuthenticationError(
            f"Earthdata token file does not exist: {token_path}."
        )
    try:
        token = token_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise AscatAuthenticationError(
            f"Unable to read Earthdata token file {token_path}."
        ) from exc
    if not token:
        raise AscatAuthenticationError(
            f"Earthdata token file is empty: {token_path}."
        )
    return token


def download_ascat_observations(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    *,
    json_get: Callable[[str, float, str], Mapping[str, Any]] | None = None,
    downloader: Callable[[str, Path, str, float, str], None] | None = None,
    now: Callable[[], datetime] | None = None,
) -> AscatAsset:
    """Discover CMR granules and download protected PO.DAAC NetCDF files."""
    _validate_source(config, "retrieval")
    timeout = float(config.options.get("request_timeout_seconds", 120.0))
    attempts = int(config.options.get("download_attempts", 3))
    retry_seconds = float(config.options.get("download_retry_seconds", 5.0))
    if timeout <= 0 or attempts < 1 or retry_seconds < 0:
        raise ValueError("Invalid ASCAT timeout or retry settings.")
    token = _earthdata_token(config)
    user_agent = str(config.options.get("user_agent", "HRRRCast/1.0 (ASCAT ingestion)"))
    lookup = json_get or _default_json_get
    granules_by_url: dict[str, _Granule] = {}
    for cmr_url in _cmr_urls(analysis_time, config):
        for granule in _parse_granules(lookup(cmr_url, timeout, user_agent)):
            granules_by_url[granule.url] = granule
    granules = tuple(
        sorted(granules_by_url.values(), key=lambda value: (value.start_time, value.granule_id))
    )
    if not granules:
        raise AscatAvailabilityError("No PO.DAAC ASCAT granules overlap the assimilation window and bounding box.")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    transfer = downloader or _download
    paths: list[Path] = []
    for granule in granules:
        filename = Path(granule.url).name
        path = directory / filename
        if path.is_file() and path.stat().st_size > 0:
            paths.append(path)
            continue
        temporary = path.with_suffix(path.suffix + ".part")
        for attempt in range(1, attempts + 1):
            try:
                transfer(granule.url, temporary, token, timeout, user_agent)
                if not temporary.is_file() or temporary.stat().st_size == 0:
                    raise OSError(f"Downloaded empty ASCAT granule {granule.url}.")
                os.replace(temporary, path)
                paths.append(path)
                break
            except (OSError, URLError, HTTPError):
                temporary.unlink(missing_ok=True)
                if attempt == attempts:
                    raise
                if retry_seconds:
                    time.sleep(retry_seconds)
        temporary.unlink(missing_ok=True)
    retrieved = as_utc((now or (lambda: datetime.now(timezone.utc)))())
    manifest = directory / f"ascat_{as_utc(analysis_time):%Y%m%dT%H%M%SZ}.json"
    _atomic_json(manifest, {
        "schema": _MANIFEST_SCHEMA,
        "provider": _DEFAULT_PROVIDER,
        "analysis_time": format_utc(analysis_time),
        "retrieved_at": format_utc(retrieved),
        "granules": [
            {"path": path.name, "url": granule.url, "granule_id": granule.granule_id, "start_time": format_utc(granule.start_time), "end_time": format_utc(granule.end_time), "updated": format_utc(granule.updated) if granule.updated else None}
            for path, granule in zip(paths, granules)
        ],
    })
    return AscatAsset(tuple(paths), tuple(value.url for value in granules), tuple(value.granule_id for value in granules), tuple(value.start_time for value in granules), tuple(value.end_time for value in granules), retrieved, manifest)


def _asset_from_manifest(path: Path) -> AscatAsset:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != _MANIFEST_SCHEMA or not payload.get("granules"):
        raise ValueError(f"Invalid ASCAT manifest: {path}.")
    granules = payload["granules"]
    paths = tuple(path.parent / str(item["path"]) for item in granules)
    if any(not value.is_file() or value.stat().st_size == 0 for value in paths):
        raise FileNotFoundError("An ASCAT manifest granule is missing or empty.")
    return AscatAsset(paths, tuple(str(item["url"]) for item in granules), tuple(str(item["granule_id"]) for item in granules), tuple(parse_datetime(str(item["start_time"])) for item in granules), tuple(parse_datetime(str(item["end_time"])) for item in granules), parse_datetime(str(payload["retrieved_at"])), path, str(payload.get("provider", _DEFAULT_PROVIDER)))


def find_local_ascat_observations(directory: str | Path, analysis_time: datetime, config: ObservationSourceConfig) -> AscatAsset:
    _validate_source(config, "local discovery")
    path = Path(directory) / f"ascat_{as_utc(analysis_time):%Y%m%dT%H%M%SZ}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No ASCAT manifest found at {path}.")
    return _asset_from_manifest(path)


def ascat_asset_from_path(path: str | Path) -> AscatAsset:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return _asset_from_manifest(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"ASCAT granule does not exist or is empty: {path}.")
    timestamp = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return AscatAsset((path,), (path.as_uri(),), (path.stem,), (timestamp,), (timestamp,), timestamp)


def _find_variable(dataset: xr.Dataset, aliases: Sequence[str], description: str) -> xr.DataArray:
    for name in aliases:
        if name in dataset:
            return dataset[name]
    raise KeyError(f"ASCAT file is missing {description}; tried {list(aliases)}.")


def _broadcast(values: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape == shape:
        return array
    if array.ndim == 1 and len(shape) == 2 and array.size == shape[0]:
        return np.broadcast_to(array[:, None], shape)
    try:
        return np.broadcast_to(array, shape)
    except ValueError as exc:
        raise ValueError(f"ASCAT {name} shape {array.shape} cannot broadcast to {shape}.") from exc


def _times(data: xr.DataArray, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(data.values)
    if np.issubdtype(values.dtype, np.datetime64):
        decoded = values.astype("datetime64[ns]")
    else:
        units = data.attrs.get("units")
        if not units:
            raise ValueError("ASCAT time variable has no CF units.")
        decoded = np.asarray(xr.coding.times.decode_cf_datetime(values, units, data.attrs.get("calendar", "standard"))).astype("datetime64[ns]")
    return _broadcast(decoded, shape, "time")


def prepare_ascat_observations(
    asset: AscatAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
) -> PointObservationSet:
    """Prepare quality-controlled ASCAT 10 m neutral winds as surface points."""
    _validate_source(config, "preparation")
    variables = tuple(str(value) for value in config.options.get("variables", ()))
    if not variables or set(variables) - _SUPPORTED_VARIABLES:
        raise ValueError(f"Unsupported ASCAT variables: {variables}.")
    channel_indices = surface_channel_indices(variables)
    errors = config.options.get("error_stddevs", {})
    if not isinstance(errors, Mapping):
        raise ValueError("ASCAT error_stddevs must be an object.")
    if config.options.get("direction_convention") != "oceanographic_to_degrees_true":
        raise ValueError("ASCAT direction_convention must explicitly be 'oceanographic_to_degrees_true'.")
    quality_reject_mask = int(config.options.get("quality_reject_mask", 7856832))
    if quality_reject_mask < 0:
        raise ValueError("ASCAT quality_reject_mask must be non-negative.")
    require_quality = bool(config.options.get("quality_required", True))
    stride = int(config.options.get("thinning_stride", 1))
    if stride < 1:
        raise ValueError("ASCAT thinning_stride must be positive.")
    analysis = as_utc(analysis_time)
    start = analysis - timedelta(minutes=config.assimilation_window.before_minutes)
    end = analysis + timedelta(minutes=config.assimilation_window.after_minutes)
    records: list[dict[str, Any]] = []
    aliases = config.options.get("variable_aliases", {})
    if not isinstance(aliases, Mapping):
        raise ValueError("ASCAT variable_aliases must be an object.")
    defaults = {
        "latitude": ["lat", "latitude"], "longitude": ["lon", "longitude"],
        "time": ["time", "row_time"], "wind_speed": ["wind_speed"],
        "wind_direction": ["wind_dir", "wind_direction"],
        "quality": ["wvc_quality_flag", "quality_flag"],
    }
    for path in asset.paths:
        # PO.DAAC ASCAT files can declare equivalent _FillValue and
        # missing_value sentinels. Xarray correctly masks them but emits one
        # benign SerializationWarning for every affected variable.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"variable .* has multiple fill values .* decoding all values to NaN\.",
                category=xr.SerializationWarning,
            )
            dataset = xr.open_dataset(
                path, decode_times=False, mask_and_scale=True
            )
        with dataset:
            latitude = np.asarray(_find_variable(dataset, aliases.get("latitude", defaults["latitude"]), "latitude").values, dtype=np.float64)
            longitude = np.asarray(_find_variable(dataset, aliases.get("longitude", defaults["longitude"]), "longitude").values, dtype=np.float64)
            speed = np.asarray(_find_variable(dataset, aliases.get("wind_speed", defaults["wind_speed"]), "wind speed").values, dtype=np.float64)
            direction = np.asarray(_find_variable(dataset, aliases.get("wind_direction", defaults["wind_direction"]), "wind direction").values, dtype=np.float64)
            shape = speed.shape
            latitude = _broadcast(latitude, shape, "latitude"); longitude = _broadcast(longitude, shape, "longitude"); direction = _broadcast(direction, shape, "wind direction")
            observed_times = _times(_find_variable(dataset, aliases.get("time", defaults["time"]), "time"), shape)
            quality_data = None
            for name in aliases.get("quality", defaults["quality"]):
                if name in dataset:
                    quality_data = _broadcast(dataset[name].values, shape, "quality")
                    break
            if quality_data is None and require_quality:
                raise KeyError(f"ASCAT file {path} has no configured quality flag.")
            quality = np.zeros(shape, dtype=np.int64) if quality_data is None else np.asarray(quality_data, dtype=np.int64)
            for index in range(0, speed.size, stride):
                flat_time = observed_times.reshape(-1)[index]
                if np.isnat(flat_time):
                    continue
                observed = datetime.fromtimestamp(flat_time.astype("datetime64[ns]").astype(np.int64) / 1e9, tz=timezone.utc)
                flat_speed = float(speed.reshape(-1)[index]); flat_direction = float(direction.reshape(-1)[index])
                flat_latitude = float(latitude.reshape(-1)[index]); flat_longitude = float(longitude.reshape(-1)[index])
                quality_flag = int(quality.reshape(-1)[index])
                if not start <= observed <= end or quality_flag & quality_reject_mask:
                    continue
                if not all(np.isfinite(value) for value in (flat_speed, flat_direction, flat_latitude, flat_longitude)):
                    continue
                if not 0 <= flat_speed <= 100 or not 0 <= flat_direction <= 360 or not -90 <= flat_latitude <= 90:
                    continue
                radians = np.deg2rad(flat_direction)
                records.append({"time": observed, "latitude": flat_latitude, "longitude": flat_longitude, "UGRD10M": flat_speed * np.sin(radians), "VGRD10M": flat_speed * np.cos(radians), "quality": quality_flag, "path": str(path)})
    if not records:
        raise AscatAvailabilityError(
            "No quality-controlled ASCAT vectors are in the assimilation window."
        )
    grid_latitudes, grid_longitudes = load_hrrr_grid(hrrr_grid_path)
    coordinates, on_grid = lat_lon_to_hrrr_fractional_coordinates(np.asarray([record["latitude"] for record in records]), np.asarray([record["longitude"] for record in records]), grid_latitudes, grid_longitudes)
    records = [record for record, keep in zip(records, on_grid) if keep]
    coordinates = coordinates[on_grid]
    if not records:
        raise AscatAvailabilityError("No ASCAT vectors are inside the HRRR domain.")
    locations: dict[int, np.ndarray] = {}
    values: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    with xr.open_dataset(normalization_path) as normalization:
        for variable in variables:
            channel = int(channel_indices[variable])
            mean, standard_deviation = surface_normalization_stats(
                normalization, variable
            )
            physical = np.asarray([record[variable] for record in records], dtype=np.float32)
            error = float(errors[variable])
            if error <= 0 or not np.isfinite(error):
                raise ValueError(f"Invalid ASCAT error standard deviation for {variable}.")
            locations[channel] = np.column_stack((coordinates, np.full(len(records), float(config.options.get("surface_level", 20.0))))).astype(np.float32)
            values[channel] = ((physical - mean) / standard_deviation)[None, :]
            variances[channel] = np.full((1, len(records)), (error / standard_deviation) ** 2, dtype=np.float32)
    metadata = ObservationMetadata(
        source_id=config.source_id, analysis_time=analysis,
        observation_time=max(record["time"] for record in records),
        grid_id=str(config.options.get("grid_id", "hrrr-conus")), normalized=True,
        attributes={
            "provider": asset.provider, "dataset": "ASCAT Level 2 25 km ocean surface wind vectors",
            "granule_ids": list(asset.granule_ids), "urls": list(asset.urls), "raw_files": [str(path) for path in asset.paths],
            "retrieved_at": format_utc(asset.retrieved_at), "variables": list(variables),
            "direction_convention": "oceanographic_to_degrees_true", "quality_reject_mask": quality_reject_mask,
            "quality_required": require_quality, "thinning_stride": stride,
            "observation_times": [format_utc(record["time"]) for record in records],
            "normalization_file": str(normalization_path),
        },
    )
    observations = PointObservationSet(metadata, locations, values, variances)
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True); observations.save_npz(output_path)
    return observations
