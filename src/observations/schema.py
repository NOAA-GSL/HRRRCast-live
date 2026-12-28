"""Canonical observation schemas and NPZ serialization.

The schemas in this module are intentionally independent of TensorFlow and the
SDA implementation. Observation preparation writes these objects; adapters can
later translate them to ``H`` observations or dense prior-network guidance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


OBSERVATION_SCHEMA_VERSION = 1


class ObservationKind(str, Enum):
    """Supported canonical observation layouts."""

    POINT = "point"
    DENSE = "dense"


def as_utc(value: datetime) -> datetime:
    """Return a datetime as timezone-aware UTC, assuming naive values are UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def format_utc(value: datetime) -> str:
    """Format a datetime as an ISO 8601 UTC timestamp ending in ``Z``."""
    return as_utc(value).isoformat().replace("+00:00", "Z")


def parse_datetime(value: str) -> datetime:
    """Parse an ISO 8601 timestamp and return a timezone-aware UTC datetime."""
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return as_utc(parsed)


def _read_scalar(archive: np.lib.npyio.NpzFile, key: str) -> Any:
    if key not in archive:
        raise ValueError(f"Observation archive is missing required key {key!r}.")
    value = np.asarray(archive[key])
    if value.size != 1:
        raise ValueError(f"Observation archive key {key!r} must be scalar.")
    return value.reshape(()).item()


def _validate_archive_header(
    archive: np.lib.npyio.NpzFile,
    expected_kind: ObservationKind,
) -> None:
    version = int(_read_scalar(archive, "schema_version"))
    if version != OBSERVATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported observation schema version {version}; "
            f"expected {OBSERVATION_SCHEMA_VERSION}."
        )
    kind = str(_read_scalar(archive, "kind"))
    if kind != expected_kind.value:
        raise ValueError(
            f"Expected a {expected_kind.value!r} observation archive; got {kind!r}."
        )


@dataclass(frozen=True)
class ObservationMetadata:
    """Provenance shared by point and dense prepared observations.

    Values are expected to be in model-normalized space when ``normalized`` is
    true. Variances must always be expressed in the same space as ``values``.
    Naive datetimes are interpreted as UTC.
    """

    source_id: str
    analysis_time: datetime
    observation_time: datetime
    grid_id: str
    normalized: bool = True
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_id.strip():
            raise ValueError("source_id must not be empty.")
        if not self.grid_id.strip():
            raise ValueError("grid_id must not be empty.")
        if not isinstance(self.analysis_time, datetime):
            raise TypeError("analysis_time must be a datetime.")
        if not isinstance(self.observation_time, datetime):
            raise TypeError("observation_time must be a datetime.")
        try:
            json.dumps(dict(self.attributes))
        except (TypeError, ValueError) as exc:
            raise ValueError("Observation metadata attributes must be JSON serializable.") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "analysis_time": format_utc(self.analysis_time),
            "observation_time": format_utc(self.observation_time),
            "grid_id": self.grid_id,
            "normalized": self.normalized,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ObservationMetadata":
        required = {"source_id", "analysis_time", "observation_time", "grid_id"}
        missing = sorted(required - values.keys())
        if missing:
            raise ValueError(f"Observation metadata is missing fields: {missing}.")
        return cls(
            source_id=str(values["source_id"]),
            analysis_time=parse_datetime(str(values["analysis_time"])),
            observation_time=parse_datetime(str(values["observation_time"])),
            grid_id=str(values["grid_id"]),
            normalized=bool(values.get("normalized", True)),
            attributes=dict(values.get("attributes", {})),
        )


@dataclass
class PointObservationSet:
    """Point observations grouped by model-state channel.

    ``locations[channel]`` has shape ``(observations, 3)`` and stores fractional
    model-grid ``(y, x, level)`` coordinates. ``values[channel]`` has shape
    ``(batch, observations)``. ``variances`` is optional; when present it must
    contain every channel and each array is broadcast to the corresponding
    values shape. Archives omit all variance keys when no genuine
    per-observation estimates are available.
    """

    metadata: ObservationMetadata
    locations: Mapping[int, np.ndarray]
    values: Mapping[int, np.ndarray]
    variances: Mapping[int, np.ndarray] | None = None

    def __post_init__(self) -> None:
        for name, mapping in (("locations", self.locations), ("values", self.values)):
            if any(
                isinstance(key, (bool, np.bool_))
                or not isinstance(key, (int, np.integer))
                for key in mapping
            ):
                raise TypeError(f"{name} keys must be integer state-channel indices.")
        location_keys = {int(key) for key in self.locations}
        value_keys = {int(key) for key in self.values}
        if not location_keys:
            raise ValueError("A point observation set must contain at least one channel.")
        if location_keys != value_keys:
            raise ValueError("locations and values must use identical channels.")
        if self.variances is not None:
            if any(
                isinstance(key, (bool, np.bool_))
                or not isinstance(key, (int, np.integer))
                for key in self.variances
            ):
                raise TypeError("variances keys must be integer state-channel indices.")
            variance_keys = {int(key) for key in self.variances}
            if variance_keys != location_keys:
                raise ValueError(
                    "When present, point variances must include every observation channel."
                )
        if min(location_keys) < 0:
            raise ValueError("Point-observation channel indices must be non-negative.")

        normalized_locations: dict[int, np.ndarray] = {}
        normalized_values: dict[int, np.ndarray] = {}
        normalized_variances: dict[int, np.ndarray] = {}
        batch_size: int | None = None
        for channel in sorted(location_keys):
            locations = np.asarray(self.locations[channel], dtype=np.float32)
            values = np.asarray(self.values[channel], dtype=np.float32)
            if locations.ndim != 2 or locations.shape[1] != 3:
                raise ValueError(
                    f"locations[{channel}] must have shape (observations, 3)."
                )
            if values.ndim != 2:
                raise ValueError(
                    f"values[{channel}] must have shape (batch, observations)."
                )
            if values.shape[1] != locations.shape[0]:
                raise ValueError(
                    f"Channel {channel} has {locations.shape[0]} locations but "
                    f"{values.shape[1]} values."
                )
            if batch_size is None:
                batch_size = values.shape[0]
            elif values.shape[0] != batch_size:
                raise ValueError("All point-observation channels must share a batch size.")
            if not np.all(np.isfinite(locations)) or not np.all(np.isfinite(values)):
                raise ValueError(f"Point-observation channel {channel} must be finite.")
            if self.variances is not None:
                variances = np.asarray(self.variances[channel], dtype=np.float32)
                try:
                    variances = np.broadcast_to(variances, values.shape).astype(
                        np.float32, copy=True
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"variances[{channel}] is not broadcastable to {values.shape}."
                    ) from exc
                if not np.all(np.isfinite(variances)) or np.any(variances <= 0.0):
                    raise ValueError(
                        f"Point-observation variances for channel {channel} must be "
                        "finite and positive."
                    )
                normalized_variances[channel] = variances
            normalized_locations[channel] = locations
            normalized_values[channel] = values

        self.locations = normalized_locations
        self.values = normalized_values
        self.variances = normalized_variances if self.variances is not None else None

    @property
    def channels(self) -> tuple[int, ...]:
        return tuple(sorted(self.locations))

    def save_npz(self, path: str | Path) -> None:
        """Write one self-describing compressed NPZ archive."""
        payload: dict[str, np.ndarray] = {
            "schema_version": np.asarray(OBSERVATION_SCHEMA_VERSION, dtype=np.int32),
            "kind": np.asarray(ObservationKind.POINT.value),
            "metadata_json": np.asarray(json.dumps(self.metadata.to_dict(), sort_keys=True)),
            "channel_indices": np.asarray(self.channels, dtype=np.int32),
        }
        for channel in self.channels:
            payload[f"locations_{channel}"] = self.locations[channel]
            payload[f"values_{channel}"] = self.values[channel]
            if self.variances is not None:
                payload[f"variances_{channel}"] = self.variances[channel]
        np.savez_compressed(Path(path), **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> "PointObservationSet":
        with np.load(Path(path), allow_pickle=False) as archive:
            _validate_archive_header(archive, ObservationKind.POINT)
            metadata = ObservationMetadata.from_dict(
                json.loads(str(_read_scalar(archive, "metadata_json")))
            )
            channels = np.asarray(archive["channel_indices"], dtype=np.int32)
            if channels.ndim != 1 or channels.size == 0:
                raise ValueError("channel_indices must be a non-empty rank-1 array.")
            locations = {}
            values = {}
            variance_keys = [f"variances_{int(channel)}" for channel in channels]
            present_variance_keys = [key for key in variance_keys if key in archive]
            if present_variance_keys and len(present_variance_keys) != len(variance_keys):
                raise ValueError(
                    "Point archive variance keys must be present for every channel or omitted."
                )
            variances = {} if present_variance_keys else None
            for raw_channel in channels:
                channel = int(raw_channel)
                locations[channel] = np.asarray(archive[f"locations_{channel}"])
                values[channel] = np.asarray(archive[f"values_{channel}"])
                if variances is not None:
                    variances[channel] = np.asarray(archive[f"variances_{channel}"])
        return cls(metadata, locations, values, variances)


@dataclass
class DenseObservationSet:
    """Dense observations regridded to the model grid.

    ``values`` has shape ``(batch, y, x, channels)``. ``valid_mask`` may have
    that shape or a singleton channel dimension shared by every dense channel.
    ``variances`` is optional and is serialized only when genuine data-derived
    relative variances are available. When present, it, ``quality``, and
    ``observation_age_minutes`` may be scalar, channel-wise, or any array
    broadcastable to the values shape. Quality is dimensionless on ``[0, 1]``.
    Invalid pixels may contain NaNs and are excluded by the mask.
    """

    metadata: ObservationMetadata
    values: np.ndarray
    variances: np.ndarray | float | None = None
    valid_mask: np.ndarray | None = None
    latitudes: np.ndarray | None = None
    longitudes: np.ndarray | None = None
    quality: np.ndarray | float | None = None
    observation_age_minutes: np.ndarray | float | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float32)
        if values.ndim != 4 or any(size <= 0 for size in values.shape):
            raise ValueError("Dense values must have shape (batch, y, x, channels).")

        if self.valid_mask is None:
            valid_mask = np.isfinite(values)
        else:
            valid_mask = np.asarray(self.valid_mask, dtype=bool)
            try:
                broadcast_valid_mask = np.broadcast_to(valid_mask, values.shape)
            except ValueError as exc:
                raise ValueError("valid_mask is not broadcastable to dense values.") from exc
        if self.valid_mask is None:
            broadcast_valid_mask = valid_mask
        if not np.all(np.isfinite(values[broadcast_valid_mask])):
            raise ValueError("Dense values must be finite wherever valid_mask is true.")

        variances = None
        if self.variances is not None:
            variances = np.asarray(self.variances, dtype=np.float32)
            try:
                broadcast_variances = np.broadcast_to(variances, values.shape)
            except ValueError as exc:
                raise ValueError("variances is not broadcastable to dense values.") from exc
            if not np.all(np.isfinite(broadcast_variances[broadcast_valid_mask])):
                raise ValueError("Dense variances must be finite at valid pixels.")
            if np.any(broadcast_variances[broadcast_valid_mask] <= 0.0):
                raise ValueError("Dense variances must be positive at valid pixels.")

        quality = None
        if self.quality is not None:
            quality = np.asarray(self.quality, dtype=np.float32)
            try:
                broadcast_quality = np.broadcast_to(quality, values.shape)
            except ValueError as exc:
                raise ValueError("quality is not broadcastable to dense values.") from exc
            valid_quality = broadcast_quality[broadcast_valid_mask]
            if not np.all(np.isfinite(valid_quality)):
                raise ValueError("Dense quality must be finite at valid pixels.")
            if np.any((valid_quality < 0.0) | (valid_quality > 1.0)):
                raise ValueError("Dense quality must be between zero and one.")

        observation_age_minutes = None
        if self.observation_age_minutes is not None:
            observation_age_minutes = np.asarray(
                self.observation_age_minutes, dtype=np.float32
            )
            try:
                broadcast_age = np.broadcast_to(
                    observation_age_minutes, values.shape
                )
            except ValueError as exc:
                raise ValueError(
                    "observation_age_minutes is not broadcastable to dense values."
                ) from exc
            if not np.all(np.isfinite(broadcast_age[broadcast_valid_mask])):
                raise ValueError(
                    "Dense observation age must be finite at valid pixels."
                )

        if (self.latitudes is None) != (self.longitudes is None):
            raise ValueError("latitudes and longitudes must be supplied together.")
        latitudes = None
        longitudes = None
        if self.latitudes is not None:
            latitudes = np.asarray(self.latitudes, dtype=np.float32)
            longitudes = np.asarray(self.longitudes, dtype=np.float32)
            expected_grid_shape = values.shape[1:3]
            if latitudes.shape != expected_grid_shape or longitudes.shape != expected_grid_shape:
                raise ValueError(
                    "Dense latitude/longitude arrays must match the (y, x) grid."
                )
            if not np.all(np.isfinite(latitudes)) or not np.all(np.isfinite(longitudes)):
                raise ValueError("Dense latitude/longitude arrays must be finite.")

        self.values = values
        self.variances = variances
        self.valid_mask = valid_mask
        self.latitudes = latitudes
        self.longitudes = longitudes
        self.quality = quality
        self.observation_age_minutes = observation_age_minutes

    def save_npz(self, path: str | Path) -> None:
        """Write one self-describing compressed NPZ archive."""
        payload: dict[str, np.ndarray] = {
            "schema_version": np.asarray(OBSERVATION_SCHEMA_VERSION, dtype=np.int32),
            "kind": np.asarray(ObservationKind.DENSE.value),
            "metadata_json": np.asarray(json.dumps(self.metadata.to_dict(), sort_keys=True)),
            "values": self.values,
            "valid_mask": self.valid_mask,
        }
        if self.variances is not None:
            payload["variances"] = np.asarray(self.variances, dtype=np.float32)
        if self.latitudes is not None:
            payload["latitudes"] = self.latitudes
            payload["longitudes"] = self.longitudes
        if self.quality is not None:
            payload["quality"] = self.quality
        if self.observation_age_minutes is not None:
            payload["observation_age_minutes"] = self.observation_age_minutes
        np.savez_compressed(Path(path), **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> "DenseObservationSet":
        with np.load(Path(path), allow_pickle=False) as archive:
            _validate_archive_header(archive, ObservationKind.DENSE)
            metadata = ObservationMetadata.from_dict(
                json.loads(str(_read_scalar(archive, "metadata_json")))
            )
            latitudes = np.asarray(archive["latitudes"]) if "latitudes" in archive else None
            longitudes = (
                np.asarray(archive["longitudes"]) if "longitudes" in archive else None
            )
            result = cls(
                metadata=metadata,
                values=np.asarray(archive["values"]),
                variances=(
                    np.asarray(archive["variances"])
                    if "variances" in archive
                    else None
                ),
                valid_mask=np.asarray(archive["valid_mask"]),
                latitudes=latitudes,
                longitudes=longitudes,
                quality=(
                    np.asarray(archive["quality"])
                    if "quality" in archive
                    else None
                ),
                observation_age_minutes=(
                    np.asarray(archive["observation_age_minutes"])
                    if "observation_age_minutes" in archive
                    else None
                ),
            )
        return result
