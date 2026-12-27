"""Configuration models for observation retrieval and preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .schema import OBSERVATION_SCHEMA_VERSION, ObservationKind


DEFAULT_OBSERVATION_CONFIG = Path(__file__).with_name("default_config.json")


@dataclass(frozen=True)
class AssimilationWindowConfig:
    """Allowed observation time offsets around the analysis time."""

    before_minutes: int = 0
    after_minutes: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.before_minutes, bool) or self.before_minutes < 0:
            raise ValueError("before_minutes must be a non-negative integer.")
        if isinstance(self.after_minutes, bool) or self.after_minutes < 0:
            raise ValueError("after_minutes must be a non-negative integer.")
        if int(self.before_minutes) != self.before_minutes:
            raise ValueError("before_minutes must be a non-negative integer.")
        if int(self.after_minutes) != self.after_minutes:
            raise ValueError("after_minutes must be a non-negative integer.")

    def to_dict(self) -> dict[str, int]:
        return {
            "before_minutes": int(self.before_minutes),
            "after_minutes": int(self.after_minutes),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None) -> "AssimilationWindowConfig":
        values = values or {}
        return cls(
            before_minutes=values.get("before_minutes", 0),
            after_minutes=values.get("after_minutes", 0),
        )


@dataclass(frozen=True)
class ObservationSourceConfig:
    """Configuration for one independently prepared observation source."""

    source_id: str
    source_type: str
    representation: ObservationKind
    enabled: bool = True
    required: bool = False
    default_variance: float | None = None
    guidance_scale: float = 1.0
    assimilation_window: AssimilationWindowConfig = field(
        default_factory=AssimilationWindowConfig
    )
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_id.strip():
            raise ValueError("Observation source_id must not be empty.")
        if not self.source_type.strip():
            raise ValueError("Observation source_type must not be empty.")
        representation = self.representation
        if not isinstance(representation, ObservationKind):
            try:
                representation = ObservationKind(str(representation))
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported observation representation {representation!r}."
                ) from exc
            object.__setattr__(self, "representation", representation)
        if self.default_variance is not None:
            variance = float(self.default_variance)
            if not math.isfinite(variance) or variance <= 0.0:
                raise ValueError(
                    "default_variance must be finite and positive when supplied."
                )
            object.__setattr__(self, "default_variance", variance)
        guidance_scale = float(self.guidance_scale)
        if not math.isfinite(guidance_scale) or guidance_scale < 0.0:
            raise ValueError("guidance_scale must be finite and non-negative.")
        object.__setattr__(self, "guidance_scale", guidance_scale)
        try:
            json.dumps(dict(self.options))
        except (TypeError, ValueError) as exc:
            raise ValueError("Observation source options must be JSON serializable.") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "representation": self.representation.value,
            "enabled": self.enabled,
            "required": self.required,
            "default_variance": self.default_variance,
            "guidance_scale": self.guidance_scale,
            "assimilation_window": self.assimilation_window.to_dict(),
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ObservationSourceConfig":
        required = {"source_id", "source_type", "representation"}
        missing = sorted(required - values.keys())
        if missing:
            raise ValueError(f"Observation source is missing fields: {missing}.")
        return cls(
            source_id=str(values["source_id"]),
            source_type=str(values["source_type"]),
            representation=ObservationKind(str(values["representation"])),
            enabled=bool(values.get("enabled", True)),
            required=bool(values.get("required", False)),
            default_variance=values.get("default_variance"),
            guidance_scale=values.get("guidance_scale", 1.0),
            assimilation_window=AssimilationWindowConfig.from_dict(
                values.get("assimilation_window")
            ),
            options=dict(values.get("options", {})),
        )


@dataclass(frozen=True)
class ObservationPipelineConfig:
    """Versioned collection of observation-source configurations."""

    sources: tuple[ObservationSourceConfig, ...]
    schema_version: int = OBSERVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != OBSERVATION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported observation configuration version {self.schema_version}; "
                f"expected {OBSERVATION_SCHEMA_VERSION}."
            )
        source_ids = [source.source_id for source in self.sources]
        duplicates = sorted(
            source_id for source_id in set(source_ids) if source_ids.count(source_id) > 1
        )
        if duplicates:
            raise ValueError(f"Duplicate observation source IDs: {duplicates}.")

    @property
    def enabled_sources(self) -> tuple[ObservationSourceConfig, ...]:
        return tuple(source for source in self.sources if source.enabled)

    def get_source(self, source_id: str) -> ObservationSourceConfig:
        for source in self.sources:
            if source.source_id == source_id:
                return source
        raise KeyError(f"Unknown observation source {source_id!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sources": [source.to_dict() for source in self.sources],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ObservationPipelineConfig":
        raw_sources = values.get("sources")
        if not isinstance(raw_sources, list):
            raise ValueError("Observation configuration sources must be a list.")
        return cls(
            sources=tuple(
                ObservationSourceConfig.from_dict(source) for source in raw_sources
            ),
            schema_version=int(
                values.get("schema_version", OBSERVATION_SCHEMA_VERSION)
            ),
        )

    @classmethod
    def load_json(cls, path: str | Path = DEFAULT_OBSERVATION_CONFIG) -> "ObservationPipelineConfig":
        try:
            values = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid observation configuration JSON: {path}.") from exc
        if not isinstance(values, dict):
            raise ValueError("Observation configuration root must be an object.")
        return cls.from_dict(values)
