"""Shared publication-time cutoff helpers for observation retrieval."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ..schema import as_utc, parse_datetime


def availability_cutoff(
    analysis_time: datetime,
    options: Mapping[str, Any],
    *,
    default_before_minutes: float | None = 0.0,
) -> datetime | None:
    """Return the configured publication cutoff relative to analysis time.

    ``availability_cutoff_minutes_after_analysis`` supports delayed operational
    ingestion.  The legacy ``availability_cutoff_minutes_before_analysis`` is
    retained for backward compatibility, but configuring both is ambiguous and
    therefore rejected.
    """
    after_key = "availability_cutoff_minutes_after_analysis"
    before_key = "availability_cutoff_minutes_before_analysis"
    has_after = after_key in options
    has_before = before_key in options
    if has_after and has_before:
        raise ValueError(
            f"Configure only one of {after_key} or {before_key}."
        )
    if has_after:
        minutes = float(options[after_key])
        if not np.isfinite(minutes) or minutes < 0.0:
            raise ValueError(f"{after_key} must be finite and non-negative.")
        return analysis_time + timedelta(minutes=minutes)
    if has_before or default_before_minutes is not None:
        minutes = float(
            options.get(before_key, default_before_minutes)
        )
        if not np.isfinite(minutes) or minutes < 0.0:
            raise ValueError(f"{before_key} must be finite and non-negative.")
        return analysis_time - timedelta(minutes=minutes)
    return None


def publication_time(
    info: Mapping[str, Any],
    *,
    reference: datetime,
) -> datetime | None:
    """Extract an object publication timestamp comparable with ``reference``."""
    value: object | None = None
    for key in ("LastModified", "last_modified", "mtime", "updated"):
        if key in info:
            value = info[key]
            break
    if value is None:
        return None
    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = parse_datetime(str(value))
        except ValueError:
            return None
    result = as_utc(result)
    if reference.tzinfo is None:
        return result.replace(tzinfo=None)
    return result
