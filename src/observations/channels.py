"""Canonical HRRRCast model-state channel layout.

Observation sources identify fields by variable name.  This module owns the
translation from those names (and, for upper-air fields, pressure levels) to
the integer channel indices required by the observation operator.
"""

from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any, Mapping


PRESSURE_VARIABLES = ("UGRD", "VGRD", "VVEL", "TMP", "HGT", "SPFH")
SURFACE_VARIABLES = (
    "PRES",
    "MSLMA",
    "REFC",
    "T2M",
    "UGRD10M",
    "VGRD10M",
    "UGRD80M",
    "VGRD80M",
    "D2M",
    "TCDC",
    "LCDC",
    "MCDC",
    "HCDC",
    "VIS",
    "APCP",
    "HGTCC",
    "CAPE",
    "CIN",
)
PRESSURE_LEVELS_HPA = (
    200,
    300,
    350,
    400,
    450,
    500,
    550,
    600,
    650,
    700,
    750,
    800,
    825,
    850,
    875,
    900,
    925,
    950,
    975,
    1000,
)


def surface_channel(variable: str) -> int:
    """Return the model-state channel for a canonical surface variable."""
    try:
        variable_index = SURFACE_VARIABLES.index(variable)
    except ValueError as exc:
        raise ValueError(f"Unknown model surface variable {variable!r}.") from exc
    return len(PRESSURE_VARIABLES) * len(PRESSURE_LEVELS_HPA) + variable_index


def pressure_channel(variable: str, level_hpa: int | float) -> int:
    """Return the model-state channel for a pressure variable and level."""
    try:
        variable_index = PRESSURE_VARIABLES.index(variable)
    except ValueError as exc:
        raise ValueError(f"Unknown model pressure variable {variable!r}.") from exc
    if not float(level_hpa).is_integer():
        raise ValueError(f"Unknown model pressure level {level_hpa!r} hPa.")
    level = int(level_hpa)
    try:
        level_index = PRESSURE_LEVELS_HPA.index(level)
    except ValueError as exc:
        raise ValueError(f"Unknown model pressure level {level!r} hPa.") from exc
    return variable_index * len(PRESSURE_LEVELS_HPA) + level_index


def pressure_channel_components(channel: int) -> tuple[str, int]:
    """Return the pressure variable and canonical level index for a channel."""
    if isinstance(channel, bool) or int(channel) != channel:
        raise ValueError(f"Invalid model pressure channel {channel!r}.")
    channel = int(channel)
    pressure_channel_count = len(PRESSURE_VARIABLES) * len(PRESSURE_LEVELS_HPA)
    if not 0 <= channel < pressure_channel_count:
        raise ValueError(f"Invalid model pressure channel {channel!r}.")
    variable_index, level_index = divmod(channel, len(PRESSURE_LEVELS_HPA))
    return PRESSURE_VARIABLES[variable_index], level_index


def pressure_level_height_pairs(
    values: Mapping[str, Any],
) -> tuple[tuple[int, float], ...]:
    """Validate and order a pressure-to-MSL-height configuration mapping."""
    if not isinstance(values, Mapping) or not values:
        raise ValueError(
            "model_level_heights_msl_m must be a non-empty object keyed by "
            "canonical pressure level."
        )
    heights: dict[int, float] = {}
    for raw_level, raw_height in values.items():
        try:
            level_value = float(raw_level)
            height = float(raw_height)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "model_level_heights_msl_m keys and values must be numeric."
            ) from exc
        if not level_value.is_integer() or int(level_value) not in PRESSURE_LEVELS_HPA:
            raise ValueError(
                f"Unknown model pressure level {raw_level!r} in "
                "model_level_heights_msl_m."
            )
        level = int(level_value)
        if level in heights:
            raise ValueError(
                f"Duplicate model pressure level {level} in "
                "model_level_heights_msl_m."
            )
        if not math.isfinite(height) or height < 0.0:
            raise ValueError(
                f"Model-level height for {level} hPa must be finite and non-negative."
            )
        heights[level] = height
    pairs = tuple(
        (level, heights[level])
        for level in PRESSURE_LEVELS_HPA
        if level in heights
    )
    if any(right_height >= left_height for (_, left_height), (_, right_height) in zip(pairs, pairs[1:])):
        raise ValueError(
            "Model MSL heights must decrease as canonical pressure levels increase."
        )
    return pairs


def surface_channel_indices(variables: Iterable[str]) -> dict[str, int]:
    """Return canonical channel indices for unique surface variable names."""
    names = tuple(str(variable) for variable in variables)
    if len(set(names)) != len(names):
        raise ValueError("Surface variable names must be unique.")
    return {variable: surface_channel(variable) for variable in names}
