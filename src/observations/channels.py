"""Canonical HRRRCast model-state channel layout.

Observation sources identify fields by variable name.  This module owns the
translation from those names (and, for upper-air fields, pressure levels) to
the integer channel indices required by the observation operator.
"""

from __future__ import annotations

from collections.abc import Iterable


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


def surface_channel_indices(variables: Iterable[str]) -> dict[str, int]:
    """Return canonical channel indices for unique surface variable names."""
    names = tuple(str(variable) for variable in variables)
    if len(set(names)) != len(names):
        raise ValueError("Surface variable names must be unique.")
    return {variable: surface_channel(variable) for variable in names}
