"""Station-to-model elevation adjustment for surface pressure observations."""

from __future__ import annotations

import math

import numpy as np


_GRAVITY_M_S2 = 9.80665
_DRY_AIR_GAS_CONSTANT_J_KG_K = 287.05


def adjust_station_pressure_to_model_surface(
    pressure_pa: float,
    station_elevation_m: float,
    model_elevation_m: float,
    temperature_k: float,
    dewpoint_k: float | None = None,
) -> float:
    """Hydrostatically translate station pressure to the model terrain height.

    Station virtual temperature is held constant through the elevation
    difference. When a valid dewpoint is available it supplies the moisture
    correction; otherwise dry-bulb temperature is used.
    """
    required = (
        pressure_pa,
        station_elevation_m,
        model_elevation_m,
        temperature_k,
    )
    if not all(np.isfinite(value) for value in required):
        return float("nan")
    if not 0.0 < pressure_pa <= 120000.0 or not 150.0 <= temperature_k <= 350.0:
        return float("nan")

    virtual_temperature = float(temperature_k)
    if dewpoint_k is not None and np.isfinite(dewpoint_k) and 150.0 <= dewpoint_k <= temperature_k + 2.0:
        dewpoint_celsius = float(dewpoint_k) - 273.15
        vapor_pressure_hpa = 6.112 * math.exp(
            17.67 * dewpoint_celsius / max(dewpoint_celsius + 243.5, 1.0)
        )
        pressure_hpa = float(pressure_pa) * 0.01
        specific_humidity = (
            0.622
            * vapor_pressure_hpa
            / max(pressure_hpa - 0.378 * vapor_pressure_hpa, 1.0)
        )
        virtual_temperature *= 1.0 + 0.61 * specific_humidity

    elevation_difference = float(model_elevation_m) - float(station_elevation_m)
    return float(
        pressure_pa
        * math.exp(
            -_GRAVITY_M_S2
            * elevation_difference
            / (_DRY_AIR_GAS_CONSTANT_J_KG_K * virtual_temperature)
        )
    )