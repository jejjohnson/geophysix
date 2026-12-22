"""The thermodynamics of air: the ideal gas, virtual and potential temperature,
the Exner function, hypsometric thickness, pressure and vertical velocity, and
moist air: vapour pressure, relative humidity and equivalent potential temperature.

Each function takes the constants record as ``constants=`` (``STANDARD`` by
default).
"""

from __future__ import annotations

from geophysix._src.thermo.gas import (
    dry_air_density,
    exner,
    hypsometric_height,
    hypsometric_thickness,
    number_density,
    potential_temperature,
    pressure_velocity,
    temperature_from_potential_temperature,
    vertical_velocity,
    virtual_temperature,
)
from geophysix._src.thermo.moist import (
    equivalent_potential_temperature,
    relative_humidity,
    saturation_vapour_pressure,
    vapour_pressure,
)


__all__ = [
    "dry_air_density",
    "equivalent_potential_temperature",
    "exner",
    "hypsometric_height",
    "hypsometric_thickness",
    "number_density",
    "potential_temperature",
    "pressure_velocity",
    "relative_humidity",
    "saturation_vapour_pressure",
    "temperature_from_potential_temperature",
    "vapour_pressure",
    "vertical_velocity",
    "virtual_temperature",
]
