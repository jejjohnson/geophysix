"""Moist air: vapour pressure and its saturation value over liquid water, relative
humidity, and the equivalent potential temperature."""

from __future__ import annotations

from typing import Any

from pipekit_array.arrays import floating_inputs, like
from pipekit_array.kernels import elementwise

from geophysix._src.constants.records import H2O, STANDARD, Constants, Gas
from geophysix._src.thermo.gas import potential_temperature


@elementwise()
def saturation_vapour_pressure(temperature: Any) -> Any:
    """The saturation vapour pressure over liquid water.

    e_s = 611.2 exp(17.67 T_c / (T_c + 243.5)),  T_c = T − 273.15

    Bolton's fit, within 0.3 % between −35 and 35 °C. It is over water at every
    temperature: over ice below 0 °C the value is lower, by 9 % at −10 °C. At
    the dew point it is the vapour pressure of the air.

    Args:
        temperature: Temperature T, K; above 29.65 K, the pole of the fit.

    Returns:
        e_s, Pa, in ``temperature``'s shape, namespace and dtype.

    Examples:
        >>> from geophysix.thermo import saturation_vapour_pressure
        >>> round(float(saturation_vapour_pressure(273.15)), 6)
        611.2

    References:
        Bolton (1980), The computation of equivalent potential temperature,
        Mon. Wea. Rev. 108, 1046-1053, eq. 10.
    """
    xp, (temperature,) = floating_inputs(temperature, params=())
    celsius = temperature - like(273.15, temperature, xp)
    # e_s = 611.2 exp(17.67 T_c / (T_c + 243.5))
    return 611.2 * xp.exp(17.67 * celsius / (celsius + 243.5))


@elementwise()
def vapour_pressure(
    specific_humidity: Any,
    pressure: Any,
    *,
    water_vapour: Gas = H2O,
    constants: Constants = STANDARD,
) -> Any:
    """The partial pressure of water vapour in moist air.

    e = q p / (ε + (1 − ε) q),  ε = M_H2O / M_dry

    Args:
        specific_humidity: Specific humidity q, kg kg⁻¹.
        pressure: Total pressure p, Pa.
        water_vapour: The water-vapour gas, for M_H2O; ``H2O`` by default.
        constants: The constants record, for M_dry; ``STANDARD`` by default.

    Returns:
        e, Pa, broadcast over the inputs, in their namespace and dtype.

    Examples:
        >>> from geophysix.thermo import vapour_pressure
        >>> round(float(vapour_pressure(0.01, 100_000.0)), 1)
        1598.1
    """
    xp, (q, pressure) = floating_inputs(
        specific_humidity, pressure, params=(water_vapour.molar_mass,)
    )
    epsilon = like(water_vapour.molar_mass / constants.dry_air_molar_mass, q, xp)
    # e = q p / (ε + (1 − ε) q)
    return q * pressure / (epsilon + (1.0 - epsilon) * q)


@elementwise()
def relative_humidity(
    specific_humidity: Any,
    pressure: Any,
    temperature: Any,
    *,
    water_vapour: Gas = H2O,
    constants: Constants = STANDARD,
) -> Any:
    """The relative humidity of air, over liquid water.

    RH = e(q, p) / e_s(T)

    the ratio of the vapour pressures (`vapour_pressure`,
    `saturation_vapour_pressure`), above 1 where the air is supersaturated.

    Args:
        specific_humidity: Specific humidity q, kg kg⁻¹.
        pressure: Total pressure p, Pa.
        temperature: Temperature T, K.
        water_vapour: The water-vapour gas, for M_H2O; ``H2O`` by default.
        constants: The constants record, for M_dry; ``STANDARD`` by default.

    Returns:
        RH, dimensionless (1 at saturation), broadcast over the inputs, in
        their namespace and dtype.

    Examples:
        >>> from geophysix.thermo import relative_humidity
        >>> round(float(relative_humidity(0.01, 100_000.0, 300.0)), 3)
        0.452
    """
    _, (q, pressure, temperature) = floating_inputs(
        specific_humidity,
        pressure,
        temperature,
        params=(water_vapour.molar_mass,),
    )
    e = vapour_pressure(q, pressure, water_vapour=water_vapour, constants=constants)
    # RH = e / e_s(T)
    return e / saturation_vapour_pressure(temperature)


@elementwise()
def equivalent_potential_temperature(
    temperature: Any,
    pressure: Any,
    dew_point: Any,
    *,
    water_vapour: Gas = H2O,
    constants: Constants = STANDARD,
) -> Any:
    """The equivalent potential temperature of moist air.

    θ_e = θ_L exp(r (1 + 0.448 r) (3036 / T_L − 1.78))
    θ_L = T (p₀ / (p − e))^κ (T / T_L)^(0.28 r)
    T_L = 56 + 1 / (1 / (T_d − 56) + ln(T / T_d) / 800)

    with e = e_s(T_d) the vapour pressure, r = ε e / (p − e) the mixing ratio,
    T_L the temperature at the lifting condensation level and p₀ = 1000 hPa. It
    is the potential temperature that the air reaches once all its vapour has
    condensed, which a saturated ascent conserves. Dry air has θ_e = θ.

    Args:
        temperature: Temperature T, K.
        pressure: Pressure p, Pa.
        dew_point: Dew-point temperature T_d, K; at most T.
        water_vapour: The water-vapour gas, for M_H2O; ``H2O`` by default.
        constants: The constants record, for κ and M_dry; ``STANDARD`` by
            default.

    Returns:
        θ_e, K, broadcast over the inputs, in their namespace and dtype.

    Examples:
        >>> from geophysix.thermo import equivalent_potential_temperature
        >>> round(
        ...     float(equivalent_potential_temperature(293.15, 85_000.0, 291.15)), 1
        ... )
        353.9

    References:
        Bolton (1980), The computation of equivalent potential temperature,
        Mon. Wea. Rev. 108, 1046-1053, eqs. 15, 24 and 39.
    """
    xp, (temperature, pressure, dew_point) = floating_inputs(
        temperature, pressure, dew_point, params=(water_vapour.molar_mass,)
    )
    epsilon = like(
        water_vapour.molar_mass / constants.dry_air_molar_mass, temperature, xp
    )
    e = saturation_vapour_pressure(dew_point)
    # r = ε e / (p − e)
    ratio = epsilon * e / (pressure - e)
    # T_L = 56 + 1 / (1 / (T_d − 56) + ln(T / T_d) / 800)
    lifted = 56.0 + 1.0 / (
        1.0 / (dew_point - 56.0) + xp.log(temperature / dew_point) / 800.0
    )
    # θ_L = T (p₀ / (p − e))^κ (T / T_L)^(0.28 r)
    dry = potential_temperature(temperature, pressure - e, constants=constants)
    theta_l = dry * (temperature / lifted) ** (0.28 * ratio)
    # θ_e = θ_L exp(r (1 + 0.448 r) (3036 / T_L − 1.78))
    return theta_l * xp.exp(ratio * (1.0 + 0.448 * ratio) * (3036.0 / lifted - 1.78))
