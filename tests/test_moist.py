"""Moist air: vapour pressure, relative humidity, equivalent potential temperature."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geophysix.constants import H2O, STANDARD
from geophysix.thermo import (
    dry_air_density,
    equivalent_potential_temperature,
    potential_temperature,
    relative_humidity,
    saturation_vapour_pressure,
    vapour_pressure,
    virtual_temperature,
)


EPSILON = H2O.molar_mass / STANDARD.dry_air_molar_mass


def _murphy_koop(t: np.ndarray) -> np.ndarray:
    """e_s over liquid water, Pa: Murphy and Koop (2005), eq. 10, 123 K to 332 K."""
    log_t = np.log(t)
    tail = 53.878 - 1331.22 / t - 9.44523 * log_t + 0.014025 * t
    return np.exp(
        54.842763
        - 6763.22 / t
        - 4.210 * log_t
        + 0.000367 * t
        + np.tanh(0.0415 * (t - 218.8)) * tail
    )


def test_saturation_vapour_pressure_against_murphy_and_koop() -> None:
    t = np.linspace(238.15, 308.15, 71)
    # the accuracy Bolton gives his eq. 10, −35 to 35 °C
    np.testing.assert_allclose(
        saturation_vapour_pressure(t), _murphy_koop(t), rtol=3e-3
    )
    assert (np.diff(saturation_vapour_pressure(t)) > 0.0).all()


def test_vapour_pressure_is_daltons_law() -> None:
    q, p, t = 0.015, 9.5e4, 298.0
    e = float(vapour_pressure(q, p))
    # q is the vapour's share of the mass: q = ε e / (p − (1 − ε) e)
    assert math.isclose(EPSILON * e / (p - (1.0 - EPSILON) * e), q, rel_tol=1e-13)
    # and the two partial densities add up to that of the moist air
    r_d = STANDARD.dry_air_gas_constant
    parts = (p - e) / (r_d * t) + EPSILON * e / (r_d * t)
    whole = float(dry_air_density(p, virtual_temperature(t, q)))
    assert math.isclose(parts, whole, rel_tol=1e-13)
    assert float(vapour_pressure(0.0, p)) == 0.0
    assert math.isclose(float(vapour_pressure(1.0, p)), p, rel_tol=1e-15)


def test_relative_humidity_is_one_at_saturation() -> None:
    t, p = np.array([260.0, 280.0, 300.0]), np.array([5e4, 8e4, 1e5])
    e_s = saturation_vapour_pressure(t)
    q_s = EPSILON * e_s / (p - (1.0 - EPSILON) * e_s)
    np.testing.assert_allclose(relative_humidity(q_s, p, t), 1.0, rtol=1e-13)
    assert (relative_humidity(0.5 * q_s, p, t) < 0.51).all()


def test_equivalent_potential_temperature_of_the_metpy_example() -> None:
    # metpy.calc.equivalent_potential_temperature(850 hPa, 20 °C, 18 °C) in MetPy
    # 1.6.3, which has Bolton's e_s; its ε and κ differ from ours in the 4th digit
    ours = float(equivalent_potential_temperature(293.15, 85_000.0, 291.15))
    assert ours == pytest.approx(353.937994, abs=0.02)


def test_equivalent_potential_temperature_limits() -> None:
    # air with next to no vapour: θ_e = θ
    dry = float(equivalent_potential_temperature(290.0, 8e4, 150.0))
    assert dry == pytest.approx(float(potential_temperature(290.0, 8e4)), rel=1e-6)
    # moister air at one T and p has more latent heat to give
    dew_points = np.array([270.0, 280.0, 290.0])
    assert (np.diff(equivalent_potential_temperature(290.0, 8e4, dew_points)) > 0).all()


def test_equivalent_potential_temperature_along_a_dry_ascent() -> None:
    # An unsaturated parcel keeps θ and its mixing ratio, so also θ_e, as far as
    # the fits for e_s and T_L agree (0.03 K here; θ_e − θ is about 30 K).
    ratio, theta = 0.010, 300.0
    p = np.array([1e5, 9.5e4, 9e4])
    t = theta * (p / 1e5) ** STANDARD.kappa
    e = p * ratio / (EPSILON + ratio)
    log_e = np.log(e / 611.2)
    dew_point = 273.15 + 243.5 * log_e / (17.67 - log_e)
    assert (dew_point < t).all()
    theta_e = equivalent_potential_temperature(t, p, dew_point)
    assert np.ptp(theta_e) < 0.05
