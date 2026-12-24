"""Monin-Obukhov similarity: the stability functions and the scales."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _backends import needs_jax
from hypothesis import given, strategies as st

from geophysix.constants import STANDARD, Constants
from geophysix.exceptions import GeophysixError
from geophysix.surface_layer import (
    convective_velocity,
    friction_velocity,
    heat_correction,
    heat_gradient,
    inverse_obukhov_length,
    momentum_correction,
    momentum_gradient,
    surface_layer_scales,
)
from geophysix.thermo import dry_air_density


# z, z₀, T and p of the reference states, and the boundary layer's height
HEIGHT, ROUGHNESS, TEMPERATURE, PRESSURE, DEPTH = 10.0, 0.1, 290.0, 1e5, 800.0

# U, H, then u*, 1/L and w* of plumax 20c923b's MoninObukhov, float64
PLUMAX = np.array(
    [
        (2.0, -5.7, 0.13726951061317452, 0.02470264540824861, 0.0),
        (3.0, -19.0, 0.20730716632753463, 0.0239058932862079, 0.0),
        (5.0, -60.0, 0.3856962743210395, 0.01172236644389862, 0.0),
        (5.0, 0.0, 0.43429448190325187, 0.0, 0.0),
        (5.0, 100.0, 0.46489892189771936, -0.011156417474274875, 1.308810558860008),
        (8.0, 300.0, 0.7342786188453858, -0.008494522715967272, 1.8876314661296454),
        (1.0, 300.0, 0.16237291176678428, -0.7851865474170037, 1.8876314661296454),
        (3.0, 20.0, 0.2779998701100575, -0.010435099417942623, 0.7653970580133914),
    ]
)


def _density() -> float:
    return float(dry_air_density(PRESSURE, TEMPERATURE))


def _largest_flux(wind_speed: float) -> float:
    """|H|_max = (ρ c_p T / κg) (ln(z/z₀) / (10 (z − z₀))) u_c³."""
    log_ratio = math.log(HEIGHT / ROUGHNESS)
    kappa, gravity = STANDARD.von_karman, STANDARD.standard_gravity
    velocity = kappa * wind_speed / (1.5 * log_ratio)
    heat = _density() * STANDARD.dry_air_heat_capacity * TEMPERATURE
    slope = log_ratio / (10.0 * (HEIGHT - ROUGHNESS))
    return heat / (kappa * gravity) * slope * velocity**3


def _scales(wind_speed, heat_flux, **options):
    return surface_layer_scales(
        wind_speed, HEIGHT, ROUGHNESS, heat_flux, TEMPERATURE, _density(), **options
    )


# --- the stability functions ---


def test_stability_functions_at_known_points() -> None:
    zeta = np.array([-1.0, 0.0, 0.2])
    # x = 17^{1/4}
    x = 17.0**0.25
    psi_m = (
        2.0 * math.log((1.0 + x) / 2.0)
        + math.log((1.0 + x**2) / 2.0)
        - 2.0 * math.atan(x)
        + math.pi / 2.0
    )
    psi_h = 2.0 * math.log((1.0 + x**2) / 2.0)
    np.testing.assert_allclose(momentum_gradient(zeta), [1.0 / x, 1.0, 2.0], rtol=1e-14)
    np.testing.assert_allclose(heat_gradient(zeta), [x**-2, 1.0, 2.0], rtol=1e-14)
    np.testing.assert_allclose(
        momentum_correction(zeta), [psi_m, 0.0, -1.0], rtol=1e-14
    )
    np.testing.assert_allclose(heat_correction(zeta), [psi_h, 0.0, -1.0], rtol=1e-14)


@pytest.mark.parametrize(
    ("gradient", "correction"),
    [(momentum_gradient, momentum_correction), (heat_gradient, heat_correction)],
)
@given(zeta=st.floats(-5.0, 1.0))
def test_correction_is_the_integral_of_the_gradient(gradient, correction, zeta) -> None:
    # φ = 1 − ζ dψ/dζ; the central difference straddles the branch at ζ = 0,
    # where ψ has a kink and the factor ζ removes its slope
    step = 1e-5
    slope = (correction(zeta + step) - correction(zeta - step)) / (2.0 * step)
    np.testing.assert_allclose(1.0 - zeta * slope, gradient(zeta), rtol=1e-4)


def test_nan_stays_nan() -> None:
    for function in (
        momentum_gradient,
        heat_gradient,
        momentum_correction,
        heat_correction,
    ):
        assert math.isnan(float(function(math.nan)))
    assert math.isnan(float(convective_velocity(math.nan, 800.0, 290.0, 1.2)))
    assert np.isnan(_scales(5.0, math.nan)).all()


# --- the scales ---


def test_neutral_air_follows_the_log_law() -> None:
    velocity, inverse_length = _scales(5.0, 0.0)
    expected = STANDARD.von_karman * 5.0 / math.log(HEIGHT / ROUGHNESS)
    assert math.isclose(float(velocity), expected, rel_tol=1e-15)
    assert float(inverse_length) == 0.0


def test_matches_plumax() -> None:
    wind_speed, heat_flux, velocity, inverse_length, convective = PLUMAX.T
    got_velocity, got_inverse_length = _scales(wind_speed, heat_flux)
    np.testing.assert_allclose(got_velocity, velocity, rtol=1e-12)
    np.testing.assert_allclose(got_inverse_length, inverse_length, rtol=1e-12)
    np.testing.assert_allclose(
        convective_velocity(heat_flux, DEPTH, TEMPERATURE, _density()),
        convective,
        rtol=1e-12,
    )


@pytest.mark.parametrize("heat_flux", [-30.0, 100.0])
def test_the_solution_solves_both_equations(heat_flux) -> None:
    velocity, inverse_length = _scales(5.0, heat_flux, n_iterations=60)
    np.testing.assert_allclose(
        friction_velocity(5.0, HEIGHT, ROUGHNESS, inverse_length), velocity, rtol=1e-13
    )
    np.testing.assert_allclose(
        inverse_obukhov_length(velocity, heat_flux, TEMPERATURE, _density()),
        inverse_length,
        rtol=1e-13,
    )


def test_the_stable_limit() -> None:
    wind_speed = 3.0
    largest = _largest_flux(wind_speed)
    below, past = -largest * (1.0 - 1e-6), -largest * (1.0 + 1e-6)
    assert np.isfinite(_scales(wind_speed, below)).all()
    assert np.isnan(_scales(wind_speed, past)).all()
    # the solution approaches the capped state from below, as a square root
    capped = _scales(wind_speed, past, stable_limit="cap")
    near = _scales(wind_speed, below, n_iterations=5000)
    np.testing.assert_allclose(near, capped, rtol=5e-3)
    log_ratio = math.log(HEIGHT / ROUGHNESS)
    np.testing.assert_allclose(
        capped,
        [
            STANDARD.von_karman * wind_speed / (1.5 * log_ratio),
            log_ratio / (10.0 * (HEIGHT - ROUGHNESS)),
        ],
        rtol=1e-14,
    )
    # the cap changes nothing before the limit
    np.testing.assert_array_equal(
        _scales(wind_speed, 0.5 * below, stable_limit="cap"),
        _scales(wind_speed, 0.5 * below),
    )


def test_calm_air_is_finite() -> None:
    assert np.isfinite(inverse_obukhov_length(0.0, 100.0, 290.0, 1.2))
    velocity, inverse_length = _scales(0.0, 100.0)
    assert float(velocity) == 0.0
    assert np.isfinite(inverse_length)


def test_constants_are_an_argument() -> None:
    other = Constants(von_karman=0.41)
    np.testing.assert_allclose(
        friction_velocity(5.0, 10.0, 0.1, 0.0, constants=other)
        / friction_velocity(5.0, 10.0, 0.1, 0.0),
        0.41 / 0.4,
        rtol=1e-15,
    )


def test_refuses_bad_options() -> None:
    with pytest.raises(GeophysixError, match="stable_limit"):
        _scales(5.0, 0.0, stable_limit="clip")
    with pytest.raises(GeophysixError, match="n_iterations"):
        _scales(5.0, 0.0, n_iterations=0)


@needs_jax
def test_traces_and_differentiates() -> None:
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        flux = jnp.array([-500.0, -10.0, 0.0, 100.0])
        for option in ("nan", "cap"):

            def solve(heat_flux, option=option):
                return _scales(3.0, heat_flux, stable_limit=option)

            np.testing.assert_allclose(
                jax.jit(jax.vmap(solve))(flux), solve(flux), rtol=1e-12
            )

        def total(wind_speed, heat_flux):
            return sum(_scales(wind_speed, heat_flux, stable_limit="cap"))

        gradient = jax.vmap(jax.grad(total, argnums=(0, 1)), (None, 0))
        assert np.isfinite(gradient(3.0, flux)).all()
        # calm air
        assert np.isfinite(gradient(0.0, flux)).all()
        # against a central difference
        step = 1e-5
        numeric = (total(3.0, 100.0 + step) - total(3.0, 100.0 - step)) / (2.0 * step)
        np.testing.assert_allclose(jax.grad(total, 1)(3.0, 100.0), numeric, rtol=1e-6)

        def convective(heat_flux):
            return convective_velocity(heat_flux, 800.0, 290.0, 1.2)

        assert float(jax.grad(convective)(0.0)) == 0.0
        assert float(jax.grad(convective)(-20.0)) == 0.0
