"""The thermodynamics of air."""

from __future__ import annotations

import math

import numpy as np
from _backends import needs_jax

from geophysix.constants import H2O, STANDARD, Constants
from geophysix.thermo import (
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


def test_loschmidt_constant() -> None:
    # CODATA 2018: n₀ = 2.686780111e25 m⁻³ at 273.15 K and 101.325 kPa
    assert math.isclose(
        float(number_density(101_325.0, 273.15)), 2.686780111e25, rel_tol=1e-9
    )


def test_scales_with_pressure_and_inverse_temperature() -> None:
    n = number_density(np.array([5e4, 1e5]), np.array([250.0, 250.0]))
    assert math.isclose(float(n[1] / n[0]), 2.0, rel_tol=1e-15)
    assert float(number_density(1.0, 1.0, constants=Constants(boltzmann=0.5))) == 2.0


# --- dry-air thermodynamics ---


def test_dry_air_density() -> None:
    # ρ = p / (R_d T); the ISA sea-level density is 1.225 kg m⁻³
    assert math.isclose(float(dry_air_density(101_325.0, 288.15)), 1.225, rel_tol=1e-3)
    assert math.isclose(
        float(dry_air_density(1e5, 300.0)),
        1e5 / (STANDARD.dry_air_gas_constant * 300.0),
        rel_tol=1e-15,
    )


def test_virtual_temperature() -> None:
    assert float(virtual_temperature(300.0, 0.0)) == 300.0
    # 1/ε − 1 = M_dry / M_H2O − 1 ≈ 0.608
    excess = STANDARD.dry_air_molar_mass / H2O.molar_mass - 1.0
    assert math.isclose(excess, 0.608, rel_tol=1e-3)
    assert math.isclose(
        float(virtual_temperature(300.0, 0.01)),
        300.0 * (1.0 + excess * 0.01),
        rel_tol=1e-15,
    )


def test_potential_temperature_and_exner() -> None:
    p = np.linspace(2e4, 1.05e5, 9)
    t = np.linspace(220.0, 300.0, 9)
    assert float(potential_temperature(288.0, 1e5)) == 288.0
    assert float(exner(1e5)) == 1.0
    # θ Π = T
    np.testing.assert_allclose(potential_temperature(t, p) * exner(p), t, rtol=1e-14)
    # κ ≈ 2/7 for dry air
    assert math.isclose(STANDARD.kappa, 2.0 / 7.0, rel_tol=1e-3)


def test_hypsometric_thickness() -> None:
    # isothermal layers: Δz = (R_d T / g) ln(p₁ / p₂), exactly
    p = np.array([1e5, 8e4, 5e4, 2e4])
    dz = hypsometric_thickness(p, np.full(4, 260.0))
    scale = STANDARD.dry_air_gas_constant * 260.0 / STANDARD.standard_gravity
    np.testing.assert_allclose(dz, scale * np.log(p[:-1] / p[1:]), rtol=1e-15)
    assert (dz > 0.0).all()
    # warmer air makes a thicker layer; top-down ordering gives negative thickness
    assert float(hypsometric_thickness(p[:2], np.array([280.0, 280.0]))[0]) > float(
        dz[0]
    )
    np.testing.assert_allclose(
        hypsometric_thickness(p[::-1], np.full(4, 260.0)), -dz[::-1], rtol=1e-15
    )
    # leading axes are batch axes
    assert hypsometric_thickness(np.stack([p, p]), np.full((2, 4), 260.0)).shape == (
        2,
        3,
    )


def _xrops_height(p, t_v, p_s, z_s):
    """xrops's ``hypsometric_height`` for one column, as a loop (the oracle)."""
    k = STANDARD.dry_air_gas_constant / STANDARD.standard_gravity
    z = [z_s + k * t_v[0] * np.log(p_s / p[0])]
    for i in range(len(p) - 1):
        z.append(z[-1] + k * 0.5 * (t_v[i] + t_v[i + 1]) * np.log(p[i] / p[i + 1]))
    return np.array(z)


def test_hypsometric_height() -> None:
    rng = np.random.default_rng(7)
    p = np.sort(rng.uniform(2e4, 9.5e4, (3, 5)), axis=-1)[:, ::-1]
    t_v = rng.uniform(210.0, 300.0, (3, 5))
    p_s = rng.uniform(9.6e4, 1.02e5, 3)
    z_s = rng.uniform(0.0, 800.0, 3)
    want = np.stack([_xrops_height(*c) for c in zip(p, t_v, p_s, z_s, strict=True)])
    np.testing.assert_allclose(
        hypsometric_height(p, t_v, surface_pressure=p_s, surface_height=z_s),
        want,
        rtol=1e-13,
    )
    # a scalar surface and the default height above it
    np.testing.assert_allclose(
        hypsometric_height(p, t_v, surface_pressure=1e5),
        np.stack([_xrops_height(a, b, 1e5, 0.0) for a, b in zip(p, t_v, strict=True)]),
        rtol=1e-13,
    )
    # without a surface the first level is the reference; the rest is the thickness
    z = hypsometric_height(p, t_v, surface_height=100.0)
    np.testing.assert_array_equal(z[..., 0], 100.0)
    np.testing.assert_allclose(np.diff(z), hypsometric_thickness(p, t_v), rtol=1e-12)
    # a NaN temperature makes its level and every level above it NaN
    t_nan = t_v.copy()
    t_nan[0, 2] = np.nan
    assert np.isnan(hypsometric_height(p, t_nan, surface_pressure=1e5)[0, 2:]).all()
    assert np.isfinite(hypsometric_height(p, t_nan, surface_pressure=1e5)[1]).all()


def test_hypsometric_height_of_an_isothermal_atmosphere() -> None:
    # z = H ln(p_s / p), H = R_d T / g₀
    p = np.array([9e4, 7e4, 3e4, 1e4])
    scale = STANDARD.dry_air_gas_constant * 260.0 / STANDARD.standard_gravity
    z = hypsometric_height(p, np.full(4, 260.0), surface_pressure=1e5)
    np.testing.assert_allclose(z, scale * np.log(1e5 / p), rtol=1e-14)
    assert z.dtype == np.float64
    assert (
        hypsometric_height(
            p.astype(np.float32), np.full(4, 260.0, np.float32), surface_pressure=1e5
        ).dtype
        == np.float32
    )


def test_hypsometric_height_over_high_ground() -> None:
    """With p_s < p_0 the levels above ground are measured from p_s.

    T_v = 220 + 6 ln(p / 100) K is linear in ln p, so the trapezoid of the layers is
    exact and z(p) = (R_d / g₀) (x_s − x)(T_v(x_s) + T_v(x)) / 2, x = ln p.
    """
    p = np.array([1e5, 9.25e4, 8.5e4, 7e4, 5e4])
    p_s = np.array([1.02e5, 1e5, 9.6e4, 8.5e4, 6.1e4])  # the last three underground

    def profile(pressure):
        return 220.0 + 6.0 * np.log(pressure / 100.0)

    columns = np.broadcast_to(p, (5, 5))
    z = hypsometric_height(
        columns, profile(columns), surface_pressure=p_s, surface_height=1500.0
    )
    k = STANDARD.dry_air_gas_constant / STANDARD.standard_gravity
    # below the first level T_v is that level's, by definition
    t_s = profile(np.minimum(p_s, p[0]))[:, None]
    want = 0.5 * k * np.log(np.minimum(p_s, p[0])[:, None] / p) * (t_s + profile(p))
    want[0] += k * profile(p[0]) * np.log(p_s[0] / p[0])
    np.testing.assert_allclose(z, 1500.0 + want, rtol=1e-12)
    # p_s at a level puts that level on the ground
    np.testing.assert_allclose(z[3, 2], 1500.0, rtol=1e-13)


def test_hypsometric_height_above_the_last_level() -> None:
    # isothermal: z = H ln(p_s / p) wherever p_s is, repeated levels included
    p = np.array([9e4, 7e4, 7e4, 5e4])
    scale = STANDARD.dry_air_gas_constant * 260.0 / STANDARD.standard_gravity
    z = hypsometric_height(p, np.full(4, 260.0), surface_pressure=4e4)
    np.testing.assert_allclose(z, scale * np.log(4e4 / p), rtol=1e-13)
    assert np.isnan(
        hypsometric_height(p, np.full(4, 260.0), surface_pressure=np.nan)
    ).all()


@needs_jax
def test_gradient_of_hypsometric_height_over_high_ground() -> None:
    import jax

    p, t_v = np.array([1e5, 8.5e4, 7e4]), np.array([290.0, 280.0, 268.0])

    def top(p_s, t):
        return hypsometric_height(p, t, surface_pressure=p_s)[-1]

    with jax.enable_x64(True):
        # 8.5e4 and 7e4 are levels
        for p_s in (1.01e5, 8.5e4, 8e4, 7e4, 6e4):
            d_p, d_t = jax.grad(top, argnums=(0, 1))(p_s, jax.numpy.asarray(t_v))
            np.testing.assert_allclose(
                d_p, (top(p_s + 1.0, t_v) - top(p_s - 1.0, t_v)) / 2.0, rtol=1e-6
            )
            # z is linear in T_v
            np.testing.assert_allclose(
                d_t, [top(p_s, unit) for unit in np.eye(3)], rtol=1e-12, atol=1e-12
            )


# --- temperature from potential temperature ---

RNG = np.random.default_rng(3)
P = RNG.uniform(2e4, 1.05e5, 64)
T = RNG.uniform(200.0, 310.0, 64)
OMEGA = RNG.normal(0.0, 2.0, 64)


def test_temperature_from_potential_temperature() -> None:
    assert float(temperature_from_potential_temperature(300.0, 1e5)) == 300.0
    theta = potential_temperature(T, P)
    # T = θ Π, and the round trip through θ
    np.testing.assert_allclose(
        temperature_from_potential_temperature(theta, P), T, rtol=1e-14
    )
    np.testing.assert_allclose(
        temperature_from_potential_temperature(theta, P), theta * exner(P), rtol=1e-15
    )


def test_temperature_from_theta_matches_the_wrf_formula() -> None:
    # xrops wrf_temperature: (T' + 300) ((P + PB) / 1e5) ** κ, bit for bit
    theta = T + 30.0
    expected = theta * (P / 1e5) ** STANDARD.kappa
    np.testing.assert_array_equal(
        temperature_from_potential_temperature(theta, P), expected
    )


# --- vertical velocity from pressure velocity ---


def test_vertical_velocity_written_out() -> None:
    # w = R_d T / (p g₀) for ω = −1 Pa s⁻¹
    expected = STANDARD.dry_air_gas_constant * 250.0 / (5e4 * STANDARD.standard_gravity)
    assert math.isclose(
        float(vertical_velocity(-1.0, 5e4, 250.0)), expected, rel_tol=1e-14
    )
    assert float(vertical_velocity(0.0, 5e4, 250.0)) == 0.0


def test_vertical_velocity_matches_the_era5_formula() -> None:
    # plumax load_era5: ρ = p / (R_d T), then w = −ω / (ρ g), bit for bit
    density = P / (STANDARD.dry_air_gas_constant * T)
    expected = -OMEGA / (density * STANDARD.standard_gravity)
    np.testing.assert_array_equal(vertical_velocity(OMEGA, P, T), expected)


def test_pressure_and_vertical_velocity_round_trip() -> None:
    w = vertical_velocity(OMEGA, P, T)
    np.testing.assert_allclose(pressure_velocity(w, P, T), OMEGA, rtol=1e-15)
    # linear in ω
    np.testing.assert_allclose(
        vertical_velocity(2.0 * OMEGA, P, T), 2.0 * w, rtol=1e-15
    )


@needs_jax
def test_new_thermo_under_transforms() -> None:
    import jax
    import jax.numpy as jnp

    p, t, omega = (jnp.asarray(v[:16]) for v in (P, T, OMEGA))
    for fn, args in (
        (temperature_from_potential_temperature, (t, p)),
        (vertical_velocity, (omega, p, t)),
        (pressure_velocity, (omega, p, t)),
    ):
        eager = fn(*args)
        np.testing.assert_allclose(jax.jit(fn)(*args), eager, rtol=1e-15)
        np.testing.assert_allclose(jax.vmap(fn)(*args), eager, rtol=1e-15)
        grads = jax.vmap(jax.grad(fn, argnums=(0, 1)))(*args)
        assert all(bool(jnp.isfinite(g).all()) for g in grads)
