"""The scales of the surface layer: u*, 1/L, their coupled solve, and w*."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Literal

from pipekit_array.arrays import floating_inputs, like
from pipekit_array.kernels import elementwise

from geophysix._src.constants.records import STANDARD, Constants
from geophysix._src.surface_layer.stability import momentum_correction_of
from geophysix.exceptions import GeophysixError


StableLimit = Literal["nan", "cap"]

# floor on u*, m s⁻¹, where it divides 1/L, so that calm air stays finite
_FRICTION_VELOCITY_FLOOR = 1.0e-3


def _friction_velocity(
    wind_speed: Any,
    height: Any,
    roughness_length: Any,
    inverse_length: Any,
    von_karman: Any,
    xp: ModuleType,
) -> Any:
    """u* = κU / (ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L)) of arrays of ``xp``."""
    log_ratio = xp.log(height / roughness_length)
    # ψ_m(z/L)
    top = momentum_correction_of(height * inverse_length, xp)
    # ψ_m(z₀/L)
    bottom = momentum_correction_of(roughness_length * inverse_length, xp)
    # u* = κU / (ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L))
    return von_karman * wind_speed / (log_ratio - top + bottom)


def _inverse_length(friction_velocity: Any, buoyancy: Any, xp: ModuleType) -> Any:
    """1/L = −b / max(u*, 10⁻³ m s⁻¹)³ of arrays of ``xp``."""
    floor = like(_FRICTION_VELOCITY_FLOOR, friction_velocity, xp)
    floored = xp.where(friction_velocity < floor, floor, friction_velocity)
    return -buoyancy / floored**3


@elementwise()
def friction_velocity(
    wind_speed: Any,
    height: Any,
    roughness_length: Any,
    inverse_obukhov_length: Any,
    *,
    constants: Constants = STANDARD,
) -> Any:
    """The friction velocity from the wind at one height, by the corrected log law.

    u* = κU / (ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L))

    with ψ_m of `momentum_correction`. When 1/L is not known,
    `surface_layer_scales` solves for both.

    Args:
        wind_speed: Wind speed U at the height z, m s⁻¹.
        height: Height z above the surface, m; > z₀.
        roughness_length: Roughness length z₀, m; > 0.
        inverse_obukhov_length: 1/L, m⁻¹; 0 in neutral air.
        constants: The constants record, for κ; ``STANDARD`` by default.

    Returns:
        u*, m s⁻¹, broadcast over the inputs, in their namespace and dtype.

    Examples:
        Neutral air follows the plain log law, κU / ln(z/z₀):

        >>> import math
        >>> from geophysix.surface_layer import friction_velocity
        >>> neutral = float(friction_velocity(5.0, 10.0, 0.1, 0.0))
        >>> math.isclose(neutral, 0.4 * 5.0 / math.log(100.0))
        True

        Unstable air mixes more momentum down, so u* is larger:

        >>> float(friction_velocity(5.0, 10.0, 0.1, -0.05)) > neutral
        True
    """
    xp, (wind_speed, height, roughness_length, inverse_length) = floating_inputs(
        wind_speed,
        height,
        roughness_length,
        inverse_obukhov_length,
        params=(constants.von_karman,),
    )
    kappa = like(constants.von_karman, wind_speed, xp)
    return _friction_velocity(
        wind_speed, height, roughness_length, inverse_length, kappa, xp
    )


@elementwise()
def inverse_obukhov_length(
    friction_velocity: Any,
    heat_flux: Any,
    temperature: Any,
    density: Any,
    *,
    constants: Constants = STANDARD,
) -> Any:
    """The inverse Obukhov length, from the friction velocity and the heat flux.

    1/L = −κgH / (ρ c_p T u*³)

    1/L is returned because it is 0 in neutral air, where L is infinite. The
    usual form has the flux of potential temperature over θ; H/(ρ c_p) is the
    flux of T, and the factor θ/T cancels. Below u* = 10⁻³ m s⁻¹ the floor
    10⁻³ m s⁻¹ is used, so calm air gives a finite value.

    Args:
        friction_velocity: Friction velocity u*, m s⁻¹.
        heat_flux: Sensible heat flux H, W m⁻², positive upward.
        temperature: Air temperature T, K.
        density: Air density ρ, kg m⁻³ (`geophysix.thermo.dry_air_density`).
        constants: The constants record, for κ, g₀ and c_p; ``STANDARD`` by
            default.

    Returns:
        1/L, m⁻¹, negative for H > 0, broadcast over the inputs, in their
        namespace and dtype.

    Examples:
        >>> from geophysix.surface_layer import inverse_obukhov_length
        >>> round(float(inverse_obukhov_length(0.4, 200.0, 300.0, 1.2)), 3)
        -0.034
        >>> float(inverse_obukhov_length(0.4, 0.0, 300.0, 1.2)) == 0.0
        True
    """
    xp, (velocity, heat_flux, temperature, density) = floating_inputs(
        friction_velocity,
        heat_flux,
        temperature,
        density,
        params=_heat_parameters(constants),
    )
    kappa = like(constants.von_karman, velocity, xp)
    # b = κgH / (ρ c_p T)
    buoyancy = kappa * _buoyancy_flux(heat_flux, temperature, density, constants, xp)
    return _inverse_length(velocity, buoyancy, xp)


@elementwise()
def convective_velocity(
    heat_flux: Any,
    boundary_layer_height: Any,
    temperature: Any,
    density: Any,
    *,
    constants: Constants = STANDARD,
) -> Any:
    """The convective velocity scale of a heated boundary layer.

    w* = (gHh / (ρ c_p T))^{1/3} for H > 0, and 0 otherwise

    The gradient is 0 for H ≤ 0, not ``nan``.

    Args:
        heat_flux: Sensible heat flux H, W m⁻², positive upward.
        boundary_layer_height: Height h of the boundary layer, m.
        temperature: Air temperature T, K.
        density: Air density ρ, kg m⁻³ (`geophysix.thermo.dry_air_density`).
        constants: The constants record, for g₀ and c_p; ``STANDARD`` by default.

    Returns:
        w*, m s⁻¹, broadcast over the inputs, in their namespace and dtype.

    Examples:
        >>> from geophysix.surface_layer import convective_velocity
        >>> round(float(convective_velocity(200.0, 1000.0, 300.0, 1.2)), 1)
        1.8
        >>> float(convective_velocity(-20.0, 200.0, 280.0, 1.2))
        0.0
    """
    xp, (heat_flux, depth, temperature, density) = floating_inputs(
        heat_flux,
        boundary_layer_height,
        temperature,
        density,
        params=_heat_parameters(constants),
    )
    # w*³ = gHh / (ρ c_p T)
    cube = _buoyancy_flux(heat_flux, temperature, density, constants, xp) * depth
    # NaN is not ≤ 0, so it stays NaN
    is_still = cube <= 0.0
    # double where: the root never sees 0, so its gradient stays finite
    safe_cube = xp.where(is_still, xp.ones_like(cube), cube)
    root = safe_cube ** (1.0 / 3.0)
    return xp.where(is_still, xp.zeros_like(cube), root)


@elementwise(n_outputs=2)
def surface_layer_scales(
    wind_speed: Any,
    height: Any,
    roughness_length: Any,
    heat_flux: Any,
    temperature: Any,
    density: Any,
    *,
    stable_limit: StableLimit = "nan",
    n_iterations: int = 20,
    constants: Constants = STANDARD,
) -> tuple[Any, Any]:
    """The friction velocity and the inverse Obukhov length, solved together.

    u* = κU / (ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L)),  1/L = −κgH / (ρ c_p T u*³)

    In stable air the two have a solution only for a downward heat flux up to

        |H|_max = (ρ c_p T / κg) (ln(z/z₀) / (10 (z − z₀))) u_c³,

    with u_c = κU / (1.5 ln(z/z₀)) the friction velocity at the limit. At
    U = 2 m s⁻¹, z = 10 m and z₀ = 0.1 m it is 6 W m⁻², so clear nights with
    little wind are often past it. ``stable_limit`` says what is returned there.

    Algorithm:
        1. Start from neutral air, 1/L = 0.
        2. Repeat ``n_iterations`` times: u* from the log law, then 1/L from u*.
        3. Past the stable limit, return NaN or the state at the limit.

    The number of iterations is fixed, so gradients pass through the loop. Air
    close to the stable limit, and very unstable air in light wind, converge
    slowly: at U = 1 m s⁻¹ and H = 300 W m⁻², 20 iterations leave 0.04 % in 1/L.

    Args:
        wind_speed: Wind speed U at the height z, m s⁻¹.
        height: Height z above the surface, m; > z₀.
        roughness_length: Roughness length z₀, m; > 0.
        heat_flux: Sensible heat flux H, W m⁻², positive upward.
        temperature: Air temperature T at z, K.
        density: Air density ρ, kg m⁻³ (`geophysix.thermo.dry_air_density`).
        stable_limit: What to return where the heat flux is past the limit:
            ``"nan"``, since no solution exists, or ``"cap"``, the state at the
            limit, u* = u_c and 1/L = ln(z/z₀) / (10 (z − z₀)).
        n_iterations: The number of fixed-point iterations, ≥ 1.
        constants: The constants record, for κ, g₀ and c_p; ``STANDARD`` by
            default.

    Returns:
        (u*, 1/L), m s⁻¹ and m⁻¹, broadcast over the inputs, in their namespace
        and dtype.

    Raises:
        GeophysixError: If ``stable_limit`` is unknown or ``n_iterations`` is
            below 1.

    References:
        Dyer (1974), Boundary-Layer Meteorology 7, 363-372.

    Examples:
        A sunny afternoon is unstable:

        >>> from geophysix.surface_layer import surface_layer_scales
        >>> u_star, inverse_length = surface_layer_scales(
        ...     5.0, 10.0, 0.1, 200.0, 300.0, 1.2
        ... )
        >>> bool(u_star > 0.434), bool(inverse_length < 0.0)
        (True, True)

        A calm clear night has no solution, or the state at the limit:

        >>> night = (2.0, 10.0, 0.1, -20.0, 280.0, 1.25)
        >>> [float(x) for x in surface_layer_scales(*night)]
        [nan, nan]
        >>> u_star, inverse_length = surface_layer_scales(
        ...     *night, stable_limit="cap"
        ... )
        >>> round(float(u_star), 3), round(float(10.0 * inverse_length), 3)
        (0.116, 0.465)
    """
    if stable_limit not in ("nan", "cap"):
        msg = f"stable_limit must be 'nan' or 'cap', got {stable_limit!r}"
        raise GeophysixError(msg)
    if n_iterations < 1:
        msg = f"n_iterations must be ≥ 1, got {n_iterations}"
        raise GeophysixError(msg)
    xp, (speed, height, roughness_length, heat_flux, temperature, density) = (
        floating_inputs(
            wind_speed,
            height,
            roughness_length,
            heat_flux,
            temperature,
            density,
            params=_heat_parameters(constants),
        )
    )
    kappa = like(constants.von_karman, speed, xp)
    # b = κgH / (ρ c_p T)
    buoyancy = kappa * _buoyancy_flux(heat_flux, temperature, density, constants, xp)

    # --- the stable limit ---
    log_ratio = xp.log(height / roughness_length)
    # u_c = κU / (1.5 ln(z/z₀))
    limit_velocity = kappa * speed / (1.5 * log_ratio)
    # 1/L_c = ln(z/z₀) / (10 (z − z₀))
    limit_inverse_length = log_ratio / (10.0 * (height - roughness_length))
    # −b > u_c³ / L_c
    is_past_limit = -buoyancy > limit_inverse_length * limit_velocity**3
    # neutral where there is no solution, so the loop and its gradient stay finite
    solvable = xp.where(is_past_limit, xp.zeros_like(buoyancy), buoyancy)

    # --- the fixed point ---
    inverse_length = xp.zeros_like(solvable * speed)
    for _ in range(n_iterations):
        velocity = _friction_velocity(
            speed, height, roughness_length, inverse_length, kappa, xp
        )
        inverse_length = _inverse_length(velocity, solvable, xp)
    velocity = _friction_velocity(
        speed, height, roughness_length, inverse_length, kappa, xp
    )

    if stable_limit == "nan":
        limit_velocity = xp.full_like(velocity, float("nan"))
        limit_inverse_length = limit_velocity
    return (
        xp.where(is_past_limit, limit_velocity, velocity),
        xp.where(is_past_limit, limit_inverse_length, inverse_length),
    )


def _heat_parameters(constants: Constants) -> tuple[Any, ...]:
    """The constants of the buoyancy flux and the log law, κ, g₀ and c_p."""
    return (
        constants.von_karman,
        constants.standard_gravity,
        constants.dry_air_heat_capacity,
    )


def _buoyancy_flux(
    heat_flux: Any, temperature: Any, density: Any, constants: Constants, xp: ModuleType
) -> Any:
    """gH / (ρ c_p T), m² s⁻³, of arrays of ``xp``."""
    gravity = like(constants.standard_gravity, heat_flux, xp)
    heat_capacity = like(constants.dry_air_heat_capacity, heat_flux, xp)
    return gravity * heat_flux / (density * heat_capacity * temperature)
