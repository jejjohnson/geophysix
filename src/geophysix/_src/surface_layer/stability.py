"""The Businger-Dyer stability functions of the surface layer, φ and ψ.

Each side of the branch at ζ = 0 is evaluated on an argument clipped to it, so
the side that is not used never gives a gradient of NaN.
"""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any

from pipekit_array.arrays import floating_inputs, like
from pipekit_array.kernels import elementwise


def _unstable_root(zeta: Any, xp: ModuleType) -> Any:
    """x = (1 − 16ζ)^{1/4} for ζ < 0, and 1 elsewhere."""
    # ζ⁻ = min(ζ, 0)
    unstable_part = xp.where(zeta < 0.0, zeta, xp.zeros_like(zeta))
    # x = (1 − 16ζ⁻)^{1/4}
    return (1.0 - 16.0 * unstable_part) ** 0.25


def _stable_part(zeta: Any, xp: ModuleType) -> Any:
    """ζ for ζ ≥ 0, and 0 for ζ < 0; NaN stays NaN."""
    return xp.where(zeta < 0.0, xp.zeros_like(zeta), zeta)


def momentum_correction_of(zeta: Any, xp: ModuleType) -> Any:
    """ψ_m(ζ) of an array of the namespace ``xp``."""
    root = _unstable_root(zeta, xp)
    # 2 ln((1 + x)/2)
    first = 2.0 * xp.log((1.0 + root) / 2.0)
    # ln((1 + x²)/2)
    second = xp.log((1.0 + root**2) / 2.0)
    # −2 arctan x + π/2
    third = -2.0 * xp.atan(root) + like(math.pi / 2.0, zeta, xp)
    unstable = first + second + third
    # −5ζ
    stable = -5.0 * _stable_part(zeta, xp)
    return xp.where(zeta < 0.0, unstable, stable)


@elementwise()
def momentum_gradient(stability: Any) -> Any:
    """The dimensionless wind shear of the surface layer.

    φ_m(ζ) = (κz/u*) ∂U/∂z = (1 − 16ζ)^{−1/4} for ζ < 0, and 1 + 5ζ for ζ ≥ 0

    Args:
        stability: Stability parameter ζ = z/L, dimensionless.

    Returns:
        φ_m, dimensionless, in the namespace and dtype of the input.

    References:
        Dyer (1974), Boundary-Layer Meteorology 7, 363-372.

    Examples:
        Neutral and stable air:

        >>> from geophysix.surface_layer import momentum_gradient
        >>> float(momentum_gradient(0.0)), float(momentum_gradient(0.2))
        (1.0, 2.0)
    """
    xp, (zeta,) = floating_inputs(stability)
    # (1 − 16ζ)^{−1/4} = x⁻¹
    unstable = 1.0 / _unstable_root(zeta, xp)
    # 1 + 5ζ
    stable = 1.0 + 5.0 * _stable_part(zeta, xp)
    return xp.where(zeta < 0.0, unstable, stable)


@elementwise()
def heat_gradient(stability: Any) -> Any:
    """The dimensionless temperature gradient of the surface layer.

    φ_h(ζ) = (1 − 16ζ)^{−1/2} for ζ < 0, and 1 + 5ζ for ζ ≥ 0

    Args:
        stability: Stability parameter ζ = z/L, dimensionless.

    Returns:
        φ_h, dimensionless, in the namespace and dtype of the input.

    References:
        Dyer (1974), Boundary-Layer Meteorology 7, 363-372.

    Examples:
        >>> from geophysix.surface_layer import heat_gradient
        >>> round(float(heat_gradient(-0.5)), 12), float(heat_gradient(0.2))
        (0.333333333333, 2.0)
    """
    xp, (zeta,) = floating_inputs(stability)
    # (1 − 16ζ)^{−1/2} = x⁻²
    unstable = 1.0 / _unstable_root(zeta, xp) ** 2
    # 1 + 5ζ
    stable = 1.0 + 5.0 * _stable_part(zeta, xp)
    return xp.where(zeta < 0.0, unstable, stable)


@elementwise()
def momentum_correction(stability: Any) -> Any:
    """The stability correction of the logarithmic wind profile.

    ψ_m(ζ) = 2 ln((1 + x)/2) + ln((1 + x²)/2) − 2 arctan x + π/2 for ζ < 0,
    with x = (1 − 16ζ)^{1/4}, and −5ζ for ζ ≥ 0

    It is the integral of `momentum_gradient`: φ_m = 1 − ζ dψ_m/dζ.

    Args:
        stability: Stability parameter ζ = z/L, dimensionless.

    Returns:
        ψ_m, dimensionless, in the namespace and dtype of the input.

    References:
        Paulson (1970), Journal of Applied Meteorology 9, 857-861.

    Examples:
        >>> from geophysix.surface_layer import momentum_correction
        >>> float(momentum_correction(0.2))
        -1.0
        >>> float(momentum_correction(-1.0)) > 0.0
        True
    """
    xp, (zeta,) = floating_inputs(stability)
    return momentum_correction_of(zeta, xp)


@elementwise()
def heat_correction(stability: Any) -> Any:
    """The stability correction of the logarithmic temperature profile.

    ψ_h(ζ) = 2 ln((1 + x²)/2) for ζ < 0, with x = (1 − 16ζ)^{1/4}, and −5ζ for
    ζ ≥ 0

    It is the integral of `heat_gradient`: φ_h = 1 − ζ dψ_h/dζ.

    Args:
        stability: Stability parameter ζ = z/L, dimensionless.

    Returns:
        ψ_h, dimensionless, in the namespace and dtype of the input.

    References:
        Paulson (1970), Journal of Applied Meteorology 9, 857-861.

    Examples:
        >>> from geophysix.surface_layer import heat_correction
        >>> float(heat_correction(0.2))
        -1.0
        >>> float(heat_correction(-1.0)) > 0.0
        True
    """
    xp, (zeta,) = floating_inputs(stability)
    root = _unstable_root(zeta, xp)
    # 2 ln((1 + x²)/2)
    unstable = 2.0 * xp.log((1.0 + root**2) / 2.0)
    # −5ζ
    stable = -5.0 * _stable_part(zeta, xp)
    return xp.where(zeta < 0.0, unstable, stable)
