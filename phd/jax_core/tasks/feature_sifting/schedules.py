"""Per-signal time scales shared by the nonstationary sifting problems."""

import jax.numpy as jnp
from jaxtyping import Array, Float, Int


def doubling_periods(first_exponent: int, n: int) -> Int[Array, 'n']:
    """Periods 2^first_exponent, 2^(first_exponent + 1), ..., one per target signal."""
    return 2 ** (first_exponent + jnp.arange(n, dtype=jnp.int32))


def flip_signs(
    weights: Float[Array, 'n'], step_idx: Int[Array, ''], flip_periods: Int[Array, 'n'],
) -> Float[Array, 'n']:
    """Flips weight i on each step that is a positive multiple of flip_periods[i]."""
    flips = (step_idx > 0) & (step_idx % flip_periods == 0)
    return jnp.where(flips, -weights, weights)


def mature(
    signal: Float[Array, 'n'],
    noise: Float[Array, 'n'],
    age: Int[Array, 'n'],
    maturation_period: Int[Array, 'n'],
) -> Float[Array, 'n']:
    """Mixes from all noise at age 0 linearly to all signal at age maturation_period."""
    maturity = jnp.clip(age / maturation_period, 0.0, 1.0)
    return maturity * signal + (1 - maturity) * noise
