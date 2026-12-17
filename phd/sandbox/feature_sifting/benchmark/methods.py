"""Feature-sifting methods for the benchmark. Each method is listed in METHODS with its defaults and sweep."""

import equinox as eqx
import jax
import jax.numpy as jnp

from phd.jax_core.utils import tree_replace
from harness import Method


class LMS(eqx.Module):
    """Baseline: LMS on the initial candidates. It never prunes, so it shows the RMSE with no search."""
    step_size: float = eqx.field(static=True)
    w: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        return cls(hparams['step_size'], jnp.zeros(n_features), jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - self.w @ x
        return tree_replace(self, w=self.w + self.step_size * error * x), error ** 2


METHODS = [
    Method('LMS', LMS, defaults={'step_size': 2.0 ** -6},
           sweep={'step_size': [2.0 ** e for e in range(-12, -1, 2)]}),
]
