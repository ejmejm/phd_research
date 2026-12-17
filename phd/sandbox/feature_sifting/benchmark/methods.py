"""Feature-sifting methods for the benchmark. Each method is listed in METHODS with its defaults and sweep."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from phd.jax_core.optimizers.idbd import IDBDState, optax_idbd
from phd.jax_core.utils import tree_replace
from harness import Method


def reset_autostep(opt_state, mask):
    """Puts the Autostep state of the masked features back to its initial values."""
    return IDBDState(
        init_beta=opt_state.init_beta,
        beta=jnp.where(mask, opt_state.init_beta, opt_state.beta),
        h=jnp.where(mask, 0.0, opt_state.h),
        v=jnp.where(mask, 0.0, opt_state.v),
    )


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


class CBP(eqx.Module):
    """Continual backprop on Autostep: replaces the lowest-utility features at a fixed rate.

    Utility is an EMA of |w x|. Each step adds replace_rate * n_features to a budget, and each whole feature in the budget
    replaces the lowest-utility feature: its weight goes to 0, its Autostep state to the initial one and its utility to
    the median utility.
    """
    optimizer: optax.GradientTransformation = eqx.field(static=True)
    replace_rate: float = eqx.field(static=True)
    utility_decay: float = eqx.field(static=True)
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    utility: jax.Array
    replace_budget: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        optimizer = optax_idbd(meta_lr=hparams['meta_step_size'], init_lr=hparams['step_size'], autostep=True)
        w = jnp.zeros((1, n_features))
        return cls(optimizer=optimizer, replace_rate=hparams['replace_rate'], utility_decay=hparams['utility_decay'],
                   w=w, opt_state=optimizer.init(w), utility=jnp.zeros(n_features), replace_budget=jnp.zeros(()),
                   prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        updates, opt_state = self.optimizer.update((-error * x[None, :], x[None, :]), self.opt_state, self.w)
        w = optax.apply_updates(self.w, updates)
        utility = self.utility_decay * self.utility + (1 - self.utility_decay) * jnp.abs(w[0] * x)

        replace_budget = self.replace_budget + self.replace_rate * x.shape[0]
        rank = jnp.argsort(jnp.argsort(utility))    # 0 = lowest utility
        prune_mask = rank < jnp.floor(replace_budget)
        w = jnp.where(prune_mask, 0.0, w)
        opt_state = reset_autostep(opt_state, prune_mask)
        utility = jnp.where(prune_mask, jnp.median(utility), utility)
        return tree_replace(self, w=w, opt_state=opt_state, utility=utility,
                            replace_budget=replace_budget - jnp.sum(prune_mask), prune_mask=prune_mask), error ** 2


METHODS = [
    Method('LMS', LMS, defaults={'step_size': 2.0 ** -6},
           sweep={'step_size': [2.0 ** e for e in range(-12, -1, 2)]}),
    Method('CBP + Autostep', CBP,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'replace_rate': 1e-3, 'utility_decay': 0.999},
           sweep={'replace_rate': [1e-2, 1e-3, 1e-4], 'step_size': [2.0 ** e for e in range(-10, -2)]}),
]
