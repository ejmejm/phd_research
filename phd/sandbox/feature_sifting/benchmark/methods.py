"""Feature-sifting methods for the benchmark. Each method is listed in METHODS with its defaults and sweep.

The harness vmaps over hyperparameter configs, so a hyperparameter can arrive in init as a traced scalar: keep it in an
array field (not a static one) and out of Python control flow."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from phd.jax_core.optimizers.idbd import IDBDState, optax_idbd
from phd.jax_core.utils import tree_replace
from harness import Method


def autostep_step(meta_step_size, w, opt_state, x, error):
    """One Autostep step on the weights w, shape (1, n_features), of a linear prediction with this error."""
    optimizer = optax_idbd(meta_lr=meta_step_size, autostep=True)   # the initial step size is in opt_state
    updates, opt_state = optimizer.update((-error * x[None, :], x[None, :]), opt_state, w)
    return optax.apply_updates(w, updates), opt_state


def init_autostep(step_size, w):
    return optax_idbd(init_lr=step_size, autostep=True).init(w)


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
    step_size: jax.Array
    w: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        return cls(jnp.asarray(hparams['step_size']), jnp.zeros(n_features), jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - self.w @ x
        return tree_replace(self, w=self.w + self.step_size * error * x), error ** 2


class CBP(eqx.Module):
    """Continual backprop on Autostep: replaces the lowest-utility features at a fixed rate.

    Utility is an EMA of |w x|. Each step adds replace_rate * n_features to a budget, and each whole feature in the budget
    replaces the lowest-utility feature: its weight goes to 0, its Autostep state to the initial one and its utility to
    the median utility.
    """
    meta_step_size: jax.Array
    replace_rate: jax.Array
    utility_decay: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    utility: jax.Array
    replace_budget: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w = jnp.zeros((1, n_features))
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']),
                   replace_rate=jnp.asarray(hparams['replace_rate']),
                   utility_decay=jnp.asarray(hparams['utility_decay']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), utility=jnp.zeros(n_features),
                   replace_budget=jnp.zeros(()), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        utility = self.utility_decay * self.utility + (1 - self.utility_decay) * jnp.abs(w[0] * x)

        replace_budget = self.replace_budget + self.replace_rate * x.shape[0]
        rank = jnp.argsort(jnp.argsort(utility))    # 0 = lowest utility
        prune_mask = rank < jnp.floor(replace_budget)
        w = jnp.where(prune_mask, 0.0, w)
        opt_state = reset_autostep(opt_state, prune_mask)
        utility = jnp.where(prune_mask, jnp.median(utility), utility)
        return tree_replace(self, w=w, opt_state=opt_state, utility=utility,
                            replace_budget=replace_budget - jnp.sum(prune_mask), prune_mask=prune_mask), error ** 2


class UtilityCompetition(eqx.Module):
    """Utility competition on Autostep: the features in the bottom prune_fraction by utility are candidates, and each
    candidate is pruned unless it is protected. A feature is protected while it is young or its utility increases.

    Utility is an EMA of |x| (|w| + |h|). The trend and the age are EMAs at the feature's learned step size: of the
    change in utility, and toward 1. A feature is young while its age is below mature_age. A pruned feature gets w = 0,
    the initial Autostep state, and utility, trend and age of 0.
    """
    meta_step_size: jax.Array
    prune_fraction: jax.Array
    mature_age: jax.Array
    utility_decay: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    utility: jax.Array
    trend: jax.Array
    age: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w = jnp.zeros((1, n_features))
        zeros = jnp.zeros(n_features)
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']),
                   prune_fraction=jnp.asarray(hparams['prune_fraction']),
                   mature_age=jnp.asarray(hparams['mature_age']), utility_decay=jnp.asarray(hparams['utility_decay']),
                   w=w, opt_state=init_autostep(hparams['step_size'], w), utility=zeros, trend=zeros, age=zeros,
                   prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)

        alpha = jnp.exp(opt_state.beta[0])
        contribution = jnp.abs(x) * (jnp.abs(w[0]) + jnp.abs(opt_state.h[0]))
        utility = self.utility_decay * self.utility + (1 - self.utility_decay) * contribution
        trend = (1 - alpha) * self.trend + alpha * (utility - self.utility)
        age = (1 - alpha) * self.age + alpha

        rank = jnp.argsort(jnp.argsort(utility))    # 0 = lowest utility
        candidate = rank < jnp.floor(self.prune_fraction * x.shape[0])
        prune_mask = candidate & (age >= self.mature_age) & (trend <= 0)
        restart = lambda value: jnp.where(prune_mask, 0.0, value)
        return tree_replace(self, w=restart(w), opt_state=reset_autostep(opt_state, prune_mask),
                            utility=restart(utility), trend=restart(trend), age=restart(age),
                            prune_mask=prune_mask), error ** 2


METHODS = [
    Method('LMS', LMS, defaults={'step_size': 2.0 ** -6},
           sweep={'step_size': [2.0 ** e for e in range(-12, -1, 2)]}),
    Method('CBP + Autostep', CBP,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'replace_rate': 1e-3, 'utility_decay': 0.999},
           sweep={'replace_rate': [1e-2, 1e-3, 1e-4], 'step_size': [2.0 ** e for e in range(-10, -2)]}),
    Method('Utility competition + Autostep', UtilityCompetition,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'prune_fraction': 0.5, 'mature_age': 0.5,
                     'utility_decay': 0.999},
           sweep={'mature_age': [0.25, 0.5, 0.75, 0.9], 'step_size': [2.0 ** e for e in range(-10, -2)]}),
]
