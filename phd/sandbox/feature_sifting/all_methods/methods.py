"""Temporary: every feature-sifting and unit-search method, on the benchmark. Each method is listed in METHODS with its defaults and sweep.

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


class AutostepCI(eqx.Module):
    """CI on Autostep (AutostepCI with trace=True in ../sign_flips/sign_flips.ipynb): a feature is pruned while
    |w| + |h| is below the band of a distractor of the same age, the bound that a distractor's |w| + |h| stays under 68%
    of the time:

        band = sqrt(alpha noise / 2 * m) (1.61 + 0.39 (1 - m)^0.75),    m = 1 - prod_k (1 - alpha_k x_k^2)^2

    noise is an EMA of the squared error at rate 1 / noise_horizon, bias-corrected. The maturity m goes from 0 at birth
    toward 1. The test uses m before this step, so a new feature survives its first step. m is kept as log(1 - m),
    because 1 - m rounds to 1 in float32 at small step sizes. A pruned feature gets w = 0, the initial Autostep state and
    m = 0.
    """
    meta_step_size: jax.Array
    noise_horizon: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    noise: jax.Array
    noise_weight: jax.Array     # the bias correction of noise
    log_immaturity: jax.Array   # log(1 - m)
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w = jnp.zeros((1, n_features))
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']),
                   noise_horizon=jnp.asarray(hparams['noise_horizon']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), noise=jnp.zeros(()), noise_weight=jnp.zeros(()),
                   log_immaturity=jnp.zeros(n_features), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        noise = self.noise + (error ** 2 - self.noise) / self.noise_horizon
        noise_weight = self.noise_weight + (1 - self.noise_weight) / self.noise_horizon

        alpha = jnp.exp(opt_state.beta[0])
        band = (jnp.sqrt(alpha * noise / noise_weight / 2 * -jnp.expm1(self.log_immaturity))
                * (1.61 + 0.39 * jnp.exp(0.75 * self.log_immaturity)))
        prune_mask = jnp.abs(w[0]) + jnp.abs(opt_state.h[0]) < band
        log_immaturity = self.log_immaturity + 2 * jnp.log1p(-jnp.minimum(alpha * x ** 2, 1.0))
        return tree_replace(self, w=jnp.where(prune_mask, 0.0, w), opt_state=reset_autostep(opt_state, prune_mask),
                            noise=noise, noise_weight=noise_weight,
                            log_immaturity=jnp.where(prune_mask, 0.0, log_immaturity),
                            prune_mask=prune_mask), error ** 2


class ZeroCrossing(eqx.Module):
    """Autostep + G&T (AutostepGT in ../clean_or_noise/clean_or_noise.ipynb, AutostepWCross in
    ../corrupted_signal/pruning_rules.ipynb): a feature is pruned the step its weight changes sign. A new feature sits at
    w = 0, so it is never pruned on arrival."""
    meta_step_size: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w = jnp.zeros((1, n_features))
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), prune_mask=jnp.zeros(n_features, dtype=bool),
                   **cls.extra_state(hparams, n_features))

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {}

    def update(self, x, error):
        return autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)

    @staticmethod
    def restart(prune_mask, w, opt_state):
        return jnp.where(prune_mask, 0.0, w), reset_autostep(opt_state, prune_mask)

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        prune_mask = self.w[0] * w[0] < 0
        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, prune_mask=prune_mask), error ** 2


class L1ZeroCrossing(ZeroCrossing):
    """Autostep + L1 + G&T (AutostepGT(l1) in ../clean_or_noise/clean_or_noise.ipynb, AutostepL1ZeroCross in
    ../corrupted_signal/stepsize_protection.ipynb): ZeroCrossing with the subgradient l1 sign(w) in the loss gradient,
    so it drives both the weight and the step-size. L1 pushes a dead weight across zero at any step size."""
    l1: jax.Array

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {'l1': jnp.asarray(hparams['l1'])}

    def update(self, x, error):
        optimizer = optax_idbd(meta_lr=self.meta_step_size, autostep=True)
        loss_grads = -error * x[None, :] + self.l1 * jnp.sign(self.w)
        updates, opt_state = optimizer.update((loss_grads, x[None, :]), self.opt_state, self.w)
        return optax.apply_updates(self.w, updates), opt_state


class WOrHCrossing(ZeroCrossing):
    """Autostep with both kill rules (AutostepWOrHCross in ../corrupted_signal/pruning_rules.ipynb): a feature is pruned
    when its weight changes sign, or when its Autostep trace h changes sign while |w| is below the median |w|."""

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        w_cross = self.w[0] * w[0] < 0
        h_cross = self.opt_state.h[0] * opt_state.h[0] < 0
        prune_mask = w_cross | (h_cross & (jnp.abs(w[0]) < jnp.median(jnp.abs(w[0]))))
        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, prune_mask=prune_mask), error ** 2


class SignFlipProtection(ZeroCrossing):
    """Autostep + G&T + sign-flip protection (AutostepSignFlipProtect in ../corrupted_signal/stepsize_protection.ipynb):
    a feature is pruned when its weight changes sign while h^2 is inside the one-sigma band of a dead feature,

        h^2 < alpha noise / 4,

    noise being an EMA of the squared error at rate sum_i(alpha_i x_i^2) / 5, with no bias correction."""
    noise: jax.Array

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {'noise': jnp.zeros(())}

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        alpha = jnp.exp(opt_state.beta[0])
        noise = self.noise + jnp.sum(alpha * x ** 2) / 5 * (error ** 2 - self.noise)
        prune_mask = (self.w[0] * w[0] < 0) & (opt_state.h[0] ** 2 < alpha * noise / 4)
        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, noise=noise, prune_mask=prune_mask), error ** 2


class AdaptiveGT(ZeroCrossing):
    """Autostep + adaptive G&T (AutostepAdaptiveGT in ../corrupted_signal/adaptive_gt.ipynb): once prune_period steps
    have passed since the last prune, the feature with the lowest |w| is pruned. When a prune hits the same slot as the
    previous one, prune_period grows by the factor 1 + increase_frac. With increase_frac = 0 this is plain G&T."""
    increase_frac: jax.Array
    prune_period: jax.Array
    steps_since_prune: jax.Array
    last_pruned: jax.Array

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {'increase_frac': jnp.asarray(hparams['increase_frac']),
                'prune_period': jnp.asarray(hparams['prune_period'], dtype=float),
                'steps_since_prune': jnp.zeros(()), 'last_pruned': jnp.array(-1)}

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        steps_since_prune = self.steps_since_prune + 1
        due = steps_since_prune >= self.prune_period
        lowest = jnp.argmin(jnp.abs(w[0]))
        prune_mask = due & (jnp.arange(x.shape[0]) == lowest)
        prune_period = jnp.where(due & (lowest == self.last_pruned), self.prune_period * (1 + self.increase_frac),
                                 self.prune_period)
        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, prune_period=prune_period,
                            steps_since_prune=jnp.where(due, 0.0, steps_since_prune),
                            last_pruned=jnp.where(due, lowest, self.last_pruned), prune_mask=prune_mask), error ** 2


class Band(ZeroCrossing):
    """Autostep + band (AutostepBand in ../clean_or_noise/clean_or_noise.ipynb, the same rule as AutostepCI with q = 1
    in ../corrupted_signal/corrupted_signal.ipynb): a feature is pruned while |w| is below the one-sigma band of a dead
    weight of the same age,

        band = sqrt(alpha noise / 2 * m),    m = 1 - prod_k (1 - alpha_k x_k^2)^2

    noise is an EMA of the squared error at rate 1 / noise_horizon, bias-corrected. The test uses m before this step,
    so a new feature survives its first step. m is kept as log(1 - m)."""
    noise_horizon: jax.Array
    noise: jax.Array
    noise_weight: jax.Array             # the bias correction of noise
    log_immaturity: jax.Array           # log(1 - m)

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {'noise_horizon': jnp.asarray(hparams['noise_horizon']), 'noise': jnp.zeros(()),
                'noise_weight': jnp.zeros(()), 'log_immaturity': jnp.zeros(n_features)}

    def band(self, alpha, noise, log_immaturity):
        return jnp.sqrt(alpha * noise / 2 * -jnp.expm1(log_immaturity))

    def utility(self, w, h):
        return jnp.abs(w)

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        noise = self.noise + (error ** 2 - self.noise) / self.noise_horizon
        noise_weight = self.noise_weight + (1 - self.noise_weight) / self.noise_horizon
        alpha = jnp.exp(opt_state.beta[0])
        prune_mask = self.utility(w[0], opt_state.h[0]) < self.band(alpha, noise / noise_weight, self.log_immaturity)
        log_immaturity = self.log_immaturity + 2 * jnp.log1p(-jnp.minimum(alpha * x ** 2, 1.0))
        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, noise=noise, noise_weight=noise_weight,
                            log_immaturity=jnp.where(prune_mask, 0.0, log_immaturity),
                            prune_mask=prune_mask), error ** 2


class AdaptiveCI(Band):
    """Autostep + utility threshold on |w| + |h| (AutostepCI with adaptive=True, trace=True in
    ../sign_flips/sign_flips.ipynb, proposed there): a feature is pruned while u = |w| + |h| is below q times the band
    of a distractor of the same age (the CI band of AutostepCI in methods.py). The bar q >= 1 adapts:

        z = u / band(m after this step)
        q += sum_i [(m_i after - m_i before) (z_i - q) + (1 - m_i after) / bar_horizon (1 - q)]

    so each feature pulls q toward its z once over its warm-up, and features still warming up pull q down toward 1.
    The test uses q from before this step."""
    bar_horizon: jax.Array
    q: jax.Array

    @classmethod
    def extra_state(cls, hparams, n_features):
        return {**super().extra_state(hparams, n_features), 'bar_horizon': jnp.asarray(hparams['bar_horizon']),
                'q': jnp.ones(())}

    def band(self, alpha, noise, log_immaturity):
        return super().band(alpha, noise, log_immaturity) * (1.61 + 0.39 * jnp.exp(0.75 * log_immaturity))

    def utility(self, w, h):
        return jnp.abs(w) + jnp.abs(h)

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = self.update(x, error)
        noise = self.noise + (error ** 2 - self.noise) / self.noise_horizon
        noise_weight = self.noise_weight + (1 - self.noise_weight) / self.noise_horizon
        alpha = jnp.exp(opt_state.beta[0])
        utility = self.utility(w[0], opt_state.h[0])
        prune_mask = utility < self.q * self.band(alpha, noise / noise_weight, self.log_immaturity)

        d_log_immaturity = 2 * jnp.log1p(-jnp.minimum(alpha * x ** 2, 1.0))
        log_immaturity = self.log_immaturity + d_log_immaturity
        band = self.band(alpha, noise / noise_weight, log_immaturity)
        z = jnp.where(band > 0, utility / band, 0.0)
        gained = jnp.exp(self.log_immaturity) * -jnp.expm1(d_log_immaturity)
        q = jnp.maximum(self.q + jnp.sum(gained * (z - self.q)
                                         + jnp.exp(log_immaturity) / self.bar_horizon * (1 - self.q)), 1.0)

        w, opt_state = self.restart(prune_mask, w, opt_state)
        return tree_replace(self, w=w, opt_state=opt_state, noise=noise, noise_weight=noise_weight,
                            log_immaturity=jnp.where(prune_mask, 0.0, log_immaturity), q=q,
                            prune_mask=prune_mask), error ** 2


AUTOSTEP = {'step_size': 2.0 ** -6, 'meta_step_size': 0.02}
STEP_SIZES = [2.0 ** e for e in range(-10, -1, 2)]


class BandTest(eqx.Module):
    """Band test (BandLayer in unit_search/multi_mnist/full_network/1_band_test.ipynb). Every slot is in the prediction
    and learns with Autostep. Each slot's clock adds its step size alpha, and when the clock reaches 1 (about every
    1 / alpha steps) the slot is tested and the clock goes back to 0. The slot is pruned if it is inside the band of a
    distractor at its step size and is not growing:

        |w| < band  and  |h| <= band / sqrt(2),    band = sqrt(alpha noise age / 2),    age = 1 - prod (1 - alpha)^2

    noise is an EMA of the squared error at rate 1 / noise_horizon, bias-corrected. A pruned slot gets w = 0, the initial
    Autostep state, and age 0.
    """
    meta_step_size: jax.Array
    noise_horizon: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    noise: jax.Array
    noise_weight: jax.Array     # the bias correction of noise
    age: jax.Array
    clock: jax.Array            # the sum of alpha since the last test
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w, zeros = jnp.zeros((1, n_features)), jnp.zeros(n_features)
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']),
                   noise_horizon=jnp.asarray(hparams['noise_horizon']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), noise=jnp.zeros(()), noise_weight=jnp.zeros(()),
                   age=zeros, clock=zeros, prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        noise = self.noise + (error ** 2 - self.noise) / self.noise_horizon
        noise_weight = self.noise_weight + (1 - self.noise_weight) / self.noise_horizon

        alpha = jnp.exp(opt_state.beta[0])
        age = 1 - jnp.maximum(1 - alpha, 0) ** 2 * (1 - self.age)
        clock = self.clock + alpha
        band = jnp.sqrt(alpha * noise / noise_weight * age / 2)
        tested = clock >= 1
        prune_mask = tested & (jnp.abs(w[0]) < band) & (jnp.abs(opt_state.h[0]) <= band / jnp.sqrt(2))
        return tree_replace(self, w=jnp.where(prune_mask, 0.0, w), opt_state=reset_autostep(opt_state, prune_mask),
                            noise=noise, noise_weight=noise_weight, age=jnp.where(prune_mask, 0.0, age),
                            clock=jnp.where(tested, 0.0, clock), prune_mask=prune_mask), error ** 2


def covariance_statistics(s, x, e, beta):
    """CovarianceStats.update of unit_search/multi_mnist/full_network/3_covariance_promotion.ipynb: adds the pair (x, e)
    to the discounted statistics s of each slot (a dict, all 0 at a slot's start). Returns the new statistics, the
    covariance of x and e, its standard error, the standard error of a distractor's covariance (mean 0, variance 1,
    centered the same way), and the effective number of pairs."""
    new_mean_weight = beta * s['mean_weight'] + (1 - beta)
    mean_rate = (1 - beta) / new_mean_weight
    measured = s['mean_weight'] > 0                     # the first step only starts the means
    mean_weight = jnp.where(measured, s['mean_weight'], 1.0)
    e_centered = e - s['e_sum'] / mean_weight
    product = (x - s['x_sum'] / mean_weight) * e_centered
    discount = lambda total, value: jnp.where(measured, beta * total + (1 - beta) * value, total)
    step = (1 - beta) * e_centered
    s = dict(
        x_sum=beta * s['x_sum'] + (1 - beta) * x, e_sum=beta * s['e_sum'] + (1 - beta) * e,
        mean_weight=new_mean_weight, product_sum=discount(s['product_sum'], product),
        product_sq_sum=discount(s['product_sq_sum'], product ** 2), weight_sum=discount(s['weight_sum'], 1.0),
        weight_sq_sum=jnp.where(measured, beta ** 2 * s['weight_sq_sum'] + (1 - beta) ** 2, s['weight_sq_sum']),
        null_var=jnp.where(measured, jnp.maximum(beta ** 2 * s['null_var'] + step ** 2 * (1 + s['null_mean_var'])
                                                 - 2 * beta * step * s['null_cross'], 0.0), s['null_var']),
        null_cross=jnp.where(measured, beta * (1 - mean_rate) * s['null_cross']
                             + step * (mean_rate - (1 - mean_rate) * s['null_mean_var']), s['null_cross']),
        null_mean_var=(1 - mean_rate) ** 2 * s['null_mean_var'] + mean_rate ** 2)

    weight_sum = jnp.where(s['weight_sum'] > 0, s['weight_sum'], 1.0)
    covariance = s['product_sum'] / weight_sum
    n_effective = s['weight_sum'] ** 2 / jnp.where(s['weight_sq_sum'] > 0, s['weight_sq_sum'], jnp.inf)
    product_var = jnp.maximum(s['product_sq_sum'] / weight_sum - covariance ** 2, 0.0)
    std_error = jnp.where(n_effective > 1, jnp.sqrt(product_var / jnp.maximum(n_effective - 1, 1e-12)), jnp.inf)
    return s, covariance, std_error, jnp.sqrt(s['null_var']) / weight_sum, n_effective


class CovariancePromotion(eqx.Module):
    """Covariance promotion (CovarianceLayer in unit_search/multi_mnist/full_network/3_covariance_promotion.ipynb).
    Every slot starts as a candidate: w = 0, outside the prediction, no learning. Each slot keeps discounted statistics
    (discount beta = 1 - 1 / horizon) of the covariance of x with the error, and of the covariance a distractor would
    have. Every horizon steps of its age, a candidate is checked:

        margin = max(lower - null, -null - upper)    lower, upper = cov -+ z std_error,    null = z null_std_error
        margin > 0 (the bands do not overlap)          -> promoted: it learns with Autostep from w = 0, never pruned
        else, margin > its margin at the last check    -> kept (the first check always keeps)
        else                                           -> pruned: the slot restarts as a candidate with fresh statistics
    """
    meta_step_size: jax.Array
    z: jax.Array
    horizon: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    candidate: jax.Array
    stats: dict
    age: jax.Array              # steps since the slot's start
    last_margin: jax.Array      # NaN before the first check
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w, zeros = jnp.zeros((1, n_features)), jnp.zeros(n_features)
        names = ['x_sum', 'e_sum', 'mean_weight', 'product_sum', 'product_sq_sum', 'weight_sum', 'weight_sq_sum',
                 'null_var', 'null_cross', 'null_mean_var']
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']), z=jnp.asarray(hparams['z']),
                   horizon=jnp.asarray(hparams['horizon']), w=w, opt_state=init_autostep(hparams['step_size'], w),
                   candidate=jnp.ones(n_features, dtype=bool), stats={name: zeros for name in names}, age=zeros,
                   last_margin=jnp.full(n_features, jnp.nan), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)      # a candidate's w is 0
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        w, opt_state = jnp.where(self.candidate, 0.0, w), reset_autostep(opt_state, self.candidate)

        stats, covariance, std_error, null_std_error, n_effective = covariance_statistics(
            self.stats, x, error, 1 - 1 / self.horizon)
        age = self.age + 1
        null = self.z * null_std_error
        margin = jnp.maximum(covariance - self.z * std_error - null, -null - covariance - self.z * std_error)

        checked = (age % jnp.round(self.horizon) == 0) & self.candidate & (n_effective > 1)
        promoted = checked & (margin > 0)
        improved = jnp.isnan(self.last_margin) | (margin > self.last_margin)
        prune_mask = checked & ~promoted & ~improved
        restart = lambda start, value: jnp.where(prune_mask, start, value)
        return tree_replace(self, w=w, opt_state=opt_state, candidate=self.candidate & ~promoted,
                            stats=jax.tree.map(lambda value: restart(0.0, value), stats), age=restart(0.0, age),
                            last_margin=restart(jnp.nan, jnp.where(checked & ~promoted, margin, self.last_margin)),
                            prune_mask=prune_mask), error ** 2


class CandidateTest(eqx.Module):
    """Candidate test with the sign rule (WeightCandidates in unit_search/candidate_rule/methods.py; the candidate test
    of unit_search/algorithm/5_connection_slots.ipynb with x^2 in place of 1). Every slot starts as a candidate: a weight
    s outside the prediction that learns at the fixed step size a = candidate_step_size, with trace h:

        s <- s + a (e x - s x^2),    h <- (1 - a x^2) h + a (e x - s x^2),    age <- 1 - (1 - a x^2)^2 (1 - age)
        band = sqrt(a noise age / 2),    noise = EMA of e^2 at rate a, bias-corrected

    Every 1 / a steps, a candidate is promoted if |s| > 4 band (it learns with Autostep from w = 0), and pruned if
    |s| < band and it is not growing (h sign(s) <= band / sqrt(2)). Every 10 / a steps, the sign rule prunes each
    established weight whose sign changed since the last sign check (a weight promoted since then has no stored sign).
    A pruned slot restarts as a candidate.
    """
    meta_step_size: jax.Array
    candidate_step_size: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    candidate: jax.Array
    signal: jax.Array           # s
    trend: jax.Array            # h
    age: jax.Array
    signs: jax.Array            # each established weight's sign at the last sign check; 0 for none
    noise: jax.Array
    noise_weight: jax.Array     # the bias correction of noise
    t: jax.Array                # steps so far
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w, zeros, scalar = jnp.zeros((1, n_features)), jnp.zeros(n_features), jnp.zeros(())
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']),
                   candidate_step_size=jnp.asarray(hparams['candidate_step_size']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), candidate=jnp.ones(n_features, dtype=bool),
                   signal=zeros, trend=zeros, age=zeros, signs=zeros, noise=scalar, noise_weight=scalar, t=scalar,
                   prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)      # a candidate's w is 0
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        w, opt_state = jnp.where(self.candidate, 0.0, w)[0], reset_autostep(opt_state, self.candidate)

        a, t = self.candidate_step_size, self.t + 1
        noise = self.noise + a * (error ** 2 - self.noise)
        noise_weight = self.noise_weight + a * (1 - self.noise_weight)
        decay = jnp.maximum(1 - a * x ** 2, 0.0)
        signal_error = error * x - self.signal * x ** 2
        signal = self.signal + a * signal_error
        trend = decay * self.trend + a * signal_error
        age = 1 - decay ** 2 * (1 - self.age)
        band = jnp.sqrt(a * noise / noise_weight * age / 2)

        period = jnp.round(1 / a)
        checked = self.candidate & (t % period == 0)
        promoted = checked & (jnp.abs(signal) > 4 * band)
        discarded = checked & (jnp.abs(signal) < band) & (trend * jnp.sign(signal) <= band / jnp.sqrt(2))
        sign_check = t % (10 * period) == 0
        cut = sign_check & ~self.candidate & (self.signs != 0) & (jnp.sign(w) != self.signs)

        prune_mask = discarded | cut
        candidate = (self.candidate & ~promoted) | prune_mask
        w = jnp.where(prune_mask, 0.0, w)
        kept = lambda value: jnp.where(candidate & ~prune_mask, value, 0.0)
        return tree_replace(self, w=w[None], opt_state=reset_autostep(opt_state, prune_mask), candidate=candidate,
                            signal=kept(signal), trend=kept(trend), age=kept(age),
                            signs=jnp.where(sign_check, jnp.sign(w) * ~candidate, self.signs), noise=noise,
                            noise_weight=noise_weight, t=t, prune_mask=prune_mask), error ** 2


class GrowAndFree(eqx.Module):
    """GROW with freeing of candidates, and the sign rule (grow and prune in
    unit_search/connection_slots/old/2_freeing_candidates.ipynb). Every slot starts as a candidate: w = 0, outside the
    prediction. Every slot sums g = e x and g^2 since its start or the last growth. With z = |sum g| / sqrt(sum g^2):

        every 1000 steps    GROW: the candidate of largest z, if z > grow_z, becomes established (Autostep from w = 0),
                            and every slot's sums restart. Each candidate with z < z_low is pruned (a new feature).
        every 10000 steps   sign rule: each established weight whose sign changed since the last sign check becomes a
                            candidate in the same slot, with w = 0 and fresh sums (a weight grown since then has no sign)
    """
    meta_step_size: jax.Array
    grow_z: jax.Array
    z_low: jax.Array
    w: jax.Array                # (1, n_features), the shape Autostep expects
    opt_state: IDBDState
    established: jax.Array
    g_sum: jax.Array
    g_sq: jax.Array
    signs: jax.Array            # each established weight's sign at the last sign check; 0 for none
    t: jax.Array                # steps so far
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        w, zeros = jnp.zeros((1, n_features)), jnp.zeros(n_features)
        return cls(meta_step_size=jnp.asarray(hparams['meta_step_size']), grow_z=jnp.asarray(hparams['grow_z']),
                   z_low=jnp.asarray(hparams['z_low']), w=w, opt_state=init_autostep(hparams['step_size'], w),
                   established=jnp.zeros(n_features, dtype=bool), g_sum=zeros, g_sq=zeros, signs=zeros,
                   t=jnp.zeros(()), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)      # a candidate's w is 0
        w, opt_state = autostep_step(self.meta_step_size, self.w, self.opt_state, x, error)
        w, opt_state = jnp.where(self.established, w, 0.0)[0], reset_autostep(opt_state, ~self.established)
        g_sum, g_sq, t = self.g_sum + error * x, self.g_sq + (error * x) ** 2, self.t + 1

        z = jnp.where(self.established, 0.0, jnp.abs(g_sum) / jnp.sqrt(jnp.maximum(g_sq, 1e-30)))
        grow_check = t % 1000 == 0
        grows = grow_check & (jnp.max(z) > self.grow_z)
        new = (jnp.arange(len(z)) == jnp.argmax(z)) & grows
        prune_mask = grow_check & ~self.established & (z < self.z_low)

        sign_check = t % 10_000 == 0
        cut = sign_check & self.established & (self.signs != 0) & (jnp.sign(w) != self.signs)
        established = (self.established | new) & ~cut
        w = jnp.where(cut, 0.0, w)
        restart = prune_mask | grows | cut
        return tree_replace(self, w=w[None], opt_state=reset_autostep(opt_state, cut), established=established,
                            g_sum=jnp.where(restart, 0.0, g_sum), g_sq=jnp.where(restart, 0.0, g_sq),
                            signs=jnp.where(sign_check, jnp.sign(w) * established, self.signs), t=t,
                            prune_mask=prune_mask), error ** 2


class AdaptiveUtilityCompetition(UtilityCompetition):
    """Learn the initial step size from the gain in squared error of recent features.

    Utility averages |w x| over examples with bias correction. Search credit decays
    over feature replacements. The response span controls how fast the initial
    step size changes. Both spans count new features and must be at least one.
    """
    credit_span: jax.Array
    response_span: jax.Array
    utility_discount: jax.Array
    credit: jax.Array
    gain_sum: jax.Array
    error_sum: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        base = UtilityCompetition.init({**hparams, 'step_size': 1.0 / n_features}, n_features, key)
        return cls(**vars(base), credit_span=jnp.asarray(hparams['credit_span']),
                   response_span=jnp.asarray(hparams['response_span']), utility_discount=jnp.ones(n_features),
                   credit=jnp.ones(n_features), gain_sum=jnp.zeros(()), error_sum=jnp.zeros(()))

    def _autostep(self, x, error):
        # Keep the learned step sizes. Normalize only the current update.
        state = self.opt_state
        alpha, h, v = jnp.exp(state.beta[0]), state.h[0], state.v[0]
        gradient = -error * x
        meta_gradient = h * gradient
        v = jnp.maximum(jnp.abs(meta_gradient), v + 1e-4 * alpha * x * x * (jnp.abs(meta_gradient) - v))
        alpha *= jnp.exp(self.meta_step_size * jnp.where(v > 0, meta_gradient / v, 0.0))
        alpha = jnp.minimum(alpha, 1.0)
        rate = alpha / jnp.maximum(1.0, jnp.sum(alpha * x * x))
        w = self.w[0] - rate * gradient
        h = h * jnp.maximum(0.0, 1 - rate * x * x) + rate * gradient
        return w, rate, state._replace(beta=jnp.log(alpha)[None], h=h[None], v=v[None])

    def step(self, x, y):
        # Compare the original prediction with the prediction without each feature.
        contribution = self.w[0] * x
        error = y - jnp.sum(contribution)
        gain = jnp.dot(self.credit, contribution * (2 * error + contribution))
        w, rate, opt_state = self._autostep(x, error)

        discount = self.utility_decay * self.utility_discount
        utility_rate = (1 - self.utility_decay) / (1 - discount)
        utility = (1 - utility_rate) * self.utility + utility_rate * jnp.abs(x) * jnp.abs(w)
        trend = (1 - rate) * self.trend + rate * (utility - self.utility)
        age = (1 - rate) * self.age + rate
        rank = jnp.argsort(jnp.argsort(utility))
        candidate = rank < jnp.floor(self.prune_fraction * x.shape[0])
        prune_mask = candidate & (age >= self.mature_age) & (trend <= 0)

        # Count every example, but update the initial step size only on replacement.
        count = prune_mask.sum()
        response = 1 - (1 - 1 / self.response_span) ** count
        gain_sum = self.gain_sum + gain
        error_sum = self.error_sum + error ** 2
        change = response * gain_sum / jnp.maximum(error_sum + jnp.abs(gain_sum), 1e-20)
        init_beta = jnp.minimum(opt_state.init_beta + change, -jnp.log(float(x.shape[0])))
        credit = self.credit * (1 - 1 / self.credit_span) ** count

        restart = lambda value: jnp.where(prune_mask, 0.0, value)
        return tree_replace(self, w=restart(w)[None], prune_mask=prune_mask,
                            opt_state=reset_autostep(opt_state._replace(init_beta=init_beta), prune_mask),
                            utility=restart(utility), trend=restart(trend), age=restart(age),
                            utility_discount=jnp.where(prune_mask, 1.0, discount),
                            credit=jnp.where(prune_mask, 1.0, credit),
                            gain_sum=(1 - response) * gain_sum, error_sum=(1 - response) * error_sum), error ** 2


R_SIZE = 128        # capacity of the record of resolved tests
R_DECAY = 0.01      # how fast old records lose weight
TIMEOUT = 4.0       # every test resolves within TIMEOUT / lam steps
EPS = 1e-8


def record_mean(z, r_p, r_w):
    """G(z): the weighted mean over the record of max(0, P - z). 0 for an empty record."""
    return jnp.sum(r_w * jnp.maximum(r_p - z, 0.0)) / (jnp.sum(r_w) + EPS)


def solve_bar(r_p, r_w, horizon, tau):
    """The bar z* that solves horizon G(z) = tau z: the gain of one new draw over the horizon pays for the tau steps of
    its test. For a set A of records, horizon / W sum_A w (p - z) = tau z has the root z_A = c S_A / (c W_A + tau),
    with c = horizon / W. Its left side is at most horizon G(z), so z_A <= z*, with equality when A is the set of
    records above z*. So z* is the largest z_A over the sets A_k = {records with p >= p_k}. An empty record gives 0."""
    above = r_p[None, :] >= r_p[:, None]                     # row k: the records in A_k
    c = horizon / (jnp.sum(r_w) + EPS)
    z = c * (above @ (r_w * r_p)) / (c * (above @ r_w) + tau)
    return jnp.maximum(jnp.max(z), 0.0)


def push_records(r_p, r_w, r_ptr, resolved, value):
    """Writes the value of each resolved slot into the ring buffer, in slot order. Each write ages the old weights by
    1 - R_DECAY, so with k writes an old record ages by (1 - R_DECAY)^k and the i-th new one by (1 - R_DECAY)^(k-1-i)."""
    rank = jnp.cumsum(resolved) - 1
    k = jnp.sum(resolved)
    position = jnp.where(resolved, (r_ptr + rank) % R_SIZE, R_SIZE)     # R_SIZE: not written
    r_w = r_w * (1 - R_DECAY) ** k
    r_p = r_p.at[position].set(value, mode='drop')
    r_w = r_w.at[position].set((1 - R_DECAY) ** (k - 1 - rank), mode='drop')
    return r_p, r_w, (r_ptr + k) % R_SIZE


class Fable(eqx.Module):
    """Fable (old/baseline_comparison.ipynb): reservoir-index pruning on LMS. Each feature tests whether its utility
    is above a bar z*. EMAs at rate lam give the utility a confidence interval of beta standard errors:

        a = g + w m,   p = a^2 / m,   upper and lower bounds from a -+ beta se,   g = EMA(e x), m = EMA(x^2)

    A test resolves once: passed (lower bound > z*, records p), failed (upper bound < z*, records the upper bound), or
    timed out (age > TIMEOUT / lam, records p). The record of resolved tests sets z*: horizon G(z*) = z* / lam. Each
    step, the feature with the lowest upper bound is pruned if that bound is below z*."""
    step_size: jax.Array
    lam: jax.Array
    horizon: jax.Array
    beta: jax.Array
    w: jax.Array
    g: jax.Array
    q: jax.Array                # EMA((e x)^2)
    m: jax.Array
    age: jax.Array
    counted: jax.Array          # the test of this feature has resolved
    r_p: jax.Array
    r_w: jax.Array
    r_ptr: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        zeros = jnp.zeros(n_features)
        return cls(step_size=jnp.asarray(hparams['step_size']), lam=jnp.asarray(hparams['lam']),
                   horizon=jnp.asarray(hparams['horizon']), beta=jnp.asarray(hparams['beta']), w=zeros, g=zeros,
                   q=zeros, m=jnp.ones(n_features), age=zeros, counted=jnp.zeros(n_features, dtype=bool),
                   r_p=jnp.zeros(R_SIZE), r_w=jnp.zeros(R_SIZE), r_ptr=jnp.array(0),
                   prune_mask=jnp.zeros(n_features, dtype=bool))

    def measure(self, x, e):
        """Learns and returns (the learner with new statistics, the utility p, its lower and upper bounds)."""
        lam = self.lam
        w = self.w + self.step_size * e * x
        g = (1 - lam) * self.g + lam * e * x
        m = (1 - lam) * self.m + lam * x ** 2
        q = (1 - lam) * self.q + lam * (e * x) ** 2
        age = self.age + 1
        se = self.beta * jnp.sqrt(jnp.maximum(q - g ** 2, 0.0) / jnp.minimum(age, 2 / lam))
        a = g + w * m
        lo, hi = a - se, a + se
        p = a ** 2 / (m + EPS)
        upper = jnp.maximum(lo ** 2, hi ** 2) / (m + EPS)
        lower = jnp.where(lo * hi > 0, jnp.minimum(lo ** 2, hi ** 2), 0.0) / (m + EPS)
        return tree_replace(self, w=w, g=g, q=q, m=m, age=age), p, lower, upper

    def respawn(self, prune_mask):
        reset = lambda value: jnp.where(prune_mask, 0.0, value)
        return tree_replace(self, w=reset(self.w), g=reset(self.g), q=reset(self.q), age=reset(self.age),
                            m=jnp.where(prune_mask, jnp.mean(self.m), self.m))

    def step(self, x, y):
        error = y - jnp.sum(self.w * x)
        learner, p, lower, upper = self.measure(x, error)
        z_star = solve_bar(self.r_p, self.r_w, self.horizon, 1 / self.lam)

        open_test = ~self.counted
        passed = open_test & (lower > z_star)
        failed = open_test & (upper < z_star)
        timeout = open_test & ~passed & ~failed & (learner.age > TIMEOUT / self.lam)
        resolved = passed | failed | timeout
        r_p, r_w, r_ptr = push_records(self.r_p, self.r_w, self.r_ptr, resolved, jnp.where(failed, upper, p))

        worst = jnp.argmin(upper)
        prune_mask = (jnp.arange(x.shape[0]) == worst) & (upper[worst] < z_star)
        learner = tree_replace(learner, counted=(self.counted | resolved) & ~prune_mask, r_p=r_p, r_w=r_w,
                               r_ptr=r_ptr, prune_mask=prune_mask)
        return learner.respawn(prune_mask), error ** 2


class Hybrid(Fable):
    """Hybrid (old/baseline_comparison.ipynb): Fable with a center that does not depend on the current weight, a
    conservative width and an L1 utility. Every EMA starts at 0 and is bias-corrected by c = 1 - (1 - lam)^age:

        a = EMA((e + w x) x),   p = |a| / m EMA(|x|),   se = beta sqrt(EMA((e x)^2) / n_eff),   m = EMA(x^2)

    with n_eff the Kish effective sample size of the EMA. The g field of Fable holds EMA(|x|)."""
    a: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        fable = Fable.init(hparams, n_features, key)
        return cls(**{**vars(fable), 'm': jnp.zeros(n_features)}, a=jnp.zeros(n_features))

    def measure(self, x, e):
        lam = self.lam
        a = (1 - lam) * self.a + lam * (e + self.w * x) * x
        g = (1 - lam) * self.g + lam * jnp.abs(x)
        m = (1 - lam) * self.m + lam * x ** 2
        q = (1 - lam) * self.q + lam * (e * x) ** 2
        age = self.age + 1
        w = self.w + self.step_size * e * x

        c = 1 - (1 - lam) ** age
        n_eff = c * (2 - lam) / (lam * (2 - c) + EPS)
        se = self.beta * jnp.sqrt(q / c / n_eff)
        lo, hi = a / c - se, a / c + se
        scale = (g / c) / (m / c + EPS)
        p = jnp.abs(a / c) * scale
        upper = jnp.maximum(jnp.abs(lo), jnp.abs(hi)) * scale
        lower = jnp.where(lo * hi > 0, jnp.minimum(jnp.abs(lo), jnp.abs(hi)), 0.0) * scale
        return tree_replace(self, w=w, a=a, g=g, q=q, m=m, age=age), p, lower, upper

    def respawn(self, prune_mask):
        reset = lambda value: jnp.where(prune_mask, 0.0, value)
        return tree_replace(self, w=reset(self.w), a=reset(self.a), g=reset(self.g), q=reset(self.q),
                            m=reset(self.m), age=reset(self.age))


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
    Method('Autostep + CI on |w| + |h|', AutostepCI,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'noise_horizon': 1000.0},
           sweep={'step_size': [2.0 ** e for e in range(-10, -2)]}),
    Method('Autostep + G&T (w crosses 0)', ZeroCrossing, defaults=AUTOSTEP, sweep={'step_size': STEP_SIZES}),
    Method('Autostep + L1 + G&T (w crosses 0)', L1ZeroCrossing, defaults={**AUTOSTEP, 'l1': 0.01},
           sweep={'l1': [0.001, 0.003, 0.01, 0.03, 0.1]}),
    Method('Autostep + w or h crosses 0', WOrHCrossing, defaults=AUTOSTEP, sweep={'step_size': STEP_SIZES}),
    Method('Autostep + sign-flip protection', SignFlipProtection, defaults=AUTOSTEP, sweep={'step_size': STEP_SIZES}),
    Method('Autostep + adaptive G&T', AdaptiveGT, defaults={**AUTOSTEP, 'prune_period': 50, 'increase_frac': 0.02},
           sweep={'increase_frac': [0.0, 0.02, 0.08, 0.32]}),
    Method('Autostep + band on |w|', Band, defaults={**AUTOSTEP, 'noise_horizon': 1000.0},
           sweep={'step_size': STEP_SIZES}),
    Method('Autostep + utility threshold on |w| + |h|', AdaptiveCI,
           defaults={**AUTOSTEP, 'noise_horizon': 1000.0, 'bar_horizon': 100_000.0},
           sweep={'bar_horizon': [1e3, 1e4, 1e5, 1e6]}),
    Method('Band test + Autostep', BandTest,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'noise_horizon': 1000.0},
           sweep={'step_size': [2.0 ** e for e in range(-10, -2, 2)]}),
    Method('Covariance promotion + Autostep', CovariancePromotion,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'z': 1.5, 'horizon': 1000.0},
           sweep={'z': [0.5, 1.0, 1.5, 2.0, 3.0]}),
    Method('Candidate test + sign rule + Autostep', CandidateTest,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'candidate_step_size': 1e-3},
           sweep={'candidate_step_size': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]}),
    Method('GROW + freeing + sign rule + Autostep', GrowAndFree,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'grow_z': 6.0, 'z_low': 1.0},
           sweep={'z_low': [0.0, 0.5, 1.0, 2.0, 3.0]}),
    Method('Adaptive utility competition', AdaptiveUtilityCompetition,
           defaults={'meta_step_size': 0.02, 'prune_fraction': 0.5, 'mature_age': 0.5,
                     'utility_decay': 0.999, 'credit_span': 50.0, 'response_span': 50.0},
           sweep={'credit_span': [10.0, 50.0, 250.0]}),
    Method('Fable', Fable, defaults={'step_size': 2.0 ** -6, 'lam': 0.005, 'horizon': 1e5, 'beta': 2.0},
           sweep={'horizon': [1e3, 1e4, 1e5, 1e6]}),
    Method('Hybrid (Fable with L1 utility)', Hybrid,
           defaults={'step_size': 2.0 ** -6, 'lam': 0.005, 'horizon': 1e5, 'beta': 1.96},
           sweep={'horizon': [1e3, 1e4, 1e5, 1e6]}),
]
