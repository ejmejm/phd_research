"""Feature-sifting methods for the benchmark. Each method is listed in METHODS with its defaults and sweep.

Every Autostep method has the hyperparameter keep_step_sizes (see autostep_step). Its default is True.

The harness vmaps over hyperparameter configs, so a hyperparameter can arrive in init as a traced scalar: keep it in an
array field (not a static one) and out of Python control flow."""

import equinox as eqx
import jax
import jax.numpy as jnp

from phd.jax_core.optimizers.idbd import IDBDState, optax_idbd
from phd.jax_core.utils import tree_replace
from harness import Method


def autostep_step(meta_step_size, keep_step_sizes, w, opt_state, x, error):
    """One Autostep step on the weights w, shape (1, n_features), of a linear prediction with this error. Returns the
    weights, the step sizes of this update, shape (n_features,), and the Autostep state.

    On a step with sum(alpha x^2) > 1, Autostep divides the update by that sum. Standard Autostep also stores the
    divided step sizes. With keep_step_sizes, the stored step sizes do not change, and they are at most 1.
    """
    alpha, h, v = jnp.exp(opt_state.beta[0]), opt_state.h[0], opt_state.v[0]
    gradient = -error * x
    meta_gradient = h * gradient
    v = jnp.maximum(jnp.abs(meta_gradient), v + 1e-4 * alpha * x * x * (jnp.abs(meta_gradient) - v))
    alpha *= jnp.exp(meta_step_size * jnp.where(v > 0, meta_gradient / v, 0.0))
    alpha = jnp.where(keep_step_sizes, jnp.minimum(alpha, 1.0), alpha)
    rate = alpha / jnp.maximum(1.0, jnp.sum(alpha * x * x))
    w = w - rate * gradient
    h = h * jnp.maximum(0.0, 1 - rate * x * x) + rate * gradient
    stored = jnp.where(keep_step_sizes, alpha, rate)
    return w, rate, opt_state._replace(beta=jnp.log(stored)[None], h=h[None], v=v[None])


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
    keep_step_sizes: jax.Array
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
                   keep_step_sizes=jnp.asarray(hparams['keep_step_sizes']),
                   replace_rate=jnp.asarray(hparams['replace_rate']),
                   utility_decay=jnp.asarray(hparams['utility_decay']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), utility=jnp.zeros(n_features),
                   replace_budget=jnp.zeros(()), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, _, opt_state = autostep_step(self.meta_step_size, self.keep_step_sizes, self.w, self.opt_state, x,
                                        error)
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
    keep_step_sizes: jax.Array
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
                   keep_step_sizes=jnp.asarray(hparams['keep_step_sizes']),
                   prune_fraction=jnp.asarray(hparams['prune_fraction']),
                   mature_age=jnp.asarray(hparams['mature_age']), utility_decay=jnp.asarray(hparams['utility_decay']),
                   w=w, opt_state=init_autostep(hparams['step_size'], w), utility=zeros, trend=zeros, age=zeros,
                   prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, _, opt_state = autostep_step(self.meta_step_size, self.keep_step_sizes, self.w, self.opt_state, x,
                                        error)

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
    keep_step_sizes: jax.Array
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
                   keep_step_sizes=jnp.asarray(hparams['keep_step_sizes']),
                   noise_horizon=jnp.asarray(hparams['noise_horizon']), w=w,
                   opt_state=init_autostep(hparams['step_size'], w), noise=jnp.zeros(()), noise_weight=jnp.zeros(()),
                   log_immaturity=jnp.zeros(n_features), prune_mask=jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, _, opt_state = autostep_step(self.meta_step_size, self.keep_step_sizes, self.w, self.opt_state, x,
                                        error)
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
        base = UtilityCompetition.init(hparams, n_features, key)
        return cls(**vars(base), credit_span=jnp.asarray(hparams['credit_span']),
                   response_span=jnp.asarray(hparams['response_span']), utility_discount=jnp.ones(n_features),
                   credit=jnp.ones(n_features), gain_sum=jnp.zeros(()), error_sum=jnp.zeros(()))

    def step(self, x, y):
        # Compare the original prediction with the prediction without each feature.
        contribution = self.w[0] * x
        error = y - jnp.sum(contribution)
        gain = jnp.dot(self.credit, contribution * (2 * error + contribution))
        w, rate, opt_state = autostep_step(self.meta_step_size, self.keep_step_sizes, self.w, self.opt_state, x,
                                           error)

        discount = self.utility_decay * self.utility_discount
        utility_rate = (1 - self.utility_decay) / (1 - discount)
        utility = (1 - utility_rate) * self.utility + utility_rate * jnp.abs(x) * jnp.abs(w[0])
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
        return tree_replace(self, w=restart(w), prune_mask=prune_mask,
                            opt_state=reset_autostep(opt_state._replace(init_beta=init_beta), prune_mask),
                            utility=restart(utility), trend=restart(trend), age=restart(age),
                            utility_discount=jnp.where(prune_mask, 1.0, discount),
                            credit=jnp.where(prune_mask, 1.0, credit),
                            gain_sum=(1 - response) * gain_sum, error_sum=(1 - response) * error_sum), error ** 2


class PromotionUtilityCompetition(UtilityCompetition):
    """Set the initial rate from replacements and the strength of first-time promotions.

    A slot earns a promotion if it survives its first test after protection ends.
    Each replacement adds λ to the count. The strongest promotion discounts the count.
    With the noise filter on, no promotion earns credit unless the best utility exceeds
    the estimated noise level. Only new weights get the new rate.
    """
    utility_discount: jax.Array
    tested: jax.Array
    dry: jax.Array
    replacement_cost: jax.Array
    filter_noise: jax.Array
    noise: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        step_size = jnp.minimum(hparams['step_size'], 1 / n_features)
        base = UtilityCompetition.init({**hparams, 'step_size': step_size}, n_features, key)
        # Start 1 / (n_features + dry) at the requested rate and keep the same ceiling.
        dry = 1 / step_size - n_features
        return cls(**vars(base), utility_discount=jnp.ones(n_features),
                   tested=jnp.zeros(n_features, dtype=bool), dry=dry,
                   replacement_cost=jnp.asarray(hparams['lambda']),
                   filter_noise=jnp.asarray(hparams['filter_noise']), noise=jnp.zeros(()))

    def step(self, x, y):
        error = y - jnp.sum(self.w[0] * x)
        w, rate, opt_state = autostep_step(self.meta_step_size, self.keep_step_sizes, self.w, self.opt_state, x,
                                           error)
        discount = self.utility_decay * self.utility_discount
        utility_rate = (1 - self.utility_decay) / (1 - discount)
        utility = (1 - utility_rate) * self.utility + utility_rate * jnp.abs(x) * jnp.abs(w[0])
        trend = (1 - rate) * self.trend + rate * (utility - self.utility)
        age = (1 - rate) * self.age + rate
        rank = jnp.argsort(jnp.argsort(utility))
        eligible = (age >= self.mature_age) & (trend <= 0)
        prune = eligible & (rank < jnp.floor(self.prune_fraction * x.size))

        promoted = eligible & ~self.tested & ~prune
        best = utility.max()
        strength = jnp.where(promoted, utility, 0.).max() / jnp.where(best > 0, best, 1.)
        initial_rate = 1 / (x.size + self.dry)
        noise = self.noise + initial_rate * (error**2 - self.noise)
        count = self.dry + self.replacement_cost * prune.sum()
        clear = best**2 > initial_rate * noise * jnp.log(x.size + count)
        dry = jnp.where(self.filter_noise & ~clear, count, count * (1 - strength**2))
        init_beta = jnp.log(1 / (x.size + dry))

        restart = lambda value: jnp.where(prune, 0., value)
        return tree_replace(self, w=restart(w), prune_mask=prune, dry=dry, noise=noise,
                            opt_state=reset_autostep(opt_state._replace(init_beta=init_beta), prune),
                            utility=restart(utility), trend=restart(trend), age=restart(age),
                            utility_discount=jnp.where(prune, 1., discount),
                            tested=(self.tested | eligible) & ~prune), error ** 2


AFC_DEFAULT_STEP_SIZE = 1 / 20
AFC_STEP_SIZES = [2.0 ** e for e in range(-10, -4)] + [AFC_DEFAULT_STEP_SIZE]
UTILITY_DECAYS = [0.9, 0.99, 0.999, 0.9999]

METHODS = [
    Method('LMS', LMS, defaults={'step_size': 2.0 ** -6},
           sweep={'step_size': [2.0 ** e for e in range(-12, -1, 2)]}),
    Method('CBP + AutoStep', CBP,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'keep_step_sizes': True, 'replace_rate': 1e-3,
                     'utility_decay': 0.999},
           sweep={'replace_rate': [1e-2, 1e-3, 1e-4], 'step_size': [2.0 ** e for e in range(-10, -2)],
                  'utility_decay': UTILITY_DECAYS}),
    Method('Improvement protection + AutoStep', UtilityCompetition,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'keep_step_sizes': True, 'prune_fraction': 0.5,
                     'mature_age': 0.5, 'utility_decay': 0.999},
           sweep={'mature_age': [0.25, 0.5, 0.75, 0.9], 'step_size': [2.0 ** e for e in range(-10, -2)],
                  'utility_decay': UTILITY_DECAYS}),
    Method('AutoStep + CI on |w| + |h|', AutostepCI,
           defaults={'step_size': 2.0 ** -6, 'meta_step_size': 0.02, 'keep_step_sizes': True, 'noise_horizon': 1000.0},
           sweep={'step_size': [2.0 ** e for e in range(-10, -2)]}),
    Method('AFC with gain (proposed)', AdaptiveUtilityCompetition,
           defaults={'step_size': AFC_DEFAULT_STEP_SIZE, 'meta_step_size': 0.02, 'keep_step_sizes': True,
                     'prune_fraction': 0.5, 'mature_age': 0.5, 'utility_decay': 0.999, 'credit_span': 50.0,
                     'response_span': 50.0},
           sweep={'credit_span': [10.0, 50.0, 250.0], 'step_size': AFC_STEP_SIZES, 'utility_decay': UTILITY_DECAYS}),
    Method('AFC with promotions (proposed)', PromotionUtilityCompetition,
           defaults={'step_size': AFC_DEFAULT_STEP_SIZE, 'meta_step_size': 0.02, 'keep_step_sizes': True,
                     'prune_fraction': 0.5, 'mature_age': 0.5, 'utility_decay': 0.999, 'lambda': 1.0,
                     'filter_noise': True},
           sweep={'lambda': [0.25, 1.0, 4.0, 16.0], 'filter_noise': [False, True], 'step_size': AFC_STEP_SIZES,
                  'utility_decay': UTILITY_DECAYS}),
]
