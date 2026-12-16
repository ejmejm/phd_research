"""Three nonstationary versions of the feature-sifting tasks.

Each target signal ``i`` gets its own time scale, doubling from one signal to the next, so a method
can handle the fast signals badly and the slow ones well. None should fail entirely, but keeping
every signal should be hard.

- :class:`FlippingCleanOrNoiseTask`: clean-or-noise, where the target weight of signal ``i`` flips
  sign every ``2 ** (first_flip_exponent + i)`` steps. A useful feature stays useful; only how the
  learner must use it changes.
- :class:`MaturingCleanOrNoiseTask`: clean-or-noise, where a drawn copy of signal ``i`` starts as
  pure noise and becomes the exact signal linearly over ``2 ** (first_maturation_exponent + i)``
  steps. A new feature may need time before it is useful.
- :class:`MaturingFlippingCorruptedTask`: the corrupted-signal task with both of the above. The
  signal part of each candidate matures, and the target weights flip.
"""

from typing import Optional, Tuple

import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float, Int

from ..utils import tree_replace
from .clean_or_noise_sifting import CleanOrNoiseSiftingTask
from .feature_sifting import FeatureSiftingTask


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


class FlippingCleanOrNoiseTask(CleanOrNoiseSiftingTask):
    """Clean-or-noise sifting where the weight of signal i flips sign every flip_periods[i] steps."""

    flip_periods: Int[Array, 'n_target_features']

    def __init__(
        self,
        n_target_features: int = 10,
        n_learner_features: int = 10,
        clean_prob: float = 0.01,
        with_replacement: bool = False,
        target_noise_std: float = 1.0,
        first_flip_exponent: int = 6,
        key: Optional[random.PRNGKey] = None,
    ):
        super().__init__(
            n_target_features, n_learner_features, clean_prob, with_replacement,
            target_noise_std, key=key,
        )
        self.flip_periods = doubling_periods(first_flip_exponent, n_target_features)

    def step(
        self, prune_mask: Bool[Array, 'n_learner_features'],
    ) -> Tuple['FlippingCleanOrNoiseTask', Tuple[Float[Array, 'n_learner_features'], Float[Array, '']]]:
        new_rng, draw_key, x_key, target_noise_key, distractor_key = random.split(self.rng, 5)

        weights = flip_signs(self.weights, self.step_idx, self.flip_periods)
        target_idxs, is_clean = self._redraw(draw_key, prune_mask, self.target_idxs, self.is_clean)

        new_state = tree_replace(
            self, weights=weights, target_idxs=target_idxs, is_clean=is_clean,
            step_idx=self.step_idx + 1, rng=new_rng,
        )

        low, high = self.input_bounds
        target_features = random.uniform(x_key, (self.n_target_features,), minval=low, maxval=high)
        target_output = jnp.sum(target_features * weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        distractors = random.uniform(distractor_key, (self.n_learner_features,), minval=low, maxval=high)
        learner_features = jnp.where(is_clean, target_features[target_idxs], distractors)

        return new_state, (learner_features, target_output)


class MaturingCleanOrNoiseTask(CleanOrNoiseSiftingTask):
    """Clean-or-noise sifting where a copy of signal i matures from noise over maturation_periods[i] steps."""

    maturation_periods: Int[Array, 'n_target_features']
    draw_step: Int[Array, 'n_learner_features']  # Step on which each slot's feature was drawn

    def __init__(
        self,
        n_target_features: int = 10,
        n_learner_features: int = 10,
        clean_prob: float = 0.01,
        with_replacement: bool = False,
        target_noise_std: float = 1.0,
        first_maturation_exponent: int = 4,
        key: Optional[random.PRNGKey] = None,
    ):
        super().__init__(
            n_target_features, n_learner_features, clean_prob, with_replacement,
            target_noise_std, key=key,
        )
        self.maturation_periods = doubling_periods(first_maturation_exponent, n_target_features)
        self.draw_step = jnp.zeros(n_learner_features, dtype=jnp.int32)

    def step(
        self, prune_mask: Bool[Array, 'n_learner_features'],
    ) -> Tuple['MaturingCleanOrNoiseTask', Tuple[Float[Array, 'n_learner_features'], Float[Array, '']]]:
        new_rng, draw_key, x_key, target_noise_key, distractor_key = random.split(self.rng, 5)

        target_idxs, is_clean = self._redraw(draw_key, prune_mask, self.target_idxs, self.is_clean)
        draw_step = jnp.where(prune_mask, self.step_idx, self.draw_step)

        new_state = tree_replace(
            self, target_idxs=target_idxs, is_clean=is_clean, draw_step=draw_step,
            step_idx=self.step_idx + 1, rng=new_rng,
        )

        low, high = self.input_bounds
        target_features = random.uniform(x_key, (self.n_target_features,), minval=low, maxval=high)
        target_output = jnp.sum(target_features * self.weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        # A clean slot mixes its signal with its own uniform draw: (1 - c) x_i + c U(-1, 1),
        # with c falling linearly from 1 to 0 as the slot ages.
        distractors = random.uniform(distractor_key, (self.n_learner_features,), minval=low, maxval=high)
        signals = mature(
            target_features[target_idxs], distractors,
            self.step_idx - draw_step, self.maturation_periods[target_idxs],
        )
        learner_features = jnp.where(is_clean, signals, distractors)

        return new_state, (learner_features, target_output)


class MaturingFlippingCorruptedTask(FeatureSiftingTask):
    """Corrupted-signal sifting with flipping target weights and maturing signals.

    A candidate is (1 - c) s + c u, with u ~ U(-1, 1). Its signal part s starts as u and becomes
    x_i linearly over maturation_periods[i] steps, so the candidate's noise coefficient falls from 1
    to c. The weight of signal i flips sign every flip_periods[i] steps.
    """

    flip_periods: Int[Array, 'n_target_features']
    maturation_periods: Int[Array, 'n_target_features']
    draw_step: Int[Array, 'n_learner_features']  # Step on which each slot's feature was drawn

    def __init__(
        self,
        n_target_features: int = 10,
        n_learner_features: int = 20,
        target_noise_std: float = 1.0,
        first_flip_exponent: int = 6,
        first_maturation_exponent: int = 4,
        key: Optional[random.PRNGKey] = None,
    ):
        super().__init__(n_target_features, n_learner_features, target_noise_std, key=key)
        self.step_idx = jnp.array(0, dtype=jnp.int32)
        self.flip_periods = doubling_periods(first_flip_exponent, n_target_features)
        self.maturation_periods = doubling_periods(first_maturation_exponent, n_target_features)
        self.draw_step = jnp.zeros(n_learner_features, dtype=jnp.int32)

    def step(
        self, prune_mask: Bool[Array, 'n_learner_features'],
    ) -> Tuple['MaturingFlippingCorruptedTask', Tuple[Float[Array, 'n_learner_features'], Float[Array, '']]]:
        new_rng, feature_key, x_key, target_noise_key, feature_noise_key = random.split(self.rng, 5)

        weights = flip_signs(self.weights, self.step_idx, self.flip_periods)

        new_idxs, new_noise_coefficients = self._generate_new_features(feature_key, self.n_learner_features)
        feature_idxs = jnp.where(prune_mask, new_idxs, self.learner_feature_idxs)
        noise_coefficients = jnp.where(prune_mask, new_noise_coefficients, self.noise_coefficients)
        draw_step = jnp.where(prune_mask, self.step_idx, self.draw_step)

        new_state = tree_replace(
            self, weights=weights, learner_feature_idxs=feature_idxs,
            noise_coefficients=noise_coefficients, draw_step=draw_step,
            step_idx=self.step_idx + 1, rng=new_rng,
        )

        target_features = random.uniform(x_key, (self.n_target_features,), minval=-1, maxval=1)
        target_output = jnp.sum(target_features * weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        noise = random.uniform(feature_noise_key, (self.n_learner_features,), minval=-1, maxval=1)
        signals = mature(
            target_features[feature_idxs], noise,
            self.step_idx - draw_step, self.maturation_periods[feature_idxs],
        )
        learner_features = (1 - noise_coefficients) * signals + noise_coefficients * noise

        return new_state, (learner_features, target_output)
