"""Corrupted-signal sifting with flipping target weights and maturing signals.

Combines the corrupted-signal candidates with the flips of `flipping_clean_or_noise` and the
maturation of `maturing_clean_or_noise`.
"""

from typing import Optional, Tuple

import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float, Int

from ...utils import tree_replace
from .corrupted_signal import FeatureSiftingTask
from .schedules import doubling_periods, flip_signs, mature


class MaturingFlippingCorruptedTask(FeatureSiftingTask):
    """Corrupted-signal sifting with flipping target weights and maturing signals.

    A candidate is (1 - c) s + c u, with u ~ N(0, 1). Its signal part s starts as u and becomes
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

        target_features = random.normal(x_key, (self.n_target_features,))
        target_output = jnp.sum(target_features * weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        noise = random.normal(feature_noise_key, (self.n_learner_features,))
        signals = mature(
            target_features[feature_idxs], noise,
            self.step_idx - draw_step, self.maturation_periods[feature_idxs],
        )
        learner_features = (1 - noise_coefficients) * signals + noise_coefficients * noise

        return new_state, (learner_features, target_output)
