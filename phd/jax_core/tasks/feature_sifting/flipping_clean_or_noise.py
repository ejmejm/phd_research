"""Clean-or-noise sifting where the target weight of signal i flips sign every 2^(6 + i) steps.

A useful feature stays useful through a flip; only how the learner must use it changes.
Each signal flips at its own rate, so methods differ in how many signals they keep.
"""

from typing import Optional, Tuple

import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float, Int

from ...utils import tree_replace
from .clean_or_noise import CleanOrNoiseSiftingTask
from .schedules import doubling_periods, flip_signs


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

        target_features = random.normal(x_key, (self.n_target_features,))
        target_output = jnp.sum(target_features * weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        distractors = random.normal(distractor_key, (self.n_learner_features,))
        learner_features = jnp.where(is_clean, target_features[target_idxs], distractors)

        return new_state, (learner_features, target_output)
