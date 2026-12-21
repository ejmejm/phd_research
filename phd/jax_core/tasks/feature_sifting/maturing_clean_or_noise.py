"""Clean-or-noise sifting where a copy of signal i matures from pure noise over 2^(4 + i) steps.

A new feature may need time before it is useful, as when a network generates its own features.
"""

from typing import Optional, Tuple

import equinox as eqx
import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float, Int

from ...utils import tree_replace
from .clean_or_noise import CleanOrNoiseSiftingTask
from .schedules import doubling_periods, mature


class MaturingCleanOrNoiseTask(CleanOrNoiseSiftingTask):
    """Clean-or-noise sifting where a copy of signal i matures from noise over maturation_periods[i] steps.

    With soft_step the maturity follows a smootherstep in place of a line, so it rises very slowly at first.
    """

    soft_step: bool = eqx.field(static=True)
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
        soft_step: bool = False,
        key: Optional[random.PRNGKey] = None,
    ):
        super().__init__(
            n_target_features, n_learner_features, clean_prob, with_replacement,
            target_noise_std, key=key,
        )
        self.soft_step = soft_step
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

        target_features = random.normal(x_key, (self.n_target_features,))
        target_output = jnp.sum(target_features * self.weights)
        target_output += random.normal(target_noise_key, ()) * self.target_noise_std

        # A clean slot mixes its signal with its own normal draw: (1 - c) x_i + c N(0, 1),
        # with c falling from 1 to 0 as the slot ages.
        distractors = random.normal(distractor_key, (self.n_learner_features,))
        signals = mature(
            target_features[target_idxs], distractors,
            self.step_idx - draw_step, self.maturation_periods[target_idxs], self.soft_step,
        )
        learner_features = jnp.where(is_clean, signals, distractors)

        return new_state, (learner_features, target_output)
