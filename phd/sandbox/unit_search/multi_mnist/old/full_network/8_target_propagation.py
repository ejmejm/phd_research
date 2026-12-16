"""Multi-MNIST with a sparse network of LTUs that searches for its connections online, in both layers. As
7_covariance_utility.py, but the hidden units learn by target propagation, and need no backward pass.

The network of 1_main.py. Each hidden and output unit has a row of slots, and each slot holds one weight:
    search slots   fan_in of them. Each reads one feature. A candidate or established, and can be pruned and refilled.
    shadow slots   output units only: one for each of the unit's own hidden units. A candidate until promoted, but
                   never pruned.
    bias slot      always last. Always established, never checked or pruned.
Siblings are the search and shadow slots of a unit. At most (1 - prune_fraction) of a unit's siblings are established,
so the rest are always candidates. A unit is full when it has that many. A hidden unit is established once its shadow
weight is. Then output units can read it.

Each step:
    1. Standardize the inputs with bias-corrected EMAs.
    2. Forward: LTUs, standardized LTUs, logits.
    3. The error e of each unit, the gradient of its loss to its weighted sum z:
           output unit   e = p - y, of the cross-entropy loss L, with p its softmax probability and y its label
           hidden unit   e = |dL| (sigmoid(z) - t), of a BCE loss with target t, scaled by |dL|. t is the value, 0 or 1,
                         with the lower L, with the other hidden units as they are. |dL| is the difference of the two
                         losses. A shadow weight counts as its sign (+1 at 0) in L, so that a hidden unit has a target
                         before its shadow weight is established.
    4. Autostep updates every established weight and its step size, with gradient e x. A candidate's weight stays at 0.
    5. Each established weight updates its utility u, the rate r of its utility, the trend d of its utility, and its
       age a, as in 6_utility_horizon.py. x is the feature that the weight reads, alpha its step size:
           u <- (1 - r) u + r |x| (|w| + |h|)
           r <- max(r / (1 + ln(2) r), MIN_UTILITY_RATE)
           d <- (1 - alpha) d + alpha (u - u_previous)
           a <- (1 - alpha) a + alpha
       It is protected while a < mature_age or d > 0.
    6. Each slot updates the covariance of its feature x with e_-w, the error of its unit with z - w x in place of z,
       where w is the slot's weight. The loss and the target stay as they are. A candidate has w = 0, so e_-w = e.
       The bounds of |covariance| are |covariance| -+ z * the standard error (the lower bound can be below 0).
       Every CHECK_EVERY steps since its refill, a candidate's margin is its lower bound minus a bar:
           unit not full   the bound of the null band, z * null_se
           unit full       the upper bound of the established search weight with the lowest utility and no protection.
                           A candidate waits for its next check when there is none.
       Then:
           margin > 0, and room in the unit   -> established. In a full unit, the bar's weight is pruned to make room,
                                                 one per unit and step, for the candidate with the highest margin.
           first check, margin > last margin,
           or margin > 0 without room          -> stays a candidate, and the margin becomes the last margin
           else                                -> pruned. A shadow slot stays a candidate.
       A pruned slot reads a new random eligible feature, as a candidate.

e_-w makes the covariance of an established weight comparable with a candidate's. Autostep drives the covariance of
an established feature with e toward 0, whatever its value. Its covariance with e_-w is what a candidate in its place
would measure.
"""
import argparse
import dataclasses
import math
import os
from typing import Tuple

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
import numpy as np
from tqdm import tqdm
import wandb

from phd.sandbox.sharables.network_autostep.network_autostep import (
    STAT_RATE, VAR_FLOOR, Standardize, autostep_update, ltu)
from phd.structure_search.data import load_dataset

jax.config.update('jax_platforms', 'cuda')


WANDB_PROJECT = 'unit-search-multi-mnist'
UNROLL_STEPS = 4
N_CLASSES = 10
INIT_STEP_SIZE = 1e-4    # Autostep step size of every weight at the start, and of every newly established weight
BETA = 1 - 1e-3          # discount of the covariance statistics
CHECK_EVERY = math.ceil(round(1 / (1 - BETA), 6))   # steps between the checks of a candidate. round removes the
                                                    # float error, which would make ceil(10000.000000001) = 10001.
MIN_UTILITY_RATE = 1e-5  # the lowest rate of a utility ema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sparse LTU network with target propagation, covariance candidates and utility pruning')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_tasks', type=int, default=4)
    parser.add_argument('--n_hidden', type=int, default=40)    # a multiple of the number of outputs, n_tasks * 10
    parser.add_argument('--fan_in', type=int, default=50)     # search slots of each hidden and output unit
    parser.add_argument('--prune_fraction', type=float, default=0.2)  # the share of siblings that stay candidates
    parser.add_argument('--mature_age', type=float, default=0.5)      # the age at which a weight can lose protection
    parser.add_argument('--z', type=float, default=1.5)               # the half-width of the bands, in standard errors
    parser.add_argument('--permute_period', type=int, default=0)  # steps between label permutations, each of
                                                                   # one random task; 0 for none
    parser.add_argument('--num_steps', type=int, default=1_000_000)
    parser.add_argument('--log_interval', type=int, default=1_000)
    return parser.parse_args()


def ema(average: Float[Array, '*shape'], value: Float[Array, '*shape']) -> Float[Array, '*shape']:
    """Exponential moving average with rate STAT_RATE. It starts at 0, so read it with bias_corrected."""
    return average + STAT_RATE * (value - average)


def bias_corrected(average: Float[Array, '*shape'], step: Int[Array, '']) -> Float[Array, '*shape']:
    """An ema without its bias toward the start at 0.

    Args:
        average: the ema, after `step` updates from 0.
        step: the number of updates.
    """
    return average / (1 - (1 - STAT_RATE) ** step)


class CovarianceStats(eqx.Module):
    """Discounted statistics of the covariance of x and e, one set for each slot. All start at 0."""
    m_x: Float[Array, 'units slots']         # discounted sums of x and of e
    m_e: Float[Array, 'units slots']
    w_mean: Float[Array, 'units slots']      # the sum of the weights of m_x and m_e
    m_g: Float[Array, 'units slots']         # discounted sums of g = (x - mean x) (e - mean e) and of g^2
    m_g2: Float[Array, 'units slots']
    w_cov: Float[Array, 'units slots']       # the sum of the weights of m_g and m_g2
    w_squared: Float[Array, 'units slots']   # the sum of their squared weights
    # For an independent distractor with mean 0 and variance 1:
    null_r: Float[Array, 'units slots']      # the variance of its running mean
    null_h: Float[Array, 'units slots']      # the covariance of its product accumulator with its running mean
    null_v: Float[Array, 'units slots']      # the variance of its product accumulator


def covariance_update(stats: CovarianceStats, x: Float[Array, 'units slots'], e: Float[Array, 'units slots']
                      ) -> Tuple[CovarianceStats, Float[Array, 'units slots'], Float[Array, 'units slots'],
                                 Float[Array, 'units slots'], Float[Array, 'units slots']]:
    """Adds one pair (x, e) to the statistics.

    Returns:
        stats: the new statistics.
        covariance: the discounted covariance of x and e. 0 before the second pair.
        candidate_se: the standard error of the covariance, from the observed products. Infinite until there are more
            than 1 effective pairs.
        null_se: the standard error of the covariance of an independent distractor with mean 0 and variance 1.
        n_eff: the effective number of pairs in the covariance.
    """
    s = stats
    new_w_mean = BETA * s.w_mean + (1 - BETA)
    a = (1 - BETA) / new_w_mean   # the normalized update rate of the running means
    b = 1 - a

    # Center with the means of the earlier pairs, so the first pair is not measured
    measured = s.w_mean > 0
    w_mean = jnp.where(measured, s.w_mean, 1.0)
    de = e - s.m_e / w_mean
    g = (x - s.m_x / w_mean) * de
    discount = lambda total, value: jnp.where(measured, BETA * total + (1 - BETA) * value, total)
    m_g, m_g2 = discount(s.m_g, g), discount(s.m_g2, g * g)
    w_cov = discount(s.w_cov, 1.0)
    w_squared = jnp.where(measured, BETA ** 2 * s.w_squared + (1 - BETA) ** 2, s.w_squared)

    # The null statistics, through the same running-mean centering as the candidate
    k = (1 - BETA) * de
    null_v = jnp.where(measured, jnp.maximum(BETA ** 2 * s.null_v + k ** 2 * (1 + s.null_r) - 2 * BETA * k * s.null_h,
                                             0.0), s.null_v)
    null_h = jnp.where(measured, BETA * b * s.null_h + k * (a - b * s.null_r), s.null_h)
    null_r = b ** 2 * s.null_r + a ** 2

    w_cov_safe = jnp.where(w_cov > 0, w_cov, 1.0)
    covariance = m_g / w_cov_safe
    n_eff = w_cov ** 2 / jnp.where(w_squared > 0, w_squared, jnp.inf)
    null_se = jnp.sqrt(null_v) / w_cov_safe
    product_variance = jnp.maximum(m_g2 / w_cov_safe - covariance ** 2, 0.0)
    candidate_se = jnp.where(n_eff > 1, jnp.sqrt(product_variance / jnp.maximum(n_eff - 1, 1e-12)), jnp.inf)

    stats = CovarianceStats(
        m_x=BETA * s.m_x + (1 - BETA) * x, m_e=BETA * s.m_e + (1 - BETA) * e, w_mean=new_w_mean,
        m_g=m_g, m_g2=m_g2, w_cov=w_cov, w_squared=w_squared, null_r=null_r, null_h=null_h, null_v=null_v)
    return stats, covariance, candidate_se, null_se, n_eff


def random_sources(key: PRNGKeyArray, eligible: Bool[Array, 'units features'], n: int) -> Int[Array, 'units n']:
    """Draws different random features for each unit.

    Args:
        eligible: the features each unit may draw.
        n: the number of features to draw for each unit. It must not be more than the eligible features of a unit.

    Returns:
        The indices of the drawn features.
    """
    scores = jnp.where(eligible, random.uniform(key, eligible.shape), -1.0)
    return jax.lax.top_k(scores, n)[1]


def refill(key: PRNGKeyArray, sources: Int[Array, 'units slots'], pruned: Bool[Array, 'units slots'],
           eligible: Bool[Array, 'features']) -> Int[Array, 'units slots']:
    """Gives each pruned slot a new random feature that its unit does not read yet.

    Args:
        sources: the feature that each slot reads.
        pruned: the slots to refill.
        eligible: the features a refilled slot may read.

    Returns:
        The sources with the pruned slots refilled.
    """
    rows = jnp.arange(len(sources))[:, None]
    read = jnp.zeros((len(sources), len(eligible)), bool).at[rows, sources].set(True)
    new_sources = random_sources(key, eligible & ~read, sources.shape[1])
    nth_pruned = jnp.maximum(jnp.cumsum(pruned, axis=1) - 1, 0)   # the k-th pruned slot takes the k-th new source
    return jnp.where(pruned, jnp.take_along_axis(new_sources, nth_pruned, axis=1), sources)


class MultiMNIST(eqx.Module):
    """Each sample concatenates one random MNIST training image per task. Each task's label is its image's digit,
    through the task's label map. Every change_interval steps, one task chosen at random gets a new random label
    map."""
    images: Float[Array, 'samples pixels']        # pixels in [0, 1]
    digits: Int[Array, 'samples']
    label_maps: Int[Array, 'tasks classes']       # the label of each digit in each task. Starts as the identity.
    n_tasks: int = eqx.field(static=True)
    change_interval: int = eqx.field(static=True)   # 0 for no changes

    def sample(self, key: PRNGKeyArray, step: Int[Array, '']
               ) -> Tuple['MultiMNIST', Float[Array, 'tasks*pixels'], Int[Array, 'tasks']]:
        """Returns the data with this step's label maps, the images concatenated in task order, and their
        labels."""
        image_key, task_key, permutation_key = random.split(key, 3)
        label_maps = self.label_maps
        if self.change_interval > 0:
            task = random.randint(task_key, (), 0, self.n_tasks)
            changes = (step % self.change_interval == 0) & (jnp.arange(self.n_tasks) == task)
            label_maps = jnp.where(changes[:, None], random.permutation(permutation_key, N_CLASSES), label_maps)

        index = random.randint(image_key, (self.n_tasks,), 0, len(self.digits))
        labels = label_maps[jnp.arange(self.n_tasks), self.digits[index]]
        return dataclasses.replace(self, label_maps=label_maps), self.images[index].reshape(-1), labels


class Layer(eqx.Module):
    """Units with a row of slots each: fan_in search slots, then the shadow slots, then the bias slot. Slot j of
    unit i holds a weight on feature sources[i, j] of the layer's features."""
    sources: Int[Array, 'units slots']
    weights: Float[Array, 'units slots']
    established: Bool[Array, 'units slots']   # False for a candidate
    alpha: Float[Array, 'units slots']        # Autostep step sizes. A candidate's stays at INIT_STEP_SIZE.
    h: Float[Array, 'units slots']            # Autostep traces: the recent changes of each weight, opposite sign
    v: Float[Array, 'units slots']            # Autostep normalizers
    stats: CovarianceStats                    # of each slot's input with its unit's error without the slot's weight
    check_age: Int[Array, 'units slots']      # steps since the slot's refill
    previous_margin: Float[Array, 'units slots']   # the margin at the candidate's last check. NaN before the first.
    # Of the established weights only. A candidate keeps the start values.
    utility: Float[Array, 'units slots']      # ema of |x| (|w| + |h|). Starts at 0.
    utility_rate: Float[Array, 'units slots']  # r: the rate of the utility ema. Starts at 1.
    trend: Float[Array, 'units slots']        # d: ema of the change in utility, at rate alpha. Starts at 0.
    age: Float[Array, 'units slots']          # 0 to 1. Starts at 0.
    fan_in: int = eqx.field(static=True)
    prune_fraction: float = eqx.field(static=True)
    mature_age: float = eqx.field(static=True)
    z: float = eqx.field(static=True)           # the half-width of the bands, in standard errors

    def search_slots(self) -> Bool[Array, 'slots']:
        """Mask of the search slots."""
        return jnp.arange(self.weights.shape[1]) < self.fan_in

    def shadow_slots(self) -> Bool[Array, 'slots']:
        """Mask of the shadow slots: all slots between the search slots and the bias."""
        column = jnp.arange(self.weights.shape[1])
        return (column >= self.fan_in) & (column < len(column) - 1)

    def __call__(self, features: Float[Array, 'features']
                 ) -> Tuple[Float[Array, 'units'], Float[Array, 'units slots']]:
        """The weighted sum of each unit.

        Args:
            features: the values that the slots can read. The last one is 1, for the bias.

        Returns:
            z: the weighted sum of each unit.
            slot_inputs: the feature value that each slot reads.
        """
        slot_inputs = features[self.sources]
        return (self.weights * slot_inputs).sum(1), slot_inputs

    def target_weights(self) -> Float[Array, 'units slots']:
        """The weights in the losses of the hidden units' targets: the sign for a shadow weight (+1 at 0)."""
        return jnp.where(self.shadow_slots(), jnp.where(self.weights < 0, -1.0, 1.0), self.weights)

    def learn(self, grads: Float[Array, 'units slots'], slot_inputs: Float[Array, 'units slots']) -> 'Layer':
        """Updates the established weights and their Autostep state. Each unit is a linear learner on its slot
        inputs. A candidate enters Autostep with step size 0, so its weight, h and v stay at 0, and it does not count
        in the limit on the unit's step sizes.

        Args:
            grads: the gradient of each weight, e x.
            slot_inputs: the feature value that each slot read, from __call__.
        """
        update, alpha, h, v = autostep_update(grads, slot_inputs, jnp.where(self.established, self.alpha, 0.0),
                                              self.h, self.v)
        return dataclasses.replace(self, weights=self.weights + update,
                                   alpha=jnp.where(self.established, alpha, self.alpha), h=h, v=v)

    def search(self, errors_without: Float[Array, 'units slots'], slot_inputs: Float[Array, 'units slots'],
               eligible: Bool[Array, 'features'], key: PRNGKeyArray, prune: bool
               ) -> Tuple['Layer', Bool[Array, 'units slots'], Bool[Array, 'units slots']]:
        """Updates the utilities and the covariance statistics, checks the candidates whose check age is a multiple
        of CHECK_EVERY, and refills the pruned slots.

        Args:
            errors_without: e_-w of each slot: the error of its unit without the slot's weight.
            slot_inputs: the feature value that each slot read, from __call__.
            eligible: the features a refilled slot may read.
            key: for the draw of new features.
            prune: False to check no candidate.

        Returns:
            layer: the layer after the search.
            promoted: the candidates that became established.
            evicted: the established weights that were pruned to make room.
        """
        n_units, n_slots = self.weights.shape
        rows, columns = jnp.arange(n_units)[:, None], jnp.arange(n_slots)
        siblings = columns < n_slots - 1

        # The utility, trend and age of the established weights
        update = lambda new, old: jnp.where(self.established, new, old)
        utility = update((1 - self.utility_rate) * self.utility
                         + self.utility_rate * jnp.abs(slot_inputs) * (jnp.abs(self.weights) + jnp.abs(self.h)),
                         self.utility)
        utility_rate = update(jnp.maximum(self.utility_rate / (1 + np.log(2) * self.utility_rate), MIN_UTILITY_RATE),
                              self.utility_rate)
        trend = update((1 - self.alpha) * self.trend + self.alpha * (utility - self.utility), self.trend)
        age = update((1 - self.alpha) * self.age + self.alpha, self.age)
        protected = (age < self.mature_age) | (trend > 0)

        # The covariance of each slot's feature with its unit's error without the slot's weight, and its bounds
        stats, covariance, candidate_se, null_se, n_eff = covariance_update(self.stats, slot_inputs, errors_without)
        lower = jnp.abs(covariance) - self.z * candidate_se
        upper = jnp.abs(covariance) + self.z * candidate_se
        check_age = self.check_age + 1

        # The bar: the null band until the unit is full, then the established search weight with the lowest utility
        # and no protection
        max_established = int((1 - self.prune_fraction) * (n_slots - 1))
        n_established = (self.established & siblings).sum(1)
        full = n_established >= max_established
        pool = self.established & self.search_slots() & ~protected
        target = jnp.argmin(jnp.where(pool, utility, jnp.inf), axis=1)
        has_target = pool.any(1)
        margin = jnp.where(full[:, None], lower - upper[jnp.arange(n_units), target][:, None], lower - self.z * null_se)

        # The check. In a full unit, the passed candidate with the highest margin replaces the target.
        checked = ((check_age % CHECK_EVERY == 0) & ~self.established & siblings & (n_eff > 1)
                   & (~full | has_target)[:, None] & prune)
        passed = checked & (margin > 0)
        rank = jnp.argsort(jnp.argsort(jnp.where(passed, -margin, jnp.inf), axis=1), axis=1)
        room = jnp.where(full, 1, max_established - n_established)
        promoted = passed & (rank < room[:, None])
        evicted = (columns == target[:, None]) & (full & promoted.any(1))[:, None]
        improved = jnp.isnan(self.previous_margin) | (margin > self.previous_margin)
        kept = checked & ~promoted & (improved | passed)
        pruned = (checked & ~promoted & ~kept & self.search_slots()) | evicted

        # A pruned slot reads a new feature and starts over as a candidate. A promoted candidate keeps its statistics,
        # since its weight is 0. A shadow slot that does not improve keeps its last margin.
        restart = lambda start, value: jnp.where(pruned, start, value)
        layer = dataclasses.replace(
            self, sources=refill(key, self.sources, pruned, eligible),
            weights=restart(0.0, self.weights), established=(self.established | promoted) & ~pruned,
            alpha=restart(INIT_STEP_SIZE, self.alpha), h=restart(0.0, self.h), v=restart(0.0, self.v),
            stats=jax.tree.map(lambda value: restart(0.0, value), stats), check_age=restart(0, check_age),
            previous_margin=restart(jnp.nan, jnp.where(kept, margin, self.previous_margin)),
            utility=restart(0.0, utility), utility_rate=restart(1.0, utility_rate), trend=restart(0.0, trend),
            age=restart(0.0, age))
        return layer, promoted, evicted


def new_layer(sources: Int[Array, 'units slots'], fan_in: int, prune_fraction: float, mature_age: float,
              z: float) -> Layer:
    """A layer with every weight at 0 and step size INIT_STEP_SIZE. Every weight is a candidate, except the bias,
    which is established so it is never checked.

    Args:
        sources: the feature that each slot reads. The last slot must read the constant 1.
        fan_in: the number of search slots of each unit.
    """
    zeros = jnp.zeros(sources.shape)
    return Layer(sources=sources, weights=zeros,
                 established=jnp.broadcast_to(jnp.arange(sources.shape[1]) == sources.shape[1] - 1, sources.shape),
                 alpha=jnp.full(sources.shape, INIT_STEP_SIZE), h=zeros, v=zeros,
                 stats=CovarianceStats(*[zeros] * 10), check_age=jnp.zeros(sources.shape, int),
                 previous_margin=jnp.full(sources.shape, jnp.nan), utility=zeros, utility_rate=jnp.ones(sources.shape),
                 trend=zeros, age=zeros, fan_in=fan_in, prune_fraction=prune_fraction, mature_age=mature_age,
                 z=z)


class Network(eqx.Module):
    """Standardized inputs -> LTUs -> standardized LTUs -> logits. Output unit o has the shadow weights of hidden
    units o * k to o * k + k - 1, where k = n_hidden / n_outputs."""
    hidden: Layer           # reads the features [inputs, 1]
    output: Layer           # reads the features [inputs, standardized hidden units, 1]
    norm: Standardize       # standardizes the hidden units
    input_mean: Float[Array, 'inputs']   # ema of each input and of its squared deviation
    input_var: Float[Array, 'inputs']

    def __call__(self, x: Float[Array, 'inputs']) -> Tuple[
            Float[Array, 'outputs'],
            Tuple[Float[Array, 'hidden hidden_slots'], Float[Array, 'hidden'], Float[Array, 'outputs output_slots']]]:
        """The forward pass.

        Args:
            x: the standardized inputs.

        Returns:
            logits: the logits of every task, in task order.
            info: the hidden slot inputs, the hidden units' weighted sums z, and the output slot inputs.
        """
        z, hidden_slot_inputs = self.hidden(jnp.append(x, 1.0))
        logits, output_slot_inputs = self.output(jnp.concatenate([x, self.norm(ltu(z)), jnp.ones(1)]))
        return logits, (hidden_slot_inputs, z, output_slot_inputs)

    def hidden_targets(self, z: Float[Array, 'hidden'], logits: Float[Array, 'outputs'], labels: Int[Array, 'tasks']
                       ) -> Tuple[Float[Array, 'hidden'], Float[Array, 'hidden']]:
        """The target t of each hidden unit, and its scale |dL|.

        t is the value, 0 or 1, with the lower cross-entropy loss L of the output units, with the other hidden units
        as they are. |dL| is the difference of the two losses. A shadow weight counts as its sign (+1 at 0).
        """
        n_inputs, n_hidden, n_tasks = len(self.input_mean), len(self.hidden.sources), len(labels)
        activations = ltu(z)
        mean = self.norm.mean + STAT_RATE * (activations - self.norm.mean)   # as in the forward pass of Standardize
        std = jnp.sqrt(jnp.maximum(mean * (1 - mean), VAR_FLOOR))

        # reach[o, k]: the sum of the weights of output unit o on hidden unit k
        sources = self.output.sources - n_inputs
        reads_hidden = (sources >= 0) & (sources < n_hidden)
        rows = jnp.arange(len(sources))[:, None]
        reach = jnp.zeros((len(sources), n_hidden)).at[rows, jnp.where(reads_hidden, sources, 0)].add(
            jnp.where(reads_hidden, self.output.target_weights(), 0.0))

        def loss(value: float) -> Float[Array, 'hidden']:
            """L with each hidden unit at value, one at a time."""
            changed = logits + ((value - activations) / std)[:, None] * reach.T        # (hidden, outputs)
            log_probs = jax.nn.log_softmax(changed.reshape(n_hidden, n_tasks, N_CLASSES))
            return -log_probs[:, jnp.arange(n_tasks), labels].sum(1)

        loss_0, loss_1 = loss(0.0), loss(1.0)
        return (loss_1 < loss_0).astype(jnp.float32), jnp.abs(loss_1 - loss_0)

    def established_hidden(self) -> Bool[Array, 'hidden']:
        """Whether each hidden unit is established. A hidden unit is established once its shadow weight is."""
        return self.output.established[:, self.output.fan_in:-1].reshape(-1)

    def eligible_features(self) -> Tuple[Bool[Array, 'inputs+1'], Bool[Array, 'inputs+hidden+1']]:
        """The features that a refilled slot may read. Never the bias.

        Returns:
            hidden_eligible: any input.
            output_eligible: any input or established hidden unit.
        """
        any_input = jnp.ones(len(self.input_mean), bool)
        no_bias = jnp.zeros(1, bool)
        return (jnp.concatenate([any_input, no_bias]),
                jnp.concatenate([any_input, self.established_hidden(), no_bias]))

    def relevant_slots(self, n_tasks: int) -> Tuple[Bool[Array, 'hidden hidden_slots'],
                                                    Bool[Array, 'outputs output_slots']]:
        """Whether each slot of the hidden and the output layer reads a feature of its unit's task: an input of the
        task, or a hidden unit of the task. Only right for the search and shadow slots."""
        n_inputs, n_hidden = len(self.input_mean), len(self.hidden.sources)
        feature_task = lambda sources: jnp.where(sources < n_inputs, sources // (n_inputs // n_tasks),
                                                 (sources - n_inputs) // (n_hidden // n_tasks))
        unit_task = lambda layer: jnp.arange(len(layer.sources)) // (len(layer.sources) // n_tasks)
        return tuple(feature_task(layer.sources) == unit_task(layer)[:, None] for layer in [self.hidden, self.output])

    def path_purity(self, n_tasks: int, weighted: bool = False) -> Float[Array, '']:
        """The path purity of the paper, over the established connections only. With weighted, over all connections,
        and each path counts with the product of the |w| on it.

        A path goes from an input to an output unit: a direct connection, or a connection to a hidden unit and one
        from that hidden unit to the output unit. Each output unit's purity is the share of its paths that start in
        its own task. This returns the mean over the output units with any path: 1 when no path crosses tasks, and
        1 / n_tasks when the paths mix the tasks evenly.
        """
        n_inputs, n_hidden = len(self.input_mean), len(self.hidden.sources)

        def connections(layer: Layer, n_features: int) -> Float[Array, 'units features']:
            """The connections from each feature to each unit, bias excluded: the number of established ones, or with
            weighted, the sum of |w|."""
            values = jnp.abs(layer.weights) if weighted else layer.established
            rows = jnp.arange(len(layer.sources))[:, None]
            return jnp.zeros((len(layer.sources), n_features)).at[rows, layer.sources[:, :-1]].add(values[:, :-1])

        hidden_connections = connections(self.hidden, n_inputs)
        output_connections = connections(self.output, n_inputs + n_hidden)
        paths = (output_connections[:, :n_inputs]
                 + output_connections[:, n_inputs:] @ hidden_connections)                     # (outputs, inputs)

        paths_by_task = paths.reshape(len(paths), n_tasks, -1).sum(2)                        # (outputs, tasks)
        own_task = jnp.arange(len(paths)) // (len(paths) // n_tasks)
        total = paths_by_task.sum(1)
        purity = paths_by_task[jnp.arange(len(paths)), own_task] / jnp.where(total > 0, total, 1)
        return purity.sum() / jnp.maximum((total > 0).sum(), 1)


def new_network(n_inputs: int, n_outputs: int, n_hidden: int, fan_in: int, prune_fraction: float, mature_age: float,
                oracle: bool, key: PRNGKeyArray, z: float = 1.5) -> Network:
    """The network at the start of training, with every hidden unit and every weight except the biases a candidate.
    All weights are 0.

    Args:
        n_hidden: the number of hidden units. Each output unit gets n_hidden / n_outputs of them.
        fan_in: the number of search slots of each hidden and output unit.
        prune_fraction: the share of each unit's siblings that stay candidates.
        oracle: must be False. The oracle's connections are in 6_utility_horizon.py.
        z: the half-width of the bands, in standard errors.
    """
    assert not oracle, 'no oracle start here'
    hidden_key, output_key = random.split(key)

    # Hidden units read fan_in random inputs, and a bias
    hidden_sources = jnp.concatenate([
        random_sources(hidden_key, jnp.ones((n_hidden, n_inputs), bool), fan_in),
        jnp.full((n_hidden, 1), n_inputs)], axis=1)
    hidden = new_layer(hidden_sources, fan_in, prune_fraction, mature_age, z)

    # Output units read fan_in random inputs (no hidden unit is established yet), their own hidden units through
    # shadow weights, and a bias
    output_sources = jnp.concatenate([
        random_sources(output_key, jnp.ones((n_outputs, n_inputs), bool), fan_in),
        n_inputs + jnp.arange(n_hidden).reshape(n_outputs, -1),
        jnp.full((n_outputs, 1), n_inputs + n_hidden)], axis=1)
    output = new_layer(output_sources, fan_in, prune_fraction, mature_age, z)

    return Network(hidden=hidden, output=output, norm=Standardize(n_hidden),
                   input_mean=jnp.zeros(n_inputs), input_var=jnp.zeros(n_inputs))


class TrainState(eqx.Module):
    # Static
    log_interval: int = eqx.field(static=True)
    prune: bool = eqx.field(static=True)   # False to check no candidate

    # Dynamic
    network: Network
    data: MultiMNIST
    rng: PRNGKeyArray
    step: Int[Array, '']


class StepMetrics(eqx.Module):
    """Metrics collected from a single training step."""
    loss: Float[Array, '']                # cross-entropy, averaged over the tasks
    accuracy: Float[Array, '']            # share of the tasks classified correctly
    established_hidden: Int[Array, '']    # number of established hidden units
    path_purity: Float[Array, '']         # over the established connections
    weighted_path_purity: Float[Array, '']   # over all connections, each path weighted by the product of its |w|
    promotions: Int[Array, '2']           # promoted search slots in both layers: on relevant features, on distractors
    evictions: Int[Array, '2']            # established search weights pruned to make room: the same split


def init_experiment(args: argparse.Namespace) -> TrainState:
    """Initialize the data, network, and training state."""
    assert args.n_hidden % (args.n_tasks * N_CLASSES) == 0, 'each output unit needs the same number of hidden units'
    seed = args.seed if args.seed is not None else np.random.randint(0, 1_000_000_000)
    key = random.PRNGKey(seed)

    images, digits, _, _ = load_dataset('mnist')
    data = MultiMNIST(images=jnp.asarray(images), digits=jnp.asarray(digits),
                      label_maps=jnp.tile(jnp.arange(N_CLASSES), (args.n_tasks, 1)), n_tasks=args.n_tasks,
                      change_interval=args.permute_period)

    key, network_key = random.split(key)
    network = new_network(n_inputs=args.n_tasks * images.shape[1], n_outputs=args.n_tasks * N_CLASSES,
                          n_hidden=args.n_hidden, fan_in=args.fan_in, prune_fraction=args.prune_fraction,
                          mature_age=args.mature_age, oracle=False, key=network_key, z=args.z)

    train_state = TrainState(log_interval=args.log_interval, prune=True, network=network, data=data, rng=key,
                             step=jnp.array(0))
    return jax.tree.map(lambda leaf: leaf.astype(leaf.dtype), train_state)   # no weak types, so jit compiles once


def train_step(train_state: TrainState, _) -> Tuple[TrainState, StepMetrics]:
    """Single training step for jax.lax.scan."""
    key, sample_key, hidden_key, output_key = random.split(train_state.rng, 4)
    step = train_state.step + 1   # samples seen, this one included
    network = train_state.network
    n_tasks = train_state.data.n_tasks

    # Sample, and standardize with emas that include this sample
    data, x, labels = train_state.data.sample(sample_key, step)
    input_mean = ema(network.input_mean, x)
    mean = bias_corrected(input_mean, step)
    input_var = ema(network.input_var, (x - mean) ** 2)
    x = (x - mean) / jnp.sqrt(jnp.maximum(bias_corrected(input_var, step), VAR_FLOOR))

    # Forward, and the errors: p - y for the output units, |dL| (sigmoid(z) - t) for the hidden units
    logits, (hidden_slot_inputs, z, output_slot_inputs) = network(x)
    log_probs = jax.nn.log_softmax(logits.reshape(n_tasks, N_CLASSES))
    loss = -log_probs[jnp.arange(n_tasks), labels].sum()
    labels_one_hot = (jnp.arange(N_CLASSES) == labels[:, None]).reshape(-1)
    output_errors = jnp.exp(log_probs).reshape(-1) - labels_one_hot
    targets, scales = network.hidden_targets(z, logits, labels)
    hidden_errors = scales * (jax.nn.sigmoid(z) - targets)

    # The errors without each slot's weight: z - w x in place of z. For an output unit, p is the sigmoid of z minus
    # the log-sum-exp of the other logits of its task.
    task_logits = logits.reshape(n_tasks, N_CLASSES)
    others = jnp.where(jnp.eye(N_CLASSES, dtype=bool), -jnp.inf, task_logits[:, None, :])
    other_logits = jax.nn.logsumexp(others, axis=2).reshape(-1)
    output_without = (jax.nn.sigmoid(logits[:, None] - network.output.weights * output_slot_inputs
                                     - other_logits[:, None]) - labels_one_hot[:, None])
    hidden_without = scales[:, None] * (jax.nn.sigmoid(z[:, None] - network.hidden.weights * hidden_slot_inputs)
                                        - targets[:, None])

    # Learn the weights
    hidden = network.hidden.learn(hidden_errors[:, None] * hidden_slot_inputs, hidden_slot_inputs)
    output = network.output.learn(output_errors[:, None] * output_slot_inputs, output_slot_inputs)
    norm = eqx.tree_at(lambda norm: norm.mean, network.norm,
                       network.norm.mean + STAT_RATE * (ltu(z) - network.norm.mean))

    # Search for connections
    hidden_eligible, output_eligible = network.eligible_features()
    hidden, hidden_promoted, hidden_evicted = hidden.search(
        hidden_without, hidden_slot_inputs, hidden_eligible, hidden_key, train_state.prune)
    output, output_promoted, output_evicted = output.search(
        output_without, output_slot_inputs, output_eligible, output_key, train_state.prune)

    # Count the promotions and evictions in search slots. A relevant feature is in the task of the slot's unit.
    promotions, evictions = jnp.zeros(2, int), jnp.zeros(2, int)
    for layer, promoted, evicted, relevant in zip(
            [network.hidden, network.output], [hidden_promoted, output_promoted], [hidden_evicted, output_evicted],
            network.relevant_slots(n_tasks)):
        split = lambda slots: jnp.stack([(slots & relevant).sum(), (slots & ~relevant).sum()])
        promotions = promotions + split(promoted & layer.search_slots())
        evictions = evictions + split(evicted)

    new_network = dataclasses.replace(network, hidden=hidden, output=output, norm=norm,
                                      input_mean=input_mean, input_var=input_var)
    new_state = TrainState(log_interval=train_state.log_interval, prune=train_state.prune, network=new_network,
                           data=data, rng=key, step=step)

    metrics = StepMetrics(
        loss=loss / n_tasks,
        accuracy=jnp.mean(log_probs.argmax(1) == labels),
        established_hidden=new_network.established_hidden().sum(),
        path_purity=new_network.path_purity(n_tasks),
        weighted_path_purity=new_network.path_purity(n_tasks, weighted=True),
        promotions=promotions,
        evictions=evictions,
    )
    return new_state, metrics


def log_metrics(metrics: StepMetrics, step: int) -> None:
    """Aggregate scan-batch metrics and log to wandb."""
    wandb.log({
            'loss': float(metrics.loss.mean()),
            'accuracy': float(metrics.accuracy.mean()),
            'established_hidden': float(metrics.established_hidden[-1]),
            'path_purity': float(metrics.path_purity[-1]),
            'weighted_path_purity': float(metrics.weighted_path_purity[-1]),
            'promotions/relevant': int(metrics.promotions[:, 0].sum()),
            'promotions/distractor': int(metrics.promotions[:, 1].sum()),
            'evictions/relevant': int(metrics.evictions[:, 0].sum()),
            'evictions/distractor': int(metrics.evictions[:, 1].sum()),
        },
        step=step,
    )


def train(train_state: TrainState, num_steps: int) -> TrainState:
    """Outer loop over jax.lax.scan inner loop."""
    log_interval = train_state.log_interval
    num_scans = num_steps // log_interval

    @jax.jit
    def scan_steps(state: TrainState) -> Tuple[TrainState, StepMetrics]:
        return jax.lax.scan(
            train_step,
            state,
            length=log_interval,
            unroll=UNROLL_STEPS,
        )

    pbar = tqdm(total=num_steps, desc='Training')

    for _ in range(num_scans):
        train_state, metrics = scan_steps(train_state)

        pbar.update(log_interval)
        pbar.set_postfix({'loss': f'{float(metrics.loss.mean()):.4f}',
                          'accuracy': f'{float(metrics.accuracy.mean()):.3f}'})
        log_metrics(metrics, step=int(train_state.step.item()))

    pbar.close()
    return train_state


def main():
    args = parse_args()
    wandb.init(project=WANDB_PROJECT, config=vars(args), tags=['target_propagation', 'full_network'])

    train_state = init_experiment(args)

    train_state = train(train_state, args.num_steps)

    wandb.finish()
    print('Training complete!')


if __name__ == '__main__':
    main()
