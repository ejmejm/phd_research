"""Multi-MNIST with a sparse network of LTUs that searches for its connections online, in both layers. A candidate
connection has no weight. It measures the covariance of its input with its unit's error, and is promoted when the band
of that covariance separates from the band of a distractor's covariance.

The network of 1_main.py. Each hidden and output unit has a row of slots, and each slot holds one weight:
    search slots   fan_in of them. Each reads one feature. A candidate until promoted, and can be pruned and refilled.
    shadow slots   output units only: one for each of the unit's own hidden units. A candidate until promoted, but
                   never pruned.
    bias slot      always last. Always established.
A hidden unit is established once its shadow weight is. Then output units can read it.

Each step:
    1. Standardize the inputs with bias-corrected EMAs.
    2. Forward: LTUs, standardized LTUs, logits. Backward: a shadow weight counts as its sign (+1 at 0).
    3. Autostep updates every established weight and its step size. A candidate's weight stays at 0.
    4. Each candidate updates, with discount BETA (see covariance_update):
           covariance     of its standardized feature x with its unit's error e = dL/dz
           candidate_se   the standard error of the covariance, from the observed products
           null_se        the standard error that the covariance would have for an independent distractor with
                          mean 0 and variance 1, centered by the same running means
       The candidate band is covariance +- Z * candidate_se, and the null band is +- Z * null_se. The margin is the
       gap between the bands: positive when they do not overlap. Every CHECK_EVERY steps since its refill:
           margin > 0                              -> established. Its weight starts at 0 and is never pruned.
           first check, or margin > last margin    -> stays a candidate, and the margin becomes the last margin
           else                                    -> pruned, and the slot reads a new random eligible feature.
                                                      A shadow slot stays a candidate.
"""
import argparse
import dataclasses
import math
import os
import time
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

jax.config.update('jax_platforms', 'cuda,cpu')   # cuda computes. The promotion log callback needs cpu.


WANDB_PROJECT = 'unit-search-multi-mnist'
UNROLL_STEPS = 4
N_CLASSES = 10
INIT_STEP_SIZE = 1e-4   # Autostep step size of every weight at the start, and of every newly established weight
BETA = 1 - 1e-3         # discount of the covariance statistics
Z = 1.5                   # the half-width of the candidate band and of the null band, in standard errors
CHECK_EVERY = math.ceil(round(1 / (1 - BETA), 6))   # steps between the checks of a candidate. round removes the
                                                    # float error, which would make ceil(10000.000000001) = 10001.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sparse LTU network with connection search on multi-MNIST')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_tasks', type=int, default=4)
    parser.add_argument('--n_hidden', type=int, default=40)    # a multiple of the number of outputs, n_tasks * 10
    parser.add_argument('--fan_in', type=int, default=50)     # search slots of each hidden and output unit
    parser.add_argument('--permute_period', type=int, default=0)  # steps between label permutations, each of
                                                                   # one random task; 0 for none
    parser.add_argument('--num_steps', type=int, default=1_000_000)
    parser.add_argument('--log_interval', type=int, default=1_000)
    parser.add_argument('--log_promotions', action=argparse.BooleanOptionalAction, default=True)  # the CSV of
                                                       # promotions. --no-log_promotions runs about 5 times faster.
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


def weigh(weights: Float[Array, '*shape'], inputs: Float[Array, '*shape'],
          backward_weights: Float[Array, '*shape']) -> Float[Array, '*shape']:
    """weights * inputs, with backward_weights in place of weights in the gradient to the inputs.

    Returns:
        weights * inputs. Its gradient to weights is inputs, and its gradient to inputs is backward_weights.
    """
    sg = jax.lax.stop_gradient
    return weights * sg(inputs) + sg(backward_weights) * inputs - sg(backward_weights * inputs)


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
    stats: CovarianceStats                    # of each slot's input with its unit's error
    age: Int[Array, 'units slots']            # steps since the slot's refill
    previous_margin: Float[Array, 'units slots']   # the margin at the candidate's last check. NaN before the first.
    fan_in: int = eqx.field(static=True)

    def search_slots(self) -> Bool[Array, 'slots']:
        """Mask of the search slots."""
        return jnp.arange(self.weights.shape[1]) < self.fan_in

    def shadow_slots(self) -> Bool[Array, 'slots']:
        """Mask of the shadow slots: all slots between the search slots and the bias."""
        column = jnp.arange(self.weights.shape[1])
        return (column >= self.fan_in) & (column < len(column) - 1)

    def __call__(self, features: Float[Array, 'features']
                 ) -> Tuple[Float[Array, 'units'], Float[Array, 'units slots']]:
        """The weighted sum of each unit. A shadow weight counts as its sign in the gradient to the features.

        Args:
            features: the values that the slots can read. The last one is 1, for the bias.

        Returns:
            z: the weighted sum of each unit.
            slot_inputs: the feature value that each slot reads.
        """
        slot_inputs = features[self.sources]
        backward_weights = jnp.where(self.shadow_slots(), jnp.where(self.weights < 0, -1.0, 1.0), self.weights)
        return weigh(self.weights, slot_inputs, backward_weights).sum(1), slot_inputs

    def learn(self, grads: Float[Array, 'units slots'], slot_inputs: Float[Array, 'units slots']) -> 'Layer':
        """Updates the established weights and their Autostep state. Each unit is a linear learner on its slot
        inputs. A candidate enters Autostep with step size 0, so its weight, h and v stay at 0, and it does not count
        in the limit on the unit's step sizes.

        Args:
            grads: dL/dw of each weight.
            slot_inputs: the feature value that each slot read, from __call__.
        """
        update, alpha, h, v = autostep_update(grads, slot_inputs, jnp.where(self.established, self.alpha, 0.0),
                                              self.h, self.v)
        return dataclasses.replace(self, weights=self.weights + update,
                                   alpha=jnp.where(self.established, alpha, self.alpha), h=h, v=v)

    def search(self, errors: Float[Array, 'units'], slot_inputs: Float[Array, 'units slots'],
               eligible: Bool[Array, 'features'], key: PRNGKeyArray
               ) -> Tuple['Layer', Bool[Array, 'units slots'], Bool[Array, 'units slots'],
                          Tuple[Float[Array, 'units slots'], ...]]:
        """Updates the covariance statistics, checks the candidates whose age is a multiple of CHECK_EVERY, and
        refills the pruned slots.

        Args:
            errors: dL/dz of each unit.
            slot_inputs: the feature value that each slot read, from __call__.
            eligible: the features a refilled slot may read.
            key: for the draw of new features.

        Returns:
            layer: the layer after the test.
            promoted: the candidates that the check established.
            pruned: the candidates that the check pruned.
            check_values: the age, n_eff, covariance, candidate_se, null_se, margin and previous margin of each slot
                in the check.
        """
        stats, covariance, candidate_se, null_se, n_eff = covariance_update(
            self.stats, slot_inputs, jnp.broadcast_to(errors[:, None], slot_inputs.shape))
        age = self.age + 1

        # The bands, and the gap between them: positive when they do not overlap
        candidate_lower, candidate_upper = covariance - Z * candidate_se, covariance + Z * candidate_se
        null_bound = Z * null_se
        margin = jnp.maximum(candidate_lower - null_bound, -null_bound - candidate_upper)

        # The check
        checked = (age % CHECK_EVERY == 0) & ~self.established & (n_eff > 1)
        promoted = checked & (margin > 0)
        improved = jnp.isnan(self.previous_margin) | (margin > self.previous_margin)
        kept = checked & ~promoted & improved
        pruned = checked & ~promoted & ~improved & self.search_slots()

        # A pruned slot reads a new feature and starts over. A candidate's weight, h and v are 0, so only the
        # statistics and the check state restart. A shadow slot that does not improve keeps its last margin.
        restart = lambda start, value: jnp.where(pruned, start, value)
        layer = dataclasses.replace(
            self, sources=refill(key, self.sources, pruned, eligible), established=self.established | promoted,
            stats=jax.tree.map(lambda value: restart(0.0, value), stats), age=restart(0, age),
            previous_margin=restart(jnp.nan, jnp.where(kept, margin, self.previous_margin)))
        return layer, promoted, pruned, (age, n_eff, covariance, candidate_se, null_se, margin, self.previous_margin)


def new_layer(sources: Int[Array, 'units slots'], fan_in: int) -> Layer:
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
                 stats=CovarianceStats(*[zeros] * 10), age=jnp.zeros(sources.shape, int),
                 previous_margin=jnp.full(sources.shape, jnp.nan), fan_in=fan_in)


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
            info: what learn and search need: the hidden slot inputs, the LTUs' activations before
                standardization, and the output slot inputs.
        """
        z, hidden_slot_inputs = self.hidden(jnp.append(x, 1.0))
        activations = ltu(z)
        logits, output_slot_inputs = self.output(jnp.concatenate([x, self.norm(activations), jnp.ones(1)]))
        return logits, (hidden_slot_inputs, activations, output_slot_inputs)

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

    def distractors(self, n_tasks: int
                    ) -> Tuple[Bool[Array, 'hidden hidden_slots'], Bool[Array, 'outputs output_slots']]:
        """Whether each slot reads a distractor: a feature of another task than the unit's. The task of an input is
        that of its image, and the task of a unit is that of its output unit. The bias counts as a distractor."""
        n_inputs, n_hidden, n_outputs = len(self.input_mean), len(self.hidden.sources), len(self.output.sources)
        input_task = jnp.arange(n_inputs) // (n_inputs // n_tasks)
        output_task = jnp.arange(n_outputs) // N_CLASSES
        hidden_task = jnp.repeat(output_task, n_hidden // n_outputs)
        no_task = jnp.array([-1])
        hidden_features = jnp.concatenate([input_task, no_task])
        output_features = jnp.concatenate([input_task, hidden_task, no_task])
        return (hidden_features[self.hidden.sources] != hidden_task[:, None],
                output_features[self.output.sources] != output_task[:, None])

    def path_purity(self, n_tasks: int) -> Float[Array, '']:
        """The path purity of the paper, over the established connections only.

        A path goes from an input to an output unit: a direct connection, or a connection to a hidden unit and one
        from that hidden unit to the output unit. Each output unit's purity is the share of its paths that start in
        its own task. This returns the mean over the output units with any path: 1 when no path crosses tasks, and
        1 / n_tasks when the paths mix the tasks evenly.
        """
        n_inputs, n_hidden = len(self.input_mean), len(self.hidden.sources)

        def established_counts(layer: Layer, n_features: int) -> Float[Array, 'units features']:
            """The number of established connections from each feature to each unit, bias excluded."""
            rows = jnp.arange(len(layer.sources))[:, None]
            counts = jnp.zeros((len(layer.sources), n_features))
            return counts.at[rows, layer.sources[:, :-1]].add(layer.established[:, :-1])

        hidden_counts = established_counts(self.hidden, n_inputs)
        output_counts = established_counts(self.output, n_inputs + n_hidden)
        paths = output_counts[:, :n_inputs] + output_counts[:, n_inputs:] @ hidden_counts   # (outputs, inputs)

        paths_by_task = paths.reshape(len(paths), n_tasks, -1).sum(2)                        # (outputs, tasks)
        own_task = jnp.arange(len(paths)) // (len(paths) // n_tasks)
        total = paths_by_task.sum(1)
        purity = paths_by_task[jnp.arange(len(paths)), own_task] / jnp.maximum(total, 1)
        return purity.sum() / jnp.maximum((total > 0).sum(), 1)


def new_network(n_inputs: int, n_outputs: int, n_hidden: int, fan_in: int, key: PRNGKeyArray) -> Network:
    """The network at the start of training, with every hidden unit and every weight except the biases a candidate.
    All weights are 0.

    Args:
        n_hidden: the number of hidden units. Each output unit gets n_hidden / n_outputs of them.
        fan_in: the number of search slots of each hidden and output unit.
    """
    hidden_key, output_key = random.split(key)

    # Hidden units read fan_in random inputs, and a bias
    hidden_sources = jnp.concatenate([
        random_sources(hidden_key, jnp.ones((n_hidden, n_inputs), bool), fan_in),
        jnp.full((n_hidden, 1), n_inputs)], axis=1)
    hidden = new_layer(hidden_sources, fan_in)

    # Output units read fan_in random inputs (no hidden unit is established yet), their own hidden units through
    # shadow weights, and a bias
    output_sources = jnp.concatenate([
        random_sources(output_key, jnp.ones((n_outputs, n_inputs), bool), fan_in),
        n_inputs + jnp.arange(n_hidden).reshape(n_outputs, -1),
        jnp.full((n_outputs, 1), n_inputs + n_hidden)], axis=1)
    output = new_layer(output_sources, fan_in)

    return Network(hidden=hidden, output=output, norm=Standardize(n_hidden),
                   input_mean=jnp.zeros(n_inputs), input_var=jnp.zeros(n_inputs))


class TrainState(eqx.Module):
    # Static
    log_interval: int = eqx.field(static=True)
    promotion_log: str = eqx.field(static=True)   # the text file that write_promotions appends to. '' for none.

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
    promotions: Int[Array, '2 2']         # promoted search slots of [hidden, output] units, [relevant, distractor]
    prunes: Int[Array, '2 2']             # pruned search slots, in the same layout


def init_experiment(args: argparse.Namespace, promotion_log: str) -> TrainState:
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
                          n_hidden=args.n_hidden, fan_in=args.fan_in, key=network_key)

    train_state = TrainState(log_interval=args.log_interval, promotion_log=promotion_log, network=network, data=data,
                             rng=key, step=jnp.array(0))
    return jax.tree.map(lambda leaf: leaf.astype(leaf.dtype), train_state)   # no weak types, so jit compiles once


PROMOTION_HEADER = ('step,layer,unit,slot,source,distractor,age,n_eff,covariance,candidate_se,null_se,margin,'
                    'previous_margin\n')


def write_promotions(path: str, layer: str, step, promoted, sources, distractor, age, n_eff, covariance, candidate_se,
                     null_se, margin, previous_margin) -> None:
    """Appends one line to the file at path for each promoted weight of the layer. The arrays are (units, slots). A
    slot of an output unit at or past fan_in is a shadow slot, and its promotion establishes a hidden unit."""
    with open(path, 'a') as file:
        for unit, slot in zip(*np.nonzero(promoted)):
            i = unit, slot
            file.write(f'{int(step)},{layer},{unit},{slot},{sources[i]},{bool(distractor[i])},{age[i]},'
                       f'{n_eff[i]:.0f},{covariance[i]:.3e},{candidate_se[i]:.3e},{null_se[i]:.3e},{margin[i]:.3e},'
                       f'{previous_margin[i]:.3e}\n')


def log_promotions(path: str, layer: str, step: Int[Array, ''], promoted: Bool[Array, 'units slots'],
                   sources: Int[Array, 'units slots'], distractor: Bool[Array, 'units slots'], check_values) -> None:
    """Calls write_promotions from inside jit, on the steps with a promotion."""
    write = lambda: jax.debug.callback(lambda *values: write_promotions(path, layer, *values), step, promoted,
                                       sources, distractor, *check_values, ordered=True)
    jax.lax.cond(promoted.any(), write, lambda: None)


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

    # Forward + backward
    def loss_fn(network):
        logits, info = network(x)
        log_probs = jax.nn.log_softmax(logits.reshape(n_tasks, N_CLASSES))
        return -log_probs[jnp.arange(n_tasks), labels].sum(), (log_probs, info)

    (loss, (log_probs, info)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(network)
    hidden_slot_inputs, activations, output_slot_inputs = info

    # Learn the weights
    hidden = network.hidden.learn(grads.hidden.weights, hidden_slot_inputs)
    output = network.output.learn(grads.output.weights, output_slot_inputs)
    norm = network.norm.update_statistics(activations, grads.norm)

    # Search for connections. The bias reads 1, so its gradient is the unit's error dL/dz.
    hidden_eligible, output_eligible = network.eligible_features()
    hidden, hidden_promoted, hidden_pruned, hidden_values = hidden.search(
        grads.hidden.weights[:, -1], hidden_slot_inputs, hidden_eligible, hidden_key)
    output, output_promoted, output_pruned, output_values = output.search(
        grads.output.weights[:, -1], output_slot_inputs, output_eligible, output_key)

    # Log the promotions. The sources are those before the refill, which are the sources that the check saw.
    hidden_distractor, output_distractor = network.distractors(n_tasks)
    if train_state.promotion_log:
        log_promotions(train_state.promotion_log, 'hidden', step, hidden_promoted, network.hidden.sources,
                       hidden_distractor, hidden_values)
        log_promotions(train_state.promotion_log, 'output', step, output_promoted, network.output.sources,
                       output_distractor, output_values)

    new_network = dataclasses.replace(network, hidden=hidden, output=output, norm=norm,
                                      input_mean=input_mean, input_var=input_var)
    new_state = TrainState(
        log_interval=train_state.log_interval,
        promotion_log=train_state.promotion_log,
        network=new_network,
        data=data,
        rng=key,
        step=step,
    )

    def counts(events, distractor, layer):
        """The number of events in the layer's search slots: on relevant features, on distractors."""
        events = events & layer.search_slots()
        return jnp.stack([(events & ~distractor).sum(), (events & distractor).sum()])

    metrics = StepMetrics(
        loss=loss / n_tasks,
        accuracy=jnp.mean(log_probs.argmax(1) == labels),
        established_hidden=new_network.established_hidden().sum(),
        path_purity=new_network.path_purity(n_tasks),
        promotions=jnp.stack([counts(hidden_promoted, hidden_distractor, hidden),
                              counts(output_promoted, output_distractor, output)]),
        prunes=jnp.stack([counts(hidden_pruned, hidden_distractor, hidden),
                          counts(output_pruned, output_distractor, output)]),
    )
    return new_state, metrics


def log_metrics(metrics: StepMetrics, step: int) -> None:
    """Aggregate scan-batch metrics and log to wandb. Promotions and prunes are counts over the scan batch, of the
    search slots of each layer. Shadow slots show in established_hidden.

    A candidate ends when it is promoted or pruned. <layer>/outcome/promoted_* is the fraction of the candidates that
    ended in the scan batch that were promoted. The rest were pruned. It is not logged when no candidate ended.
    """
    log = {
        'loss': float(metrics.loss.mean()),
        'accuracy': float(metrics.accuracy.mean()),
        'established_hidden': float(metrics.established_hidden[-1]),
        'path_purity': float(metrics.path_purity[-1]),
    }
    for layer, promotions, prunes in zip(['hidden', 'output'], metrics.promotions.sum(0), metrics.prunes.sum(0)):
        ended = promotions + prunes
        for i, name in enumerate(['relevant', 'distractor']):
            log[f'{layer}/promotions/{name}'] = int(promotions[i])
            log[f'{layer}/prunes/{name}'] = int(prunes[i])
            if ended[i] > 0:
                log[f'{layer}/outcome/promoted_{name}'] = float(promotions[i] / ended[i])
        log[f'{layer}/promotions/total'] = int(promotions.sum())
        log[f'{layer}/prunes/total'] = int(prunes.sum())
    wandb.log(log, step=step)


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
    wandb.init(project=WANDB_PROJECT, config=vars(args), tags=['full_covariance_search'])

    # Named by start time, so the files sort in run order, and by the wandb run id
    promotion_log = ''
    if args.log_promotions:
        promotion_log = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'promotions',
                                     f'{time.strftime("%Y-%m-%d_%H-%M-%S")}_{wandb.run.id}.csv')
        wandb.config.update({'promotion_log': os.path.basename(promotion_log)})
        os.makedirs(os.path.dirname(promotion_log), exist_ok=True)
        with open(promotion_log, 'w') as file:
            file.write(PROMOTION_HEADER)
        print(f'Promotions are logged to {promotion_log}')

    train_state = init_experiment(args, promotion_log)

    train_state = train(train_state, args.num_steps)

    wandb.finish()
    print('Training complete!')


if __name__ == '__main__':
    main()
