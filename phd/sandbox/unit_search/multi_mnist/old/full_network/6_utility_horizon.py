"""Multi-MNIST with a sparse network of LTUs that searches for its connections online, in both layers, by utility rank.
As 4_utility_ema.py, but the horizon of each weight's utility ema grows: its rate r starts at 1 and falls each step,
r <- max(r / (1 + ln(2) r), MIN_UTILITY_RATE), so that 1 / r grows by ln(2) each step.

The network of 1_main.py. Each hidden and output unit has a row of slots, and each slot holds one weight:
    search slots   fan_in of them. Each reads one feature, and can be pruned and refilled.
    shadow slots   output units only: one for each of the unit's own hidden units. Never pruned.
    bias slot      always last. Never ranked or pruned.
Every weight starts in U(+-INIT_STEP_SIZE) with step size INIT_STEP_SIZE, and learns with network Autostep.

Each step:
    1. Standardize the inputs with bias-corrected EMAs.
    2. Forward: LTUs, standardized LTUs, logits. Backward: a shadow weight counts as its sign (+1 at 0).
    3. Autostep updates every weight w, its step size alpha and its trace h.
    4. Each weight updates its utility u, the rate r of its utility, the trend d of its utility, and its age a. x is
       the feature that the weight reads:
           u <- (1 - r) u + r |x| (|w| + |h|)
           r <- max(r / (1 + ln(2) r), MIN_UTILITY_RATE)
           d <- (1 - alpha) d + alpha (u - u_previous)
           a <- (1 - alpha) a + alpha
       Siblings are the search and shadow slots of the same unit. A weight in the bottom prune_fraction of its
       siblings' utilities is a candidate. The others are established. A weight is protected while a < mature_age or
       d > 0. A search slot with a candidate that is not protected is pruned, and reads a new random eligible feature.
A hidden unit is established while its shadow weight is. Only then can a refilled output slot read it.

With --oracle, a baseline: no slot is pruned, every hidden and output unit reads inputs of its own task only, and every
output unit reads all hidden units of its task.
"""
import argparse
import dataclasses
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
INIT_STEP_SIZE = 1e-4   # of every weight at the start and of every new weight, and the bound of its initial value
MIN_UTILITY_RATE = 1e-5  # the lowest rate of a utility ema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sparse LTU network with connection search by utility rank')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_tasks', type=int, default=4)
    parser.add_argument('--n_hidden', type=int, default=40)    # a multiple of the number of outputs, n_tasks * 10
    parser.add_argument('--fan_in', type=int, default=50)     # search slots of each hidden and output unit
    parser.add_argument('--prune_fraction', type=float, default=0.5)  # the bottom share of siblings that are candidates
    parser.add_argument('--mature_age', type=float, default=0.5)      # the age at which a weight can lose protection
    parser.add_argument('--permute_period', type=int, default=0)  # steps between label permutations, each of
                                                                   # one random task; 0 for none
    parser.add_argument('--oracle', action='store_true')  # connections within each task, and no pruning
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


def new_weights(key: PRNGKeyArray, shape: Tuple[int, ...]) -> Float[Array, '*shape']:
    """Initial weights, in U(+-INIT_STEP_SIZE)."""
    return random.uniform(key, shape, minval=-INIT_STEP_SIZE, maxval=INIT_STEP_SIZE)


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
    alpha: Float[Array, 'units slots']        # Autostep step sizes
    h: Float[Array, 'units slots']            # Autostep traces: the recent changes of each weight, opposite sign
    v: Float[Array, 'units slots']            # Autostep normalizers
    utility: Float[Array, 'units slots']      # ema of |x| (|w| + |h|). Starts at 0.
    utility_rate: Float[Array, 'units slots']  # r: the rate of the utility ema. Starts at 1.
    trend: Float[Array, 'units slots']        # d: ema of the change in utility, at rate alpha
    age: Float[Array, 'units slots']          # 0 to 1
    fan_in: int = eqx.field(static=True)
    prune_fraction: float = eqx.field(static=True)
    mature_age: float = eqx.field(static=True)

    def search_slots(self) -> Bool[Array, 'slots']:
        """Mask of the search slots."""
        return jnp.arange(self.weights.shape[1]) < self.fan_in

    def shadow_slots(self) -> Bool[Array, 'slots']:
        """Mask of the shadow slots: all slots between the search slots and the bias."""
        column = jnp.arange(self.weights.shape[1])
        return (column >= self.fan_in) & (column < len(column) - 1)

    def candidates(self) -> Bool[Array, 'units slots']:
        """The slots in the bottom prune_fraction of their siblings, by utility. Siblings are all slots of a unit
        except the bias."""
        siblings = jnp.arange(self.weights.shape[1]) < self.weights.shape[1] - 1
        utility = jnp.where(siblings, self.utility, jnp.inf)
        rank = jnp.argsort(jnp.argsort(utility, axis=1), axis=1)
        return siblings & (rank < int(self.prune_fraction * (self.weights.shape[1] - 1)))

    def established(self) -> Bool[Array, 'units slots']:
        """The slots that are not candidates, except the bias."""
        siblings = jnp.arange(self.weights.shape[1]) < self.weights.shape[1] - 1
        return siblings & ~self.candidates()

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
        """Updates the weights and the Autostep state. Each unit is a linear learner on its slot inputs.

        Args:
            grads: dL/dw of each weight.
            slot_inputs: the feature value that each slot read, from __call__.
        """
        update, alpha, h, v = autostep_update(grads, slot_inputs, self.alpha, self.h, self.v)
        return dataclasses.replace(self, weights=self.weights + update, alpha=alpha, h=h, v=v)

    def search(self, slot_inputs: Float[Array, 'units slots'], eligible: Bool[Array, 'features'], key: PRNGKeyArray,
               prune: bool) -> 'Layer':
        """Updates the utility, utility rate, trend and age of each weight, prunes the candidates in search slots
        without protection, and refills their slots.

        Args:
            slot_inputs: the feature value that each slot read, from __call__.
            eligible: the features a refilled slot may read.
            key: for the draw of new features and weights.
            prune: False to prune nothing.
        """
        sources_key, weights_key = random.split(key)
        utility = ((1 - self.utility_rate) * self.utility
                   + self.utility_rate * jnp.abs(slot_inputs) * (jnp.abs(self.weights) + jnp.abs(self.h)))
        utility_rate = jnp.maximum(self.utility_rate / (1 + np.log(2) * self.utility_rate), MIN_UTILITY_RATE)
        trend = (1 - self.alpha) * self.trend + self.alpha * (utility - self.utility)
        age = (1 - self.alpha) * self.age + self.alpha
        layer = dataclasses.replace(self, utility=utility, utility_rate=utility_rate, trend=trend, age=age)

        protected = (age < self.mature_age) | (trend > 0)
        pruned = layer.candidates() & self.search_slots() & ~protected & prune

        # A pruned slot reads a new feature and starts over
        weights = new_weights(weights_key, self.weights.shape)
        restart = lambda start, value: jnp.where(pruned, start, value)
        return dataclasses.replace(
            layer, sources=refill(sources_key, self.sources, pruned, eligible),
            weights=restart(weights, self.weights), alpha=restart(INIT_STEP_SIZE, self.alpha),
            h=restart(0.0, self.h), v=restart(0.0, self.v), utility=restart(0.0, utility),
            utility_rate=restart(1.0, utility_rate), trend=restart(0.0, trend), age=restart(0.0, age))


def new_layer(sources: Int[Array, 'units slots'], key: PRNGKeyArray, fan_in: int, prune_fraction: float,
              mature_age: float) -> Layer:
    """A layer with weights in U(+-INIT_STEP_SIZE) and step size INIT_STEP_SIZE.

    Args:
        sources: the feature that each slot reads. The last slot must read the constant 1.
        fan_in: the number of search slots of each unit.
    """
    weights = new_weights(key, sources.shape)
    zeros = jnp.zeros(weights.shape)
    return Layer(sources=sources, weights=weights, alpha=jnp.full(weights.shape, INIT_STEP_SIZE), h=zeros, v=zeros,
                 utility=zeros, utility_rate=jnp.ones(weights.shape), trend=zeros, age=zeros, fan_in=fan_in,
                 prune_fraction=prune_fraction, mature_age=mature_age)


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
            info: what learn needs: the hidden slot inputs, the LTUs' activations before standardization, and the
                output slot inputs.
        """
        z, hidden_slot_inputs = self.hidden(jnp.append(x, 1.0))
        activations = ltu(z)
        logits, output_slot_inputs = self.output(jnp.concatenate([x, self.norm(activations), jnp.ones(1)]))
        return logits, (hidden_slot_inputs, activations, output_slot_inputs)

    def established_hidden(self) -> Bool[Array, 'hidden']:
        """Whether each hidden unit is established. A hidden unit is established while its shadow weight is."""
        return self.output.established()[:, self.output.fan_in:-1].reshape(-1)

    def relevant_slots(self, n_tasks: int) -> Tuple[Bool[Array, 'hidden hidden_slots'],
                                                    Bool[Array, 'outputs output_slots']]:
        """Whether each slot of the hidden and the output layer reads a feature of its unit's task: an input of the
        task, or a hidden unit of the task. Only right for the search and shadow slots."""
        n_inputs, n_hidden = len(self.input_mean), len(self.hidden.sources)
        feature_task = lambda sources: jnp.where(sources < n_inputs, sources // (n_inputs // n_tasks),
                                                 (sources - n_inputs) // (n_hidden // n_tasks))
        unit_task = lambda layer: jnp.arange(len(layer.sources)) // (len(layer.sources) // n_tasks)
        return tuple(feature_task(layer.sources) == unit_task(layer)[:, None] for layer in [self.hidden, self.output])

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
            values = jnp.abs(layer.weights) if weighted else layer.established()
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
                oracle: bool, key: PRNGKeyArray) -> Network:
    """The network at the start of training.

    Args:
        n_hidden: the number of hidden units. Each output unit gets n_hidden / n_outputs of them.
        fan_in: the number of search slots of each hidden and output unit.
        oracle: if True, every unit reads inputs of its own task only, and every output unit also reads all hidden
            units of its task. It needs fan_in >= the hidden units of a task.
    """
    hidden_sources_key, output_sources_key, task_hidden_key, hidden_key, output_key = random.split(key, 5)
    n_tasks = n_outputs // N_CLASSES
    input_task = jnp.arange(n_inputs) // (n_inputs // n_tasks)
    hidden_task = jnp.arange(n_hidden) // (n_hidden // n_tasks)
    output_task = jnp.arange(n_outputs) // N_CLASSES
    hidden_inputs = hidden_task[:, None] == input_task if oracle else jnp.ones((n_hidden, n_inputs), bool)
    output_inputs = output_task[:, None] == input_task if oracle else jnp.ones((n_outputs, n_inputs), bool)

    # Hidden units read fan_in random inputs, and a bias
    hidden_sources = jnp.concatenate([
        random_sources(hidden_sources_key, hidden_inputs, fan_in),
        jnp.full((n_hidden, 1), n_inputs)], axis=1)
    hidden = new_layer(hidden_sources, hidden_key, fan_in, prune_fraction, mature_age)

    # Output units read fan_in random inputs, their own hidden units through shadow weights, and a bias. With oracle,
    # the first search slots read the other hidden units of the unit's task.
    own_hidden = n_inputs + jnp.arange(n_hidden).reshape(n_outputs, -1)
    n_other_hidden = n_hidden // n_tasks - own_hidden.shape[1] if oracle else 0
    other_hidden = (output_task[:, None] == hidden_task) & (jnp.arange(n_hidden) // own_hidden.shape[1]
                                                            != jnp.arange(n_outputs)[:, None])
    output_sources = jnp.concatenate([
        n_inputs + random_sources(task_hidden_key, other_hidden, n_other_hidden),
        random_sources(output_sources_key, output_inputs, fan_in - n_other_hidden),
        own_hidden,
        jnp.full((n_outputs, 1), n_inputs + n_hidden)], axis=1)
    output = new_layer(output_sources, output_key, fan_in, prune_fraction, mature_age)

    return Network(hidden=hidden, output=output, norm=Standardize(n_hidden),
                   input_mean=jnp.zeros(n_inputs), input_var=jnp.zeros(n_inputs))


class TrainState(eqx.Module):
    # Static
    log_interval: int = eqx.field(static=True)
    prune: bool = eqx.field(static=True)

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
    prunes: Int[Array, '2']               # pruned search slots in both layers: on relevant features, on distractors
    promotions: Int[Array, '2']           # search slots that move from candidate to established: the same split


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
                          mature_age=args.mature_age, oracle=args.oracle,
                          key=network_key)

    train_state = TrainState(log_interval=args.log_interval, prune=not args.oracle, network=network, data=data, rng=key,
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

    # Search for connections
    hidden_eligible, output_eligible = network.eligible_features()
    hidden = hidden.search(hidden_slot_inputs, hidden_eligible, hidden_key, train_state.prune)
    output = output.search(output_slot_inputs, output_eligible, output_key, train_state.prune)

    # Count the pruned and the promoted search slots. A relevant feature is in the task of the slot's unit.
    prunes, promotions = jnp.zeros(2, int), jnp.zeros(2, int)
    for before, after, relevant in zip([network.hidden, network.output], [hidden, output],
                                       network.relevant_slots(n_tasks)):
        pruned = before.sources != after.sources
        promoted = before.candidates() & after.established() & ~pruned & before.search_slots()
        split = lambda slots: jnp.stack([(slots & relevant).sum(), (slots & ~relevant).sum()])
        prunes, promotions = prunes + split(pruned), promotions + split(promoted)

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
        prunes=prunes,
        promotions=promotions,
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
            'prunes/relevant': int(metrics.prunes[:, 0].sum()),
            'prunes/distractor': int(metrics.prunes[:, 1].sum()),
            'promotions/relevant': int(metrics.promotions[:, 0].sum()),
            'promotions/distractor': int(metrics.promotions[:, 1].sum()),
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
    wandb.init(project=WANDB_PROJECT, config=vars(args), tags=['utility_horizon', 'full_network'])

    train_state = init_experiment(args)

    train_state = train(train_state, args.num_steps)

    wandb.finish()
    print('Training complete!')


if __name__ == '__main__':
    main()
