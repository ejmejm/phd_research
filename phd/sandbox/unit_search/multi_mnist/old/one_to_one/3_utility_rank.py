"""Multi-MNIST with a sparse network of LTUs that searches for its input connections online, by utility rank.

As in 1_one_to_one.py, there is one hidden unit for each output unit, output unit i reads only hidden unit i, and only
the hidden units search for their connections. Each unit has a row of slots, and each slot holds one weight:
    search slots   hidden units only: fan_in of them. Each reads one input, and can be pruned and refilled.
    shadow slot    output units only: the weight on the unit's own hidden unit. Never pruned.
    bias slot      always last. Never pruned.
Every weight starts in U(+-INIT_STEP_SIZE) with step size INIT_STEP_SIZE, and learns with network Autostep.

Each step:
    1. Standardize the inputs with bias-corrected EMAs.
    2. Forward: LTUs, standardized LTUs, logits. Backward: a shadow weight counts as its sign (+1 at 0).
    3. Autostep updates every weight w, its step size alpha and its trace h.
    4. Each weight updates its utility u, the trend d of its utility, and its age a:
           u = |w| + |h|
           d <- (1 - alpha) d + alpha (u - u_previous)
           a <- (1 - alpha) a + alpha
       Siblings are the search slots of the same unit. A weight in the bottom prune_fraction of its siblings' utilities
       is a candidate. The others are established. A weight is protected while a < mature_age or d > 0. A candidate
       that is not protected is pruned, and its slot reads a new random input.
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

jax.config.update('jax_platforms', 'cuda,cpu')


WANDB_PROJECT = 'unit-search-multi-mnist'
UNROLL_STEPS = 4
N_CLASSES = 10
INIT_STEP_SIZE = 1e-4   # of every weight at the start and of every new weight, and the bound of its initial value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sparse LTU network with connection search by utility rank')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_tasks', type=int, default=4)
    parser.add_argument('--fan_in', type=int, default=50)     # search slots of each hidden unit
    parser.add_argument('--prune_fraction', type=float, default=0.5)  # the bottom share of siblings that are candidates
    parser.add_argument('--mature_age', type=float, default=0.5)      # the age at which a weight can lose protection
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
    utility: Float[Array, 'units slots']      # |w| + |h|, at the last search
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
        """The search slots in the bottom prune_fraction of their unit's search slots, by utility."""
        utility = jnp.where(self.search_slots(), self.utility, jnp.inf)
        rank = jnp.argsort(jnp.argsort(utility, axis=1), axis=1)
        return self.search_slots() & (rank < int(self.prune_fraction * self.fan_in))

    def established(self) -> Bool[Array, 'units slots']:
        """The search slots that are not candidates."""
        return self.search_slots() & ~self.candidates()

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

    def search(self, eligible: Bool[Array, 'features'], key: PRNGKeyArray
               ) -> Tuple['Layer', Bool[Array, 'units slots']]:
        """Updates the utility, trend and age of each weight, prunes the candidates without protection, and refills
        their slots.

        Args:
            eligible: the features a refilled slot may read.
            key: for the draw of new features and weights.

        Returns:
            layer: the layer after the search.
            pruned: the weights that were pruned.
        """
        sources_key, weights_key = random.split(key)
        utility = jnp.abs(self.weights) + jnp.abs(self.h)
        trend = (1 - self.alpha) * self.trend + self.alpha * (utility - self.utility)
        age = (1 - self.alpha) * self.age + self.alpha
        layer = dataclasses.replace(self, utility=utility, trend=trend, age=age)

        protected = (age < self.mature_age) | (trend > 0)
        pruned = layer.candidates() & ~protected

        # A pruned slot reads a new feature and starts over
        weights = new_weights(weights_key, self.weights.shape)
        restart = lambda start, value: jnp.where(pruned, start, value)
        layer = dataclasses.replace(
            layer, sources=refill(sources_key, self.sources, pruned, eligible),
            weights=restart(weights, self.weights), alpha=restart(INIT_STEP_SIZE, self.alpha),
            h=restart(0.0, self.h), v=restart(0.0, self.v), utility=restart(jnp.abs(weights), utility),
            trend=restart(0.0, trend), age=restart(0.0, age))
        return layer, pruned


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
                 utility=jnp.abs(weights), trend=zeros, age=zeros, fan_in=fan_in, prune_fraction=prune_fraction,
                 mature_age=mature_age)


class Network(eqx.Module):
    """Standardized inputs -> LTUs -> standardized LTUs -> logits. Output unit i reads only hidden unit i."""
    hidden: Layer           # reads the features [inputs, 1]
    output: Layer           # reads the features [standardized hidden units, 1]. No search slots.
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
        logits, output_slot_inputs = self.output(jnp.append(self.norm(activations), 1.0))
        return logits, (hidden_slot_inputs, activations, output_slot_inputs)

    def path_purity(self, n_tasks: int) -> Float[Array, '']:
        """The path purity of the paper, over the established input connections only.

        Output unit i reads only hidden unit i, so the paths to output unit i are the established connections of
        hidden unit i. Each hidden unit's purity is the share of these that start in its output's task. This returns
        the mean over the hidden units with any established connection: 1 when no path crosses tasks, and
        1 / n_tasks when the paths mix the tasks evenly.
        """
        n_inputs = len(self.input_mean)
        rows = jnp.arange(len(self.hidden.sources))[:, None]
        paths = jnp.zeros((len(rows), n_inputs)).at[rows, self.hidden.sources[:, :-1]].add(
            self.hidden.established()[:, :-1])                                               # (hidden, inputs)

        paths_by_task = paths.reshape(len(paths), n_tasks, -1).sum(2)                        # (hidden, tasks)
        own_task = jnp.arange(len(paths)) // (len(paths) // n_tasks)
        total = paths_by_task.sum(1)
        purity = paths_by_task[jnp.arange(len(paths)), own_task] / jnp.maximum(total, 1)
        return purity.sum() / jnp.maximum((total > 0).sum(), 1)


def new_network(n_inputs: int, n_outputs: int, fan_in: int, prune_fraction: float, mature_age: float,
                key: PRNGKeyArray) -> Network:
    """The network at the start of training, with one hidden unit for each output unit.

    Args:
        fan_in: the number of search slots of each hidden unit.
    """
    sources_key, hidden_key, output_key = random.split(key, 3)
    n_hidden = n_outputs

    # Hidden units read fan_in random inputs, and a bias
    hidden_sources = jnp.concatenate([
        random_sources(sources_key, jnp.ones((n_hidden, n_inputs), bool), fan_in),
        jnp.full((n_hidden, 1), n_inputs)], axis=1)
    hidden = new_layer(hidden_sources, hidden_key, fan_in, prune_fraction, mature_age)

    # Output unit i reads hidden unit i through its shadow weight, and a bias
    output_sources = jnp.stack([jnp.arange(n_hidden), jnp.full(n_outputs, n_hidden)], axis=1)
    output = new_layer(output_sources, output_key, 0, prune_fraction, mature_age)

    return Network(hidden=hidden, output=output, norm=Standardize(n_hidden),
                   input_mean=jnp.zeros(n_inputs), input_var=jnp.zeros(n_inputs))


class TrainState(eqx.Module):
    # Static
    log_interval: int = eqx.field(static=True)

    # Dynamic
    network: Network
    data: MultiMNIST
    rng: PRNGKeyArray
    step: Int[Array, '']


class StepMetrics(eqx.Module):
    """Metrics collected from a single training step."""
    loss: Float[Array, '']                # cross-entropy, averaged over the tasks
    accuracy: Float[Array, '']            # share of the tasks classified correctly
    path_purity: Float[Array, '']         # over the established connections
    prunes: Int[Array, '2']               # number of pruned hidden weights: on relevant sources, on distractors


def init_experiment(args: argparse.Namespace) -> TrainState:
    """Initialize the data, network, and training state."""
    seed = args.seed if args.seed is not None else np.random.randint(0, 1_000_000_000)
    key = random.PRNGKey(seed)

    images, digits, _, _ = load_dataset('mnist')
    data = MultiMNIST(images=jnp.asarray(images), digits=jnp.asarray(digits),
                      label_maps=jnp.tile(jnp.arange(N_CLASSES), (args.n_tasks, 1)), n_tasks=args.n_tasks,
                      change_interval=args.permute_period)

    key, network_key = random.split(key)
    network = new_network(n_inputs=args.n_tasks * images.shape[1], n_outputs=args.n_tasks * N_CLASSES,
                          fan_in=args.fan_in, prune_fraction=args.prune_fraction, mature_age=args.mature_age,
                          key=network_key)

    train_state = TrainState(log_interval=args.log_interval, network=network, data=data, rng=key, step=jnp.array(0))
    return jax.tree.map(lambda leaf: leaf.astype(leaf.dtype), train_state)   # no weak types, so jit compiles once


def train_step(train_state: TrainState, _) -> Tuple[TrainState, StepMetrics]:
    """Single training step for jax.lax.scan."""
    key, sample_key, search_key = random.split(train_state.rng, 3)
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

    # Search for input connections. A refilled slot may read any input, but not the bias.
    eligible = jnp.arange(len(x) + 1) < len(x)
    hidden, pruned = hidden.search(eligible, search_key)

    # A source is a distractor when its pixel is not in the task of the unit's output unit. The sources are those
    # before the refill.
    sources = network.hidden.sources
    distractor = sources // (len(x) // n_tasks) != (jnp.arange(len(sources)) // N_CLASSES)[:, None]

    new_network = dataclasses.replace(network, hidden=hidden, output=output, norm=norm,
                                      input_mean=input_mean, input_var=input_var)
    new_state = TrainState(log_interval=train_state.log_interval, network=new_network, data=data, rng=key, step=step)

    metrics = StepMetrics(
        loss=loss / n_tasks,
        accuracy=jnp.mean(log_probs.argmax(1) == labels),
        path_purity=new_network.path_purity(n_tasks),
        prunes=jnp.stack([(pruned & ~distractor).sum(), (pruned & distractor).sum()]),
    )
    return new_state, metrics


def log_metrics(metrics: StepMetrics, step: int) -> None:
    """Aggregate scan-batch metrics and log to wandb. Prunes are counts over the scan batch."""
    prunes = metrics.prunes.sum(0)
    wandb.log({
            'loss': float(metrics.loss.mean()),
            'accuracy': float(metrics.accuracy.mean()),
            'path_purity': float(metrics.path_purity[-1]),
            'prunes/total': int(prunes.sum()),
            'prunes/relevant': int(prunes[0]),
            'prunes/distractor': int(prunes[1]),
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
    wandb.init(project=WANDB_PROJECT, config=vars(args), tags=['utility_rank'])

    train_state = init_experiment(args)

    train_state = train(train_state, args.num_steps)

    wandb.finish()
    print('Training complete!')


if __name__ == '__main__':
    main()
