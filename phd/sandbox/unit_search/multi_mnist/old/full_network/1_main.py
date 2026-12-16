"""Multi-MNIST with a sparse network of LTUs that searches for its connections online.

Each hidden and output unit has a row of slots, and each slot holds one weight:
    search slots   fan_in of them. Each reads one feature, and can be pruned and refilled.
    shadow slots   output units only: one for each of the unit's own hidden units. Never pruned.
    bias slot      always last. Never tested.
Every weight is a candidate or established, and every weight learns with network Autostep.

Each step:
    1. Standardize the inputs with bias-corrected EMAs.
    2. Forward: LTUs, standardized LTUs, logits. Backward: a shadow weight counts as its sign (+1 at 0).
    3. Autostep updates every weight and step size.
    4. Each weight adds its step size to a clock. When the clock reaches 1, the band test of
       unit_search/candidate_rule/2_one_test.ipynb runs:
           band = sqrt(alpha * noise * age / 2)
           candidate and |w| > 4 * band          -> established
           |w| < band and w does not grow        -> pruned, and the slot reads a new random eligible feature
A hidden unit is established once its shadow weight is. Then output units can read it.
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
INIT_STEP_SIZE = 1e-4   # of every output weight at the start, and of every new weight
PROMOTE_BANDS = 4       # a candidate is established when |w| > PROMOTE_BANDS * band
SMALL_INPUT_INIT = True   # hidden-unit input weights: U(+-INIT_STEP_SIZE) with step size INIT_STEP_SIZE if True,
                           # else LeCun uniform with step size 1 / fan_in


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
    alpha: Float[Array, 'units slots']        # Autostep step sizes
    h: Float[Array, 'units slots']            # Autostep traces: the recent changes of each weight, opposite sign
    v: Float[Array, 'units slots']            # Autostep normalizers
    age: Float[Array, 'units slots']          # how near each weight's variance is to its equilibrium, 0 to 1
    clock: Float[Array, 'units slots']        # the sum of alpha since the last test
    noise: Float[Array, 'units']              # ema of each unit's squared error dL/dz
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
        """Updates the weights and the Autostep state. Each unit is a linear learner on its slot inputs.

        Args:
            grads: dL/dw of each weight.
            slot_inputs: the feature value that each slot read, from __call__.
        """
        update, alpha, h, v = autostep_update(grads, slot_inputs, self.alpha, self.h, self.v)
        return dataclasses.replace(self, weights=self.weights + update, alpha=alpha, h=h, v=v)

    def search(self, errors: Float[Array, 'units'], slot_inputs: Float[Array, 'units slots'],
               eligible: Bool[Array, 'features'], step: Int[Array, ''], key: PRNGKeyArray) -> 'Layer':
        """Updates the test statistics, tests the weights whose clock reached 1, and refills the pruned slots.

        Args:
            errors: dL/dz of each unit.
            slot_inputs: the feature value that each slot read, from __call__.
            eligible: the features a refilled slot may read.
            step: the number of samples so far, this one included. It corrects the bias of the noise ema.
            key: for the draw of new features.
        """
        # The band is that of a distractor weight on a standardized input, so the age uses E[x^2] = 1, not the slot's
        # own x^2. With x^2, a slot on a never-lit pixel never ages, its band stays 0, and it is never pruned. Refills
        # then pile slots onto such pixels (feature_sifting/networks/parallel_mnist.ipynb, "How a slot ages"). That
        # notebook used alpha * c, with c = 1 - (1 - STAT_RATE)^step, to hold aging back while the input emas were still
        # biased toward 0. Here the emas are bias-corrected from step 1, so c = 1.
        age = 1 - jnp.maximum(1 - self.alpha, 0) ** 2 * (1 - self.age)
        clock = self.clock + self.alpha
        noise = ema(self.noise, errors ** 2)

        # The band test
        tested = clock >= 1
        band = jnp.sqrt(self.alpha * bias_corrected(noise, step)[:, None] * age / 2)
        grows = jnp.abs(self.h) > band / jnp.sqrt(2)
        promoted = tested & ~self.established & (jnp.abs(self.weights) > PROMOTE_BANDS * band)
        pruned = tested & self.search_slots() & (jnp.abs(self.weights) < band) & ~grows

        # A pruned slot reads a new feature and starts over as a candidate
        restart = lambda start, value: jnp.where(pruned, start, value)
        return dataclasses.replace(
            self, sources=refill(key, self.sources, pruned, eligible), weights=restart(0.0, self.weights),
            established=restart(False, self.established | promoted), alpha=restart(INIT_STEP_SIZE, self.alpha),
            h=restart(0.0, self.h), v=restart(0.0, self.v), age=restart(0.0, age),
            clock=jnp.where(tested, 0.0, clock), noise=noise)


def new_layer(sources: Int[Array, 'units slots'], weights: Float[Array, 'units slots'], step_size: float,
              fan_in: int) -> Layer:
    """A layer whose weights are all candidates, except the bias, which is established so it is never promoted.

    Args:
        sources: the feature that each slot reads. The last slot must read the constant 1.
        weights: the initial weights.
        step_size: the initial Autostep step size of every weight.
        fan_in: the number of search slots of each unit.
    """
    zeros = jnp.zeros(weights.shape)
    bias = jnp.arange(weights.shape[1]) == weights.shape[1] - 1
    return Layer(sources=sources, weights=weights, established=jnp.broadcast_to(bias, weights.shape),
                 alpha=jnp.full(weights.shape, step_size), h=zeros, v=zeros, age=zeros, clock=zeros,
                 noise=jnp.zeros(len(weights)), fan_in=fan_in)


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

    Args:
        n_hidden: the number of hidden units. Each output unit gets n_hidden / n_outputs of them.
        fan_in: the number of search slots of each hidden and output unit.
    """
    sources_key, weights_key, output_key = random.split(key, 3)

    # Hidden units read fan_in random inputs, and a bias at 0. See SMALL_INPUT_INIT for the weights and step sizes.
    hidden_sources = jnp.concatenate([
        random_sources(sources_key, jnp.ones((n_hidden, n_inputs), bool), fan_in),
        jnp.full((n_hidden, 1), n_inputs)], axis=1)
    bound, step_size = (INIT_STEP_SIZE, INIT_STEP_SIZE) if SMALL_INPUT_INIT else (jnp.sqrt(3 / fan_in), 1 / fan_in)
    hidden_weights = random.uniform(weights_key, (n_hidden, fan_in + 1), minval=-bound, maxval=bound)
    hidden = new_layer(hidden_sources, hidden_weights.at[:, -1].set(0.0), step_size, fan_in)

    # Output units read fan_in random inputs (no hidden unit is established yet), their own hidden units through
    # shadow weights, and a bias. All weights start at 0 with step size INIT_STEP_SIZE.
    output_sources = jnp.concatenate([
        random_sources(output_key, jnp.ones((n_outputs, n_inputs), bool), fan_in),
        n_inputs + jnp.arange(n_hidden).reshape(n_outputs, -1),
        jnp.full((n_outputs, 1), n_inputs + n_hidden)], axis=1)
    output = new_layer(output_sources, jnp.zeros(output_sources.shape), INIT_STEP_SIZE, fan_in)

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
    established_hidden: Int[Array, '']    # number of established hidden units
    path_purity: Float[Array, '']         # over the established connections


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
                          n_hidden=args.n_hidden, fan_in=args.fan_in, key=network_key)

    train_state = TrainState(log_interval=args.log_interval, network=network, data=data, rng=key, step=jnp.array(0))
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

    # Search for connections. The bias reads 1, so its gradient is the unit's error dL/dz.
    hidden_eligible, output_eligible = network.eligible_features()
    hidden = hidden.search(grads.hidden.weights[:, -1], hidden_slot_inputs, hidden_eligible, step, hidden_key)
    output = output.search(grads.output.weights[:, -1], output_slot_inputs, output_eligible, step, output_key)

    new_network = dataclasses.replace(network, hidden=hidden, output=output, norm=norm,
                                      input_mean=input_mean, input_var=input_var)
    new_state = TrainState(
        log_interval=train_state.log_interval,
        network=new_network,
        data=data,
        rng=key,
        step=step,
    )

    metrics = StepMetrics(
        loss=loss / n_tasks,
        accuracy=jnp.mean(log_probs.argmax(1) == labels),
        established_hidden=new_network.established_hidden().sum(),
        path_purity=new_network.path_purity(n_tasks),
    )
    return new_state, metrics


def log_metrics(metrics: StepMetrics, step: int) -> None:
    """Aggregate scan-batch metrics and log to wandb."""
    wandb.log({
            'loss': float(metrics.loss.mean()),
            'accuracy': float(metrics.accuracy.mean()),
            'established_hidden': float(metrics.established_hidden[-1]),
            'path_purity': float(metrics.path_purity[-1]),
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
    train_state = init_experiment(args)

    wandb.init(project=WANDB_PROJECT, config=vars(args))

    train_state = train(train_state, args.num_steps)

    wandb.finish()
    print('Training complete!')


if __name__ == '__main__':
    main()
