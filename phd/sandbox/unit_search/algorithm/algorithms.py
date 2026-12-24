"""The algorithm at each step of the meta progression, one class per step.

Each algorithm is an equinox module, and its static fields are its hyperparameters. `Algorithm.run` calls its parts:

    init(key)                              the network at step 0
    every step
        learn_step(network, x, y)          network Autostep, then update_measures for the structure changes
    every connection_period steps          change_connections
        prune_connections(network)
        add_connections(network)
    every unit_period steps                change_units, which returns the new LTUs
        move_units(network)
        prune_units(network)               returns the slots for new LTUs
        add_units(network, key, slots)

A part that an algorithm does not use leaves the network unchanged. A part that runs less often than its period does
nothing at the other calls. Each later class inherits from the class before it and overrides only the parts that
change.

The network. Every unit reads from the layer inputs [x, standardized LTU activations, 1], where the last one is the
bias. `Network.ltus` holds the LTUs' incoming weights and `Network.outputs` holds the outputs'. Each LTU has a depth,
and reads only x, the bias and LTUs of lower depth. An LTU can have a parent, a unit that reads it, and a shadow weight
of +1 or -1 on that parent: the backward pass uses the shadow weight in place of the real weight while the real weight
is smaller than 1 in size.

The learn step uses autograd, with the layers of layers.py, which have their own backward passes.
"""

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from phd.jax_core.optimizers.idbd import IDBDState, optax_idbd
from phd.sandbox.unit_search.algorithm.layers import Standardize, linear, ltu


def select(condition: Bool[Array, ''], if_true, if_false):
    """if_true where the condition holds, else if_false, for every array of two networks."""
    return jax.tree.map(lambda a, b: jnp.where(condition, a, b), if_true, if_false)


class Layer(NamedTuple):
    """A group of units, and their weights from the layer inputs."""
    weights: Float[Array, 'units layer_inputs']
    connections: Bool[Array, 'units layer_inputs']   # the layer inputs that each unit reads
    optimizer_state: IDBDState                       # Autostep's step sizes and traces, shaped like the weights


class Network(NamedTuple):
    ltus: Layer
    outputs: Layer
    norm: Standardize                                   # the LTUs' standardization and its running averages
    depth: Int[Array, 'ltus']                           # 1 for the lowest LTUs
    parent: Int[Array, 'ltus']                          # an index into [LTUs, outputs]
    shadow: Float[Array, 'ltus']                        # the shadow weight on the parent: +1, -1, or 0 for no parent
    gradient_sums: Float[Array, 'ltus layer_inputs']    # sum of dL/d(pre-activation) * layer input since last growth
    utility: Float[Array, 'ltus']                       # sum of |outgoing weights|
    signs: Float[Array, 'ltus layer_inputs']            # the LTUs' weight signs at the last connection pruning
    step: Int[Array, '']                                # the learn steps so far
    error_traces: Any = None                            # the measures that an algorithm keeps of the units' errors


class Algorithm(eqx.Module):
    """Network Autostep on a network of LTUs, with a main loop that calls the structure changes."""
    n_inputs: int = eqx.field(static=True)
    n_outputs: int = eqx.field(static=True)
    depths: int = eqx.field(static=True, default=3)
    width: int = eqx.field(static=True, default=40)                     # LTUs per depth
    initial_step_size: float = eqx.field(static=True, default=1e-4)     # Autostep's initial step size
    meta_step_size: float = eqx.field(static=True, default=0.02)        # Autostep's meta step size
    running_average_rate: float = eqx.field(static=True, default=1e-3)  # of the firing rates and error averages
    variance_floor: float = eqx.field(static=True, default=0.01)        # least variance that standardization divides by
    window: int = eqx.field(static=True, default=1_000)                 # steps per recorded error
    connection_period: int = eqx.field(static=True, default=1_000)      # steps between connection changes
    unit_period: int = eqx.field(static=True, default=10_000)           # steps between unit changes

    @property
    def n_ltus(self) -> int:
        return self.depths * self.width

    @property
    def n_layer_inputs(self) -> int:
        return self.n_inputs + self.n_ltus + 1

    @property
    def ltu_activation_idxs(self) -> slice:
        """The indices of the LTUs' activations in the layer inputs."""
        return slice(self.n_inputs, self.n_inputs + self.n_ltus)

    @property
    def optimizer(self):
        return optax_idbd(meta_lr=self.meta_step_size, init_lr=self.initial_step_size, autostep=True, tau=1e4,
                          version='squared_inputs')

    # --- the main loop ---

    def run(self, problem, key: PRNGKeyArray,
            steps: int) -> tuple[Float[Array, 'windows'], dict[str, Int[Array, '...']], Network]:
        """`steps` online steps on examples of `problem`. Returns the mean squared error of each window, the records
        {'new_parents': the number of new LTUs with each output as parent at each unit period, 'ltus' and
        'connections': the number of LTUs and n_connections at the end of each connection period, after its
        structure changes (the unit changes included)}, and the final network.
        Three nested scans, so that each structure change runs only at the end of its period. The window divides
        connection_period, connection_period divides unit_period, and unit_period divides `steps`."""
        structure_key, key = jax.random.split(key)
        network = self.init(structure_key)

        def learn_connection_period(network, key):
            network, squared_errors = jax.lax.scan(
                lambda network, key: self.learn_step(network, *problem.sample(key, network.step)), network,
                jax.random.split(key, self.connection_period))
            network = self.change_connections(network)
            return network, (squared_errors.reshape(-1, self.window).mean(1), self.sizes(network))

        def learn_unit_period(network, inputs):
            index, keys = inputs
            network, (mean_squared_errors, sizes) = jax.lax.scan(learn_connection_period, network, keys)
            network, new = self.change_units(network, jax.random.fold_in(structure_key, index))
            sizes = jax.tree.map(lambda period_sizes, size: period_sizes.at[-1].set(size), sizes, self.sizes(network))
            output_parent = jnp.where(new, network.parent - self.n_ltus, -1)   # -1 for no output parent
            new_parents = (output_parent[:, None] == jnp.arange(self.n_outputs)).sum(0)
            return network, (mean_squared_errors, new_parents, sizes)

        n_unit_periods = steps // self.unit_period
        keys = jax.random.split(key, (n_unit_periods, self.unit_period // self.connection_period))
        network, (mean_squared_errors, new_parents, (ltus, connections)) = jax.lax.scan(
            learn_unit_period, network, (jnp.arange(n_unit_periods), keys))
        records = dict(new_parents=new_parents, ltus=ltus.reshape(-1), connections=connections.reshape(-1))
        return mean_squared_errors.reshape(-1), records, network

    def n_connections(self, network: Network) -> Int[Array, '']:
        """The connections that count against a budget: here the LTUs' connections from x and LTUs."""
        return network.ltus.connections[:, :-1].sum()

    def sizes(self, network: Network) -> tuple[Int[Array, ''], Int[Array, '']]:
        """The number of LTUs and n_connections."""
        return (network.depth > 0).sum(), self.n_connections(network)

    def change_connections(self, network: Network) -> Network:
        return self.add_connections(self.prune_connections(network))

    def change_units(self, network: Network, key: PRNGKeyArray) -> tuple[Network, Bool[Array, 'ltus']]:
        network = self.move_units(network)
        network, slots = self.prune_units(network)
        network = self.add_units(network, key, slots)
        return network, slots & (network.depth > 0)

    # --- the parts that change the structure: none here ---

    def update_measures(self, network: Network, pre_activation_gradients, layer_inputs) -> Network:
        """pre_activation_gradients: dL/dz of the LTUs, then of the outputs."""
        return network

    def prune_connections(self, network: Network) -> Network:
        return network

    def add_connections(self, network: Network) -> Network:
        return network

    def move_units(self, network: Network) -> Network:
        return network

    def prune_units(self, network: Network):
        return network, jnp.zeros(self.n_ltus, bool)

    def add_units(self, network: Network, key: PRNGKeyArray, slots) -> Network:
        return network

    # --- learn_step: network Autostep ---

    def learn_step(self, network: Network, x: Float[Array, 'inputs'],
                   y: Float[Array, 'outputs']) -> tuple[Network, Float[Array, '']]:
        """One online update on example (x, y). Returns the network and the squared error averaged over the outputs,
        before the update."""
        def loss_function(parameters):
            ltu_weights, output_weights, norm = parameters
            predictions, (layer_inputs, activations) = self.predict(network, ltu_weights, output_weights, norm, x)
            return 0.5 * jnp.sum((predictions - y) ** 2), (layer_inputs, activations)

        parameters = (network.ltus.weights, network.outputs.weights, network.norm)
        (loss, (layer_inputs, activations)), gradients = eqx.filter_value_and_grad(loss_function, has_aux=True)(
            parameters)
        ltu_gradients, output_gradients, norm_gradients = gradients

        network = network._replace(
            ltus=self.update_weights(network.ltus, ltu_gradients, layer_inputs),
            outputs=self.update_weights(network.outputs, output_gradients, layer_inputs),
            norm=network.norm.update_statistics(activations, norm_gradients), step=network.step + 1)
        pre_activation_gradients = jnp.concatenate([ltu_gradients[:, -1], output_gradients[:, -1]])   # from the bias
        return self.update_measures(network, pre_activation_gradients, layer_inputs), 2 * loss / self.n_outputs

    def predict(self, network: Network, ltu_weights, output_weights, norm: Standardize, x: Float[Array, 'inputs']):
        """The LTUs depth by depth, then the outputs. Returns the predictions, the layer inputs and the LTUs'
        activations."""
        ltu_weights = ltu_weights * network.ltus.connections
        output_weights = output_weights * network.outputs.connections
        shadow_weights = self.shadow_weights(network)
        ltu_backward_weights = self.backward_weights(ltu_weights, shadow_weights[:self.n_ltus])
        output_backward_weights = self.backward_weights(output_weights, shadow_weights[self.n_ltus:])

        activations = jnp.zeros(self.n_ltus)
        standardized_activations = jnp.zeros(self.n_ltus)
        for depth in range(1, self.depths + 1):
            at_depth = network.depth == depth
            layer_inputs = jnp.concatenate([x, standardized_activations, jnp.ones(1)])
            depth_activations = ltu(linear(ltu_weights, ltu_backward_weights, layer_inputs))
            activations = jnp.where(at_depth, depth_activations, activations)
            standardized_activations = jnp.where(at_depth, norm(depth_activations, at_depth),
                                                 standardized_activations)

        layer_inputs = jnp.concatenate([x, standardized_activations, jnp.ones(1)])
        predictions = linear(output_weights, output_backward_weights, layer_inputs)
        return predictions, (layer_inputs, jax.lax.stop_gradient(activations))

    def shadow_weights(self, network: Network) -> Float[Array, 'ltus_then_outputs layer_inputs']:
        """The shadow weights in the weights of the LTUs, then of the outputs: each LTU's shadow weight sits in its
        parent's row, on the LTU's column."""
        units = jnp.arange(self.n_ltus + self.n_outputs)[:, None]
        on_ltus = jnp.where(units == network.parent, network.shadow, 0.0)
        return jnp.pad(on_ltus, ((0, 0), (self.n_inputs, 1)))

    def backward_weights(self, weights, shadow_weights) -> Float[Array, 'units layer_inputs']:
        """The weights that the backward pass uses: each shadow weight while the real weight is smaller than 1 in
        size, and the real weights elsewhere."""
        uses_shadow = (shadow_weights != 0) & (jnp.abs(weights) < 1.0)
        return jax.lax.stop_gradient(jnp.where(uses_shadow, shadow_weights, weights))

    def update_weights(self, layer: Layer, gradients, layer_inputs) -> Layer:
        """Autostep on a layer's weights. Each layer is its own linear learner, with the layer inputs that it reads as
        features."""
        features = layer_inputs * layer.connections
        updates, optimizer_state = self.optimizer.update((gradients, None, features), layer.optimizer_state,
                                                         layer.weights)
        return layer._replace(weights=layer.weights + updates, optimizer_state=optimizer_state)

    # --- construction ---

    def new_network(self, depth, ltu_weights, ltu_connections, output_connections) -> Network:
        """A network with these LTU weights, zero output weights and no parents."""
        output_weights = jnp.zeros((self.n_outputs, self.n_layer_inputs))
        return Network(
            ltus=Layer(ltu_weights, ltu_connections, self.optimizer.init(ltu_weights)),
            outputs=Layer(output_weights, output_connections, self.optimizer.init(output_weights)),
            norm=Standardize(self.n_ltus, self.running_average_rate, self.variance_floor), depth=depth,
            parent=jnp.zeros(self.n_ltus, int), shadow=jnp.zeros(self.n_ltus),
            gradient_sums=jnp.zeros_like(ltu_weights), utility=jnp.zeros(self.n_ltus),
            signs=jnp.zeros_like(ltu_weights), step=jnp.zeros((), int), error_traces=self.new_error_traces())

    def new_error_traces(self):
        """The error traces at step 0: none here."""
        return None


# --------------------------------------------------------------------------------------------------------------------
# Baseline: a fully connected network
# --------------------------------------------------------------------------------------------------------------------

class FullyConnected(Algorithm):
    """Network Autostep on `depths` layers of `width` LTUs. Each layer reads the one below (the lowest reads x), and
    the outputs read the top layer. LTU weights start in U(-initial_step_size, initial_step_size); output weights and
    biases start at 0. The structure never changes."""
    width: int = eqx.field(static=True, default=160)
    meta_step_size: float = eqx.field(static=True, default=0.01)

    def init(self, key: PRNGKeyArray) -> Network:
        depth = jnp.arange(self.n_ltus) // self.width + 1
        input_depth = jnp.concatenate([jnp.zeros(self.n_inputs, int), depth, jnp.array([-1])])  # bias: -1
        is_bias = input_depth == -1
        ltu_connections = (input_depth[None] == depth[:, None] - 1) | is_bias[None]
        output_connections = jnp.broadcast_to((input_depth == self.depths) | is_bias,
                                              (self.n_outputs, self.n_layer_inputs))
        ltu_weights = jax.random.uniform(key, ltu_connections.shape, minval=-self.initial_step_size,
                                         maxval=self.initial_step_size) * ltu_connections * ~is_bias
        return self.new_network(depth, ltu_weights, ltu_connections, output_connections)


# --------------------------------------------------------------------------------------------------------------------
# Step 1: unit search, from step_by_step/
# --------------------------------------------------------------------------------------------------------------------

class UnitSearch(Algorithm):
    """Step 1: the algorithm of step_by_step/.

    `depths` depths of `width` LTUs. Every LTU has a parent, and its shadow weight is +1 for even indices and -1 for
    odd indices. The outputs read every layer input.

    update_measures  each LTU's gradient sums over its layer inputs, and its utility: the sum of |outgoing weights|.
    add_connections  GROW: an LTU connects the unread layer input with the largest gradient sum, if that sum is more
                     than growth_threshold times the root mean square of the sums over its unread layer inputs.
                     With a `budget`, LTUs grow only while their connections from x and LTUs fit in it.
    move_units       SWAP: from the top depth down, the depth-d LTU of highest utility with less than swap_threshold
                     of its input |weights| on depth d - 1 changes depth with the depth-(d - 1) LTU of lowest
                     utility, if that one has a lower utility. prune_units removes the LTU that moves up.
    prune_units      SEARCH: the replaced_fraction of the LTUs with the lowest utility.
    add_units        NEW LTUs, from the top depth down. A new LTU's parent is a unit of a random layer above its
                     depth, the outputs included. It reads initial_fan_in layer inputs drawn in proportion to its
                     parent's weights squared, with LeCun uniform weights with the signs of its shadow weight times
                     its parent's weights. A parent LTU reads its new LTU from weight 0.
    """
    initial_fan_in: int = eqx.field(static=True, default=20)              # layer inputs that a new LTU first reads
    new_weight_step_size: float = eqx.field(static=True, default=3e-2)    # of a new LTU's weights and new connections
    growth_threshold: float = eqx.field(static=True, default=6.0)         # GROW, in root mean squares
    swap_threshold: float = eqx.field(static=True, default=0.1)           # SWAP
    replaced_fraction: float = eqx.field(static=True, default=1 / 8)      # SEARCH
    budget: int | None = eqx.field(static=True, default=None)             # most connections from x and LTUs

    def may_read(self, depth: Int[Array, 'ltus']) -> Bool[Array, 'ltus layer_inputs']:
        """x, the bias, and the LTUs of lower depth."""
        input_depth = jnp.concatenate([jnp.zeros(self.n_inputs, int), depth, jnp.zeros(1, int)])
        return input_depth[None] < depth[:, None]

    # --- init ---

    def init(self, key: PRNGKeyArray) -> Network:
        """Every LTU is new. The outputs have no weights yet, so the LTUs draw their layer inputs uniformly."""
        depth = jnp.arange(self.n_ltus) // self.width + 1
        no_weights = jnp.zeros((self.n_ltus, self.n_layer_inputs))
        network = self.new_network(depth, no_weights, no_weights != 0,
                                   jnp.ones((self.n_outputs, self.n_layer_inputs), bool))
        network = network._replace(shadow=jnp.where(jnp.arange(self.n_ltus) % 2 == 0, 1.0, -1.0))
        return self.add_units(network, key, jnp.ones(self.n_ltus, bool), at_random=True)

    # --- update_measures ---

    def update_measures(self, network: Network, pre_activation_gradients, layer_inputs) -> Network:
        to_outputs = jnp.abs(network.outputs.weights[:, self.ltu_activation_idxs]).sum(0)
        to_ltus = jnp.abs(network.ltus.weights * network.ltus.connections)[:, self.ltu_activation_idxs].sum(0)
        return network._replace(
            gradient_sums=network.gradient_sums + jnp.outer(pre_activation_gradients[:self.n_ltus], layer_inputs),
            utility=to_outputs + to_ltus)

    # --- add_connections ---

    def add_connections(self, network: Network) -> Network:
        """GROW."""
        unread = self.may_read(network.depth) & ~network.ltus.connections
        sums = jnp.where(unread, jnp.abs(network.gradient_sums), 0.0)
        root_mean_square = jnp.sqrt(jnp.sum(sums ** 2, 1) / unread.sum(1))
        grows = jnp.max(sums, 1) > self.growth_threshold * root_mean_square
        if self.budget is not None:
            grows = grows & (jnp.cumsum(grows) <= self.budget - self.n_connections(network))
        new = (jnp.arange(self.n_layer_inputs) == jnp.argmax(sums, 1)[:, None]) & grows[:, None]
        network = self.connect(network, new)
        return network._replace(gradient_sums=jnp.where(grows[:, None], 0.0, network.gradient_sums))

    def connect(self, network: Network, new: Bool[Array, 'ltus layer_inputs']) -> Network:
        """The LTUs read the `new` layer inputs, from weight 0 at the new-weight step size."""
        ltus = network.ltus
        step_sizes = jnp.where(new, jnp.log(self.new_weight_step_size), ltus.optimizer_state.beta)
        return network._replace(ltus=ltus._replace(
            weights=jnp.where(new, 0.0, ltus.weights), connections=ltus.connections | new,
            optimizer_state=ltus.optimizer_state._replace(beta=step_sizes)))

    # --- move_units ---

    def move_units(self, network: Network) -> Network:
        """SWAP."""
        for depth in range(self.depths, 1, -1):
            input_weights = jnp.abs(network.ltus.weights[:, :-1]) * network.ltus.connections[:, :-1]
            from_below = jnp.sum(jnp.where(network.depth == depth - 1,
                                           input_weights[:, self.ltu_activation_idxs], 0.0), 1)
            flat = (network.depth == depth) & (from_below < self.swap_threshold * input_weights.sum(1))
            mover = jnp.argmax(jnp.where(flat, network.utility, -jnp.inf))
            weak = jnp.argmin(jnp.where(network.depth == depth - 1, network.utility, jnp.inf))
            swaps = flat.any() & (network.utility[mover] > network.utility[weak])
            network = select(swaps, self.swap(network, mover, weak), network)
        return network

    def swap(self, network: Network, mover, weak) -> Network:
        """The mover and the weak LTU change depths and children, so that every parent stays above its children. The
        mover loses its connections from LTUs no longer below it. The weak LTU gets utility -1, so that prune_units
        removes it."""
        depth = network.depth.at[mover].set(network.depth[weak]).at[weak].set(network.depth[mover])
        parent = jnp.where(network.parent == mover, weak, jnp.where(network.parent == weak, mover, network.parent))
        cut = (jnp.arange(self.n_ltus) == mover)[:, None] & ~self.may_read(depth)
        ltus = self.reset(network.ltus, cut, 0.0)._replace(connections=network.ltus.connections & ~cut)
        return network._replace(ltus=ltus, depth=depth, parent=parent, utility=network.utility.at[weak].set(-1.0))

    # --- prune_units ---

    def prune_units(self, network: Network):
        """SEARCH: returns the LTUs with the lowest utility, which add_units replaces."""
        weakest = jnp.argsort(network.utility)[:round(self.replaced_fraction * self.n_ltus)]
        return network, jnp.zeros(self.n_ltus, bool).at[weakest].set(True)

    # --- add_units ---

    def add_units(self, network: Network, key: PRNGKeyArray, slots: Bool[Array, 'ltus'],
                  at_random: bool = False) -> Network:
        """NEW LTUs in `slots`: first their parents, then their connections, from the top depth down, so that an LTU
        whose parent is also new draws on the parent's new weights."""
        keys = jax.random.split(key, self.depths + 1)
        network = self.draw_parents(network, keys[0], slots)
        for depth, depth_key in zip(range(self.depths, 0, -1), keys[1:]):
            network = self.wire(network, depth_key, slots, slots & (network.depth == depth), at_random)
        return network

    def draw_parents(self, network: Network, key: PRNGKeyArray, slots: Bool[Array, 'ltus']) -> Network:
        """Each new LTU's parent: a layer drawn uniformly among those above the LTU's depth (the outputs are the top
        layer), then a unit of that layer drawn uniformly."""
        layer_key, unit_key = jax.random.split(key)
        layer = jax.random.randint(layer_key, (self.n_ltus, 1), network.depth[:, None] + 1, self.depths + 2)
        unit_layer = jnp.concatenate([network.depth, jnp.full(self.n_outputs, self.depths + 1)])
        scores = jnp.where(unit_layer == layer, jax.random.gumbel(unit_key, (self.n_ltus, len(unit_layer))), -jnp.inf)
        return network._replace(parent=jnp.where(slots, jnp.argmax(scores, 1), network.parent))

    def parent_weights(self, network: Network) -> Float[Array, 'ltus layer_inputs']:
        """Each LTU's shadow weight times its parent's weights on the layer inputs that the LTU may read (an output's
        weights on x are the linear learner's); 0 on the bias."""
        unit_weights = jnp.concatenate([network.ltus.weights * network.ltus.connections, network.outputs.weights])
        weights = network.shadow[:, None] * unit_weights[network.parent]
        return weights.at[:, -1].set(0.0) * self.may_read(network.depth)

    def wire(self, network: Network, key: PRNGKeyArray, removed: Bool[Array, 'ltus'], new: Bool[Array, 'ltus'],
             at_random: bool) -> Network:
        """The `new` LTUs read the bias and initial_fan_in layer inputs (at most as many as their parent weights),
        drawn without replacement in proportion to their parent weights squared (uniformly among those they may read
        if `at_random`). Their weights are LeCun uniform in size, with the signs of their parent weights where those
        are not 0, at the new-weight step size. Their output weights, statistics and gradient sums start fresh.
        Every LTU loses its connections from the `removed` LTUs, and every parent LTU reads its children."""
        draw_key, weight_key = jax.random.split(key)
        parent_weights = self.parent_weights(network)
        removed_inputs = jnp.zeros(self.n_layer_inputs, bool).at[self.ltu_activation_idxs].set(removed)
        chances = jnp.where(at_random, self.may_read(network.depth), parent_weights)
        chances = jnp.where(removed_inputs, 0.0, chances)[:, :-1]   # the bias is not drawn
        fan_in = jnp.minimum(self.initial_fan_in, (chances != 0).sum(1, keepdims=True))
        scores = jnp.log(chances ** 2) + jax.random.gumbel(draw_key, chances.shape)   # Gumbel top-k
        drawn = jnp.append(jnp.argsort(jnp.argsort(-scores)) < fan_in, jnp.zeros((self.n_ltus, 1), bool), axis=1)
        lecun = (jax.random.uniform(weight_key, drawn.shape, minval=-1.0, maxval=1.0)
                 * jnp.sqrt(3.0 / jnp.maximum(fan_in, 1)))
        weights = jnp.where(parent_weights != 0, jnp.abs(lecun) * jnp.sign(parent_weights), lecun) * drawn

        changed = new[:, None] | removed_inputs
        ltus = self.reset(network.ltus, changed, weights)
        step_sizes = jnp.where(new[:, None] & drawn, jnp.log(self.new_weight_step_size), ltus.optimizer_state.beta)
        connections = jnp.where(new[:, None], drawn.at[:, -1].set(True), ltus.connections & ~removed_inputs)
        ltus = ltus._replace(connections=connections, optimizer_state=ltus.optimizer_state._replace(beta=step_sizes))
        new_inputs = jnp.zeros(self.n_layer_inputs, bool).at[self.ltu_activation_idxs].set(new)
        network = network._replace(ltus=ltus, outputs=self.reset(network.outputs, new_inputs, 0.0),
                                   norm=network.norm.restart(new),
                                   gradient_sums=jnp.where(changed, 0.0, network.gradient_sums))
        return self.connect(network, self.parent_links(network, new))

    def parent_links(self, network: Network, new: Bool[Array, 'ltus']) -> Bool[Array, 'ltus layer_inputs']:
        """The connections that wire adds: every parent LTU reads its children."""
        return (self.shadow_weights(network)[:self.n_ltus] != 0) & ~network.ltus.connections

    def reset(self, layer: Layer, where: Bool[Array, 'units layer_inputs'], weights) -> Layer:
        """The weights at `where` become `weights`, with Autostep's initial step size and no traces."""
        state = layer.optimizer_state
        return layer._replace(weights=jnp.where(where, weights, layer.weights), optimizer_state=state._replace(
            beta=jnp.where(where, state.init_beta, state.beta), h=jnp.where(where, 0.0, state.h),
            v=jnp.where(where, 0.0, state.v)))


# --------------------------------------------------------------------------------------------------------------------
# Step 2: pruning and depth, from pruning_and_depth/
# --------------------------------------------------------------------------------------------------------------------

class PruneAndMove(UnitSearch):
    """Step 2: unit search under a budget, with connection pruning and with depths that follow the connections.

    `max_ltus` slots, each empty (depth 0) or holding an LTU. At step 0, `depths` depths of `width` LTUs. The number of
    LTUs changes with the room in the budget.

    prune_connections  PRUNE, every prune_period steps: each LTU stops reading every layer input whose weight changed
                       sign since the last PRUNE. Connections made since then, and the bias, stay.
    move_units         MOVE: each LTU moves down to one depth above the deepest LTU it reads (depth 1 if it reads only
                       x). This replaces SWAP.
    prune_units        SEARCH: removes the replaced_fraction of the LTUs with the lowest utility. Their slots and
                       the other empty slots become free.
    add_units          NEW LTUs in the free slots, while the budget has room for initial_fan_in + 1 connections each
                       (the + 1 for the parent's connection). A new LTU's parent is a unit of a random layer above
                       depth 1, the outputs included, and the LTU's depth is one below its parent's.
    """
    max_ltus: int = eqx.field(static=True, default=240)
    prune_period: int = eqx.field(static=True, default=10_000)            # steps between PRUNEs

    @property
    def n_ltus(self) -> int:
        return self.max_ltus

    def may_read(self, depth: Int[Array, 'ltus']) -> Bool[Array, 'ltus layer_inputs']:
        """As in UnitSearch, but never an empty slot."""
        exists = jnp.concatenate([jnp.ones(self.n_inputs, bool), depth > 0, jnp.ones(1, bool)])
        return super().may_read(depth) & exists[None]

    # --- init ---

    def init(self, key: PRNGKeyArray) -> Network:
        """The first depths * width slots hold new LTUs, as in UnitSearch. The others are empty."""
        filled = jnp.arange(self.n_ltus) < self.depths * self.width
        depth = jnp.where(filled, jnp.arange(self.n_ltus) // self.width + 1, 0)
        no_weights = jnp.zeros((self.n_ltus, self.n_layer_inputs))
        network = self.new_network(depth, no_weights, no_weights != 0,
                                   jnp.ones((self.n_outputs, self.n_layer_inputs), bool))
        return self.add_units(network, key, filled, at_random=True)

    # --- prune_connections ---

    def prune_connections(self, network: Network) -> Network:
        """PRUNE, then keep the signs for the next PRUNE (0 on the bias). Nothing between PRUNEs."""
        weight_signs = jnp.sign(network.ltus.weights)
        cut = network.ltus.connections & (network.signs != 0) & (weight_signs != network.signs)
        ltus = self.reset(network.ltus, cut, 0.0)._replace(connections=network.ltus.connections & ~cut)
        signs = (weight_signs * ltus.connections).at[:, -1].set(0.0)
        return select(network.step % self.prune_period == 0, network._replace(ltus=ltus, signs=signs), network)

    # --- move_units ---

    def move_units(self, network: Network) -> Network:
        """MOVE."""
        reads = network.ltus.connections[:, self.ltu_activation_idxs]
        deepest = jnp.max(jnp.where(reads, network.depth[None], 0), 1)
        return network._replace(depth=jnp.where(network.depth > 0, deepest + 1, 0))

    # --- prune_units ---

    def prune_units(self, network: Network):
        """SEARCH: returns every free slot."""
        exists = network.depth > 0
        rank = jnp.argsort(jnp.argsort(jnp.where(exists, network.utility, jnp.inf)))
        network = self.empty(network, exists & (rank < jnp.round(self.replaced_fraction * exists.sum())))
        return network, network.depth == 0

    def empty(self, network: Network, removed: Bool[Array, 'ltus']) -> Network:
        """The `removed` LTUs lose their connections in and out. Their children lose their parent."""
        removed_inputs = jnp.zeros(self.n_layer_inputs, bool).at[self.ltu_activation_idxs].set(removed)
        cut = removed[:, None] | removed_inputs[None]
        ltus = self.reset(network.ltus, cut, 0.0)._replace(connections=network.ltus.connections & ~cut)
        orphans = jnp.append(removed, jnp.zeros(self.n_outputs, bool))[network.parent]
        outputs = self.reset(network.outputs, jnp.broadcast_to(removed_inputs, network.outputs.weights.shape), 0.0)
        return network._replace(
            ltus=ltus, outputs=outputs,
            depth=jnp.where(removed, 0, network.depth), shadow=jnp.where(removed | orphans, 0.0, network.shadow),
            gradient_sums=jnp.where(cut, 0.0, network.gradient_sums), utility=jnp.where(removed, 0.0, network.utility),
            signs=jnp.where(cut, 0.0, network.signs))

    # --- add_units ---

    def add_units(self, network: Network, key: PRNGKeyArray, slots: Bool[Array, 'ltus'],
                  at_random: bool = False) -> Network:
        """NEW LTUs in the first free slots that fit in the budget."""
        room = self.budget - self.n_connections(network)
        new = slots & (jnp.cumsum(slots) <= room // (self.initial_fan_in + 1))
        return super().add_units(network, key, new, at_random)

    def draw_parents(self, network: Network, key: PRNGKeyArray, slots: Bool[Array, 'ltus']) -> Network:
        """Each new LTU's parent: a layer drawn uniformly among the layers with units above the LTU's depth (above
        depth 1 for an LTU with no depth yet), then a unit of that layer drawn by parent_chances. An LTU with no depth gets
        the depth one below its parent's layer. The shadow weight is +1 for even slots and -1 for odd slots."""
        layer_key, unit_key = jax.random.split(key)
        unit_layer = jnp.concatenate([network.depth, jnp.full(self.n_outputs, self.depths + 1)])
        layers = jnp.arange(self.depths + 2)
        has_units = (unit_layer[None] == layers[:, None]).any(1) & (layers > 1)
        above = layers[None] > network.depth[:, None]
        layer = jnp.argmax(jnp.where(has_units[None] & above, jax.random.gumbel(layer_key, above.shape), -jnp.inf), 1)
        log_chances = jnp.log(self.parent_chances(network))
        scores = jnp.where(unit_layer[None] == layer[:, None],
                           log_chances + jax.random.gumbel(unit_key, (self.n_ltus, len(unit_layer))), -jnp.inf)
        parity = jnp.where(jnp.arange(self.n_ltus) % 2 == 0, 1.0, -1.0)
        return network._replace(
            parent=jnp.where(slots, jnp.argmax(scores, 1), network.parent),
            depth=jnp.where(slots & (network.depth == 0), layer - 1, network.depth),
            shadow=jnp.where(slots, parity, network.shadow))

    def parent_chances(self, network: Network) -> Float[Array, 'ltus_then_outputs']:
        """The relative chance of each unit to be drawn as a parent, among the units of its layer: all equal."""
        return jnp.ones(self.n_ltus + self.n_outputs)

    def parent_links(self, network: Network, new: Bool[Array, 'ltus']) -> Bool[Array, 'ltus layer_inputs']:
        """Only the parent of a new LTU reads it, so that PRUNE can cut a parent's connection to its child."""
        new_inputs = jnp.zeros(self.n_layer_inputs, bool).at[self.ltu_activation_idxs].set(new)
        return super().parent_links(network, new) & new_inputs[None]



# --------------------------------------------------------------------------------------------------------------------
# Step 3: output prioritization, from output_prioritization/
# --------------------------------------------------------------------------------------------------------------------

class ErrorTraces(NamedTuple):
    """Sums over steps of each output's errors, with weights that decay with a fast and a slow time constant."""
    fast_absolute: Float[Array, 'outputs']       # |prediction - y|
    slow_absolute: Float[Array, 'outputs']
    slow_squared: Float[Array, 'outputs']        # (prediction - y)^2
    fast_weight: Float[Array, '']                # the sums of the weights
    slow_weight: Float[Array, '']
    weight_squares: Float[Array, '3']            # the sums of fast^2, slow^2 and fast * slow weights


class PrioritizedOutputs(PruneAndMove):
    """Step 3: a new LTU's parent output is drawn by the output's priority, the expected decrease in its error from
    one more new input.

    update_measures  also each output's mean absolute error, L fast and M slow. The fast time constant is the
                     unit_period, and the slow one the time that SEARCH takes to replace all LTUs.
    add_units        within the outputs, a new LTU's parent is drawn in proportion to P + mean(P), or uniformly if all
                     P are 0. P = (M - L) / M * L if M - L is more than gate standard errors, else 0. The priority of
                     the original rule also divides by the output's new inputs. Every output here reads every LTU, so
                     that count is the same for all outputs and has no effect on the draw.
    """
    gate: float = eqx.field(static=True, default=3.0)                     # in standard errors of M - L

    @property
    def decays(self) -> tuple[float, float]:
        """The factors by which the fast and slow sums decay at each step."""
        return 1 - 1 / self.unit_period, 1 - self.replaced_fraction / self.unit_period

    # --- init ---

    def new_error_traces(self) -> ErrorTraces:
        zeros = jnp.zeros(self.n_outputs)
        return ErrorTraces(zeros, zeros, zeros, jnp.zeros(()), jnp.zeros(()), jnp.zeros(3))

    # --- update_measures ---

    def update_measures(self, network: Network, pre_activation_gradients, layer_inputs) -> Network:
        network = super().update_measures(network, pre_activation_gradients, layer_inputs)
        errors = pre_activation_gradients[self.n_ltus:]   # prediction - y
        fast, slow = self.decays
        traces = network.error_traces
        return network._replace(error_traces=ErrorTraces(
            fast_absolute=fast * traces.fast_absolute + jnp.abs(errors),
            slow_absolute=slow * traces.slow_absolute + jnp.abs(errors),
            slow_squared=slow * traces.slow_squared + errors ** 2,
            fast_weight=fast * traces.fast_weight + 1, slow_weight=slow * traces.slow_weight + 1,
            weight_squares=jnp.array([fast ** 2, slow ** 2, fast * slow]) * traces.weight_squares + 1))

    # --- add_units ---

    def priority(self, network: Network) -> Float[Array, 'outputs']:
        """P for each output. The standard error of M - L is the std of the absolute errors times the root of the summed
        squared differences between the normalized fast and slow weights."""
        traces = network.error_traces
        fast_mean = traces.fast_absolute / traces.fast_weight
        slow_mean = traces.slow_absolute / traces.slow_weight
        fast_squares, slow_squares, products = traces.weight_squares
        spread = (fast_squares / traces.fast_weight ** 2 + slow_squares / traces.slow_weight ** 2
                  - 2 * products / (traces.fast_weight * traces.slow_weight))
        variance = traces.slow_squared / traces.slow_weight - slow_mean ** 2
        standard_error = jnp.sqrt(jnp.maximum(variance, 0.0) * jnp.maximum(spread, 0.0))
        progress = (slow_mean - fast_mean) / slow_mean * fast_mean
        return jnp.where(slow_mean - fast_mean > self.gate * standard_error, progress, 0.0)   # 0 before any step

    def parent_chances(self, network: Network) -> Float[Array, 'ltus_then_outputs']:
        priority = self.priority(network)
        output_chances = jnp.where(priority.sum() > 0, priority + priority.mean(), 1.0)
        return jnp.concatenate([jnp.ones(self.n_ltus), output_chances])


# --------------------------------------------------------------------------------------------------------------------
# Step 4: learning speed, from learning_speed/
# --------------------------------------------------------------------------------------------------------------------

class FastBias(PrioritizedOutputs):
    """Step 4: a new LTU's bias starts at the new-weight step size, as its input weights do, not at Autostep's initial
    step size.

    add_units  wire also gives each new LTU's bias new_weight_step_size.
    """

    def wire(self, network: Network, key: PRNGKeyArray, removed: Bool[Array, 'ltus'], new: Bool[Array, 'ltus'],
             at_random: bool) -> Network:
        network = super().wire(network, key, removed, new, at_random)
        return self.connect(network, new[:, None] & (jnp.arange(self.n_layer_inputs) == self.n_layer_inputs - 1))


SlotNetwork = NamedTuple('SlotNetwork', [
    *Network.__annotations__.items(),
    ('pool', jax.Array),        # Candidate and established links, excluding biases.
    ('signal', jax.Array), ('trend', jax.Array), ('age', jax.Array),
    ('noise', jax.Array), ('noise_weight', jax.Array), ('output_signs', jax.Array),
    ('linear_credit', jax.Array), ('child_credit', jax.Array), ('key', jax.Array),
])


class ConnectionSlots(FastBias):
    """Step 5. Redistribute freed slots by output priority. Each LTU has one parent and 50 input slots."""
    depths: int = eqx.field(static=True, default=1)
    pool_size: int = eqx.field(static=True, default=50)
    alpha: float = eqx.field(static=True, default=1 / 1_000)

    def __check_init__(self):
        if self.depths != 1 or not 0 < self.initial_fan_in <= self.pool_size <= self.n_inputs:
            raise ValueError('ConnectionSlots requires one depth and initial_fan_in <= pool_size <= n_inputs.')
        if self.budget is None or self.max_ltus < self.budget // (self.pool_size + 1):
            raise ValueError('Reserve enough LTU rows for the shared budget.')

    def init(self, key):
        depths = jnp.zeros(self.n_ltus, int)
        weights = jnp.zeros((self.n_ltus, self.n_layer_inputs))
        outputs = jnp.zeros((self.n_outputs, self.n_layer_inputs), bool).at[:, -1].set(True)
        base = self.new_network(depths, weights, weights != 0, outputs)
        zeros = jnp.zeros((self.n_ltus + self.n_outputs, self.n_layer_inputs))
        rows = jnp.zeros(len(zeros))
        credit = jnp.zeros(self.n_outputs)
        network = SlotNetwork(*base, zeros != 0, zeros, zeros, zeros, rows, rows,
                              jnp.zeros_like(outputs, dtype=float), credit, credit, key)
        return self.spend(network)

    def n_connections(self, network):
        return network.pool.sum()

    def update_measures(self, network, gradients, inputs):
        # Keep FastBias's priority traces. Its dense growth statistic is unused here.
        priority = super().update_measures(network, gradients, inputs).error_traces
        established = jnp.concatenate((network.ltus.connections, network.outputs.connections))
        candidate = network.pool & ~established
        error = gradients[:, None] * inputs - network.signal
        rate = self.alpha
        return network._replace(
            error_traces=priority,
            noise=network.noise + rate * (gradients**2 - network.noise),
            noise_weight=network.noise_weight + rate * (1 - network.noise_weight),
            signal=jnp.where(candidate, network.signal + rate * error, 0),
            trend=jnp.where(candidate, (1 - rate) * network.trend + rate * error, 0),
            age=jnp.where(candidate, 1 - (1 - rate)**2 * (1 - network.age), 0))

    @staticmethod
    def draw(key, allowed, count):
        """Uniform draw without replacement, separately for each row."""
        scores = jnp.where(allowed, jax.random.uniform(key, allowed.shape), -1.0)
        rank = jnp.argsort(jnp.argsort(-scores, axis=1), axis=1)
        return allowed & (rank < count)

    def parent_weights(self, network):
        weights = super().parent_weights(network)
        fallback = jnp.where(jnp.arange(self.n_layer_inputs) % 2 == 0, 1e-3, -1e-3)
        return jnp.where(weights == 0, fallback, weights) * network.pool[:self.n_ltus]

    def spend(self, network):
        allocate, linear, pool_key, wire_key, key = jax.random.split(network.key, 5)
        # Each unused slot goes to one output. Half-slot balances carry over exactly.
        free = self.budget - self.n_connections(network) - (
            network.linear_credit.sum() + network.child_credit.sum()).astype(int)
        chances = self.parent_chances(network)[self.n_ltus:]
        draws = jax.random.uniform(allocate, (self.budget,)) * chances.sum()
        recipients = jnp.minimum(jnp.searchsorted(jnp.cumsum(chances), draws), self.n_outputs - 1)
        granted = jnp.bincount(recipients, weights=(jnp.arange(self.budget) < free).astype(int),
                               length=self.n_outputs)
        linear_credit = network.linear_credit + granted / 2
        child_credit = network.child_credit + granted / 2

        # Sample only previously live LTUs here. Newborns get only their parent's link.
        sources = jnp.concatenate((jnp.ones(self.n_inputs, bool), network.depth > 0, jnp.array([False])))
        output_pool = network.pool[self.n_ltus:]
        added = self.draw(linear, sources & ~output_pool, jnp.floor(linear_credit)[:, None])
        output_pool = output_pool | added
        linear_credit -= added.sum(1)

        cost = self.pool_size + 1
        births = (child_credit // cost).astype(int)
        empty = network.depth == 0
        rank = jnp.cumsum(empty) - 1
        new = empty & (rank < births.sum())
        owner = jnp.minimum(jnp.searchsorted(jnp.cumsum(births), rank, side='right'), self.n_outputs - 1)
        owner_links = (jnp.arange(self.n_outputs)[:, None] == owner) & new
        output_pool = output_pool.at[:, self.ltu_activation_idxs].set(
            output_pool[:, self.ltu_activation_idxs] | owner_links)
        hidden_pool = network.pool[:self.n_ltus]
        allowed = jnp.broadcast_to(jnp.arange(self.n_layer_inputs) < self.n_inputs, hidden_pool.shape)
        hidden_pool = jnp.where(new[:, None], self.draw(pool_key, allowed, self.pool_size), hidden_pool)
        network = network._replace(
            pool=jnp.concatenate((hidden_pool, output_pool)), key=key, linear_credit=linear_credit,
            child_credit=child_credit - cost * owner_links.sum(1), depth=jnp.where(new, 1, network.depth),
            parent=jnp.where(new, self.n_ltus + owner, network.parent),
            shadow=jnp.where(new, jnp.where(jnp.arange(self.n_ltus) % 2 == 0, 1., -1.), network.shadow))
        return self.wire(network, wire_key, new, new, at_random=False)

    def release_children(self, network):
        """If a parent link is gone, transfer the shadow to the strongest established link or release the LTU."""
        pool = network.pool[self.n_ltus:, self.ltu_activation_idxs]
        slots = jnp.arange(self.n_ltus)
        lost = (network.depth > 0) & ~pool[jnp.maximum(network.parent - self.n_ltus, 0), slots]
        established = network.outputs.connections[:, self.ltu_activation_idxs]
        weights = network.outputs.weights[:, self.ltu_activation_idxs]
        owner = jnp.argmax(jnp.where(established, jnp.abs(weights), -jnp.inf), axis=0)
        transfer = lost & established.any(0)
        dead = lost & ~transfer
        network = network._replace(parent=jnp.where(transfer, self.n_ltus + owner, network.parent),
                                   shadow=jnp.where(transfer, jnp.sign(weights[owner, slots]), network.shadow))
        network = self.empty(network, dead)
        dead_sources = jnp.zeros(self.n_layer_inputs, bool).at[self.ltu_activation_idxs].set(dead)
        dead_rows = jnp.concatenate((dead, jnp.zeros(self.n_outputs, bool)))
        return network._replace(pool=network.pool & ~dead_rows[:, None] & ~dead_sources,
                                noise=jnp.where(dead_rows, 0, network.noise),
                                noise_weight=jnp.where(dead_rows, 0, network.noise_weight),
                                signs=jnp.where(dead[:, None], 0, network.signs),
                                output_signs=jnp.where(dead_sources, 0, network.output_signs))

    def change_connections(self, network):
        established = jnp.concatenate((network.ltus.connections, network.outputs.connections))
        tested = network.pool & ~established & (network.age >= 0.86)
        variance = network.noise / jnp.maximum(network.noise_weight, 1e-30)
        band = jnp.sqrt(self.alpha * variance[:, None] * network.age / 2)
        promote = tested & (jnp.abs(network.signal) > 4 * band)
        improving = network.trend * jnp.sign(network.signal) > band / jnp.sqrt(2)
        discard = tested & ~improving & (jnp.abs(network.signal) < band)
        # Keep a candidate if every input outside its LTU's pool already has a replacement slot.
        hidden_discards = discard[:self.n_ltus]
        can_replace = jnp.cumsum(hidden_discards, axis=1) <= self.n_inputs - self.pool_size
        discard = discard.at[:self.n_ltus].set(hidden_discards & can_replace)
        original = network.pool
        network = self.prune_connections(network)  # A cut LTU input stays in its pool as a candidate.
        network = self.connect(network, promote[:self.n_ltus])
        out = network.outputs
        check = network.step % self.prune_period == 0
        signs = jnp.sign(out.weights)
        cut = check & out.connections & (network.output_signs != 0) & (signs != network.output_signs)
        cut = cut.at[:, -1].set(False)
        added = promote[self.n_ltus:]
        out = self.reset(out, cut | added, 0.)
        out = out._replace(connections=(out.connections & ~cut) | added,
                           optimizer_state=out.optimizer_state._replace(
                               beta=jnp.where(added, jnp.log(self.new_weight_step_size), out.optimizer_state.beta)))
        pool = (original & ~discard).at[self.n_ltus:].set(original[self.n_ltus:] & ~discard[self.n_ltus:] & ~cut)
        draw_key, key = jax.random.split(network.key)
        available = (jnp.arange(self.n_layer_inputs) < self.n_inputs) & ~original[:self.n_ltus]
        refill = self.draw(draw_key, available, discard[:self.n_ltus].sum(1, keepdims=True))
        pool = pool.at[:self.n_ltus].set(pool[:self.n_ltus] | refill)
        network = self.release_children(network._replace(
            outputs=out, pool=pool, key=key,
            output_signs=jnp.where(check, signs * out.connections, network.output_signs)))
        # Clear the old evidence before an empty physical slot can acquire a new source.
        keep = original & network.pool & ~promote
        network = network._replace(signal=jnp.where(keep, network.signal, 0),
                                   trend=jnp.where(keep, network.trend, 0), age=jnp.where(keep, network.age, 0))
        return self.spend(network)

    def change_units(self, network, key):
        return network, jnp.zeros(self.n_ltus, bool)  # Births occur during change_connections.

    def run(self, problem, key, steps):
        mse, records, network = super().run(problem, key, steps)
        return mse, dict(ltus=records['ltus'], connections=records['connections']), network
