"""The candidate test of algorithm/5_connection_slots.ipynb (NoScheduledReplacement), the same test with each
candidate updated as a weight outside the prediction (WeightCandidates), and the band test for established weights in
place of the sign prune (BandPruning)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from equinox.internal import unvmap_any

from phd.sandbox.unit_search.algorithm import algorithms

ALPHA = 1 / 1_000
CHECK_PERIOD = round(1 / ALPHA)
OUTPUT_SLOTS = 100
POOL_SIZE = 100


class FixedWidthFastBias(algorithms.FastBias):
    def add_units(self, net, key, slots, at_random=False):
        # Refill all vacant LTUs. The fixed width is the only limit on unit count.
        return algorithms.UnitSearch.add_units(self, net, key, slots, at_random)


PoolNetwork = NamedTuple('PoolNetwork', [
    *algorithms.Network.__annotations__.items(),
    ('sources', jax.Array), ('signal', jax.Array), ('trend', jax.Array), ('age', jax.Array),
    ('noise', jax.Array), ('noise_weight', jax.Array), ('key', jax.Array),
])


def refill_input_slots(sources, discard, draw, n_sources, excluded=False):
    row = jnp.arange(len(sources))[:, None]
    occupied = jnp.zeros((len(sources), n_sources), bool).at[row, sources].set(True)
    scores = jax.random.uniform(draw, occupied.shape)
    fresh = jax.lax.top_k(jnp.where(occupied | excluded, -1., scores), sources.shape[1])[1]
    index = jnp.maximum(jnp.cumsum(discard, axis=1) - 1, 0)
    return jnp.where(discard, fresh[row, index], sources)


def candidate_test(candidate, sample, squares, variance, signal, trend, age, check):
    # sample is delta * x and squares is x². The candidate is a weight with the fixed step size ALPHA.
    error = sample - signal * squares
    signal = jnp.where(candidate, signal + ALPHA * error, 0)
    trend = jnp.where(candidate, jnp.maximum(1 - ALPHA * squares, 0) * trend + ALPHA * error, 0)
    age = jnp.where(candidate, 1 - (1 - ALPHA * squares)**2 * (1 - age), 0)
    band = jnp.sqrt(ALPHA * variance * age / 2)

    due = check & candidate
    promote = due & (jnp.abs(signal) > 4 * band)
    improving = trend * jnp.sign(signal) > band / jnp.sqrt(2)
    discard = due & ~improving & (jnp.abs(signal) < band)
    return signal, trend, age, promote, discard


def test_input_pool(state, connections, delta, inputs, squares, n_inputs, replace, check, excluded=False):
    """Test the slots of each row, then return the new pool state and promoted links."""
    row = jnp.arange(len(delta))[:, None]
    candidate = ~connections[row, state.sources]
    noise = state.noise + ALPHA * (delta**2 - state.noise)
    noise_weight = state.noise_weight + ALPHA * (1 - state.noise_weight)
    signal, trend, age, promote, discard = candidate_test(
        candidate, delta[:, None] * inputs[state.sources], squares[state.sources], (noise / noise_weight)[:, None],
        state.signal, state.trend, state.age, check)
    discard = replace & discard
    links = jnp.zeros_like(connections).at[row, state.sources].set(promote)

    draw, key = jax.random.split(state.key)
    sources = jax.lax.cond(discard.any(),
                           lambda ids: refill_input_slots(ids, discard, draw, n_inputs, excluded),
                           lambda ids: ids, state.sources)
    keep = candidate & ~promote & ~discard
    state = state._replace(sources=sources, signal=jnp.where(keep, signal, 0),
                           trend=jnp.where(keep, trend, 0), age=jnp.where(keep, age, 0),
                           noise=noise, noise_weight=noise_weight, key=key)
    return state, links


class InputSlotPool(FixedWidthFastBias):
    slots: int = POOL_SIZE  # search slots of each LTU and each output
    def check_candidates(self, net):
        return net.step % CHECK_PERIOD == 0

    def squared_inputs(self, inputs):
        return jnp.ones_like(inputs)  # The rule of notebook 5 treats every x² as 1.

    def new_network(self, depth, ltu_weights, ltu_connections, output_connections):
        net = super().new_network(depth, ltu_weights, ltu_connections, output_connections)
        slots = jnp.zeros((self.n_ltus, self.slots))
        rows = jnp.zeros(self.n_ltus)
        return PoolNetwork(*net, slots.astype(int), slots, slots, slots, rows, rows, jax.random.PRNGKey(0))

    def init(self, key):
        return super().init(key)._replace(key=jax.random.fold_in(key, 1))

    def wire(self, net, key, removed, new, at_random):
        net = super().wire(net, key, removed, new, at_random)
        # Keep FastBias's initial connections, then fill the pool with distinct random candidates.
        established = net.ltus.connections[:, :self.n_inputs]
        scores = jax.random.uniform(jax.random.fold_in(key, 1), established.shape)
        sources = jax.lax.top_k(scores + 2 * established, self.slots)[1]
        return net._replace(sources=jnp.where(new[:, None], sources, net.sources),
                            signal=jnp.where(new[:, None], 0, net.signal),
                            trend=jnp.where(new[:, None], 0, net.trend),
                            age=jnp.where(new[:, None], 0, net.age),
                            noise=jnp.where(new, 0, net.noise), noise_weight=jnp.where(new, 0, net.noise_weight))

    def update_measures(self, net, gradients, inputs):
        # Inherit unit utility and output priority. Only the occupied slots need input statistics.
        measured = super().update_measures(net, gradients, inputs)
        net = net._replace(utility=measured.utility, error_traces=measured.error_traces)
        net, links = test_input_pool(net, net.ltus.connections, gradients[:self.n_ltus],
                                     inputs, self.squared_inputs(inputs), self.n_inputs, replace=True,
                                     check=self.check_candidates(net))
        return self.connect(net, links)

    def add_connections(self, net):
        return net  # The weight update handles decisions on check steps.
OutputPoolState = NamedTuple('OutputPoolState', [
    ('sources', jax.Array), ('signal', jax.Array), ('trend', jax.Array), ('age', jax.Array),
    ('noise', jax.Array), ('noise_weight', jax.Array), ('key', jax.Array),
])
OutputPoolNetwork = NamedTuple('OutputPoolNetwork', [
    *PoolNetwork.__annotations__.items(), ('output_pool', OutputPoolState), ('output_signs', jax.Array),
])


class OutputInputPool(InputSlotPool):
    replace_candidates: bool = True

    def new_network(self, depth, weights, hidden_links, output_links):
        # Raw inputs start as candidates. Every output keeps its bias and every LTU link.
        output_links = output_links.at[:, :self.n_inputs].set(False)
        net = super().new_network(depth, weights, hidden_links, output_links)
        zeros = jnp.zeros((self.n_outputs, self.slots))
        rows = jnp.zeros(self.n_outputs)
        pool = OutputPoolState(zeros.astype(int), zeros, zeros, zeros, rows, rows, jax.random.PRNGKey(0))
        return OutputPoolNetwork(*net, pool, jnp.zeros((self.n_outputs, self.n_inputs)))

    def init(self, key):
        net = super().init(key)
        draw, refill = jax.random.split(jax.random.fold_in(key, 2))
        scores = jax.random.uniform(draw, (self.n_outputs, self.n_inputs))
        sources = jax.lax.top_k(scores, self.slots)[1]
        return net._replace(output_pool=net.output_pool._replace(sources=sources, key=refill))

    def excluded_sources(self, net):
        return False  # All raw inputs are eligible.

    def update_measures(self, net, gradients, inputs):
        net = super().update_measures(net, gradients, inputs)
        outputs = net.outputs
        pool, promote = test_input_pool(net.output_pool, outputs.connections, gradients[self.n_ltus:],
                                        inputs, self.squared_inputs(inputs), net.output_signs.shape[1],
                                        replace=self.replace_candidates,
                                        check=self.check_candidates(net), excluded=self.excluded_sources(net))
        beta = jnp.where(promote, jnp.log(self.new_weight_step_size), outputs.optimizer_state.beta)
        outputs = outputs._replace(connections=outputs.connections | promote,
                                   weights=jnp.where(promote, 0, outputs.weights),
                                   optimizer_state=outputs.optimizer_state._replace(beta=beta))
        return net._replace(outputs=outputs, output_pool=pool)

    def prune_connections(self, net):
        net = super().prune_connections(net)
        outputs = net.outputs
        n_sources = net.output_signs.shape[1]
        signs = jnp.sign(outputs.weights[:, :n_sources])
        check = net.step % self.prune_period == 0
        cut = check & (net.output_signs != 0) & (signs != net.output_signs) & jnp.logical_not(self.excluded_sources(net))
        cut = jnp.zeros_like(outputs.connections).at[:, :n_sources].set(cut)
        outputs = self.reset(outputs, cut, 0.)._replace(connections=outputs.connections & ~cut)
        return net._replace(outputs=outputs, output_signs=jnp.where(
            check, signs * outputs.connections[:, :n_sources], net.output_signs))
class ParentOnlyAtBirth(OutputInputPool):
    def new_network(self, depth, weights, hidden_links, output_links):
        net = super().new_network(depth, weights, hidden_links, output_links)
        return net._replace(output_signs=jnp.zeros((self.n_outputs, self.n_inputs + self.n_ltus)))

    def excluded_sources(self, net):
        parent_links = (self.n_ltus + jnp.arange(self.n_outputs)[:, None]) == net.parent
        unavailable = parent_links | (net.depth == 0)
        return jnp.pad(unavailable, ((0, 0), (self.n_inputs, 0)))

    def wire(self, net, key, removed, new, at_random):
        net = super().wire(net, key, removed, new, at_random)
        parents = (self.n_ltus + jnp.arange(self.n_outputs)[:, None]) == net.parent
        outputs = net.outputs
        links = outputs.connections.at[:, self.ltu_activation_idxs].set(
            jnp.where(new, parents, outputs.connections[:, self.ltu_activation_idxs]))
        # A recycled LTU index represents a new source. Drop its old links and candidate evidence.
        renewed = jnp.pad(new, (self.n_inputs, 0))
        pool = net.output_pool
        stale = renewed[pool.sources]
        draw = jax.random.fold_in(key, 2)
        sources = refill_input_slots(pool.sources, stale, draw, len(renewed),
                                     self.excluded_sources(net) | renewed)
        pool = pool._replace(sources=sources, signal=jnp.where(stale, 0., pool.signal),
                             trend=jnp.where(stale, 0., pool.trend), age=jnp.where(stale, 0., pool.age))
        return net._replace(outputs=outputs._replace(connections=links), output_pool=pool,
                            output_signs=jnp.where(renewed, 0., net.output_signs))
ChildTrialNetwork = NamedTuple('ChildTrialNetwork', [
    *OutputPoolNetwork.__annotations__.items(),
    ('child_signal', jax.Array), ('child_trend', jax.Array), ('child_age', jax.Array),
])


class ChildTrial(ParentOnlyAtBirth):
    parent_promotion_rate: float = 0.03

    def new_network(self, *args):
        net = super().new_network(*args)
        zeros = jnp.zeros(self.n_ltus)
        return ChildTrialNetwork(*net, zeros, zeros, zeros)

    def wire(self, net, key, removed, new, at_random):
        net = super().wire(net, key, removed, new, at_random)
        # The parent keeps its shadow weight. Its forward link starts as a candidate.
        links = net.outputs.connections.at[:, self.ltu_activation_idxs].set(
            net.outputs.connections[:, self.ltu_activation_idxs] & ~new)
        return net._replace(outputs=net.outputs._replace(connections=links),
                            child_signal=jnp.where(new, 0, net.child_signal),
                            child_trend=jnp.where(new, 0, net.child_trend),
                            child_age=jnp.where(new, 0, net.child_age))

    def update_measures(self, net, gradients, inputs):
        net = super().update_measures(net, gradients, inputs)
        parent = net.parent - self.n_ltus
        source = self.n_inputs + jnp.arange(self.n_ltus)
        candidate = ~net.outputs.connections[parent, source]
        pool = net.output_pool
        variance = pool.noise[parent] / pool.noise_weight[parent]
        signal, trend, age, promote, discard = candidate_test(
            candidate, gradients[net.parent] * inputs[source], self.squared_inputs(inputs)[source], variance,
            net.child_signal, net.child_trend, net.child_age, self.check_candidates(net))
        out = net.outputs
        beta = out.optimizer_state.beta
        beta = beta.at[parent, source].set(jnp.where(promote, jnp.log(self.parent_promotion_rate), beta[parent, source]))
        links = out.connections.at[parent, source].set(~candidate | promote)
        net = net._replace(outputs=out._replace(connections=links, optimizer_state=out.optimizer_state._replace(beta=beta)),
                           child_signal=signal, child_trend=trend, child_age=age)
        return self.release(net, discard)

    def prune_connections(self, net):
        before = net
        parent = net.parent - self.n_ltus
        source = self.n_inputs + jnp.arange(self.n_ltus)
        previous = net.output_signs[parent, source]
        signs = jnp.sign(net.outputs.weights[parent, source])
        cut = ((net.step % self.prune_period == 0) & net.outputs.connections[parent, source]
               & (previous != 0) & (signs != previous))
        net = super().prune_connections(net)
        mask = jnp.zeros_like(net.outputs.connections).at[parent, source].set(cut)
        out = self.reset(net.outputs, mask, 0.)
        net = net._replace(outputs=out._replace(connections=out.connections & ~mask),
                           output_signs=jnp.where(mask[:, :-1], 0, net.output_signs))
        net = self.release(net, cut)
        return jax.lax.cond(net.step % self.prune_period == 0, lambda n: self.refill_cut(n, before), lambda n: n, net)

    def refill_cut(self, net, before):
        # A pruned connection frees its slot. The slot gets a new source with fresh statistics.
        def refill(state, old, active_before, active_after, count, excluded=False):
            rows = jnp.arange(len(state.sources))[:, None]
            cut = (state.sources == old.sources) & active_before[rows, old.sources] & ~active_after[rows, state.sources]
            draw, key = jax.random.split(state.key)
            sources = refill_input_slots(state.sources, cut, draw, count, excluded)
            fresh = lambda values: jnp.where(cut, 0., values)
            return state._replace(sources=sources, signal=fresh(state.signal), trend=fresh(state.trend),
                                  age=fresh(state.age), key=key)

        net = refill(net, before, before.ltus.connections, net.ltus.connections, self.n_inputs)
        pool = refill(net.output_pool, before.output_pool, before.outputs.connections, net.outputs.connections,
                      self.n_inputs + self.n_ltus, self.excluded_sources(net))
        return net._replace(output_pool=pool)

    def release(self, net, lost):
        # Skip the ownership search and rewiring when all seeds keep their parents.
        return jax.lax.cond(unvmap_any(lost), lambda n: self.transfer_or_replace(n, lost), lambda n: n, net)

    def transfer_or_replace(self, net, lost):
        links = net.outputs.connections[:, self.ltu_activation_idxs]
        weights = net.outputs.weights[:, self.ltu_activation_idxs]
        owner = jnp.argmax(jnp.where(links, jnp.abs(weights), -jnp.inf), axis=0)
        transfer = lost & links.any(0)
        dead = lost & ~transfer
        child = jnp.arange(self.n_ltus)
        net = net._replace(parent=jnp.where(transfer, self.n_ltus + owner, net.parent),
                           shadow=jnp.where(transfer, jnp.sign(weights[owner, child]), net.shadow))

        # The adopted link now occupies the parent slot. Refill its former search slot.
        pool = net.output_pool
        adopted = jnp.zeros_like(net.output_signs, dtype=bool).at[owner, self.n_inputs + child].set(transfer)
        free = adopted[jnp.arange(self.n_outputs)[:, None], pool.sources]
        draw, birth, key = jax.random.split(pool.key, 3)
        sources = refill_input_slots(pool.sources, free, draw, adopted.shape[1], self.excluded_sources(net))
        pool = pool._replace(sources=sources, signal=jnp.where(free, 0, pool.signal),
                             trend=jnp.where(free, 0, pool.trend), age=jnp.where(free, 0, pool.age), key=key)
        net = net._replace(output_pool=pool)
        return self.add_units(self.empty(net, dead), birth, dead)
class NoScheduledReplacement(ChildTrial):
    prune_units = algorithms.Algorithm.prune_units  # Select no LTUs at the scheduled check.


class WeightCandidates(NoScheduledReplacement):
    def squared_inputs(self, inputs):
        return inputs**2


BandNetwork = NamedTuple('BandNetwork', [
    *ChildTrialNetwork.__annotations__.items(), ('ltu_age', jax.Array), ('output_age', jax.Array),
])


class BandPruning(WeightCandidates):
    """Established weights get the band test of the candidates, with their own step sizes, in place of the sign
    prune. They cannot be promoted, and the bias is never tested."""

    def new_network(self, *args):
        net = super().new_network(*args)
        return BandNetwork(*net, jnp.zeros_like(net.ltus.weights), jnp.zeros_like(net.outputs.weights))

    def wire(self, net, key, removed, new, at_random):
        net = super().wire(net, key, removed, new, at_random)
        column = jnp.pad(new, (self.n_inputs, 1))
        return net._replace(ltu_age=jnp.where(new[:, None], 0., net.ltu_age),
                            output_age=jnp.where(column, 0., net.output_age))

    def update_measures(self, net, gradients, inputs):
        net = super().update_measures(net, gradients, inputs)

        def mature(layer, age):
            decay = jnp.maximum(1 - jnp.exp(layer.optimizer_state.beta) * inputs**2, 0)
            return jnp.where(layer.connections, 1 - decay**2 * (1 - age), 0.)

        return net._replace(ltu_age=mature(net.ltus, net.ltu_age), output_age=mature(net.outputs, net.output_age))

    def prune_connections(self, net):
        before = net
        check = self.check_candidates(net)

        def weak(layer, age, noise):
            band = jnp.sqrt(jnp.exp(layer.optimizer_state.beta) * noise[:, None] * age / 2)
            # Autostep's h sums -alpha * dL/dw, the recent changes of w with the opposite sign.
            improving = -layer.optimizer_state.h * jnp.sign(layer.weights) > band / jnp.sqrt(2)
            return (check & layer.connections & (jnp.abs(layer.weights) < band) & ~improving).at[:, -1].set(False)

        pool = net.output_pool
        ltu_cut = weak(net.ltus, net.ltu_age, net.noise / net.noise_weight)
        output_cut = weak(net.outputs, net.output_age, pool.noise / pool.noise_weight)
        net = net._replace(
            ltus=self.reset(net.ltus, ltu_cut, 0.)._replace(connections=net.ltus.connections & ~ltu_cut),
            outputs=self.reset(net.outputs, output_cut, 0.)._replace(connections=net.outputs.connections & ~output_cut))
        lost = output_cut[net.parent - self.n_ltus, self.n_inputs + jnp.arange(self.n_ltus)]
        return self.refill_cut(self.release(net, lost), before)
