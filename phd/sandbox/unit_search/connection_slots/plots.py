"""Plots of the candidate records of algorithms.ImprovementTest."""

import matplotlib.pyplot as plt
import numpy as np

from phd.sandbox.unit_search.connection_slots.algorithms import EVENTS, N_AGE_BINS

COLORS = ['tab:green', 'tab:orange', 'tab:purple', 'tab:brown']


def candidate_methods(records):
    return {label: method_records for label, method_records in records.items() if 'event_ages' in method_records}


def plot_candidates(records, title, connection_period=1_000):
    """For each method with candidate records: the shared step size, and the numbers of candidate and established
    LTUs, mean over seeds, against steps."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    for (label, method_records), color in zip(candidate_methods(records).items(), COLORS):
        for ax, name in zip(axes, ['step_size', 'candidates', 'established']):
            values = method_records[name]
            steps = (np.arange(values.shape[1]) + 1) * connection_period
            ax.plot(steps / 1000, values.mean(0), color=color, lw=1, label=label)
    for ax, name in zip(axes, ['shared step size α', 'candidate LTUs', 'established LTUs']):
        ax.set(xlabel='step (thousands)', ylabel=f'{name} (mean over seeds)')
        ax.grid(alpha=0.4)
    axes[0].set_yscale('log')
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.show()


def plot_event_ages(records, title):
    """For each kind of event, the number of events per seed in each age bin, and a printout of the counts and mean
    ages."""
    edges = 2.0 ** np.arange(N_AGE_BINS + 1) - 1   # bin k holds ages in [2^k - 1, 2^(k+1) - 1)
    fig, axes = plt.subplots(1, len(EVENTS), figsize=(18, 4), sharex=True, layout='constrained')
    for (label, method_records), color in zip(candidate_methods(records).items(), COLORS):
        counts = method_records['event_ages'].mean(0)                    # (kind, bin), per seed
        totals = method_records['event_ages'].sum((0, 2))
        means = method_records['event_age_sums'].sum(0) / np.maximum(totals, 1)
        per_seed = counts.sum(1)
        print(f'{label}: per seed, {per_seed[0]:.0f} candidates pruned (mean age {means[0]:.0f} steps), '
              f'{per_seed[1]:.0f} promoted (mean age {means[1]:.0f}); of the promoted LTUs, {per_seed[2]:.0f} removed '
              f'by the sign rule (mean {means[2]:.0f} steps after promotion) and {per_seed[3]:.0f} by prune_units '
              f'(mean {means[3]:.0f})')
        for ax, kind_counts in zip(axes, counts):
            ax.stairs(kind_counts, edges + 1, color=color, label=label)
    for ax, event in zip(axes, EVENTS):
        ax.set(xscale='log', xlabel='age + 1 (steps)', title=event)
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.4)
    axes[0].set_ylabel('events per seed')
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.show()


def plot_signal_trajectories(records, title, seed=0, n_ltus=30, connection_period=1_000):
    """For each method, the first `n_ltus` promoted LTUs of one seed: |signal| / band of the candidate link at the end
    of each connection period, from creation until promotion, against its age. The dotted lines are confidence (1)
    and promote_confidence (3)."""
    methods = candidate_methods(records)
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4), sharey=True, layout='constrained')
    for ax, (label, method_records) in zip(np.atleast_1d(axes), methods.items()):
        created = method_records['created'][seed]                        # (period, slot)
        is_candidate = method_records['is_candidate'][seed]
        ratio = np.abs(method_records['signal'][seed]) / np.maximum(method_records['band'][seed], 1e-30)
        steps = (np.arange(len(created)) + 1) * connection_period
        periods, slots = np.nonzero(method_records['is_established'][seed])
        promoted = sorted({(created[p, s], s) for p, s in zip(periods, slots)})[:n_ltus]
        for creation, slot in promoted:
            alive = is_candidate[:, slot] & (created[:, slot] == creation)
            ax.plot((steps[alive] - creation) / 1000, ratio[alive, slot], lw=1, marker='.', ms=3)
        for level in (1, 3):
            ax.axhline(level, color='black', ls=':', lw=1)
        ax.set(xlabel='age of the candidate (thousand steps)', title=label)
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.4)
    np.atleast_1d(axes)[0].set_ylabel('|signal| / band')
    fig.suptitle(title)
    plt.show()
