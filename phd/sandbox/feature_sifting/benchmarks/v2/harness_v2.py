"""Benchmark harness v2: runs the full grid of each method's sweep values on the five sifting problems and plots them.

The grid is every combination of the values in a method's `sweep`; the hyperparameters outside the sweep stay at their
defaults. Every config runs with the same seeds. The runs, the problems, the score and the cache are those of
../v1/harness.py.

A method is scored at one config for all problems: the config with the best mean score over problems. The gap is that
score minus the mean over problems of the best score on each problem, so it is the score the method loses because one
config must serve all problems (higher is worse).
"""

import itertools
import os
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v1'))
from harness import (COLORS, N_BINS, PROBLEM_MARKERS, PROBLEMS, n_signals, normalized_score, plot_sensitivity_line,
                     problem_grid, rmse_floor, run, score, value_label, zero_rmse)


@dataclass
class Results:
    methods: list
    n_steps: int
    n_seeds: int
    configs: dict   # method name: the grid, a list of hyperparameter dicts
    mse: dict       # method name: {problem: MSE per window, shape (configs, seeds, N_BINS)}
    found: dict     # method name: {problem: features found per window, shape (configs, seeds, N_BINS)}


def grid(method):
    names = list(method.sweep)
    return [{**method.defaults, **dict(zip(names, values))} for values in itertools.product(*method.sweep.values())]


def compute(methods, n_steps=400_000, n_seeds=5):
    """Runs every config of every method's grid on every problem, or loads the cached runs."""
    configs, mse, found = {}, {}, {}
    for method in methods:
        configs[method.name] = grid(method)
        mse[method.name], found[method.name] = {}, {}
        for problem in PROBLEMS:
            runs = run(method, configs[method.name], problem, n_steps, n_seeds)
            mse[method.name][problem] = np.stack([window_mse for window_mse, _ in runs])
            found[method.name][problem] = np.stack([window_found for _, window_found in runs])
    return Results(methods, n_steps, n_seeds, configs, mse, found)


def rmse_table(results, name):
    """RMSE (mean over seeds, see harness.score) of each config on each problem, shape (problems, configs)."""
    return np.array([[score(window_mse, stationary).mean() for window_mse in results.mse[name][problem]]
                     for problem, (_, _, stationary) in PROBLEMS.items()])


def score_table(results, name):
    """(RMSE - floor) / (zero RMSE - floor) of each config on each problem, shape (problems, configs). NaN is inf."""
    scores = [normalized_score(row, problem) for problem, row in zip(PROBLEMS, rmse_table(results, name))]
    return np.nan_to_num(scores, nan=np.inf)


def best_config(results, name):
    """Index of the config with the best mean score over problems."""
    return int(np.argmin(score_table(results, name).mean(axis=0)))


def plot_curves(results, values, title, ylabel, reference):
    """One panel per problem, one line per method at its best config, and a dotted line at reference(problem)."""
    fig, axes, legend_ax = problem_grid(f'{title} | Best Hyperparameters on Average | {results.n_seeds} seeds')
    steps = (np.arange(N_BINS) + 0.5) * results.n_steps / N_BINS   # window centers
    for ax, problem in zip(axes, PROBLEMS):
        ax.axhline(reference(problem), color='black', linestyle=':')
        for method, color in zip(results.methods, COLORS):
            ax.plot(steps, values(method.name, problem).mean(axis=0), color=color, label=method.name)
        ax.set_xlabel('Step')
        ax.set_ylabel(ylabel)
    legend_ax.axis('off')
    legend_ax.legend(*axes[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout()
    plt.show()


def plot_learning_curves(results):
    """RMSE per window at each method's best config, with the RMSE floor dotted. RMSE above twice zero_rmse is drawn at
    that limit."""
    def rmse(name, problem):
        top = 2 * zero_rmse(problem)
        return np.nan_to_num(np.minimum(np.sqrt(results.mse[name][problem][best_config(results, name)]), top), nan=top)
    plot_curves(results, rmse, 'Learning Curves', 'RMSE', rmse_floor)


def plot_features_found(results):
    """Features found per window (see harness.features_found) at each method's best config, with the number of signals
    dotted."""
    plot_curves(results, lambda name, problem: results.found[name][problem][best_config(results, name)],
                'Features Found', 'Features found', n_signals)


def plot_sensitivity(results, normalized_regret=False):
    """Set normalized_regret=True to use the leaderboard score instead of RMSE.

    One figure per method with a sweep: one panel per swept hyperparameter, one line per problem (own marker,
    dashed if nonstationary). Each point is the best RMSE on that problem over the configs with that value of the swept
    hyperparameter. A larger black-edged point marks the value of the best config on average, and a hollow point a
    value whose RMSE is above twice zero_rmse (drawn at that limit)."""
    for method, color in zip(results.methods, COLORS):
        if not method.sweep:
            continue
        configs = results.configs[method.name]
        table = np.nan_to_num(rmse_table(results, method.name), nan=np.inf)
        best = configs[best_config(results, method.name)]
        n_cols = min(3, len(method.sweep))
        n_rows = -(-len(method.sweep) // n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)
        fig.suptitle(f'Sensitivity, Other Hyperparameters at Their Best | {method.name} | {results.n_seeds} seeds',
                     fontsize=14)
        for ax in axes.ravel()[len(method.sweep):]:
            ax.axis('off')
        for ax, (hparam, values) in zip(axes.ravel(), method.sweep.items()):
            values = sorted(values)
            positions = np.arange(len(values))
            best_idx = values.index(best[hparam])
            for problem, row, marker in zip(PROBLEMS, table, PROBLEM_MARKERS):
                rmse = np.array([min(r for r, config in zip(row, configs) if config[hparam] == value)
                                 for value in values])
                plot_sensitivity_line(ax, problem, rmse, color, marker, best_idx, normalized_regret)
            ax.set_xticks(positions, [value_label(v) for v in values])
            ax.set_xlabel(hparam)
            ax.grid(True, alpha=0.4)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        plt.show()


def leaderboard(results):
    """Prints the methods ranked by their mean score over problems at their best config on average (lower is better),
    and the gap to the mean of the best score on each problem (lower is better)."""
    rows = {}
    for method in results.methods:
        table = score_table(results, method.name)
        overall = table.mean(axis=0).min()
        rows[method.name] = (overall, overall - table.min(axis=1).mean())
    width = max(len(name) for name in rows)
    print(f'Rank  {"Method":<{width}}  Score    Gap')
    for rank, name in enumerate(sorted(rows, key=lambda name: rows[name][0]), 1):
        print(f'{rank:>4}  {name:<{width}}  {rows[name][0]:.3f}  {rows[name][1]:.3f}')
