"""Benchmark harness: runs feature-sifting methods on the five sifting problems and plots them.

A method is an `eqx.Module` with
- `init(hparams, n_features, key) -> method`
- `step(x, y) -> (method, squared_error)`
- a `prune_mask` field: the slots the task redraws on the next step.

Results are cached in `results/`, keyed by the method's name and source code, its hyperparameters, the problem,
the number of steps and the number of seeds.

The leaderboard scores a method on each problem as (RMSE - floor) / (mean tracker RMSE - floor): 0 at the RMSE floor
(the target noise std) and 1 at the best step size of a predictor that only tracks the target mean.
"""

import hashlib
import inspect
import json
import os
from dataclasses import dataclass, field

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from phd.jax_core.tasks.feature_sifting import (
    CleanOrNoiseSiftingTask, FeatureSiftingTask, FlippingCleanOrNoiseTask, MaturingCleanOrNoiseTask,
    MaturingFlippingCorruptedTask,
)
from phd.jax_core.utils import tree_replace

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
N_BINS = 100            # learning curves are means over N_BINS equal windows
FINAL_FRACTION = 0.1    # nonstationary problems are scored on the last 10% of steps

# name: (task class, task arguments, stationary)
PROBLEMS = {
    'Corrupted signal': (FeatureSiftingTask, {}, True),
    'Clean or noise': (CleanOrNoiseSiftingTask, {'clean_prob': 0.01}, True),
    'Maturing clean or noise': (MaturingCleanOrNoiseTask, {}, True),
    'Flipping clean or noise': (FlippingCleanOrNoiseTask, {}, False),
    'Maturing flipping corrupted': (MaturingFlippingCorruptedTask, {}, False),
}
COLORS = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:olive',
          'tab:cyan', 'tab:gray']
PROBLEM_MARKERS = ['o', 's', 'D', 'v', 'P']
MEAN_TRACKER_STEP_SIZES = [2.0 ** e for e in range(-16, -1, 2)]   # the leaderboard uses the best one per problem


@dataclass
class Method:
    name: str
    cls: type
    defaults: dict                              # default hyperparameters
    sweep: dict = field(default_factory=dict)   # hyperparameter: values; each one is swept with the rest at default


def method_source(cls):
    """Source code of every function the method defines or inherits from a class above eqx.Module."""
    sources = []
    for c in cls.__mro__[:cls.__mro__.index(eqx.Module)]:
        for value in vars(c).values():
            function = getattr(value, '__func__', value)
            try:
                sources.append(inspect.getsource(function))
            except (TypeError, OSError):    # not a function, or generated code such as the dataclass __init__
                pass
    return ''.join(sources)


def run(method, hparams, problem, n_steps, n_seeds):
    """Mean squared error per window, shape (n_seeds, N_BINS)."""
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    key = {'method': method.name, 'source': method_source(method.cls), 'hparams': hparams, 'problem': problem,
           'task': task_cls.__name__, 'task_kwargs': task_kwargs, 'n_steps': n_steps, 'n_seeds': n_seeds}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    path = os.path.join(RESULTS_DIR, f'{digest}.npz')
    if os.path.exists(path):
        return np.load(path)['window_mse']

    def run_one_seed(seed_key):
        task_key, init_key = jax.random.split(seed_key)
        task = task_cls(**task_kwargs, key=task_key)
        learner = method.cls.init(hparams, task.n_learner_features, init_key)

        def scan_step(carry, _):
            task, learner = carry
            task, (x, y) = task.step(learner.prune_mask)
            learner, squared_error = learner.step(x, jnp.squeeze(y))
            return (task, learner), squared_error

        _, squared_errors = jax.lax.scan(scan_step, (task, learner), length=n_steps)
        return squared_errors.reshape(N_BINS, -1).mean(axis=1)

    seed_keys = jax.random.split(jax.random.PRNGKey(0), n_seeds)
    window_mse = np.asarray(jax.jit(jax.vmap(run_one_seed))(seed_keys))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(path, window_mse=window_mse)
    return window_mse


def score(window_mse, stationary):
    """RMSE of each seed over all steps (stationary) or over the last FINAL_FRACTION of steps (nonstationary)."""
    windows = window_mse if stationary else window_mse[:, -int(N_BINS * FINAL_FRACTION):]
    return np.sqrt(windows.mean(axis=1))


def problem_grid(title):
    """A 2 x 3 grid with one panel per problem; returns the figure and the axes in PROBLEMS order plus the spare."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    fig.suptitle(title, fontsize=14)
    axes = axes.ravel()
    for ax, (problem, (task_cls, task_kwargs, _)) in zip(axes, PROBLEMS.items()):
        ax.set_title(problem)
        ax.axhline(task_cls(**task_kwargs).target_noise_std, color='black', linestyle=':')   # RMSE floor
        ax.grid(True, alpha=0.4)
    return fig, axes[:len(PROBLEMS)], axes[len(PROBLEMS)]


def y_limit(problem):
    """Values above twice the RMSE of always predicting 0 are drawn at this limit."""
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    task = task_cls(**task_kwargs)
    return 2 * np.sqrt(task.n_target_features + task.target_noise_std ** 2)


def value_label(value):
    """Powers of 2 from 2^2 up or 2^-2 down as 2^k, the rest as plain numbers."""
    exponent = np.log2(value) if value > 0 else 0.5
    if exponent == int(exponent) and abs(exponent) >= 2:
        return f'$2^{{{int(exponent)}}}$'
    return f'{value:g}'


def plot_learning_curves(methods, n_steps, n_seeds):
    fig, axes, legend_ax = problem_grid(f'Learning Curves | Default Hyperparameters | {n_seeds} seeds')
    steps = (np.arange(N_BINS) + 0.5) * n_steps / N_BINS   # window centers
    for ax, problem in zip(axes, PROBLEMS):
        top = y_limit(problem)
        for method, color in zip(methods, COLORS):
            rmse = np.sqrt(run(method, method.defaults, problem, n_steps, n_seeds))
            rmse = np.nan_to_num(np.minimum(rmse, top), nan=top)
            mean = rmse.mean(axis=0)
            ax.plot(steps, mean, color=color, label=method.name)
            if n_seeds >= 30:
                half_width = 1.96 * rmse.std(axis=0, ddof=1) / np.sqrt(n_seeds)
                ax.fill_between(steps, mean - half_width, mean + half_width, color=color, alpha=0.2)
        ax.set_xlabel('Step')
        ax.set_ylabel('RMSE')
    legend_ax.axis('off')
    legend_ax.legend(*axes[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout()
    plt.show()


def plot_sensitivity(method, color, n_steps, n_seeds):
    """One panel per swept hyperparameter, one line per problem (own marker, dashed if nonstationary)."""
    n_cols = min(3, len(method.sweep))
    n_rows = -(-len(method.sweep) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)
    fig.suptitle(f'Sensitivity | {method.name} | {n_seeds} seeds', fontsize=14)
    for ax in axes.ravel()[len(method.sweep):]:
        ax.axis('off')
    for ax, hparam in zip(axes.ravel(), method.sweep):
        values = sorted(set(method.sweep[hparam]) | {method.defaults[hparam]})
        positions = np.arange(len(values))
        default_idx = values.index(method.defaults[hparam])
        for (problem, (task_cls, task_kwargs, stationary)), marker in zip(PROBLEMS.items(), PROBLEM_MARKERS):
            top = y_limit(problem)
            rmse = np.array([score(run(method, {**method.defaults, hparam: v}, problem, n_steps, n_seeds),
                                   stationary).mean() for v in values])
            clipped = ~(rmse <= top)    # also catches NaN
            rmse = np.where(clipped, top, rmse)
            window = 'all steps' if stationary else f'last {FINAL_FRACTION:.0%}'
            ax.plot(positions, rmse, color=color, linestyle='-' if stationary else '--', marker=marker,
                    markersize=6, zorder=1, label=f'{problem} ({window})')
            ax.scatter(positions[clipped], rmse[clipped], marker=marker, s=36, facecolors='white', edgecolors=color,
                       zorder=2)
            ax.scatter(default_idx, rmse[default_idx], marker=marker, s=64, edgecolors='black', zorder=3,
                       facecolors='white' if clipped[default_idx] else color)
            ax.axhline(task_cls(**task_kwargs).target_noise_std, color='black', linestyle=':')   # RMSE floor
        ax.set_xticks(positions, [value_label(v) for v in values])
        ax.set_xlabel(hparam)
        ax.set_ylabel('RMSE')
        ax.grid(True, alpha=0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    plt.show()


def benchmark(methods, n_steps=100_000, curve_seeds=5, sweep_seeds=5):
    """Learning curves of every method at its defaults, then one sensitivity figure per method with a sweep.
    Each method keeps one color in all figures, and each problem one marker in the sensitivity plots.
    A larger black-edged point marks the default value, and a hollow point a value whose RMSE is off the plot."""
    plot_learning_curves(methods, n_steps, curve_seeds)
    for method, color in zip(methods, COLORS):
        if method.sweep:
            plot_sensitivity(method, color, n_steps, sweep_seeds)


class MeanTracker(eqx.Module):
    """Predicts a bias b that tracks the target mean, b += step_size (y - b); the leaderboard's score-1 reference."""
    step_size: float = eqx.field(static=True)
    b: jax.Array
    prune_mask: jax.Array

    @classmethod
    def init(cls, hparams, n_features, key):
        return cls(hparams['step_size'], jnp.zeros(()), jnp.zeros(n_features, dtype=bool))

    def step(self, x, y):
        error = y - self.b
        return tree_replace(self, b=self.b + self.step_size * error), error ** 2


def mean_rmse(method, hparams, problem, n_steps, n_seeds):
    """RMSE over the problem's scoring window, averaged over seeds; a diverged run is inf."""
    rmse = score(run(method, hparams, problem, n_steps, n_seeds), PROBLEMS[problem][2]).mean()
    return np.nan_to_num(rmse, nan=np.inf)


def leaderboard(methods, n_steps=100_000, n_seeds=5):
    """Prints the methods ranked by their mean score over problems at default hyperparameters (lower is better)."""
    tracker = Method('Mean tracker', MeanTracker, {})
    scores = {method.name: [] for method in methods}
    for problem, (task_cls, task_kwargs, _) in PROBLEMS.items():
        floor = task_cls(**task_kwargs).target_noise_std
        tracker_rmse = min(mean_rmse(tracker, {'step_size': step_size}, problem, n_steps, n_seeds)
                           for step_size in MEAN_TRACKER_STEP_SIZES)
        for method in methods:
            rmse = mean_rmse(method, method.defaults, problem, n_steps, n_seeds)
            scores[method.name].append((rmse - floor) / (tracker_rmse - floor))
    ranked = sorted((np.mean(problem_scores), name) for name, problem_scores in scores.items())
    width = max(len(name) for name in scores)
    print(f'Rank  {"Method":<{width}}  Score')
    for rank, (mean_score, name) in enumerate(ranked, 1):
        print(f'{rank:>4}  {name:<{width}}  {mean_score:.3f}')
