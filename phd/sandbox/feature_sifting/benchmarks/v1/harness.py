"""Benchmark harness: runs feature-sifting methods on the five sifting problems and plots them.

A method is an `eqx.Module` with
- `init(hparams, n_features, key) -> method`
- `step(x, y) -> (method, squared_error)`
- a `prune_mask` field: the slots the task redraws on the next step.

Results are cached in `results/`, keyed by the method's source code, its hyperparameters, the problem,
the number of steps and the number of seeds.

`compute` runs (or loads) everything; the plot and leaderboard functions only read its `Results`.
The leaderboard scores a method on each problem as (RMSE - floor) / (zero RMSE - floor): 0 at the RMSE floor (the target
noise std) and 1 at the RMSE of always predicting 0, the target mean.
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

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
N_BINS = 100            # learning curves are means over N_BINS equal windows
FINAL_FRACTION = 0.1    # nonstationary problems are scored on the last 10% of steps

# name: (task class, task arguments, stationary). Each learner has 20 slots, twice the 10 signals.
PROBLEMS = {
    'Corrupted Signals': (FeatureSiftingTask, {}, True),
    'Distractor Signals': (CleanOrNoiseSiftingTask, {'clean_prob': 0.01}, True),
    'Maturing with Distractors': (MaturingCleanOrNoiseTask, {'n_learner_features': 20}, True),
    'Flipping with Distractors': (FlippingCleanOrNoiseTask, {'n_learner_features': 20}, False),
    'Maturing Corrupted Signals': (MaturingFlippingCorruptedTask, {}, False),
}
COLORS = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:olive',
          'tab:cyan', 'tab:gray']
PROBLEM_MARKERS = ['o', 's', 'D', 'v', 'P']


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


def features_found(task):
    """Distractor problems: the number of signals with a clean copy among the slots. Corrupted signals problems:
    the sum over signals of the highest signal coefficient (1 - noise coefficient) among the slots that read it."""
    if isinstance(task, CleanOrNoiseSiftingTask):
        return task.n_covered.astype(float)
    best = jnp.zeros(task.n_target_features).at[task.learner_feature_idxs].max(1 - task.noise_coefficients)
    return best.sum()


def run(method, configs, problem, n_steps, n_seeds):
    """Runs each hyperparameter config in configs on the problem, or loads it from the cache. Returns, per config, the
    mean squared error and the mean features found per window, each of shape (n_seeds, N_BINS).

    The uncached configs run as one batch, vmapped over configs and seeds. A hyperparameter that differs between them
    reaches init as a traced scalar.
    """
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    paths = []
    for hparams in configs:
        key = {'source': method_source(method.cls), 'hparams': hparams, 'problem': problem,
               'task': task_cls.__name__, 'task_kwargs': task_kwargs, 'n_steps': n_steps, 'n_seeds': n_seeds}
        digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
        paths.append(os.path.join(RESULTS_DIR, f'{digest}.npz'))
    todo = {path: hparams for path, hparams in zip(paths, configs) if not os.path.exists(path)}

    if todo:
        batch = list(todo.values())
        varying = [name for name in batch[0] if len({hparams[name] for hparams in batch}) > 1]
        batch_values = {name: jnp.array([hparams[name] for hparams in batch]) for name in varying}

        def run_one(config, seed_key):
            hparams = {**batch[0], **{name: batch_values[name][config] for name in varying}}
            task_key, init_key = jax.random.split(seed_key)
            task = task_cls(**task_kwargs, key=task_key)
            learner = method.cls.init(hparams, task.n_learner_features, init_key)

            def scan_step(carry, _):
                task, learner = carry
                task, (x, y) = task.step(learner.prune_mask)
                learner, squared_error = learner.step(x, jnp.squeeze(y))
                return (task, learner), (squared_error, features_found(task))

            _, per_step = jax.lax.scan(scan_step, (task, learner), length=n_steps)
            return [values.reshape(N_BINS, -1).mean(axis=1) for values in per_step]

        seed_keys = jax.random.split(jax.random.PRNGKey(0), n_seeds)
        run_batch = jax.jit(jax.vmap(jax.vmap(run_one, in_axes=(None, 0)), in_axes=(0, None)))
        window_mse, window_found = map(np.asarray, run_batch(jnp.arange(len(batch)), seed_keys))
        os.makedirs(RESULTS_DIR, exist_ok=True)
        for i, path in enumerate(todo):
            np.savez(path, window_mse=window_mse[i], window_found=window_found[i])

    return [(np.load(path)['window_mse'], np.load(path)['window_found']) for path in paths]


def score(window_mse, stationary):
    """RMSE of each seed over all steps (stationary) or over the last FINAL_FRACTION of steps (nonstationary)."""
    windows = window_mse if stationary else window_mse[:, -int(N_BINS * FINAL_FRACTION):]
    return np.sqrt(windows.mean(axis=1))


def zero_rmse(problem):
    """RMSE of always predicting 0: the target is a sum of n_target standard normals with weights +-1, plus noise."""
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    task = task_cls(**task_kwargs)
    return np.sqrt(task.n_target_features + task.target_noise_std ** 2)


def n_signals(problem):
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    return task_cls(**task_kwargs).n_target_features


def rmse_floor(problem):
    task_cls, task_kwargs, _ = PROBLEMS[problem]
    return task_cls(**task_kwargs).target_noise_std


def normalized_score(rmse, problem):
    """The leaderboard scale. Zero is the noise floor and one is the zero predictor."""
    floor = rmse_floor(problem)
    return (rmse - floor) / (zero_rmse(problem) - floor)


@dataclass
class Results:
    methods: list
    n_steps: int
    curve_seeds: int
    sweep_seeds: int
    curves: dict    # method name: {problem: MSE per window at the defaults, shape (curve seeds, N_BINS)}
    found: dict     # method name: {problem: features found per window at the defaults, shape (curve seeds, N_BINS)}
    sweeps: dict    # method name: {hparam: {value: {problem: MSE per window, shape (sweep seeds, N_BINS)}}}


def compute(methods, n_steps=400_000, curve_seeds=5, sweep_seeds=5):
    """Runs every method at its defaults and at each swept value (the rest at default), or loads the cached runs. All
    sweep configs of a method on a problem run as one batch."""
    curves, found, sweeps = {}, {}, {}
    for method in methods:
        swept = [(hparam, value) for hparam, values in method.sweep.items()
                 for value in sorted(set(values) | {method.defaults[hparam]})]
        configs = [{**method.defaults, hparam: value} for hparam, value in swept]
        curves[method.name], found[method.name] = {}, {}
        sweeps[method.name] = {hparam: {} for hparam in method.sweep}
        for problem in PROBLEMS:
            [(curves[method.name][problem], found[method.name][problem])] = run(
                method, [method.defaults], problem, n_steps, curve_seeds)
            for (hparam, value), (mse, _) in zip(swept, run(method, configs, problem, n_steps, sweep_seeds)):
                sweeps[method.name][hparam].setdefault(value, {})[problem] = mse
    return Results(methods, n_steps, curve_seeds, sweep_seeds, curves, found, sweeps)


def problem_grid(title):
    """A 2 x 3 grid with one panel per problem; returns the figure and the axes in PROBLEMS order plus the spare."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    fig.suptitle(title, fontsize=14)
    axes = axes.ravel()
    for ax, problem in zip(axes, PROBLEMS):
        ax.set_title(problem)
        ax.grid(True, alpha=0.4)
    return fig, axes[:len(PROBLEMS)], axes[len(PROBLEMS)]


def value_label(value):
    """Powers of 2 from 2^2 up or 2^-2 down as 2^k, the rest as plain numbers."""
    if isinstance(value, bool):
        return 'On' if value else 'Off'
    exponent = np.log2(value) if value > 0 else 0.5
    if exponent == int(exponent) and abs(exponent) >= 2:
        return f'$2^{{{int(exponent)}}}$'
    return f'{value:g}'


def plot_curves(results, curves, title, ylabel, reference):
    """One panel per problem, one line per method at its defaults, and a dotted line at reference(problem)."""
    n_seeds = results.curve_seeds
    fig, axes, legend_ax = problem_grid(f'{title} | Default Hyperparameters | {n_seeds} seeds')
    steps = (np.arange(N_BINS) + 0.5) * results.n_steps / N_BINS   # window centers
    for ax, problem in zip(axes, PROBLEMS):
        ax.axhline(reference(problem), color='black', linestyle=':')
        for method, color in zip(results.methods, COLORS):
            values = curves[method.name][problem]
            mean = values.mean(axis=0)
            ax.plot(steps, mean, color=color, label=method.name)
            if n_seeds >= 30:
                half_width = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(n_seeds)
                ax.fill_between(steps, mean - half_width, mean + half_width, color=color, alpha=0.2)
        ax.set_xlabel('Step')
        ax.set_ylabel(ylabel)
    legend_ax.axis('off')
    legend_ax.legend(*axes[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout()
    plt.show()


def plot_learning_curves(results):
    """RMSE per window, with the RMSE floor dotted. RMSE above twice zero_rmse is drawn at that limit."""
    rmse = {name: {problem: np.nan_to_num(np.minimum(np.sqrt(mse), 2 * zero_rmse(problem)), nan=2 * zero_rmse(problem))
                   for problem, mse in curves.items()}
            for name, curves in results.curves.items()}
    plot_curves(results, rmse, 'Learning Curves', 'RMSE', rmse_floor)


def plot_features_found(results):
    """Features found per window (see features_found), with the number of signals dotted."""
    plot_curves(results, results.found, 'Features Found', 'Features found', n_signals)


def plot_sensitivity_line(ax, problem, rmse, color, marker, highlight, normalized_regret):
    """Use the same RMSE clipping limit and marker conventions in both benchmarks."""
    top = 2 * zero_rmse(problem)
    clipped = ~(rmse <= top)  # Also catches NaN.
    values = np.where(clipped, top, rmse)
    if normalized_regret:
        values = normalized_score(values, problem)
    stationary = PROBLEMS[problem][2]
    window = 'all steps' if stationary else f'last {FINAL_FRACTION:.0%}'
    positions = np.arange(len(values))
    ax.plot(positions, values, color=color, linestyle='-' if stationary else '--', marker=marker,
            markersize=6, zorder=1, label=f'{problem} ({window})')
    ax.scatter(positions[clipped], values[clipped], marker=marker, s=36, facecolors='white',
               edgecolors=color, zorder=2)
    ax.scatter(highlight, values[highlight], marker=marker, s=64, edgecolors='black', zorder=3,
               facecolors='white' if clipped[highlight] else color)
    ax.axhline(0 if normalized_regret else rmse_floor(problem), color='black', linestyle=':')
    ax.set_ylabel('Normalized regret' if normalized_regret else 'RMSE')


def plot_sensitivity(results, normalized_regret=False):
    """Set normalized_regret=True to use the leaderboard score instead of RMSE.

    One figure per method with a sweep: one panel per swept hyperparameter, one line per problem (own marker,
    dashed if nonstationary). A larger black-edged point marks the default value, and a hollow point a value whose RMSE
    is above twice zero_rmse (drawn at that limit)."""
    for method, color in zip(results.methods, COLORS):
        sweep = results.sweeps[method.name]
        if not sweep:
            continue
        n_cols = min(3, len(sweep))
        n_rows = -(-len(sweep) // n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)
        fig.suptitle(f'Sensitivity | {method.name} | {results.sweep_seeds} seeds', fontsize=14)
        for ax in axes.ravel()[len(sweep):]:
            ax.axis('off')
        for ax, (hparam, runs) in zip(axes.ravel(), sweep.items()):
            values = list(runs)
            positions = np.arange(len(values))
            default_idx = values.index(method.defaults[hparam])
            for problem, marker in zip(PROBLEMS, PROBLEM_MARKERS):
                rmse = np.array([score(runs[value][problem], PROBLEMS[problem][2]).mean() for value in values])
                plot_sensitivity_line(ax, problem, rmse, color, marker, default_idx, normalized_regret)
            ax.set_xticks(positions, [value_label(v) for v in values])
            ax.set_xlabel(hparam)
            ax.grid(True, alpha=0.4)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        plt.show()


def leaderboard(results):
    """Prints the methods ranked by their mean score over problems at default hyperparameters (lower is better)."""
    scores = {}
    for method in results.methods:
        problem_scores = []
        for problem, (_, _, stationary) in PROBLEMS.items():
            rmse = np.nan_to_num(score(results.curves[method.name][problem], stationary).mean(), nan=np.inf)
            problem_scores.append(normalized_score(rmse, problem))
        scores[method.name] = np.mean(problem_scores)
    width = max(len(name) for name in scores)
    print(f'Rank  {"Method":<{width}}  Score')
    for rank, name in enumerate(sorted(scores, key=scores.get), 1):
        print(f'{rank:>4}  {name:<{width}}  {scores[name]:.3f}')
