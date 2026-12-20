# Feature sifting

A linear learner holds a fixed number of candidate feature slots and must keep the useful ones,
pruning slots so the task (`phd/jax_core/tasks/feature_sifting.py`) redraws them.

## clean_or_noise/
Each candidate is either an exact copy of a signal or pure noise (`phd/jax_core/tasks/clean_or_noise_sifting.py`).

- `clean_or_noise.ipynb` — Autostep + G&T vs. + L1 + G&T vs. the band test, and how each handles signals with small ideal weights.

## corrupted_signal/
Each candidate is `(1 - c)·signal + c·noise` with `c ~ U[0, 1]`; the target is a ±1-weighted sum of the signals.

- `corrupted_signal.ipynb` — Autostep vs. Autostep + CI vs. Autostep + utility threshold (competitive pruning).
- `optimal_scaling.ipynb` — the best MSE any method can reach as a function of how many candidates it draws.
- `pruning_rules.ipynb` — which pruning rule finds the good features: G&T, w zero-crossings, w-or-h zero-crossings.
- `stepsize_protection.ipynb` — Autostep pruning rules protected by step-size jitter bands, plus an L1 variant.
- `adaptive_gt.ipynb` — generate-and-test whose prune period grows when it keeps pruning the same slot, vs. a fixed period.

## sign_flips/
The corrupted-signal problem where one target weight flips sign every `FLIP_PERIOD` steps.

- `sign_flips.ipynb` — the corrupted-signal methods on this nonstationary version.

## learned_features/
Each candidate is an LTU on 29 fixed random inputs that must learn before it is useful; the target is a ±1-weighted
sum of 10 sparse target LTUs. The learner keeps 30 LTUs.

- `learned_features.ipynb` — static LTUs vs. the sign rule with weakest-LTU replacement vs. the improvement test of
  `../unit_search/connection_slots/`.

## input_search/
30 fixed LTUs of 8 input slots each search over their own input connections; 200 inputs, of which 10 disjoint
target LTUs read 40.

- `input_search.ipynb` — static inputs and the correct inputs vs. the band rule (`Sifting`) vs. per-LTU candidate
  connections kept by the improvement test, with the share of active connections on relevant inputs and on one target.

## networks/
Feature sifting in a two-layer network on parallel MNIST: every unit runs the CI test on its own input slots.

- `parallel_mnist.ipynb` — CI connectivity learning one layer at a time and then both, with shadow weights and an
  adaptive bar, against SET, utility-pruning and DEEP R baselines.
- `parallel_mnist_label_changes.ipynb` — the same, with one task's labels permuted every 500 steps.

## benchmarks/
Every method on five problems: Corrupted Signals, Distractor Signals, Maturing with Distractors, Flipping with
Distractors and Maturing Corrupted Signals.

- `v1/` — each method at its defaults, with one-parameter sensitivity sweeps and a leaderboard.
- `v2/` — each method on the full grid of its sweep values, scored at the one config that is best over all problems.

## utility_competition/
Steps toward adaptive feature competition: step-size schedules, the initial step size, two copies, promotions.

## all_methods/
Temporary: every feature-sifting and unit-search method on the v1 benchmark.

## analysis/
One- or two-feature toy problems (except `l1_jitter_bands`).

- `step_size_analysis.ipynb` — weight, IDBD `h` and step-size dynamics for a single feature and for blocking by an
  established feature. `step_size_analysis/` holds the same experiments as scripts, plus `verified_flip` and the
  blocking EMA-indicator notebook.
- `weight_h_dynamics.ipynb` — weight and `h` of one weight whose target flips sign, with a Gaussian-closure model.
- `ci_estimator_suite.ipynb` — test harness for online confidence intervals on a feature's utility.
- `l1_jitter_bands.ipynb` — noise-floor bands for a dead feature's weight and `h` under LMS, L1 and Autostep.

## old/
June work that the current methods no longer build on.

- `algorithm_testing/`, `algorithm_comparison/` — Hydra harness and analysis for LMS vs. CBP + Autostep sweeps.
- `baseline_comparison.ipynb` — LMS, CBP + Adam, CBP + Autostep, Fable and hybrid on the original task.
- `utility_pruning.ipynb` — first vmapped utility-based pruning and adaptive pruning rate.
- `confidence_pruning.ipynb` — first confidence-based pruning tests.
- `cbp_lms_demo.py`, `algorithm.md` — numpy CBP + LMS demo; reservoir-index pruning spec.
- `target_propagation/` — binary targets and gain rules for target propagation in LTU networks.
