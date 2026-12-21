"""Writes benchmark.html: the benchmark's leaderboard and plots in one self-contained page.

Run `python export_html.py` in this directory, with `--extended` to add the extended problems. It loads the cached
runs that the notebook's `compute` call made.
The page has one tab each for the learning curves, the features found, the sensitivity plots and the leaderboard.
A checkbox per method shows or hides the method in every plot, and a button per method shows its sensitivity plots alone.
"""

import json
import os
import re
import sys

import numpy as np
from matplotlib.colors import to_hex
from plotly.offline import get_plotlyjs

from harness import (
    ALL_PROBLEMS, COLORS, N_BINS, compute, leaderboard_scores, n_signals, normalized_score, rmse_floor,
    score, value_label, zero_rmse,
)
from methods import METHODS

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark.html')


def rounded(values):
    return np.round(np.asarray(values, dtype=float), 4).tolist()


def page_data(results):
    """Everything the page draws, with the same clipping as the harness plots."""
    scores = leaderboard_scores(results)
    data = {
        'n_steps': results.n_steps, 'curve_seeds': results.curve_seeds, 'sweep_seeds': results.sweep_seeds,
        'steps': rounded((np.arange(N_BINS) + 0.5) * results.n_steps / N_BINS),    # window centers
        'problems': [{'name': problem, 'stationary': ALL_PROBLEMS[problem][2], 'floor': float(rmse_floor(problem)),
                      'n_signals': int(n_signals(problem))}
                     for problem in results.problems],
        'methods': [{'name': method.name, 'color': to_hex(color), 'score': float(scores[method.name])}
                    for method, color in zip(results.methods, COLORS)],
        'rmse': {}, 'found': {}, 'sweeps': {},
    }
    top = {problem: 2 * zero_rmse(problem) for problem in results.problems}     # RMSE above this limit is drawn at it
    for method in results.methods:
        data['rmse'][method.name] = {
            problem: rounded(np.nan_to_num(np.minimum(np.sqrt(mse), top[problem]), nan=top[problem]).mean(axis=0))
            for problem, mse in results.curves[method.name].items()}
        data['found'][method.name] = {problem: rounded(found.mean(axis=0))
                                      for problem, found in results.found[method.name].items()}
        data['sweeps'][method.name] = {}
        for hparam, runs in results.sweeps[method.name].items():
            values = list(runs)
            sweep = {'labels': [re.sub(r'\$2\^\{(-?\d+)\}\$', r'2<sup>\1</sup>', value_label(v)) for v in values],
                     'default': values.index(method.defaults[hparam]), 'excess': {}, 'clipped': {}}
            for problem in results.problems:
                rmse = np.array([score(runs[value][problem]).mean() for value in values])
                clipped = ~(rmse <= top[problem])   # also catches NaN
                sweep['excess'][problem] = rounded(normalized_score(np.where(clipped, top[problem], rmse), problem))
                sweep['clipped'][problem] = clipped.tolist()
            data['sweeps'][method.name][hparam] = sweep
    return data


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Feature Sifting Benchmark</title>
<style>
  body { margin: 0; padding: 20px 24px; font: 14px/1.45 system-ui, sans-serif; color: #222; background: #fff; }
  h1 { font-size: 22px; margin: 0 0 12px; }
  h2 { font-size: 17px; margin: 0 0 4px; }
  h3 { font-size: 15px; margin: 18px 0 0; }
  button { font: inherit; color: inherit; background: none; cursor: pointer; }
  #tabs { display: flex; gap: 4px; border-bottom: 1px solid #bbb; }
  #tabs button { padding: 7px 14px; font-size: 15px; border: none; border-bottom: 3px solid transparent; }
  #tabs button.on { font-weight: 600; border-bottom-color: #222; }
  .page { display: grid; grid-template-columns: minmax(0, 1fr) max-content; gap: 24px; align-items: start; }
  #methods { position: sticky; top: 16px; display: grid; gap: 7px; margin-top: 20px; padding: 10px 14px;
             border: 1px solid #ddd; border-radius: 6px; }
  label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  label.off { opacity: 0.45; }
  section { margin-top: 20px; }
  .swatch { flex: none; display: inline-block; width: 14px; height: 4px; border-radius: 2px; }
  #solo { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
  #solo button { display: flex; align-items: center; gap: 6px; padding: 4px 10px; border: 1px solid #bbb;
                 border-radius: 4px; }
  #solo button.on { background: #222; border-color: #222; color: #fff; }
  table { border-collapse: collapse; margin-top: 8px; }
  th, td { padding: 6px 14px; text-align: left; border-bottom: 1px solid #e5e5e5; }
  th { font-weight: 600; color: #555; }
  td .swatch { margin-right: 7px; vertical-align: middle; }
  .number { text-align: right; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>Feature Sifting Benchmark</h1>
<div id="tabs"></div>
<div class="page">
<main>
<section data-tab="Learning Curves">
  <h2 id="curves-title"></h2>
  <div id="curves"></div>
</section>
<section data-tab="Features Found">
  <h2 id="found-title"></h2>
  <div id="found"></div>
</section>
<section data-tab="Sensitivity">
  <h2 id="sensitivity-title"></h2>
  <div id="solo"></div>
  <div id="sensitivity"></div>
</section>
<section data-tab="Leaderboard">
  <h2 id="leaderboard-title"></h2>
  <table>
    <thead><tr><th class="number">Rank</th><th>Method</th><th class="number">Score</th></tr></thead>
    <tbody id="leaderboard"></tbody>
  </table>
</section>
</main>
<div id="methods"></div>
</div>
<script>__PLOTLY__</script>
<script>
const D = __DATA__;
const checked = new Set(D.methods.map(m => m.name));
let solo = null;    // the one method whose sensitivity plots show, or null for every checked method
const AXIS = {gridcolor: '#e5e5e5', linecolor: '#999', zeroline: false, ticks: 'outside', tickcolor: '#999'};
const CONFIG = {responsive: true, displaylogo: false};
const SYMBOLS = ['circle', 'square', 'diamond', 'triangle-down', 'cross', 'triangle-up', 'x'];
const DOTTED = {color: 'black', dash: 'dot', width: 1.5};
const axis = (name, i) => name + (i ? i + 1 : '');    // Plotly axis names: x, x2, x3, ...
const swatch = m => `<span class="swatch" style="background: ${m.color}"></span>`;

// One panel per problem, one line per method, and a dotted line at the problem's reference value.
function drawCurves(id, curves, ylabel, reference) {
  const traces = [];
  const layout = {grid: {rows: 2, columns: Math.ceil(D.problems.length / 2), pattern: 'independent', xgap: 0.2, ygap: 0.35}, height: 640,
                  margin: {t: 55, r: 25, b: 50, l: 55}, showlegend: false, hovermode: 'x unified', annotations: []};
  D.problems.forEach((p, i) => {
    const axes = {xaxis: axis('x', i), yaxis: axis('y', i)};
    traces.push({...axes, x: [0, D.n_steps], y: [p[reference], p[reference]], mode: 'lines', line: DOTTED,
                 hoverinfo: 'skip'});
    D.methods.forEach(m => traces.push({...axes, x: D.steps, y: curves[m.name][p.name], name: m.name, mode: 'lines',
                                        line: {color: m.color, width: 2}, hovertemplate: '%{y:.3f}'}));
    layout[axis('xaxis', i)] = {...AXIS, title: {text: 'Step'}};
    layout[axis('yaxis', i)] = {...AXIS, title: {text: ylabel}};
    layout.annotations.push({text: p.name, xref: axis('x', i) + ' domain', yref: axis('y', i) + ' domain', x: 0.5,
                             y: 1.02, yanchor: 'bottom', showarrow: false, font: {size: 14}});
  });
  Plotly.newPlot(id, traces, layout, CONFIG);
}

// One panel per swept hyperparameter, one line per problem.
function drawSensitivity(div, m) {
  const hparams = Object.keys(D.sweeps[m.name]);
  const columns = Math.min(3, hparams.length), rows = Math.ceil(hparams.length / columns);
  div.style.maxWidth = columns * 400 + 280 + 'px';
  const layout = {grid: {rows, columns, pattern: 'independent', xgap: 0.15, ygap: 0.4}, height: 320 * rows,
                  margin: {t: 40, r: 10, b: 50, l: 60}, hovermode: 'x unified', shapes: []};
  // Legend entries. A click on one hides the problem in every panel.
  const traces = D.problems.map((p, j) => ({
    x: [null], y: [null], name: p.name, legendgroup: p.name, mode: 'lines+markers',
    line: {color: m.color, width: 2, dash: p.stationary ? 'solid' : 'dash'},
    marker: {symbol: SYMBOLS[j], size: 8, color: m.color}}));
  hparams.forEach((hparam, i) => {
    const sweep = D.sweeps[m.name][hparam];
    const isDefault = sweep.labels.map((_, k) => k === sweep.default);
    D.problems.forEach((p, j) => traces.push({
      xaxis: axis('x', i), yaxis: axis('y', i), x: sweep.labels, y: sweep.excess[p.name], name: p.name,
      legendgroup: p.name, showlegend: false, mode: 'lines+markers', hovertemplate: '%{y:.3f}',
      line: {color: m.color, width: 2, dash: p.stationary ? 'solid' : 'dash'},
      marker: {symbol: SYMBOLS[j], opacity: 1, size: isDefault.map(d => d ? 13 : 8),
               color: sweep.clipped[p.name].map(c => c ? 'white' : m.color),
               line: {width: 1.5, color: isDefault.map(d => d ? 'black' : m.color)}}}));
    layout[axis('xaxis', i)] = {...AXIS, type: 'category', title: {text: hparam}};
    layout[axis('yaxis', i)] = {...AXIS, rangemode: 'tozero', title: {text: i % columns ? '' : 'Normalized excess RMSE'}};
    layout.shapes.push({type: 'line', xref: axis('x', i) + ' domain', yref: axis('y', i), x0: 0, x1: 1, y0: 0, y1: 0,
                        line: DOTTED});
  });
  Plotly.newPlot(div, traces, layout, CONFIG);
}

// Shows the checked methods in the leaderboard and in the plots of the open tab. A plot is drawn when its tab first
// opens.
function update() {
  const visible = D.problems.flatMap(() => [true, ...D.methods.map(m => checked.has(m.name))]);
  for (const [id, curves, ylabel, reference] of
       [['curves', D.rmse, 'RMSE', 'floor'], ['found', D.found, 'Features found', 'n_signals']]) {
    const div = document.getElementById(id);
    if (!div.offsetParent) continue;    // in a closed tab
    if (div.data) Plotly.Plots.resize(div);
    else drawCurves(id, curves, ylabel, reference);
    Plotly.restyle(id, {visible});
  }
  document.getElementById('leaderboard').innerHTML = D.methods.filter(m => checked.has(m.name))
    .sort((a, b) => a.score - b.score).map((m, rank) => `<tr><td class="number">${rank + 1}</td>
      <td>${swatch(m)}${m.name}</td><td class="number">${m.score.toFixed(3)}</td></tr>`).join('');
  if (!checked.has(solo)) solo = null;
  const swept = D.methods.filter(m => checked.has(m.name) && blocks[m.name]);
  document.getElementById('solo').replaceChildren(...[null, ...swept].map(m => {
    const button = document.createElement('button');
    button.innerHTML = m ? swatch(m) + m.name : 'All checked methods';
    button.className = solo === (m ? m.name : null) ? 'on' : '';
    button.onclick = () => { solo = m ? m.name : null; update(); };
    return button;
  }));
  for (const m of D.methods) {
    const block = blocks[m.name];
    if (!block) continue;
    block.hidden = !swept.includes(m) || (solo !== null && solo !== m.name);
    const div = block.lastChild;
    if (!div.offsetParent) continue;    // hidden, or in a closed tab
    if (div.data) Plotly.Plots.resize(div);
    else drawSensitivity(div, m);
  }
}

function openTab(name) {
  for (const button of document.getElementById('tabs').children) button.className = button.textContent === name ? 'on' : '';
  for (const section of document.querySelectorAll('section')) section.hidden = section.dataset.tab !== name;
  update();
}

document.getElementById('curves-title').textContent =
  `Learning Curves | Default Hyperparameters | ${D.curve_seeds} runs`;
document.getElementById('found-title').textContent =
  `Features Found | Default Hyperparameters | ${D.curve_seeds} runs`;
document.getElementById('sensitivity-title').textContent = `Sensitivity | ${D.sweep_seeds} runs`;
document.getElementById('leaderboard-title').textContent =
  `Leaderboard | Default Hyperparameters | ${D.curve_seeds} runs`;

for (const section of document.querySelectorAll('section')) {
  const button = document.createElement('button');
  button.textContent = section.dataset.tab;
  button.onclick = () => openTab(section.dataset.tab);
  document.getElementById('tabs').append(button);
}

for (const m of D.methods) {
  const label = document.createElement('label');
  label.innerHTML = `<input type="checkbox" checked>${swatch(m)}${m.name}`;
  label.firstChild.onchange = event => {
    checked[event.target.checked ? 'add' : 'delete'](m.name);
    label.className = event.target.checked ? '' : 'off';
    update();
  };
  document.getElementById('methods').append(label);
}

const blocks = {};    // method name: the heading and plot of its sensitivity figure
for (const m of D.methods) {
  if (!Object.keys(D.sweeps[m.name]).length) continue;
  const block = blocks[m.name] = document.createElement('div');
  block.innerHTML = `<h3>${m.name}</h3><div></div>`;
  document.getElementById('sensitivity').append(block);
}

openTab('Learning Curves');
</script>
</body>
</html>
"""


if __name__ == '__main__':
    results = compute(METHODS, n_steps=400_000, curve_seeds=5, sweep_seeds=5, extended='--extended' in sys.argv)
    data = json.dumps(page_data(results)).replace('</', '<\\/')
    with open(PATH, 'w') as f:
        f.write(TEMPLATE.replace('__DATA__', data).replace('__PLOTLY__', get_plotlyjs()))
    print(f'Wrote {PATH} ({os.path.getsize(PATH) / 1e6:.1f} MB)')
