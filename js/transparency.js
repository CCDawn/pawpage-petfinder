/**
 * Transparency page controller.
 *
 * Reads model/model.json (fixture flag + model card fields) and
 * model/metrics.json (validation numbers). Any null / missing / "pending"
 * value renders as "Pending — see notebook"; nothing is estimated or invented.
 */

import { loadModel } from './model_engine.js';

const PENDING = 'Pending — see notebook';

function byId(id) {
  return document.getElementById(id);
}

function isNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function applyMetric(node, value, { digits = 3, pendingClass = 'pending' } = {}) {
  if (!node) return;
  if (isNumber(value)) {
    node.textContent = value.toFixed(digits);
    node.classList.remove('is-pending', 'pending');
  } else {
    node.textContent = PENDING;
    node.classList.add(pendingClass);
  }
}

function applyText(node, value, { pendingClass = 'pending' } = {}) {
  if (!node) return;
  if (typeof value === 'string' && value.trim() !== '' && value.trim().toLowerCase() !== 'pending') {
    node.textContent = value;
    node.classList.remove('is-pending', 'pending');
  } else {
    node.textContent = PENDING;
    node.classList.add(pendingClass);
  }
}

function applyQwkSummary(node, mean, std) {
  if (!node) return;
  if (isNumber(mean)) {
    const spread = isNumber(std) ? ` ± ${std.toFixed(3)}` : '';
    node.textContent = `${mean.toFixed(3)}${spread}`;
    node.classList.remove('pending');
  } else {
    node.textContent = PENDING;
    node.classList.add('pending');
  }
}

function applyRecall(perClassRecall) {
  const body = byId('recall-body');
  if (!body) return;
  const values = Array.isArray(perClassRecall) ? perClassRecall : [];
  const rows = body.querySelectorAll('tr');
  rows.forEach((row, index) => {
    const cell = row.querySelector('td.num');
    if (!cell) return;
    const value = values[index];
    if (isNumber(value)) {
      cell.textContent = value.toFixed(3);
      cell.classList.remove('pending');
    } else {
      cell.textContent = PENDING;
      cell.classList.add('pending');
    }
  });
}

function applyAblation(featureSets) {
  const wrap = byId('ablation-wrap');
  const body = byId('ablation-body');
  const empty = byId('ablation-empty');
  if (!wrap || !body || !empty) return;

  const sets = Array.isArray(featureSets)
    ? featureSets.filter((item) => item && typeof item === 'object' && !Array.isArray(item))
    : [];

  if (sets.length === 0) {
    wrap.hidden = true;
    empty.hidden = false;
    body.replaceChildren();
    return;
  }

  body.replaceChildren();
  sets.forEach((set, index) => {
    const row = document.createElement('tr');

    const nameCell = document.createElement('td');
    const strong = document.createElement('strong');
    strong.textContent = String(set.name || set.feature_set || set.label || `Set ${index + 1}`);
    nameCell.appendChild(strong);

    const countCell = document.createElement('td');
    countCell.className = 'num';
    let count = set.n_features;
    if (!isNumber(count) && Array.isArray(set.features)) count = set.features.length;
    countCell.textContent = isNumber(count) ? String(count) : '—';

    const meanCell = document.createElement('td');
    meanCell.className = 'num';
    meanCell.textContent = isNumber(set.qwk_mean) ? set.qwk_mean.toFixed(3) : '—';

    const stdCell = document.createElement('td');
    stdCell.className = 'num';
    stdCell.textContent = isNumber(set.qwk_std) ? set.qwk_std.toFixed(3) : '—';

    const notesCell = document.createElement('td');
    notesCell.textContent = typeof set.notes === 'string' && set.notes.trim() !== ''
      ? set.notes
      : (typeof set.note === 'string' && set.note.trim() !== '' ? set.note : '—');

    row.append(nameCell, countCell, meanCell, stdCell, notesCell);
    body.appendChild(row);
  });

  wrap.hidden = false;
  empty.hidden = true;
}

function applyMetrics(metrics) {
  const validation = metrics.validation && typeof metrics.validation === 'object'
    ? metrics.validation
    : {};

  // Metric tiles
  applyMetric(byId('metric-qwk-mean'), validation.qwk_mean, { pendingClass: 'is-pending' });
  applyMetric(byId('metric-qwk-std'), validation.qwk_std, { pendingClass: 'is-pending' });
  applyMetric(byId('metric-qwk-holdout'), validation.qwk_holdout, { pendingClass: 'is-pending' });
  applyMetric(byId('metric-macro-f1'), validation.macro_f1, { pendingClass: 'is-pending' });
  applyMetric(byId('metric-baseline-majority'), validation.baseline_majority_qwk, {
    digits: 2,
    pendingClass: 'is-pending',
  });
  applyMetric(byId('metric-baseline-tabular'), validation.baseline_tabular_qwk, { pendingClass: 'is-pending' });
  applyMetric(byId('metric-ece'), validation.calibration_ece, { pendingClass: 'is-pending' });
  applyText(byId('metric-scheme'), validation.scheme, { pendingClass: 'is-pending' });

  // Detail table
  applyText(byId('metric-dataset'), metrics.dataset);
  applyText(byId('metric-scheme-row'), validation.scheme);
  applyQwkSummary(byId('metric-qwk-summary'), validation.qwk_mean, validation.qwk_std);
  applyMetric(byId('metric-holdout-row'), validation.qwk_holdout);
  applyMetric(byId('metric-majority-row'), validation.baseline_majority_qwk, { digits: 2 });
  applyMetric(byId('metric-tabular-row'), validation.baseline_tabular_qwk);
  applyMetric(byId('metric-macro-f1-row'), validation.macro_f1);
  applyMetric(byId('metric-ece-row'), validation.calibration_ece);
  applyText(byId('metric-status-row'), metrics.status);
  if (typeof metrics.notes === 'string' && metrics.notes.trim() !== '') {
    byId('metric-notes').textContent = metrics.notes;
  }

  applyRecall(validation.per_class_recall);
  applyAblation(metrics.feature_sets);
}

async function loadMetrics() {
  const errorBox = byId('metrics-load-error');
  try {
    const response = await fetch('./model/metrics.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error(`Metrics request failed (${response.status}).`);
    let metrics;
    try {
      metrics = await response.json();
    } catch {
      throw new Error('Metrics file is not valid JSON.');
    }
    if (!metrics || typeof metrics !== 'object' || Array.isArray(metrics)) {
      throw new Error('Metrics file has an unexpected shape.');
    }
    applyMetrics(metrics);
    if (errorBox) errorBox.hidden = true;
  } catch {
    if (errorBox) errorBox.hidden = false;
  }
}

async function loadModelInfo() {
  const callout = byId('model-status-callout');
  const fixtureNote = byId('fixture-note');
  try {
    const model = await loadModel('./model/model.json');
    if (fixtureNote) fixtureNote.hidden = !model.is_fixture;

    byId('m-status').textContent = model.is_fixture
      ? 'Fixture placeholder — trained model pending'
      : 'Trained model export';
    byId('m-version').textContent = model.model_version;
    byId('m-created').textContent = model.created;
    byId('m-task').textContent = model.task;
    byId('m-features').textContent = `${model.n_features} numeric features`;
    byId('m-classes').textContent =
      `${model.classes.length} classes: ${model.class_labels.join(' · ')}`;

    if (callout) {
      callout.classList.toggle('is-amber', model.is_fixture);
      callout.classList.toggle('is-green', !model.is_fixture);
      const strong = document.createElement('strong');
      strong.textContent = model.is_fixture ? 'Fixture model in use. ' : 'Trained model in use. ';
      const details = document.createTextNode(
        model.is_fixture
          ? `model/model.json currently has is_fixture: true (${model.model_version}, ${model.created}). It exercises the full pipeline; outputs are not trained findings.`
          : `model/model.json has is_fixture: false (${model.model_version}, ${model.created}). Validation numbers are read from model/metrics.json.`,
      );
      callout.replaceChildren(strong, details);
    }
  } catch {
    if (fixtureNote) fixtureNote.hidden = true;
    for (const id of ['m-status', 'm-version', 'm-created', 'm-task', 'm-features', 'm-classes']) {
      byId(id).textContent = 'Unavailable';
    }
    if (callout) {
      callout.classList.add('is-amber');
      callout.classList.remove('is-green');
      const strong = document.createElement('strong');
      strong.textContent = 'Model status unavailable. ';
      callout.replaceChildren(
        strong,
        document.createTextNode('model/model.json could not be loaded. Serve this folder over HTTP and reload to inspect the model card.'),
      );
    }
  }
}

loadModelInfo();
loadMetrics();
