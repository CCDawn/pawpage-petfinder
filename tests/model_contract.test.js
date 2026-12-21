import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { validateModel, predictRaw, predictProbabilities } from '../js/model_engine.js';
import { FEATURE_NAMES, buildFeatures, featureVector } from '../js/features.js';
import { displayPercents, riskBand } from '../js/outlook.js';

const model = JSON.parse(readFileSync(new URL('../model/model.json', import.meta.url), 'utf8'));
const metrics = JSON.parse(readFileSync(new URL('../model/metrics.json', import.meta.url), 'utf8'));
const examples = JSON.parse(readFileSync(new URL('../data/examples.json', import.meta.url), 'utf8'));

test('deployed model passes validateModel and is not a fixture', () => {
  assert.deepEqual(validateModel(model), { valid: true, errors: [] });
  assert.equal(model.is_fixture, false);
  assert.equal(typeof model.model_version, 'string');
  assert.ok(model.model_version.trim().length > 0);
  assert.notEqual(model.model_version, '0.0.0-fixture');
  assert.equal(typeof model.created, 'string');
  assert.ok(Array.isArray(model.trees) && model.trees.length > 0, 'model needs trees');
});

test('deployed model declares five adoption-speed classes and all 22 canonical features', () => {
  assert.equal(model.schema, 'pawpage-gbdt-v1');
  assert.equal(model.task, 'adoption_speed_5class');
  assert.deepEqual(model.classes, ['0', '1', '2', '3', '4']);
  assert.equal(model.class_labels.length, 5);
  assert.equal(model.n_features, 22);
  assert.deepEqual(model.feature_names, [...FEATURE_NAMES]);
  assert.ok(
    Number.isFinite(model.base_score) || (
      Array.isArray(model.base_score) && model.base_score.every(Number.isFinite)
    ),
    'base_score should be a finite scalar or array',
  );
  const treeClasses = new Set();
  for (const tree of model.trees) {
    assert.ok(Number.isInteger(tree.class) && tree.class >= 0 && tree.class <= 4);
    treeClasses.add(tree.class);
  }
  for (let index = 0; index < 5; index += 1) {
    assert.ok(treeClasses.has(index), `model should contain trees for class ${index}`);
  }
});

test('deployed model predictions always return five finite probabilities that sum to 1', () => {
  const profiles = [
    {},
    { pet_type: 'dog', age_months: 24, photo_amt: 4, video_amt: 1, description: 'A calm dog.' },
    { pet_type: 'cat', age_months: 3, name: 'Mochi', photo_amt: 5, video_amt: 1, fee: 30 },
    { pet_type: 'dog', age_months: 108, health: 3, fee: 450, photo_amt: 0, video_amt: 0 },
    { pet_type: 'cat', age_months: 0, name: '', description: '' },
  ];

  for (const profile of profiles) {
    const vector = featureVector(profile, model.feature_names);
    const probs = predictProbabilities(model, vector);
    assert.equal(probs.length, 5);
    assert.ok(probs.every((p) => typeof p === 'number' && Number.isFinite(p) && p >= 0 && p <= 1));
    const sum = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9, `probabilities should sum to 1, got ${sum}`);

    const raw = predictRaw(model, vector);
    assert.equal(raw.length, 5);
    assert.ok(raw.every(Number.isFinite));
  }
});

test('every synthetic example in data/examples.json scores without throwing', () => {
  assert.ok(Array.isArray(examples));
  assert.ok(examples.length >= 4);
  assert.equal(new Set(examples.map((example) => example.id)).size, examples.length, 'example ids must be unique');

  for (const example of examples) {
    assert.ok(example && typeof example.id === 'string', 'example needs an id');
    assert.ok(example.profile && typeof example.profile === 'object', `example ${example.id} needs a profile`);
    assert.equal(example.synthetic, true, `example ${example.id} should be marked synthetic`);

    const features = buildFeatures(example.profile);
    assert.equal(Object.keys(features).length, 22);
    assert.ok(Object.values(features).every(Number.isFinite));

    const vector = featureVector(example.profile, model.feature_names);
    assert.equal(vector.length, 22);

    const probs = predictProbabilities(model, vector);
    assert.equal(probs.length, 5);
    assert.ok(probs.every((p) => Number.isFinite(p) && p >= 0 && p <= 1));
    const sum = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9, `example ${example.id} sum ${sum}`);
  }
});

test('synthetic examples cover low, moderate and high long-stay risk bands', () => {
  const scored = examples.map((example) => {
    const probs = predictProbabilities(model, featureVector(example.profile, model.feature_names));
    const risk = probs[3] + probs[4];
    const shown = displayPercents(probs);
    const shownRisk = (shown[3] + shown[4]) / 100;
    assert.ok(Math.abs(shown.reduce((a, b) => a + b, 0) - 100) < 1e-9, `example ${example.id} displays 100.0%`);
    return { id: example.id, risk, shownRisk, band: riskBand(risk).key, shownBand: riskBand(shownRisk).key };
  });

  assert.deepEqual(
    new Set(scored.map((item) => item.band)),
    new Set(['low', 'moderate', 'high']),
    'examples should cover all three risk bands',
  );
  for (const item of scored) {
    assert.equal(item.band, item.shownBand, `example ${item.id} band should match displayed rounding`);
  }

  assert.ok(scored.filter((item) => item.risk < 0.4).length >= 1, 'at least one example below 40% risk');
  assert.ok(
    scored.filter((item) => item.risk >= 0.4 && item.risk <= 0.56).length >= 2,
    'at least two examples around the 40–55% range',
  );
  assert.ok(scored.filter((item) => item.risk > 0.6).length >= 2, 'at least two examples above 60% risk');
  assert.ok(scored.filter((item) => item.band === 'low').length >= 1, 'at least one low-band example');
  assert.ok(scored.filter((item) => item.band === 'moderate').length >= 2, 'at least two moderate-band examples');
  assert.ok(scored.filter((item) => item.band === 'high').length >= 2, 'at least two high-band examples');
});

test('model/metrics.json is complete and carries finite validation metrics', () => {
  assert.ok(metrics && typeof metrics === 'object' && !Array.isArray(metrics));
  assert.equal(metrics.status, 'complete');
  assert.equal(typeof metrics.dataset, 'string');
  assert.ok(metrics.dataset.trim().length > 0);
  assert.equal(typeof metrics.notes, 'string');
  assert.ok(metrics.notes.trim().length > 0);

  const validation = metrics.validation;
  assert.ok(validation && typeof validation === 'object' && !Array.isArray(validation));

  for (const key of [
    'qwk_mean',
    'qwk_std',
    'qwk_oof',
    'macro_f1',
    'baseline_majority_qwk',
    'baseline_tabular_qwk',
    'calibration_ece',
  ]) {
    assert.equal(typeof validation[key], 'number', `${key} should be a number`);
    assert.ok(Number.isFinite(validation[key]), `${key} should be finite`);
  }
  assert.equal(validation.baseline_majority_qwk, 0);
  assert.ok(validation.qwk_mean > 0 && validation.qwk_mean < 1, 'qwk_mean should be in (0, 1)');
  assert.ok(validation.qwk_std >= 0 && validation.qwk_std < 1, 'qwk_std should be in [0, 1)');
  assert.ok(validation.macro_f1 >= 0 && validation.macro_f1 <= 1, 'macro_f1 should be in [0, 1]');
  assert.ok(validation.baseline_tabular_qwk >= 0 && validation.baseline_tabular_qwk <= 1);
  assert.ok(validation.calibration_ece >= 0 && validation.calibration_ece <= 1);

  assert.ok(validation.qwk_holdout === null || Number.isFinite(validation.qwk_holdout),
    'qwk_holdout should be null or a finite number');
  assert.equal(typeof validation.scheme, 'string');
  assert.ok(validation.scheme.trim().length > 0);

  assert.ok(Array.isArray(validation.per_class_recall));
  assert.equal(validation.per_class_recall.length, 5);
  for (const value of validation.per_class_recall) {
    assert.equal(typeof value, 'number');
    assert.ok(Number.isFinite(value) && value >= 0 && value <= 1);
  }
});

test('model/metrics.json exposes a non-empty feature-set ablation table', () => {
  assert.ok(Array.isArray(metrics.feature_sets), 'feature_sets should be an array');
  assert.ok(metrics.feature_sets.length >= 6, 'feature_sets should include the six ablation rows');
  for (const row of metrics.feature_sets) {
    assert.ok(row && typeof row === 'object' && !Array.isArray(row));
    assert.equal(typeof row.name, 'string');
    assert.ok(row.name.trim().length > 0, 'feature set needs a name');
    assert.ok(Number.isInteger(row.n_features) && row.n_features > 0, `${row.name} n_features`);
    assert.equal(typeof row.qwk_mean, 'number');
    assert.ok(Number.isFinite(row.qwk_mean), `${row.name} qwk_mean should be finite`);
    if ('qwk_std' in row && row.qwk_std !== null) {
      assert.ok(Number.isFinite(row.qwk_std), `${row.name} qwk_std should be finite`);
    }
  }
  const deployed = metrics.feature_sets.find((row) => row.n_features === 22);
  assert.ok(deployed, 'a 22-feature deployed row should exist');
});
