import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  MODEL_SCHEMA,
  validateModel,
  predictRaw,
  predictProbabilities,
} from '../js/model_engine.js';

const deployedModel = JSON.parse(readFileSync(new URL('../model/model.json', import.meta.url), 'utf8'));

function makeModel(overrides = {}) {
  return {
    schema: MODEL_SCHEMA,
    is_fixture: false,
    model_version: 'test-1.0.0',
    created: '2026-01-15',
    task: 'test_task',
    classes: ['0', '1'],
    class_labels: ['Zero', 'One'],
    feature_names: ['x'],
    n_features: 1,
    base_score: [0, 0],
    trees: [],
    ...overrides,
  };
}

function splitTree(featureIndex, threshold, leftValue, rightValue, { dl = 0, mt = 0 } = {}) {
  return {
    nodes: [
      { f: featureIndex, t: threshold, l: 1, r: 2, dl, mt },
      { v: leftValue },
      { v: rightValue },
    ],
  };
}

test('validateModel accepts the deployed model and reports structural errors without throwing', () => {
  assert.equal(MODEL_SCHEMA, 'pawpage-gbdt-v1');
  assert.deepEqual(validateModel(deployedModel), { valid: true, errors: [] });
  assert.equal(deployedModel.schema, MODEL_SCHEMA);

  const notObject = validateModel(null);
  assert.equal(notObject.valid, false);
  assert.match(notObject.errors[0], /JSON object/);

  const badSchema = validateModel(makeModel({ schema: 'wrong' }));
  assert.ok(badSchema.errors.some((message) => /schema must be/.test(message)));

  const mismatch = validateModel(makeModel({ n_features: 2 }));
  assert.ok(mismatch.errors.some((message) => /n_features/.test(message)));

  const duplicateFeatures = validateModel(makeModel({ feature_names: ['x', 'x'], n_features: 2 }));
  assert.ok(duplicateFeatures.errors.some((message) => /duplicates feature/.test(message)));

  const badBase = validateModel(makeModel({ base_score: [0] }));
  assert.ok(badBase.errors.some((message) => /base_score array/.test(message)));

  const badClass = validateModel(makeModel({ trees: [{ class: 5, nodes: [{ v: 1 }] }] }));
  assert.ok(badClass.errors.some((message) => /class index/.test(message)));

  const dual = validateModel(makeModel({
    trees: [{ class: 0, nodes: [{ f: 0, t: 1, l: 0, r: 0, dl: 0, mt: 0, v: 1 }] }],
  }));
  assert.ok(dual.errors.some((message) => /both a leaf and an internal node/.test(message)));

  const cycle = validateModel(makeModel({
    trees: [{ class: 0, nodes: [{ f: 0, t: 1, l: 0, r: 0, dl: 0, mt: 0 }] }],
  }));
  assert.equal(cycle.valid, false);
  assert.ok(cycle.errors.some((message) => /cycle/.test(message)));

  assert.deepEqual(validateModel(deployedModel), { valid: true, errors: [] });
});

test('numeric splits send x <= t left and x > t right', () => {
  const model = makeModel({
    trees: [{ class: 0, ...splitTree(0, 1.5, 2, -1) }],
  });
  assert.deepEqual(predictRaw(model, [1.5]), [2, 0]);
  assert.deepEqual(predictRaw(model, [1.5001]), [-1, 0]);
  assert.deepEqual(predictRaw(model, [0]), [2, 0]);
  assert.deepEqual(predictRaw(model, [-10]), [2, 0]);
  assert.deepEqual(predictRaw(model, { x: 2 }), [-1, 0]);
});

test('base_score scalar applies to every class and arrays apply per class', () => {
  assert.deepEqual(predictRaw(makeModel({ base_score: 0.5 }), [1]), [0.5, 0.5]);
  assert.deepEqual(predictRaw(makeModel({ base_score: [1.25, -2] }), [1]), [1.25, -2]);

  const threeClasses = makeModel({
    classes: ['a', 'b', 'c'],
    class_labels: ['A', 'B', 'C'],
    base_score: 0.25,
  });
  assert.deepEqual(predictRaw(threeClasses, [0]), [0.25, 0.25, 0.25]);
});

test('missing values follow the dl/mt metadata rules', () => {
  // mt 0: missing follows dl.
  const leftDefault = makeModel({
    trees: [{ class: 0, ...splitTree(0, 10, 7, -7, { dl: 1, mt: 0 }) }],
  });
  for (const missing of [null, undefined, NaN, 'not-a-number']) {
    assert.deepEqual(predictRaw(leftDefault, [missing]), [7, 0], `missing ${String(missing)}`);
  }
  assert.deepEqual(predictRaw(leftDefault, [11]), [-7, 0]);

  const rightDefault = makeModel({
    trees: [{ class: 0, ...splitTree(0, 10, 7, -7, { dl: 0, mt: 0 }) }],
  });
  assert.deepEqual(predictRaw(rightDefault, [null]), [-7, 0]);
  assert.deepEqual(predictRaw(rightDefault, { x: null }), [-7, 0]);

  // mt 2: missing follows dl, but explicit zeros still use the comparison.
  const mtTwo = makeModel({
    trees: [{ class: 0, ...splitTree(0, -1, 5, -5, { dl: 1, mt: 2 }) }],
  });
  assert.deepEqual(predictRaw(mtTwo, [null]), [5, 0]);
  assert.deepEqual(predictRaw(mtTwo, [0]), [-5, 0]);

  // mt 1: explicit zeros follow dl, missing falls through to NaN <= t (false -> right).
  const mtOneZero = makeModel({
    trees: [{ class: 0, ...splitTree(0, -1, 4, -4, { dl: 1, mt: 1 }) }],
  });
  assert.deepEqual(predictRaw(mtOneZero, [0]), [4, 0]);
  assert.deepEqual(predictRaw(mtOneZero, [null]), [-4, 0]);
  assert.deepEqual(predictRaw(mtOneZero, [NaN]), [-4, 0]);

  const mtOnePositive = makeModel({
    trees: [{ class: 0, ...splitTree(0, 1, 3, -3, { dl: 1, mt: 1 }) }],
  });
  assert.deepEqual(predictRaw(mtOnePositive, [0.5]), [3, 0]);
  assert.deepEqual(predictRaw(mtOnePositive, [2]), [-3, 0]);

  const mtOneRight = makeModel({
    trees: [{ class: 0, ...splitTree(0, 1, 3, -3, { dl: 0, mt: 1 }) }],
  });
  assert.deepEqual(predictRaw(mtOneRight, [0]), [-3, 0]);
  assert.deepEqual(predictRaw(mtOneRight, [-5]), [3, 0]);
});

test('multiple trees for the same class add to base_score', () => {
  const model = makeModel({
    feature_names: ['x', 'y'],
    n_features: 2,
    base_score: [0.5, 0.5],
    trees: [
      { class: 0, ...splitTree(0, 100, 1, -1) },
      {
        class: 0,
        nodes: [
          { f: 1, t: 5, l: 1, r: 2, dl: 0, mt: 0 },
          { v: 2 },
          { v: -2 },
        ],
      },
      {
        class: 1,
        nodes: [
          { f: 1, t: 5, l: 1, r: 2, dl: 0, mt: 0 },
          { v: -1 },
          { v: 3 },
        ],
      },
    ],
  });

  // x=1 hits the left leaf (+1); y=2 hits the left leaf (+2 / -1).
  assert.deepEqual(predictRaw(model, [1, 2]), [3.5, -0.5]);
  // y=9 hits the right leaf (-2 / +3).
  assert.deepEqual(predictRaw(model, [1, 9]), [-0.5, 3.5]);

  const probs = predictProbabilities(model, [1, 2]);
  const max = 3.5;
  const e0 = Math.exp(3.5 - max);
  const e1 = Math.exp(-0.5 - max);
  const sum = e0 + e1;
  assert.ok(Math.abs(probs[0] - e0 / sum) < 1e-12);
  assert.ok(Math.abs(probs[1] - e1 / sum) < 1e-12);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test('softmax is numerically stable and sums to 1', () => {
  const equal = predictProbabilities(makeModel({ base_score: [1, 1] }), [0]);
  assert.ok(Math.abs(equal[0] - 0.5) < 1e-12);
  assert.ok(Math.abs(equal[1] - 0.5) < 1e-12);

  const three = predictProbabilities(
    makeModel({
      classes: ['0', '1', '2'],
      class_labels: ['A', 'B', 'C'],
      base_score: [1000, 1000, -1000],
    }),
    [0],
  );
  assert.ok(three.every(Number.isFinite));
  assert.ok(Math.abs(three[0] - 0.5) < 1e-12);
  assert.ok(Math.abs(three[1] - 0.5) < 1e-12);
  assert.ok(three[2] >= 0 && three[2] < 1e-6);
  assert.ok(Math.abs(three.reduce((a, b) => a + b, 0) - 1) < 1e-12);

  const negative = predictProbabilities(makeModel({ base_score: [-1000, -1000] }), [0]);
  assert.ok(negative.every(Number.isFinite));
  assert.ok(Math.abs(negative[0] - 0.5) < 1e-12);
  assert.ok(Math.abs(negative.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test('predictRaw accepts arrays and name-keyed objects, and rejects invalid models', () => {
  const model = makeModel({
    feature_names: ['a', 'b'],
    n_features: 2,
    trees: [{ class: 1, ...splitTree(1, 2.5, 3, -3) }],
  });
  assert.deepEqual(predictRaw(model, [9, 1]), [0, 3]);
  assert.deepEqual(predictRaw(model, { a: 9, b: 1 }), [0, 3]);
  assert.deepEqual(predictRaw(model, { a: 9, b: 9 }), [0, -3]);
  assert.deepEqual(predictRaw(model, { a: 9 }), [0, -3]);

  assert.throws(() => predictRaw({}, [1]), /Invalid model/);
  assert.throws(() => predictRaw('nope', [1]), /Invalid model/);
  assert.throws(() => predictProbabilities({ schema: 'wrong' }, [1]), /Invalid model/);
});
