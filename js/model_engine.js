/**
 * PawPage gradient-boosted tree engine (schema: pawpage-gbdt-v1).
 *
 * Pure ES module. Runs in the browser and in Node 24.
 * All inference happens locally; this file makes no network requests.
 */

export const MODEL_SCHEMA = 'pawpage-gbdt-v1';

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function isInteger(value, min, max) {
  return Number.isInteger(value) && value >= min && value <= max;
}

/**
 * Validate an object against the pawpage-gbdt-v1 contract.
 * Returns { valid: boolean, errors: string[] } and never throws.
 */
export function validateModel(model) {
  const errors = [];

  if (!isPlainObject(model)) {
    return { valid: false, errors: ['Model must be a JSON object.'] };
  }

  if (model.schema !== MODEL_SCHEMA) {
    errors.push(`schema must be "${MODEL_SCHEMA}".`);
  }
  if (typeof model.is_fixture !== 'boolean') {
    errors.push('is_fixture must be a boolean.');
  }
  if (typeof model.model_version !== 'string' || model.model_version.trim() === '') {
    errors.push('model_version must be a non-empty string.');
  }
  if (typeof model.created !== 'string' || !DATE_RE.test(model.created)) {
    errors.push('created must be a YYYY-MM-DD date string.');
  }
  if (typeof model.task !== 'string' || model.task.trim() === '') {
    errors.push('task must be a non-empty string.');
  }

  const classes = model.classes;
  const nClasses = Array.isArray(classes) ? classes.length : 0;
  if (!Array.isArray(classes) || nClasses === 0) {
    errors.push('classes must be a non-empty array.');
  } else {
    if (model.task === 'adoption_speed_5class' && nClasses !== 5) {
      errors.push('classes must contain 5 entries for task "adoption_speed_5class".');
    }
    const seen = new Set();
    classes.forEach((cls, i) => {
      if (typeof cls !== 'string' && typeof cls !== 'number') {
        errors.push(`classes[${i}] must be a string or number.`);
      } else if (seen.has(String(cls))) {
        errors.push(`classes[${i}] duplicates class "${String(cls)}".`);
      } else {
        seen.add(String(cls));
      }
    });
  }

  if (!Array.isArray(model.class_labels) || model.class_labels.length !== nClasses) {
    errors.push('class_labels must be an array with the same length as classes.');
  } else {
    model.class_labels.forEach((label, i) => {
      if (typeof label !== 'string' || label.trim() === '') {
        errors.push(`class_labels[${i}] must be a non-empty string.`);
      }
    });
  }

  const featureNames = model.feature_names;
  const nFeatures = Array.isArray(featureNames) ? featureNames.length : 0;
  if (!Array.isArray(featureNames) || nFeatures === 0) {
    errors.push('feature_names must be a non-empty array.');
  } else {
    const seen = new Set();
    featureNames.forEach((name, i) => {
      if (typeof name !== 'string' || name.trim() === '') {
        errors.push(`feature_names[${i}] must be a non-empty string.`);
      } else if (seen.has(name)) {
        errors.push(`feature_names[${i}] duplicates feature "${name}".`);
      } else {
        seen.add(name);
      }
    });
  }

  if (!Number.isInteger(model.n_features) || model.n_features !== nFeatures) {
    errors.push('n_features must be an integer equal to feature_names.length.');
  }

  const base = model.base_score;
  if (isFiniteNumber(base)) {
    // A scalar base score applies to every class.
  } else if (Array.isArray(base)) {
    if (base.length !== nClasses) {
      errors.push('base_score array must have one entry per class.');
    }
    base.forEach((value, i) => {
      if (!isFiniteNumber(value)) {
        errors.push(`base_score[${i}] must be a finite number.`);
      }
    });
  } else {
    errors.push('base_score must be a finite number or an array of finite numbers.');
  }

  if (!Array.isArray(model.trees)) {
    errors.push('trees must be an array.');
  } else if (nClasses > 0) {
    model.trees.forEach((tree, treeIndex) => {
      const prefix = `trees[${treeIndex}]`;
      if (!isPlainObject(tree)) {
        errors.push(`${prefix} must be an object.`);
        return;
      }
      if (!isInteger(tree.class, 0, nClasses - 1)) {
        errors.push(`${prefix}.class must be an integer class index between 0 and ${nClasses - 1}.`);
      }
      if (!Array.isArray(tree.nodes) || tree.nodes.length === 0) {
        errors.push(`${prefix}.nodes must be a non-empty array.`);
        return;
      }

      const nodes = tree.nodes;
      nodes.forEach((node, nodeIndex) => {
        const np = `${prefix}.nodes[${nodeIndex}]`;
        if (!isPlainObject(node)) {
          errors.push(`${np} must be an object.`);
          return;
        }
        const hasLeafValue = Object.prototype.hasOwnProperty.call(node, 'v');
        const hasSplit = ['f', 't', 'l', 'r'].some((key) =>
          Object.prototype.hasOwnProperty.call(node, key),
        );

        if (hasLeafValue) {
          if (!isFiniteNumber(node.v)) {
            errors.push(`${np}.v must be a finite number.`);
          }
          if (hasSplit) {
            errors.push(`${np} cannot be both a leaf and an internal node.`);
          }
          return;
        }

        if (!isInteger(node.f, 0, Math.max(nFeatures - 1, -1))) {
          errors.push(`${np}.f must be a feature index between 0 and ${nFeatures - 1}.`);
        }
        if (!isFiniteNumber(node.t)) {
          errors.push(`${np}.t must be a finite number.`);
        }
        if (!isInteger(node.l, 0, nodes.length - 1)) {
          errors.push(`${np}.l must be a valid node index.`);
        }
        if (!isInteger(node.r, 0, nodes.length - 1)) {
          errors.push(`${np}.r must be a valid node index.`);
        }
        if (node.dl !== 0 && node.dl !== 1) {
          errors.push(`${np}.dl must be 0 or 1.`);
        }
        if (node.mt !== 0 && node.mt !== 1 && node.mt !== 2) {
          errors.push(`${np}.mt must be 0, 1, or 2.`);
        }
      });

      // Ensure every internal node is part of a finite tree (no cycles).
      const state = new Uint8Array(nodes.length); // 0 = unseen, 1 = on stack, 2 = done
      const stack = [{ index: 0, exit: false }];
      while (stack.length > 0) {
        const frame = stack.pop();
        const node = nodes[frame.index];
        if (!isPlainObject(node)) continue;
        if (frame.exit) {
          state[frame.index] = 2;
          continue;
        }
        if (state[frame.index] === 1) {
          errors.push(`${prefix}.nodes contains a cycle.`);
          break;
        }
        if (state[frame.index] === 2) continue;
        state[frame.index] = 1;
        stack.push({ index: frame.index, exit: true });
        for (const child of [node.r, node.l]) {
          if (isInteger(child, 0, nodes.length - 1)) {
            if (state[child] === 1) {
              errors.push(`${prefix}.nodes contains a cycle.`);
              stack.length = 0;
              break;
            }
            if (state[child] === 0) {
              stack.push({ index: child, exit: false });
            }
          }
        }
      }
    });
  }

  return { valid: errors.length === 0, errors };
}

function normalizeFeature(value) {
  if (value === null || value === undefined) return NaN;
  if (typeof value === 'number') return value;
  const numeric = Number(value);
  return Number.isNaN(numeric) ? NaN : numeric;
}

function featureValuesToVector(model, featureValues) {
  if (Array.isArray(featureValues) || ArrayBuffer.isView(featureValues)) {
    return Array.from(featureValues, normalizeFeature);
  }
  if (featureValues !== null && typeof featureValues === 'object') {
    return model.feature_names.map((name) => normalizeFeature(featureValues[name]));
  }
  throw new TypeError('featureValues must be an array or an object keyed by feature name.');
}

function evaluateTree(tree, values, featureCount) {
  const nodes = tree.nodes;
  let index = 0;
  // A valid tree cannot visit more nodes than it contains without cycling.
  for (let steps = 0; steps <= nodes.length; steps += 1) {
    const node = nodes[index];
    if (!node || typeof node !== 'object') {
      throw new Error(`Malformed tree: node ${index} is missing.`);
    }
    if (Object.prototype.hasOwnProperty.call(node, 'v')) {
      return node.v;
    }

    if (!isInteger(node.f, 0, featureCount - 1)) {
      throw new Error(`Malformed tree: node ${index} has an invalid feature index.`);
    }
    const x = values[node.f];
    let goLeft;

    if (Number.isNaN(x)) {
      // Missing values: mt of 0 or 2 follows default direction dl; mt of 1
      // only redirects explicit zeros, so a missing value falls through to
      // the comparison (NaN <= t is false -> right).
      if (node.mt === 0 || node.mt === 2) {
        goLeft = node.dl === 1;
      } else {
        goLeft = false;
      }
    } else if (node.mt === 1 && x === 0) {
      goLeft = node.dl === 1;
    } else {
      goLeft = x <= node.t;
    }

    index = goLeft ? node.l : node.r;
  }
  throw new Error('Malformed tree: traversal did not reach a leaf (possible cycle).');
}

/**
 * Compute raw class scores (logits before softmax).
 *
 * featureValues may be an array ordered like model.feature_names, or an
 * object keyed by feature name. The result is aligned with model.classes.
 */
export function predictRaw(model, featureValues) {
  const check = validateModel(model);
  if (!check.valid) {
    throw new Error(`Invalid model: ${check.errors[0]}`);
  }

  const values = featureValuesToVector(model, featureValues);
  const nClasses = model.classes.length;
  const featureCount = model.feature_names.length;
  const raw = new Array(nClasses);

  for (let cls = 0; cls < nClasses; cls += 1) {
    raw[cls] = Array.isArray(model.base_score) ? model.base_score[cls] : model.base_score;
  }

  for (const tree of model.trees) {
    raw[tree.class] += evaluateTree(tree, values, featureCount);
  }

  return raw;
}

/**
 * Numerically stable softmax over raw class scores.
 * Returns probabilities aligned with model.classes that sum to 1.
 */
export function predictProbabilities(model, featureValues) {
  const raw = predictRaw(model, featureValues);
  let max = -Infinity;
  for (const value of raw) {
    if (value > max) max = value;
  }

  let sum = 0;
  const exps = raw.map((value) => {
    const e = Math.exp(value - max);
    sum += e;
    return e;
  });

  return exps.map((e) => e / sum);
}

/**
 * Fetch and validate a model JSON file. Not used by the Node tests.
 */
export async function loadModel(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Could not load model (${response.status}) from ${url}.`);
  }

  let model;
  try {
    model = await response.json();
  } catch {
    throw new Error(`Model file at ${url} is not valid JSON.`);
  }

  const check = validateModel(model);
  if (!check.valid) {
    throw new Error(`Invalid model file at ${url}: ${check.errors.join(' ')}`);
  }
  return model;
}
