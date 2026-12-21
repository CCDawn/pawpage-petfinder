import test from 'node:test';
import assert from 'node:assert/strict';
import {
  HEALTH_LABELS,
  displayPercents,
  formatAge,
  formatMoney,
  formatProfileMeta,
  longStayRisk,
  riskBand,
  typeLabel,
} from '../js/outlook.js';

test('displayPercents rounds to one decimal and always sums to exactly 100.0', () => {
  const cases = [
    [0.678, 0.257, 0.053, 0.009, 0.002],
    [0.194, 0.32, 0.35, 0.1, 0.036],
    [1, 0, 0, 0, 0],
    [0.2, 0.2, 0.2, 0.2, 0.2],
    [0.333333, 0.333333, 0.333334, 0, 0],
    [0.111111, 0.222222, 0.333333, 0.222222, 0.111112],
  ];

  for (const probs of cases) {
    const shown = displayPercents(probs);
    assert.equal(shown.length, probs.length);
    assert.ok(shown.every((value) => Number.isFinite(value) && value >= 0));
    const tenths = shown.reduce((sum, value) => sum + Math.round(value * 10), 0);
    assert.equal(tenths, 1000, `sum for ${probs.join(',')} was ${shown.join(',')}`);
  }

  assert.deepEqual(displayPercents([]), []);
});

test('longStayRisk is P(class 3) + P(class 4) and riskBand uses fixed thresholds', () => {
  const probs = [0.2, 0.3, 0.3, 0.12, 0.08];
  assert.ok(Math.abs(longStayRisk(probs) - 0.2) < 1e-12);

  assert.equal(riskBand(0).key, 'low');
  assert.equal(riskBand(0.2499).key, 'low');
  assert.equal(riskBand(0.25).key, 'moderate');
  assert.equal(riskBand(0.4999).key, 'moderate');
  assert.equal(riskBand(0.5).key, 'high');
  assert.equal(riskBand(0.9).key, 'high');
  assert.match(riskBand(0.1).label, /lower/i);
  assert.match(riskBand(0.9).label, /higher/i);
});

test('formatAge, formatMoney, typeLabel and formatProfileMeta format cleanly', () => {
  assert.equal(formatAge(0), 'Age unknown');
  assert.equal(formatAge(1), '1 month');
  assert.equal(formatAge(3), '3 months');
  assert.equal(formatAge(12), '1 yr');
  assert.equal(formatAge(24), '2 yrs');
  assert.equal(formatAge(30), '2 yrs 6 mo');
  assert.equal(formatAge(108), '9 yrs');

  assert.equal(formatMoney(0), '$0');
  assert.equal(formatMoney(5), '$5');
  assert.equal(formatMoney(12.5), '$12.50');
  assert.equal(formatMoney(-3), '$0');
  assert.equal(formatMoney('40'), '$40');

  assert.equal(typeLabel('cat'), 'Cat');
  assert.equal(typeLabel('dog'), 'Dog');

  assert.equal(
    formatProfileMeta({ pet_type: 'cat', age_months: 30, breed1: 'Domestic shorthair', quantity: 1 }),
    'Cat · 2 yrs 6 mo · Domestic shorthair',
  );
  assert.equal(
    formatProfileMeta({ pet_type: 'dog', age_months: 0, quantity: 2 }),
    'Dog · Age unknown · 2 pets listed together',
  );
  assert.equal(HEALTH_LABELS[1], 'Healthy');
});
