import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FEATURE_NAMES,
  PROFILE_DEFAULTS,
  PROFILE_LIMITS,
  buildFeatures,
  featureVector,
  sanitizeProfile,
} from '../js/features.js';

test('FEATURE_NAMES lists the 22 canonical features in contract order', () => {
  assert.equal(FEATURE_NAMES.length, 22);
  assert.ok(Object.isFrozen(FEATURE_NAMES));
  assert.deepEqual([...FEATURE_NAMES], [
    'type',
    'age_months',
    'age_log1p',
    'age_is_unknown',
    'gender',
    'breed_count',
    'color_count',
    'maturity_size',
    'fur_length',
    'vaccinated',
    'dewormed',
    'sterilized',
    'health',
    'quantity',
    'fee',
    'state_code',
    'video_amt',
    'photo_amt',
    'has_name',
    'name_len',
    'desc_len',
    'desc_words',
  ]);
});

test('missing and empty profiles fall back to finite defaults', () => {
  for (const input of [undefined, null, {}]) {
    const features = buildFeatures(input);
    assert.deepEqual(Object.keys(features), [...FEATURE_NAMES]);
    assert.ok(Object.values(features).every((value) => typeof value === 'number' && Number.isFinite(value)));
  }

  assert.deepEqual(buildFeatures({}), {
    type: 0,
    age_months: 0,
    age_log1p: 0,
    age_is_unknown: 1,
    gender: 3,
    breed_count: 0,
    color_count: 0,
    maturity_size: 0,
    fur_length: 0,
    vaccinated: 3,
    dewormed: 3,
    sterilized: 3,
    health: 0,
    quantity: 1,
    fee: 0,
    state_code: 0,
    video_amt: 0,
    photo_amt: 0,
    has_name: 0,
    name_len: 0,
    desc_len: 0,
    desc_words: 0,
  });

  const defaults = buildFeatures(PROFILE_DEFAULTS);
  assert.equal(defaults.type, 1);
  assert.equal(defaults.gender, 3);
  assert.equal(defaults.vaccinated, 3);
  assert.equal(defaults.quantity, 1);
  assert.equal(defaults.age_is_unknown, 1);
});

test('type maps dog to 1, cat to 2 and anything else to 0', () => {
  assert.equal(buildFeatures({ pet_type: 'dog' }).type, 1);
  assert.equal(buildFeatures({ pet_type: ' Cat ' }).type, 2);
  assert.equal(buildFeatures({ pet_type: 'CAT' }).type, 2);
  assert.equal(buildFeatures({ pet_type: 'bird' }).type, 0);
  assert.equal(buildFeatures({ pet_type: '' }).type, 0);
});

test('age features handle zero, clamping and invalid input', () => {
  const young = buildFeatures({ age_months: 24 });
  assert.equal(young.age_months, 24);
  assert.ok(Math.abs(young.age_log1p - Math.log(25)) < 1e-12);
  assert.equal(young.age_is_unknown, 0);

  const zero = buildFeatures({ age_months: 0 });
  assert.equal(zero.age_months, 0);
  assert.equal(zero.age_log1p, 0);
  assert.equal(zero.age_is_unknown, 1);

  const negative = buildFeatures({ age_months: -6 });
  assert.equal(negative.age_months, 0);
  assert.equal(negative.age_is_unknown, 1);

  const old = buildFeatures({ age_months: 9999 });
  assert.equal(old.age_months, PROFILE_LIMITS.ageMonthsMax);
  assert.equal(old.age_is_unknown, 0);
  assert.ok(Math.abs(old.age_log1p - Math.log(1 + PROFILE_LIMITS.ageMonthsMax)) < 1e-12);

  assert.equal(buildFeatures({ age_months: '18' }).age_months, 18);
  assert.equal(buildFeatures({ age_months: 'abc' }).age_is_unknown, 1);
  assert.equal(buildFeatures({ age_months: NaN }).age_is_unknown, 1);
});

test('description and name lengths are Unicode code-point aware', () => {
  const unicode = buildFeatures({ name: '  猫猫  ', description: '  Café 🐶 猫  ' });
  assert.equal(unicode.has_name, 1);
  assert.equal(unicode.name_len, 2);
  assert.equal(unicode.desc_len, 8);
  assert.equal(unicode.desc_words, 3);

  const emoji = buildFeatures({ description: '🐶'.repeat(10) });
  assert.equal(emoji.desc_len, 10);
  assert.equal(emoji.desc_words, 1);

  const blank = buildFeatures({ name: '   ', description: '  \n\t ' });
  assert.equal(blank.has_name, 0);
  assert.equal(blank.name_len, 0);
  assert.equal(blank.desc_len, 0);
  assert.equal(blank.desc_words, 0);

  // buildFeatures measures the trimmed string; sanitizeProfile is what truncates.
  assert.equal(buildFeatures({ name: 'A'.repeat(100) }).name_len, 100);
});

test('breed, colour, enum and numeric clamps follow the canonical formulas', () => {
  const features = buildFeatures({
    breed1: ' Mixed breed ',
    breed2: 'Retriever mix',
    color1: 'Black',
    color2: ' ',
    color3: 'Cream',
    gender: 9,
    maturity_size: 99,
    fur_length: -3,
    vaccinated: '1',
    dewormed: 2,
    sterilized: 7,
    health: 99,
    quantity: 0,
    fee: -5,
    state_code: 99,
    video_amt: '2',
    photo_amt: -4,
  });
  assert.equal(features.breed_count, 2);
  assert.equal(features.color_count, 2);
  assert.equal(features.gender, 3);
  assert.equal(features.maturity_size, 4);
  assert.equal(features.fur_length, 0);
  assert.equal(features.vaccinated, 1);
  assert.equal(features.dewormed, 2);
  assert.equal(features.sterilized, 3);
  assert.equal(features.health, 3);
  assert.equal(features.quantity, 1);
  assert.equal(features.fee, 0);
  assert.equal(features.state_code, 20);
  assert.equal(features.video_amt, 2);
  assert.equal(features.photo_amt, 0);

  const fractional = buildFeatures({
    quantity: 2.9,
    fee: '25.5',
    video_amt: 1.9,
    photo_amt: '3',
    state_code: -1,
  });
  assert.equal(fractional.quantity, 2);
  assert.equal(fractional.fee, 25.5);
  assert.equal(fractional.video_amt, 1);
  assert.equal(fractional.photo_amt, 3);
  assert.equal(fractional.state_code, 0);

  assert.equal(buildFeatures({ breed1: ' ', breed2: '' }).breed_count, 0);
  assert.equal(buildFeatures({ color1: '', color2: '', color3: '' }).color_count, 0);
});

test('sanitizeProfile truncates, clamps, coerces and drops unknown keys', () => {
  const sanitized = sanitizeProfile({
    pet_type: 'CAT',
    name: `  ${'A'.repeat(90)}  `,
    age_months: 9999,
    gender: 9,
    breed1: 'B'.repeat(90),
    color1: 'C'.repeat(70),
    description: '🐶'.repeat(5001),
    fee: -10,
    photo_amt: 2.9,
    video_amt: -1,
    quantity: 0,
    state_code: 99,
    maturity_size: 8,
    fur_length: 8,
    vaccinated: 0,
    health: 9,
    unknown_key: 'drop me',
  });

  assert.deepEqual(Object.keys(sanitized), [
    'pet_type',
    'name',
    'age_months',
    'gender',
    'breed1',
    'breed2',
    'color1',
    'color2',
    'color3',
    'maturity_size',
    'fur_length',
    'vaccinated',
    'dewormed',
    'sterilized',
    'health',
    'quantity',
    'fee',
    'state_code',
    'video_amt',
    'photo_amt',
    'description',
  ]);
  assert.equal(sanitized.pet_type, 'cat');
  assert.equal(sanitized.name.length, PROFILE_LIMITS.name);
  assert.equal(sanitized.age_months, PROFILE_LIMITS.ageMonthsMax);
  assert.equal(sanitized.gender, 3);
  assert.equal(sanitized.breed1.length, PROFILE_LIMITS.breed);
  assert.equal(sanitized.color1.length, PROFILE_LIMITS.color);
  assert.equal([...sanitized.description].length, PROFILE_LIMITS.description);
  assert.equal(sanitized.fee, 0);
  assert.equal(sanitized.photo_amt, 2);
  assert.equal(sanitized.video_amt, 0);
  assert.equal(sanitized.quantity, 1);
  assert.equal(sanitized.state_code, 20);
  assert.equal(sanitized.maturity_size, 4);
  assert.equal(sanitized.fur_length, 3);
  assert.equal(sanitized.vaccinated, 3);
  assert.equal(sanitized.health, 3);
  assert.equal(Object.hasOwn(sanitized, 'unknown_key'), false);

  assert.equal(sanitizeProfile(null).pet_type, 'dog');
  assert.equal(sanitizeProfile({ pet_type: 'bird' }).pet_type, 'dog');
  assert.equal(sanitizeProfile({ pet_type: 'cat' }).pet_type, 'cat');
});

test('featureVector maps by model feature_names and rejects unknown names', () => {
  const profile = {
    pet_type: 'cat',
    age_months: 30,
    name: 'Luna',
    photo_amt: 3,
    description: 'Gentle cat',
  };
  const features = buildFeatures(profile);
  const vector = featureVector(profile, [...FEATURE_NAMES]);
  assert.deepEqual(vector, FEATURE_NAMES.map((name) => features[name]));

  const reversed = [...FEATURE_NAMES].reverse();
  assert.deepEqual(featureVector(profile, reversed), reversed.map((name) => features[name]));

  assert.throws(() => featureVector(profile, ['type', 'mystery_feature']), /Unknown feature/);
  assert.throws(() => featureVector(profile, 'type'), /featureNames must be an array/);
});
