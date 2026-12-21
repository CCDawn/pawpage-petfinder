/**
 * PawPage canonical feature builder.
 *
 * Pure ES module shared by the builder, PawPage and (by mirror) the Python
 * training notebook. Keep the formulas in sync with README.md.
 */

export const FEATURE_NAMES = Object.freeze([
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

export const PROFILE_LIMITS = Object.freeze({
  name: 80,
  breed: 80,
  color: 60,
  description: 5000,
  ageMonthsMax: 360,
  stateCodeMax: 20,
});

export const PROFILE_DEFAULTS = Object.freeze({
  pet_type: 'dog',
  name: '',
  age_months: 0,
  gender: 3,
  breed1: '',
  breed2: '',
  color1: '',
  color2: '',
  color3: '',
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
  description: '',
});

/** Convert a value to a finite number, or null when it is not numeric. */
function finiteNumber(value) {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function asString(value) {
  if (typeof value === 'string') return value;
  if (value === null || value === undefined) return '';
  return String(value);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function clampInt(value, min, max, fallback) {
  const parsed = finiteNumber(value);
  if (parsed === null) return fallback;
  return clamp(Math.trunc(parsed), min, max);
}

function enumOr(value, allowed, fallback) {
  const parsed = finiteNumber(value);
  if (parsed === null) return fallback;
  return allowed.includes(parsed) ? parsed : fallback;
}

function positiveIntOrZero(value) {
  const parsed = finiteNumber(value);
  if (parsed === null || parsed <= 0) return 0;
  return Math.floor(parsed);
}

function nonNegativeNumber(value) {
  const parsed = finiteNumber(value);
  if (parsed === null || parsed < 0) return 0;
  return parsed === 0 ? 0 : parsed;
}

function codePointLength(text) {
  return [...text].length;
}

function truncateCodePoints(text, max) {
  const points = [...text];
  return points.length <= max ? text : points.slice(0, max).join('');
}

function safeTrimmedString(value) {
  return asString(value).trim();
}

/**
 * Build all 22 canonical features from a profile.
 * Every returned value is a finite number (no NaN or Infinity).
 */
export function buildFeatures(profile) {
  const source = profile !== null && typeof profile === 'object' ? profile : {};

  const petType = safeTrimmedString(source.pet_type).toLowerCase();
  const type = petType === 'dog' ? 1 : petType === 'cat' ? 2 : 0;

  const rawAge = finiteNumber(source.age_months);
  const ageMonths = clamp(rawAge === null ? 0 : rawAge, 0, PROFILE_LIMITS.ageMonthsMax);

  const breed1 = safeTrimmedString(source.breed1);
  const breed2 = safeTrimmedString(source.breed2);
  const breedCount = (breed1 !== '' ? 1 : 0) + (breed2 !== '' ? 1 : 0);

  const colorCount = [source.color1, source.color2, source.color3]
    .map(safeTrimmedString)
    .filter((color) => color !== '').length;

  const rawQuantity = finiteNumber(source.quantity);
  const quantity = rawQuantity === null ? 1 : Math.max(1, Math.floor(rawQuantity));

  const trimmedName = safeTrimmedString(source.name);
  const trimmedDescription = safeTrimmedString(source.description);
  const descriptionWords =
    trimmedDescription === ''
      ? 0
      : trimmedDescription.split(/\s+/).filter(Boolean).length;

  return {
    type,
    age_months: ageMonths,
    age_log1p: Math.log(1 + ageMonths),
    age_is_unknown: ageMonths <= 0 ? 1 : 0,
    gender: enumOr(source.gender, [1, 2, 3], 3),
    breed_count: breedCount,
    color_count: colorCount,
    maturity_size: clampInt(source.maturity_size, 0, 4, 0),
    fur_length: clampInt(source.fur_length, 0, 3, 0),
    vaccinated: enumOr(source.vaccinated, [1, 2, 3], 3),
    dewormed: enumOr(source.dewormed, [1, 2, 3], 3),
    sterilized: enumOr(source.sterilized, [1, 2, 3], 3),
    health: clampInt(source.health, 0, 3, 0),
    quantity,
    fee: nonNegativeNumber(source.fee),
    state_code: clampInt(source.state_code, 0, PROFILE_LIMITS.stateCodeMax, 0),
    video_amt: positiveIntOrZero(source.video_amt),
    photo_amt: positiveIntOrZero(source.photo_amt),
    has_name: trimmedName !== '' ? 1 : 0,
    name_len: codePointLength(trimmedName),
    desc_len: codePointLength(trimmedDescription),
    desc_words: descriptionWords,
  };
}

/**
 * Return the feature vector ordered exactly like featureNames.
 * Throws when the model asks for a feature PawPage does not know.
 */
export function featureVector(profile, featureNames) {
  if (!Array.isArray(featureNames)) {
    throw new TypeError('featureNames must be an array of feature names.');
  }
  const features = buildFeatures(profile);
  return featureNames.map((name) => {
    if (typeof name !== 'string' || !Object.prototype.hasOwnProperty.call(features, name)) {
      throw new Error(`Unknown feature requested by model: "${String(name)}"`);
    }
    return features[name];
  });
}

/**
 * Normalize an arbitrary profile object into a clean, URL-safe profile with
 * a fixed key order. Used before encoding share links and when reading them.
 */
export function sanitizeProfile(profile) {
  const source = profile !== null && typeof profile === 'object' ? profile : {};
  const petTypeRaw = safeTrimmedString(source.pet_type).toLowerCase();
  const petType = petTypeRaw === 'cat' ? 'cat' : 'dog';
  const rawAge = finiteNumber(source.age_months);
  const ageMonths = clamp(
    rawAge === null ? 0 : rawAge,
    0,
    PROFILE_LIMITS.ageMonthsMax,
  );
  const rawFee = nonNegativeNumber(source.fee);
  const rawQuantity = finiteNumber(source.quantity);

  return {
    pet_type: petType,
    name: truncateCodePoints(safeTrimmedString(source.name), PROFILE_LIMITS.name),
    age_months: ageMonths,
    gender: enumOr(source.gender, [1, 2, 3], 3),
    breed1: truncateCodePoints(safeTrimmedString(source.breed1), PROFILE_LIMITS.breed),
    breed2: truncateCodePoints(safeTrimmedString(source.breed2), PROFILE_LIMITS.breed),
    color1: truncateCodePoints(safeTrimmedString(source.color1), PROFILE_LIMITS.color),
    color2: truncateCodePoints(safeTrimmedString(source.color2), PROFILE_LIMITS.color),
    color3: truncateCodePoints(safeTrimmedString(source.color3), PROFILE_LIMITS.color),
    maturity_size: clampInt(source.maturity_size, 0, 4, 0),
    fur_length: clampInt(source.fur_length, 0, 3, 0),
    vaccinated: enumOr(source.vaccinated, [1, 2, 3], 3),
    dewormed: enumOr(source.dewormed, [1, 2, 3], 3),
    sterilized: enumOr(source.sterilized, [1, 2, 3], 3),
    health: clampInt(source.health, 0, 3, 0),
    quantity: rawQuantity === null ? 1 : Math.max(1, Math.floor(rawQuantity)),
    fee: rawFee,
    state_code: clampInt(source.state_code, 0, PROFILE_LIMITS.stateCodeMax, 0),
    video_amt: positiveIntOrZero(source.video_amt),
    photo_amt: positiveIntOrZero(source.photo_amt),
    description: truncateCodePoints(
      safeTrimmedString(source.description),
      PROFILE_LIMITS.description,
    ),
  };
}
