/**
 * PawPage builder controller.
 *
 * Loads model/model.json and data/examples.json, validates the profile form,
 * runs buildFeatures -> featureVector -> predictProbabilities entirely in the
 * browser, renders the outlook, explanation and guidance, then builds the
 * share link, preview and 1200x630 share card. No network calls beyond the
 * static model and examples files in this folder.
 */

import { loadModel, predictProbabilities } from './model_engine.js';
import {
  PROFILE_DEFAULTS,
  PROFILE_LIMITS,
  buildFeatures,
  featureVector,
  sanitizeProfile,
} from './features.js';
import { encodeProfile } from './urlstate.js';
import {
  HEALTH_LABELS,
  displayPercents,
  formatAge,
  formatMoney,
  formatProfileMeta,
  riskBand,
  typeLabel,
} from './outlook.js';

const FIELD_IDS = Object.freeze([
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
  'quantity',
  'fee',
  'state_code',
  'photo_amt',
  'video_amt',
  'health',
  'vaccinated',
  'dewormed',
  'sterilized',
  'description',
]);

const FIELD_LABELS = Object.freeze({
  pet_type: 'Pet type',
  name: 'Name',
  age_months: 'Age in months',
  gender: 'Gender',
  breed1: 'Breed / primary mix',
  breed2: 'Second breed',
  color1: 'Primary colour',
  color2: 'Second colour',
  color3: 'Third colour',
  maturity_size: 'Maturity size',
  fur_length: 'Fur length',
  quantity: 'Pets listed together',
  fee: 'Adoption fee',
  state_code: 'State code',
  photo_amt: 'Photos in the listing',
  video_amt: 'Videos in the listing',
  health: 'Health status',
  vaccinated: 'Vaccinated',
  dewormed: 'Dewormed',
  sterilized: 'Sterilized',
  description: 'Description / story',
});

const RISK_INDICES = Object.freeze([3, 4]);
const MAX_PETS = 100;
const MAX_MEDIA = 100;
const MAX_FEE = 100000;

const LONG_STORY_BASE = 'Biscuit is a calm, people-friendly dog who walks nicely on a lead and already knows sit and stay. He enjoys two short walks a day, settles quietly beside the sofa and would suit a home with older children or a single adopter who wants a steady companion. ';

const SANS_FONT = 'ui-sans-serif, system-ui, "Segoe UI", Arial, sans-serif';
const SERIF_FONT = '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif';

const state = {
  model: null,
  examples: [],
  edgePresets: {},
  step: 1,
  evaluated: false,
  stale: false,
  profile: null,
  features: null,
  probs: null,
  shown: null,
  risk: 0,
  band: null,
  relativeLink: '',
  fullLink: '',
};

/* ---------- small helpers ---------- */

function byId(id) {
  return document.getElementById(id);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function codePointLength(text) {
  return [...text].length;
}

function makeLongStory() {
  let text = '';
  while (codePointLength(text) < 1700) text += LONG_STORY_BASE;
  return `${text.trim()} In short, Biscuit is ready to meet a patient family this week.`;
}

function setStatus(message, isError = false) {
  const node = byId('builder-status');
  node.textContent = message;
  node.classList.toggle('is-error', Boolean(isError));
}

/* ---------- presets ---------- */

function buildEdgePresets(examples) {
  const found = Array.isArray(examples)
    ? examples.find((item) => item && item.id === 'adult-dog' && item.profile)
    : null;
  const base = found
    ? found.profile
    : {
      pet_type: 'dog', name: 'Biscuit', age_months: 24, gender: 1, breed1: 'Mixed breed',
      breed2: 'Local mix', color1: 'Tan', color2: 'White', color3: '', maturity_size: 3,
      fur_length: 1, vaccinated: 1, dewormed: 1, sterilized: 1, health: 1, quantity: 1,
      fee: 50, state_code: 4, video_amt: 1, photo_amt: 4,
      description: 'Biscuit is a calm, people-friendly dog who walks nicely on a lead and already knows sit and stay.',
    };

  return {
    'no-desc': {
      label: 'No description',
      profile: { ...base, description: '' },
    },
    'age-zero': {
      label: 'Age 0 (unknown)',
      profile: {
        pet_type: 'cat', name: 'Mystery', age_months: 0, gender: 3,
        breed1: 'Domestic shorthair', breed2: '', color1: 'Orange', color2: '', color3: '',
        maturity_size: 1, fur_length: 1, vaccinated: 1, dewormed: 1, sterilized: 3, health: 1,
        quantity: 1, fee: 0, state_code: 0, video_amt: 0, photo_amt: 2,
        description: 'A rescued cat whose age is not known yet. Friendly, curious and calm indoors, and looking for a patient home.',
      },
    },
    'photo-zero': {
      label: 'Zero photos',
      profile: {
        pet_type: 'dog', name: 'Buddy', age_months: 8, gender: 1,
        breed1: 'Mixed breed', breed2: '', color1: 'Brown', color2: '', color3: '',
        maturity_size: 2, fur_length: 1, vaccinated: 1, dewormed: 1, sterilized: 2, health: 1,
        quantity: 1, fee: 40, state_code: 4, video_amt: 0, photo_amt: 0,
        description: 'Buddy is a young, playful dog who loves fetch and long walks. He is learning basic cues, gets along with other dogs and would suit an active home with a garden or daily park visits.',
      },
    },
    'high-fee': {
      label: 'High fee ($450)',
      profile: { ...base, fee: 450 },
    },
    'mixed-breed': {
      label: 'Mixed breed',
      profile: { ...base, breed1: 'Mixed breed', breed2: 'Retriever mix' },
    },
    'long-desc': {
      label: 'Very long description',
      profile: { ...base, description: makeLongStory() },
    },
  };
}

function resolvePreset(caseId) {
  const example = state.examples.find((item) => item && item.id === caseId && item.profile);
  if (example) return { label: example.label || caseId, profile: example.profile };
  const edge = state.edgePresets[caseId];
  if (edge) return edge;
  return null;
}

/* ---------- form reading, validation & errors ---------- */

function fillForm(profile) {
  const source = profile !== null && typeof profile === 'object' ? profile : {};
  for (const field of FIELD_IDS) {
    const node = byId(field);
    if (!node) continue;
    const value = Object.prototype.hasOwnProperty.call(source, field)
      ? source[field]
      : PROFILE_DEFAULTS[field];
    node.value = value === null || value === undefined ? '' : String(value);
  }
  updateDescriptionCounter();
}

function readRaw() {
  const raw = {};
  for (const field of FIELD_IDS) raw[field] = byId(field).value;
  return raw;
}

function parseFinite(rawValue) {
  const text = String(rawValue ?? '').trim();
  if (text === '') return { empty: true, value: NaN };
  return { empty: false, value: Number(text) };
}

function validateRaw(raw) {
  const errors = [];
  const add = (field, message) => errors.push({ field, message });
  const trimmed = (field) => String(raw[field] ?? '').trim();

  if (codePointLength(trimmed('name')) > PROFILE_LIMITS.name) {
    add('name', `Keep the name to ${PROFILE_LIMITS.name} characters or fewer.`);
  }
  if (codePointLength(trimmed('breed1')) > PROFILE_LIMITS.breed) {
    add('breed1', `Keep the breed to ${PROFILE_LIMITS.breed} characters or fewer.`);
  }
  if (codePointLength(trimmed('breed2')) > PROFILE_LIMITS.breed) {
    add('breed2', `Keep the second breed to ${PROFILE_LIMITS.breed} characters or fewer.`);
  }
  for (const field of ['color1', 'color2', 'color3']) {
    if (codePointLength(trimmed(field)) > PROFILE_LIMITS.color) {
      add(field, `Keep each colour to ${PROFILE_LIMITS.color} characters or fewer.`);
    }
  }

  const age = parseFinite(raw.age_months);
  if (age.empty) {
    add('age_months', 'Enter the age in months — use 0 if the age is unknown.');
  } else if (!Number.isFinite(age.value)) {
    add('age_months', 'Age must be a number of months.');
  } else if (!Number.isInteger(age.value)) {
    add('age_months', 'Use whole months (for example 18).');
  } else if (age.value < 0) {
    add('age_months', 'Age cannot be negative — use 0 if the age is unknown.');
  } else if (age.value > PROFILE_LIMITS.ageMonthsMax) {
    add('age_months', `Age must be ${PROFILE_LIMITS.ageMonthsMax} months (30 years) or less.`);
  }

  const quantity = parseFinite(raw.quantity);
  if (quantity.empty) {
    add('quantity', 'Enter how many pets are listed together — use 1 for a single pet.');
  } else if (!Number.isFinite(quantity.value) || !Number.isInteger(quantity.value)) {
    add('quantity', 'Pets listed together must be a whole number.');
  } else if (quantity.value < 1 || quantity.value > MAX_PETS) {
    add('quantity', `Pets listed together must be from 1 to ${MAX_PETS}.`);
  }

  const fee = parseFinite(raw.fee);
  if (fee.empty) {
    add('fee', 'Enter an adoption fee — use 0 for no fee.');
  } else if (!Number.isFinite(fee.value)) {
    add('fee', 'Adoption fee must be a number.');
  } else if (fee.value < 0) {
    add('fee', 'Adoption fee cannot be negative — use 0 for no fee.');
  } else if (fee.value > MAX_FEE) {
    add('fee', `Adoption fee looks too large — keep it at $${MAX_FEE.toLocaleString('en-US')} or less.`);
  }

  const stateCode = parseFinite(raw.state_code);
  if (stateCode.empty) {
    add('state_code', 'Enter a state code — use 0 if it is not specified.');
  } else if (!Number.isFinite(stateCode.value) || !Number.isInteger(stateCode.value)) {
    add('state_code', 'State code must be a whole number.');
  } else if (stateCode.value < 0 || stateCode.value > PROFILE_LIMITS.stateCodeMax) {
    add('state_code', `State code must be from 0 to ${PROFILE_LIMITS.stateCodeMax} (0 = not specified).`);
  }

  const photos = parseFinite(raw.photo_amt);
  if (photos.empty) {
    add('photo_amt', 'Enter the number of photos — use 0 if there are none yet.');
  } else if (!Number.isFinite(photos.value) || !Number.isInteger(photos.value)) {
    add('photo_amt', 'Photos must be a whole number.');
  } else if (photos.value < 0 || photos.value > MAX_MEDIA) {
    add('photo_amt', `Photos must be from 0 to ${MAX_MEDIA}.`);
  }

  const videos = parseFinite(raw.video_amt);
  if (videos.empty) {
    add('video_amt', 'Enter the number of videos — use 0 if there are none yet.');
  } else if (!Number.isFinite(videos.value) || !Number.isInteger(videos.value)) {
    add('video_amt', 'Videos must be a whole number.');
  } else if (videos.value < 0 || videos.value > MAX_MEDIA) {
    add('video_amt', `Videos must be from 0 to ${MAX_MEDIA}.`);
  }

  const descriptionLength = codePointLength(trimmed('description'));
  if (descriptionLength > PROFILE_LIMITS.description) {
    const over = (descriptionLength - PROFILE_LIMITS.description).toLocaleString('en-US');
    add('description', `The story is ${over} characters over the 5,000-character limit. Shorten it to continue.`);
  }

  if (errors.length > 0) return { valid: false, errors, profile: null };

  const profile = sanitizeProfile({
    pet_type: raw.pet_type === 'cat' ? 'cat' : 'dog',
    name: trimmed('name'),
    age_months: Number(raw.age_months),
    gender: Number(raw.gender),
    breed1: trimmed('breed1'),
    breed2: trimmed('breed2'),
    color1: trimmed('color1'),
    color2: trimmed('color2'),
    color3: trimmed('color3'),
    maturity_size: Number(raw.maturity_size),
    fur_length: Number(raw.fur_length),
    vaccinated: Number(raw.vaccinated),
    dewormed: Number(raw.dewormed),
    sterilized: Number(raw.sterilized),
    health: Number(raw.health),
    quantity: Number(raw.quantity),
    fee: Number(raw.fee),
    state_code: Number(raw.state_code),
    video_amt: Number(raw.video_amt),
    photo_amt: Number(raw.photo_amt),
    description: trimmed('description'),
  });

  return { valid: true, errors: [], profile };
}

function setFieldError(field, message) {
  const input = byId(field);
  const errorNode = byId(`${field}-error`);
  if (errorNode) errorNode.textContent = message || '';
  if (input) {
    if (message) input.setAttribute('aria-invalid', 'true');
    else input.removeAttribute('aria-invalid');
  }
}

function clearFieldErrors() {
  for (const field of FIELD_IDS) setFieldError(field, '');
  const box = byId('form-errors');
  box.hidden = true;
  box.replaceChildren();
}

function showErrors(errors) {
  clearFieldErrors();
  if (!Array.isArray(errors) || errors.length === 0) return;
  for (const { field, message } of errors) setFieldError(field, message);

  const box = byId('form-errors');
  const list = el('ul');
  for (const { field, message } of errors) {
    const item = el('li');
    const link = el('a', null, `${FIELD_LABELS[field] || field}: ${message}`);
    link.href = `#${field}`;
    item.appendChild(link);
    list.appendChild(item);
  }
  const heading = el('h3', null, `Please fix ${errors.length} field${errors.length === 1 ? '' : 's'} before running the evaluation.`);
  box.replaceChildren(heading, list);
  box.hidden = false;
  box.focus();
}

function updateDescriptionCounter() {
  const counter = byId('description-counter');
  const description = byId('description');
  if (!counter || !description) return;
  const trimmed = description.value.trim();
  const chars = codePointLength(trimmed);
  const words = trimmed === '' ? 0 : trimmed.split(/\s+/).filter(Boolean).length;
  const over = chars - PROFILE_LIMITS.description;
  if (over > 0) {
    counter.textContent = `${chars.toLocaleString('en-US')} / 5,000 characters · ${words} words · ${over.toLocaleString('en-US')} over limit`;
    counter.classList.add('counter-over');
  } else {
    counter.textContent = `${chars.toLocaleString('en-US')} / 5,000 characters · ${words} words`;
    counter.classList.remove('counter-over');
  }
}

function clearExampleSelection() {
  for (const btn of byId('example-buttons').querySelectorAll('.example-btn')) {
    btn.setAttribute('aria-pressed', 'false');
  }
}

/* ---------- steps ---------- */

function updateStepper() {
  const buttons = [byId('stepper-1'), byId('stepper-2'), byId('stepper-3')];
  buttons.forEach((btn, index) => {
    const stepNumber = index + 1;
    let enabled = false;
    if (stepNumber === 1) enabled = true;
    else if (stepNumber === 2) enabled = state.evaluated;
    else if (stepNumber === 3) enabled = state.evaluated && !state.stale;
    btn.disabled = !enabled;
    if (state.step === stepNumber) btn.setAttribute('aria-current', 'step');
    else btn.removeAttribute('aria-current');
    btn.classList.toggle('is-done', state.evaluated && stepNumber < state.step);
  });
  byId('continue-to-share-btn').disabled = !(state.evaluated && !state.stale);
  byId('stale-note').hidden = !state.stale;
}

function showStep(stepNumber, { focus = true } = {}) {
  state.step = stepNumber;
  for (const n of [1, 2, 3]) {
    byId(`step-${n}-panel`).hidden = n !== stepNumber;
  }
  updateStepper();
  if (focus) {
    const heading = byId(`step-${stepNumber}-title`);
    if (heading) heading.focus();
  }
}

/* ---------- evaluation ---------- */

function runEvaluation() {
  if (!state.model) {
    setStatus('The model is not loaded yet. Reload the page to try again.', true);
    return false;
  }

  const { valid, errors, profile } = validateRaw(readRaw());
  if (!valid) {
    if (state.evaluated) state.stale = true;
    showErrors(errors);
    updateStepper();
    return false;
  }

  try {
    const features = buildFeatures(profile);
    const vector = featureVector(profile, state.model.feature_names);
    const probs = predictProbabilities(state.model, vector);

    if (
      !Array.isArray(probs)
      || probs.length !== state.model.classes.length
      || probs.some((value) => !Number.isFinite(value))
    ) {
      throw new Error('the model returned an invalid probability vector');
    }
    const total = probs.reduce((sum, value) => sum + value, 0);
    if (Math.abs(total - 1) > 1e-6) {
      throw new Error('the model probabilities did not sum to 1');
    }

    const shown = displayPercents(probs);
    const risk = (shown[3] + shown[4]) / 100;

    state.profile = profile;
    state.features = features;
    state.probs = probs;
    state.shown = shown;
    state.risk = risk;
    state.band = riskBand(risk);
    state.evaluated = true;
    state.stale = false;

    clearFieldErrors();
    renderResults();
    renderPreview();
    updateStepper();
    setStatus(`Evaluation complete for ${profile.name || 'this pet'}. Review the outlook, then continue when ready.`);
    return true;
  } catch (error) {
    const message = error instanceof Error ? error.message : 'unknown error';
    setStatus(`The evaluation could not be completed (${message}). Reload the page and try again.`, true);
    return false;
  }
}

function statusLabel(value) {
  if (value === 1) return 'Yes';
  if (value === 2) return 'No';
  return 'Not sure';
}

function describeMedical(features) {
  const parts = [];
  if (features.vaccinated !== 3) parts.push(`vaccinated: ${statusLabel(features.vaccinated).toLowerCase()}`);
  if (features.dewormed !== 3) parts.push(`dewormed: ${statusLabel(features.dewormed).toLowerCase()}`);
  if (features.sterilized !== 3) parts.push(`sterilized: ${statusLabel(features.sterilized).toLowerCase()}`);
  if (features.health !== 0) parts.push(`health: ${(HEALTH_LABELS[features.health] || 'not specified').toLowerCase()}`);
  return parts.length > 0 ? parts.join(', ') : 'status recorded';
}

function riskFor(profile) {
  const probs = predictProbabilities(state.model, featureVector(profile, state.model.feature_names));
  return probs[3] + probs[4];
}

function renderExplanation({ profile, probs, features }) {
  const baseRisk = probs[3] + probs[4];
  const groups = [
    {
      label: 'Story',
      active: features.desc_len > 0,
      detail: `${features.desc_len.toLocaleString('en-US')} characters · ${features.desc_words} words`,
      neutral: { ...profile, description: '' },
    },
    {
      label: 'Photos',
      active: features.photo_amt > 0,
      detail: `${features.photo_amt} photo${features.photo_amt === 1 ? '' : 's'}`,
      neutral: { ...profile, photo_amt: 0 },
    },
    {
      label: 'Video',
      active: features.video_amt > 0,
      detail: `${features.video_amt} video${features.video_amt === 1 ? '' : 's'}`,
      neutral: { ...profile, video_amt: 0 },
    },
    {
      label: 'Age',
      active: features.age_months > 0,
      detail: formatAge(features.age_months),
      neutral: { ...profile, age_months: 0 },
    },
    {
      label: 'Adoption fee',
      active: features.fee > 0,
      detail: formatMoney(features.fee),
      neutral: { ...profile, fee: 0 },
    },
    {
      label: 'Name',
      active: features.has_name === 1,
      detail: 'a name is shown',
      neutral: { ...profile, name: '' },
    },
    {
      label: 'Medical profile',
      active: features.health !== 0 || features.vaccinated !== 3 || features.dewormed !== 3 || features.sterilized !== 3,
      detail: describeMedical(features),
      neutral: { ...profile, health: 0, vaccinated: 3, dewormed: 3, sterilized: 3 },
    },
    {
      label: 'Group listing',
      active: features.quantity > 1,
      detail: `${features.quantity} pets listed together`,
      neutral: { ...profile, quantity: 1 },
    },
  ];

  const deltas = [];
  for (const group of groups) {
    if (!group.active) continue;
    const deltaPts = (riskFor(group.neutral) - baseRisk) * 100;
    if (Math.abs(deltaPts) >= 0.5) deltas.push({ ...group, deltaPts });
  }
  deltas.sort((a, b) => Math.abs(b.deltaPts) - Math.abs(a.deltaPts));

  const list = byId('explain-list');
  list.replaceChildren();
  if (deltas.length === 0) {
    list.appendChild(el('li', null, 'No single input group moves long-stay risk by 0.5 points or more — this profile sits close to the model’s neutral baseline.'));
  } else {
    for (const item of deltas.slice(0, 4)) {
      const direction = item.deltaPts > 0 ? 'rise' : 'fall';
      const pts = Math.abs(item.deltaPts).toFixed(1);
      list.appendChild(el('li', null, `If “${item.label}” (${item.detail}) were reset to a neutral value, long-stay risk would ${direction} by about ${pts} pts.`));
    }
  }

  const chips = byId('signal-chips');
  chips.replaceChildren();
  const chipTexts = [
    `Type: ${typeLabel(profile.pet_type)}`,
    `Age: ${formatAge(features.age_months)}`,
    `Photos: ${features.photo_amt}`,
    `Videos: ${features.video_amt}`,
    `Story: ${features.desc_words} words`,
    `Breeds: ${features.breed_count}`,
    `Fee: ${formatMoney(features.fee)}`,
    `Health: ${HEALTH_LABELS[features.health] || 'Not specified'}`,
    `Vaccinated: ${statusLabel(features.vaccinated)}`,
    `Sterilized: ${statusLabel(features.sterilized)}`,
    `Region code: ${features.state_code}`,
  ];
  for (const text of chipTexts) chips.appendChild(el('span', 'signal-chip', text));
}

function renderGuidance({ features }) {
  const tips = [];
  if (features.desc_len === 0) {
    tips.push('Add a short story — adopters want to picture daily life with the pet.');
  } else if (features.desc_words < 20) {
    tips.push('Expand the story a little: what is the pet like at home, and who would suit them best?');
  }
  if (features.photo_amt === 0) {
    tips.push('Add clear photos — the listing currently shows no photos, so adopters have little to go on.');
  } else if (features.photo_amt < 3) {
    tips.push('Add one or two more photos — a few clear shots at eye level help adopters picture the pet.');
  }
  if (features.video_amt === 0) {
    tips.push('Add a short video if you can — even 15 seconds of everyday behaviour helps adopters see how the pet moves and acts.');
  }
  if (features.age_months === 0) {
    tips.push('Add an age estimate if you can — 0 is scored as its own indicator, not as a newborn.');
  }
  if (features.fee > 300) {
    tips.push(`Explain what the ${formatMoney(features.fee)} adoption fee covers — a short note helps adopters understand the cost.`);
  }
  if (features.has_name === 0) {
    tips.push('Give the pet a name — named profiles feel more personal on a PawPage.');
  }
  if (features.health >= 3) {
    tips.push('Make the care plan visible — say what the condition needs and what support the adopter will receive.');
  }
  if (features.quantity > 1) {
    tips.push('Say clearly that the pets are a bonded group and should stay together.');
  }
  if (features.breed_count === 0) {
    tips.push('Add a breed or mix guess — “Mixed breed” is fine if the breed is unknown.');
  }
  if (features.vaccinated === 3 || features.dewormed === 3 || features.sterilized === 3) {
    tips.push('Clarify any “Not sure” health fields — vaccination, deworming and sterilisation status help adopters plan vet care.');
  }
  if (features.desc_len > 1200) {
    tips.push('The story is very long — put the most adoption-relevant facts in the first two sentences.');
  }

  const list = byId('guidance-list');
  list.replaceChildren();
  if (tips.length === 0) {
    list.appendChild(el('li', null, 'This profile covers the common basics: story, photos, video, age and name are present. Keep the text specific and honest.'));
    return;
  }
  for (const tip of tips.slice(0, 5)) list.appendChild(el('li', null, tip));
}

function renderResults() {
  const { model, profile, probs, shown, features, band } = state;
  const labels = model.class_labels;
  const classes = model.classes;
  const displayName = profile.name || 'Unnamed pet';
  const riskPct = (shown[3] + shown[4]).toFixed(1);

  let topIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[topIdx]) topIdx = i;
  }
  const topLabel = labels[topIdx];

  byId('result-title').textContent = `${displayName} — adoption outlook`;
  byId('result-subtitle').textContent = `Most likely band: ${topLabel}. Long-stay risk ${riskPct}%. Research-prototype model output only — not an adoption guarantee.`;
  byId('result-top-badge').textContent = `${topLabel} · ${shown[topIdx].toFixed(1)}%`;

  const probList = byId('result-probs');
  probList.replaceChildren();
  for (let i = 0; i < probs.length; i += 1) {
    const row = el('li', 'prob-row');
    if (i === topIdx) row.classList.add('is-top');
    if (RISK_INDICES.includes(i)) row.classList.add('is-risk');
    row.appendChild(el('span', 'prob-label', labels[i] || `Class ${classes[i]}`));
    row.appendChild(el('span', 'prob-value', `${shown[i].toFixed(1)}%`));

    const track = el('span', 'prob-track');
    track.setAttribute('aria-hidden', 'true');
    const fill = el('span', 'prob-fill');
    fill.style.width = `${Math.max(0, Math.min(100, shown[i]))}%`;
    track.appendChild(fill);
    row.appendChild(track);
    probList.appendChild(row);
  }

  const riskCard = byId('risk-card');
  riskCard.classList.remove('is-low', 'is-high');
  if (band.key === 'low') riskCard.classList.add('is-low');
  if (band.key === 'high') riskCard.classList.add('is-high');
  byId('risk-value').textContent = `${riskPct}%`;
  const riskBadge = byId('risk-badge');
  riskBadge.className = `badge badge-${band.key}`;
  riskBadge.textContent = band.label;

  byId('wait-band').textContent = topLabel;
  byId('wait-badge').textContent = `Class ${classes[topIdx]} · ${shown[topIdx].toFixed(1)}%`;
  byId('wait-note').textContent = 'Highest-probability class from the outlook above. Probabilities are not a guarantee.';

  renderExplanation({ profile, probs, features });
  renderGuidance({ features });

  const canvas = byId('share-canvas');
  canvas.setAttribute(
    'aria-label',
    `Share card preview for ${displayName}: long-stay risk ${riskPct}%, most likely band ${topLabel}.`,
  );
}

/* ---------- preview, share link & card ---------- */

function renderPreview() {
  if (!state.profile || !state.probs || !state.band) return;
  const { profile, shown, band, model, probs } = state;
  const displayName = profile.name || 'Unnamed pet';

  byId('preview-name').textContent = displayName;
  byId('preview-meta').textContent = formatProfileMeta(profile);
  byId('preview-story').textContent = profile.description
    || 'No story yet — the shared page will invite the rescue to add one.';
  byId('preview-story').classList.toggle('is-empty', profile.description.length === 0);

  const previewBadge = byId('preview-risk-badge');
  previewBadge.className = `badge badge-${band.key}`;
  previewBadge.textContent = band.label;

  const encoded = encodeProfile(profile);
  const relative = `pawpage.html#p=${encoded}`;
  let full = relative;
  try {
    full = new URL(relative, window.location.href).href;
  } catch {
    full = relative;
  }
  state.relativeLink = relative;
  state.fullLink = full;

  byId('share-link-input').value = full;
  const openLink = byId('open-pawpage-link');
  openLink.href = relative;
  openLink.setAttribute('target', '_blank');
  openLink.setAttribute('rel', 'noopener');

  drawShareCard({
    profile,
    probs,
    shown,
    band,
    displayName,
    labels: model.class_labels,
  });

  const shareStatus = byId('share-status');
  shareStatus.textContent = '';
  shareStatus.classList.remove('is-error');
}

function roundRectPath(ctx, x, y, width, height, radius) {
  const r = Math.max(0, Math.min(radius, width / 2, height / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function drawPaw(ctx, x, y, size, color) {
  const scale = size / 40;
  const toes = [
    [12.5, 16, 3.4, 4.4, -24],
    [18.2, 11.8, 3.2, 4.3, -8],
    [24.4, 11.8, 3.2, 4.3, 8],
    [29.6, 16.2, 3.4, 4.4, 24],
  ];
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = color;
  for (const [cx, cy, rx, ry, degrees] of toes) {
    ctx.beginPath();
    ctx.ellipse(cx * scale, cy * scale, rx * scale, ry * scale, (degrees * Math.PI) / 180, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.ellipse(20 * scale, 28.4 * scale, 9.4 * scale, 8.7 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function fitFont(ctx, text, { weight, size, family, maxWidth, minSize }) {
  let current = size;
  while (current > minSize) {
    ctx.font = `${weight} ${current}px ${family}`;
    if (ctx.measureText(text).width <= maxWidth) return;
    current -= 2;
  }
  ctx.font = `${weight} ${minSize}px ${family}`;
}

function ellipsize(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  const characters = [...text];
  while (characters.length > 1 && ctx.measureText(`${characters.join('')}…`).width > maxWidth) {
    characters.pop();
  }
  return `${characters.join('').trimEnd()}…`;
}

function drawShareCard({ profile, probs, shown, band, displayName, labels }) {
  const canvas = byId('share-canvas');
  if (!canvas || typeof canvas.getContext !== 'function') return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const W = 1200;
  const H = 630;
  if (canvas.width !== W) canvas.width = W;
  if (canvas.height !== H) canvas.height = H;

  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, '#fdf8f1');
  bg.addColorStop(1, '#f1e7d8');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = 'rgba(163, 68, 32, 0.10)';
  ctx.beginPath();
  ctx.arc(1096, 36, 168, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(36, 92, 75, 0.14)';
  ctx.lineWidth = 22;
  ctx.beginPath();
  ctx.arc(600, 690, 150, 0, Math.PI * 2);
  ctx.stroke();

  // Brand mark and wordmark
  roundRectPath(ctx, 64, 50, 58, 58, 16);
  ctx.fillStyle = '#a34420';
  ctx.fill();
  drawPaw(ctx, 64, 50, 58, '#fff8ef');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = '#241d17';
  ctx.font = `800 34px ${SANS_FONT}`;
  ctx.fillText('PawPage', 138, 80);
  ctx.fillStyle = '#63584d';
  ctx.font = `700 17px ${SANS_FONT}`;
  ctx.fillText('AI Fur Good · research prototype', 138, 104);

  // Pet name
  fitFont(ctx, displayName, {
    weight: 700,
    size: 76,
    family: SERIF_FONT,
    maxWidth: 640,
    minSize: 44,
  });
  ctx.fillStyle = '#241d17';
  ctx.fillText(ellipsize(ctx, displayName, 640), 64, 214);

  // Meta line
  ctx.font = `600 26px ${SANS_FONT}`;
  ctx.fillStyle = '#4c4137';
  ctx.fillText(ellipsize(ctx, formatProfileMeta(profile), 660), 64, 262);

  // Risk pill
  const riskText = `${band.label} · ${(shown[3] + shown[4]).toFixed(1)}%`;
  const palette = band.key === 'low'
    ? { bg: '#dff0e8', stroke: '#b9dccd', text: '#174738' }
    : band.key === 'high'
      ? { bg: '#fbe6e4', stroke: '#efc2bd', text: '#7a1d1d' }
      : { bg: '#fbeecb', stroke: '#ecd49b', text: '#624000' };
  ctx.font = `700 22px ${SANS_FONT}`;
  const pillWidth = Math.ceil(ctx.measureText(riskText).width) + 48;
  roundRectPath(ctx, 64, 298, pillWidth, 54, 27);
  ctx.fillStyle = palette.bg;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = palette.stroke;
  ctx.stroke();
  ctx.fillStyle = palette.text;
  ctx.textBaseline = 'middle';
  ctx.fillText(riskText, 88, 326);
  ctx.textBaseline = 'alphabetic';

  // Supporting copy
  ctx.fillStyle = '#3a3028';
  ctx.font = `600 21px ${SANS_FONT}`;
  ctx.fillText('Long-stay risk = P(31–90 days) + P(100+ days / not adopted)', 64, 402);
  ctx.fillStyle = '#63584d';
  ctx.font = `500 20px ${SANS_FONT}`;
  ctx.fillText('Five-class adoption-speed outlook, computed in your browser.', 64, 440);
  ctx.font = `500 19px ${SANS_FONT}`;
  ctx.fillText('Payments, Boost and sponsor match are simulated.', 64, 478);

  // Outlook card
  roundRectPath(ctx, 776, 118, 360, 410, 28);
  ctx.fillStyle = '#fffdf9';
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#e6dac9';
  ctx.stroke();

  ctx.fillStyle = '#63584d';
  ctx.font = `800 16px ${SANS_FONT}`;
  ctx.fillText('5-CLASS OUTLOOK', 800, 158);

  let topIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[topIdx]) topIdx = i;
  }

  for (let i = 0; i < shown.length && i < 5; i += 1) {
    const y = 194 + i * 62;
    const barColor = i === topIdx ? '#245c4b' : (i >= 3 ? '#8b5a14' : '#b85a32');

    ctx.fillStyle = '#3a3028';
    ctx.font = `${i === topIdx ? 800 : 600} 18px ${SANS_FONT}`;
    ctx.fillText(ellipsize(ctx, labels[i] || `Class ${i}`, 232), 800, y);

    ctx.fillStyle = '#241d17';
    ctx.font = `800 18px ${SANS_FONT}`;
    ctx.textAlign = 'right';
    ctx.fillText(`${shown[i].toFixed(1)}%`, 1112, y);
    ctx.textAlign = 'left';

    roundRectPath(ctx, 800, y + 12, 312, 10, 5);
    ctx.fillStyle = '#efe6da';
    ctx.fill();
    const barWidth = Math.max(0, Math.min(312, (312 * shown[i]) / 100));
    if (barWidth > 0) {
      roundRectPath(ctx, 800, y + 12, barWidth, 10, 5);
      ctx.fillStyle = barColor;
      ctx.fill();
    }
  }

  // Footer
  ctx.strokeStyle = '#e0d2bf';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(64, 562);
  ctx.lineTo(1136, 562);
  ctx.stroke();
  ctx.fillStyle = '#63584d';
  ctx.font = `500 19px ${SANS_FONT}`;
  ctx.fillText('Simulated fundraising · payments simulated · not an adoption guarantee', 64, 596);
  ctx.fillStyle = '#a34420';
  ctx.font = `700 19px ${SANS_FONT}`;
  ctx.textAlign = 'right';
  ctx.fillText('Runs in your browser', 1136, 596);
  ctx.textAlign = 'left';
}

function triggerDownload(href, filename) {
  const link = document.createElement('a');
  link.href = href;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function downloadShareCard() {
  const canvas = byId('share-canvas');
  const status = byId('share-status');
  const finish = (message, isError) => {
    status.textContent = message;
    status.classList.toggle('is-error', Boolean(isError));
  };

  if (!canvas || typeof canvas.toBlob !== 'function') {
    if (canvas && typeof canvas.toDataURL === 'function') {
      try {
        triggerDownload(canvas.toDataURL('image/png'), 'pawpage-share-card.png');
        finish('Share card downloaded (1200×630 PNG).', false);
      } catch {
        finish('The share card could not be generated. Try again.', true);
      }
      return;
    }
    finish('The share card is not available in this browser.', true);
    return;
  }

  try {
    canvas.toBlob((blob) => {
      if (!blob) {
        finish('The share card could not be generated. Try again.', true);
        return;
      }
      const url = URL.createObjectURL(blob);
      triggerDownload(url, 'pawpage-share-card.png');
      window.setTimeout(() => URL.revokeObjectURL(url), 2000);
      finish('Share card downloaded (1200×630 PNG).', false);
    }, 'image/png');
  } catch {
    finish('The share card could not be generated. Try again.', true);
  }
}

async function copyText(text) {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to the selection-based fallback below.
  }
  try {
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-1000px';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

async function handleCopyLink() {
  const status = byId('share-status');
  if (!state.fullLink) {
    status.textContent = 'Run the evaluation first to create a share link.';
    status.classList.add('is-error');
    return;
  }
  const ok = await copyText(state.fullLink);
  status.textContent = ok
    ? 'Share link copied to clipboard.'
    : 'Copy failed — select the link field and copy it manually.';
  status.classList.toggle('is-error', !ok);
}

/* ---------- reset, events, loading ---------- */

function resetAll() {
  fillForm(PROFILE_DEFAULTS);
  clearFieldErrors();
  clearExampleSelection();

  state.evaluated = false;
  state.stale = false;
  state.profile = null;
  state.features = null;
  state.probs = null;
  state.shown = null;
  state.risk = 0;
  state.band = null;
  state.relativeLink = '';
  state.fullLink = '';

  byId('result-probs').replaceChildren();
  byId('explain-list').replaceChildren();
  byId('guidance-list').replaceChildren();
  byId('signal-chips').replaceChildren();
  byId('share-link-input').value = '';
  byId('open-pawpage-link').href = 'pawpage.html';
  byId('preview-name').textContent = 'Unnamed pet';
  byId('preview-meta').textContent = '';
  byId('preview-story').textContent = '';
  byId('preview-story').classList.remove('is-empty');
  const previewBadge = byId('preview-risk-badge');
  previewBadge.className = 'badge';
  previewBadge.textContent = '';
  const shareStatus = byId('share-status');
  shareStatus.textContent = '';
  shareStatus.classList.remove('is-error');
  byId('result-title').textContent = 'Adoption outlook';
  byId('result-subtitle').textContent = '';
  byId('result-top-badge').textContent = '';
  byId('risk-value').textContent = '—';
  const riskBadge = byId('risk-badge');
  riskBadge.className = 'badge';
  riskBadge.textContent = '';
  byId('wait-band').textContent = '—';
  byId('wait-badge').textContent = '';

  setStatus('Form reset to defaults. Choose a synthetic example or fill in the fields.');
  showStep(1);
}

function handleFormChanged(event) {
  const target = event.target;
  if (!target || typeof target.id !== 'string') return;
  const field = target.id;
  if (!FIELD_IDS.includes(field)) return;

  if (field === 'description') {
    updateDescriptionCounter();
    const over = codePointLength(byId('description').value.trim()) - PROFILE_LIMITS.description;
    if (over > 0) {
      setFieldError(
        'description',
        `The story is ${over.toLocaleString('en-US')} characters over the 5,000-character limit. Shorten it to continue.`,
      );
    }
  }

  if (byId(field).getAttribute('aria-invalid') === 'true') {
    const { errors } = validateRaw(readRaw());
    const found = errors.find((item) => item.field === field);
    setFieldError(field, found ? found.message : '');
    if (errors.length === 0) {
      const box = byId('form-errors');
      box.hidden = true;
      box.replaceChildren();
    }
  }

  clearExampleSelection();
  if (state.evaluated && !state.stale) {
    state.stale = true;
    updateStepper();
  }
}

function handleSubmit(event) {
  event.preventDefault();
  const ok = runEvaluation();
  if (ok) showStep(2);
}

function handleContinue() {
  if (!state.evaluated || state.stale) {
    setStatus('Re-run the evaluation from Step 1 first — the inputs changed since the last run.', true);
    return;
  }
  renderPreview();
  showStep(3);
  setStatus('PawPage preview ready. Open it, copy the share link or download the share card.');
}

function bindEvents() {
  const form = byId('profile-form');
  form.addEventListener('submit', handleSubmit);
  form.addEventListener('input', handleFormChanged);
  form.addEventListener('change', handleFormChanged);

  byId('reset-form-btn').addEventListener('click', resetAll);
  byId('back-to-edit-btn').addEventListener('click', () => showStep(1));
  byId('continue-to-share-btn').addEventListener('click', handleContinue);
  byId('back-to-results-btn').addEventListener('click', () => showStep(2));
  byId('start-over-btn').addEventListener('click', resetAll);
  byId('copy-link-btn').addEventListener('click', handleCopyLink);
  byId('download-card-btn').addEventListener('click', downloadShareCard);

  const shareInput = byId('share-link-input');
  shareInput.addEventListener('focus', () => shareInput.select());

  for (const btn of document.querySelectorAll('.step-btn')) {
    btn.addEventListener('click', () => {
      const target = Number(btn.dataset.step);
      if (btn.disabled || !Number.isInteger(target)) return;
      if (target === 1) showStep(1);
      else if (target === 2 && state.evaluated) showStep(2);
      else if (target === 3 && state.evaluated && !state.stale) {
        renderPreview();
        showStep(3);
      }
    });
  }
}

function renderExamples() {
  const container = byId('example-buttons');
  container.replaceChildren();

  for (const example of state.examples) {
    if (!example || typeof example !== 'object' || !example.profile) continue;
    const btn = el('button', 'example-btn');
    btn.type = 'button';
    btn.dataset.exampleId = String(example.id || '');
    btn.setAttribute('aria-pressed', 'false');
    btn.appendChild(el('strong', null, String(example.label || example.id || 'Example')));
    btn.appendChild(el('small', null, String(example.note || 'Synthetic profile')));

    btn.addEventListener('click', () => {
      fillForm(example.profile);
      clearFieldErrors();
      clearExampleSelection();
      btn.setAttribute('aria-pressed', 'true');
      if (state.evaluated && !state.stale) {
        state.stale = true;
        updateStepper();
      }
      setStatus(`Synthetic example “${example.label || example.id}” loaded. Review the fields, then press “Run in-browser evaluation”.`);
    });

    container.appendChild(btn);
  }

  byId('examples-loading').hidden = true;
}

function applyInitialQuery() {
  let params;
  try {
    params = new URLSearchParams(window.location.search);
  } catch {
    return;
  }
  const caseId = params.get('case');
  if (!caseId) return;

  const preset = resolvePreset(caseId);
  if (!preset) {
    setStatus(`Unknown preset “${caseId}” — showing the default form.`, true);
    return;
  }

  fillForm(preset.profile);
  clearFieldErrors();
  for (const btn of byId('example-buttons').querySelectorAll('.example-btn')) {
    btn.setAttribute('aria-pressed', btn.dataset.exampleId === caseId ? 'true' : 'false');
  }
  updateDescriptionCounter();

  const ok = runEvaluation();
  if (ok) {
    showStep(2);
    setStatus(`Preset loaded and evaluated: ${preset.label}.`);
  }
}

async function fetchExamples() {
  const response = await fetch('./data/examples.json', { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Could not load examples (${response.status}) from ./data/examples.json.`);
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('Examples file at ./data/examples.json is not valid JSON.');
  }
  if (!Array.isArray(data)) {
    throw new Error('Examples file at ./data/examples.json must contain an array.');
  }
  return data;
}

function showLoadError(message) {
  const box = byId('builder-load-error');
  const para = el('p', 'small', `${message} Serve this folder over HTTP (for example python -m http.server 8080 -d .) and reload.`);
  const retry = el('button', 'btn btn-secondary btn-small', 'Reload the page');
  retry.type = 'button';
  retry.addEventListener('click', () => window.location.reload());
  box.replaceChildren(
    el('h3', null, 'The builder could not start.'),
    para,
    retry,
  );
  box.hidden = false;
  box.focus();
}

function setModelLoading(loading) {
  const note = byId('model-loading');
  if (note) note.hidden = !loading;
  const runBtn = byId('run-eval-btn');
  if (runBtn) runBtn.disabled = loading || !state.model;
}

async function init() {
  bindEvents();
  fillForm(PROFILE_DEFAULTS);
  updateDescriptionCounter();
  setModelLoading(true);

  try {
    const [model, examples] = await Promise.all([
      loadModel('./model/model.json'),
      fetchExamples(),
    ]);
    state.model = model;
    state.examples = examples;
    state.edgePresets = buildEdgePresets(examples);
    renderExamples();
    byId('fixture-note').hidden = !model.is_fixture;
    setModelLoading(false);
    applyInitialQuery();
  } catch (error) {
    byId('examples-loading').hidden = true;
    setModelLoading(false);
    byId('run-eval-btn').disabled = true;
    showLoadError(error instanceof Error ? error.message : 'Unexpected error while loading site data.');
  }
}

init();
