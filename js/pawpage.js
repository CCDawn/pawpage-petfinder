/**
 * PawPage standalone share page.
 *
 * Reads the profile from location.hash (#p=<base64url(JSON)>), decodes it
 * with urlstate.js, sanitizes it with features.js and reruns the model in the
 * browser. Fundraising is simulated: receipts use SIM-XXXXXX, no payment or
 * card data is collected, and local state is stored under "pawpage." keys.
 */

import { loadModel, predictProbabilities } from './model_engine.js';
import { featureVector, sanitizeProfile } from './features.js';
import { decodeProfile, encodeProfile } from './urlstate.js';
import {
  displayPercents,
  formatMoney,
  formatProfileMeta,
  riskBand,
} from './outlook.js';

const GOAL = 500;
const SPONSOR_CAP = 100;
const BOOST_PRICE = 3;
const MIN_DONATION = 1;
const MAX_DONATION = 1000;
const MAX_WALL_ITEMS = 200;
const RECEIPT_RE = /^SIM-[A-Z0-9]{6}$/;
const RECEIPT_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const STORAGE_PREFIX = 'pawpage.';

const state = {
  modelPromise: null,
  examplesPromise: null,
  runId: 0,
  model: null,
  encoded: '',
  pageId: '',
  profile: null,
  probs: null,
  shown: null,
  band: null,
  support: { donations: [], boost: null },
  pending: null,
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

function moneyRound(value) {
  return Math.round(value * 100) / 100;
}

function cleanText(value, max) {
  if (typeof value !== 'string') return '';
  return [...value.trim()].slice(0, max).join('');
}

function hashString(text) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function setPawStatus(message, isError = false) {
  const node = byId('paw-status');
  if (!node) return;
  node.textContent = message;
  node.classList.toggle('is-error', Boolean(isError));
}

/* ---------- simulated receipts & local storage ---------- */

function randomValues(count) {
  const values = new Uint32Array(count);
  const cryptoObj = typeof globalThis !== 'undefined' ? globalThis.crypto : undefined;
  if (cryptoObj && typeof cryptoObj.getRandomValues === 'function') {
    cryptoObj.getRandomValues(values);
  } else {
    for (let i = 0; i < count; i += 1) values[i] = Math.floor(Math.random() * 0xffffffff);
  }
  return values;
}

function makeReceipt() {
  const existing = new Set(state.support.donations.map((item) => item.receipt));
  if (state.support.boost) existing.add(state.support.boost.receipt);
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const values = randomValues(6);
    let code = 'SIM-';
    for (let i = 0; i < 6; i += 1) code += RECEIPT_ALPHABET[values[i] % RECEIPT_ALPHABET.length];
    if (!existing.has(code)) return code;
  }
  return `SIM-${hashString(`${Date.now()}-${Math.random()}`).slice(0, 6).toUpperCase()}`;
}

function storageKey() {
  return `${STORAGE_PREFIX}page.${state.pageId}`;
}

function cleanDonation(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const amount = Number(raw.amount);
  if (!Number.isFinite(amount) || amount < MIN_DONATION || amount > MAX_DONATION) return null;
  const receipt = typeof raw.receipt === 'string' && RECEIPT_RE.test(raw.receipt) ? raw.receipt : 'SIM-000000';
  return {
    receipt,
    amount: moneyRound(amount),
    name: cleanText(raw.name, 24) || 'Anonymous',
    message: cleanText(raw.message, 140),
    at: typeof raw.at === 'string' ? raw.at.slice(0, 40) : new Date().toISOString(),
  };
}

function cleanBoost(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (typeof raw.receipt !== 'string' || !RECEIPT_RE.test(raw.receipt)) return null;
  return {
    receipt: raw.receipt,
    amount: BOOST_PRICE,
    at: typeof raw.at === 'string' ? raw.at.slice(0, 40) : new Date().toISOString(),
  };
}

function loadSupport() {
  const empty = { donations: [], boost: null };
  try {
    const raw = window.localStorage.getItem(storageKey());
    if (!raw) return empty;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return empty;
    const donations = (Array.isArray(parsed.donations) ? parsed.donations : [])
      .map(cleanDonation)
      .filter(Boolean)
      .slice(-MAX_WALL_ITEMS);
    return { donations, boost: cleanBoost(parsed.boost) };
  } catch {
    return empty;
  }
}

function saveSupport() {
  try {
    window.localStorage.setItem(
      storageKey(),
      JSON.stringify({ v: 1, donations: state.support.donations, boost: state.support.boost }),
    );
    return true;
  } catch {
    return false;
  }
}

function computeTotals(support) {
  const donations = moneyRound(support.donations.reduce((sum, item) => sum + item.amount, 0));
  const boost = support.boost ? support.boost.amount : 0;
  const match = Math.min(donations, SPONSOR_CAP);
  const total = moneyRound(donations + match + boost);
  return { donations, boost, match, total };
}

function timeLabel(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return 'just now';
  try {
    return date.toLocaleString('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return 'just now';
  }
}

/* ---------- rendering ---------- */

function renderSupport() {
  const totals = computeTotals(state.support);

  byId('raised-amount').textContent = formatMoney(totals.total);
  const goalPct = Math.max(0, Math.min(100, (totals.total / GOAL) * 100));
  byId('progress-fill').style.width = `${goalPct.toFixed(2)}%`;
  const track = byId('progress-track');
  track.setAttribute('aria-valuenow', String(Math.min(totals.total, GOAL)));
  track.setAttribute('aria-valuetext', `${formatMoney(totals.total)} of ${formatMoney(GOAL)} raised (simulated)`);
  byId('progress-breakdown').textContent =
    `Donations ${formatMoney(totals.donations)} · Sponsor match ${formatMoney(totals.match)} · Boost ${formatMoney(totals.boost)}`;

  const sponsorPct = Math.max(0, Math.min(100, (totals.match / SPONSOR_CAP) * 100));
  byId('sponsor-fill').style.width = `${sponsorPct.toFixed(2)}%`;
  byId('sponsor-amount').textContent = totals.match >= SPONSOR_CAP
    ? `${formatMoney(SPONSOR_CAP)} of $100 matched — cap reached`
    : `${formatMoney(totals.match)} of $100 matched`;
  byId('sponsor-track').setAttribute(
    'aria-label',
    `Simulated sponsor match: ${formatMoney(totals.match)} of ${formatMoney(SPONSOR_CAP)}`,
  );

  const wallList = byId('wall-list');
  const wallEmpty = byId('wall-empty');
  wallList.replaceChildren();
  if (state.support.donations.length === 0) {
    wallList.hidden = true;
    wallEmpty.hidden = false;
  } else {
    wallList.hidden = false;
    wallEmpty.hidden = true;
    for (const donation of state.support.donations.slice().reverse()) {
      const item = el('li', 'wall-item');
      const top = el('div', 'wall-top');
      top.appendChild(el('span', 'wall-name', donation.name || 'Anonymous'));
      top.appendChild(el('span', 'wall-amount', `+${formatMoney(donation.amount)}`));
      item.appendChild(top);
      if (donation.message) item.appendChild(el('p', 'wall-msg', donation.message));
      const meta = el('p', 'wall-meta');
      meta.appendChild(el('span', null, `Receipt ${donation.receipt}`));
      meta.appendChild(el('span', null, `${timeLabel(donation.at)} · simulated`));
      item.appendChild(meta);
      wallList.appendChild(item);
    }
  }

  const boostBtn = byId('boost-btn');
  const boostActive = byId('boost-active');
  if (state.support.boost) {
    boostBtn.disabled = true;
    boostBtn.textContent = 'Boost active (simulated)';
    boostActive.hidden = false;
    boostActive.textContent = `Boost active — ${formatMoney(BOOST_PRICE)} simulated upgrade, receipt ${state.support.boost.receipt}.`;
  } else {
    boostBtn.disabled = false;
    boostBtn.textContent = 'Boost this PawPage — $3 (simulated)';
    boostActive.hidden = true;
    boostActive.textContent = '';
  }
}

function renderPage() {
  const { profile, shown, band, probs, model } = state;
  const petName = profile.name || 'Unnamed pet';

  document.title = `${petName} — PawPage`;

  byId('paw-name').textContent = petName;
  byId('paw-meta').textContent = formatProfileMeta(profile);

  const story = byId('paw-story');
  if (profile.description) {
    story.textContent = profile.description;
    story.classList.remove('is-empty');
  } else {
    story.textContent = 'This rescue hasn’t added a story yet. The adoption outlook and simulated support below still work.';
    story.classList.add('is-empty');
  }

  const riskPct = (shown[3] + shown[4]).toFixed(1);
  byId('paw-risk-value').textContent = `${riskPct}%`;
  const riskBadge = byId('paw-risk-badge');
  riskBadge.className = `badge badge-${band.key}`;
  riskBadge.textContent = band.label;

  let topIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[topIdx]) topIdx = i;
  }
  byId('paw-wait-band').textContent = model.class_labels[topIdx];
  byId('paw-top-badge').textContent = `Class ${model.classes[topIdx]} · ${shown[topIdx].toFixed(1)}%`;

  const list = byId('paw-probs');
  list.replaceChildren();
  for (let i = 0; i < probs.length; i += 1) {
    const row = el('li', 'prob-row');
    if (i === topIdx) row.classList.add('is-top');
    if (i >= 3) row.classList.add('is-risk');
    row.appendChild(el('span', 'prob-label', model.class_labels[i] || `Class ${model.classes[i]}`));
    row.appendChild(el('span', 'prob-value', `${shown[i].toFixed(1)}%`));

    const bar = el('span', 'prob-track');
    bar.setAttribute('aria-hidden', 'true');
    const fill = el('span', 'prob-fill');
    fill.style.width = `${Math.max(0, Math.min(100, shown[i]))}%`;
    bar.appendChild(fill);
    row.appendChild(bar);
    list.appendChild(row);
  }

  byId('donate-title').textContent = `Support ${petName}`;
  byId('paw-fixture-note').hidden = !model.is_fixture;
  renderSupport();
}

/* ---------- simulated checkout dialog ---------- */

function setTierPressed(amount) {
  for (const btn of document.querySelectorAll('.tier-btn')) {
    btn.setAttribute('aria-pressed', btn.dataset.tier === String(amount) ? 'true' : 'false');
  }
}

function finalizeCheckout() {
  state.pending = null;
  setTierPressed(null);
  byId('checkout-form-view').hidden = false;
  byId('checkout-success-view').hidden = true;
  byId('checkout-error').textContent = '';
  byId('checkout-dialog').setAttribute('aria-labelledby', 'checkout-title');
}

function openCheckout(pending) {
  state.pending = pending;
  const dlg = byId('checkout-dialog');
  const isBoost = pending.kind === 'boost';

  byId('checkout-form-view').hidden = false;
  byId('checkout-success-view').hidden = true;
  byId('checkout-title').textContent = isBoost ? 'Simulated Boost' : 'Simulated donation';
  byId('checkout-summary-label').textContent = isBoost
    ? 'PawPage Boost — one-time upgrade'
    : `Donation to ${(state.profile && state.profile.name) || 'this pet'}`;
  byId('checkout-summary-amount').textContent = formatMoney(pending.amount);
  byId('checkout-donation-fields').hidden = isBoost;
  byId('checkout-complete').textContent = isBoost
    ? 'Complete simulated Boost'
    : 'Complete simulated donation';
  byId('checkout-error').textContent = '';
  byId('donor-name').value = '';
  byId('donor-message').value = '';
  dlg.setAttribute('aria-labelledby', 'checkout-title');
  setTierPressed(isBoost ? null : pending.amount);

  if (typeof dlg.showModal === 'function') {
    if (!dlg.open) dlg.showModal();
  } else {
    dlg.setAttribute('open', '');
  }

  if (isBoost) byId('checkout-complete').focus();
  else byId('donor-name').focus();
}

function closeCheckout() {
  const dlg = byId('checkout-dialog');
  if (typeof dlg.close === 'function' && dlg.open) {
    dlg.close();
  } else {
    dlg.removeAttribute('open');
    finalizeCheckout();
  }
}

function showCheckoutSuccess(receipt, detail) {
  byId('checkout-form-view').hidden = true;
  byId('checkout-success-view').hidden = false;
  byId('receipt-code').textContent = receipt;
  byId('receipt-detail').textContent = detail;
  byId('checkout-dialog').setAttribute('aria-labelledby', 'success-title');
  byId('receipt-done').focus();
}

function completeCheckout() {
  if (!state.pending) return;
  const pending = state.pending;
  const errorNode = byId('checkout-error');
  errorNode.textContent = '';
  const petName = (state.profile && state.profile.name) || 'this pet';

  if (pending.kind === 'boost') {
    if (state.support.boost) {
      errorNode.textContent = 'This PawPage already has a simulated Boost.';
      return;
    }
    const receipt = makeReceipt();
    state.support.boost = { receipt, amount: BOOST_PRICE, at: new Date().toISOString() };
    const saved = saveSupport();
    renderSupport();
    showCheckoutSuccess(
      receipt,
      `${formatMoney(BOOST_PRICE)} simulated Boost for ${petName}. No real charge was made; this receipt exists only in this browser.`,
    );
    if (!saved) setPawStatus('Simulated Boost applied in this tab only — local storage is unavailable.', true);
    return;
  }

  const amount = moneyRound(Number(pending.amount));
  if (!Number.isFinite(amount) || amount < MIN_DONATION || amount > MAX_DONATION) {
    errorNode.textContent = `Enter an amount between ${formatMoney(MIN_DONATION)} and ${formatMoney(MAX_DONATION)}.`;
    return;
  }

  const name = cleanText(byId('donor-name').value, 24) || 'Anonymous';
  const message = cleanText(byId('donor-message').value, 140);
  const receipt = makeReceipt();
  state.support.donations.push({
    receipt,
    amount,
    name,
    message,
    at: new Date().toISOString(),
  });
  if (state.support.donations.length > MAX_WALL_ITEMS) {
    state.support.donations = state.support.donations.slice(-MAX_WALL_ITEMS);
  }
  const saved = saveSupport();
  renderSupport();
  const totals = computeTotals(state.support);
  showCheckoutSuccess(
    receipt,
    `${formatMoney(amount)} simulated donation to ${petName} from ${name}. No real charge was made. Simulated total raised is now ${formatMoney(totals.total)}.`,
  );
  if (!saved) setPawStatus('Simulated donation kept in this tab only — local storage is unavailable.', true);
}

function handleCustomDonate() {
  const input = byId('custom-amount');
  const errorNode = byId('custom-amount-error');
  errorNode.textContent = '';
  input.removeAttribute('aria-invalid');

  const text = input.value.trim();
  if (text === '') {
    errorNode.textContent = 'Enter a custom amount between $1 and $1,000.';
    input.setAttribute('aria-invalid', 'true');
    input.focus();
    return;
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    errorNode.textContent = 'Enter a number for the custom amount.';
    input.setAttribute('aria-invalid', 'true');
    input.focus();
    return;
  }
  if (value < MIN_DONATION || value > MAX_DONATION) {
    errorNode.textContent = `Enter an amount between ${formatMoney(MIN_DONATION)} and ${formatMoney(MAX_DONATION)}.`;
    input.setAttribute('aria-invalid', 'true');
    input.focus();
    return;
  }
  openCheckout({ kind: 'donation', amount: moneyRound(value) });
}

/* ---------- share link & reset ---------- */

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
  const ok = await copyText(window.location.href);
  setPawStatus(
    ok ? 'Share link copied to clipboard.' : 'Copy failed — copy the address bar URL manually.',
    !ok,
  );
}

function handleResetLocal() {
  const hasAny = state.support.donations.length > 0 || Boolean(state.support.boost);
  if (!hasAny) {
    setPawStatus('Nothing to reset — this PawPage has no local simulated support yet.');
    return;
  }
  try {
    window.localStorage.removeItem(storageKey());
  } catch {
    // Ignore storage errors; state is cleared in memory below.
  }
  state.support = { donations: [], boost: null };
  renderSupport();
  setPawStatus('Local simulated support cleared for this PawPage.');
}

/* ---------- loading, error states & init ---------- */

function ensureModel() {
  if (!state.modelPromise) {
    state.modelPromise = loadModel('./model/model.json').catch((error) => {
      state.modelPromise = null;
      throw error;
    });
  }
  return state.modelPromise;
}

function loadDemoExample() {
  if (!state.examplesPromise) {
    state.examplesPromise = fetch('./data/examples.json', { cache: 'no-cache' })
      .then((response) => {
        if (!response.ok) throw new Error('Examples unavailable.');
        return response.json();
      })
      .then((data) => (Array.isArray(data) ? data : []))
      .catch(() => []);
  }
  return state.examplesPromise;
}

function showLoading() {
  byId('paw-loading-wrap').hidden = false;
  byId('paw-error').hidden = true;
  byId('paw-content').hidden = true;
  document.title = 'Loading — PawPage';
}

function showContent() {
  byId('paw-loading-wrap').hidden = true;
  byId('paw-error').hidden = true;
  byId('paw-content').hidden = false;
}

async function prepareDemoLink(link) {
  const examples = await loadDemoExample();
  const kitten = examples.find((item) => item && item.id === 'kitten' && item.profile)
    || examples.find((item) => item && item.profile);
  if (!kitten) return;
  try {
    const encoded = encodeProfile(sanitizeProfile(kitten.profile));
    link.href = `pawpage.html#p=${encoded}`;
    link.hidden = false;
  } catch {
    // Leave the demo link hidden; the builder link is always available.
  }
}

function showErrorState({ title, message, showRetry = false, showDemo = false }) {
  byId('paw-loading-wrap').hidden = true;
  byId('paw-content').hidden = true;
  byId('paw-error').hidden = false;
  byId('paw-error-title').textContent = title;
  byId('paw-error-message').textContent = message;
  byId('paw-retry').hidden = !showRetry;
  const demoLink = byId('paw-demo-link');
  demoLink.hidden = true;
  document.title = `${title} — PawPage`;
  if (showDemo) prepareDemoLink(demoLink);
  byId('paw-error-title').focus();
}

async function init() {
  const runId = state.runId + 1;
  state.runId = runId;
  showLoading();

  let model;
  try {
    model = await ensureModel();
  } catch (error) {
    if (state.runId !== runId) return;
    const detail = error instanceof Error ? error.message : '';
    showErrorState({
      title: 'The model could not be loaded.',
      message: `The share page needs model/model.json next to it. Serve this folder over HTTP (for example python -m http.server 8080 -d .) and reload. ${detail}`.trim(),
      showRetry: true,
      showDemo: false,
    });
    return;
  }
  if (state.runId !== runId) return;

  const rawHash = window.location.hash || '';
  if (!rawHash.startsWith('#p=')) {
    showErrorState({
      title: 'This share link is missing its profile.',
      message: 'PawPage share links carry the pet profile after the # in the address (for example pawpage.html#p=…). Nothing was loaded. Create a fresh PawPage in the builder — it only takes a few fields.',
      showDemo: true,
    });
    return;
  }
  const encoded = rawHash.slice(3);

  let profile;
  try {
    profile = sanitizeProfile(decodeProfile(encoded));
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'The share link could not be decoded.';
    showErrorState({
      title: 'This share link doesn’t look right.',
      message: `${detail} The profile may be from an older version, or the link may have been cut off when copied. Create a fresh PawPage in the builder and copy the whole link.`,
      showDemo: true,
    });
    return;
  }

  let probs;
  try {
    probs = predictProbabilities(model, featureVector(profile, model.feature_names));
    if (
      !Array.isArray(probs)
      || probs.length !== model.classes.length
      || probs.some((value) => !Number.isFinite(value))
    ) {
      throw new Error('The model returned an invalid probability vector.');
    }
    const total = probs.reduce((sum, value) => sum + value, 0);
    if (Math.abs(total - 1) > 1e-6) throw new Error('The model probabilities did not sum to 1.');
  } catch {
    showErrorState({
      title: 'The outlook could not be computed.',
      message: 'The profile in this link could not be scored by the current model. Create a fresh PawPage in the builder and try again.',
      showDemo: true,
    });
    return;
  }

  const dlg = byId('checkout-dialog');
  if (typeof dlg.close === 'function' && dlg.open) dlg.close();

  state.model = model;
  state.encoded = encoded;
  state.pageId = hashString(encoded);
  state.profile = profile;
  state.probs = probs;
  state.shown = displayPercents(probs);
  state.band = riskBand((state.shown[3] + state.shown[4]) / 100);
  state.support = loadSupport();
  state.pending = null;
  finalizeCheckout();
  setPawStatus('');
  showContent();
  renderPage();
}

function bindEvents() {
  for (const btn of document.querySelectorAll('.tier-btn')) {
    btn.addEventListener('click', () => {
      const amount = Number(btn.dataset.tier);
      if (!Number.isFinite(amount) || amount <= 0) return;
      openCheckout({ kind: 'donation', amount });
    });
  }

  byId('custom-donate-btn').addEventListener('click', handleCustomDonate);
  byId('custom-amount').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      handleCustomDonate();
    }
  });
  byId('custom-amount').addEventListener('input', () => {
    byId('custom-amount-error').textContent = '';
    byId('custom-amount').removeAttribute('aria-invalid');
  });

  byId('boost-btn').addEventListener('click', () => {
    if (state.support.boost) return;
    openCheckout({ kind: 'boost', amount: BOOST_PRICE });
  });

  byId('checkout-close').addEventListener('click', closeCheckout);
  byId('checkout-cancel').addEventListener('click', closeCheckout);
  byId('success-close').addEventListener('click', closeCheckout);
  byId('receipt-done').addEventListener('click', closeCheckout);
  byId('checkout-complete').addEventListener('click', completeCheckout);
  byId('checkout-dialog').addEventListener('close', finalizeCheckout);
  byId('checkout-dialog').addEventListener('click', (event) => {
    if (event.target === byId('checkout-dialog')) closeCheckout();
  });

  byId('paw-copy-link').addEventListener('click', handleCopyLink);
  byId('paw-reset-local').addEventListener('click', handleResetLocal);
  byId('paw-retry').addEventListener('click', () => window.location.reload());
  window.addEventListener('hashchange', () => {
    init();
  });
}

bindEvents();
init();
