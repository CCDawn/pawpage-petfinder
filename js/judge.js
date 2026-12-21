/**
 * Judge walkthrough controller.
 *
 * Builds the synthetic kitten PawPage demo link from data/examples.json
 * (with an embedded fallback copy of the same synthetic profile) and wires
 * the "Copy demo share link" button. No network requests beyond the local
 * examples file, and no external URLs are created.
 */

import { encodeProfile } from './urlstate.js';
import { sanitizeProfile } from './features.js';

const FALLBACK_KITTEN = {
  pet_type: 'cat',
  name: 'Mochi',
  age_months: 3,
  gender: 2,
  breed1: 'Domestic shorthair',
  breed2: 'Mixed breed',
  color1: 'White',
  color2: 'Ginger',
  color3: '',
  maturity_size: 1,
  fur_length: 1,
  vaccinated: 1,
  dewormed: 1,
  sterilized: 2,
  health: 1,
  quantity: 1,
  fee: 30,
  state_code: 10,
  video_amt: 1,
  photo_amt: 5,
  description: 'Mochi is a curious kitten who loves chasing toy mice and curling up on warm laps. She is litter trained, eats well and is ready to meet a patient family who enjoys playtime and gentle cuddles every day. She has lived with other kittens and would be happy in a home with a safe window perch and plenty of interactive toys.',
};

const state = {
  demoUrl: '',
};

function setStatus(message, isError = false) {
  const node = document.querySelector('[data-demo-copy-status]');
  if (!node) return;
  node.textContent = message;
  node.classList.toggle('is-error', Boolean(isError));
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

async function loadKittenProfile() {
  try {
    const response = await fetch('./data/examples.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error('Examples unavailable.');
    const data = await response.json();
    if (Array.isArray(data)) {
      const found = data.find((item) => item && item.id === 'kitten' && item.profile)
        || data.find((item) => item && item.profile);
      if (found) return found.profile;
    }
  } catch {
    // Use the embedded synthetic kitten profile below.
  }
  return FALLBACK_KITTEN;
}

async function init() {
  const profile = await loadKittenProfile();
  let relative = '';
  let full = '';
  try {
    const encoded = encodeProfile(sanitizeProfile(profile));
    relative = `pawpage.html#p=${encoded}`;
    try {
      full = new URL(relative, window.location.href).href;
    } catch {
      full = relative;
    }
  } catch {
    setStatus('Could not prepare the demo link — use the builder instead.', true);
    return;
  }
  state.demoUrl = full;

  const links = new Set();
  const primary = document.querySelector('[data-demo-pawpage]');
  if (primary) links.add(primary);
  for (const anchor of document.querySelectorAll('a[href="#demo-pawpage"]')) links.add(anchor);
  for (const link of links) {
    link.href = relative;
    link.setAttribute('target', '_blank');
    link.setAttribute('rel', 'noopener');
  }

  const copyBtn = document.querySelector('[data-copy-demo-link]');
  if (copyBtn) {
    copyBtn.addEventListener('click', async () => {
      const ok = await copyText(state.demoUrl);
      setStatus(
        ok ? 'Demo share link copied to clipboard.' : 'Copy failed — open the demo PawPage link instead.',
        !ok,
      );
    });
  }
}

init();
