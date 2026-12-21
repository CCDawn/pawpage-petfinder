import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PAGES = ['index.html', 'judge.html', 'transparency.html', 'builder.html', 'pawpage.html'];

function readPage(name) {
  return readFileSync(path.join(SITE, name), 'utf8');
}

function collectIds(html) {
  return new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]));
}

function collectRefs(html) {
  return [...html.matchAll(/\b(href|src)="([^"]*)"/g)].map((match) => ({
    attr: match[1],
    value: match[2],
  }));
}

const ALLOWED_EXTERNAL = [
  'https://github.com/CCDawn/pawpage-petfinder',
  'https://ccdawn.github.io/pawpage-petfinder/',
];

test('all five pages exist, carry the disclaimer and only link to allowlisted external assets', () => {
  for (const page of PAGES) {
    assert.ok(existsSync(path.join(SITE, page)), `${page} should exist`);
    const html = readPage(page);
    assert.ok(html.includes('Payments are simulated'), `${page} footer disclaimer`);
    assert.ok(html.includes('No PetFinder.my live site data is scraped'), `${page} scraping disclaimer`);
    const external = [...html.matchAll(/https?:\/\/[^\s"'<>]+/gi)].map((m) => m[0]);
    for (const url of external) {
      assert.ok(
        ALLOWED_EXTERNAL.some((allowed) => url === allowed || url.startsWith(`${allowed}#`) || url.startsWith(`${allowed}?`)),
        `${page} contains a non-allowlisted external URL: ${url}`,
      );
    }
    assert.equal(/\bsrc="https?:\/\//i.test(html), false, `${page} should not load external resources`);
    assert.equal(/\b(?:href|src)="\/\//i.test(html), false, `${page} should not contain protocol-relative URLs`);
  }
});

test('every relative href and src resolves to a local file and anchor', () => {
  const allIds = new Map(PAGES.map((page) => [page, collectIds(readPage(page))]));

  for (const page of PAGES) {
    const html = readPage(page);
    const refs = collectRefs(html);
    assert.ok(refs.length > 0, `${page} should have links`);

    for (const { attr, value } of refs) {
      assert.notEqual(value.trim(), '', `${page} has an empty ${attr}`);
      if (/^https?:\/\//i.test(value)) {
        assert.equal(attr, 'href', `${page} external ${attr} must not load a resource: ${value}`);
        assert.ok(ALLOWED_EXTERNAL.some((allowed) => value === allowed), `${page} non-allowlisted external ${attr}: ${value}`);
        continue;
      }
      assert.equal(/^(?:[a-z]+:)?\/\//i.test(value), false, `${page} external ${attr}: ${value}`);

      const [beforeHash, fragment = ''] = value.split('#');
      const [rawPath] = beforeHash.split('?');

      if (value.startsWith('#')) {
        assert.ok(allIds.get(page).has(fragment), `${page} missing anchor #${fragment}`);
        continue;
      }

      const rel = rawPath.replace(/^\.\//, '');
      if (rel === '') {
        if (fragment && !fragment.startsWith('p=')) {
          assert.ok(allIds.get(page).has(fragment), `${page} missing anchor #${fragment}`);
        }
        continue;
      }

      const target = path.join(SITE, rel);
      assert.ok(existsSync(target), `${page} ${attr}="${value}" points at missing file ${rel}`);

      if (fragment && rel.endsWith('.html') && !fragment.startsWith('p=')) {
        const targetIds = allIds.get(rel) || collectIds(readPage(rel));
        assert.ok(targetIds.has(fragment), `${page} ${attr}="${value}" missing anchor #${fragment} in ${rel}`);
      }
    }
  }
});

test('required modules exist, every module script resolves and no page loads external scripts', () => {
  const required = [
    'js/app.js',
    'js/pawpage.js',
    'js/transparency.js',
    'js/judge.js',
    'js/landing.js',
    'js/outlook.js',
    'js/model_engine.js',
    'js/features.js',
    'js/urlstate.js',
  ];
  for (const file of required) assert.ok(existsSync(path.join(SITE, file)), `${file} should exist`);

  for (const page of PAGES) {
    const html = readPage(page);
    for (const match of html.matchAll(/<script[^>]*\bsrc="([^"]+)"/g)) {
      const rel = match[1].replace(/^\.\//, '');
      assert.ok(existsSync(path.join(SITE, rel)), `${page} script ${rel} missing`);
    }
  }
});

test('model files and synthetic examples are present and parse as JSON', () => {
  for (const rel of ['model/model.json', 'model/metrics.json', 'data/examples.json']) {
    const data = JSON.parse(readFileSync(path.join(SITE, rel), 'utf8'));
    assert.ok(data !== null && typeof data === 'object', `${rel} should contain JSON`);
  }
});

test('static copy reflects the deployed model and keeps fixture notices hidden', () => {
  const stalePhrases = [
    'pending validation metrics',
    'Validation metrics are pending',
    'currently a fixture placeholder',
    'The current model is a small fixture',
    'Placeholder metrics are shown',
    'When the training notebook is ready',
    'Planned as a small tabular LightGBM-style model',
    'The planned training source',
    'Swapping the fixture',
  ];
  for (const page of PAGES) {
    const html = readPage(page);
    for (const phrase of stalePhrases) {
      assert.equal(html.includes(phrase), false, `${page} still contains stale copy: ${phrase}`);
    }
  }

  // The conditional fixture notices must stay hidden by default and be
  // toggled only when model.is_fixture is true.
  for (const [page, id] of [
    ['builder.html', 'fixture-note'],
    ['transparency.html', 'fixture-note'],
    ['pawpage.html', 'paw-fixture-note'],
  ]) {
    const html = readPage(page);
    const pattern = new RegExp(`<div id="${id}"[^>]*\\bhidden\\b`);
    assert.ok(pattern.test(html), `${page} #${id} must carry the hidden attribute`);
  }
  for (const script of ['js/app.js', 'js/pawpage.js', 'js/transparency.js']) {
    const source = readFileSync(path.join(SITE, script), 'utf8');
    assert.ok(
      source.includes('hidden = !model.is_fixture'),
      `${script} should toggle its fixture notice from model.is_fixture`,
    );
  }

  const transparency = readPage('transparency.html');
  assert.ok(transparency.includes('lightgbm-v1'), 'transparency.html should name the deployed export');
  assert.ok(transparency.includes('475 trees'), 'transparency.html should describe the deployed tree count');
  assert.ok(transparency.includes('Pending — see notebook'), 'transparency.html keeps the null fallback');
  assert.ok(transparency.includes('id="metric-qwk-holdout"'), 'transparency.html keeps the holdout slot');
  const holdoutTile = transparency.match(/<div[^>]*id="metric-qwk-holdout"[^>]*>([^<]*)<\/div>/);
  assert.ok(holdoutTile && holdoutTile[1].includes('Pending — see notebook'), 'null holdout should still render pending statically');
  assert.match(transparency, /id="ablation-empty"[^>]*\bhidden\b/, 'ablation fallback starts hidden');

  assert.ok(readPage('judge.html').includes('is_fixture: false'), 'judge.html should state is_fixture: false');
  assert.ok(readPage('index.html').includes('is_fixture: false'), 'index.html should state is_fixture: false');
});

test('judge asset cards link the live site and repository and keep pending cards honest', () => {
  const judge = readPage('judge.html');
  assert.ok(judge.includes('href="https://ccdawn.github.io/pawpage-petfinder/"'), 'live site link');
  assert.ok(judge.includes('href="https://github.com/CCDawn/pawpage-petfinder"'), 'repository link');
  const notebookCard = judge.match(/<article class="asset-card" id="asset-notebook">[\s\S]*?<\/article>/);
  const videoCard = judge.match(/<article class="asset-card" id="asset-video">[\s\S]*?<\/article>/);
  assert.ok(notebookCard && notebookCard[0].includes('To be added before submission'), 'notebook card stays pending');
  assert.ok(videoCard && videoCard[0].includes('To be added before submission'), 'video card stays pending');
  for (const page of PAGES) {
    const html = readPage(page);
    for (const match of html.matchAll(/<a [^>]*href="https?:\/\/[^"]+"[^>]*>/g)) {
      assert.ok(match[0].includes('rel="noopener noreferrer"'), `${page} external link should carry rel for safety: ${match[0]}`);
      assert.ok(match[0].includes('target="_blank"'), `${page} external link should open in a new tab: ${match[0]}`);
    }
  }
});

test('builder and pawpage HTML expose the ids wired by their scripts', () => {
  const builderIds = collectIds(readPage('builder.html'));
  for (const id of [
    'profile-form', 'example-buttons', 'form-errors', 'run-eval-btn', 'reset-form-btn',
    'step-1-panel', 'step-2-panel', 'step-3-panel', 'result-probs', 'risk-card', 'risk-value',
    'risk-badge', 'wait-band', 'explain-list', 'guidance-list', 'signal-chips',
    'preview-name', 'preview-meta', 'preview-story', 'preview-risk-badge',
    'share-link-input', 'open-pawpage-link', 'copy-link-btn', 'download-card-btn',
    'share-canvas', 'share-status', 'fixture-note', 'top',
  ]) {
    assert.ok(builderIds.has(id), `builder.html missing #${id}`);
  }

  const pawIds = collectIds(readPage('pawpage.html'));
  for (const id of [
    'paw-loading', 'paw-error', 'paw-error-title', 'paw-error-message', 'paw-demo-link',
    'paw-content', 'paw-name', 'paw-meta', 'paw-risk-value', 'paw-risk-badge', 'paw-story',
    'paw-wait-band', 'paw-top-badge', 'paw-probs', 'paw-fixture-note', 'donate-title',
    'raised-amount', 'progress-track', 'progress-fill', 'progress-breakdown',
    'sponsor-amount', 'sponsor-fill', 'wall-list', 'wall-empty', 'boost-btn', 'boost-active',
    'custom-amount', 'custom-donate-btn', 'checkout-dialog', 'checkout-sim-note',
    'checkout-form-view', 'checkout-success-view', 'checkout-complete', 'receipt-code',
    'receipt-detail', 'paw-status',
  ]) {
    assert.ok(pawIds.has(id), `pawpage.html missing #${id}`);
  }

  assert.ok(
    readPage('pawpage.html').includes('Simulated checkout — no real charge, no card data stored'),
    'pawpage.html must show the simulated checkout notice',
  );
  assert.ok(
    readPage('pawpage.html').includes('Boost this PawPage — $3 (simulated)'),
    'pawpage.html must label the Boost upgrade as simulated',
  );
});
