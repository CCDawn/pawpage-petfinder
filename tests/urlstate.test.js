import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeProfile, decodeProfile } from '../js/urlstate.js';

const sampleProfile = {
  pet_type: 'cat',
  name: 'Luna 🐱',
  age_months: 30,
  gender: 2,
  breed1: 'Domestic shorthair',
  breed2: '',
  color1: 'Grey tabby',
  color2: '',
  color3: '',
  maturity_size: 2,
  fur_length: 1,
  vaccinated: 1,
  dewormed: 1,
  sterilized: 1,
  health: 1,
  quantity: 1,
  fee: 40,
  state_code: 8,
  video_amt: 1,
  photo_amt: 3,
  description: 'Luna is an affectionate, independent cat — 猫 too.\nShe chirps at dinner time.',
};

test('encodeProfile -> decodeProfile round-trips Unicode profiles', () => {
  const encoded = encodeProfile(sampleProfile);
  assert.match(encoded, /^[A-Za-z0-9_-]+$/);
  assert.deepEqual(decodeProfile(encoded), sampleProfile);

  const emoji = { ...sampleProfile, name: '🐶🐱', description: '🎉'.repeat(2000) };
  assert.deepEqual(decodeProfile(encodeProfile(emoji)), emoji);

  assert.deepEqual(decodeProfile(encodeProfile({})), {});
  assert.equal(encodeProfile(sampleProfile), encoded);
});

test('payload is version 1 JSON with the profile object', () => {
  const encoded = encodeProfile(sampleProfile);
  const payload = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8'));
  assert.equal(payload.v, 1);
  assert.deepEqual(payload.profile, sampleProfile);
});

test('encodeProfile rejects non-object profiles', () => {
  assert.throws(() => encodeProfile(null), TypeError);
  assert.throws(() => encodeProfile([]), TypeError);
  assert.throws(() => encodeProfile('dog'), TypeError);
});

test('decodeProfile rejects malformed and unsupported links with descriptive errors', () => {
  assert.throws(() => decodeProfile(''), /Share link is empty/);
  assert.throws(() => decodeProfile(null), /Share link is empty/);
  assert.throws(() => decodeProfile('abc$def'), /characters outside base64url/);
  assert.throws(() => decodeProfile('a'), /invalid length/);
  assert.throws(
    () => decodeProfile(Buffer.from('not json').toString('base64url')),
    /valid profile data/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from('[]').toString('base64url')),
    /payload must be an object/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from(JSON.stringify({ v: 2, profile: {} })).toString('base64url')),
    /version is not supported/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from(JSON.stringify({ v: 1 })).toString('base64url')),
    /missing its profile/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from(JSON.stringify({ v: 1, profile: [] })).toString('base64url')),
    /missing its profile/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from(JSON.stringify({ v: 1, profile: null })).toString('base64url')),
    /missing its profile/,
  );
  assert.throws(
    () => decodeProfile(Buffer.from([0xff, 0xfe, 0xfd]).toString('base64url')),
    /could not be decoded/,
  );
  // A link cut short mid-payload must fail rather than return a partial profile.
  const encoded = encodeProfile(sampleProfile);
  assert.throws(() => decodeProfile(encoded.slice(0, Math.max(1, encoded.length - 6))));
});
