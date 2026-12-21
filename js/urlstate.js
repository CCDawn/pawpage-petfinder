/**
 * Share-link state encoding for PawPage.
 *
 * The payload lives in the URL fragment (#p=<base64url>) so it is never sent
 * to the static host. Uses only TextEncoder/TextDecoder + btoa/atob, which
 * are available in browsers and Node 24; no Buffer dependency.
 */

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true });

function bytesToBinary(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return binary;
}

function base64UrlEncode(text) {
  const binary = bytesToBinary(encoder.encode(text));
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64UrlDecode(encoded) {
  if (typeof encoded !== 'string' || encoded.length === 0) {
    throw new Error('Share link is empty.');
  }
  if (!/^[A-Za-z0-9_-]+$/.test(encoded)) {
    throw new Error('Share link contains characters outside base64url.');
  }
  if (encoded.length % 4 === 1) {
    throw new Error('Share link has an invalid length.');
  }

  const padded = encoded.replace(/-/g, '+').replace(/_/g, '/')
    + '='.repeat((4 - (encoded.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return decoder.decode(bytes);
}

/**
 * Encode a profile object as base64url(JSON.stringify({v:1, profile})).
 * Throws if profile is not a plain object.
 */
export function encodeProfile(profile) {
  if (profile === null || typeof profile !== 'object' || Array.isArray(profile)) {
    throw new TypeError('Profile must be an object.');
  }
  return base64UrlEncode(JSON.stringify({ v: 1, profile }));
}

/**
 * Decode a share payload and return the profile object.
 * Throws a descriptive Error for malformed, truncated or unsupported links.
 */
export function decodeProfile(encoded) {
  let text;
  try {
    text = base64UrlDecode(encoded);
  } catch (error) {
    if (error instanceof Error && error.message.startsWith('Share link')) throw error;
    throw new Error('Share link could not be decoded.');
  }

  let payload;
  try {
    payload = JSON.parse(text);
  } catch {
    throw new Error('Share link does not contain valid profile data.');
  }

  if (payload === null || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new Error('Share link payload must be an object.');
  }
  if (payload.v !== 1) {
    throw new Error('Share link version is not supported.');
  }
  if (
    payload.profile === null
    || typeof payload.profile !== 'object'
    || Array.isArray(payload.profile)
  ) {
    throw new Error('Share link is missing its profile.');
  }
  return payload.profile;
}
