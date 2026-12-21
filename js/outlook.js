/**
 * PawPage outlook helpers shared by the builder and PawPage.
 *
 * Pure ES module: no DOM, no network, safe to import from Node tests.
 * Class order follows the pawpage-gbdt-v1 contract for the
 * adoption_speed_5class task: 0 Same day, 1 1–7 days, 2 8–30 days,
 * 3 31–90 days, 4 100+ days / not adopted.
 */

export const LONG_STAY_CLASS_INDICES = Object.freeze([3, 4]);

export const HEALTH_LABELS = Object.freeze({
  0: 'Not specified',
  1: 'Healthy',
  2: 'Minor condition',
  3: 'Serious condition (managed)',
});

/**
 * Round probabilities to percentages with one decimal so the displayed
 * values always add up to exactly 100.0 (largest-remainder method).
 * Returns an array of numbers such as [19.4, 32.0, 35.0, 10.0, 3.6].
 */
export function displayPercents(probabilities) {
  if (!Array.isArray(probabilities) || probabilities.length === 0) return [];
  const scaled = probabilities.map((value) => {
    const numeric = Number(value);
    return Number.isFinite(numeric) && numeric > 0 ? numeric * 1000 : 0;
  });
  const floors = scaled.map((value) => Math.floor(value));
  const floorSum = floors.reduce((sum, value) => sum + value, 0);
  let remaining = 1000 - floorSum;
  const result = floors.slice();

  if (remaining > 0) {
    const order = scaled
      .map((value, index) => ({ index, fraction: value - Math.floor(value) }))
      .sort((a, b) => b.fraction - a.fraction || a.index - b.index);
    let cursor = 0;
    while (remaining > 0) {
      result[order[cursor % order.length].index] += 1;
      cursor += 1;
      remaining -= 1;
    }
  } else if (remaining < 0) {
    // Only reachable for inputs that do not sum to 1; trim from the
    // smallest fractional parts that still have a unit to give.
    const order = scaled
      .map((value, index) => ({ index, fraction: value - Math.floor(value) }))
      .sort((a, b) => a.fraction - b.fraction || a.index - b.index);
    let cursor = 0;
    while (remaining < 0) {
      const target = result[order[cursor % order.length].index];
      if (target > 0) {
        result[order[cursor % order.length].index] -= 1;
        remaining += 1;
      }
      cursor += 1;
      if (cursor > order.length * 10000) break;
    }
  }

  return result.map((tenths) => tenths / 10);
}

/** Long-stay risk = P(class 3) + P(class 4). */
export function longStayRisk(probabilities) {
  return LONG_STAY_CLASS_INDICES.reduce((sum, index) => sum + (probabilities[index] || 0), 0);
}

/**
 * Bucket a long-stay risk fraction into a low / moderate / high band.
 * Thresholds: < 0.25 low, 0.25–<0.50 moderate, >= 0.50 high.
 */
export function riskBand(risk) {
  if (risk < 0.25) {
    return { key: 'low', label: 'Lower long-stay risk' };
  }
  if (risk < 0.5) {
    return { key: 'moderate', label: 'Moderate long-stay risk' };
  }
  return { key: 'high', label: 'Higher long-stay risk' };
}

/** Format whole months for display. 0 means "age unknown" in PawPage. */
export function formatAge(months) {
  const value = Number.isFinite(Number(months)) ? Math.max(0, Math.trunc(Number(months))) : 0;
  if (value <= 0) return 'Age unknown';
  if (value < 12) return `${value} month${value === 1 ? '' : 's'}`;
  const years = Math.floor(value / 12);
  const rest = value % 12;
  const yearPart = `${years} yr${years === 1 ? '' : 's'}`;
  return rest === 0 ? yearPart : `${yearPart} ${rest} mo`;
}

/** Format a dollar amount without trailing ".00" for whole numbers. */
export function formatMoney(amount) {
  const numeric = Number(amount);
  if (!Number.isFinite(numeric) || numeric <= 0) return '$0';
  const rounded = Math.round(numeric * 100) / 100;
  return Number.isInteger(rounded) ? `$${rounded}` : `$${rounded.toFixed(2)}`;
}

export function typeLabel(petType) {
  return petType === 'cat' ? 'Cat' : 'Dog';
}

/** One-line identity used on the PawPage header and share card. */
export function formatProfileMeta(profile) {
  const source = profile !== null && typeof profile === 'object' ? profile : {};
  const parts = [
    typeLabel(source.pet_type),
    formatAge(source.age_months),
  ];
  const breed = typeof source.breed1 === 'string' ? source.breed1.trim() : '';
  if (breed !== '') parts.push(breed);
  const quantity = Number(source.quantity);
  if (Number.isFinite(quantity) && quantity > 1) {
    parts.push(`${Math.floor(quantity)} pets listed together`);
  }
  return parts.join(' · ');
}

/** True when a value is a whole number inside an inclusive range. */
export function inRange(value, min, max) {
  return Number.isFinite(value) && value >= min && value <= max;
}
