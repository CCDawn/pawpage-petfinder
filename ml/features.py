"""Canonical PawPage feature builder (22 numeric features).

This module is a strict Python mirror of ``petfinder/site/js/features.js``
(``FEATURE_NAMES``, ``PROFILE_DEFAULTS``, ``buildFeatures`` /
``featureVector`` and the per-field fallback helpers). Keep the two files in
sync: the browser builds the feature vector with ``features.js`` and the model
is trained on the vectors built here.

Mirrored rules worth calling out (all verified against features.js):

* ``type``: ``pet_type`` is trimmed and lower-cased; ``'dog' -> 1``,
  ``'cat' -> 2``, anything else (including a missing key) -> ``0``.
  ``PROFILE_DEFAULTS['pet_type']`` is ``'dog'`` (the site form default), but
  ``buildFeatures`` itself does *not* merge defaults, so a missing
  ``pet_type`` yields ``type == 0`` here as well.
* ``age_months``: finite number clamped to ``[0, 360]`` (not rounded);
  ``age_log1p = ln(1 + age_months)``; ``age_is_unknown = 1`` when
  ``age_months <= 0``.
* Enum-like fields fall back when the parsed number is not in the allowed
  set (``gender``: 1/2/3 -> 3; ``vaccinated``/``dewormed``/``sterilized``:
  1/2/3 -> 3). ``maturity_size``/``fur_length``/``health``/``state_code`` are
  truncated toward zero, clamped and fall back to ``0`` when not numeric.
* ``quantity``: non-numeric -> ``1``; otherwise ``max(1, floor(value))``.
* ``fee``: non-numeric or negative -> ``0``; otherwise kept as-is (decimals
  preserved).
* ``video_amt``/``photo_amt``: non-numeric or ``<= 0`` -> ``0``; otherwise
  ``floor(value)``.
* Text fields are trimmed with the JavaScript whitespace set (including
  U+FEFF) before counting. ``name_len`` / ``desc_len`` are Unicode code point
  counts (``[...text].length`` in JS, ``len(text)`` in Python) and
  ``desc_words`` splits on runs of JavaScript whitespace. Neither ``name``
  nor ``description`` is truncated here (``sanitizeProfile`` in features.js
  applies ``PROFILE_LIMITS`` before sharing/encoding, not inside
  ``buildFeatures``).
* Every returned feature is a finite ``float`` (no NaN / Infinity).

No third-party imports (stdlib only) so the module also works under
``python -I``.
"""

from __future__ import annotations

import math
import numbers
import re
from typing import Any, Iterable, Mapping

__all__ = [
    "FEATURE_NAMES",
    "PROFILE_LIMITS",
    "PROFILE_DEFAULTS",
    "RAW_COLUMN_NAMES",
    "build_features",
    "feature_vector",
    "raw_row_to_profile",
]

# Order is part of the model contract (matches features.js FEATURE_NAMES).
FEATURE_NAMES = [
    "type",
    "age_months",
    "age_log1p",
    "age_is_unknown",
    "gender",
    "breed_count",
    "color_count",
    "maturity_size",
    "fur_length",
    "vaccinated",
    "dewormed",
    "sterilized",
    "health",
    "quantity",
    "fee",
    "state_code",
    "video_amt",
    "photo_amt",
    "has_name",
    "name_len",
    "desc_len",
    "desc_words",
]

# Mirrors PROFILE_LIMITS in features.js (key names kept identical).
PROFILE_LIMITS = {
    "name": 80,
    "breed": 80,
    "color": 60,
    "description": 5000,
    "ageMonthsMax": 360,
    "stateCodeMax": 20,
}

# Mirrors PROFILE_DEFAULTS in features.js (site form defaults).
PROFILE_DEFAULTS = {
    "pet_type": "dog",
    "name": "",
    "age_months": 0,
    "gender": 3,
    "breed1": "",
    "breed2": "",
    "color1": "",
    "color2": "",
    "color3": "",
    "maturity_size": 0,
    "fur_length": 0,
    "vaccinated": 3,
    "dewormed": 3,
    "sterilized": 3,
    "health": 0,
    "quantity": 1,
    "fee": 0,
    "state_code": 0,
    "video_amt": 0,
    "photo_amt": 0,
    "description": "",
}

# Kaggle PetFinder.my Adoption Prediction raw columns -> profile keys.
RAW_NUMERIC_FIELDS = (
    ("Age", "age_months"),
    ("Gender", "gender"),
    ("MaturitySize", "maturity_size"),
    ("FurLength", "fur_length"),
    ("Vaccinated", "vaccinated"),
    ("Dewormed", "dewormed"),
    ("Sterilized", "sterilized"),
    ("Health", "health"),
    ("Quantity", "quantity"),
    ("Fee", "fee"),
    ("State", "state_code"),
    ("VideoAmt", "video_amt"),
    ("PhotoAmt", "photo_amt"),
)

# Presence-only raw columns: non-empty placeholder string means "present".
# In Kaggle data 0 is the "none" code for Breed2 / Color2 / Color3 (and
# occasionally Breed1/Color1), so 0 is treated as absent.
RAW_PRESENCE_FIELDS = (
    ("Breed1", "breed1"),
    ("Breed2", "breed2"),
    ("Color1", "color1"),
    ("Color2", "color2"),
    ("Color3", "color3"),
)

RAW_TEXT_FIELDS = (
    ("Name", "name"),
    ("Description", "description"),
)

# Raw Kaggle columns referenced by raw_row_to_profile (useful for data.py).
RAW_COLUMN_NAMES = (
    ["Type"]
    + [raw for raw, _ in RAW_NUMERIC_FIELDS]
    + [raw for raw, _ in RAW_PRESENCE_FIELDS]
    + [raw for raw, _ in RAW_TEXT_FIELDS]
)

# JavaScript WhiteSpace + LineTerminator code points (what String.trim() and
# /\s+/ use), including U+FEFF which Python's str.strip() does not remove.
_JS_WHITESPACE = (
    "\t\n\v\f\r "
    "\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_JS_WS_SPLIT_RE = re.compile(
    "[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+"
)

_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
_BIN_RE = re.compile(r"^0[bB][01]+$")
_OCT_RE = re.compile(r"^0[oO][0-7]+$")


def _is_missing_scalar(value: Any) -> bool:
    """True for None, float NaN, numpy NaN and pandas NA (but not 0/'')."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    try:
        result = value != value  # NaN is the only value not equal to itself
        return bool(result)
    except Exception:  # pandas.NA raises on bool(...)
        return True


def _finite_number(value: Any) -> float | None:
    """Mirror finiteNumber() from features.js: finite number or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip(_JS_WHITESPACE)
        if text == "":
            return None
        # Python's float() accepts underscores ("1_0"); JS Number() does not.
        if "_" in text:
            return None
        if _HEX_RE.match(text):
            return float(int(text, 16))
        if _BIN_RE.match(text):
            return float(int(text, 2))
        if _OCT_RE.match(text):
            return float(int(text, 8))
        try:
            parsed = float(text)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, numbers.Real):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _as_string(value: Any) -> str:
    """Mirror asString() from features.js (missing values become '')."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if _is_missing_scalar(value):
        return ""
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        parsed = float(value)
        if math.isfinite(parsed) and parsed.is_integer():
            return str(int(parsed))
        return str(parsed)
    return str(value)


def _trim(value: Any) -> str:
    """Mirror safeTrimmedString(): asString(value).trim() with JS whitespace."""
    return _as_string(value).strip(_JS_WHITESPACE)


def _clamp(value: float, lo: float, hi: float) -> float:
    clamped = min(max(value, lo), hi)
    return 0.0 if clamped == 0 else float(clamped)


def _clamp_int(value: Any, lo: int, hi: int, fallback: int) -> float:
    """Mirror clampInt(): trunc toward zero, clamp, fall back when non-numeric."""
    parsed = _finite_number(value)
    if parsed is None:
        return float(fallback)
    truncated = math.trunc(parsed)
    return float(min(max(truncated, lo), hi))


def _enum_or(value: Any, allowed: Iterable[int], fallback: int) -> float:
    """Mirror enumOr(): numeric value in allowed set, else fallback."""
    parsed = _finite_number(value)
    if parsed is None:
        return float(fallback)
    for option in allowed:
        if parsed == float(option):
            return float(option)
    return float(fallback)


def _positive_int_or_zero(value: Any) -> float:
    """Mirror positiveIntOrZero(): floor(value) if > 0 else 0."""
    parsed = _finite_number(value)
    if parsed is None or parsed <= 0:
        return 0.0
    return float(math.floor(parsed))


def _non_negative_number(value: Any) -> float:
    """Mirror nonNegativeNumber(): parsed value if >= 0 else 0."""
    parsed = _finite_number(value)
    if parsed is None or parsed < 0:
        return 0.0
    return 0.0 if parsed == 0 else float(parsed)


def _code_point_length(text: str) -> int:
    """JS [...text].length / Python len(text) (both count code points)."""
    return len(text)


def _word_count(trimmed_text: str) -> int:
    """Mirror trimmedDescription.split(/\\s+/).filter(Boolean).length."""
    if trimmed_text == "":
        return 0
    return sum(1 for token in _JS_WS_SPLIT_RE.split(trimmed_text) if token)


def build_features(profile: Mapping[str, Any] | None) -> dict[str, float]:
    """Build all 22 canonical features from a profile dict.

    Tolerant of ``None`` profiles, missing keys, ``None``/empty strings,
    NaN/inf and unparseable values: every field falls back exactly like
    ``buildFeatures`` in site/js/features.js. Returns a dict keyed (and
    ordered) by ``FEATURE_NAMES``; every value is a finite ``float``.
    """
    source = profile if isinstance(profile, Mapping) else {}

    pet_type = _trim(source.get("pet_type")).lower()
    type_value = 1.0 if pet_type == "dog" else 2.0 if pet_type == "cat" else 0.0

    raw_age = _finite_number(source.get("age_months"))
    age_months = _clamp(
        0.0 if raw_age is None else raw_age,
        0.0,
        float(PROFILE_LIMITS["ageMonthsMax"]),
    )
    age_log1p = math.log(1.0 + age_months)
    age_is_unknown = 1.0 if age_months <= 0 else 0.0

    breed1 = _trim(source.get("breed1"))
    breed2 = _trim(source.get("breed2"))
    breed_count = float((1 if breed1 != "" else 0) + (1 if breed2 != "" else 0))

    color_count = 0
    for key in ("color1", "color2", "color3"):
        if _trim(source.get(key)) != "":
            color_count += 1

    raw_quantity = _finite_number(source.get("quantity"))
    quantity = 1.0 if raw_quantity is None else float(max(1, math.floor(raw_quantity)))

    trimmed_name = _trim(source.get("name"))
    trimmed_description = _trim(source.get("description"))

    features = {
        "type": type_value,
        "age_months": age_months,
        "age_log1p": age_log1p,
        "age_is_unknown": age_is_unknown,
        "gender": _enum_or(source.get("gender"), (1, 2, 3), 3),
        "breed_count": breed_count,
        "color_count": float(color_count),
        "maturity_size": _clamp_int(source.get("maturity_size"), 0, 4, 0),
        "fur_length": _clamp_int(source.get("fur_length"), 0, 3, 0),
        "vaccinated": _enum_or(source.get("vaccinated"), (1, 2, 3), 3),
        "dewormed": _enum_or(source.get("dewormed"), (1, 2, 3), 3),
        "sterilized": _enum_or(source.get("sterilized"), (1, 2, 3), 3),
        "health": _clamp_int(source.get("health"), 0, 3, 0),
        "quantity": quantity,
        "fee": _non_negative_number(source.get("fee")),
        "state_code": _clamp_int(source.get("state_code"), 0, int(PROFILE_LIMITS["stateCodeMax"]), 0),
        "video_amt": _positive_int_or_zero(source.get("video_amt")),
        "photo_amt": _positive_int_or_zero(source.get("photo_amt")),
        "has_name": 1.0 if trimmed_name != "" else 0.0,
        "name_len": float(_code_point_length(trimmed_name)),
        "desc_len": float(_code_point_length(trimmed_description)),
        "desc_words": float(_word_count(trimmed_description)),
    }
    return {name: float(features[name]) for name in FEATURE_NAMES}


def feature_vector(
    profile: Mapping[str, Any] | None,
    feature_names: Iterable[str] = FEATURE_NAMES,
) -> list[float]:
    """Return a list of feature values ordered exactly like ``feature_names``.

    Raises ``ValueError`` when a requested feature name is unknown (mirrors
    ``featureVector`` in features.js, which throws for unknown features).
    """
    if feature_names is None or isinstance(feature_names, (str, bytes)):
        raise TypeError("feature_names must be an iterable of feature names.")
    names = list(feature_names)
    features = build_features(profile)
    vector: list[float] = []
    for name in names:
        if not isinstance(name, str) or name not in features:
            raise ValueError(f'Unknown feature requested by model: "{name}"')
        vector.append(features[name])
    return vector


def _text_value(value: Any) -> str:
    """Raw text column -> profile string: keep as-is, missing -> ''."""
    if _is_missing_scalar(value):
        return ""
    return _as_string(value)


def _pet_type(value: Any) -> str:
    """Kaggle Type code (1 dog / 2 cat) -> profile pet_type string."""
    parsed = _finite_number(value)
    if parsed == 1:
        return "dog"
    if parsed == 2:
        return "cat"
    text = _trim(value).lower()
    if text == "dog":
        return "dog"
    if text == "cat":
        return "cat"
    return ""


def _presence_placeholder(value: Any) -> str:
    """Non-empty string placeholder when a breed/color code is present.

    Missing values, empty strings and the code 0 (the Kaggle "none" code)
    map to ''. Any other value becomes a non-empty string placeholder so
    ``build_features`` only needs to test presence.
    """
    if _is_missing_scalar(value):
        return ""
    if isinstance(value, str):
        text = _trim(value)
        if text == "":
            return ""
        parsed = _finite_number(text)
        if parsed is not None:
            if parsed == 0:
                return ""
            return _as_string(parsed)
        return text
    parsed = _finite_number(value)
    if parsed is None or parsed == 0:
        return ""
    return _as_string(parsed)


def raw_row_to_profile(row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Convert one raw Kaggle train row into a site-compatible profile dict.

    Column mapping (raw Kaggle -> profile key):
      Type -> pet_type ('dog' / 'cat'), Name -> name, Description -> description,
      Age -> age_months, Gender -> gender, MaturitySize -> maturity_size,
      FurLength -> fur_length, Vaccinated -> vaccinated, Dewormed -> dewormed,
      Sterilized -> sterilized, Health -> health, Quantity -> quantity,
      Fee -> fee, State -> state_code, VideoAmt -> video_amt,
      PhotoAmt -> photo_amt, Breed1/Breed2 -> breed1/breed2,
      Color1/Color2/Color3 -> color1/color2/color3.
    Breed/color columns become non-empty string placeholders when present and
    '' when absent (0 / missing). Name and description are passed through
    unchanged (missing -> ''). Missing numeric columns fall back to
    ``PROFILE_DEFAULTS``; PetID / AdoptionSpeed are ignored.
    """
    source = row if isinstance(row, Mapping) else {}
    profile: dict[str, Any] = dict(PROFILE_DEFAULTS)
    profile["pet_type"] = _pet_type(source.get("Type"))

    for raw_key, profile_key in RAW_NUMERIC_FIELDS:
        parsed = _finite_number(source.get(raw_key))
        profile[profile_key] = parsed if parsed is not None else PROFILE_DEFAULTS[profile_key]

    for raw_key, profile_key in RAW_PRESENCE_FIELDS:
        profile[profile_key] = _presence_placeholder(source.get(raw_key))

    for raw_key, profile_key in RAW_TEXT_FIELDS:
        profile[profile_key] = _text_value(source.get(raw_key))

    # Keep a stable key order matching PROFILE_DEFAULTS.
    return {key: profile[key] for key in PROFILE_DEFAULTS}
