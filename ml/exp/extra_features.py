"""Extra feature builders for the exp1 ablation (text, sentiment, metadata, rescuer).

All builders are deterministic and keep the raw input untouched:

* ``build_sentiment_table`` — per-PetID aggregates of
  ``train_sentiment/<PetID>.json`` (Google NLP style documentSentiment /
  sentences / entities / categories).
* ``build_metadata_table`` — per-PetID aggregates of
  ``train_metadata/<PetID>-<idx>.json`` (Google Vision style
  labelAnnotations / imagePropertiesAnnotation.dominantColors /
  cropHintsAnnotation) plus per-pet label score dicts for fold-local top-K
  multi-hot columns.
* ``build_rescuer_table`` — leave-one-out rescuer aggregates computed only
  from canonical feature columns (never from labels). Note: because the CV
  folds are grouped by RescuerID, validation rescuers never appear in the
  training fold; these aggregates are transductive (use the feature columns
  of all train rows, self-excluded) and are a research-only upper-bound
  signal, not deployable for brand-new rescuers.
* ``FoldTextSVD`` — TF-IDF (word 1-2 grams, sublinear tf, float32) +
  TruncatedSVD fitted on the training fold only.
* ``select_top_labels`` / ``build_label_matrix`` — fold-local top-K label
  vocabulary selection for metadata multi-hot score columns.

Only numpy / pandas / scikit-learn are used (no lightgbm).
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "SENT_FEATURE_NAMES",
    "META_NUMERIC_FEATURE_NAMES",
    "META_LABEL_FEATURE_PREFIX",
    "META_TOP_LABELS_K",
    "RESCUER_LOO_COLUMNS",
    "RESCUER_FEATURE_NAMES",
    "FoldTextSVD",
    "build_sentiment_table",
    "build_metadata_table",
    "build_rescuer_table",
    "select_top_labels",
    "build_label_matrix",
    "describe_numeric",
    "scan_image_files",
]

NAN = float("nan")

SENT_FEATURE_NAMES = [
    "sent_has_file",
    "sent_doc_score",
    "sent_doc_magnitude",
    "sent_n_sentences",
    "sent_sent_score_mean",
    "sent_sent_score_min",
    "sent_sent_score_max",
    "sent_sent_score_std",
    "sent_sent_mag_mean",
    "sent_sent_mag_max",
    "sent_sent_mag_sum",
    "sent_pos_count",
    "sent_neg_count",
    "sent_neutral_count",
    "sent_pos_frac",
    "sent_neg_frac",
    "sent_n_entities",
    "sent_entity_person",
    "sent_entity_location",
    "sent_entity_other",
    "sent_entity_other_type",
    "sent_entity_person_frac",
    "sent_entity_location_frac",
    "sent_entity_salience_mean",
    "sent_entity_salience_max",
    "sent_n_categories",
    "sent_has_categories",
    "sent_tokens_count",
    "sent_lang_en",
]

META_NUMERIC_FEATURE_NAMES = [
    "meta_has_files",
    "meta_n_files",
    "meta_file_diff",
    "meta_n_files_per_photo",
    "meta_n_unique_labels",
    "meta_labels_per_image_mean",
    "meta_label_score_mean",
    "meta_label_top_score_mean",
    "meta_label_top_score_max",
    "meta_label_high_frac",
    "meta_n_colors_mean",
    "meta_brightness_mean",
    "meta_brightness_std",
    "meta_saturation_mean",
    "meta_saturation_std",
    "meta_red_mean",
    "meta_green_mean",
    "meta_blue_mean",
    "meta_color_entropy_mean",
    "meta_color_top_frac_mean",
    "meta_color_top_score_mean",
    "meta_crops_mean",
    "meta_crop_conf_mean",
    "meta_crop_conf_max",
    "meta_crop_importance_mean",
]

META_LABEL_FEATURE_PREFIX = "meta_lbl_"
META_TOP_LABELS_K = 40

RESCUER_LOO_COLUMNS = (
    "age_months",
    "fee",
    "photo_amt",
    "video_amt",
    "desc_len",
    "desc_words",
    "quantity",
    "sterilized",
    "vaccinated",
    "breed_count",
    "color_count",
)

RESCUER_FEATURE_NAMES = (
    ["resc_n_listings", "resc_n_other"]
    + [f"resc_{col}_{stat}_loo" for col in RESCUER_LOO_COLUMNS for stat in ("mean", "std")]
    + ["resc_dog_frac_loo", "resc_has_name_frac_loo", "resc_same_state_frac_loo"]
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _to_float(value: Any, default: float = NAN) -> float:
    try:
        if value is None:
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _finite_array(values: Sequence[Any]) -> np.ndarray:
    arr = np.asarray(
        [_to_float(v, NAN) for v in values], dtype=float
    )
    return arr[np.isfinite(arr)]


def _mean(values: Sequence[Any]) -> float:
    arr = _finite_array(values)
    return float(arr.mean()) if arr.size else NAN


def _std(values: Sequence[Any]) -> float:
    arr = _finite_array(values)
    if arr.size == 0:
        return NAN
    return float(arr.std(ddof=0))


def _max(values: Sequence[Any]) -> float:
    arr = _finite_array(values)
    return float(arr.max()) if arr.size else NAN


def _min(values: Sequence[Any]) -> float:
    arr = _finite_array(values)
    return float(arr.min()) if arr.size else NAN


def describe_numeric(values: Any) -> dict[str, Any]:
    """Summary stats for audit JSON (non-finite values ignored)."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    q = np.percentile(arr, [0, 25, 50, 75, 90, 95, 99, 100])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "max": float(q[7]),
    }


# ---------------------------------------------------------------------------
# sentiment JSON
# ---------------------------------------------------------------------------


def _parse_sentiment_json(data: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    """Parse one sentiment JSON object into a feature row + audit extras."""
    doc = data.get("documentSentiment") or {}
    doc_score = _to_float(doc.get("score"))
    doc_mag = _to_float(doc.get("magnitude"))

    sentences = data.get("sentences") or []
    n_sentences = len(sentences) if isinstance(sentences, list) else 0
    scores: list[float] = []
    mags: list[float] = []
    if isinstance(sentences, list):
        for item in sentences:
            if not isinstance(item, Mapping):
                continue
            sent = item.get("sentiment") or {}
            scores.append(_to_float(sent.get("score")))
            mags.append(_to_float(sent.get("magnitude")))
    score_arr = _finite_array(scores)
    mag_arr = _finite_array(mags)
    pos_count = int((score_arr > 0.1).sum())
    neg_count = int((score_arr < -0.1).sum())
    counted = int(score_arr.size)
    neutral_count = max(n_sentences - pos_count - neg_count, 0)
    pos_frac = float(pos_count / counted) if counted else 0.0
    neg_frac = float(neg_count / counted) if counted else 0.0

    entities = data.get("entities") or []
    n_entities = len(entities) if isinstance(entities, list) else 0
    type_counts: Counter[str] = Counter()
    saliences: list[float] = []
    if isinstance(entities, list):
        for ent in entities:
            if not isinstance(ent, Mapping):
                continue
            etype = str(ent.get("type", "OTHER")).upper() or "OTHER"
            type_counts[etype] += 1
            saliences.append(_to_float(ent.get("salience")))
    person = type_counts.get("PERSON", 0)
    location = type_counts.get("LOCATION", 0)
    other = type_counts.get("OTHER", 0)
    other_type = n_entities - person - location - other
    sal = _finite_array(saliences)

    categories = data.get("categories") or []
    n_categories = len(categories) if isinstance(categories, list) else 0
    tokens = data.get("tokens") or []
    tokens_count = len(tokens) if isinstance(tokens, list) else 0
    language = str(data.get("language", "") or "").lower()

    row = {
        "sent_has_file": 1.0,
        "sent_doc_score": doc_score,
        "sent_doc_magnitude": doc_mag,
        "sent_n_sentences": float(n_sentences),
        "sent_sent_score_mean": float(score_arr.mean()) if score_arr.size else NAN,
        "sent_sent_score_min": float(score_arr.min()) if score_arr.size else NAN,
        "sent_sent_score_max": float(score_arr.max()) if score_arr.size else NAN,
        "sent_sent_score_std": float(score_arr.std(ddof=0)) if score_arr.size else NAN,
        "sent_sent_mag_mean": float(mag_arr.mean()) if mag_arr.size else NAN,
        "sent_sent_mag_max": float(mag_arr.max()) if mag_arr.size else NAN,
        "sent_sent_mag_sum": float(mag_arr.sum()) if mag_arr.size else 0.0,
        "sent_pos_count": float(pos_count),
        "sent_neg_count": float(neg_count),
        "sent_neutral_count": float(neutral_count),
        "sent_pos_frac": pos_frac,
        "sent_neg_frac": neg_frac,
        "sent_n_entities": float(n_entities),
        "sent_entity_person": float(person),
        "sent_entity_location": float(location),
        "sent_entity_other": float(other),
        "sent_entity_other_type": float(other_type),
        "sent_entity_person_frac": float(person / n_entities) if n_entities else 0.0,
        "sent_entity_location_frac": float(location / n_entities) if n_entities else 0.0,
        "sent_entity_salience_mean": float(sal.mean()) if sal.size else NAN,
        "sent_entity_salience_max": float(sal.max()) if sal.size else NAN,
        "sent_n_categories": float(n_categories),
        "sent_has_categories": 1.0 if n_categories > 0 else 0.0,
        "sent_tokens_count": float(tokens_count),
        "sent_lang_en": 1.0 if language == "en" else 0.0,
    }

    extras = {
        "doc_score": doc_score,
        "doc_magnitude": doc_mag,
        "n_sentences": n_sentences,
        "n_entities": n_entities,
        "entity_types": dict(type_counts),
        "n_categories": n_categories,
        "tokens_count": tokens_count,
        "language": language or "missing",
        "n_pos": pos_count,
        "n_neg": neg_count,
    }
    return row, extras


def build_sentiment_table(
    pet_ids: Sequence[str],
    sentiment_dir: str | Path,
    verbose: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate ``train_sentiment/<PetID>.json`` for each PetID in order.

    Returns ``(DataFrame[pet_ids, SENT_FEATURE_NAMES], audit_stats)``.
    Missing files get ``sent_has_file=0``, counts/fracs 0 and NaN for
    continuous sentiment statistics.
    """
    pet_ids = [str(p) for p in pet_ids]
    root = Path(sentiment_dir)
    files: dict[str, Path] = {}
    total_files = 0
    if root.is_dir():
        for entry in os.scandir(root):
            if entry.is_file() and entry.name.lower().endswith(".json"):
                total_files += 1
                files[entry.name[:-5]] = Path(entry.path)
    else:
        raise FileNotFoundError(f"Sentiment directory not found: {root}")

    n = len(pet_ids)
    row_lookup: dict[str, int] = {pid: i for i, pid in enumerate(pet_ids)}
    matrix = np.full((n, len(SENT_FEATURE_NAMES)), NAN, dtype=np.float64)
    # default row for missing files
    default_row, _ = _parse_sentiment_json({})
    default_row["sent_has_file"] = 0.0
    default_row["sent_doc_score"] = NAN
    default_row["sent_doc_magnitude"] = NAN
    default_vec = np.asarray([default_row[name] for name in SENT_FEATURE_NAMES], dtype=float)
    matrix[:] = default_vec[None, :]

    parse_errors = 0
    missing_pets = 0
    extra_files = 0
    languages: Counter[str] = Counter()
    entity_types: Counter[str] = Counter()
    doc_scores: list[float] = []
    doc_mags: list[float] = []
    n_sentences_list: list[float] = []
    n_entities_list: list[float] = []
    n_categories_list: list[float] = []
    sentence_scores: list[float] = []

    for index, pid in enumerate(pet_ids):
        path = files.get(pid)
        if path is None:
            missing_pets += 1
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, Mapping):
                raise ValueError("sentiment JSON root is not an object")
            row, extras = _parse_sentiment_json(payload)
        except Exception:
            parse_errors += 1
            continue
        matrix[index] = [row[name] for name in SENT_FEATURE_NAMES]
        languages[str(extras["language"])] += 1
        for key, val in extras["entity_types"].items():
            entity_types[key] += int(val)
        doc_scores.append(extras["doc_score"])
        doc_mags.append(extras["doc_magnitude"])
        n_sentences_list.append(float(extras["n_sentences"]))
        n_entities_list.append(float(extras["n_entities"]))
        n_categories_list.append(float(extras["n_categories"]))
        sentence_scores.append(row["sent_sent_score_mean"])

    for stem in files:
        if stem not in row_lookup:
            extra_files += 1

    frame = pd.DataFrame(matrix, columns=SENT_FEATURE_NAMES, index=pet_ids)
    with_file = matrix[:, SENT_FEATURE_NAMES.index("sent_has_file")] == 1.0
    stats = {
        "sentiment_dir": str(root),
        "files_total": int(total_files),
        "files_not_matching_train_pet_ids": int(extra_files),
        "pets_total": int(n),
        "pets_with_file": int(with_file.sum()),
        "pets_missing_file": int(n - int(with_file.sum())),
        "pets_missing_file_pct": float(100.0 * (n - int(with_file.sum())) / n) if n else 0.0,
        "parse_errors": int(parse_errors),
        "languages_top": dict(languages.most_common(10)),
        "entity_types_total": dict(entity_types.most_common()),
        "doc_score": describe_numeric(doc_scores),
        "doc_magnitude": describe_numeric(doc_mags),
        "sentences_per_pet": describe_numeric(n_sentences_list),
        "entities_per_doc": describe_numeric(n_entities_list),
        "categories_per_doc": describe_numeric(n_categories_list),
        "categories_nonempty": int(sum(1 for v in n_categories_list if v > 0)),
        "sentence_score_mean_per_pet": describe_numeric(sentence_scores),
    }
    if verbose:
        print(
            f"[sentiment] files={total_files} with_file={stats['pets_with_file']}/{n} "
            f"missing={stats['pets_missing_file']} parse_errors={parse_errors}"
        )
    return frame, stats


# ---------------------------------------------------------------------------
# metadata JSON (Google Vision)
# ---------------------------------------------------------------------------


def _color_metrics(colors: Any) -> dict[str, float] | None:
    """Per-image dominant-colour summary (None when no usable colours)."""
    if not isinstance(colors, list) or len(colors) == 0:
        return None
    fractions: list[float] = []
    reds: list[float] = []
    greens: list[float] = []
    blues: list[float] = []
    sats: list[float] = []
    top_score = 0.0
    for item in colors:
        if not isinstance(item, Mapping):
            continue
        color = item.get("color") or {}
        r = min(255.0, max(0.0, _to_float(color.get("red"), 0.0)))
        g = min(255.0, max(0.0, _to_float(color.get("green"), 0.0)))
        b = min(255.0, max(0.0, _to_float(color.get("blue"), 0.0)))
        frac = _to_float(item.get("pixelFraction"))
        if not math.isfinite(frac) or frac < 0:
            frac = _to_float(item.get("score"), 0.0)
            if not math.isfinite(frac) or frac < 0:
                frac = 0.0
        score = _to_float(item.get("score"), 0.0)
        if not math.isfinite(score):
            score = 0.0
        top_score = max(top_score, score)
        fractions.append(frac)
        reds.append(r)
        greens.append(g)
        blues.append(b)
        mx = max(r, g, b)
        mn = min(r, g, b)
        sats.append((mx - mn) / mx if mx > 0 else 0.0)
    if not fractions:
        return None
    fr = np.asarray(fractions, dtype=float)
    total = float(fr.sum())
    if total <= 0:
        fr = np.full(fr.size, 1.0 / fr.size)
    else:
        fr = fr / total
    r_mean = float(np.dot(fr, reds))
    g_mean = float(np.dot(fr, greens))
    b_mean = float(np.dot(fr, blues))
    brightness = (0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean) / 255.0
    saturation = float(np.dot(fr, sats))
    entropy = float(-(fr * np.log2(np.maximum(fr, 1e-12))).sum())
    return {
        "colors_n": float(fr.size),
        "brightness": brightness,
        "saturation": saturation,
        "red": r_mean / 255.0,
        "green": g_mean / 255.0,
        "blue": b_mean / 255.0,
        "entropy": entropy,
        "top_frac": float(fr.max()),
        "top_score": float(top_score),
    }


def _parse_metadata_json(
    data: Mapping[str, Any],
    pet_label_scores: dict[str, float],
    label_image_counts: Counter[str],
) -> dict[str, Any]:
    """Parse one image metadata JSON; updates pet_label_scores pragmatically."""
    out: dict[str, Any] = {
        "labels_n": 0,
        "label_score_sum": 0.0,
        "label_top_score": NAN,
        "label_high": 0,
        "has_labels": False,
        "labels_unique": 0,
        "colors": None,
        "crops_n": 0,
        "crop_confs": [],
        "crop_imps": [],
        "has_crops": False,
    }
    labels = data.get("labelAnnotations")
    if isinstance(labels, list) and labels:
        seen_labels: set[str] = set()
        scores: list[float] = []
        high = 0
        for ann in labels:
            if not isinstance(ann, Mapping):
                continue
            desc = str(ann.get("description", "") or "").strip().lower()
            if not desc:
                continue
            score = _to_float(ann.get("score"), 0.0)
            if not math.isfinite(score):
                score = 0.0
            scores.append(score)
            if score >= 0.8:
                high += 1
            seen_labels.add(desc)
            prev = pet_label_scores.get(desc)
            if prev is None or score > prev:
                pet_label_scores[desc] = float(score)
        if seen_labels:
            for desc in seen_labels:
                label_image_counts[desc] += 1
            out["labels_n"] = len(scores)
            out["labels_unique"] = len(seen_labels)
            out["label_score_sum"] = float(sum(scores))
            out["label_top_score"] = float(max(scores)) if scores else NAN
            out["label_high"] = int(high)
            out["has_labels"] = True

    props = data.get("imagePropertiesAnnotation")
    if isinstance(props, Mapping):
        dominant = props.get("dominantColors")
        if isinstance(dominant, Mapping):
            out["colors"] = _color_metrics(dominant.get("colors"))

    crops = data.get("cropHintsAnnotation")
    if isinstance(crops, Mapping):
        hints = crops.get("cropHints")
        if isinstance(hints, list) and hints:
            out["has_crops"] = True
            out["crops_n"] = len(hints)
            for hint in hints:
                if not isinstance(hint, Mapping):
                    continue
                conf = _to_float(hint.get("confidence"))
                imp = _to_float(hint.get("importanceFraction"))
                if math.isfinite(conf):
                    out["crop_confs"].append(conf)
                if math.isfinite(imp):
                    out["crop_imps"].append(imp)
    return out


def build_metadata_table(
    pet_ids: Sequence[str],
    metadata_dir: str | Path,
    photo_amt: Sequence[float] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, float]], dict[str, Any]]:
    """Aggregate ``train_metadata/<PetID>-<idx>.json`` for each PetID.

    Returns
    -------
    numeric : DataFrame indexed by pet_ids with META_NUMERIC_FEATURE_NAMES
        (NaN for pets without metadata files / missing sub-fields).
    label_scores : list of dict ``{label_description: max_score}`` per pet
        (labels lower-cased; empty dict when no metadata).
    stats : audit summary (coverage, file counts vs PhotoAmt, label/colour/
        crop distributions, top labels by image presence).
    """
    pet_ids = [str(p) for p in pet_ids]
    root = Path(metadata_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Metadata directory not found: {root}")

    files_by_pet: dict[str, list[str]] = {}
    total_files = 0
    for entry in os.scandir(root):
        if not entry.is_file() or not entry.name.lower().endswith(".json"):
            continue
        total_files += 1
        stem = entry.name[:-5]
        pet_id = stem.rsplit("-", 1)[0]
        files_by_pet.setdefault(pet_id, []).append(entry.path)
    for paths in files_by_pet.values():
        paths.sort()

    pet_id_set = set(pet_ids)
    n = len(pet_ids)
    numeric = np.full((n, len(META_NUMERIC_FEATURE_NAMES)), NAN, dtype=np.float64)
    label_scores: list[dict[str, float]] = [{} for _ in range(n)]

    label_image_counts: Counter[str] = Counter()
    parse_errors = 0
    images_total = 0
    images_with_labels = 0
    images_with_colors = 0
    images_with_crops = 0
    labels_n_list: list[float] = []
    label_score_list: list[float] = []
    label_top_list: list[float] = []
    colors_n_list: list[float] = []
    brightness_list: list[float] = []
    saturation_list: list[float] = []
    entropy_list: list[float] = []
    crops_n_list: list[float] = []
    crop_conf_list: list[float] = []
    crop_imp_list: list[float] = []
    file_counts: list[float] = []
    photo_amt_values: list[float] = []
    missing_pets = 0
    extra_files = 0

    for index, pid in enumerate(pet_ids):
        paths = files_by_pet.get(pid, [])
        n_files = len(paths)
        file_counts.append(float(n_files))
        photo_val = NAN
        if photo_amt is not None:
            photo_val = _to_float(photo_amt[index], NAN)
            photo_amt_values.append(photo_val)
        if n_files == 0:
            missing_pets += 1
            numeric[index, 0] = 0.0  # meta_has_files
            numeric[index, 1] = 0.0  # meta_n_files
            if photo_amt is not None:
                numeric[index, 2] = 0.0 - photo_val if math.isfinite(photo_val) else NAN
                numeric[index, 3] = 0.0
            continue

        scores = label_scores[index]
        labels_n_per_image: list[float] = []
        label_tops: list[float] = []
        label_high_total = 0
        label_count_total = 0
        label_score_sum_total = 0.0
        colors_metrics: list[dict[str, float]] = []
        crops_per_image: list[float] = []
        confs_all: list[float] = []
        imps_all: list[float] = []

        for path in paths:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                if not isinstance(payload, Mapping):
                    raise ValueError("metadata JSON root is not an object")
            except Exception:
                parse_errors += 1
                continue
            images_total += 1
            parsed = _parse_metadata_json(payload, scores, label_image_counts)
            if parsed["has_labels"]:
                images_with_labels += 1
                labels_n_list.append(float(parsed["labels_n"]))
                labels_n_per_image.append(float(parsed["labels_n"]))
                label_score_list.append(float(parsed["label_score_sum"] / parsed["labels_n"]))
                label_top_list.append(float(parsed["label_top_score"]))
                label_tops.append(float(parsed["label_top_score"]))
                label_high_total += int(parsed["label_high"])
                label_count_total += int(parsed["labels_n"])
                label_score_sum_total += float(parsed["label_score_sum"])
            if parsed["colors"] is not None:
                images_with_colors += 1
                cm = parsed["colors"]
                colors_metrics.append(cm)
                colors_n_list.append(cm["colors_n"])
                brightness_list.append(cm["brightness"])
                saturation_list.append(cm["saturation"])
                entropy_list.append(cm["entropy"])
            crops_per_image.append(float(parsed["crops_n"]))
            crops_n_list.append(float(parsed["crops_n"]))
            if parsed["has_crops"]:
                images_with_crops += 1
            confs_all.extend(parsed["crop_confs"])
            imps_all.extend(parsed["crop_imps"])
            crop_conf_list.extend(parsed["crop_confs"])
            crop_imp_list.extend(parsed["crop_imps"])

        row: dict[str, float] = {
            "meta_has_files": 1.0,
            "meta_n_files": float(n_files),
            "meta_file_diff": (float(n_files) - photo_val) if math.isfinite(photo_val) else NAN,
            "meta_n_files_per_photo": (
                float(n_files) / max(photo_val, 1.0) if math.isfinite(photo_val) else NAN
            ),
            "meta_n_unique_labels": float(len(scores)),
            "meta_labels_per_image_mean": _mean(labels_n_per_image),
            "meta_label_score_mean": (
                float(label_score_sum_total / label_count_total) if label_count_total > 0 else NAN
            ),
            "meta_label_top_score_mean": _mean(label_tops),
            "meta_label_top_score_max": _max(label_tops),
            "meta_label_high_frac": (
                float(label_high_total / label_count_total) if label_count_total > 0 else NAN
            ),
            "meta_n_colors_mean": (
                float(np.mean([m["colors_n"] for m in colors_metrics])) if colors_metrics else NAN
            ),
            "meta_brightness_mean": _mean([m["brightness"] for m in colors_metrics]),
            "meta_brightness_std": _std([m["brightness"] for m in colors_metrics]),
            "meta_saturation_mean": _mean([m["saturation"] for m in colors_metrics]),
            "meta_saturation_std": _std([m["saturation"] for m in colors_metrics]),
            "meta_red_mean": _mean([m["red"] for m in colors_metrics]),
            "meta_green_mean": _mean([m["green"] for m in colors_metrics]),
            "meta_blue_mean": _mean([m["blue"] for m in colors_metrics]),
            "meta_color_entropy_mean": _mean([m["entropy"] for m in colors_metrics]),
            "meta_color_top_frac_mean": _mean([m["top_frac"] for m in colors_metrics]),
            "meta_color_top_score_mean": _mean([m["top_score"] for m in colors_metrics]),
            "meta_crops_mean": _mean(crops_per_image),
            "meta_crop_conf_mean": _mean(confs_all),
            "meta_crop_conf_max": _max(confs_all),
            "meta_crop_importance_mean": _mean(imps_all),
        }
        numeric[index] = [row[name] for name in META_NUMERIC_FEATURE_NAMES]

    for pet_id in files_by_pet:
        if pet_id not in pet_id_set:
            extra_files += len(files_by_pet[pet_id])

    frame = pd.DataFrame(numeric, columns=META_NUMERIC_FEATURE_NAMES, index=pet_ids)
    file_arr = np.asarray(file_counts, dtype=float)
    pets_with_files = int((file_arr > 0).sum())
    stats: dict[str, Any] = {
        "metadata_dir": str(root),
        "files_total": int(total_files),
        "files_not_matching_train_pet_ids": int(extra_files),
        "pets_total": int(n),
        "pets_with_files": pets_with_files,
        "pets_without_files": int(n - pets_with_files),
        "pets_without_files_pct": float(100.0 * (n - pets_with_files) / n) if n else 0.0,
        "parse_errors": int(parse_errors),
        "images_parsed": int(images_total),
        "images_with_labels": int(images_with_labels),
        "images_with_colors": int(images_with_colors),
        "images_with_crops": int(images_with_crops),
        "files_per_pet": describe_numeric(file_arr),
        "labels_per_image": describe_numeric(labels_n_list),
        "label_score_mean_per_image": describe_numeric(label_score_list),
        "label_top_score_per_image": describe_numeric(label_top_list),
        "colors_per_image": describe_numeric(colors_n_list),
        "brightness": describe_numeric(brightness_list),
        "saturation": describe_numeric(saturation_list),
        "color_entropy_bits": describe_numeric(entropy_list),
        "crops_per_image": describe_numeric(crops_n_list),
        "crop_confidence": describe_numeric(crop_conf_list),
        "crop_importance_fraction": describe_numeric(crop_imp_list),
        "unique_labels": int(len(label_image_counts)),
        "top_labels_by_image_count": [
            {"label": lbl, "images": int(cnt)} for lbl, cnt in label_image_counts.most_common(30)
        ],
    }
    if photo_amt is not None:
        photo_arr = np.asarray(photo_amt_values, dtype=float)
        valid = np.isfinite(photo_arr)
        diff = file_arr[valid] - photo_arr[valid]
        stats["photo_amt_vs_metadata_files"] = {
            "photo_amt_sum": int(photo_arr[valid].sum()),
            "metadata_files_for_train_pets": int(file_arr[valid].sum()),
            "pets_equal": int((diff == 0).sum()),
            "pets_different": int((diff != 0).sum()),
            "mean_abs_diff": float(np.abs(diff).mean()) if diff.size else None,
            "max_abs_diff": float(np.abs(diff).max()) if diff.size else None,
        }
        stats["pets_missing_metadata_and_photo_amt_zero"] = int(
            ((file_arr == 0) & (photo_arr == 0)).sum()
        )
    if verbose:
        print(
            f"[metadata] files={total_files} pets_with_files={pets_with_files}/{n} "
            f"images={images_total} labels={images_with_labels} colors={images_with_colors} "
            f"crops={images_with_crops} parse_errors={parse_errors}"
        )
    return frame, label_scores, stats


# ---------------------------------------------------------------------------
# rescuer non-target (LOO) aggregates
# ---------------------------------------------------------------------------


def build_rescuer_table(X22: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """Leave-one-out rescuer aggregates from canonical feature columns only.

    No label information is used. Aggregates are computed over the full
    passed table (transductive); each row excludes itself from its rescuer's
    statistics. Groups with a single listing get NaN for all LOO stats.
    """
    X = X22.reset_index(drop=True)
    groups_arr = np.asarray([str(g) for g in groups], dtype=object)
    n = len(groups_arr)
    if len(X) != n:
        raise ValueError(f"X22 rows ({len(X)}) != groups length ({n})")
    n_list = pd.Series(groups_arr).map(pd.Series(groups_arr).value_counts()).to_numpy(dtype=float)
    n_other = n_list - 1.0

    out: dict[str, np.ndarray] = {
        "resc_n_listings": n_list,
        "resc_n_other": n_other,
    }

    gser = pd.Series(groups_arr, name="g")

    for col in RESCUER_LOO_COLUMNS:
        if col not in X.columns:
            raise KeyError(f"Canonical feature column {col!r} missing from X22")
        x = X[col].to_numpy(dtype=float)
        frame = pd.DataFrame({"g": groups_arr, "x": x, "xx": x * x})
        group_sums = frame.groupby("g", sort=False)[["x", "xx"]].transform("sum")
        s = group_sums["x"].to_numpy(dtype=float)
        s2 = group_sums["xx"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_loo = np.where(n_list > 1, (s - x) / (n_list - 1.0), NAN)
            numer = (s2 - x * x) - (n_list - 1.0) * (mean_loo * mean_loo)
            var_loo = np.where(n_list > 2, numer / (n_list - 2.0), NAN)
        var_loo = np.where(np.isfinite(var_loo), np.maximum(var_loo, 0.0), NAN)
        with np.errstate(invalid="ignore"):
            std_loo = np.sqrt(var_loo)
        out[f"resc_{col}_mean_loo"] = mean_loo
        out[f"resc_{col}_std_loo"] = std_loo

    def _frac_loo(indicator: np.ndarray) -> np.ndarray:
        ind = indicator.astype(float)
        frame = pd.DataFrame({"g": groups_arr, "x": ind})
        s = frame.groupby("g", sort=False)["x"].transform("sum").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n_list > 1, (s - ind) / (n_list - 1.0), NAN)

    dog = (X["type"].to_numpy(dtype=float) == 1.0).astype(float)
    out["resc_dog_frac_loo"] = _frac_loo(dog)
    has_name = X["has_name"].to_numpy(dtype=float) if "has_name" in X.columns else np.zeros(n)
    out["resc_has_name_frac_loo"] = _frac_loo(has_name)

    state = X["state_code"].to_numpy(dtype=float) if "state_code" in X.columns else np.zeros(n)
    frame = pd.DataFrame({"g": groups_arr, "st": state})
    same_counts = frame.groupby(["g", "st"], sort=False)["st"].transform("count").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        same_frac = np.where(n_list > 1, (same_counts - 1.0) / (n_list - 1.0), NAN)
    out["resc_same_state_frac_loo"] = same_frac

    table = pd.DataFrame({name: np.asarray(out[name], dtype=float) for name in RESCUER_FEATURE_NAMES})
    return table


# ---------------------------------------------------------------------------
# text TF-IDF + SVD (fit on the training fold only)
# ---------------------------------------------------------------------------


class FoldTextSVD:
    """TF-IDF word 1-2 grams + TruncatedSVD fitted on training-fold texts."""

    def __init__(
        self,
        n_components: int = 32,
        max_features: int = 20000,
        min_df: int = 5,
        ngram_range: tuple[int, int] = (1, 2),
        seed: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.ngram_range = (int(ngram_range[0]), int(ngram_range[1]))
        self.seed = int(seed)
        self.vectorizer_ = None
        self.svd_ = None
        self.vocab_size_ = 0
        self.effective_components_ = 0

    def feature_names(self) -> list[str]:
        return [f"text_svd_{i:02d}" for i in range(self.n_components)]

    def fit_transform(
        self, train_texts: Sequence[str], valid_texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        x_train = vectorizer.fit_transform(train_texts)
        x_valid = vectorizer.transform(valid_texts)
        vocab_size = len(vectorizer.vocabulary_)
        if vocab_size < 2:
            # Degenerate corpus: return zeros with the requested width.
            self.vectorizer_ = vectorizer
            self.svd_ = None
            self.vocab_size_ = int(vocab_size)
            self.effective_components_ = 0
            return (
                np.zeros((x_train.shape[0], self.n_components), dtype=np.float32),
                np.zeros((x_valid.shape[0], self.n_components), dtype=np.float32),
            )
        n_comp = int(min(self.n_components, x_train.shape[1] - 1))
        svd = TruncatedSVD(
            n_components=n_comp,
            algorithm="randomized",
            n_iter=7,
            random_state=self.seed,
        )
        z_train = np.asarray(svd.fit_transform(x_train), dtype=np.float32)
        z_valid = np.asarray(svd.transform(x_valid), dtype=np.float32)
        self.vectorizer_ = vectorizer
        self.svd_ = svd
        self.vocab_size_ = int(vocab_size)
        self.effective_components_ = int(n_comp)
        if n_comp < self.n_components:
            pad_train = np.zeros((z_train.shape[0], self.n_components - n_comp), dtype=np.float32)
            pad_valid = np.zeros((z_valid.shape[0], self.n_components - n_comp), dtype=np.float32)
            z_train = np.hstack([z_train, pad_train])
            z_valid = np.hstack([z_valid, pad_valid])
        return z_train, z_valid

    def deployment_size_estimate(self) -> dict[str, Any] | None:
        """Rough payload sizes for computing this transform in the browser."""
        if self.vectorizer_ is None or self.vocab_size_ == 0:
            return None
        vocab = self.vectorizer_.vocabulary_
        vocab_bytes = int(sum(len(token.encode("utf-8")) for token in vocab.keys()))
        vocab_bytes_with_sep = vocab_bytes + len(vocab)  # newline separators
        v = self.vocab_size_
        d = self.effective_components_
        idf = self.vectorizer_.idf_.astype(np.float32)
        comps = (
            self.svd_.components_.astype(np.float32)
            if self.svd_ is not None
            else np.zeros((0, v), dtype=np.float32)
        )
        return {
            "vocab_size": int(v),
            "n_components": int(self.n_components),
            "effective_components": int(d),
            "idf_float32_bytes": int(idf.size * 4),
            "components_float32_bytes": int(comps.size * 4),
            "vocab_strings_utf8_bytes": int(vocab_bytes_with_sep),
            "approx_base64_payload_bytes": int(
                math.ceil(idf.size * 4 / 3) * 4
                + math.ceil(comps.size * 4 / 3) * 4
                + vocab_bytes_with_sep
            ),
            "approx_json_decimal_bytes": int((idf.size + comps.size) * 10 + vocab_bytes_with_sep),
        }


# ---------------------------------------------------------------------------
# metadata label multi-hot helpers
# ---------------------------------------------------------------------------


def select_top_labels(
    label_scores: Sequence[Mapping[str, float]],
    train_indices: Sequence[int],
    k: int = META_TOP_LABELS_K,
    min_count: int = 5,
) -> tuple[list[str], list[int]]:
    """Pick the top-k labels by pet presence count within ``train_indices``."""
    counts: Counter[str] = Counter()
    for idx in train_indices:
        scores = label_scores[int(idx)]
        if scores:
            counts.update(scores.keys())
    ranked = sorted(
        ((label, cnt) for label, cnt in counts.items() if cnt >= int(min_count)),
        key=lambda item: (-item[1], item[0]),
    )
    selected = ranked[: int(k)]
    return [label for label, _ in selected], [int(cnt) for _, cnt in selected]


def build_label_matrix(
    label_scores: Sequence[Mapping[str, float]],
    top_labels: Sequence[str],
) -> np.ndarray:
    """Dense (n, k) matrix of max label scores (0.0 when absent)."""
    n = len(label_scores)
    k = len(top_labels)
    out = np.zeros((n, k), dtype=np.float32)
    if k == 0:
        return out
    column = {label: j for j, label in enumerate(top_labels)}
    for i, scores in enumerate(label_scores):
        if not scores:
            continue
        row = out[i]
        for label, value in scores.items():
            j = column.get(label)
            if j is not None:
                row[j] = value
    return out


# ---------------------------------------------------------------------------
# image file coverage (names only; no image content is read)
# ---------------------------------------------------------------------------


def scan_image_files(pet_ids: Sequence[str], images_dir: str | Path) -> dict[str, Any]:
    """Count image files per PetID from directory listing (audit only)."""
    root = Path(images_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {root}")
    counts: Counter[str] = Counter()
    total = 0
    for entry in os.scandir(root):
        if not entry.is_file():
            continue
        name = entry.name
        lower = name.lower()
        if not (lower.endswith(".jpg") or lower.endswith(".jpeg") or lower.endswith(".png")):
            continue
        total += 1
        stem = name.rsplit(".", 1)[0]
        pet_id = stem.rsplit("-", 1)[0]
        counts[pet_id] += 1
    pet_id_set = {str(p) for p in pet_ids}
    return {
        "images_dir": str(root),
        "files_total": int(total),
        "unique_pet_ids_in_filenames": int(len(counts)),
        "files_not_matching_train_pet_ids": int(
            sum(c for pid, c in counts.items() if pid not in pet_id_set)
        ),
        "counts": counts,
    }
