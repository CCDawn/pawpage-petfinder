#!/usr/bin/env python3
"""Lightweight audit of the real PetFinder.my Adoption Prediction data.

Covers: Description / Name lengths and missingness, numeric column basics,
RescuerID group sizes, sentiment JSON coverage & structure, metadata JSON
coverage / labels / colours / crop hints, metadata files vs PhotoAmt, image
file coverage, and label CSV files. Writes ``audit.json`` and prints a short
summary. Reads no credentials and makes no network requests.

Usage:
  python work/ml/exp/audit.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
      --out /srv/contest/arena/petfinder-ai-fur-good/work/artifacts/exp1/audit.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_mod  # noqa: E402
import features as feat  # noqa: E402
from exp import extra_features as ef  # noqa: E402


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    out = {"describe": ef.describe_numeric(values)}
    out["zeros"] = int((finite == 0).sum())
    out["zero_pct"] = float(100.0 * out["zeros"] / finite.size) if finite.size else 0.0
    out["negative"] = int((finite < 0).sum())
    out["nunique"] = int(pd.Series(finite).nunique())
    return out


def run_audit(data_dir: str, out_path: str | Path, verbose: bool = True) -> dict[str, Any]:
    train_path = data_mod.find_train_csv(data_dir)
    dataset_root = train_path.parent.parent
    metadata_dir = dataset_root / "train_metadata"
    sentiment_dir = dataset_root / "train_sentiment"
    images_dir = dataset_root / "train_images"

    X, y, groups, meta = data_mod.load_adoption_train(data_dir, verbose=False)
    n = int(len(meta))
    pet_ids = meta["PetID"].astype(str).tolist()
    if verbose:
        print(f"[audit] train={train_path} rows={n} features={X.shape[1]}")

    audit: dict[str, Any] = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(Path(data_dir)),
        "train_file": str(train_path),
        "dataset_root": str(dataset_root),
        "rows": n,
        "groups": int(len(set(groups.tolist()))),
        "columns": list(meta.columns[: len(meta.columns)]),
    }

    # ---- raw table basics -------------------------------------------------
    raw_columns = ["PetID", "AdoptionSpeed"] + list(feat.RAW_COLUMN_NAMES) + ["RescuerID"]
    missing_nan = {col: int(meta[col].isna().sum()) for col in raw_columns if col in meta.columns}
    count_classes = np.bincount(np.asarray(y, dtype=int), minlength=5)
    audit["dataset"] = {
        "pet_id_unique": int(meta["PetID"].nunique()),
        "pet_id_duplicates": int(n - meta["PetID"].nunique()),
        "class_distribution_counts": [int(c) for c in count_classes],
        "class_distribution_pct": [float(100.0 * c / n) for c in count_classes],
        "missing_nan_counts": missing_nan,
    }

    # ---- Name / Description ----------------------------------------------
    name_text = meta["Name"].fillna("").astype(str).str.strip()
    name_len = name_text.str.len().to_numpy(dtype=float)
    desc_text = meta["Description"].fillna("").astype(str).str.strip()
    desc_len = desc_text.str.len().to_numpy(dtype=float)
    desc_words = desc_text.map(lambda s: len(s.split()) if s else 0).to_numpy(dtype=float)
    non_empty_desc = desc_text[desc_text != ""]
    dup_counts = non_empty_desc.value_counts()
    dup_rows = int(dup_counts[dup_counts > 1].sum()) if len(dup_counts) else 0
    non_ascii = desc_text.map(lambda s: any(ord(ch) > 127 for ch in s)).to_numpy()
    audit["text"] = {
        "name_missing_nan": int(meta["Name"].isna().sum()),
        "name_blank_or_empty": int(((~meta["Name"].isna()) & (name_text == "")).sum()),
        "name_has_name_rows": int(X["has_name"].sum()),
        "name_has_name_pct": float(100.0 * float(X["has_name"].mean())),
        "name_length_describe": ef.describe_numeric(name_len),
        "description_missing_nan": int(meta["Description"].isna().sum()),
        "description_blank_or_empty": int((desc_text == "").sum()),
        "description_length_describe": ef.describe_numeric(desc_len),
        "description_word_count_describe": ef.describe_numeric(desc_words),
        "description_non_ascii_pct": float(100.0 * non_ascii.mean()),
        "description_nonempty_rows": int((desc_text != "").sum()),
        "description_duplicate_rows_pct": float(100.0 * dup_rows / n) if n else 0.0,
        "description_unique_nonempty_count": int(len(dup_counts)),
    }

    # ---- numeric columns ---------------------------------------------------
    numeric_cols = [
        "Age",
        "Gender",
        "Breed1",
        "Breed2",
        "Color1",
        "Color2",
        "Color3",
        "MaturitySize",
        "FurLength",
        "Vaccinated",
        "Dewormed",
        "Sterilized",
        "Health",
        "Quantity",
        "Fee",
        "State",
        "VideoAmt",
        "PhotoAmt",
    ]
    audit["numeric_columns"] = {
        col: _numeric_summary(meta[col]) for col in numeric_cols if col in meta.columns
    }
    audit["numeric_highlights"] = {
        "age_zero_rows": int((meta["Age"] == 0).sum()),
        "age_zero_pct": float(100.0 * (meta["Age"] == 0).mean()),
        "age_gt_360_rows": int((meta["Age"] > 360).sum()),
        "photo_amt_zero_rows": int((meta["PhotoAmt"] == 0).sum()),
        "photo_amt_zero_pct": float(100.0 * (meta["PhotoAmt"] == 0).mean()),
        "photo_amt_sum": int(meta["PhotoAmt"].sum()),
        "video_amt_positive_rows": int((meta["VideoAmt"] > 0).sum()),
        "video_amt_positive_pct": float(100.0 * (meta["VideoAmt"] > 0).mean()),
        "fee_zero_rows": int((meta["Fee"] == 0).sum()),
        "fee_zero_pct": float(100.0 * (meta["Fee"] == 0).mean()),
        "quantity_gt1_pct": float(100.0 * (meta["Quantity"] > 1).mean()),
        "breed2_zero_rows": int((meta["Breed2"] == 0).sum()),
        "color2_zero_rows": int((meta["Color2"] == 0).sum()),
        "color3_zero_rows": int((meta["Color3"] == 0).sum()),
        "state_nunique": int(meta["State"].nunique()),
        "breed1_nunique": int(meta["Breed1"].nunique()),
    }

    # ---- RescuerID distribution -------------------------------------------
    group_series = pd.Series(groups)
    vc = group_series.value_counts()
    per_row = group_series.map(vc).to_numpy(dtype=float)
    buckets = Counter()
    for count in vc.tolist():
        if count == 1:
            buckets["1"] += 1
        elif count <= 4:
            buckets["2-4"] += 1
        elif count <= 9:
            buckets["5-9"] += 1
        elif count <= 19:
            buckets["10-19"] += 1
        else:
            buckets["20+"] += 1
    audit["rescuers"] = {
        "n_rescuers": int(len(vc)),
        "listings_per_rescuer_describe": ef.describe_numeric(vc.to_numpy(dtype=float)),
        "rescuer_buckets": dict(buckets),
        "rows_in_multi_listing_rescuers_pct": float(100.0 * (per_row >= 2).mean()),
        "rows_in_rescuers_with_10plus_pct": float(100.0 * (per_row >= 10).mean()),
    }

    # ---- sentiment coverage ------------------------------------------------
    sent_df, sent_stats = ef.build_sentiment_table(pet_ids, sentiment_dir, verbose=verbose)
    missing_sent = sent_df["sent_has_file"].to_numpy() == 0
    empty_desc = desc_text.to_numpy() == ""
    sent_stats["missing_sentiment_and_empty_description"] = int((missing_sent & empty_desc).sum())
    sent_stats["missing_sentiment_and_nonempty_description"] = int(
        (missing_sent & ~empty_desc).sum()
    )
    sent_stats["with_sentiment_and_empty_description"] = int((~missing_sent & empty_desc).sum())
    sent_stats["description_length_mean_missing_sentiment"] = (
        float(desc_len[missing_sent].mean()) if missing_sent.any() else None
    )
    sent_stats["description_length_mean_with_sentiment"] = (
        float(desc_len[~missing_sent].mean()) if (~missing_sent).any() else None
    )
    audit["sentiment"] = sent_stats
    del sent_df

    # ---- metadata coverage -------------------------------------------------
    meta_num, label_scores, meta_stats = ef.build_metadata_table(
        pet_ids,
        metadata_dir,
        photo_amt=meta["PhotoAmt"].to_numpy(dtype=float),
        verbose=verbose,
    )
    missing_meta = meta_num["meta_n_files"].to_numpy() == 0
    meta_stats["missing_metadata_and_missing_sentiment"] = int((missing_meta & missing_sent).sum())
    meta_stats["missing_metadata_and_empty_description"] = int((missing_meta & empty_desc).sum())
    meta_stats["with_metadata_and_missing_sentiment"] = int((~missing_meta & missing_sent).sum())
    meta_stats["feature_describe"] = {
        name: ef.describe_numeric(meta_num[name].to_numpy(dtype=float))
        for name in (
            "meta_n_files",
            "meta_n_unique_labels",
            "meta_brightness_mean",
            "meta_saturation_mean",
            "meta_color_entropy_mean",
            "meta_crops_mean",
            "meta_label_top_score_mean",
        )
    }
    audit["metadata"] = meta_stats
    label_total = sum(len(d) for d in label_scores)
    audit["metadata"]["label_assignments_total"] = int(label_total)
    audit["metadata"]["label_assignments_per_pet_describe"] = ef.describe_numeric(
        [float(len(d)) for d in label_scores]
    )
    del meta_num, label_scores

    # ---- image file coverage ----------------------------------------------
    if images_dir.is_dir():
        img = ef.scan_image_files(pet_ids, images_dir)
        counts = img.pop("counts")
        per_pet = np.asarray([float(counts.get(pid, 0)) for pid in pet_ids], dtype=float)
        photo = meta["PhotoAmt"].to_numpy(dtype=float)
        diff = per_pet - photo
        img["photo_amt_vs_image_files"] = {
            "photo_amt_sum": int(photo.sum()),
            "image_files_for_train_pets": int(per_pet.sum()),
            "pets_equal": int((diff == 0).sum()),
            "pets_different": int((diff != 0).sum()),
            "mean_abs_diff": float(np.abs(diff).mean()),
            "max_abs_diff": float(np.abs(diff).max()),
            "pets_with_zero_images": int((per_pet == 0).sum()),
            "pets_with_zero_images_and_photo_amt_zero": int(((per_pet == 0) & (photo == 0)).sum()),
        }
        audit["images"] = img
    else:
        audit["images"] = {"missing_dir": str(images_dir)}

    # ---- label CSV files ---------------------------------------------------
    label_files: dict[str, Any] = {}
    for filename in ("breed_labels.csv", "color_labels.csv", "state_labels.csv"):
        path = dataset_root / filename
        if not path.exists():
            candidates = sorted(dataset_root.glob(f"*{filename.split('_')[0]}*abel*.csv"))
            path = candidates[0] if candidates else None
        if path is None:
            label_files[filename] = None
            continue
        try:
            frame = pd.read_csv(path)
            ids = set(pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna().astype(int).tolist())
            info: dict[str, Any] = {
                "path": str(path),
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "first_column": str(frame.columns[0]),
            }
            if filename.startswith("breed"):
                vals = pd.concat([meta["Breed1"], meta["Breed2"]])
                vals = vals[vals != 0]
                info["train_code_coverage_pct"] = float(100.0 * vals.isin(ids).mean())
            elif filename.startswith("color"):
                vals = pd.concat([meta["Color1"], meta["Color2"], meta["Color3"]])
                vals = vals[vals != 0]
                info["train_code_coverage_pct"] = float(100.0 * vals.isin(ids).mean())
            elif filename.startswith("state"):
                info["train_state_values_in_label_ids_pct"] = float(
                    100.0 * meta["State"].isin(ids).mean()
                )
            label_files[filename] = info
        except Exception as exc:  # pragma: no cover - audit resilience
            label_files[filename] = {"path": str(path), "error": str(exc)}
    audit["label_files"] = label_files

    out = _jsonable(audit)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(f"[audit] wrote {out_path}")
        print(
            f"[audit] desc_len p50={out['text']['description_length_describe'].get('p50')} "
            f"p95={out['text']['description_length_describe'].get('p95')} "
            f"missing_desc={out['text']['description_missing_nan']} "
            f"rescuers={out['rescuers']['n_rescuers']} "
            f"metadata_pets_missing={out['metadata']['pets_without_files']} "
            f"sentiment_pets_missing={out['sentiment']['pets_missing_file']}"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the PetFinder.my data directory.")
    parser.add_argument(
        "--data-dir",
        default="/srv/contest/arena/petfinder-ai-fur-good/data",
        help="Data directory (searched recursively for the adoption train.csv).",
    )
    parser.add_argument(
        "--out",
        default="work/artifacts/exp1/audit.json",
        help="Output audit JSON path.",
    )
    args = parser.parse_args(argv)
    run_audit(args.data_dir, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
