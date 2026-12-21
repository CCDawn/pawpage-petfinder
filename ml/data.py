"""Data loading for the PetFinder.my Adoption Prediction (2019) dataset.

Expected raw columns (Kaggle):
  PetID, AdoptionSpeed, Type, Name, Age, Breed1, Breed2, Gender, Color1,
  Color2, Color3, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized,
  Health, Quantity, Fee, State, RescuerID, VideoAmt, PhotoAmt, Description

The loader searches ``data_dir`` recursively for ``train.csv`` (or a
single-member ``train.csv.zip``), filters rows whose AdoptionSpeed is not in
0..4, converts every raw row into the canonical 22 features via
``features.raw_row_to_profile`` + ``features.build_features`` and returns
``(X, y, groups, meta)``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # running as a module (``ml.data``) or as scripts inside ml/
    from .features import FEATURE_NAMES, build_features, raw_row_to_profile
except ImportError:  # pragma: no cover - exercised when run as a script
    from features import FEATURE_NAMES, build_features, raw_row_to_profile

__all__ = ["find_train_csv", "load_adoption_train", "BASELINE_REQUIRED_COLUMNS"]

BASELINE_REQUIRED_COLUMNS = ("AdoptionSpeed", "RescuerID")

# Signature used for fallback CSVs that are not named train.csv (renamed copies).
_FALLBACK_COLUMN_SIGNATURE = {"AdoptionSpeed", "RescuerID", "Type", "Age"}


def _read_header_columns(path: Path) -> set[str] | None:
    """Return the stripped CSV header columns, or None if unreadable."""
    try:
        header = pd.read_csv(path, nrows=0)
    except Exception:
        return None
    return {str(c).strip() for c in header.columns}


def _missing_required(columns: set[str] | None) -> list[str]:
    if columns is None:
        return list(BASELINE_REQUIRED_COLUMNS)
    return [c for c in BASELINE_REQUIRED_COLUMNS if c not in columns]


def find_train_csv(data_dir: str | Path) -> Path:
    """Locate the PetFinder.my Adoption Prediction train.csv under ``data_dir``.

    Candidates named ``train.csv`` (or ``train.csv.zip``) are checked by
    header, shallowest first: the first one whose columns include both
    ``AdoptionSpeed`` and ``RescuerID`` is returned. This matters because a
    data root can also contain e.g. ``petfinder-pawpularity-score/train.csv``
    (columns Id, Pawpularity, ...), which must be skipped.

    Search order:
      1. ``data_dir`` itself if it is a train.csv / train.csv.zip file
      2. ``**/train.csv`` (case-insensitive; shallowest valid candidate first)
      3. ``**/train.csv.zip`` (single-member archive; header checked)
      4. only if no train.csv candidate exists: any ``*.csv`` whose header
         contains AdoptionSpeed, RescuerID, Type and Age

    Raises ValueError when train.csv candidates exist but none contains
    AdoptionSpeed and RescuerID (lists each candidate and its missing
    columns), or FileNotFoundError when nothing train-like is found.
    """
    root = Path(data_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {root}. Expected train.csv under "
            "this directory, e.g. <data_dir>/train.csv or "
            "<data_dir>/petfinder-adoption-prediction/train/train.csv."
        )
    if root.is_file():
        if root.name.lower() in ("train.csv", "train.csv.zip"):
            columns = _read_header_columns(root)
            missing = _missing_required(columns)
            if missing:
                raise ValueError(
                    f"{root} is not a usable PetFinder.my Adoption Prediction train.csv: "
                    f"missing required column(s) {missing} (need AdoptionSpeed and RescuerID; "
                    f"columns found: {sorted(columns)[:12] if columns else 'unreadable'})."
                )
            return root
        raise ValueError(
            f"--data-dir must be a directory (or a train.csv path), got file: {root}"
        )

    def _shallow_first(paths: list[Path]) -> list[Path]:
        return sorted(
            paths,
            key=lambda p: (len(p.relative_to(root).parts), str(p).lower()),
        )

    csv_matches = _shallow_first(
        [p for p in root.rglob("*") if p.is_file() and p.name.lower() == "train.csv"]
    )
    zip_matches = _shallow_first(
        [p for p in root.rglob("*") if p.is_file() and p.name.lower() == "train.csv.zip"]
    )
    candidates = csv_matches + zip_matches

    rejected: list[str] = []
    for candidate in candidates:
        columns = _read_header_columns(candidate)
        missing = _missing_required(columns)
        if not missing:
            return candidate
        rel = candidate.relative_to(root)
        if columns is None:
            rejected.append(f"{rel} (unreadable header)")
        else:
            rejected.append(f"{rel} (missing {', '.join(missing)})")

    if candidates:
        raise ValueError(
            f"Found train.csv file(s) under {root}, but none contain the required "
            f"AdoptionSpeed and RescuerID columns: {'; '.join(rejected)}. "
            "Pass a directory that contains petfinder-adoption-prediction/train/train.csv."
        )

    fallback_csvs = _shallow_first(
        [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"]
    )
    for candidate in fallback_csvs:
        columns = _read_header_columns(candidate)
        if columns is not None and _FALLBACK_COLUMN_SIGNATURE.issubset(columns):
            return candidate

    csv_preview = [str(p) for p in fallback_csvs[:5]]
    raise FileNotFoundError(
        f"Could not find train.csv under {root}. Looked recursively for "
        "'train.csv', 'train.csv.zip' and any CSV with Kaggle train columns "
        f"(AdoptionSpeed, RescuerID, Type, Age). CSVs seen: {csv_preview or 'none'}. "
        "If the Kaggle archive is still zipped as petfinder-adoption-prediction.zip, "
        "extract train.csv into the data directory first."
    )


def _clean_group_ids(series: pd.Series) -> np.ndarray:
    """RescuerID -> string array (stable across int/str/float dtypes)."""
    out: list[str] = []
    for value in series.tolist():
        if value is None:
            out.append("__missing__")
            continue
        if isinstance(value, str):
            text = value.strip()
            out.append(text if text else "__missing__")
            continue
        try:
            if pd.isna(value):
                out.append("__missing__")
                continue
        except (TypeError, ValueError):
            pass
        if isinstance(value, (bool, np.bool_)):
            out.append(str(bool(value)))
        elif isinstance(value, (int, np.integer)):
            out.append(str(int(value)))
        elif isinstance(value, (float, np.floating)):
            number = float(value)
            if math.isfinite(number) and number.is_integer():
                out.append(str(int(number)))
            else:
                out.append(str(number))
        else:
            text = str(value).strip()
            out.append(text if text else "__missing__")
    return np.asarray(out, dtype=object)


def _read_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except ValueError as exc:
        # e.g. a multi-member zip archive passed through find_train_csv.
        raise ValueError(
            f"Could not read {path} as a single CSV table: {exc}. "
            "If it is a zip archive, extract train.csv first."
        ) from exc


def load_adoption_train(
    data_dir: str | Path,
    limit: int | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load train.csv and build the canonical feature matrix.

    Parameters
    ----------
    data_dir:
        Directory searched recursively for train.csv (or a train.csv path).
    limit:
        Optional row cap. When set and smaller than the filtered table, a
        class-stratified deterministic subsample (random_state=0) is taken,
        so smoke runs keep all five classes represented.
    verbose:
        Print the resolved path, row counts and class distribution.

    Returns
    -------
    X : DataFrame with exactly the 22 ``FEATURE_NAMES`` columns (float64).
    y : int ndarray of AdoptionSpeed in 0..4.
    groups : object ndarray of RescuerID strings (for StratifiedGroupKFold).
    meta : DataFrame aligned row-for-row with X/Y (raw columns kept for
           slice metrics, e.g. Type, State, PhotoAmt, has_name helpers).
    """
    path = find_train_csv(data_dir)
    df = _read_table(path)

    missing_required = [c for c in BASELINE_REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError(
            f"{path} is missing required column(s) {missing_required}. "
            f"Columns found: {list(df.columns)[:30]}"
        )

    y_series = pd.to_numeric(df["AdoptionSpeed"], errors="coerce")
    valid_mask = y_series.isin([0, 1, 2, 3, 4])
    dropped = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)
    y_series = y_series.loc[valid_mask].astype(int).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(
            f"No rows with AdoptionSpeed in 0..4 after filtering {path} "
            f"({dropped} rows dropped)."
        )

    y = y_series.to_numpy(dtype=int)

    if limit is not None:
        limit = int(limit)
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit}")
        if limit < len(df):
            from sklearn.model_selection import train_test_split

            indices = np.arange(len(df))
            try:
                picked, _ = train_test_split(
                    indices,
                    train_size=limit,
                    random_state=0,
                    stratify=y,
                )
            except ValueError:
                picked = indices[:limit]
            picked = np.sort(picked)
            df = df.iloc[picked].reset_index(drop=True)
            y = y[picked]

    feature_cols = [c for c in FEATURE_NAMES]
    profiles = [
        raw_row_to_profile(record) for record in df.to_dict(orient="records")
    ]
    feature_rows = [build_features(profile) for profile in profiles]
    X = pd.DataFrame(feature_rows, columns=feature_cols).astype("float64")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_cols = [
            feature_cols[i]
            for i in range(len(feature_cols))
            if not np.isfinite(values[:, i]).all()
        ]
        raise ValueError(f"Non-finite feature values produced for columns: {bad_cols}")

    groups = _clean_group_ids(df["RescuerID"])
    meta = df.copy()
    # Derived helper columns that are handy for slice_metrics (keep raw too).
    meta["y"] = y
    meta["has_name"] = X["has_name"].to_numpy()
    meta["age_is_unknown"] = X["age_is_unknown"].to_numpy()
    meta["age_bucket"] = pd.cut(
        X["age_months"].to_numpy(),
        bins=[-0.001, 0.0, 6.0, 24.0, 360.0],
        labels=["unknown", "0-6", "7-24", "25+"],
        include_lowest=True,
    ).astype(str)
    meta["photo_bucket"] = pd.cut(
        X["photo_amt"].to_numpy(),
        bins=[-0.001, 0.0, 1.0, 3.0, 6.0, 1e9],
        labels=["0", "1", "2-3", "4-6", "7+"],
        include_lowest=True,
    ).astype(str)

    class_counts = np.bincount(y, minlength=5)
    if verbose:
        print(f"[data] train csv: {path}")
        print(
            f"[data] rows kept: {len(df)} (dropped {dropped} with invalid "
            f"AdoptionSpeed); groups (RescuerID): {len(set(groups.tolist()))}"
        )
        total = float(len(y))
        dist = ", ".join(
            f"{k}: {int(c)} ({100.0 * c / total:.2f}%)" for k, c in enumerate(class_counts)
        )
        print(f"[data] class distribution: {dist}")

    return X, y, groups, meta
