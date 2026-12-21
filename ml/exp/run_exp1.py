#!/usr/bin/env python3
"""Exp1: grouped 5-fold feature ablation for PawPage (real PetFinder.my data).

Variants (same folds/params as artifacts/full base22 run):
  A    base22 (22 canonical features)
  B32  A + Description TF-IDF(word 1-2 gram, min_df=5, sublinear_tf,
       max_features=20000) -> TruncatedSVD 32, fitted on the training fold only
  B64  same with SVD 64
  C    A + sentiment JSON aggregates (train_sentiment/<PetID>.json)
  D    A + metadata JSON aggregates (train_metadata/<PetID>-<idx>.json:
       label stats, fold-local top-40 label multi-hot scores, dominant
       colour stats, crop hints)
  E    A + rescuer leave-one-out non-target aggregates (canonical feature
       columns only; no label statistics)
  F32  B32 + C + D + E combined
  F64  B64 + C + D + E combined
  G    A with 4 cumulative binary models (y > 0..3) -> derived 5-class probs
       (vs the 5-class softmax multiclass model)

Each variant writes ``<out-dir>/variants/<key>.json`` and
``<out-dir>/oof/<key>.npy``; ``ablation.json`` merges all available variant
results and computes incremental deltas vs A. Runs are resumable: pass
``--variants A,C,D,E`` then ``--variants B32,B64`` etc., or
``--assemble-only`` to rebuild ablation.json from saved variant files.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_mod  # noqa: E402
import evaluate as ev  # noqa: E402
import features as feat  # noqa: E402
import train as train_mod  # noqa: E402
from exp import extra_features as ef  # noqa: E402

DEFAULT_DATA_DIR = "/srv/contest/arena/petfinder-ai-fur-good/data"
DEFAULT_OUT_DIR = "work/artifacts/exp1"

# short CLI id -> metadata
VARIANTS: dict[str, dict[str, Any]] = {
    "A": {
        "key": "A_base22",
        "label": "A. base22 (canonical 22 features)",
        "groups": ("base",),
    },
    "B32": {
        "key": "B32_text_svd32",
        "label": "B32. + Description TF-IDF(1-2 gram, min_df>=5, sublinear) SVD 32",
        "groups": ("base", "text32"),
    },
    "B64": {
        "key": "B64_text_svd64",
        "label": "B64. + Description TF-IDF(1-2 gram, min_df>=5, sublinear) SVD 64",
        "groups": ("base", "text64"),
    },
    "C": {
        "key": "C_sentiment",
        "label": "C. + sentiment JSON aggregates",
        "groups": ("base", "sentiment"),
    },
    "D": {
        "key": "D_metadata",
        "label": "D. + metadata JSON aggregates (labels + colours + crop hints)",
        "groups": ("base", "metadata"),
    },
    "E": {
        "key": "E_rescuer",
        "label": "E. + rescuer leave-one-out non-target aggregates",
        "groups": ("base", "rescuer"),
    },
    "H": {
        "key": "H_cde_no_text",
        "label": "H. C + D + E without text (F minus TF-IDF/SVD)",
        "groups": ("base", "sentiment", "metadata", "rescuer"),
    },
    "F32": {
        "key": "F32_all_svd32",
        "label": "F32. B32 + C + D + E combined",
        "groups": ("base", "text32", "sentiment", "metadata", "rescuer"),
    },
    "F64": {
        "key": "F64_all_svd64",
        "label": "F64. B64 + C + D + E combined",
        "groups": ("base", "text64", "sentiment", "metadata", "rescuer"),
    },
    "G": {
        "key": "G_cum_binary",
        "label": "G. base22 with 4 cumulative binary models (y > 0..3)",
        "groups": ("base",),
        "mode": "cum_binary",
    },
}
VARIANT_ORDER = ["A", "B32", "B64", "C", "D", "E", "H", "F32", "F64", "G"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp1 grouped 5-fold feature ablation.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--variants",
        default=",".join(VARIANT_ORDER),
        help="Comma-separated variant ids to run (A,B32,B64,C,D,E,H,F32,F64,G).",
    )
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=1500)
    parser.add_argument("--early-stop", type=int, default=100)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--text-max-features", type=int, default=20000)
    parser.add_argument("--text-min-df", type=int, default=5)
    parser.add_argument("--top-labels-k", type=int, default=ef.META_TOP_LABELS_K)
    parser.add_argument("--min-label-count", type=int, default=5)
    parser.add_argument("--bootstrap-n", type=int, default=200)
    parser.add_argument(
        "--sentiment-dir",
        default=None,
        help="Override train_sentiment dir (default: derived from train.csv location).",
    )
    parser.add_argument(
        "--metadata-dir",
        default=None,
        help="Override train_metadata dir (default: derived from train.csv location).",
    )
    return parser


# ---------------------------------------------------------------------------
# caching helpers for fold-invariant extras
# ---------------------------------------------------------------------------


def _read_csv_cache(path: Path, n_rows: int, columns: Sequence[str]) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    if len(frame) != n_rows or list(frame.columns) != list(columns):
        return None
    return frame.astype(np.float64)


def _write_csv_cache(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def load_extras(
    out_dir: Path,
    groups_needed: set[str],
    X22: pd.DataFrame,
    groups: np.ndarray,
    meta: pd.DataFrame,
    pet_ids: list[str],
    sentiment_dir: Path,
    metadata_dir: Path,
    verbose: bool = True,
) -> dict[str, Any]:
    """Load or build fold-invariant extra feature tables (cached on disk)."""
    n = len(X22)
    cache_dir = out_dir / "cache"
    extras: dict[str, Any] = {}

    if "sentiment" in groups_needed:
        path = cache_dir / "sentiment.csv"
        cached = _read_csv_cache(path, n, ef.SENT_FEATURE_NAMES)
        if cached is None:
            t0 = time.time()
            frame, stats = ef.build_sentiment_table(pet_ids, sentiment_dir, verbose=verbose)
            _write_csv_cache(path, frame.reset_index(drop=True))
            if verbose:
                print(f"[exp1] built sentiment table in {time.time() - t0:.1f}s")
            cached = frame.reset_index(drop=True).astype(np.float64)
        else:
            if verbose:
                print(f"[exp1] loaded cached sentiment table ({path})")
        extras["sentiment"] = cached

    if "metadata" in groups_needed:
        num_path = cache_dir / "metadata_numeric.csv"
        labels_path = cache_dir / "metadata_labels.json"
        cached_num = _read_csv_cache(num_path, n, ef.META_NUMERIC_FEATURE_NAMES)
        label_scores: list[dict[str, float]] | None = None
        if labels_path.exists():
            try:
                loaded = json.loads(labels_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and len(loaded) == n:
                    label_scores = [{str(k): float(v) for k, v in item.items()} for item in loaded]
            except Exception:
                label_scores = None
        if cached_num is None or label_scores is None:
            t0 = time.time()
            frame, label_scores, stats = ef.build_metadata_table(
                pet_ids,
                metadata_dir,
                photo_amt=meta["PhotoAmt"].to_numpy(dtype=float),
                verbose=verbose,
            )
            _write_csv_cache(num_path, frame.reset_index(drop=True))
            cache_dir.mkdir(parents=True, exist_ok=True)
            labels_path.write_text(
                json.dumps(label_scores, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            if verbose:
                print(f"[exp1] built metadata table in {time.time() - t0:.1f}s")
            cached_num = frame.reset_index(drop=True).astype(np.float64)
        else:
            if verbose:
                print(f"[exp1] loaded cached metadata table ({num_path})")
        extras["metadata_numeric"] = cached_num
        extras["label_scores"] = label_scores

    if "rescuer" in groups_needed:
        path = cache_dir / "rescuer.csv"
        cached = _read_csv_cache(path, n, ef.RESCUER_FEATURE_NAMES)
        if cached is None:
            t0 = time.time()
            table = ef.build_rescuer_table(X22, groups)
            _write_csv_cache(path, table)
            if verbose:
                print(f"[exp1] built rescuer table in {time.time() - t0:.1f}s")
            cached = table.astype(np.float64)
        else:
            if verbose:
                print(f"[exp1] loaded cached rescuer table ({path})")
        extras["rescuer"] = cached

    return extras


# ---------------------------------------------------------------------------
# fold matrix assembly
# ---------------------------------------------------------------------------


def build_fold_matrices(
    variant_id: str,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Assemble (X_train, X_valid, feature_names, info) for one fold.

    Fold-dependent transforms (TF-IDF+SVD, metadata top-label vocabulary) are
    fitted on the training fold only.
    """
    groups = VARIANTS[variant_id]["groups"]
    X22 = ctx["X22"]
    seed = ctx["seed"]
    names = list(feat.FEATURE_NAMES)
    parts_train = [X22[train_idx]]
    parts_valid = [X22[valid_idx]]
    info: dict[str, Any] = {}

    if "text32" in groups or "text64" in groups:
        dims = 32 if "text32" in groups else 64
        texts = ctx["texts"]
        train_texts = [texts[i] for i in train_idx]
        valid_texts = [texts[i] for i in valid_idx]
        t0 = time.time()
        transformer = ef.FoldTextSVD(
            n_components=dims,
            max_features=ctx["text_max_features"],
            min_df=ctx["text_min_df"],
            seed=seed,
        )
        z_train, z_valid = transformer.fit_transform(train_texts, valid_texts)
        parts_train.append(np.asarray(z_train, dtype=np.float64))
        parts_valid.append(np.asarray(z_valid, dtype=np.float64))
        names.extend(transformer.feature_names())
        info["text"] = {
            "n_components": dims,
            "vocab_size": int(transformer.vocab_size_),
            "fit_seconds": round(time.time() - t0, 2),
            "deployment_size": transformer.deployment_size_estimate(),
        }

    if "sentiment" in groups:
        sent = ctx["extras"]["sentiment"].to_numpy(dtype=np.float64)
        parts_train.append(sent[train_idx])
        parts_valid.append(sent[valid_idx])
        names.extend(ef.SENT_FEATURE_NAMES)

    if "metadata" in groups:
        meta_num = ctx["extras"]["metadata_numeric"].to_numpy(dtype=np.float64)
        parts_train.append(meta_num[train_idx])
        parts_valid.append(meta_num[valid_idx])
        names.extend(ef.META_NUMERIC_FEATURE_NAMES)
        top_labels, presence_counts = ef.select_top_labels(
            ctx["extras"]["label_scores"],
            train_idx,
            k=ctx["top_labels_k"],
            min_count=ctx["min_label_count"],
        )
        label_matrix = ef.build_label_matrix(ctx["extras"]["label_scores"], top_labels)
        parts_train.append(label_matrix[train_idx].astype(np.float64))
        parts_valid.append(label_matrix[valid_idx].astype(np.float64))
        names.extend(
            [f"{ef.META_LABEL_FEATURE_PREFIX}{i:02d}" for i in range(len(top_labels))]
        )
        info["metadata_labels"] = {
            "top_labels": top_labels,
            "train_presence_counts": presence_counts,
        }

    if "rescuer" in groups:
        resc = ctx["extras"]["rescuer"].to_numpy(dtype=np.float64)
        parts_train.append(resc[train_idx])
        parts_valid.append(resc[valid_idx])
        names.extend(ef.RESCUER_FEATURE_NAMES)

    X_train = np.hstack(parts_train) if len(parts_train) > 1 else parts_train[0]
    X_valid = np.hstack(parts_valid) if len(parts_valid) > 1 else parts_valid[0]
    return X_train, X_valid, names, info


# ---------------------------------------------------------------------------
# LightGBM runners
# ---------------------------------------------------------------------------


def _best_iteration(booster: Any, rounds: int) -> int:
    raw = getattr(booster, "best_iteration", 0)
    best = int(raw) if raw and int(raw) > 0 else int(rounds)
    return max(1, min(best, int(rounds)))


def _extract_logloss(booster: Any, default: float | None = None) -> float | None:
    try:
        scores = booster.best_score
        for valid_name in ("valid", "valid_0"):
            entry = scores.get(valid_name)
            if entry:
                for metric in ("multi_logloss", "binary_logloss"):
                    if metric in entry:
                        return float(entry[metric])
                for value in entry.values():
                    return float(value)
        for entry in scores.values():
            for value in entry.values():
                return float(value)
    except Exception:
        return default
    return default


def run_multiclass_cv(
    variant_id: str,
    variant_key: str,
    y: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    ctx: dict[str, Any],
    params: dict[str, Any],
    verbose: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    import lightgbm as lgb

    n = len(y)
    n_folds = len(splits)
    rounds = int(ctx["rounds"])
    es_rounds = int(ctx["early_stop"])
    oof = np.zeros((n, 5), dtype=np.float64)
    fold_ids = np.full(n, -1, dtype=int)
    fold_details: list[dict[str, Any]] = []
    fold_infos: list[dict[str, Any]] = []
    gain_sum: np.ndarray | None = None
    feature_names: list[str] = []
    t_variant = time.time()

    for fold, (train_idx, valid_idx) in enumerate(splits):
        t0 = time.time()
        X_train, X_valid, names, info = build_fold_matrices(variant_id, train_idx, valid_idx, ctx)
        if fold == 0:
            feature_names = names
            gain_sum = np.zeros(len(names), dtype=np.float64)
        elif names != feature_names:
            # Label / SVD column names are positionally stable across folds.
            if len(names) != len(feature_names):
                raise RuntimeError(f"Feature count changed between folds: {len(names)} vs {len(feature_names)}")
        dtrain = lgb.Dataset(X_train, label=y[train_idx], feature_name=names, free_raw_data=True)
        dvalid = lgb.Dataset(
            X_valid, label=y[valid_idx], reference=dtrain, feature_name=names, free_raw_data=True
        )
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=rounds,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        best_iter = _best_iteration(booster, rounds)
        proba = np.asarray(
            booster.predict(X_valid, num_iteration=best_iter), dtype=np.float64
        ).reshape(len(valid_idx), 5)
        oof[valid_idx] = proba
        fold_ids[valid_idx] = fold
        valid_logloss = float(log_loss(y[valid_idx], proba, labels=[0, 1, 2, 3, 4]))
        fold_qwk = ev.qwk(y[valid_idx], proba.argmax(axis=1))
        gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        if fold == 0:
            gain_sum = gain.copy()
        else:
            gain_sum = gain_sum + gain
        elapsed = time.time() - t0
        fold_details.append(
            {
                "fold": int(fold),
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "best_iteration": int(best_iter),
                "valid_logloss": valid_logloss,
                "valid_logloss_booster_best": _extract_logloss(booster),
                "fold_qwk": float(fold_qwk) if np.isfinite(fold_qwk) else None,
                "seconds": round(elapsed, 2),
            }
        )
        fold_infos.append(info)
        if verbose:
            print(
                f"[exp1] {variant_key} fold {fold + 1}/{n_folds}: "
                f"n_features={len(names)} best_iter={best_iter} "
                f"valid_logloss={valid_logloss:.4f} fold_qwk={fold_qwk:.4f} ({elapsed:.1f}s)"
            )

    if (fold_ids < 0).any():
        raise RuntimeError("Some rows were not assigned to a fold")
    runtime = time.time() - t_variant
    metrics = compute_metrics(y, oof, fold_ids, n_folds, ctx["seed"], ctx["bootstrap_n"])
    gain_mean = gain_sum / float(n_folds) if gain_sum is not None else np.zeros(0)
    order = np.argsort(-gain_mean)[:15]
    top_importance = [
        {"feature": feature_names[i], "mean_gain": float(gain_mean[i])}
        for i in order
        if i < len(feature_names)
    ]
    extra_info = merge_fold_info(fold_infos)
    result = {
        "variant": variant_id,
        "key": variant_key,
        "label": VARIANTS[variant_id]["label"],
        "feature_groups": list(VARIANTS[variant_id]["groups"]),
        "n_features": int(len(feature_names)),
        "feature_names": feature_names,
        "metrics": metrics,
        "fold_details": fold_details,
        "runtime_sec": round(runtime, 2),
        "top_feature_importance": top_importance,
        "extra_info": extra_info,
    }
    return result, oof


def run_cum_binary_cv(
    variant_id: str,
    variant_key: str,
    X22: np.ndarray,
    y: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    base_params: dict[str, Any],
    ctx: dict[str, Any],
    verbose: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """4 cumulative binary models P(y>k), k=0..3 -> derived 5-class probs."""
    import lightgbm as lgb

    n = len(y)
    n_folds = len(splits)
    rounds = int(ctx["rounds"])
    es_rounds = int(ctx["early_stop"])
    params = {k: v for k, v in base_params.items() if k not in ("num_class", "metric")}
    params.update({"objective": "binary", "metric": "binary_logloss"})
    names = list(feat.FEATURE_NAMES)
    p_gt = np.full((n, 4), np.nan, dtype=np.float64)
    fold_ids = np.full(n, -1, dtype=int)
    fold_details: list[dict[str, Any]] = []
    t_variant = time.time()

    for fold, (train_idx, valid_idx) in enumerate(splits):
        t0 = time.time()
        y_train = y[train_idx]
        y_valid = y[valid_idx]
        best_iters: list[int] = []
        valid_losses: list[float] = []
        for k in range(4):
            target_train = (y_train > k).astype(int)
            target_valid = (y_valid > k).astype(int)
            dtrain = lgb.Dataset(
                X22[train_idx], label=target_train, feature_name=names, free_raw_data=True
            )
            dvalid = lgb.Dataset(
                X22[valid_idx],
                label=target_valid,
                reference=dtrain,
                feature_name=names,
                free_raw_data=True,
            )
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=rounds,
                valid_sets=[dvalid],
                valid_names=["valid"],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iter = _best_iteration(booster, rounds)
            proba = np.asarray(
                booster.predict(X22[valid_idx], num_iteration=best_iter), dtype=np.float64
            ).reshape(-1)
            p_gt[valid_idx, k] = proba
            best_iters.append(best_iter)
            valid_losses.append(
                float(log_loss(target_valid, np.clip(proba, 1e-15, 1 - 1e-15), labels=[0, 1]))
            )
        fold_ids[valid_idx] = fold
        elapsed = time.time() - t0
        fold_details.append(
            {
                "fold": int(fold),
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "best_iterations_gt0_to_gt3": best_iters,
                "valid_binary_logloss_gt0_to_gt3": valid_losses,
                "seconds": round(elapsed, 2),
            }
        )
        if verbose:
            print(
                f"[exp1] {variant_key} fold {fold + 1}/{n_folds}: "
                f"best_iters={best_iters} binary_logloss={[round(v, 4) for v in valid_losses]} "
                f"({elapsed:.1f}s)"
            )

    if (fold_ids < 0).any() or not np.isfinite(p_gt).all():
        raise RuntimeError("Cumulative binary OOF predictions incomplete")
    # Enforce monotone cumulative probabilities: P(y>0) >= P(y>1) >= P(y>2) >= P(y>3)
    p_clipped = np.clip(p_gt, 0.0, 1.0)
    p_mono = np.minimum.accumulate(p_clipped, axis=1)
    monotone_fixed = int((np.abs(p_mono - p_clipped) > 1e-12).any(axis=1).sum())
    probs = np.zeros((n, 5), dtype=np.float64)
    probs[:, 0] = 1.0 - p_mono[:, 0]
    probs[:, 1] = p_mono[:, 0] - p_mono[:, 1]
    probs[:, 2] = p_mono[:, 1] - p_mono[:, 2]
    probs[:, 3] = p_mono[:, 2] - p_mono[:, 3]
    probs[:, 4] = p_mono[:, 3]
    probs = np.clip(probs, 0.0, None)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = probs / np.maximum(row_sums, 1e-12)

    runtime = time.time() - t_variant
    metrics = compute_metrics(y, probs, fold_ids, n_folds, ctx["seed"], ctx["bootstrap_n"])
    result = {
        "variant": variant_id,
        "key": variant_key,
        "label": VARIANTS[variant_id]["label"],
        "feature_groups": list(VARIANTS[variant_id]["groups"]),
        "mode": "cum_binary",
        "n_features": int(len(names)),
        "feature_names": names,
        "metrics": metrics,
        "fold_details": fold_details,
        "runtime_sec": round(runtime, 2),
        "top_feature_importance": [],
        "extra_info": {
            "monotone_rows_fixed": monotone_fixed,
            "monotone_rows_fixed_pct": float(100.0 * monotone_fixed / n),
            "params": params,
        },
    }
    return result, probs


def merge_fold_info(fold_infos: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise per-fold extra info (text vocab sizes, top labels per fold)."""
    merged: dict[str, Any] = {}
    text_infos = [info.get("text") for info in fold_infos if info.get("text")]
    if text_infos:
        merged["text"] = {
            "vocab_sizes": [t["vocab_size"] for t in text_infos],
            "fit_seconds": [t["fit_seconds"] for t in text_infos],
            "deployment_size_last_fold": text_infos[-1]["deployment_size"],
            "n_components": text_infos[-1]["n_components"],
        }
    label_infos = [info.get("metadata_labels") for info in fold_infos if info.get("metadata_labels")]
    if label_infos:
        merged["metadata_labels"] = {
            "top_labels_by_fold": [li["top_labels"] for li in label_infos],
            "train_presence_counts_fold0": label_infos[0]["train_presence_counts"],
            "note": "label columns meta_lbl_XX map to top_labels_by_fold[fold][XX]",
        }
    return merged


def compute_metrics(
    y: np.ndarray,
    oof_probs: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    seed: int,
    bootstrap_n: int = 200,
) -> dict[str, Any]:
    """Compute the full metric block for one variant's OOF probabilities."""
    y = np.asarray(y, dtype=int)
    probs = np.asarray(oof_probs, dtype=float)
    ids = np.asarray(fold_ids, dtype=int)
    pred = probs.argmax(axis=1)
    fold_qwk: list[float] = []
    fold_logloss: list[float] = []
    for fold in range(int(n_folds)):
        mask = ids == fold
        if not mask.any():
            continue
        score = ev.qwk(y[mask], pred[mask])
        fold_qwk.append(float(score) if np.isfinite(score) else 0.0)
        fold_logloss.append(
            float(log_loss(y[mask], probs[mask], labels=[0, 1, 2, 3, 4]))
        )
    qwk_mean = float(np.mean(fold_qwk))
    qwk_std = float(np.std(fold_qwk, ddof=1)) if len(fold_qwk) > 1 else 0.0
    qwk_oof = float(ev.qwk(y, pred))
    f1 = float(ev.macro_f1(y, pred))
    recalls = ev.per_class_recall(y, pred)
    calibration = ev.calibration_summary(y, probs)
    oof_logloss = float(log_loss(y, probs, labels=[0, 1, 2, 3, 4]))
    cuts, qwk_opt = ev.optimize_thresholds(y, probs)
    opt_pred = ev.apply_thresholds(probs, cuts)
    opt_recalls = ev.per_class_recall(y, opt_pred)
    bootstrap = (
        ev.bootstrap_ci(y, pred, n=int(bootstrap_n), seed=int(seed))
        if bootstrap_n and int(bootstrap_n) > 0
        else None
    )
    return {
        "qwk_mean": qwk_mean,
        "qwk_std": qwk_std,
        "fold_qwk": fold_qwk,
        "fold_logloss": fold_logloss,
        "qwk_oof": qwk_oof,
        "qwk_threshold_optimized": float(qwk_opt),
        "thresholds": [float(c) for c in cuts],
        "macro_f1": f1,
        "per_class_recall": recalls,
        "per_class_recall_threshold_optimized": opt_recalls,
        "logloss": oof_logloss,
        "logloss_mean_fold": float(np.mean(fold_logloss)),
        "calibration_ece": float(calibration["ece_top_label"]),
        "calibration_per_class": calibration["per_class"],
        "bootstrap": bootstrap,
        "pred_class_distribution": [int(v) for v in np.bincount(pred, minlength=5)],
        "actual_class_distribution": [int(v) for v in np.bincount(y, minlength=5)],
    }


# ---------------------------------------------------------------------------
# assemble ablation.json
# ---------------------------------------------------------------------------


DEPLOYABILITY_BASE: dict[str, dict[str, Any]] = {
    "A_base22": {
        "deployable": True,
        "how": "Already computed in the browser by site/js/features.js buildFeatures "
        "(mirrored in ml/features.py); no schema or payload change.",
        "payload": "none (22 canonical feature names only)",
    },
    "B32_text_svd32": {
        "deployable": "conditional_on_schema_extension",
        "how": "JS computes TF-IDF on Description using an exported vocabulary+idf "
        "(same token regex, lowercase, word 1-2 grams, sublinear tf, L2 norm), then "
        "multiplies the sparse tf-idf row by the exported SVD components (32 x V) "
        "and appends 32 text_svd_XX features to the canonical 22. Requires exporting "
        "vocab+idf+components in the model payload and exact tokenizer parity.",
        "payload": "see extra_info.text.deployment_size_last_fold",
    },
    "B64_text_svd64": {
        "deployable": "conditional_on_schema_extension",
        "how": "Same as B32 with 64 SVD components (double component payload).",
        "payload": "see extra_info.text.deployment_size_last_fold",
    },
    "C_sentiment": {
        "deployable": False,
        "why": "Sentiment JSON comes from a precomputed Google NLP pipeline; a new "
        "browser form input has no sentiment metadata and recomputing it would need a "
        "paid external API (breaks near-zero-cost browser inference).",
    },
    "D_metadata": {
        "deployable": False,
        "why": "Label annotations / crop hints / dominant colours come from precomputed "
        "Google Vision JSON and the current form has no image pixels. A small colour "
        "subset (brightness/saturation/entropy) could be recomputed client-side via "
        "Canvas if the site later accepts photo uploads; Vision label multi-hot cannot.",
    },
    "E_rescuer": {
        "deployable": False,
        "why": "Requires a rescuer's listing history, unavailable for a new profile; "
        "LOO aggregates are transductive over train feature columns (research-only). "
        "Folds are grouped by RescuerID, so validation rescuers never appear in training.",
    },
    "H_cde_no_text": {
        "deployable": False,
        "why": "Research upper bound without text: includes non-deployable C (NLP metadata), "
        "D (Vision metadata) and E (rescuer history).",
    },
    "F32_all_svd32": {
        "deployable": False,
        "why": "Research upper bound: includes non-deployable C/D/E plus B32 text features "
        "(only the B32 subset is deployable).",
    },
    "F64_all_svd64": {
        "deployable": False,
        "why": "Research upper bound: includes non-deployable C/D/E plus B64 text features.",
    },
    "G_cum_binary": {
        "deployable": "same_features_as_A_model_format_change",
        "how": "Uses the 22 canonical features only; would require exporting 4 binary "
        "boosters and deriving class probabilities in JS (pawpage-gbdt-v1 change) unless "
        "QWK gain clearly justifies it.",
    },
}

DELTA_METRICS = (
    "qwk_mean",
    "qwk_std",
    "qwk_oof",
    "qwk_threshold_optimized",
    "macro_f1",
    "logloss",
    "calibration_ece",
)


def load_variant_results(out_dir: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    vdir = out_dir / "variants"
    for vid in VARIANT_ORDER:
        key = VARIANTS[vid]["key"]
        path = vdir / f"{key}.json"
        if path.exists():
            try:
                results[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[exp1] WARNING: could not parse {path}: {exc}", file=sys.stderr)
    return results


def assemble_ablation(
    out_dir: Path,
    dataset_info: dict[str, Any] | None = None,
    config_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge saved variant JSONs into ablation.json with deltas vs A."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_variant_results(out_dir)
    base = results.get("A_base22")
    base_metrics = base["metrics"] if base else None

    incremental: dict[str, Any] = {}
    for key, result in results.items():
        metrics = result["metrics"]
        entry: dict[str, Any] = {
            "variant": result.get("variant"),
            "label": result.get("label"),
            "n_features": result.get("n_features"),
            "qwk_mean": metrics["qwk_mean"],
            "qwk_std": metrics["qwk_std"],
            "qwk_oof": metrics["qwk_oof"],
            "qwk_threshold_optimized": metrics["qwk_threshold_optimized"],
            "macro_f1": metrics["macro_f1"],
            "logloss": metrics["logloss"],
            "calibration_ece": metrics["calibration_ece"],
        }
        if base_metrics is not None:
            entry["delta_vs_A"] = {
                name: float(metrics[name] - base_metrics[name]) for name in DELTA_METRICS
            }
            entry["delta_n_features"] = int(result.get("n_features", 0)) - int(
                base.get("n_features", 0)
            )
        incremental[key] = entry

    deployability: dict[str, Any] = {}
    for vid in VARIANT_ORDER:
        key = VARIANTS[vid]["key"]
        block = dict(DEPLOYABILITY_BASE.get(key, {}))
        if key in results:
            extra = results[key].get("extra_info", {})
            if "text" in extra:
                text_info = extra["text"]
                block = dict(block)
                block["payload_estimate"] = text_info.get("deployment_size_last_fold")
                block["vocab_sizes_by_fold"] = text_info.get("vocab_sizes")
            block["measured_qwk_mean"] = results[key]["metrics"]["qwk_mean"]
            block["measured_qwk_threshold_optimized"] = results[key]["metrics"][
                "qwk_threshold_optimized"
            ]
        deployability[key] = block

    # Recommendation based on measured deltas.
    recommended = "A_base22"
    reason = "A base22 is the only fully deployable set; no text/payload extension is recommended."
    research_best: dict[str, Any] | None = None
    if results:
        best_key = max(results.items(), key=lambda kv: kv[1]["metrics"]["qwk_mean"])[0]
        best_metrics = results[best_key]["metrics"]
        research_best = {
            "key": best_key,
            "qwk_mean": best_metrics["qwk_mean"],
            "qwk_threshold_optimized": best_metrics["qwk_threshold_optimized"],
        }
    if "B32_text_svd32" in results and base is not None:
        b32 = results["B32_text_svd32"]["metrics"]
        delta32 = b32["qwk_mean"] - base["metrics"]["qwk_mean"]
        delta64 = None
        if "B64_text_svd64" in results:
            delta64 = results["B64_text_svd64"]["metrics"]["qwk_mean"] - base["metrics"]["qwk_mean"]
        best_single = None
        for key in ("B32_text_svd32", "B64_text_svd64", "C_sentiment", "D_metadata", "E_rescuer"):
            if key in results:
                candidate = {
                    "key": key,
                    "delta_qwk_mean": results[key]["metrics"]["qwk_mean"] - base["metrics"]["qwk_mean"],
                }
                if best_single is None or candidate["delta_qwk_mean"] > best_single["delta_qwk_mean"]:
                    best_single = candidate
        if delta32 >= 0.005:
            recommended = "B32_text_svd32"
            reason = (
                f"B32 text TF-IDF+SVD adds {delta32:+.4f} QWK mean over A; deployable in JS "
                "with exported vocab/idf/SVD components (schema extension, ~3.7 MB base64)."
            )
        else:
            recommended = "A_base22"
            parts = [
                f"A base22 is the deployable recommendation: B32 text TF-IDF+SVD changes QWK mean "
                f"by {delta32:+.4f} (B64 {delta64:+.4f})"
                if delta64 is not None
                else f"A base22 is the deployable recommendation: B32 text TF-IDF+SVD changes QWK mean by {delta32:+.4f}",
                "and would add a large vocab/idf/SVD payload (~3.7 MB base64 for 32 dims, ~7.1 MB for 64 dims).",
            ]
            if best_single is not None:
                parts.append(
                    f"Best single addition: {best_single['key']} ({best_single['delta_qwk_mean']:+.4f} QWK mean), "
                    "which relies on external Vision/NLP metadata or rescuer history and is not deployable in the current form."
                )
            if research_best is not None:
                parts.append(
                    f"Research upper bound: {research_best['key']} QWK mean {research_best['qwk_mean']:.4f}."
                )
            reason = " ".join(parts)
    deployability["recommended_deployable_feature_set"] = {
        "key": recommended,
        "reason": reason,
        "research_best": research_best,
        "note": "Full-feature variants (C/D/E/H/F) are research upper bounds only; "
        "C/D need external Vision/NLP metadata, E needs rescuer history, B needs a schema "
        "extension (vocab/idf/SVD export) and measured worse than A.",
    }

    document: dict[str, Any] = {
        "experiment": "exp1_feature_ablation",
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_info or {},
        "validation": config_info or {},
        "order": [VARIANTS[vid]["key"] for vid in VARIANT_ORDER if VARIANTS[vid]["key"] in results],
        "variants": results,
        "incremental_vs_A": incremental,
        "deployability": deployability,
        "notes": [
            "All variants use the same StratifiedGroupKFold(5, shuffle=True, random_state=42) folds "
            "grouped by RescuerID as the baseline full run.",
            "LightGBM params match the baseline full run (multiclass, lr=0.03, num_leaves=31, "
            "min_data_in_leaf=40, feature_fraction=0.9, bagging_fraction=0.8/freq=1, lambda_l2=1.0, "
            "num_threads=8, seed=42, early stopping 100 on multi_logloss, max 1500 rounds).",
            "B: TfidfVectorizer(ngram_range=(1,2), min_df=5, max_features=20000, sublinear_tf=True, "
            "lowercase=True, dtype=float32) + TruncatedSVD fitted on each training fold only; "
            "validation fold is transformed with the fold's vectorizer/SVD.",
            "C: train_sentiment/<PetID>.json aggregates (documentSentiment, sentences, entities, "
            "categories, language); missing files -> has_file=0 and NaN continuous stats.",
            "D: train_metadata/<PetID>-<idx>.json aggregates; top-40 label columns are selected on "
            "each training fold (presence count, min 5) and filled with the pet's max label score "
            "across its images (0 if absent); metadata numeric aggregates are fold-invariant.",
            "E: rescuer leave-one-out aggregates from canonical feature columns only (no label "
            "statistics). Because folds are grouped by RescuerID, validation rescuers never occur "
            "in training; the aggregates are transductive (full-train feature columns, self-excluded) "
            "and not deployable for unseen rescuers.",
            "G: four binary LightGBM models per fold (objectives y>0..y>3, binary_logloss), "
            "cumulative probabilities clipped and made monotone (running min) then differenced "
            "into 5 classes; thresholds optimised on the derived probabilities.",
            "H (extra): C + D + E without text, to separate the F gain from TF-IDF/SVD text "
            "features which hurt on their own (B32/B64).",
            "Threshold-optimised QWK fits 4 ordered cumulative cuts on OOF probabilities "
            "(diagnostic only; the served model uses argmax).",
        ],
    }
    out_path = out_dir / "ablation.json"
    out_path.write_text(
        json.dumps(train_mod.to_jsonable(document), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return document


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "variants").mkdir(parents=True, exist_ok=True)
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)

    if args.assemble_only:
        previous: dict[str, Any] = {}
        previous_path = out_dir / "ablation.json"
        if previous_path.exists():
            try:
                previous = json.loads(previous_path.read_text(encoding="utf-8"))
            except Exception:
                previous = {}
        return assemble_ablation(
            out_dir,
            dataset_info=previous.get("dataset") or None,
            config_info=previous.get("validation") or None,
        )

    requested = [v.strip().upper() for v in str(args.variants).split(",") if v.strip()]
    unknown = [v for v in requested if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variant(s): {unknown}; choose from {list(VARIANTS)}")

    import lightgbm as lgb  # noqa: F401  (fail early if not in contest venv)

    train_path = data_mod.find_train_csv(args.data_dir)
    dataset_root = train_path.parent.parent
    sentiment_dir = (
        Path(args.sentiment_dir) if args.sentiment_dir else dataset_root / "train_sentiment"
    )
    metadata_dir = (
        Path(args.metadata_dir) if args.metadata_dir else dataset_root / "train_metadata"
    )
    if not sentiment_dir.is_dir():
        raise SystemExit(f"Sentiment dir not found: {sentiment_dir}")
    if not metadata_dir.is_dir():
        raise SystemExit(f"Metadata dir not found: {metadata_dir}")

    X, y, groups, meta = data_mod.load_adoption_train(args.data_dir, verbose=True)
    X22 = X.to_numpy(dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    pet_ids = meta["PetID"].astype(str).tolist()
    texts = meta["Description"].fillna("").astype(str).tolist()

    splitter = StratifiedGroupKFold(
        n_splits=int(args.folds), shuffle=True, random_state=int(args.seed)
    )
    splits = list(splitter.split(X22, y_arr, groups))
    fold_sizes = [
        {"fold": i, "n_train": int(len(tr)), "n_valid": int(len(va))}
        for i, (tr, va) in enumerate(splits)
    ]
    print(f"[exp1] rows={len(y_arr)} groups={len(set(groups.tolist()))} folds={args.folds}")

    # Persist labels/fold ids once for downstream analysis.
    np.save(out_dir / "oof" / "y.npy", y_arr)
    fold_ids_arr = np.full(len(y_arr), -1, dtype=int)
    for fold, (_tr, va) in enumerate(splits):
        fold_ids_arr[va] = fold
    np.save(out_dir / "oof" / "fold_ids.npy", fold_ids_arr)

    needed_groups: set[str] = set()
    for vid in requested:
        needed_groups.update(VARIANTS[vid]["groups"])
    needed_groups.discard("base")
    needed_groups.discard("text32")
    needed_groups.discard("text64")
    extras = load_extras(
        out_dir,
        needed_groups,
        X,
        groups,
        meta,
        pet_ids,
        sentiment_dir,
        metadata_dir,
        verbose=True,
    )

    base_params = train_mod.lgb_params(seed=int(args.seed), quick=False, n_jobs=int(args.num_threads))
    ctx: dict[str, Any] = {
        "X22": X22,
        "texts": texts,
        "extras": extras,
        "seed": int(args.seed),
        "rounds": int(args.rounds),
        "early_stop": int(args.early_stop),
        "text_max_features": int(args.text_max_features),
        "text_min_df": int(args.text_min_df),
        "top_labels_k": int(args.top_labels_k),
        "min_label_count": int(args.min_label_count),
        "bootstrap_n": int(args.bootstrap_n),
    }

    for vid in requested:
        meta_v = VARIANTS[vid]
        key = meta_v["key"]
        t0 = time.time()
        if meta_v.get("mode") == "cum_binary":
            result, oof_probs = run_cum_binary_cv(
                vid, key, X22, y_arr, splits, base_params, ctx, verbose=True
            )
        else:
            result, oof_probs = run_multiclass_cv(
                vid, key, y_arr, splits, ctx, base_params, verbose=True
            )
        # Save OOF probabilities for error analysis (float32 keeps files small).
        oof_path = out_dir / "oof" / f"{key}.npy"
        np.save(oof_path, np.asarray(oof_probs, dtype=np.float32))
        result_path = out_dir / "variants" / f"{key}.json"
        result_path.write_text(
            json.dumps(train_mod.to_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        m = result["metrics"]
        print(
            f"[exp1] {key}: n_features={result['n_features']} "
            f"qwk_mean={m['qwk_mean']:.4f} (std {m['qwk_std']:.4f}) qwk_oof={m['qwk_oof']:.4f} "
            f"thr_qwk={m['qwk_threshold_optimized']:.4f} macro_f1={m['macro_f1']:.4f} "
            f"logloss={m['logloss']:.4f} ece={m['calibration_ece']:.4f} "
            f"({time.time() - t0:.1f}s) -> {result_path}"
        )

    dataset_info = {
        "name": "PetFinder.my Adoption Prediction (2019)",
        "train_file": str(train_path),
        "train_rows": int(len(y_arr)),
        "groups": int(len(set(groups.tolist()))),
        "classes": 5,
        "class_distribution": [int(c) for c in np.bincount(y_arr, minlength=5)],
        "fold_sizes": fold_sizes,
    }
    config_info = {
        "scheme": f"{args.folds}-fold StratifiedGroupKFold by RescuerID (seed={args.seed})",
        "folds": int(args.folds),
        "seed": int(args.seed),
        "rounds_max": int(args.rounds),
        "early_stopping": int(args.early_stop),
        "num_threads": int(args.num_threads),
        "lgb_params_multiclass": base_params,
        "text": {
            "ngram_range": [1, 2],
            "min_df": int(args.text_min_df),
            "max_features": int(args.text_max_features),
            "sublinear_tf": True,
            "dtype": "float32",
            "svd_dims": [32, 64],
        },
        "metadata_top_labels_k": int(args.top_labels_k),
        "metadata_min_label_count": int(args.min_label_count),
    }
    document = assemble_ablation(out_dir, dataset_info=dataset_info, config_info=config_info)
    return document


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_experiment(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[exp1] error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
