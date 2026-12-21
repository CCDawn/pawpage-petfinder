"""Train the PawPage adoption-speed model (5-class LightGBM + QWK evaluation).

Pipeline:
  load train.csv -> 22 canonical features -> StratifiedGroupKFold by RescuerID
  -> per-fold LightGBM multiclass (early stopping on multi_logloss, n_jobs=8)
  -> OOF probabilities -> QWK metrics (fold mean/std, macro F1, per-class
  recall, calibration, bootstrap CI, threshold-optimised QWK) -> baselines
  (majority class; sklearn HistGradientBoostingClassifier on the same folds)
  -> final booster trained on all rows -> model.lgb.txt,
  feature_importance.csv and metrics.json.

LightGBM is imported lazily so the metric-assembly helpers can be imported
and tested on machines without LightGBM (e.g. the laptop).

Usage:
  python train.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
      --out-dir artifacts --folds 5 --seed 42
  python train.py --data-dir ... --out-dir artifacts/quick --quick
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

try:  # running as ``ml.train`` or as a script inside ml/
    from .data import load_adoption_train
    from .evaluate import (
        apply_thresholds,
        bootstrap_ci,
        calibration_summary,
        macro_f1,
        majority_baseline_qwk,
        majority_class,
        optimize_thresholds,
        per_class_recall,
        qwk,
    )
    from .features import FEATURE_NAMES
except ImportError:  # pragma: no cover - exercised when run as a script
    from data import load_adoption_train
    from evaluate import (
        apply_thresholds,
        bootstrap_ci,
        calibration_summary,
        macro_f1,
        majority_baseline_qwk,
        majority_class,
        optimize_thresholds,
        per_class_recall,
        qwk,
    )
    from features import FEATURE_NAMES

__all__ = [
    "DEFAULT_DATA_DIR",
    "DATASET_NAME",
    "N_CLASSES",
    "N_JOBS",
    "build_parser",
    "lgb_params",
    "to_jsonable",
    "evaluate_oof",
    "baseline_tabular_oof",
    "build_metrics_document",
    "export_feature_importance",
    "run_training",
    "main",
]

DEFAULT_DATA_DIR = "/srv/contest/arena/petfinder-ai-fur-good/data"
DATASET_NAME = "PetFinder.my Adoption Prediction (2019)"
N_CLASSES = 5
N_JOBS = 8

QUICK_LIMIT = 3000
QUICK_ROUNDS = 60
FULL_ROUNDS = 1500
QUICK_EARLY_STOP = 20
FULL_EARLY_STOP = 100


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the PawPage 5-class adoption-speed LightGBM model and write metrics."
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("PAWPAGE_DATA_DIR", DEFAULT_DATA_DIR),
        help=f"Directory searched recursively for train.csv (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts",
        help="Directory for model.lgb.txt, metrics.json, feature_importance.csv (default: artifacts).",
    )
    parser.add_argument("--folds", type=int, default=5, help="StratifiedGroupKFold folds (default 5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Smoke run: subsample to {QUICK_LIMIT} rows, {QUICK_ROUNDS} rounds, smaller trees.",
    )
    parser.add_argument(
        "--tabular-only",
        action="store_true",
        help="Use only the 22 canonical tabular features (currently the only feature set; "
        "kept for forward compatibility).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row cap (class-stratified subsample); overridden by --quick default.",
    )
    parser.add_argument(
        "--holdout-frac",
        type=float,
        default=0.0,
        help="Optional group holdout fraction by RescuerID for qwk_holdout (0 = skip, writes null).",
    )
    parser.add_argument("--model-version", default=None, help="Metrics model_version string.")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS, help="LightGBM threads (default 8).")
    return parser


def lgb_params(seed: int, quick: bool, n_jobs: int = N_JOBS) -> dict[str, Any]:
    """LightGBM parameters for the 5-class multiclass objective."""
    return {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.1 if quick else 0.03,
        "num_leaves": 15 if quick else 31,
        "min_data_in_leaf": 20 if quick else 40,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "max_bin": 255,
        # LightGBM's num_threads alias is the equivalent of n_jobs.
        "num_threads": int(n_jobs),
        "verbosity": -1,
        "seed": int(seed),
        "feature_fraction_seed": int(seed) + 1,
        "bagging_seed": int(seed) + 2,
    }


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays to native JSON types.

    Non-finite floats become None so ``json.dumps(..., allow_nan=False)``
    always emits valid JSON.
    """
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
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


def evaluate_oof(
    y: Sequence[int],
    oof_probs: Any,
    fold_ids: Sequence[int],
    n_folds: int,
    seed: int,
    optimize: bool = True,
    bootstrap_n: int = 200,
) -> dict[str, Any]:
    """Compute all OOF metrics from pooled out-of-fold probabilities.

    qwk_mean / qwk_std are computed across per-fold QWK values of argmax
    predictions; qwk_oof pools all rows. Threshold optimisation fits 4
    ordered cumulative cuts on OOF probabilities (diagnostics).
    """
    y_arr = np.asarray(y, dtype=int).ravel()
    probs = np.asarray(oof_probs, dtype=float)
    if probs.shape != (y_arr.size, N_CLASSES):
        raise ValueError(
            f"oof_probs must have shape ({y_arr.size}, {N_CLASSES}); got {probs.shape}"
        )
    ids = np.asarray(fold_ids, dtype=int).ravel()
    if ids.shape != y_arr.shape:
        raise ValueError(f"fold_ids length {ids.shape} does not match y length {y_arr.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("oof_probs contains non-finite values")

    pred = probs.argmax(axis=1)
    fold_qwk: list[float] = []
    for fold in range(int(n_folds)):
        mask = ids == fold
        if not mask.any():
            continue
        score = qwk(y_arr[mask], pred[mask])
        fold_qwk.append(float(score) if np.isfinite(score) else 0.0)
    if not fold_qwk:
        raise ValueError("No fold predictions found in fold_ids")
    qwk_mean = float(np.mean(fold_qwk))
    qwk_std = float(np.std(fold_qwk, ddof=1)) if len(fold_qwk) > 1 else 0.0
    qwk_oof_raw = qwk(y_arr, pred)
    qwk_oof = float(qwk_oof_raw) if np.isfinite(qwk_oof_raw) else 0.0

    f1_raw = macro_f1(y_arr, pred)
    macro_f1_value = float(f1_raw) if np.isfinite(f1_raw) else 0.0
    recalls = per_class_recall(y_arr, pred)
    calibration = calibration_summary(y_arr, probs)

    if optimize:
        cuts, qwk_opt = optimize_thresholds(y_arr, probs)
        opt_pred = apply_thresholds(probs, cuts)
        opt_recalls = per_class_recall(y_arr, opt_pred)
    else:
        cuts, qwk_opt, opt_recalls = None, None, None

    bootstrap = None
    if bootstrap_n and int(bootstrap_n) > 0:
        bootstrap = bootstrap_ci(y_arr, pred, n=int(bootstrap_n), seed=int(seed))

    return {
        "pred": [int(v) for v in pred],
        "fold_qwk": fold_qwk,
        "qwk_mean": qwk_mean,
        "qwk_std": qwk_std,
        "qwk_oof": qwk_oof,
        "macro_f1": macro_f1_value,
        "per_class_recall": recalls,
        "calibration": calibration,
        "calibration_ece": float(calibration["ece_top_label"]),
        "thresholds": cuts,
        "qwk_threshold_optimized": qwk_opt,
        "per_class_recall_threshold_optimized": opt_recalls,
        "bootstrap": bootstrap,
    }


def baseline_tabular_oof(
    X: Any,
    y: Sequence[int],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
    quick: bool = False,
) -> tuple[float | None, np.ndarray]:
    """OOF QWK of a deliberately simple sklearn tabular baseline.

    Uses ``HistGradientBoostingClassifier`` on the same folds/features as the
    main model. Returns ``(qwk_or_none, oof_probs)``.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    X_arr = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int).ravel()
    oof = np.zeros((y_arr.size, N_CLASSES), dtype=float)
    params = dict(
        max_iter=30 if quick else 120,
        learning_rate=0.08,
        max_leaf_nodes=15 if quick else 31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=int(seed),
    )
    for train_idx, valid_idx in splits:
        clf = HistGradientBoostingClassifier(**params)
        clf.fit(X_arr[train_idx], y_arr[train_idx])
        proba = np.asarray(clf.predict_proba(X_arr[valid_idx]), dtype=float)
        for column, cls in enumerate(clf.classes_):
            cls_int = int(cls)
            if 0 <= cls_int < N_CLASSES:
                oof[valid_idx, cls_int] = proba[:, column]
    score = qwk(y_arr, oof.argmax(axis=1))
    return (float(score) if np.isfinite(score) else None), oof


def build_metrics_document(
    *,
    model_version: str,
    training_date: str,
    n_rows: int,
    n_groups: int,
    class_counts: Sequence[int],
    folds: int,
    seed: int,
    quick: bool,
    tabular_only: bool,
    report: dict[str, Any],
    majority_qwk: float,
    majority_pred: int,
    baseline_tabular_qwk: float | None,
    holdout_qwk: float | None,
    holdout_info: dict[str, Any] | None,
    fold_rows: Sequence[dict[str, Any]],
    params: dict[str, Any],
    final_rounds: int,
) -> dict[str, Any]:
    """Assemble the metrics.json document (same keys as metrics_example.json)."""
    validation: dict[str, Any] = {
        "scheme": f"{int(folds)}-fold StratifiedGroupKFold by RescuerID",
        "qwk_mean": report["qwk_mean"],
        "qwk_std": report["qwk_std"],
        "qwk_holdout": holdout_qwk,
        "baseline_majority_qwk": majority_qwk,
        "baseline_tabular_qwk": baseline_tabular_qwk,
        "macro_f1": report["macro_f1"],
        "per_class_recall": list(report["per_class_recall"]),
        "calibration_ece": report["calibration_ece"],
        # Extra diagnostics beyond the placeholder schema
        "qwk_oof": report["qwk_oof"],
        "fold_qwk": list(report["fold_qwk"]),
        "qwk_threshold_optimized": report["qwk_threshold_optimized"],
        "thresholds": report["thresholds"],
        "per_class_recall_threshold_optimized": report["per_class_recall_threshold_optimized"],
        "bootstrap_qwk": report["bootstrap"],
        "calibration": report["calibration"],
        "baseline_majority_class": int(majority_pred),
        "holdout_details": holdout_info,
        "training_details": {
            "quick": bool(quick),
            "tabular_only": bool(tabular_only),
            "folds": int(folds),
            "seed": int(seed),
            "final_num_boost_rounds": int(final_rounds),
            "params": to_jsonable(params),
            "folds_detail": to_jsonable(list(fold_rows)),
            "model_file": "model.lgb.txt",
            "feature_importance_file": "feature_importance.csv",
        },
    }

    notes = (
        f"LightGBM multiclass on {int(n_rows)} rows "
        f"({int(folds)}-fold StratifiedGroupKFold by RescuerID, seed={int(seed)}). "
        "qwk_mean/qwk_std are per-fold QWK of OOF argmax predictions; qwk_oof is pooled OOF QWK. "
        "baseline_tabular_qwk is sklearn HistGradientBoostingClassifier on the same folds. "
        "qwk_threshold_optimized tunes 4 ordered cumulative cuts on OOF probabilities for "
        "diagnostics only; the exported model serves argmax probabilities. "
        f"Holdout: {'not run (--holdout-frac 0)' if holdout_qwk is None else 'GroupShuffleSplit by RescuerID'}. "
        f"Quick smoke run: {'yes' if quick else 'no'}. "
        f"Tabular-only: {'yes' if tabular_only else 'default (no non-tabular features exist yet)'}. "
        "No image, pHash or text features."
    )

    document: dict[str, Any] = {
        "status": "complete",
        "model_version": str(model_version),
        "training_date": str(training_date),
        "dataset": {
            "name": DATASET_NAME,
            "train_rows": int(n_rows),
            "classes": N_CLASSES,
            "groups": int(n_groups),
            "class_distribution": [int(c) for c in class_counts],
        },
        "validation": validation,
        "feature_sets": [
            {
                "name": "tabular-22",
                "n_features": len(FEATURE_NAMES),
                "features": list(FEATURE_NAMES),
                "qwk_mean": report["qwk_mean"],
                "qwk_std": report["qwk_std"],
                "macro_f1": report["macro_f1"],
                "notes": "Canonical 22 tabular features; the only feature set trained in this run.",
            }
        ],
        "notes": notes,
    }
    return to_jsonable(document)


def _extract_best_logloss(booster: Any) -> float | None:
    try:
        scores = booster.best_score
    except Exception:
        return None
    try:
        for valid_name in ("valid", "valid_0"):
            entry = scores.get(valid_name)
            if entry:
                if "multi_logloss" in entry:
                    return float(entry["multi_logloss"])
                for value in entry.values():
                    return float(value)
        for entry in scores.values():
            for value in entry.values():
                return float(value)
    except Exception:
        return None
    return None


def _as_matrix(X: Any) -> np.ndarray:
    return X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)


def run_lightgbm_cv(
    X: Any,
    y: Sequence[int],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
    quick: bool,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any], list[int]]:
    """Train one LightGBM model per fold and collect OOF probabilities."""
    import lightgbm as lgb

    X_arr = _as_matrix(X)
    y_arr = np.asarray(y, dtype=int).ravel()
    params = lgb_params(seed=seed, quick=quick, n_jobs=n_jobs)
    num_boost_round = QUICK_ROUNDS if quick else FULL_ROUNDS
    es_rounds = QUICK_EARLY_STOP if quick else FULL_EARLY_STOP
    feature_names = list(FEATURE_NAMES)

    oof = np.zeros((y_arr.size, N_CLASSES), dtype=float)
    fold_ids = np.full(y_arr.size, -1, dtype=int)
    fold_rows: list[dict[str, Any]] = []
    best_iters: list[int] = []

    for fold, (train_idx, valid_idx) in enumerate(splits):
        dtrain = lgb.Dataset(
            X_arr[train_idx],
            label=y_arr[train_idx],
            feature_name=feature_names,
            free_raw_data=True,
        )
        dvalid = lgb.Dataset(
            X_arr[valid_idx],
            label=y_arr[valid_idx],
            reference=dtrain,
            feature_name=feature_names,
            free_raw_data=True,
        )
        callbacks = [lgb.early_stopping(es_rounds, verbose=False)]
        if not quick:
            callbacks.append(lgb.log_evaluation(period=100))
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=callbacks,
        )
        raw_best = getattr(booster, "best_iteration", 0)
        best_iter = int(raw_best) if raw_best and int(raw_best) > 0 else int(num_boost_round)
        best_iter = min(best_iter, int(num_boost_round))
        proba = np.asarray(
            booster.predict(X_arr[valid_idx], num_iteration=best_iter), dtype=float
        ).reshape(len(valid_idx), N_CLASSES)
        oof[valid_idx] = proba
        fold_ids[valid_idx] = fold
        best_iters.append(best_iter)
        best_logloss = _extract_best_logloss(booster)
        fold_rows.append(
            {
                "fold": int(fold),
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "best_iteration": int(best_iter),
                "best_valid_logloss": best_logloss,
            }
        )
        print(
            f"[train] fold {fold + 1}/{len(splits)}: n_train={len(train_idx)} "
            f"n_valid={len(valid_idx)} best_iteration={best_iter} "
            f"best_valid_logloss={best_logloss if best_logloss is not None else 'n/a'}"
        )

    if (fold_ids < 0).any():
        raise RuntimeError("Some rows were not assigned to any fold; check the splitter")
    return oof, fold_ids, fold_rows, params, best_iters


def run_final_booster(
    X: Any,
    y: Sequence[int],
    params: dict[str, Any],
    rounds: int,
) -> Any:
    """Fit the export model on all rows with the CV-derived round count."""
    import lightgbm as lgb

    X_arr = _as_matrix(X)
    y_arr = np.asarray(y, dtype=int).ravel()
    dtrain = lgb.Dataset(X_arr, label=y_arr, feature_name=list(FEATURE_NAMES))
    booster = lgb.train(params, dtrain, num_boost_round=max(1, int(rounds)))
    return booster


def run_holdout(
    X: Any,
    y: Sequence[int],
    groups: np.ndarray,
    holdout_frac: float,
    seed: int,
    params: dict[str, Any],
    rounds: int,
) -> tuple[float | None, dict[str, Any]]:
    """Optional grouped holdout evaluation (GroupShuffleSplit by RescuerID)."""
    import lightgbm as lgb

    X_arr = _as_matrix(X)
    y_arr = np.asarray(y, dtype=int).ravel()
    splitter = GroupShuffleSplit(n_splits=1, test_size=float(holdout_frac), random_state=int(seed))
    train_idx, hold_idx = next(splitter.split(np.zeros(y_arr.size), y_arr, groups))
    dtrain = lgb.Dataset(
        X_arr[train_idx], label=y_arr[train_idx], feature_name=list(FEATURE_NAMES)
    )
    booster = lgb.train(params, dtrain, num_boost_round=max(1, int(rounds)))
    proba = np.asarray(
        booster.predict(X_arr[hold_idx], num_iteration=max(1, int(rounds))), dtype=float
    ).reshape(len(hold_idx), N_CLASSES)
    score = qwk(y_arr[hold_idx], proba.argmax(axis=1))
    info = {
        "frac": float(holdout_frac),
        "n_train": int(len(train_idx)),
        "n_holdout": int(len(hold_idx)),
        "n_holdout_groups": int(len(set(groups[hold_idx].tolist()))),
        "rounds": int(rounds),
        "qwk": float(score) if np.isfinite(score) else None,
    }
    return info["qwk"], info


def export_feature_importance(
    booster: Any,
    feature_names: Sequence[str],
    out_path: str | Path,
) -> pd.DataFrame:
    """Write feature_importance.csv (gain, split, gain_share) for the final model."""
    names = list(feature_names)
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
    split = np.asarray(booster.feature_importance(importance_type="split"), dtype=float)
    if gain.size != len(names) or split.size != len(names):
        raise ValueError(
            f"Booster returned {gain.size} importances for {len(names)} feature names"
        )
    total_gain = float(gain.sum())
    gain_share = gain / total_gain if total_gain > 0 else np.zeros_like(gain)
    table = pd.DataFrame(
        {
            "feature": names,
            "gain": gain,
            "split": split.astype(int),
            "gain_share": gain_share,
        }
    )
    table = table.sort_values(["gain", "feature"], ascending=[False, True]).reset_index(drop=True)
    table.to_csv(out_path, index=False, float_format="%.8g")
    return table


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full training pipeline for parsed CLI args."""
    if int(args.folds) < 2:
        raise ValueError("--folds must be >= 2")
    if not (0.0 <= float(args.holdout_frac) < 1.0):
        raise ValueError("--holdout-frac must be in [0, 1)")
    if int(args.n_jobs) < 1:
        raise ValueError("--n-jobs must be >= 1")

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    limit: int | None
    if args.limit is not None and int(args.limit) > 0:
        limit = int(args.limit)
    elif args.quick:
        limit = QUICK_LIMIT
    else:
        limit = None

    X, y, groups, _meta = load_adoption_train(args.data_dir, limit=limit)
    n_rows = int(len(y))
    X_arr = X.to_numpy(dtype=float)
    y_arr = np.asarray(y, dtype=int)

    splitter = StratifiedGroupKFold(
        n_splits=int(args.folds), shuffle=True, random_state=int(args.seed)
    )
    try:
        splits = list(splitter.split(X_arr, y_arr, groups))
    except ValueError as exc:
        raise ValueError(
            f"Could not build {args.folds} StratifiedGroupKFold folds with {n_rows} rows "
            f"and {len(set(groups.tolist()))} groups: {exc}"
        ) from exc

    print(
        f"[train] rows={n_rows} groups={len(set(groups.tolist()))} folds={args.folds} "
        f"seed={args.seed} quick={bool(args.quick)} out_dir={out_dir}"
    )

    oof_probs, fold_ids, fold_rows, params, best_iters = run_lightgbm_cv(
        X_arr, y_arr, splits, seed=int(args.seed), quick=bool(args.quick), n_jobs=int(args.n_jobs)
    )

    report = evaluate_oof(
        y_arr,
        oof_probs,
        fold_ids,
        n_folds=int(args.folds),
        seed=int(args.seed),
        optimize=True,
        bootstrap_n=100 if args.quick else 200,
    )
    print(
        f"[train] OOF: qwk_mean={report['qwk_mean']:.4f} (std {report['qwk_std']:.4f}), "
        f"qwk_oof={report['qwk_oof']:.4f}, macro_f1={report['macro_f1']:.4f}, "
        f"threshold_qwk={report['qwk_threshold_optimized']:.4f}, "
        f"ece={report['calibration_ece']:.4f}"
    )

    majority_pred = majority_class(y_arr)
    majority_qwk = majority_baseline_qwk(y_arr)
    baseline_tab: float | None
    try:
        baseline_tab, _ = baseline_tabular_oof(
            X_arr, y_arr, splits, seed=int(args.seed), quick=bool(args.quick)
        )
        print(f"[train] baseline: majority_qwk={majority_qwk:.4f}, tabular_qwk={baseline_tab}")
    except Exception as exc:  # baseline is optional context; do not fail the run
        print(f"[train] WARNING: tabular baseline failed: {exc}", file=sys.stderr)
        baseline_tab = None

    final_rounds = (
        max(1, int(round(float(np.mean(best_iters))))) if best_iters else QUICK_ROUNDS if args.quick else FULL_ROUNDS
    )

    holdout_qwk: float | None = None
    holdout_info: dict[str, Any] | None = None
    if float(args.holdout_frac) > 0.0:
        try:
            holdout_qwk, holdout_info = run_holdout(
                X_arr,
                y_arr,
                groups,
                holdout_frac=float(args.holdout_frac),
                seed=int(args.seed),
                params=params,
                rounds=final_rounds,
            )
            print(f"[train] holdout: qwk={holdout_qwk} ({holdout_info})")
        except Exception as exc:
            print(f"[train] WARNING: holdout evaluation failed: {exc}", file=sys.stderr)
            holdout_qwk, holdout_info = None, None

    final_booster = run_final_booster(X_arr, y_arr, params, rounds=final_rounds)
    model_path = out_dir / "model.lgb.txt"
    final_booster.save_model(str(model_path))
    importance_table = export_feature_importance(
        final_booster, FEATURE_NAMES, out_dir / "feature_importance.csv"
    )
    print(f"[train] wrote {model_path} (final rounds={final_rounds})")
    top_features = ", ".join(
        f"{row.feature}={row.gain_share:.3f}" for row in importance_table.head(5).itertuples()
    )
    print(f"[train] top gain shares: {top_features}")

    training_date = _dt.date.today().isoformat()
    model_version = args.model_version or f"lightgbm-v1-{training_date}"
    class_counts = np.bincount(y_arr, minlength=N_CLASSES)
    document = build_metrics_document(
        model_version=model_version,
        training_date=training_date,
        n_rows=n_rows,
        n_groups=len(set(groups.tolist())),
        class_counts=class_counts,
        folds=int(args.folds),
        seed=int(args.seed),
        quick=bool(args.quick),
        tabular_only=bool(args.tabular_only),
        report=report,
        majority_qwk=majority_qwk,
        majority_pred=majority_pred,
        baseline_tabular_qwk=baseline_tab,
        holdout_qwk=holdout_qwk,
        holdout_info=holdout_info,
        fold_rows=fold_rows,
        params=params,
        final_rounds=final_rounds,
    )
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[train] wrote {metrics_path}")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        print(
            "[train] LightGBM is not installed in this interpreter. Run train.py in the msa2 "
            "contest venv (see ml/README.md).",
            file=sys.stderr,
        )
        return 2
    try:
        run_training(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[train] error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
