"""Evaluation helpers for the 5-class ordinal adoption-speed task.

All metrics are QWK-centric (quadratic weighted kappa via scikit-learn's
``cohen_kappa_score(weights="quadratic")``). Helper outputs are plain Python
floats/ints/lists/dicts (non-finite values become ``None``) so they can be
written to JSON with ``allow_nan=False``.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

__all__ = [
    "CLASSES",
    "qwk",
    "majority_class",
    "majority_baseline_qwk",
    "macro_f1",
    "per_class_recall",
    "apply_thresholds",
    "optimize_thresholds",
    "bootstrap_ci",
    "calibration_summary",
    "slice_metrics",
]

CLASSES = [0, 1, 2, 3, 4]
N_CLASSES = 5


def _as_labels(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        arr = arr.ravel()
    try:
        arr = arr.astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer class labels 0..4") from exc
    if arr.size > 0 and (arr.min() < 0 or arr.max() >= N_CLASSES):
        raise ValueError(f"{name} must contain labels in 0..{N_CLASSES - 1}")
    return arr


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _validate_probs(probs: Any) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        if p.shape[0] != N_CLASSES:
            raise ValueError(
                f"probs must have shape (n, {N_CLASSES}); got 1-D array of length {p.shape[0]}"
            )
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[1] != N_CLASSES:
        raise ValueError(f"probs must have shape (n, {N_CLASSES}), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("probs contains non-finite values")
    if (p < -1e-9).any():
        raise ValueError("probs contains negative values")
    p = np.clip(p, 0.0, None)
    row_sums = p.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError("each row of probs must sum to a positive value")
    return p / row_sums[:, None]


def qwk(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Quadratic weighted kappa over the fixed 5 ordinal classes 0..4."""
    y = _as_labels(y_true, "y_true")
    p = _as_labels(y_pred, "y_pred")
    if y.shape != p.shape:
        raise ValueError(f"y_true and y_pred length mismatch: {y.shape} vs {p.shape}")
    if y.size == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = cohen_kappa_score(y, p, weights="quadratic", labels=CLASSES)
    return float(value)


def majority_class(y_true: Sequence[int]) -> int:
    """Most frequent class label in y_true (ties resolved to the lowest)."""
    y = _as_labels(y_true, "y_true")
    if y.size == 0:
        raise ValueError("y_true is empty")
    counts = np.bincount(y, minlength=N_CLASSES)
    return int(np.argmax(counts))


def majority_baseline_qwk(y_true: Sequence[int]) -> float:
    """QWK of always predicting the majority class (analytically 0.0)."""
    y = _as_labels(y_true, "y_true")
    if y.size == 0:
        return float("nan")
    pred = np.full(y.shape, majority_class(y), dtype=int)
    value = qwk(y, pred)
    return 0.0 if not np.isfinite(value) else float(value)


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Macro-averaged F1 across the five classes (zero_division=0)."""
    y = _as_labels(y_true, "y_true")
    p = _as_labels(y_pred, "y_pred")
    if y.shape != p.shape:
        raise ValueError(f"y_true and y_pred length mismatch: {y.shape} vs {p.shape}")
    if y.size == 0:
        return float("nan")
    return float(
        f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)
    )


def per_class_recall(y_true: Sequence[int], y_pred: Sequence[int]) -> list[float]:
    """Recall for classes 0..4; 0.0 when a class has no support in y_true."""
    y = _as_labels(y_true, "y_true")
    p = _as_labels(y_pred, "y_pred")
    if y.shape != p.shape:
        raise ValueError(f"y_true and y_pred length mismatch: {y.shape} vs {p.shape}")
    recalls: list[float] = []
    for k in CLASSES:
        mask = y == k
        support = int(mask.sum())
        recalls.append(float((p[mask] == k).mean()) if support > 0 else 0.0)
    return recalls


def apply_thresholds(probs: Any, cuts: Sequence[float]) -> np.ndarray:
    """Map 5-class probabilities to ordinal predictions via 4 cumulative cuts.

    ``cuts = [c0, c1, c2, c3]`` must be non-decreasing and lie in [0, 1].
    With cumulative probabilities ``C_k = P(y <= k)`` the prediction is the
    smallest ``k`` in 0..3 with ``C_k >= c_k``, otherwise class 4.
    Returns an int ndarray of shape (n,).
    """
    p = _validate_probs(probs)
    cuts_arr = np.asarray(cuts, dtype=float).ravel()
    if cuts_arr.shape != (4,):
        raise ValueError(f"cuts must contain exactly 4 thresholds, got shape {cuts_arr.shape}")
    if not np.isfinite(cuts_arr).all():
        raise ValueError("cuts contains non-finite values")
    if (cuts_arr < 0.0).any() or (cuts_arr > 1.0).any():
        raise ValueError("cuts must lie within [0, 1]")
    if (np.diff(cuts_arr) < 0).any():
        raise ValueError("cuts must be non-decreasing (ordered)")

    cum = np.cumsum(p, axis=1)[:, :4]
    pred = np.full(p.shape[0], N_CLASSES - 1, dtype=int)
    # Iterate from the highest cut down so the smallest satisfied k wins.
    for k in range(3, -1, -1):
        pred = np.where(cum[:, k] >= cuts_arr[k], k, pred)
    return pred


def optimize_thresholds(
    y_true: Sequence[int],
    probs: Any,
    init: Sequence[float] | None = None,
    max_passes: int = 3,
    grid_step: float = 0.01,
    n_quantiles: int = 41,
) -> tuple[list[float], float]:
    """Coordinate search for 4 ordered cumulative cuts maximizing QWK.

    Candidates per cut combine a uniform grid over [0, 1] with quantiles of
    the OOF cumulative probability column, constrained to stay ordered
    between the neighbouring cuts. Returns ``(cuts, best_qwk)`` where ``cuts``
    is a non-decreasing list of 4 floats in [0, 1].
    """
    y = _as_labels(y_true, "y_true")
    p = _validate_probs(probs)
    if y.shape[0] != p.shape[0]:
        raise ValueError(
            f"y_true and probs have different row counts: {y.shape[0]} vs {p.shape[0]}"
        )
    if y.size == 0:
        raise ValueError("y_true is empty")
    if max_passes < 1:
        raise ValueError("max_passes must be >= 1")
    if grid_step <= 0 or grid_step > 1:
        raise ValueError("grid_step must be in (0, 1]")

    cum = np.cumsum(p, axis=1)[:, :4]
    grid = np.round(np.arange(0.0, 1.0 + grid_step / 2.0, grid_step), 6)
    grid = np.clip(grid, 0.0, 1.0)
    candidates: list[np.ndarray] = []
    for k in range(4):
        quantiles = np.quantile(cum[:, k], np.linspace(0.0, 1.0, max(2, n_quantiles)))
        merged = np.concatenate([grid, np.clip(quantiles, 0.0, 1.0)])
        candidates.append(np.unique(np.round(merged, 6)))

    if init is None:
        current = np.round(np.clip(cum.mean(axis=0), 0.0, 1.0), 6)
        current = np.maximum.accumulate(current)
    else:
        current = np.round(np.asarray(init, dtype=float).ravel(), 6)
        if current.shape != (4,):
            raise ValueError(f"init must contain 4 thresholds, got shape {current.shape}")
        if not np.isfinite(current).all() or (current < 0).any() or (current > 1).any():
            raise ValueError("init thresholds must be finite and within [0, 1]")
        if (np.diff(current) < 0).any():
            raise ValueError("init thresholds must be non-decreasing")

    best = qwk(y, apply_thresholds(p, current))
    if not np.isfinite(best):
        best = -1.0

    for _ in range(int(max_passes)):
        improved = False
        for k in range(4):
            lo = float(current[k - 1]) if k > 0 else 0.0
            hi = float(current[k + 1]) if k < 3 else 1.0
            cand = candidates[k]
            cand = cand[(cand >= lo - 1e-12) & (cand <= hi + 1e-12)]
            local_best = best
            local_cut = float(current[k])
            for c in cand:
                c = float(c)
                if abs(c - local_cut) < 1e-12:
                    continue
                trial = current.copy()
                trial[k] = c
                score = qwk(y, apply_thresholds(p, trial))
                if np.isfinite(score) and score > local_best + 1e-12:
                    local_best = float(score)
                    local_cut = c
            if abs(local_cut - float(current[k])) > 1e-12:
                current[k] = local_cut
                best = local_best
                improved = True
        if not improved:
            break

    cuts = [float(v) for v in current]
    return cuts, float(best)


def bootstrap_ci(
    y_true: Sequence[int],
    pred: Sequence[int],
    n: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Bootstrap percentile confidence interval for QWK of ``pred``.

    Resamples rows with replacement ``n`` times using ``seed``; percentiles
    are taken over finite bootstrap QWK values. Returns a JSON-ready dict
    with the point estimate, CI bounds, alpha, n_boot, n_valid, boot mean/std.
    """
    y = _as_labels(y_true, "y_true")
    p = _as_labels(pred, "y_pred")
    if y.shape != p.shape:
        raise ValueError(f"y_true and pred length mismatch: {y.shape} vs {p.shape}")
    if y.size == 0:
        raise ValueError("y_true is empty")
    if int(n) < 1:
        raise ValueError("n must be >= 1")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    point = _finite_or_none(qwk(y, p))
    rng = np.random.default_rng(int(seed))
    m = y.size
    scores: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(int(n)):
            idx = rng.integers(0, m, size=m)
            score = qwk(y[idx], p[idx])
            if np.isfinite(score):
                scores.append(float(score))

    if scores:
        arr = np.asarray(scores, dtype=float)
        ci_low = float(np.percentile(arr, 100.0 * float(alpha) / 2.0))
        ci_high = float(np.percentile(arr, 100.0 * (1.0 - float(alpha) / 2.0)))
        boot_mean = float(arr.mean())
        boot_std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    else:
        ci_low = ci_high = boot_mean = boot_std = None

    return {
        "qwk": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": float(alpha),
        "n_boot": int(n),
        "n_valid": int(len(scores)),
        "boot_mean": boot_mean,
        "boot_std": boot_std,
        "seed": int(seed),
    }


def calibration_summary(
    y_true: Sequence[int],
    probs: Any,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Calibration diagnostics: per-class mean prob vs actual frequency + ECE.

    ``ece_top_label`` is the standard top-label expected calibration error:
    samples are binned by max predicted probability (``n_bins`` equal-width
    bins over [0, 1]); ECE = sum_b (count_b / n) * |accuracy_b - confidence_b|.
    Per-class gaps compare the mean predicted probability of class k with the
    observed frequency of class k.
    """
    y = _as_labels(y_true, "y_true")
    p = _validate_probs(probs)
    if y.shape[0] != p.shape[0]:
        raise ValueError(
            f"y_true and probs have different row counts: {y.shape[0]} vs {p.shape[0]}"
        )
    n = int(y.size)
    if n == 0:
        raise ValueError("y_true is empty")
    if int(n_bins) < 1:
        raise ValueError("n_bins must be >= 1")
    n_bins = int(n_bins)

    per_class: list[dict[str, Any]] = []
    gaps: list[float] = []
    for k in CLASSES:
        mean_prob = float(p[:, k].mean())
        actual_freq = float((y == k).mean())
        gap = abs(mean_prob - actual_freq)
        gaps.append(gap)
        per_class.append(
            {
                "class": k,
                "mean_prob": mean_prob,
                "actual_freq": actual_freq,
                "gap": float(gap),
            }
        )

    confidence = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if b == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_conf = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        gap = abs(accuracy - mean_conf)
        ece += (count / n) * gap
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": accuracy,
                "gap": float(gap),
            }
        )

    return {
        "n": n,
        "ece_top_label": float(ece),
        "n_bins": n_bins,
        "per_class": per_class,
        "mean_abs_class_gap": float(np.mean(gaps)),
        "bins": bins,
    }


def _slice_label(value: Any) -> str:
    """Human-friendly slice label (integral floats -> ints, missing sentinel)."""
    if value is None:
        return "__missing__"
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return "__missing__"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
        return str(number)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def slice_metrics(
    df: pd.DataFrame,
    y_true: Sequence[int],
    pred: Sequence[int],
    col: str,
) -> list[dict[str, Any]]:
    """Compute per-slice metrics grouped by ``df[col]``.

    Returns one dict per non-empty slice, sorted by n descending then value:
    ``column``, ``value`` (string label; missing values -> "__missing__"),
    ``n``, ``qwk`` (None when undefined), ``macro_f1``, ``accuracy``,
    ``mean_abs_error``, ``actual_mean``, ``pred_mean``,
    ``class_distribution`` (counts per class 0..4).
    """
    y = _as_labels(y_true, "y_true")
    p = _as_labels(pred, "y_pred")
    if y.shape != p.shape:
        raise ValueError(f"y_true and pred length mismatch: {y.shape} vs {p.shape}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame (the meta table)")
    if col not in df.columns:
        raise KeyError(
            f"Slice column {col!r} not found in meta table. "
            f"Available columns: {list(df.columns)}"
        )
    if len(df) != y.size:
        raise ValueError(
            f"df length ({len(df)}) does not match y_true length ({y.size})"
        )

    series = df[col].reset_index(drop=True)
    frame = pd.DataFrame(
        {
            "value": [_slice_label(v) for v in series.tolist()],
            "y": y,
            "pred": p,
        }
    )

    results: list[dict[str, Any]] = []
    for value, group in frame.groupby("value", sort=True):
        yt = group["y"].to_numpy(dtype=int)
        pt = group["pred"].to_numpy(dtype=int)
        n = int(yt.size)
        if n == 0:
            continue
        diffs = np.abs(yt - pt)
        results.append(
            {
                "column": col,
                "value": str(value),
                "n": n,
                "qwk": _finite_or_none(qwk(yt, pt)),
                "macro_f1": _finite_or_none(macro_f1(yt, pt)),
                "accuracy": float((yt == pt).mean()),
                "mean_abs_error": float(diffs.mean()),
                "actual_mean": float(yt.mean()),
                "pred_mean": float(pt.mean()),
                "class_distribution": [int(x) for x in np.bincount(yt, minlength=N_CLASSES)],
            }
        )
    results.sort(key=lambda item: (-item["n"], item["value"]))
    return results
