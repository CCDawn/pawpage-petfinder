"""Export a LightGBM 5-class booster to the ``pawpage-gbdt-v1`` JSON contract.

The exported JSON is what ``petfinder/site/js/model_engine.js`` consumes:

  { "schema": "pawpage-gbdt-v1", "is_fixture": false, "model_version": "...",
    "created": "YYYY-MM-DD", "task": "adoption_speed_5class",
    "classes": ["0","1","2","3","4"],
    "class_labels": ["Same day","1–7 days","8–30 days","31–90 days",
                     "100+ days / not adopted"],
    "feature_names": [...22 canonical names...], "n_features": 22,
    "base_score": [5 floats] or scalar 0.0,
    "trees": [ {"class": 0, "nodes": [
        {"f": int, "t": float, "l": int, "r": int, "dl": 0|1, "mt": 0|1|2}
        | {"v": float}, ... ]}, ... ] }

Conversion rules:
* Iterate ``dump_model()["tree_info"]``; the class index is
  ``tree_index % num_class``.
* Rewrite LightGBM's recursive node dicts into flat arrays (root = index 0,
  children get fresh indices, pre-order).
* Only numeric splits are supported: ``decision_type`` must be ``"<="``;
  anything else (e.g. categorical ``"=="``) raises a clear error.
* ``missing_type`` maps None/``"None"`` -> 0, Zero/``"Zero"`` -> 1,
  NaN/``"NaN"`` -> 2 (matches model_engine.js ``mt``).
* ``base_score``: LightGBM multiclass raw scores may or may not include an
  initial (boost-from-average) offset that is absent from ``dump_model()``.
  ``export_booster`` probes the booster with a few synthetic rows and derives
  the constant offset empirically; it defaults to scalar ``0.0`` when the
  tree sums already match ``booster.predict(X, raw_score=True)``. Parity is
  verified against ``booster.predict`` (raw <= 1e-5, prob <= 1e-6).

Also provides a pure-Python/NumPy implementation of the exported model
(``predict_exported``, ``softmax``) that mirrors the JavaScript engine
(including Zero / NaN missing-value handling).

CLI:
  python export_js.py --model-in model.lgb.txt --out model.json \
      [--verify-data train.csv] [--model-version ...] [--created YYYY-MM-DD] \
      [--feature-names f0,f1,...]

``--feature-names`` is only for non-canonical/test models (e.g. the 8-feature
parity test model); real 22-feature pawpage-gbdt-v1 models omit it and keep
the canonical FEATURE_NAMES check.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # running as ``ml.export_js`` or as scripts inside ml/
    from .features import FEATURE_NAMES, build_features, raw_row_to_profile
except ImportError:  # pragma: no cover - exercised when run as a script
    from features import FEATURE_NAMES, build_features, raw_row_to_profile

__all__ = [
    "SCHEMA",
    "TASK",
    "CLASSES",
    "CLASS_LABELS",
    "MISSING_TYPE_CODES",
    "convert_tree_structure",
    "convert_dump",
    "validate_model",
    "predict_exported",
    "softmax",
    "predict_proba_exported",
    "export_booster",
    "verify_parity",
    "build_parser",
    "main",
]

SCHEMA = "pawpage-gbdt-v1"
TASK = "adoption_speed_5class"
CLASSES = ["0", "1", "2", "3", "4"]
CLASS_LABELS = [
    "Same day",
    "1–7 days",
    "8–30 days",
    "31–90 days",
    "100+ days / not adopted",
]
N_CLASSES = 5

# LightGBM missing_type -> pawpage-gbdt-v1 "mt" codes.
MISSING_TYPE_CODES = {"none": 0, "zero": 1, "nan": 2}


def _missing_type_code(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"Unsupported LightGBM missing_type: {value!r}")
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "":
            return 0
        if key in MISSING_TYPE_CODES:
            return MISSING_TYPE_CODES[key]
        raise ValueError(f"Unsupported LightGBM missing_type: {value!r}")
    if isinstance(value, (int, np.integer)):
        code = int(value)
        if code in (0, 1, 2):
            return code
    raise ValueError(f"Unsupported LightGBM missing_type: {value!r}")


def convert_tree_structure(structure: Mapping[str, Any], n_features: int) -> list[dict[str, Any]]:
    """Flatten one recursive LightGBM ``tree_structure`` into a node array.

    Root becomes index 0; children receive fresh indices in pre-order.
    Leaves are ``{"v": float}``; internal nodes are
    ``{"f", "t", "l", "r", "dl", "mt"}``.
    """
    if not isinstance(structure, Mapping):
        raise ValueError("LightGBM tree_structure must be a mapping")
    nodes: list[dict[str, Any]] = []

    def walk(node: Mapping[str, Any], path: str) -> int:
        if not isinstance(node, Mapping):
            raise ValueError(f"Malformed tree node at {path}: expected a mapping")
        is_leaf = "leaf_value" in node and "split_feature" not in node
        if is_leaf:
            index = len(nodes)
            nodes.append({"v": float(node["leaf_value"])})
            return index

        decision_type = node.get("decision_type", "<=")
        if not isinstance(decision_type, str) or decision_type.strip() != "<=":
            raise ValueError(
                f"Unsupported LightGBM decision_type {decision_type!r} at {path}: only numeric "
                "splits ('<=') can be exported to pawpage-gbdt-v1 (categorical splits are not supported)."
            )
        if "split_feature" not in node or "threshold" not in node:
            raise ValueError(
                f"Malformed tree node at {path}: expected leaf_value or split_feature/threshold"
            )
        feature = int(node["split_feature"])
        if feature < 0 or feature >= n_features:
            raise ValueError(
                f"Tree split uses feature index {feature}, outside 0..{n_features - 1}"
            )
        threshold = float(node["threshold"])
        if not np.isfinite(threshold):
            raise ValueError(f"Non-finite split threshold at {path}: {node['threshold']!r}")
        if "left_child" not in node or "right_child" not in node:
            raise ValueError(f"Malformed tree node at {path}: missing left_child/right_child")

        index = len(nodes)
        nodes.append({})  # reserve slot so root is 0 and children follow in pre-order
        left_index = walk(node["left_child"], f"{path}.left_child")
        right_index = walk(node["right_child"], f"{path}.right_child")
        dl = 1 if bool(node.get("default_left", False)) else 0
        mt = _missing_type_code(node.get("missing_type", "None"))
        nodes[index] = {
            "f": feature,
            "t": threshold,
            "l": left_index,
            "r": right_index,
            "dl": dl,
            "mt": mt,
        }
        return index

    root = walk(structure, "root")
    if root != 0:  # pragma: no cover - guaranteed by construction
        raise RuntimeError("Internal error: tree root was not assigned index 0")
    return nodes


def _resolve_feature_names(
    dump: Mapping[str, Any],
    n_features: int,
    feature_names: Sequence[str] | None,
) -> list[str]:
    if feature_names is not None:
        names = [str(name) for name in feature_names]
        if len(names) != n_features:
            raise ValueError(
                f"feature_names has {len(names)} entries but the model uses {n_features} features"
            )
        if any(name.strip() == "" for name in names):
            raise ValueError("feature_names must not contain empty names")
        return names

    canonical = list(FEATURE_NAMES)
    if n_features != len(canonical):
        raise ValueError(
            f"LightGBM model has {n_features} features but the pawpage-gbdt-v1 contract expects "
            f"{len(canonical)} canonical features. Pass feature_names= explicitly for a "
            "non-canonical model (e.g. parity test models)."
        )
    dump_names = dump.get("feature_names")
    if isinstance(dump_names, (list, tuple)) and len(dump_names) == n_features:
        dump_names_list = [str(name) for name in dump_names]
        if dump_names_list != canonical:
            default_style = all(name.startswith("Column_") for name in dump_names_list)
            if not default_style:
                raise ValueError(
                    "Model feature names do not match the canonical FEATURE_NAMES: "
                    f"{dump_names_list[:5]}... Re-export with canonical names or pass feature_names=."
                )
    return canonical


def convert_dump(
    dump: Mapping[str, Any],
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert a LightGBM ``booster.dump_model()`` dict into exported trees.

    Returns ``{"trees", "feature_names", "n_features", "n_classes", "iterations"}``.
    Enforces a 5-class multiclass model because the contract is fixed to
    ``adoption_speed_5class``.
    """
    if not isinstance(dump, Mapping):
        raise ValueError("dump must be a mapping from booster.dump_model()")
    num_class = int(dump.get("num_class", 1))
    if num_class != N_CLASSES:
        raise ValueError(
            f"Expected a {N_CLASSES}-class LightGBM multiclass model (num_class={N_CLASSES}), "
            f"but dump reports num_class={num_class}. This exporter targets adoption_speed_5class only."
        )
    num_tree_per_iteration = int(dump.get("num_tree_per_iteration", num_class))
    if num_tree_per_iteration != num_class:
        raise ValueError(
            f"Expected num_tree_per_iteration == num_class ({num_class}), got {num_tree_per_iteration}"
        )

    if "max_feature_idx" in dump:
        n_features = int(dump["max_feature_idx"]) + 1
    elif dump.get("feature_names") is not None:
        n_features = len(dump["feature_names"])
    else:
        raise ValueError("dump is missing max_feature_idx and feature_names; cannot infer n_features")
    if n_features <= 0:
        raise ValueError(f"Invalid number of features in dump: {n_features}")
    names = _resolve_feature_names(dump, n_features, feature_names)

    tree_info = dump.get("tree_info")
    if not isinstance(tree_info, (list, tuple)) or len(tree_info) == 0:
        raise ValueError("dump has no tree_info entries")

    trees: list[dict[str, Any]] = []
    for position, tree in enumerate(tree_info):
        if not isinstance(tree, Mapping):
            raise ValueError(f"tree_info[{position}] is not a mapping")
        tree_index = int(tree.get("tree_index", position))
        if tree_index < 0:
            raise ValueError(f"tree_info[{position}] has negative tree_index {tree_index}")
        structure = tree.get("tree_structure")
        if structure is None:
            raise ValueError(f"tree_info[{position}] is missing tree_structure")
        nodes = convert_tree_structure(structure, n_features)
        trees.append({"class": int(tree_index % num_class), "nodes": nodes})

    if len(trees) % num_class != 0:
        raise ValueError(
            f"tree_info has {len(trees)} trees, not a multiple of num_class={num_class}"
        )
    iterations = len(trees) // num_class
    return {
        "trees": trees,
        "feature_names": names,
        "n_features": int(n_features),
        "n_classes": int(num_class),
        "iterations": int(iterations),
    }


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_iso_date(value: Any) -> bool:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        return False
    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate_model(model: Any) -> tuple[bool, list[str]]:
    """Validate an object against the pawpage-gbdt-v1 contract.

    Mirrors ``validateModel`` in site/js/model_engine.js (schema, metadata,
    classes, feature names, base_score, tree node shape, index bounds and
    cycles reachable from the root). Never raises.
    """
    errors: list[str] = []

    def is_plain_object(value: Any) -> bool:
        return isinstance(value, Mapping) and not isinstance(value, (list, tuple, str, bytes))

    def is_finite_number(value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return False
        return bool(np.isfinite(float(value)))

    def is_int_between(value: Any, lo: int, hi: int) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            return False
        return lo <= int(value) <= hi

    if not is_plain_object(model):
        return False, ["Model must be a JSON object."]

    if model.get("schema") != SCHEMA:
        errors.append(f'schema must be "{SCHEMA}".')
    if not isinstance(model.get("is_fixture"), bool):
        errors.append("is_fixture must be a boolean.")
    model_version = model.get("model_version")
    if not isinstance(model_version, str) or model_version.strip() == "":
        errors.append("model_version must be a non-empty string.")
    if not _is_iso_date(model.get("created")):
        errors.append("created must be a YYYY-MM-DD date string.")
    task = model.get("task")
    if not isinstance(task, str) or task.strip() == "":
        errors.append("task must be a non-empty string.")

    classes = model.get("classes")
    n_classes = len(classes) if isinstance(classes, (list, tuple)) else 0
    if not isinstance(classes, (list, tuple)) or n_classes == 0:
        errors.append("classes must be a non-empty array.")
    else:
        if task == TASK and n_classes != N_CLASSES:
            errors.append(f'classes must contain {N_CLASSES} entries for task "{TASK}".')
        seen: set[str] = set()
        for i, cls in enumerate(classes):
            if isinstance(cls, bool) or not isinstance(cls, (str, int, float)):
                errors.append(f"classes[{i}] must be a string or number.")
            elif str(cls) in seen:
                errors.append(f'classes[{i}] duplicates class "{cls}".')
            else:
                seen.add(str(cls))

    class_labels = model.get("class_labels")
    if not isinstance(class_labels, (list, tuple)) or len(class_labels) != n_classes:
        errors.append("class_labels must be an array with the same length as classes.")
    else:
        for i, label in enumerate(class_labels):
            if not isinstance(label, str) or label.strip() == "":
                errors.append(f"class_labels[{i}] must be a non-empty string.")

    feature_names = model.get("feature_names")
    n_features = len(feature_names) if isinstance(feature_names, (list, tuple)) else 0
    if not isinstance(feature_names, (list, tuple)) or n_features == 0:
        errors.append("feature_names must be a non-empty array.")
    else:
        seen_names: set[str] = set()
        for i, name in enumerate(feature_names):
            if not isinstance(name, str) or name.strip() == "":
                errors.append(f"feature_names[{i}] must be a non-empty string.")
            elif name in seen_names:
                errors.append(f'feature_names[{i}] duplicates feature "{name}".')
            else:
                seen_names.add(name)

    model_n_features = model.get("n_features")
    if isinstance(model_n_features, bool) or not isinstance(model_n_features, (int, np.integer)) \
            or int(model_n_features) != n_features:
        errors.append("n_features must be an integer equal to feature_names.length.")

    base = model.get("base_score")
    if is_finite_number(base):
        pass
    elif isinstance(base, (list, tuple)):
        if len(base) != n_classes:
            errors.append("base_score array must have one entry per class.")
        for i, value in enumerate(base):
            if not is_finite_number(value):
                errors.append(f"base_score[{i}] must be a finite number.")
    else:
        errors.append("base_score must be a finite number or an array of finite numbers.")

    trees = model.get("trees")
    if not isinstance(trees, (list, tuple)):
        errors.append("trees must be an array.")
    elif n_classes > 0:
        for tree_index, tree in enumerate(trees):
            prefix = f"trees[{tree_index}]"
            if not is_plain_object(tree):
                errors.append(f"{prefix} must be an object.")
                continue
            if not is_int_between(tree.get("class"), 0, n_classes - 1):
                errors.append(
                    f"{prefix}.class must be an integer class index between 0 and {n_classes - 1}."
                )
            nodes = tree.get("nodes")
            if not isinstance(nodes, (list, tuple)) or len(nodes) == 0:
                errors.append(f"{prefix}.nodes must be a non-empty array.")
                continue
            for node_index, node in enumerate(nodes):
                np_prefix = f"{prefix}.nodes[{node_index}]"
                if not is_plain_object(node):
                    errors.append(f"{np_prefix} must be an object.")
                    continue
                has_leaf = "v" in node
                has_split = any(key in node for key in ("f", "t", "l", "r"))
                if has_leaf:
                    if not is_finite_number(node.get("v")):
                        errors.append(f"{np_prefix}.v must be a finite number.")
                    if has_split:
                        errors.append(f"{np_prefix} cannot be both a leaf and an internal node.")
                    continue
                if not is_int_between(node.get("f"), 0, max(n_features - 1, -1)):
                    errors.append(
                        f"{np_prefix}.f must be a feature index between 0 and {n_features - 1}."
                    )
                if not is_finite_number(node.get("t")):
                    errors.append(f"{np_prefix}.t must be a finite number.")
                if not is_int_between(node.get("l"), 0, len(nodes) - 1):
                    errors.append(f"{np_prefix}.l must be a valid node index.")
                if not is_int_between(node.get("r"), 0, len(nodes) - 1):
                    errors.append(f"{np_prefix}.r must be a valid node index.")
                if node.get("dl") not in (0, 1) or isinstance(node.get("dl"), bool):
                    errors.append(f"{np_prefix}.dl must be 0 or 1.")
                if node.get("mt") not in (0, 1, 2) or isinstance(node.get("mt"), bool):
                    errors.append(f"{np_prefix}.mt must be 0, 1, or 2.")

            # Cycle detection over the graph reachable from the root (like JS).
            state = [0] * len(nodes)  # 0 unseen, 1 on stack, 2 done
            stack: list[tuple[int, bool]] = [(0, False)]
            while stack:
                index, exiting = stack.pop()
                if index < 0 or index >= len(nodes) or not is_plain_object(nodes[index]):
                    continue
                node = nodes[index]
                if exiting:
                    state[index] = 2
                    continue
                if state[index] == 1:
                    errors.append(f"{prefix}.nodes contains a cycle.")
                    break
                if state[index] == 2:
                    continue
                state[index] = 1
                stack.append((index, True))
                for key in ("r", "l"):
                    child = node.get(key)
                    if isinstance(child, (int, np.integer)) and not isinstance(child, bool) \
                            and 0 <= int(child) < len(nodes):
                        child = int(child)
                        if state[child] == 1:
                            errors.append(f"{prefix}.nodes contains a cycle.")
                            stack.clear()
                            break
                        if state[child] == 0:
                            stack.append((child, False))

    return len(errors) == 0, errors


def _eval_tree_vectorized(nodes: Sequence[Mapping[str, Any]], X: np.ndarray) -> np.ndarray:
    """Evaluate one flat tree for every row of X (mirrors model_engine.js)."""
    n = X.shape[0]
    out = np.zeros(n, dtype=float)
    if n == 0:
        return out
    stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n, dtype=np.intp))]
    while stack:
        index, rows = stack.pop()
        node = nodes[index]
        if "v" in node:
            out[rows] = float(node["v"])
            continue
        x = X[rows, int(node["f"])]
        isnan = np.isnan(x)
        mt = int(node["mt"])
        if mt == 1:
            is_missing = (~isnan) & (x == 0.0)
        else:
            is_missing = isnan
        left = np.zeros(rows.size, dtype=bool)
        if int(node["dl"]) == 1:
            left |= is_missing
        compare = ~is_missing
        if compare.any():
            left[compare] = x[compare] <= float(node["t"])
        left_rows = rows[left]
        right_rows = rows[~left]
        if left_rows.size:
            stack.append((int(node["l"]), left_rows))
        if right_rows.size:
            stack.append((int(node["r"]), right_rows))
    return out


def _raw_from_trees(
    trees: Sequence[Mapping[str, Any]],
    n_classes: int,
    X: np.ndarray,
) -> np.ndarray:
    raw = np.zeros((X.shape[0], n_classes), dtype=float)
    for tree in trees:
        raw[:, int(tree["class"])] += _eval_tree_vectorized(tree["nodes"], X)
    return raw


def predict_exported(model_json: Mapping[str, Any], X: Any) -> np.ndarray:
    """Pure-Python raw class scores (logits before softmax) for an export.

    ``X`` is an array-like of shape (n, n_features) or (n_features,).
    Returns a float64 ndarray of shape (n, n_classes), aligned with
    ``model_json["classes"]``. Mirrors model_engine.js ``predictRaw``.
    """
    valid, errors = validate_model(model_json)
    if not valid:
        raise ValueError(f"Invalid model: {errors[0]}")

    values = np.asarray(X, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"X must be 2-D (n, n_features); got shape {values.shape}")
    n_features = int(model_json["n_features"])
    if values.shape[1] != n_features:
        raise ValueError(
            f"X has {values.shape[1]} features but the model expects {n_features}"
        )

    n_classes = len(model_json["classes"])
    base = model_json["base_score"]
    raw = np.zeros((values.shape[0], n_classes), dtype=float)
    if isinstance(base, (list, tuple)):
        raw += np.asarray([float(v) for v in base], dtype=float)[None, :]
    else:
        raw += float(base)
    trees = model_json["trees"]
    if trees:
        raw += _raw_from_trees(trees, n_classes, values)
    return raw


def softmax(raw: Any) -> np.ndarray:
    """Numerically stable row-wise softmax (mirrors model_engine.js)."""
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"raw scores must be 1-D or 2-D; got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def predict_proba_exported(model_json: Mapping[str, Any], X: Any) -> np.ndarray:
    """Softmax probabilities for an exported model (n, n_classes)."""
    return softmax(predict_exported(model_json, X))


def _probe_matrix(n_features: int, n_probes: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    rows = [
        np.zeros(n_features, dtype=float),
        np.ones(n_features, dtype=float),
        np.full(n_features, 0.5, dtype=float),
        rng.normal(size=n_features),
        rng.normal(loc=2.0, scale=3.0, size=n_features),
        np.arange(n_features, dtype=float),
        np.full(n_features, 1e-6, dtype=float),
        np.full(n_features, 360.0, dtype=float),
    ]
    while len(rows) < max(1, int(n_probes)):
        rows.append(rng.normal(size=n_features))
    return np.vstack(rows[: max(1, int(n_probes))])


def _booster_predict(
    booster: Any,
    X: np.ndarray,
    iterations: int,
    raw_score: bool = False,
) -> np.ndarray:
    kwargs: dict[str, Any] = {"num_iteration": int(iterations)}
    if raw_score:
        kwargs["raw_score"] = True
    pred = booster.predict(X, **kwargs)
    return np.asarray(pred, dtype=float)


def _reshape_scores(pred: np.ndarray, n_rows: int, n_classes: int) -> np.ndarray:
    if pred.ndim == 1:
        if n_rows == 1 and pred.size == n_classes:
            return pred.reshape(1, n_classes)
        if pred.size == n_rows * n_classes:
            return pred.reshape(n_rows, n_classes)
    if pred.shape != (n_rows, n_classes):
        if pred.size == n_rows * n_classes:
            return pred.reshape(n_rows, n_classes)
        raise ValueError(
            f"Unexpected booster prediction shape {pred.shape}; expected ({n_rows}, {n_classes})"
        )
    return pred


def export_booster(
    booster: Any,
    model_version: str = "pawpage-lgbm-v1",
    created: str | None = None,
    is_fixture: bool = False,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export a trained 5-class LightGBM Booster to pawpage-gbdt-v1 dict.

    ``base_score`` is derived by comparing booster raw scores with the sum of
    exported tree outputs on a small deterministic probe matrix; it is 0.0
    (scalar) when they already agree, otherwise a per-class offset list.
    """
    dump = booster.dump_model()
    converted = convert_dump(dump, feature_names=feature_names)
    names = converted["feature_names"]
    n_features = converted["n_features"]
    n_classes = converted["n_classes"]
    trees = converted["trees"]
    iterations = converted["iterations"]

    probes = _probe_matrix(n_features)
    tree_raw = _raw_from_trees(trees, n_classes, probes)
    booster_raw = _reshape_scores(
        _booster_predict(booster, probes, iterations, raw_score=True),
        probes.shape[0],
        n_classes,
    )
    diff = booster_raw - tree_raw
    per_class = diff.mean(axis=0)
    residual = np.abs(diff - per_class[None, :])
    max_residual = float(residual.max()) if residual.size else 0.0
    if max_residual > 1e-5:
        raise RuntimeError(
            "Could not derive a constant base_score: booster raw scores minus exported tree sums "
            f"vary across probe rows (max deviation {max_residual:.3g}). The booster may use an "
            "unsupported feature or objective."
        )
    if float(np.abs(per_class).max()) <= 1e-9:
        base_score: float | list[float] = 0.0
    else:
        base_score = [float(v) for v in per_class]

    created_str = str(created) if created is not None else _dt.date.today().isoformat()
    model_json: dict[str, Any] = {
        "schema": SCHEMA,
        "is_fixture": bool(is_fixture),
        "model_version": str(model_version),
        "created": created_str,
        "task": TASK,
        "classes": list(CLASSES),
        "class_labels": list(CLASS_LABELS),
        "feature_names": list(names),
        "n_features": int(n_features),
        "base_score": base_score,
        "trees": trees,
    }
    valid, errors = validate_model(model_json)
    if not valid:
        raise RuntimeError(f"Exported model failed pawpage-gbdt-v1 validation: {errors[:5]}")
    return model_json


def verify_parity(
    booster: Any,
    model_json: Mapping[str, Any],
    X: Any,
    raw_tol: float = 1e-5,
    prob_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare exported-model inference with the LightGBM booster.

    Uses the same tree count as the exported model (``len(trees) //
    len(classes)`` iterations) for ``booster.predict`` so parity is not
    affected by early-stopping ``best_iteration`` defaults. Checks
    ``max |raw diff| <= raw_tol`` and ``max |prob diff| <= prob_tol``.
    """
    values = np.asarray(X, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"X must be 2-D (n, n_features); got shape {values.shape}")
    n_features = int(model_json["n_features"])
    if values.shape[1] != n_features:
        raise ValueError(
            f"X has {values.shape[1]} features but the model expects {n_features}"
        )
    n_classes = len(model_json["classes"])
    n_trees = len(model_json["trees"])
    if n_trees == 0 or n_trees % n_classes != 0:
        raise ValueError(f"Model has an unexpected number of trees ({n_trees}) for {n_classes} classes")
    iterations = n_trees // n_classes
    n_rows = values.shape[0]

    ours_raw = predict_exported(model_json, values)
    ours_prob = softmax(ours_raw)
    booster_raw = _reshape_scores(
        _booster_predict(booster, values, iterations, raw_score=True), n_rows, n_classes
    )
    booster_prob = _reshape_scores(
        _booster_predict(booster, values, iterations, raw_score=False), n_rows, n_classes
    )

    if n_rows == 0:
        raw_diff = 0.0
        prob_diff = 0.0
    else:
        raw_diff = float(np.max(np.abs(ours_raw - booster_raw)))
        prob_diff = float(np.max(np.abs(ours_prob - booster_prob)))

    return {
        "n_rows": int(n_rows),
        "n_trees": int(n_trees),
        "iterations": int(iterations),
        "raw_max_abs_diff": raw_diff,
        "prob_max_abs_diff": prob_diff,
        "raw_tolerance": float(raw_tol),
        "prob_tolerance": float(prob_tol),
        "raw_ok": bool(raw_diff <= raw_tol),
        "prob_ok": bool(prob_diff <= prob_tol),
        "ok": bool(raw_diff <= raw_tol and prob_diff <= prob_tol),
    }


def _load_verify_matrix(
    csv_path: str | Path,
    feature_names: Sequence[str],
    max_rows: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Load up to ``max_rows`` rows of features from a CSV for parity checks.

    Accepts either a feature matrix CSV that already contains the model's
    feature columns, or a raw Kaggle train.csv (canonical 22 features only).
    """
    import pandas as pd

    names = [str(n) for n in feature_names]
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Verification CSV does not exist: {path}")
    df = pd.read_csv(path, low_memory=False)
    if len(df) == 0:
        raise ValueError(f"Verification CSV is empty: {path}")
    if len(df) > int(max_rows):
        df = df.sample(n=int(max_rows), random_state=int(seed)).reset_index(drop=True)

    if all(name in df.columns for name in names):
        return df[names].astype(float).to_numpy()

    raw_columns = {"Type", "Age", "Breed1", "Gender", "State", "PhotoAmt"}
    if raw_columns.issubset(set(df.columns)):
        if names != list(FEATURE_NAMES):
            raise ValueError(
                f"{path} looks like raw Kaggle data, but the model uses non-canonical feature "
                "names; pass a CSV whose columns are the model's feature_names."
            )
        profiles = [raw_row_to_profile(record) for record in df.to_dict(orient="records")]
        rows = [build_features(profile) for profile in profiles]
        return np.asarray([[row[name] for name in names] for row in rows], dtype=float)

    missing = [name for name in names if name not in df.columns]
    raise ValueError(
        f"Verification CSV {path} has neither the model feature columns "
        f"(missing {missing[:5]}) nor raw Kaggle columns (Type, Age, Breed1, Gender, State, ...)."
    )


def _parse_feature_names(value: str | None) -> list[str] | None:
    """Parse the comma-separated ``--feature-names`` CLI option."""
    if value is None:
        return None
    names = [part.strip() for part in value.split(",")]
    if any(name == "" for name in names):
        raise ValueError(
            "--feature-names must be a comma-separated list of non-empty column names"
        )
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a LightGBM 5-class booster to the pawpage-gbdt-v1 JSON contract."
    )
    parser.add_argument("--model-in", required=True, help="LightGBM text model (model.lgb.txt).")
    parser.add_argument("--out", required=True, help="Output path for the exported JSON model.")
    parser.add_argument(
        "--verify-data",
        default=None,
        help="Optional CSV (raw Kaggle train.csv or feature matrix CSV) sampled to "
        "--verify-rows rows for a parity check against the booster.",
    )
    parser.add_argument("--verify-rows", type=int, default=200, help="Rows sampled for parity (default 200).")
    parser.add_argument("--model-version", default="pawpage-lgbm-v1", help="Value for model_version.")
    parser.add_argument("--created", default=None, help="YYYY-MM-DD (default: today).")
    parser.add_argument(
        "--feature-names",
        default=None,
        help="Comma-separated feature column names for non-canonical/test models "
        "(e.g. 'f0,f1,f2'). Leave unset for real 22-feature pawpage-gbdt-v1 models, "
        "which are checked against canonical FEATURE_NAMES.",
    )
    parser.add_argument("--is-fixture", action="store_true", help="Mark exported model as a fixture.")
    parser.add_argument("--pretty", action="store_true", help="Indent JSON (larger file).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import lightgbm as lgb
    except ImportError:
        print(
            "[export_js] lightgbm is required to read the booster; run this in the msa2 "
            "contest venv (see README.md).",
            file=sys.stderr,
        )
        return 2

    model_in = Path(args.model_in)
    if not model_in.exists():
        print(f"[export_js] model file not found: {model_in}", file=sys.stderr)
        return 2
    try:
        feature_names = _parse_feature_names(args.feature_names)
    except ValueError as exc:
        print(f"[export_js] error: {exc}", file=sys.stderr)
        return 2
    booster = lgb.Booster(model_file=str(model_in))
    try:
        model_json = export_booster(
            booster,
            model_version=args.model_version,
            created=args.created,
            is_fixture=args.is_fixture,
            feature_names=feature_names,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[export_js] error: {exc}", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.pretty:
        text = json.dumps(model_json, ensure_ascii=False, indent=2)
    else:
        text = json.dumps(model_json, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(text + "\n", encoding="utf-8")

    n_trees = len(model_json["trees"])
    iterations = n_trees // len(model_json["classes"])
    print(
        f"[export_js] wrote {out_path} ({out_path.stat().st_size:,} bytes); "
        f"features={model_json['n_features']}; trees={n_trees}; iterations={iterations}; "
        f"base_score={model_json['base_score']}"
    )

    if args.verify_data:
        X = _load_verify_matrix(
            args.verify_data,
            model_json["feature_names"],
            max_rows=args.verify_rows,
        )
        report = verify_parity(booster, model_json, X)
        print(
            f"[export_js] parity on {report['n_rows']} rows: "
            f"raw max abs diff={report['raw_max_abs_diff']:.3e} "
            f"(tol {report['raw_tolerance']:.0e}), "
            f"prob max abs diff={report['prob_max_abs_diff']:.3e} "
            f"(tol {report['prob_tolerance']:.0e}) -> {'OK' if report['ok'] else 'FAIL'}"
        )
        if not report["ok"]:
            return 1

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
