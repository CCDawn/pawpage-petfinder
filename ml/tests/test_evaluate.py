"""Tests for ml/evaluate.py and the LightGBM-free helpers in ml/train.py.

Pure Python (numpy/pandas/sklearn only); no lightgbm required.
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import evaluate as ev  # noqa: E402
import train as train_mod  # noqa: E402

CLASSES = [0, 1, 2, 3, 4]


class TestQwk(unittest.TestCase):
    def test_perfect_and_majority(self):
        y = np.array([0, 1, 2, 3, 4] * 20)
        self.assertEqual(ev.qwk(y, y), 1.0)

        imbalanced = np.array([0] * 5 + [1] * 20 + [2] * 30 + [3] * 20 + [4] * 25)
        self.assertEqual(ev.majority_class(imbalanced), 2)
        self.assertAlmostEqual(ev.majority_baseline_qwk(imbalanced), 0.0, places=12)

    def test_matches_sklearn_and_is_ordinal(self):
        rng = np.random.default_rng(3)
        y_true = rng.integers(0, 5, size=200)
        y_pred = rng.integers(0, 5, size=200)
        expected = cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=CLASSES)
        self.assertAlmostEqual(ev.qwk(y_true, y_pred), float(expected), places=12)

        y = np.array([0, 1, 2, 3, 4] * 10)
        reversed_pred = 4 - y
        self.assertLess(ev.qwk(y, reversed_pred), -0.5)

    def test_errors(self):
        self.assertTrue(math.isnan(ev.qwk([], [])))
        with self.assertRaises(ValueError):
            ev.qwk([0, 1], [0])
        with self.assertRaises(ValueError):
            ev.qwk([0, 5], [0, 1])
        with self.assertRaises(ValueError):
            ev.majority_class([])


class TestThresholds(unittest.TestCase):
    def test_apply_thresholds_semantics(self):
        identity = np.eye(5)
        pred = ev.apply_thresholds(identity, [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(pred.tolist(), [0, 1, 2, 3, 4])
        pred_low = ev.apply_thresholds(identity, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(pred_low.tolist(), [0, 0, 0, 0, 0])
        pred_high = ev.apply_thresholds(identity, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(pred_high.tolist(), [0, 1, 2, 3, 4])

        row = np.array([[0.1, 0.2, 0.3, 0.25, 0.15]])  # cum = [.1, .3, .6, .85]
        self.assertEqual(ev.apply_thresholds(row, [0.05, 0.25, 0.55, 0.9]).tolist(), [0])
        self.assertEqual(ev.apply_thresholds(row, [0.2, 0.25, 0.55, 0.9]).tolist(), [1])
        self.assertEqual(ev.apply_thresholds(row, [0.2, 0.4, 0.55, 0.9]).tolist(), [2])
        self.assertEqual(ev.apply_thresholds(row, [0.2, 0.4, 0.7, 0.9]).tolist(), [4])
        self.assertEqual(ev.apply_thresholds(row[0], [0.2, 0.4, 0.55, 0.9]).tolist(), [2])
        # Rows not summing to 1 are normalised.
        scaled = row * 2.0
        self.assertEqual(ev.apply_thresholds(scaled, [0.2, 0.4, 0.55, 0.9]).tolist(), [2])

    def test_apply_thresholds_errors(self):
        probs = np.eye(5)
        with self.assertRaises(ValueError):
            ev.apply_thresholds(probs, [0.5, 0.4, 0.6, 0.7])  # not ordered
        with self.assertRaises(ValueError):
            ev.apply_thresholds(probs, [0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            ev.apply_thresholds(probs, [0.5, 0.5, 0.5, 1.5])
        with self.assertRaises(ValueError):
            ev.apply_thresholds(np.ones((2, 4)) / 4, [0.5, 0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            ev.apply_thresholds(np.array([[float("nan")] * 5]), [0.5, 0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            ev.apply_thresholds(np.array([[1.0, -0.5, 0.5, 0.0, 0.0]]), [0.5, 0.5, 0.5, 0.5])

    def test_optimize_thresholds_recovers_separable(self):
        y = np.repeat([0, 1, 2, 3, 4], 40)
        probs = np.full((y.size, 5), 0.075)
        probs[np.arange(y.size), y] = 0.7
        cuts, best = ev.optimize_thresholds(y, probs, max_passes=3)
        self.assertEqual(len(cuts), 4)
        self.assertTrue(all(0.0 <= c <= 1.0 for c in cuts))
        self.assertTrue(all(cuts[i] <= cuts[i + 1] + 1e-12 for i in range(3)))
        self.assertGreaterEqual(best, 0.999)
        pred = ev.apply_thresholds(probs, cuts)
        self.assertAlmostEqual(ev.qwk(y, pred), best, places=12)
        self.assertEqual(pred.tolist(), y.tolist())

    def test_optimize_thresholds_improves_and_is_deterministic(self):
        rng = np.random.default_rng(11)
        n = 400
        y = rng.choice(5, size=n, p=[0.05, 0.2, 0.25, 0.22, 0.28])
        onehot = np.eye(5)[y]
        logits = onehot * 1.0 + rng.normal(scale=1.0, size=(n, 5))
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        naive = ev.qwk(y, probs.argmax(axis=1))
        cuts, best = ev.optimize_thresholds(y, probs, max_passes=2)
        self.assertGreaterEqual(best, naive - 1e-9)
        self.assertAlmostEqual(
            ev.qwk(y, ev.apply_thresholds(probs, cuts)), best, places=9
        )
        cuts2, best2 = ev.optimize_thresholds(y, probs, max_passes=2)
        self.assertEqual(cuts, cuts2)
        self.assertEqual(best, best2)
        # Custom init and validation
        cuts3, _ = ev.optimize_thresholds(y, probs, init=[0.5, 0.8, 0.9, 0.95], max_passes=1)
        self.assertEqual(len(cuts3), 4)
        with self.assertRaises(ValueError):
            ev.optimize_thresholds(y, probs, init=[0.5, 0.9, 0.8, 0.95])
        with self.assertRaises(ValueError):
            ev.optimize_thresholds(y[:10], probs)


class TestBootstrapAndCalibration(unittest.TestCase):
    def test_bootstrap_ci(self):
        y = np.array([0, 1, 2, 3, 4] * 15)
        perfect = ev.bootstrap_ci(y, y, n=30, seed=7)
        self.assertEqual(perfect["qwk"], 1.0)
        self.assertEqual(perfect["ci_low"], 1.0)
        self.assertEqual(perfect["ci_high"], 1.0)
        self.assertEqual(perfect["n_valid"], 30)

        rng = np.random.default_rng(5)
        pred = rng.integers(0, 5, size=y.size)
        result = ev.bootstrap_ci(y, pred, n=40, seed=123)
        self.assertEqual(result["seed"], 123)
        self.assertEqual(result["n_boot"], 40)
        self.assertEqual(result["n_valid"], 40)
        self.assertLessEqual(result["ci_low"], result["ci_high"])
        self.assertGreaterEqual(result["ci_low"], -1.0)
        self.assertLessEqual(result["ci_high"], 1.0)
        self.assertAlmostEqual(result["qwk"], ev.qwk(y, pred), places=12)
        again = ev.bootstrap_ci(y, pred, n=40, seed=123)
        self.assertEqual(result, again)
        json.dumps(result, allow_nan=False)

        with self.assertRaises(ValueError):
            ev.bootstrap_ci(y, pred, n=0)
        with self.assertRaises(ValueError):
            ev.bootstrap_ci(y, pred, alpha=0.0)
        with self.assertRaises(ValueError):
            ev.bootstrap_ci(y, pred[:-1], n=5)

    def test_calibration_perfect_and_uniform(self):
        y = np.repeat([0, 1, 2, 3, 4], 10)
        onehot = np.eye(5)[y]
        perfect = ev.calibration_summary(y, onehot)
        self.assertEqual(perfect["n"], 50)
        self.assertAlmostEqual(perfect["ece_top_label"], 0.0, places=12)
        self.assertAlmostEqual(perfect["mean_abs_class_gap"], 0.0, places=12)
        for entry in perfect["per_class"]:
            self.assertAlmostEqual(entry["mean_prob"], 0.2, places=12)
            self.assertAlmostEqual(entry["actual_freq"], 0.2, places=12)
            self.assertAlmostEqual(entry["gap"], 0.0, places=12)
        self.assertEqual(len(perfect["bins"]), 1)
        self.assertEqual(perfect["bins"][0]["count"], 50)
        self.assertAlmostEqual(perfect["bins"][0]["mean_confidence"], 1.0, places=12)
        self.assertAlmostEqual(perfect["bins"][0]["accuracy"], 1.0, places=12)

        y0 = np.zeros(10, dtype=int)
        uniform = np.full((10, 5), 0.2)
        report = ev.calibration_summary(y0, uniform)
        # Top-label: confidence 0.2, predicted class 0 is always correct -> gap 0.8.
        self.assertAlmostEqual(report["ece_top_label"], 0.8, places=12)
        self.assertAlmostEqual(report["per_class"][0]["mean_prob"], 0.2, places=12)
        self.assertAlmostEqual(report["per_class"][0]["actual_freq"], 1.0, places=12)
        self.assertAlmostEqual(report["per_class"][0]["gap"], 0.8, places=12)
        self.assertAlmostEqual(report["per_class"][1]["gap"], 0.2, places=12)
        self.assertAlmostEqual(report["mean_abs_class_gap"], 0.32, places=12)
        self.assertEqual(len(report["bins"]), 1)
        self.assertAlmostEqual(report["bins"][0]["accuracy"], 1.0, places=12)
        json.dumps(report, allow_nan=False)

        # wrong shape / mismatched rows / invalid values
        with self.assertRaises(ValueError):
            ev.calibration_summary(y0, uniform[:5])
        with self.assertRaises(ValueError):
            ev.calibration_summary(y0, np.full((10, 4), 0.25))
        with self.assertRaises(ValueError):
            ev.calibration_summary(y0, np.full((10, 5), 0.2) * np.nan)
        with self.assertRaises(ValueError):
            ev.calibration_summary(y0, np.full((10, 5), -0.1))


class TestClassMetricsAndSlices(unittest.TestCase):
    def test_recall_and_macro_f1(self):
        y = [0, 0, 1, 2, 3, 4]
        pred = [0, 1, 1, 2, 2, 4]
        self.assertEqual(ev.per_class_recall(y, pred), [0.5, 1.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(ev.macro_f1(y, pred), 0.6, places=12)
        self.assertEqual(ev.per_class_recall([0, 0], [0, 0]), [1.0, 0.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            ev.per_class_recall([0, 1], [0])

    def test_slice_metrics(self):
        df = pd.DataFrame({"Type": [1, 1, 1, 2, 2, None], "State": [1, 2, 3, 4, 5, 6]})
        y = [0, 1, 2, 3, 4, 0]
        pred = [0, 1, 2, 3, 3, 0]
        results = ev.slice_metrics(df, y, pred, "Type")
        self.assertEqual([row["value"] for row in results], ["1", "2", "__missing__"])
        by_value = {row["value"]: row for row in results}
        g1 = by_value["1"]
        self.assertEqual(g1["n"], 3)
        self.assertAlmostEqual(g1["qwk"], 1.0, places=12)
        self.assertAlmostEqual(g1["accuracy"], 1.0, places=12)
        self.assertEqual(g1["class_distribution"], [1, 1, 1, 0, 0])
        self.assertEqual(g1["column"], "Type")
        g2 = by_value["2"]
        self.assertEqual(g2["n"], 2)
        self.assertAlmostEqual(g2["accuracy"], 0.5, places=12)
        self.assertAlmostEqual(g2["mean_abs_error"], 0.5, places=12)
        self.assertAlmostEqual(g2["actual_mean"], 3.5, places=12)
        self.assertAlmostEqual(g2["pred_mean"], 3.0, places=12)
        g3 = by_value["__missing__"]
        self.assertEqual(g3["n"], 1)
        self.assertIsNone(g3["qwk"])
        self.assertAlmostEqual(g3["accuracy"], 1.0, places=12)
        # JSON-safe (no NaN / inf)
        json.dumps(results, allow_nan=False)

        with self.assertRaises(KeyError):
            ev.slice_metrics(df, y, pred, "NoSuchColumn")
        with self.assertRaises(ValueError):
            ev.slice_metrics(df, y[:-1], pred, "Type")
        with self.assertRaises(TypeError):
            ev.slice_metrics({"Type": [1]}, [0], [0], "Type")


class TestTrainHelpers(unittest.TestCase):
    def _separable_probs(self, y, on=0.8):
        probs = np.full((len(y), 5), (1.0 - on) / 4.0)
        probs[np.arange(len(y)), y] = on
        return probs

    def test_parser_and_params(self):
        parser = train_mod.build_parser()
        args = parser.parse_args([])
        self.assertEqual(
            args.data_dir,
            os.environ.get("PAWPAGE_DATA_DIR", "/srv/contest/arena/petfinder-ai-fur-good/data"),
        )
        self.assertEqual(args.out_dir, "artifacts")
        self.assertEqual(args.folds, 5)
        self.assertEqual(args.seed, 42)
        self.assertFalse(args.quick)
        self.assertFalse(args.tabular_only)
        self.assertEqual(args.holdout_frac, 0.0)

        custom = parser.parse_args(
            ["--data-dir", "/x", "--out-dir", "/y", "--folds", "3", "--seed", "7", "--quick", "--tabular-only"]
        )
        self.assertEqual(custom.data_dir, "/x")
        self.assertEqual(custom.out_dir, "/y")
        self.assertEqual(custom.folds, 3)
        self.assertEqual(custom.seed, 7)
        self.assertTrue(custom.quick)
        self.assertTrue(custom.tabular_only)

        params = train_mod.lgb_params(seed=42, quick=False, n_jobs=8)
        self.assertEqual(params["objective"], "multiclass")
        self.assertEqual(params["num_class"], 5)
        self.assertEqual(params["metric"], "multi_logloss")
        self.assertEqual(params["num_threads"], 8)
        self.assertEqual(params["seed"], 42)
        quick_params = train_mod.lgb_params(seed=1, quick=True, n_jobs=4)
        self.assertLess(quick_params["num_leaves"], params["num_leaves"])
        self.assertGreater(quick_params["learning_rate"], params["learning_rate"])

    def test_evaluate_oof_clean(self):
        n = 250
        y = np.tile(np.arange(5), n // 5)
        fold_ids = np.repeat(np.arange(5), n // 5)  # each fold holds all 5 classes
        probs = self._separable_probs(y)
        report = train_mod.evaluate_oof(
            y, probs, fold_ids, n_folds=5, seed=42, optimize=True, bootstrap_n=10
        )
        self.assertEqual(len(report["fold_qwk"]), 5)
        for value in report["fold_qwk"]:
            self.assertAlmostEqual(value, 1.0, places=9)
        self.assertAlmostEqual(report["qwk_mean"], 1.0, places=9)
        self.assertEqual(report["qwk_std"], 0.0)
        self.assertAlmostEqual(report["qwk_oof"], 1.0, places=9)
        self.assertAlmostEqual(report["macro_f1"], 1.0, places=9)
        self.assertEqual(report["per_class_recall"], [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(len(report["thresholds"]), 4)
        self.assertTrue(
            all(report["thresholds"][i] <= report["thresholds"][i + 1] + 1e-12 for i in range(3))
        )
        self.assertAlmostEqual(report["qwk_threshold_optimized"], 1.0, places=9)
        self.assertAlmostEqual(report["calibration_ece"], 0.2, places=9)
        self.assertEqual(report["bootstrap"]["qwk"], 1.0)
        json.dumps(report, allow_nan=False)

    def test_evaluate_oof_noisy_and_validation(self):
        rng = np.random.default_rng(21)
        n = 300
        y = rng.integers(0, 5, size=n)
        logits = rng.normal(size=(n, 5))
        logits[np.arange(n), y] += 0.8
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        fold_ids = np.arange(n) % 5
        report = train_mod.evaluate_oof(
            y, probs, fold_ids, n_folds=5, seed=42, optimize=False, bootstrap_n=15
        )
        self.assertEqual(len(report["fold_qwk"]), 5)
        self.assertTrue(math.isfinite(report["qwk_mean"]))
        self.assertTrue(math.isfinite(report["qwk_std"]))
        self.assertIsNone(report["thresholds"])
        self.assertIsNone(report["qwk_threshold_optimized"])
        self.assertEqual(len(report["per_class_recall"]), 5)
        self.assertIsNotNone(report["bootstrap"])
        json.dumps(report, allow_nan=False)

        with self.assertRaises(ValueError):
            train_mod.evaluate_oof(y, probs[:, :4], fold_ids, 5, 42, optimize=False, bootstrap_n=0)
        with self.assertRaises(ValueError):
            train_mod.evaluate_oof(y, probs, fold_ids[:-1], 5, 42, optimize=False, bootstrap_n=0)

    def test_to_jsonable(self):
        payload = {
            "int": np.int64(3),
            "float": np.float32(1.5),
            "nan": float("nan"),
            "inf": np.float64(np.inf),
            "bool": np.bool_(True),
            "arr": np.array([1, 2]),
            "nested": [np.float64(2.5), {"x": np.int32(1)}],
            "none": None,
            "str": "ok",
        }
        clean = train_mod.to_jsonable(payload)
        self.assertEqual(clean["int"], 3)
        self.assertAlmostEqual(clean["float"], 1.5, places=6)
        self.assertIsNone(clean["nan"])
        self.assertIsNone(clean["inf"])
        self.assertIs(clean["bool"], True)
        self.assertEqual(clean["arr"], [1, 2])
        self.assertEqual(clean["nested"], [2.5, {"x": 1}])
        json.dumps(clean, allow_nan=False)

    def test_build_metrics_document_matches_example(self):
        example = json.loads((ML_DIR / "metrics_example.json").read_text(encoding="utf-8"))
        # Placeholder schema expectations
        self.assertEqual(example["status"], "pending")
        self.assertEqual(example["dataset"]["classes"], 5)
        self.assertEqual(example["validation"]["baseline_majority_qwk"], 0.0)
        self.assertEqual(example["validation"]["per_class_recall"], [None] * 5)
        self.assertEqual(example["feature_sets"], [])

        y = np.tile(np.arange(5), 50)
        fold_ids = np.repeat(np.arange(5), 50)
        probs = self._separable_probs(y)
        report = train_mod.evaluate_oof(
            y, probs, fold_ids, n_folds=5, seed=42, optimize=True, bootstrap_n=5
        )
        doc = train_mod.build_metrics_document(
            model_version="test-v1",
            training_date="2026-12-21",
            n_rows=int(y.size),
            n_groups=20,
            class_counts=np.bincount(y, minlength=5),
            folds=5,
            seed=42,
            quick=False,
            tabular_only=False,
            report=report,
            majority_qwk=0.0,
            majority_pred=2,
            baseline_tabular_qwk=0.5,
            holdout_qwk=None,
            holdout_info=None,
            fold_rows=[{"fold": i, "n_train": 200, "n_valid": 50, "best_iteration": 10, "best_valid_logloss": 0.5} for i in range(5)],
            params={"objective": "multiclass", "num_class": 5, "learning_rate": 0.03},
            final_rounds=10,
        )
        self.assertEqual(set(doc.keys()), set(example.keys()))
        self.assertEqual(doc["status"], "complete")
        self.assertEqual(doc["model_version"], "test-v1")
        self.assertEqual(doc["training_date"], "2026-12-21")
        self.assertTrue(set(example["dataset"].keys()).issubset(doc["dataset"].keys()))
        self.assertTrue(set(example["validation"].keys()).issubset(doc["validation"].keys()))
        self.assertEqual(doc["dataset"]["name"], example["dataset"]["name"])
        self.assertEqual(doc["dataset"]["train_rows"], 250)
        self.assertEqual(doc["dataset"]["classes"], 5)
        self.assertEqual(doc["validation"]["scheme"], "5-fold StratifiedGroupKFold by RescuerID")
        self.assertEqual(doc["validation"]["baseline_majority_qwk"], 0.0)
        self.assertIsNone(doc["validation"]["qwk_holdout"])
        self.assertEqual(len(doc["validation"]["per_class_recall"]), 5)
        self.assertEqual(doc["validation"]["baseline_majority_class"], 2)
        self.assertIsInstance(doc["feature_sets"], list)
        self.assertEqual(len(doc["feature_sets"]), 1)
        self.assertEqual(doc["feature_sets"][0]["n_features"], 22)
        self.assertIsInstance(doc["notes"], str)
        json.dumps(doc, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
