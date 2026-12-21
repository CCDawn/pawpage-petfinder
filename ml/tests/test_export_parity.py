"""Tests for ml/export_js.py.

Pure-Python tests (tree flattening, engine semantics, validation, CSV
loading) run everywhere. The full LightGBM export + parity tests require
lightgbm and are skipped on the laptop; run this file in the msa2 contest
arena venv (lightgbm 4.7.0):

  python -I -m unittest discover -s ml/tests -v
  # or only the parity chain:
  python -I ml/tests/test_export_parity.py -v

For the LightGBM tests a 300-row, 8-feature random 5-class dataset and a
small tree model are trained, exported through export_booster() and through
the export_js CLI (--verify-data), and compared against booster.predict
(raw max abs diff <= 1e-5, probabilities <= 1e-6).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_mod  # noqa: E402
import export_js  # noqa: E402
import features as feat  # noqa: E402

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - depends on interpreter
    lgb = None
    HAS_LIGHTGBM = False


def _base_model(trees, base_score=0.0, feature_names=("a", "b", "c"), created="2026-12-21"):
    names = list(feature_names)
    return {
        "schema": export_js.SCHEMA,
        "is_fixture": False,
        "model_version": "unit-test",
        "created": created,
        "task": export_js.TASK,
        "classes": ["0", "1", "2", "3", "4"],
        "class_labels": [
            "Same day",
            "1–7 days",
            "8–30 days",
            "31–90 days",
            "100+ days / not adopted",
        ],
        "feature_names": names,
        "n_features": len(names),
        "base_score": base_score,
        "trees": trees,
    }


def _split_tree(mt=0, dl=0, threshold=0.5, feature=0, left=10.0, right=-10.0):
    return {
        "class": 0,
        "nodes": [
            {"f": feature, "t": threshold, "l": 1, "r": 2, "dl": dl, "mt": mt},
            {"v": left},
            {"v": right},
        ],
    }


class TestTreeConversion(unittest.TestCase):
    def test_flatten_structure(self):
        structure = {
            "split_feature": 1,
            "threshold": 0.5,
            "decision_type": "<=",
            "default_left": True,
            "missing_type": "Zero",
            "internal_value": 0.1,
            "left_child": {"leaf_value": -1.0, "leaf_index": 0},
            "right_child": {
                "split_feature": 0,
                "threshold": -0.25,
                "decision_type": "<=",
                "default_left": False,
                "missing_type": "NaN",
                "left_child": {"leaf_value": 2.0, "leaf_index": 1},
                "right_child": {"leaf_value": 3.0, "leaf_index": 2},
            },
        }
        nodes = export_js.convert_tree_structure(structure, n_features=3)
        self.assertEqual(
            nodes,
            [
                {"f": 1, "t": 0.5, "l": 1, "r": 2, "dl": 1, "mt": 1},
                {"v": -1.0},
                {"f": 0, "t": -0.25, "l": 3, "r": 4, "dl": 0, "mt": 2},
                {"v": 2.0},
                {"v": 3.0},
            ],
        )

    def test_missing_type_and_default_left_mapping(self):
        def leaf_split(missing_type, default_left=None):
            node = {
                "split_feature": 0,
                "threshold": 1.0,
                "decision_type": "<=",
                "missing_type": missing_type,
                "left_child": {"leaf_value": 1.0},
                "right_child": {"leaf_value": 2.0},
            }
            if default_left is not None:
                node["default_left"] = default_left
            return node

        cases = [
            (None, 0),
            ("None", 0),
            ("Zero", 1),
            ("zero", 1),
            ("NaN", 2),
            ("nan", 2),
        ]
        for raw, expected in cases:
            nodes = export_js.convert_tree_structure(leaf_split(raw, True), 1)
            self.assertEqual(nodes[0]["mt"], expected, raw)
            self.assertEqual(nodes[0]["dl"], 1)
        nodes = export_js.convert_tree_structure(leaf_split("None"), 1)
        self.assertEqual(nodes[0]["dl"], 0)  # default_left defaults to False
        with self.assertRaises(ValueError):
            export_js.convert_tree_structure(leaf_split("Infinity"), 1)

    def test_categorical_and_bad_splits_rejected(self):
        structure = {
            "split_feature": 0,
            "threshold": 2.0,
            "decision_type": "==",
            "default_left": False,
            "missing_type": "None",
            "left_child": {"leaf_value": 1.0},
            "right_child": {"leaf_value": 2.0},
        }
        with self.assertRaises(ValueError) as ctx:
            export_js.convert_tree_structure(structure, 3)
        self.assertIn("decision_type", str(ctx.exception))
        self.assertIn("categorical", str(ctx.exception).lower())

        bad_feature = dict(structure, decision_type="<=", split_feature=5)
        with self.assertRaises(ValueError):
            export_js.convert_tree_structure(bad_feature, 3)
        bad_threshold = dict(structure, decision_type="<=", threshold=float("nan"))
        with self.assertRaises(ValueError):
            export_js.convert_tree_structure(bad_threshold, 3)


class TestConvertDump(unittest.TestCase):
    def _make_dump(self, n_trees=10, n_features=3, names=None, num_class=5):
        tree_info = []
        for i in range(n_trees):
            tree_info.append(
                {
                    "tree_index": i,
                    "num_leaves": 1,
                    "tree_structure": {"leaf_value": 0.1 * i, "leaf_index": 0},
                }
            )
        dump = {
            "num_class": num_class,
            "num_tree_per_iteration": num_class,
            "max_feature_idx": n_features - 1,
            "tree_info": tree_info,
        }
        if names is not None:
            dump["feature_names"] = list(names)
        return dump

    def test_classes_and_iterations(self):
        dump = self._make_dump(n_trees=10, n_features=3, names=["a", "b", "c"])
        converted = export_js.convert_dump(dump, feature_names=["x", "y", "z"])
        self.assertEqual(converted["n_features"], 3)
        self.assertEqual(converted["n_classes"], 5)
        self.assertEqual(converted["iterations"], 2)
        self.assertEqual(converted["feature_names"], ["x", "y", "z"])
        self.assertEqual([t["class"] for t in converted["trees"]], [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        self.assertEqual(converted["trees"][0]["nodes"], [{"v": 0.0}])
        self.assertAlmostEqual(converted["trees"][9]["nodes"][0]["v"], 0.9, places=12)

    def test_feature_name_resolution(self):
        # 3-feature dump without explicit names cannot satisfy the 22-feature contract.
        dump3 = self._make_dump(n_trees=5, n_features=3, names=["a", "b", "c"])
        with self.assertRaises(ValueError):
            export_js.convert_dump(dump3)
        with self.assertRaises(ValueError):
            export_js.convert_dump(dump3, feature_names=["a", "b"])

        # 22-feature dump with canonical names works without override.
        dump22 = self._make_dump(n_trees=5, n_features=22, names=feat.FEATURE_NAMES)
        converted = export_js.convert_dump(dump22)
        self.assertEqual(converted["feature_names"], feat.FEATURE_NAMES)
        # LightGBM default Column_* names are replaced by canonical names.
        default_names = [f"Column_{i}" for i in range(22)]
        dump22_default = self._make_dump(n_trees=5, n_features=22, names=default_names)
        self.assertEqual(export_js.convert_dump(dump22_default)["feature_names"], feat.FEATURE_NAMES)
        # Non-canonical names for 22 features are rejected rather than silently remapped.
        other_names = [f"x{i}" for i in range(22)]
        dump22_other = self._make_dump(n_trees=5, n_features=22, names=other_names)
        with self.assertRaises(ValueError):
            export_js.convert_dump(dump22_other)

    def test_dump_validation_errors(self):
        with self.assertRaises(ValueError):
            export_js.convert_dump(self._make_dump(n_trees=5, num_class=1))
        with self.assertRaises(ValueError):
            export_js.convert_dump(self._make_dump(n_trees=5, num_class=3))
        with self.assertRaises(ValueError):
            export_js.convert_dump(self._make_dump(n_trees=7), feature_names=["a", "b", "c"])
        bad = self._make_dump(n_trees=5)
        bad["tree_info"][2]["tree_structure"] = None
        with self.assertRaises(ValueError):
            export_js.convert_dump(bad, feature_names=["a", "b", "c"])
        with self.assertRaises(ValueError):
            export_js.convert_dump("not a dump", feature_names=["a", "b", "c"])


class TestPredictExported(unittest.TestCase):
    def test_explicit_base_score_and_trees(self):
        trees = [
            {
                "class": 0,
                "nodes": [
                    {"f": 0, "t": 1.0, "l": 1, "r": 2, "dl": 0, "mt": 0},
                    {"v": 0.5},
                    {"v": -0.5},
                ],
            },
            {
                "class": 4,
                "nodes": [
                    {"f": 2, "t": 0.0, "l": 1, "r": 2, "dl": 1, "mt": 1},
                    {"v": 1.5},
                    {"v": -1.5},
                ],
            },
        ]
        model = _base_model(trees, base_score=[0.1, 0.2, 0.3, 0.4, 0.5])
        valid, errors = export_js.validate_model(model)
        self.assertTrue(valid, errors)

        X = np.array(
            [
                [0.5, 0.0, 0.0],
                [2.0, 0.0, 1.0],
                [2.0, 0.0, 0.0],
            ]
        )
        raw = export_js.predict_exported(model, X)
        expected = np.array(
            [
                [0.6, 0.2, 0.3, 0.4, 2.0],
                [-0.4, 0.2, 0.3, 0.4, -1.0],
                [-0.4, 0.2, 0.3, 0.4, 2.0],
            ]
        )
        np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-12)

        probs = export_js.softmax(raw)
        self.assertEqual(probs.shape, (3, 5))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-12)
        self.assertEqual(probs.argmax(axis=1).tolist(), [4, 3, 4])
        # Row 0 probability check
        row0 = np.exp(expected[0] - expected[0].max())
        np.testing.assert_allclose(probs[0], row0 / row0.sum(), atol=1e-12)
        np.testing.assert_allclose(
            export_js.predict_proba_exported(model, X), probs, atol=1e-12
        )

        # 1-D input -> one row
        raw_one = export_js.predict_exported(model, [0.5, 0.0, 0.0])
        np.testing.assert_allclose(raw_one, expected[0:1], atol=1e-12)

        # JSON round-trip keeps predictions
        parsed = json.loads(json.dumps(model, allow_nan=False))
        np.testing.assert_allclose(export_js.predict_exported(parsed, X), raw, atol=0)

        with self.assertRaises(ValueError):
            export_js.predict_exported(model, np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            export_js.predict_exported(dict(model, schema="wrong"), X)

    def test_scalar_base_and_empty_trees(self):
        model = _base_model([], base_score=0.0)
        valid, errors = export_js.validate_model(model)
        self.assertTrue(valid, errors)
        raw = export_js.predict_exported(model, np.zeros((4, 3)))
        np.testing.assert_allclose(raw, np.zeros((4, 5)))
        probs = export_js.softmax(raw)
        np.testing.assert_allclose(probs, np.full((4, 5), 0.2), atol=1e-12)

        model_scalar = _base_model(
            [
                {
                    "class": 2,
                    "nodes": [
                        {"f": 0, "t": 0.5, "l": 1, "r": 2, "dl": 0, "mt": 0},
                        {"v": 1.25},
                        {"v": -0.75},
                    ],
                }
            ],
            base_score=0.1,
        )
        raw = export_js.predict_exported(model_scalar, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        np.testing.assert_allclose(raw[:, 2], [1.35, -0.65], atol=1e-12)
        np.testing.assert_allclose(raw[:, 0], [0.1, 0.1], atol=1e-12)

    def test_missing_type_semantics_mirror_js_engine(self):
        # X values: finite left, finite right, zero, NaN, negative zero
        X = np.array([[0.25], [1.0], [0.0], [float("nan")], [-0.0]])
        expected_by_mt_dl = {
            # mt=0 (None): NaN follows dl; zero is compared normally
            (0, 0): [10.0, -10.0, 10.0, -10.0, 10.0],
            (0, 1): [10.0, -10.0, 10.0, 10.0, 10.0],
            # mt=1 (Zero): exact zero follows dl; NaN compares normally (-> right)
            (1, 0): [10.0, -10.0, -10.0, -10.0, -10.0],
            (1, 1): [10.0, -10.0, 10.0, -10.0, 10.0],
            # mt=2 (NaN): NaN follows dl; zero is compared normally
            (2, 0): [10.0, -10.0, 10.0, -10.0, 10.0],
            (2, 1): [10.0, -10.0, 10.0, 10.0, 10.0],
        }
        for (mt, dl), expected in expected_by_mt_dl.items():
            model = _base_model([_split_tree(mt=mt, dl=dl)], feature_names=["x"])
            raw = export_js.predict_exported(model, X)
            self.assertEqual(raw[:, 0].tolist(), expected, f"mt={mt} dl={dl}")

    def test_validate_model_catches_contract_violations(self):
        good_tree = _split_tree()
        model = _base_model([good_tree])
        self.assertEqual(export_js.validate_model(model), (True, []))

        self.assertFalse(export_js.validate_model("nope")[0])
        self.assertFalse(export_js.validate_model(dict(model, schema="x"))[0])
        self.assertFalse(export_js.validate_model(dict(model, is_fixture=1))[0])
        self.assertFalse(export_js.validate_model(dict(model, model_version=" "))[0])
        self.assertFalse(export_js.validate_model(dict(model, created="2026/12/21"))[0])
        self.assertFalse(export_js.validate_model(dict(model, task=""))[0])
        self.assertFalse(export_js.validate_model(dict(model, classes=["0", "1"]))[0])
        self.assertFalse(export_js.validate_model(dict(model, class_labels=["x"]))[0])
        self.assertFalse(export_js.validate_model(dict(model, feature_names=["a", "a", "b"]))[0])
        self.assertFalse(export_js.validate_model(dict(model, n_features=2))[0])
        self.assertFalse(export_js.validate_model(dict(model, base_score=[0.0] * 4))[0])
        self.assertFalse(export_js.validate_model(dict(model, base_score="0.0"))[0])

        bad_class = _base_model([dict(good_tree, **{"class": 5})])
        self.assertFalse(export_js.validate_model(bad_class)[0])
        bad_feature = _base_model(
            [
                {
                    "class": 0,
                    "nodes": [
                        {"f": 3, "t": 0.5, "l": 1, "r": 2, "dl": 0, "mt": 0},
                        {"v": 1.0},
                        {"v": 2.0},
                    ],
                }
            ]
        )
        self.assertFalse(export_js.validate_model(bad_feature)[0])
        bad_index = _base_model(
            [
                {
                    "class": 0,
                    "nodes": [
                        {"f": 0, "t": 0.5, "l": 1, "r": 9, "dl": 0, "mt": 0},
                        {"v": 1.0},
                    ],
                }
            ]
        )
        self.assertFalse(export_js.validate_model(bad_index)[0])
        bad_dl = _base_model([_split_tree(dl=2)])
        self.assertFalse(export_js.validate_model(bad_dl)[0])
        bad_mt = _base_model([_split_tree(mt=3)])
        self.assertFalse(export_js.validate_model(bad_mt)[0])
        leaf_and_split = _base_model(
            [
                {
                    "class": 0,
                    "nodes": [
                        {"f": 0, "t": 0.5, "l": 1, "r": 2, "dl": 0, "mt": 0, "v": 1.0},
                        {"v": 1.0},
                        {"v": 2.0},
                    ],
                }
            ]
        )
        self.assertFalse(export_js.validate_model(leaf_and_split)[0])
        cycle = _base_model(
            [
                {
                    "class": 0,
                    "nodes": [
                        {"f": 0, "t": 0.5, "l": 0, "r": 1, "dl": 0, "mt": 0},
                        {"v": 1.0},
                    ],
                }
            ]
        )
        valid, errors = export_js.validate_model(cycle)
        self.assertFalse(valid)
        self.assertTrue(any("cycle" in err for err in errors))


class TestVerifyDataLoading(unittest.TestCase):
    def test_feature_csv_and_raw_csv_and_errors(self):
        rng = np.random.default_rng(1)
        n = 30
        df = pd.DataFrame(
            {
                "type": rng.choice([1, 2], size=n),
                "age_months": rng.integers(0, 50, size=n),
            }
        )
        # Model with 2 custom feature names: feature CSV path.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.csv"
            df.to_csv(path, index=False)
            X = export_js._load_verify_matrix(path, ["type", "age_months"], max_rows=10)
            self.assertEqual(X.shape, (10, 2))
            self.assertTrue(np.isfinite(X).all())

            # Raw Kaggle CSV path (canonical 22 features).
            raw = pd.DataFrame(
                [
                    {
                        "PetID": f"p{i}",
                        "AdoptionSpeed": i % 5,
                        "Type": 1 if i % 2 == 0 else 2,
                        "Name": "" if i % 3 == 0 else f"Pet{i}",
                        "Age": i * 2,
                        "Breed1": 1,
                        "Breed2": 0,
                        "Gender": 1,
                        "Color1": 1,
                        "Color2": 0,
                        "Color3": 0,
                        "MaturitySize": 1,
                        "FurLength": 1,
                        "Vaccinated": 1,
                        "Dewormed": 1,
                        "Sterilized": 1,
                        "Health": 1,
                        "Quantity": 1,
                        "Fee": 10,
                        "State": 3,
                        "RescuerID": "r1",
                        "VideoAmt": 0,
                        "PhotoAmt": 2,
                        "Description": "  a dog 😺 here ",
                    }
                    for i in range(20)
                ]
            )
            raw_path = Path(tmp) / "train.csv"
            raw.to_csv(raw_path, index=False)
            X_canon = export_js._load_verify_matrix(
                raw_path, feat.FEATURE_NAMES, max_rows=200
            )
            self.assertEqual(X_canon.shape, (20, 22))
            self.assertTrue(np.isfinite(X_canon).all())
            self.assertEqual(X_canon[0, feat.FEATURE_NAMES.index("type")], 1.0)
            self.assertEqual(X_canon[0, feat.FEATURE_NAMES.index("has_name")], 0.0)
            self.assertEqual(X_canon[0, feat.FEATURE_NAMES.index("desc_words")], 4.0)

            # Raw data with non-canonical names must fail clearly.
            with self.assertRaises(ValueError):
                export_js._load_verify_matrix(raw_path, ["type", "age_months"])
            bad_path = Path(tmp) / "bad.csv"
            pd.DataFrame({"a": [1, 2]}).to_csv(bad_path, index=False)
            with self.assertRaises(ValueError):
                export_js._load_verify_matrix(bad_path, ["type", "age_months"])
            with self.assertRaises(FileNotFoundError):
                export_js._load_verify_matrix(Path(tmp) / "missing.csv", ["type"])

    def test_parse_feature_names(self):
        self.assertIsNone(export_js._parse_feature_names(None))
        self.assertEqual(export_js._parse_feature_names("f0,f1,f2"), ["f0", "f1", "f2"])
        self.assertEqual(export_js._parse_feature_names(" f0 , f1 "), ["f0", "f1"])
        self.assertEqual(export_js._parse_feature_names("type"), ["type"])
        with self.assertRaises(ValueError):
            export_js._parse_feature_names("")
        with self.assertRaises(ValueError):
            export_js._parse_feature_names("f0,,f1")
        with self.assertRaises(ValueError):
            export_js._parse_feature_names("f0,f1,")


@unittest.skipUnless(
    HAS_LIGHTGBM,
    "lightgbm not installed; run test_export_parity.py in the msa2 contest venv",
)
class TestLightGbmExportParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.n = 300
        cls.d = 8
        cls.features = [f"f{i}" for i in range(cls.d)]
        cls.X = rng.normal(size=(cls.n, cls.d)).round(3)
        cls.y = np.tile(np.arange(5), cls.n // 5)
        rng.shuffle(cls.y)
        cls.params = {
            "objective": "multiclass",
            "num_class": 5,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "lambda_l2": 0.0,
            "verbosity": -1,
            "seed": 42,
            "num_threads": 2,
        }
        dataset = lgb.Dataset(cls.X, label=cls.y, feature_name=cls.features)
        cls.booster = lgb.train(cls.params, dataset, num_boost_round=15)

    def test_export_and_verify_parity_function(self):
        model = export_js.export_booster(
            self.booster,
            model_version="parity-test",
            created="2026-12-21",
            feature_names=self.features,
        )
        valid, errors = export_js.validate_model(model)
        self.assertTrue(valid, errors)
        self.assertEqual(model["schema"], "pawpage-gbdt-v1")
        self.assertIs(model["is_fixture"], False)
        self.assertEqual(model["task"], "adoption_speed_5class")
        self.assertEqual(model["classes"], ["0", "1", "2", "3", "4"])
        self.assertEqual(
            model["class_labels"],
            ["Same day", "1–7 days", "8–30 days", "31–90 days", "100+ days / not adopted"],
        )
        self.assertEqual(model["feature_names"], self.features)
        self.assertEqual(model["n_features"], 8)
        self.assertEqual(len(model["trees"]), 15 * 5)
        self.assertEqual([t["class"] for t in model["trees"]], [i % 5 for i in range(75)])
        base = model["base_score"]
        self.assertTrue(
            (isinstance(base, (int, float)) and float(base) == 0.0)
            or (isinstance(base, list) and len(base) == 5 and all(math.isfinite(v) for v in base)),
            base,
        )

        report = export_js.verify_parity(self.booster, model, self.X)
        self.assertTrue(report["ok"], report)
        self.assertLessEqual(report["raw_max_abs_diff"], 1e-5)
        self.assertLessEqual(report["prob_max_abs_diff"], 1e-6)
        self.assertEqual(report["n_rows"], 300)
        self.assertEqual(report["iterations"], 15)
        self.assertTrue(report["raw_ok"])
        self.assertTrue(report["prob_ok"])

        # Argmax classes agree and probabilities are valid distributions.
        probs = export_js.predict_proba_exported(model, self.X)
        booster_probs = np.asarray(self.booster.predict(self.X), dtype=float)
        self.assertEqual(probs.shape, (300, 5))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(300), atol=1e-12)
        self.assertTrue(
            np.array_equal(probs.argmax(axis=1), booster_probs.argmax(axis=1))
        )

        # JSON round-trip keeps exact predictions.
        parsed = json.loads(json.dumps(model, allow_nan=False))
        np.testing.assert_allclose(
            export_js.predict_exported(parsed, self.X),
            export_js.predict_exported(model, self.X),
            atol=0,
        )

    def test_cli_export_with_verify_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model.lgb.txt"
            self.booster.save_model(str(model_path))
            csv_path = root / "features.csv"
            pd.DataFrame(self.X, columns=self.features).to_csv(csv_path, index=False)
            out_path = root / "nested" / "model.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = export_js.main(
                    [
                        "--model-in",
                        str(model_path),
                        "--out",
                        str(out_path),
                        "--verify-data",
                        str(csv_path),
                        "--verify-rows",
                        "100",
                        "--model-version",
                        "cli-test",
                        "--created",
                        "2026-12-21",
                        "--feature-names",
                        ",".join(self.features),
                    ]
                )
            self.assertEqual(rc, 0, stdout.getvalue())
            self.assertIn("parity on 100 rows", stdout.getvalue())
            self.assertIn("OK", stdout.getvalue())
            self.assertTrue(out_path.exists())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            valid, errors = export_js.validate_model(loaded)
            self.assertTrue(valid, errors)
            self.assertEqual(loaded["model_version"], "cli-test")
            self.assertEqual(loaded["created"], "2026-12-21")
            self.assertEqual(len(loaded["trees"]), 75)
            self.assertEqual(loaded["feature_names"], self.features)
            self.assertEqual(loaded["n_features"], 8)
            report = export_js.verify_parity(self.booster, loaded, self.X)
            self.assertTrue(report["ok"], report)

            # Without --feature-names the 8-feature model must be rejected by the
            # canonical 22-feature contract (error exit 2, no traceback).
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_no_names = export_js.main(
                    [
                        "--model-in",
                        str(model_path),
                        "--out",
                        str(root / "unused.json"),
                    ]
                )
            self.assertEqual(rc_no_names, 2)
            self.assertIn("22 canonical", err_buf.getvalue())
            self.assertFalse((root / "unused.json").exists())

            # Missing model path exits with code 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_missing = export_js.main(
                    ["--model-in", str(root / "nope.txt"), "--out", str(out_path)]
                )
            self.assertEqual(rc_missing, 2)

    def test_early_stopped_booster_parity(self):
        dataset = lgb.Dataset(
            self.X[:240], label=self.y[:240], feature_name=self.features, free_raw_data=False
        )
        valid = lgb.Dataset(
            self.X[240:], label=self.y[240:], reference=dataset, feature_name=self.features
        )
        booster = lgb.train(
            self.params,
            dataset,
            num_boost_round=40,
            valid_sets=[valid],
            callbacks=[lgb.early_stopping(5, verbose=False)],
        )
        model = export_js.export_booster(
            booster,
            model_version="es-test",
            created="2026-12-21",
            feature_names=self.features,
        )
        valid_ok, errors = export_js.validate_model(model)
        self.assertTrue(valid_ok, errors)
        iterations = len(model["trees"]) // 5
        self.assertGreaterEqual(iterations, 1)
        self.assertLessEqual(iterations, 40)
        report = export_js.verify_parity(booster, model, self.X)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["iterations"], iterations)
        # Saving and reloading the booster keeps parity (best_iteration handling).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "es.lgb.txt"
            booster.save_model(str(path))
            reloaded = lgb.Booster(model_file=str(path))
            reloaded_model = export_js.export_booster(
                reloaded,
                model_version="es-test",
                created="2026-12-21",
                feature_names=self.features,
            )
            reloaded_report = export_js.verify_parity(reloaded, reloaded_model, self.X)
            self.assertTrue(reloaded_report["ok"], reloaded_report)

    def test_canonical_22_features_end_to_end_with_raw_csv(self):
        rng = np.random.default_rng(19)
        n_rows = 80
        rows = []
        for i in range(n_rows):
            rows.append(
                {
                    "PetID": f"p{i}",
                    "AdoptionSpeed": i % 5,
                    "Type": 1 if i % 2 == 0 else 2,
                    "Name": "" if i % 3 == 0 else f"Pet{i}",
                    "Age": int(rng.integers(0, 60)),
                    "Breed1": int(rng.integers(1, 20)),
                    "Breed2": 0 if i % 4 == 0 else int(rng.integers(1, 20)),
                    "Gender": int(rng.integers(1, 4)),
                    "Color1": int(rng.integers(1, 6)),
                    "Color2": 0,
                    "Color3": 0,
                    "MaturitySize": int(rng.integers(0, 5)),
                    "FurLength": int(rng.integers(0, 4)),
                    "Vaccinated": int(rng.integers(1, 4)),
                    "Dewormed": int(rng.integers(1, 4)),
                    "Sterilized": int(rng.integers(1, 4)),
                    "Health": int(rng.integers(0, 4)),
                    "Quantity": int(rng.integers(1, 4)),
                    "Fee": int(rng.integers(0, 300)),
                    "State": int(rng.integers(1, 16)),
                    "RescuerID": f"r{i % 10}",
                    "VideoAmt": i % 2,
                    "PhotoAmt": int(rng.integers(0, 8)),
                    "Description": f"  Pet {i} 😺 needs a home  ",
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "data"
            raw_dir.mkdir()
            raw_csv = raw_dir / "train.csv"
            pd.DataFrame(rows).to_csv(raw_csv, index=False)

            X, y, _groups, _meta = data_mod.load_adoption_train(raw_dir, verbose=False)
            self.assertEqual(X.shape, (n_rows, 22))
            self.assertEqual(list(X.columns), feat.FEATURE_NAMES)
            X_arr = X.to_numpy(dtype=float)
            n_rounds = 6
            booster = lgb.train(
                {
                    "objective": "multiclass",
                    "num_class": 5,
                    "num_leaves": 7,
                    "learning_rate": 0.1,
                    "min_data_in_leaf": 3,
                    "feature_fraction": 1.0,
                    "bagging_fraction": 1.0,
                    "bagging_freq": 0,
                    "verbosity": -1,
                    "seed": 3,
                    "num_threads": 2,
                },
                lgb.Dataset(X_arr, label=y, feature_name=feat.FEATURE_NAMES),
                num_boost_round=n_rounds,
            )
            model = export_js.export_booster(
                booster, model_version="canon-test", created="2026-12-21"
            )
            self.assertEqual(model["feature_names"], feat.FEATURE_NAMES)
            self.assertEqual(model["n_features"], 22)
            self.assertEqual(len(model["trees"]), n_rounds * 5)
            report = export_js.verify_parity(booster, model, X_arr)
            self.assertTrue(report["ok"], report)

            model_path = root / "model.lgb.txt"
            booster.save_model(str(model_path))
            out_path = root / "model.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = export_js.main(
                    [
                        "--model-in",
                        str(model_path),
                        "--out",
                        str(out_path),
                        "--verify-data",
                        str(raw_csv),
                        "--verify-rows",
                        "60",
                        "--model-version",
                        "canon-test",
                        "--created",
                        "2026-12-21",
                    ]
                )
            self.assertEqual(rc, 0, stdout.getvalue())
            self.assertIn("parity on 60 rows", stdout.getvalue())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            valid, errors = export_js.validate_model(loaded)
            self.assertTrue(valid, errors)
            self.assertEqual(loaded["feature_names"], feat.FEATURE_NAMES)
            self.assertEqual(loaded["n_features"], 22)
            verified = export_js.verify_parity(booster, loaded, X_arr)
            self.assertTrue(verified["ok"], verified)


if __name__ == "__main__":
    unittest.main(verbosity=2)
