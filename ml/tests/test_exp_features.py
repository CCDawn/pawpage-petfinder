"""Tests for ml/exp feature builders (audit/exp1 helpers).

Pure Python (numpy/pandas/sklearn only); no lightgbm or real data needed.
"""

from __future__ import annotations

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

from exp import extra_features as ef  # noqa: E402
from exp import run_exp1  # noqa: E402


class TestSentimentFeatures(unittest.TestCase):
    def test_sentiment_table_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = {
                "documentSentiment": {"score": 0.4, "magnitude": 1.5},
                "sentences": [
                    {"text": {"content": "a"}, "sentiment": {"score": 0.5, "magnitude": 0.8}},
                    {"text": {"content": "b"}, "sentiment": {"score": -0.2, "magnitude": 0.4}},
                    {"text": {"content": "c"}, "sentiment": {"score": 0.0, "magnitude": 0.0}},
                ],
                "entities": [
                    {"name": "x", "type": "PERSON", "salience": 0.5},
                    {"name": "y", "type": "LOCATION", "salience": 0.2},
                    {"name": "z", "type": "OTHER", "salience": 0.1},
                    {"name": "w", "type": "ORGANIZATION", "salience": 0.2},
                ],
                "categories": ["/Pets"],
                "tokens": [],
                "language": "en",
            }
            (root / "p1.json").write_text(json.dumps(good), encoding="utf-8")
            (root / "p3.json").write_text("{not valid json", encoding="utf-8")
            (root / "extra.json").write_text(json.dumps(good), encoding="utf-8")

            frame, stats = ef.build_sentiment_table(["p1", "p2", "p3"], root, verbose=False)
            self.assertEqual(list(frame.columns), ef.SENT_FEATURE_NAMES)
            self.assertEqual(list(frame.index), ["p1", "p2", "p3"])

            row = frame.loc["p1"]
            self.assertEqual(row["sent_has_file"], 1.0)
            self.assertAlmostEqual(row["sent_doc_score"], 0.4, places=12)
            self.assertAlmostEqual(row["sent_doc_magnitude"], 1.5, places=12)
            self.assertEqual(row["sent_n_sentences"], 3.0)
            self.assertAlmostEqual(row["sent_sent_score_mean"], 0.1, places=12)
            self.assertAlmostEqual(row["sent_sent_score_min"], -0.2, places=12)
            self.assertAlmostEqual(row["sent_sent_score_max"], 0.5, places=12)
            self.assertAlmostEqual(
                row["sent_sent_score_std"], float(np.std([0.5, -0.2, 0.0])), places=12
            )
            self.assertAlmostEqual(row["sent_sent_mag_mean"], 0.4, places=12)
            self.assertAlmostEqual(row["sent_sent_mag_max"], 0.8, places=12)
            self.assertAlmostEqual(row["sent_sent_mag_sum"], 1.2, places=12)
            self.assertEqual(row["sent_pos_count"], 1.0)
            self.assertEqual(row["sent_neg_count"], 1.0)
            self.assertEqual(row["sent_neutral_count"], 1.0)
            self.assertAlmostEqual(row["sent_pos_frac"], 1.0 / 3.0, places=12)
            self.assertAlmostEqual(row["sent_neg_frac"], 1.0 / 3.0, places=12)
            self.assertEqual(row["sent_n_entities"], 4.0)
            self.assertEqual(row["sent_entity_person"], 1.0)
            self.assertEqual(row["sent_entity_location"], 1.0)
            self.assertEqual(row["sent_entity_other"], 1.0)
            self.assertEqual(row["sent_entity_other_type"], 1.0)
            self.assertAlmostEqual(row["sent_entity_person_frac"], 0.25, places=12)
            self.assertAlmostEqual(row["sent_entity_salience_mean"], 0.25, places=12)
            self.assertAlmostEqual(row["sent_entity_salience_max"], 0.5, places=12)
            self.assertEqual(row["sent_n_categories"], 1.0)
            self.assertEqual(row["sent_has_categories"], 1.0)
            self.assertEqual(row["sent_tokens_count"], 0.0)
            self.assertEqual(row["sent_lang_en"], 1.0)

            # Missing file and invalid JSON fall back to has_file=0 / NaN stats.
            for pid in ("p2", "p3"):
                missing = frame.loc[pid]
                self.assertEqual(missing["sent_has_file"], 0.0)
                self.assertTrue(math.isnan(missing["sent_doc_score"]))
                self.assertEqual(missing["sent_n_sentences"], 0.0)
                self.assertTrue(math.isnan(missing["sent_sent_score_mean"]))
                self.assertEqual(missing["sent_n_entities"], 0.0)

            self.assertEqual(stats["files_total"], 3)
            self.assertEqual(stats["files_not_matching_train_pet_ids"], 1)
            self.assertEqual(stats["pets_with_file"], 1)
            self.assertEqual(stats["pets_missing_file"], 2)
            self.assertEqual(stats["parse_errors"], 1)
            self.assertEqual(stats["languages_top"], {"en": 1})
            self.assertEqual(stats["entity_types_total"]["PERSON"], 1)
            self.assertEqual(stats["entity_types_total"]["ORGANIZATION"], 1)
            self.assertEqual(stats["categories_nonempty"], 1)


class TestMetadataFeatures(unittest.TestCase):
    def test_metadata_table_labels_colours_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_a = {
                "labelAnnotations": [
                    {"description": "Cat", "score": 0.9},
                    {"description": "Whiskers", "score": 0.6},
                ],
                "imagePropertiesAnnotation": {
                    "dominantColors": {
                        "colors": [
                            {"color": {"red": 255, "green": 255, "blue": 255}, "score": 0.9, "pixelFraction": 0.5},
                            {"color": {"red": 0, "green": 0, "blue": 0}, "score": 0.5, "pixelFraction": 0.5},
                        ]
                    }
                },
                "cropHintsAnnotation": {
                    "cropHints": [{"confidence": 0.8, "importanceFraction": 0.7}]
                },
            }
            img_b = {
                "labelAnnotations": [{"description": "cat", "score": 0.95}],
                "imagePropertiesAnnotation": {
                    "dominantColors": {
                        "colors": [
                            {"color": {"red": 0, "green": 0, "blue": 0}, "score": 0.4, "pixelFraction": 1.0}
                        ]
                    }
                },
                "cropHintsAnnotation": {"cropHints": []},
            }
            img_c1 = {"labelAnnotations": [{"description": "cat", "score": 0.7}]}
            (root / "petA-1.json").write_text(json.dumps(img_a), encoding="utf-8")
            (root / "petA-2.json").write_text(json.dumps(img_b), encoding="utf-8")
            (root / "petC-1.json").write_text(json.dumps(img_c1), encoding="utf-8")
            (root / "otherPet-1.json").write_text(json.dumps(img_c1), encoding="utf-8")

            frame, labels, stats = ef.build_metadata_table(
                ["petA", "petB", "petC"], root, photo_amt=[2.0, 3.0, 1.0], verbose=False
            )
            self.assertEqual(list(frame.columns), ef.META_NUMERIC_FEATURE_NAMES)
            a = frame.loc["petA"]
            self.assertEqual(a["meta_has_files"], 1.0)
            self.assertEqual(a["meta_n_files"], 2.0)
            self.assertEqual(a["meta_file_diff"], 0.0)
            self.assertEqual(a["meta_n_files_per_photo"], 1.0)
            self.assertEqual(a["meta_n_unique_labels"], 2.0)
            self.assertAlmostEqual(a["meta_labels_per_image_mean"], 1.5, places=12)
            self.assertAlmostEqual(a["meta_label_score_mean"], (0.9 + 0.6 + 0.95) / 3.0, places=12)
            self.assertAlmostEqual(a["meta_label_top_score_mean"], 0.925, places=12)
            self.assertAlmostEqual(a["meta_label_top_score_max"], 0.95, places=12)
            self.assertAlmostEqual(a["meta_label_high_frac"], 2.0 / 3.0, places=12)
            self.assertAlmostEqual(a["meta_n_colors_mean"], 1.5, places=12)
            self.assertAlmostEqual(a["meta_brightness_mean"], 0.25, places=12)
            self.assertAlmostEqual(a["meta_brightness_std"], 0.25, places=12)
            self.assertAlmostEqual(a["meta_saturation_mean"], 0.0, places=12)
            self.assertAlmostEqual(a["meta_red_mean"], 0.25, places=12)
            self.assertAlmostEqual(a["meta_green_mean"], 0.25, places=12)
            self.assertAlmostEqual(a["meta_blue_mean"], 0.25, places=12)
            self.assertAlmostEqual(a["meta_color_entropy_mean"], 0.5, places=12)
            self.assertAlmostEqual(a["meta_color_top_frac_mean"], 0.75, places=12)
            self.assertAlmostEqual(a["meta_color_top_score_mean"], 0.65, places=12)
            self.assertAlmostEqual(a["meta_crops_mean"], 0.5, places=12)
            self.assertAlmostEqual(a["meta_crop_conf_mean"], 0.8, places=12)
            self.assertAlmostEqual(a["meta_crop_conf_max"], 0.8, places=12)
            self.assertAlmostEqual(a["meta_crop_importance_mean"], 0.7, places=12)

            self.assertEqual(labels[0], {"cat": 0.95, "whiskers": 0.6})
            b = frame.loc["petB"]
            self.assertEqual(b["meta_has_files"], 0.0)
            self.assertEqual(b["meta_n_files"], 0.0)
            self.assertEqual(b["meta_file_diff"], -3.0)
            self.assertTrue(math.isnan(b["meta_brightness_mean"]))
            self.assertEqual(labels[1], {})
            c = frame.loc["petC"]
            self.assertEqual(c["meta_n_files"], 1.0)
            self.assertEqual(labels[2], {"cat": 0.7})

            self.assertEqual(stats["files_total"], 4)
            self.assertEqual(stats["files_not_matching_train_pet_ids"], 1)
            self.assertEqual(stats["pets_with_files"], 2)
            self.assertEqual(stats["pets_without_files"], 1)
            self.assertEqual(stats["images_parsed"], 3)
            self.assertEqual(stats["images_with_labels"], 3)
            self.assertEqual(stats["images_with_colors"], 2)
            self.assertEqual(stats["images_with_crops"], 1)
            self.assertEqual(stats["unique_labels"], 2)
            # Audit stats must include the parsed crop confidence/importance values.
            self.assertEqual(stats["crop_confidence"]["n"], 1)
            self.assertAlmostEqual(stats["crop_confidence"]["mean"], 0.8, places=12)
            self.assertEqual(stats["crop_importance_fraction"]["n"], 1)
            self.assertAlmostEqual(stats["crop_importance_fraction"]["mean"], 0.7, places=12)
            top = {item["label"]: item["images"] for item in stats["top_labels_by_image_count"]}
            self.assertEqual(top["cat"], 3)
            self.assertEqual(top["whiskers"], 1)
            cmp = stats["photo_amt_vs_metadata_files"]
            self.assertEqual(cmp["photo_amt_sum"], 6)
            self.assertEqual(cmp["metadata_files_for_train_pets"], 3)
            self.assertEqual(cmp["pets_equal"], 2)
            self.assertEqual(cmp["pets_different"], 1)
            self.assertAlmostEqual(cmp["mean_abs_diff"], 1.0, places=12)
            self.assertEqual(cmp["max_abs_diff"], 3.0)

    def test_select_top_labels_and_matrix(self):
        label_scores = [
            {"cat": 0.9, "dog": 0.4},
            {"cat": 0.8, "whiskers": 0.5},
            {"dog": 0.7},
            {"bird": 0.6},
        ]
        labels, counts = ef.select_top_labels(label_scores, train_indices=[0, 1, 2], k=2, min_count=1)
        self.assertEqual(labels, ["cat", "dog"])
        self.assertEqual(counts, [2, 2])
        labels2, counts2 = ef.select_top_labels(label_scores, train_indices=[0, 1, 2], k=5, min_count=2)
        self.assertEqual(labels2, ["cat", "dog"])
        self.assertEqual(counts2, [2, 2])
        mat = ef.build_label_matrix(label_scores, ["cat", "dog"])
        np.testing.assert_allclose(
            mat,
            np.array(
                [
                    [0.9, 0.4],
                    [0.8, 0.0],
                    [0.0, 0.7],
                    [0.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )
        self.assertEqual(mat.dtype, np.float32)
        self.assertEqual(ef.build_label_matrix(label_scores, []).shape, (4, 0))


class TestRescuerFeatures(unittest.TestCase):
    def test_loo_aggregates(self):
        n = 6
        groups = np.array(["r1", "r1", "r1", "r2", "r3", "r3"], dtype=object)
        data = {col: np.zeros(n, dtype=float) for col in ef.RESCUER_LOO_COLUMNS}
        data.update(
            {
                "type": np.array([1, 2, 2, 1, 2, 1], dtype=float),
                "state_code": np.array([1, 1, 2, 3, 4, 4], dtype=float),
                "has_name": np.array([1, 0, 1, 0, 1, 1], dtype=float),
                "age_months": np.array([10, 20, 30, 5, 7, 9], dtype=float),
                "fee": np.array([0, 100, 50, 0, 25, 75], dtype=float),
            }
        )
        X = pd.DataFrame(data)
        table = ef.build_rescuer_table(X, groups)
        self.assertEqual(list(table.columns), ef.RESCUER_FEATURE_NAMES)
        self.assertEqual(len(table), n)

        t = table
        np.testing.assert_allclose(t["resc_n_listings"], [3, 3, 3, 1, 2, 2])
        np.testing.assert_allclose(t["resc_n_other"], [2, 2, 2, 0, 1, 1])
        # r1 ages [10, 20, 30]
        self.assertAlmostEqual(t.loc[0, "resc_age_months_mean_loo"], 25.0, places=12)
        self.assertAlmostEqual(t.loc[0, "resc_age_months_std_loo"], math.sqrt(50.0), places=10)
        self.assertAlmostEqual(t.loc[1, "resc_age_months_mean_loo"], 20.0, places=12)
        self.assertAlmostEqual(t.loc[1, "resc_age_months_std_loo"], math.sqrt(200.0), places=10)
        self.assertAlmostEqual(t.loc[2, "resc_age_months_mean_loo"], 15.0, places=12)
        self.assertAlmostEqual(t.loc[2, "resc_age_months_std_loo"], math.sqrt(50.0), places=10)
        # r1 fees [0, 100, 50]
        self.assertAlmostEqual(t.loc[0, "resc_fee_mean_loo"], 75.0, places=12)
        self.assertAlmostEqual(t.loc[0, "resc_fee_std_loo"], math.sqrt(1250.0), places=10)
        # singleton rescuer: NaN for all LOO stats
        for col in ("resc_age_months_mean_loo", "resc_age_months_std_loo", "resc_dog_frac_loo",
                    "resc_has_name_frac_loo", "resc_same_state_frac_loo"):
            self.assertTrue(math.isnan(t.loc[3, col]), col)
        # 2-listing rescuer: mean defined, std NaN (needs >= 2 others)
        self.assertAlmostEqual(t.loc[4, "resc_age_months_mean_loo"], 9.0, places=12)
        self.assertTrue(math.isnan(t.loc[4, "resc_age_months_std_loo"]))
        # dog fraction: r1 [1,0,0], r3 [0,1]
        self.assertAlmostEqual(t.loc[0, "resc_dog_frac_loo"], 0.0, places=12)
        self.assertAlmostEqual(t.loc[1, "resc_dog_frac_loo"], 0.5, places=12)
        self.assertAlmostEqual(t.loc[4, "resc_dog_frac_loo"], 1.0, places=12)
        self.assertAlmostEqual(t.loc[5, "resc_dog_frac_loo"], 0.0, places=12)
        # has_name: r1 [1,0,1]
        self.assertAlmostEqual(t.loc[0, "resc_has_name_frac_loo"], 0.5, places=12)
        self.assertAlmostEqual(t.loc[1, "resc_has_name_frac_loo"], 1.0, places=12)
        # same state: r1 states [1,1,2] -> row0 0.5, row1 0.5, row2 0.0; r3 states [4,4] -> 1.0
        self.assertAlmostEqual(t.loc[0, "resc_same_state_frac_loo"], 0.5, places=12)
        self.assertAlmostEqual(t.loc[2, "resc_same_state_frac_loo"], 0.0, places=12)
        self.assertAlmostEqual(t.loc[4, "resc_same_state_frac_loo"], 1.0, places=12)
        self.assertAlmostEqual(t.loc[5, "resc_same_state_frac_loo"], 1.0, places=12)


class TestFoldTextSVD(unittest.TestCase):
    def test_fit_transform_shapes_determinism_and_train_only_vocab(self):
        train_texts = [
            "happy playful cat",
            "happy cat loves play",
            "playful dog",
            "dog loves happy walks",
            "cat and dog play",
            "walk dog play happy",
        ]
        valid_texts = ["happy cat", "unseenword dog"]
        model = ef.FoldTextSVD(n_components=4, max_features=50, min_df=2, seed=42)
        z_train, z_valid = model.fit_transform(train_texts, valid_texts)
        self.assertEqual(z_train.shape, (6, 4))
        self.assertEqual(z_valid.shape, (2, 4))
        self.assertEqual(z_train.dtype, np.float32)
        self.assertEqual(z_valid.dtype, np.float32)
        self.assertTrue(np.isfinite(z_train).all())
        self.assertTrue(np.isfinite(z_valid).all())
        self.assertGreater(model.vocab_size_, 0)
        self.assertEqual(model.vocab_size_, len(model.vectorizer_.vocabulary_))
        self.assertEqual(model.feature_names(), ["text_svd_00", "text_svd_01", "text_svd_02", "text_svd_03"])
        # 2-grams appearing once are removed by min_df=2; "unseenword" is not in train vocab.
        self.assertNotIn("unseenword", model.vectorizer_.vocabulary_)
        self.assertNotIn("happy playful", model.vectorizer_.vocabulary_)
        self.assertIn("happy", model.vectorizer_.vocabulary_)

        size = model.deployment_size_estimate()
        self.assertIsNotNone(size)
        self.assertEqual(size["vocab_size"], model.vocab_size_)
        self.assertEqual(size["n_components"], 4)
        self.assertGreater(size["components_float32_bytes"], 0)
        self.assertGreater(size["approx_base64_payload_bytes"], 0)

        model2 = ef.FoldTextSVD(n_components=4, max_features=50, min_df=2, seed=42)
        z_train2, z_valid2 = model2.fit_transform(train_texts, valid_texts)
        np.testing.assert_allclose(z_train, z_train2, atol=0)
        np.testing.assert_allclose(z_valid, z_valid2, atol=0)

    def test_vocabulary_comes_from_train_only(self):
        model = ef.FoldTextSVD(n_components=2, max_features=20, min_df=1, ngram_range=(1, 1), seed=1)
        z_train, z_valid = model.fit_transform(
            ["alpha beta", "alpha gamma", "beta gamma"], ["onlyinval word"]
        )
        vocab = model.vectorizer_.vocabulary_
        self.assertIn("alpha", vocab)
        self.assertNotIn("onlyinval", vocab)
        self.assertEqual(z_train.shape, (3, 2))
        self.assertEqual(z_valid.shape, (1, 2))
        np.testing.assert_allclose(z_valid, np.zeros((1, 2)), atol=1e-6)


class TestMiscHelpers(unittest.TestCase):
    def test_describe_numeric_and_scan_images(self):
        desc = ef.describe_numeric([1.0, 2.0, float("nan"), 3.0, float("inf")])
        self.assertEqual(desc["n"], 3)
        self.assertAlmostEqual(desc["mean"], 2.0, places=12)
        self.assertEqual(desc["min"], 1.0)
        self.assertEqual(desc["max"], 3.0)
        self.assertEqual(ef.describe_numeric([float("nan")]), {"n": 0})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("petA-1.jpg", "petA-2.jpg", "petB-1.png", "notes.txt"):
                (root / name).write_text("x", encoding="utf-8")
            info = ef.scan_image_files(["petA", "petB", "petC"], root)
            self.assertEqual(info["files_total"], 3)
            self.assertEqual(info["files_not_matching_train_pet_ids"], 0)
            self.assertEqual(info["counts"]["petA"], 2)
            self.assertEqual(info["counts"]["petB"], 1)

    def test_compute_metrics_json_safe(self):
        y = np.tile(np.arange(5), 40)
        fold_ids = np.repeat(np.arange(5), 40)
        probs = np.full((len(y), 5), 0.05)
        probs[np.arange(len(y)), y] = 0.8
        metrics = run_exp1.compute_metrics(y, probs, fold_ids, n_folds=5, seed=42, bootstrap_n=10)
        self.assertAlmostEqual(metrics["qwk_mean"], 1.0, places=9)
        self.assertEqual(metrics["qwk_std"], 0.0)
        self.assertEqual(metrics["per_class_recall"], [1.0] * 5)
        self.assertAlmostEqual(metrics["qwk_threshold_optimized"], 1.0, places=9)
        self.assertEqual(len(metrics["thresholds"]), 4)
        self.assertAlmostEqual(metrics["calibration_ece"], 0.2, places=9)
        self.assertEqual(len(metrics["fold_logloss"]), 5)
        self.assertEqual(sum(metrics["pred_class_distribution"]), len(y))
        json.dumps(metrics, allow_nan=False)

    def test_assemble_ablation_with_synthetic_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            vdir = out / "variants"
            vdir.mkdir()

            def write(vid, key, qwk, n_features=22, extra=None):
                metrics = {
                    "qwk_mean": qwk,
                    "qwk_std": 0.01,
                    "qwk_oof": qwk,
                    "qwk_threshold_optimized": qwk + 0.02,
                    "macro_f1": 0.25,
                    "logloss": 1.4,
                    "calibration_ece": 0.01,
                }
                obj = {
                    "variant": vid,
                    "key": key,
                    "label": vid,
                    "feature_groups": ["base"],
                    "n_features": n_features,
                    "metrics": metrics,
                    "extra_info": extra or {},
                }
                (vdir / f"{key}.json").write_text(json.dumps(obj), encoding="utf-8")

            write("A", "A_base22", 0.28)
            write(
                "B32",
                "B32_text_svd32",
                0.26,
                54,
                {"text": {"deployment_size_last_fold": {"approx_base64_payload_bytes": 100}}},
            )
            write("D", "D_metadata", 0.32, 87)
            write("H", "H_cde_no_text", 0.33, 143)
            doc = run_exp1.assemble_ablation(out)
            self.assertEqual(
                doc["order"], ["A_base22", "B32_text_svd32", "D_metadata", "H_cde_no_text"]
            )
            rec = doc["deployability"]["recommended_deployable_feature_set"]
            self.assertEqual(rec["key"], "A_base22")
            self.assertEqual(rec["research_best"]["key"], "H_cde_no_text")
            self.assertAlmostEqual(
                doc["incremental_vs_A"]["D_metadata"]["delta_vs_A"]["qwk_mean"], 0.04, places=12
            )
            self.assertEqual(doc["incremental_vs_A"]["A_base22"]["delta_vs_A"]["qwk_mean"], 0.0)
            self.assertIn("payload_estimate", doc["deployability"]["B32_text_svd32"])
            saved = json.loads((out / "ablation.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["order"], doc["order"])

    def test_parse_multiclass_helpers(self):
        # feature_names / label formatting smoke checks
        self.assertTrue(len(ef.SENT_FEATURE_NAMES) >= 25)
        self.assertEqual(len(ef.SENT_FEATURE_NAMES), len(set(ef.SENT_FEATURE_NAMES)))
        self.assertEqual(len(ef.META_NUMERIC_FEATURE_NAMES), len(set(ef.META_NUMERIC_FEATURE_NAMES)))
        self.assertEqual(len(ef.RESCUER_FEATURE_NAMES), len(set(ef.RESCUER_FEATURE_NAMES)))
        self.assertEqual(len(ef.RESCUER_FEATURE_NAMES), 2 + 2 * len(ef.RESCUER_LOO_COLUMNS) + 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
