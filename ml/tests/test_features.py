"""Tests for ml/features.py and ml/data.py (pure Python, no lightgbm).

Run from anywhere with:
  python -I -m unittest discover -s ml/tests -v
or:
  python -I ml/tests/test_features.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_mod  # noqa: E402
import features as feat  # noqa: E402

EXPECTED_FEATURE_NAMES = [
    "type",
    "age_months",
    "age_log1p",
    "age_is_unknown",
    "gender",
    "breed_count",
    "color_count",
    "maturity_size",
    "fur_length",
    "vaccinated",
    "dewormed",
    "sterilized",
    "health",
    "quantity",
    "fee",
    "state_code",
    "video_amt",
    "photo_amt",
    "has_name",
    "name_len",
    "desc_len",
    "desc_words",
]


class TestFeatureContract(unittest.TestCase):
    def test_feature_names_order_and_uniqueness(self):
        self.assertEqual(feat.FEATURE_NAMES, EXPECTED_FEATURE_NAMES)
        self.assertEqual(len(feat.FEATURE_NAMES), 22)
        self.assertEqual(len(set(feat.FEATURE_NAMES)), 22)

    def test_profile_defaults_mirror_site(self):
        expected = {
            "pet_type": "dog",
            "name": "",
            "age_months": 0,
            "gender": 3,
            "breed1": "",
            "breed2": "",
            "color1": "",
            "color2": "",
            "color3": "",
            "maturity_size": 0,
            "fur_length": 0,
            "vaccinated": 3,
            "dewormed": 3,
            "sterilized": 3,
            "health": 0,
            "quantity": 1,
            "fee": 0,
            "state_code": 0,
            "video_amt": 0,
            "photo_amt": 0,
            "description": "",
        }
        self.assertEqual(dict(feat.PROFILE_DEFAULTS), expected)
        self.assertEqual(
            feat.PROFILE_LIMITS,
            {
                "name": 80,
                "breed": 80,
                "color": 60,
                "description": 5000,
                "ageMonthsMax": 360,
                "stateCodeMax": 20,
            },
        )

    def test_defaults_and_tolerance(self):
        # Missing pet_type -> type 0 (mirrors buildFeatures in features.js,
        # which does not merge PROFILE_DEFAULTS).
        expected_defaults = {
            "type": 0.0,
            "age_months": 0.0,
            "age_log1p": 0.0,
            "age_is_unknown": 1.0,
            "gender": 3.0,
            "breed_count": 0.0,
            "color_count": 0.0,
            "maturity_size": 0.0,
            "fur_length": 0.0,
            "vaccinated": 3.0,
            "dewormed": 3.0,
            "sterilized": 3.0,
            "health": 0.0,
            "quantity": 1.0,
            "fee": 0.0,
            "state_code": 0.0,
            "video_amt": 0.0,
            "photo_amt": 0.0,
            "has_name": 0.0,
            "name_len": 0.0,
            "desc_len": 0.0,
            "desc_words": 0.0,
        }
        for empty in ({}, None, ["not", "a", "profile"], "nope"):
            built = feat.build_features(empty)
            self.assertEqual(list(built.keys()), feat.FEATURE_NAMES)
            self.assertEqual(built, expected_defaults)

        # All-None / empty-string fields fall back to the same defaults
        # (except pet_type which is '' -> type 0).
        none_profile = {key: None for key in feat.PROFILE_DEFAULTS}
        built = feat.build_features(none_profile)
        self.assertEqual(built, expected_defaults)

    def test_outputs_are_finite_floats(self):
        profile = {
            "pet_type": "dog",
            "name": "Buddy",
            "age_months": 12,
            "gender": 1,
            "breed1": "Mixed",
            "color1": "Brown",
            "maturity_size": 2,
            "fur_length": 1,
            "vaccinated": 1,
            "dewormed": 1,
            "sterilized": 1,
            "health": 1,
            "quantity": 1,
            "fee": 50,
            "state_code": 4,
            "video_amt": 1,
            "photo_amt": 3,
            "description": "A friendly dog.",
        }
        built = feat.build_features(profile)
        self.assertEqual(list(built.keys()), feat.FEATURE_NAMES)
        for name, value in built.items():
            self.assertIsInstance(value, float, name)
            self.assertTrue(math.isfinite(value), name)

        messy = dict(profile)
        messy.update(
            {
                "age_months": float("nan"),
                "gender": float("inf"),
                "fee": float("-inf"),
                "maturity_size": "abc",
                "video_amt": None,
                "quantity": float("nan"),
                "description": float("nan"),
                "name": float("nan"),
                "colors": [1, 2],
            }
        )
        built = feat.build_features(messy)
        for name, value in built.items():
            self.assertIsInstance(value, float, name)
            self.assertTrue(math.isfinite(value), name)
        self.assertEqual(built["age_months"], 0.0)
        self.assertEqual(built["age_is_unknown"], 1.0)
        self.assertEqual(built["gender"], 3.0)
        self.assertEqual(built["fee"], 0.0)
        self.assertEqual(built["maturity_size"], 0.0)
        self.assertEqual(built["quantity"], 1.0)
        self.assertEqual(built["has_name"], 0.0)
        json.dumps(built, allow_nan=False)

    def test_full_profile_formula(self):
        profile = {
            "pet_type": " cat ",
            "name": "Mochi",
            "age_months": 18,
            "gender": 2,
            "breed1": "Persian",
            "breed2": "",
            "color1": "White",
            "color2": "Cream",
            "color3": "",
            "maturity_size": 2,
            "fur_length": 2,
            "vaccinated": 1,
            "dewormed": 1,
            "sterilized": 2,
            "health": 1,
            "quantity": 2,
            "fee": 75.5,
            "state_code": 14,
            "video_amt": 1,
            "photo_amt": 5,
            "description": "  Sweet   cat\nwith 猫 charm",
        }
        built = feat.build_features(profile)
        self.assertEqual(built["type"], 2.0)
        self.assertEqual(built["age_months"], 18.0)
        self.assertAlmostEqual(built["age_log1p"], math.log(19.0), places=12)
        self.assertEqual(built["age_is_unknown"], 0.0)
        self.assertEqual(built["gender"], 2.0)
        self.assertEqual(built["breed_count"], 1.0)
        self.assertEqual(built["color_count"], 2.0)
        self.assertEqual(built["maturity_size"], 2.0)
        self.assertEqual(built["fur_length"], 2.0)
        self.assertEqual(built["vaccinated"], 1.0)
        self.assertEqual(built["dewormed"], 1.0)
        self.assertEqual(built["sterilized"], 2.0)
        self.assertEqual(built["health"], 1.0)
        self.assertEqual(built["quantity"], 2.0)
        self.assertEqual(built["fee"], 75.5)
        self.assertEqual(built["state_code"], 14.0)
        self.assertEqual(built["video_amt"], 1.0)
        self.assertEqual(built["photo_amt"], 5.0)
        self.assertEqual(built["has_name"], 1.0)
        self.assertEqual(built["name_len"], 5.0)
        trimmed_desc = "Sweet   cat\nwith 猫 charm"
        self.assertEqual(built["desc_len"], float(len(trimmed_desc)))
        self.assertEqual(built["desc_words"], 5.0)
        self.assertEqual(
            built,
            {
                "type": 2.0,
                "age_months": 18.0,
                "age_log1p": math.log(19.0),
                "age_is_unknown": 0.0,
                "gender": 2.0,
                "breed_count": 1.0,
                "color_count": 2.0,
                "maturity_size": 2.0,
                "fur_length": 2.0,
                "vaccinated": 1.0,
                "dewormed": 1.0,
                "sterilized": 2.0,
                "health": 1.0,
                "quantity": 2.0,
                "fee": 75.5,
                "state_code": 14.0,
                "video_amt": 1.0,
                "photo_amt": 5.0,
                "has_name": 1.0,
                "name_len": 5.0,
                "desc_len": float(len(trimmed_desc)),
                "desc_words": 5.0,
            },
        )

    def test_pet_type_mapping(self):
        self.assertEqual(feat.build_features({"pet_type": "dog"})["type"], 1.0)
        self.assertEqual(feat.build_features({"pet_type": "DOG"})["type"], 1.0)
        self.assertEqual(feat.build_features({"pet_type": "  Cat "})["type"], 2.0)
        self.assertEqual(feat.build_features({"pet_type": "rabbit"})["type"], 0.0)
        self.assertEqual(feat.build_features({"pet_type": ""})["type"], 0.0)
        self.assertEqual(feat.build_features({"pet_type": None})["type"], 0.0)

    def test_age_rules(self):
        f = feat.build_features
        self.assertEqual(f({"age_months": 0})["age_months"], 0.0)
        self.assertEqual(f({"age_months": 0})["age_is_unknown"], 1.0)
        self.assertEqual(f({"age_months": -5})["age_months"], 0.0)
        self.assertEqual(f({"age_months": -5})["age_is_unknown"], 1.0)
        self.assertEqual(f({"age_months": 500})["age_months"], 360.0)
        self.assertEqual(f({"age_months": 500})["age_is_unknown"], 0.0)
        self.assertAlmostEqual(f({"age_months": 500})["age_log1p"], math.log(361.0), places=12)
        self.assertEqual(f({"age_months": 2.5})["age_months"], 2.5)
        self.assertEqual(f({"age_months": "24"})["age_months"], 24.0)
        self.assertEqual(f({"age_months": "abc"})["age_months"], 0.0)
        self.assertEqual(f({"age_months": 1})["age_is_unknown"], 0.0)

    def test_enum_clamp_and_quantity_rules(self):
        f = feat.build_features
        for key in ("gender", "vaccinated", "dewormed", "sterilized"):
            fallback = 3.0
            self.assertEqual(f({key: 1})[key], 1.0)
            self.assertEqual(f({key: 2})[key], 2.0)
            self.assertEqual(f({key: 3})[key], 3.0)
            self.assertEqual(f({key: "2"})[key], 2.0)
            self.assertEqual(f({key: 0})[key], fallback)
            self.assertEqual(f({key: 4})[key], fallback)
            self.assertEqual(f({key: 1.5})[key], fallback)
            self.assertEqual(f({key: "abc"})[key], fallback)
            self.assertEqual(f({key: None})[key], fallback)

        self.assertEqual(f({"maturity_size": 4.9})["maturity_size"], 4.0)
        self.assertEqual(f({"maturity_size": 2.9})["maturity_size"], 2.0)
        self.assertEqual(f({"maturity_size": 9})["maturity_size"], 4.0)
        self.assertEqual(f({"maturity_size": -1})["maturity_size"], 0.0)
        self.assertEqual(f({"fur_length": 9})["fur_length"], 3.0)
        self.assertEqual(f({"fur_length": "1"})["fur_length"], 1.0)
        self.assertEqual(f({"health": 2})["health"], 2.0)
        self.assertEqual(f({"health": 9})["health"], 3.0)
        self.assertEqual(f({"health": -1})["health"], 0.0)

        self.assertEqual(f({"quantity": 0})["quantity"], 1.0)
        self.assertEqual(f({"quantity": -3})["quantity"], 1.0)
        self.assertEqual(f({"quantity": 2.9})["quantity"], 2.0)
        self.assertEqual(f({"quantity": "3"})["quantity"], 3.0)
        self.assertEqual(f({"quantity": "abc"})["quantity"], 1.0)

        self.assertEqual(f({"fee": -5})["fee"], 0.0)
        self.assertEqual(f({"fee": "12.5"})["fee"], 12.5)
        self.assertEqual(f({"fee": 0})["fee"], 0.0)
        self.assertEqual(f({"fee": None})["fee"], 0.0)
        self.assertEqual(f({"fee": "abc"})["fee"], 0.0)

        self.assertEqual(f({"state_code": 25})["state_code"], 20.0)
        self.assertEqual(f({"state_code": 5.9})["state_code"], 5.0)
        self.assertEqual(f({"state_code": -1})["state_code"], 0.0)
        self.assertEqual(f({"state_code": None})["state_code"], 0.0)

        self.assertEqual(f({"video_amt": -1})["video_amt"], 0.0)
        self.assertEqual(f({"video_amt": 2.9})["video_amt"], 2.0)
        self.assertEqual(f({"video_amt": "3"})["video_amt"], 3.0)
        self.assertEqual(f({"photo_amt": 0})["photo_amt"], 0.0)
        self.assertEqual(f({"photo_amt": 4.7})["photo_amt"], 4.0)
        self.assertEqual(f({"photo_amt": None})["photo_amt"], 0.0)

    def test_counts_and_text_rules(self):
        f = feat.build_features

        self.assertEqual(f({"breed1": "A", "breed2": "B"})["breed_count"], 2.0)
        self.assertEqual(f({"breed1": " A ", "breed2": "   "})["breed_count"], 1.0)
        self.assertEqual(f({"breed1": "", "breed2": ""})["breed_count"], 0.0)

        self.assertEqual(
            f({"color1": "a", "color2": "b", "color3": "c"})["color_count"], 3.0
        )
        self.assertEqual(
            f({"color1": " a ", "color2": "", "color3": "c"})["color_count"], 2.0
        )
        self.assertEqual(f({"color1": " ", "color2": None})["color_count"], 0.0)

        # Unicode code point counting (mirrors [...text].length).
        emoji_name = f({"name": "  🐶Max  "})
        self.assertEqual(emoji_name["has_name"], 1.0)
        self.assertEqual(emoji_name["name_len"], 4.0)  # 🐶 + M + a + x
        self.assertEqual(f({"name": " 猫猫 "})["name_len"], 2.0)
        self.assertEqual(f({"name": "   "})["has_name"], 0.0)
        self.assertEqual(f({"name": "   "})["name_len"], 0.0)

        desc = f({"description": "  Hi  there\t🐶\n"})
        self.assertEqual(desc["desc_len"], float(len("Hi  there\t🐶")))
        self.assertEqual(desc["desc_words"], 3.0)

        # JS whitespace includes NBSP and BOM (U+FEFF).
        ws_desc = f({"description": "\ufeff  hi \u00a0"})
        self.assertEqual(ws_desc["desc_len"], 2.0)
        self.assertEqual(ws_desc["desc_words"], 1.0)
        words_desc = f({"description": "one\u00a0two\nthree   four"})
        self.assertEqual(words_desc["desc_words"], 4.0)
        self.assertEqual(f({"description": "   \u00a0 \ufeff "})["desc_words"], 0.0)
        self.assertEqual(f({"description": "   \u00a0 \ufeff "})["desc_len"], 0.0)

    def test_feature_vector(self):
        profile = {"pet_type": "dog", "age_months": 24, "description": "one two", "photo_amt": 3}
        built = feat.build_features(profile)
        vector = feat.feature_vector(profile)
        self.assertEqual(len(vector), 22)
        self.assertEqual(vector, [built[name] for name in feat.FEATURE_NAMES])
        self.assertTrue(all(isinstance(v, float) for v in vector))
        self.assertEqual(feat.feature_vector(profile, ["desc_words", "type", "photo_amt"]), [2.0, 1.0, 3.0])
        with self.assertRaises(ValueError):
            feat.feature_vector(profile, ["type", "not_a_feature"])
        with self.assertRaises(TypeError):
            feat.feature_vector(profile, "type")


class TestRawRowToProfile(unittest.TestCase):
    def _row(self, **overrides):
        row = {
            "PetID": "abc123-1",
            "AdoptionSpeed": 2,
            "Type": 1,
            "Name": "  Buddy  ",
            "Age": 12,
            "Breed1": 307,
            "Breed2": 0,
            "Gender": 1,
            "Color1": 1,
            "Color2": 0,
            "Color3": 0,
            "MaturitySize": 1,
            "FurLength": 1,
            "Vaccinated": 2,
            "Dewormed": 2,
            "Sterilized": 3,
            "Health": 1,
            "Quantity": 1,
            "Fee": 0,
            "State": 4,
            "RescuerID": "r1",
            "VideoAmt": 0,
            "PhotoAmt": 3,
            "Description": "  Friendly dog.  ",
        }
        row.update(overrides)
        return row

    def test_basic_mapping(self):
        row = self._row()
        profile = feat.raw_row_to_profile(row)
        self.assertEqual(set(profile.keys()), set(feat.PROFILE_DEFAULTS.keys()))
        self.assertEqual(profile["pet_type"], "dog")
        self.assertEqual(profile["name"], "  Buddy  ")  # raw text preserved
        self.assertEqual(profile["description"], "  Friendly dog.  ")
        self.assertEqual(profile["age_months"], 12.0)
        self.assertEqual(profile["gender"], 1.0)
        self.assertEqual(profile["breed1"], "307")
        self.assertEqual(profile["breed2"], "")
        self.assertEqual(profile["color1"], "1")
        self.assertEqual(profile["color2"], "")
        self.assertEqual(profile["color3"], "")
        self.assertEqual(profile["state_code"], 4.0)
        self.assertEqual(profile["photo_amt"], 3.0)
        self.assertEqual(profile["video_amt"], 0.0)

        built = feat.build_features(profile)
        self.assertEqual(built["type"], 1.0)
        self.assertEqual(built["age_months"], 12.0)
        self.assertAlmostEqual(built["age_log1p"], math.log(13.0), places=12)
        self.assertEqual(built["age_is_unknown"], 0.0)
        self.assertEqual(built["breed_count"], 1.0)
        self.assertEqual(built["color_count"], 1.0)
        self.assertEqual(built["has_name"], 1.0)
        self.assertEqual(built["name_len"], 5.0)
        self.assertEqual(built["desc_len"], float(len("Friendly dog.")))
        self.assertEqual(built["desc_words"], 2.0)

    def test_cat_and_presence_variants(self):
        row = self._row(
            Type=2,
            Breed1=0,
            Breed2=5,
            Color1="White",
            Color2="0",
            Color3="  ",
            Name=float("nan"),
            Description=None,
            Age=float("nan"),
        )
        profile = feat.raw_row_to_profile(row)
        self.assertEqual(profile["pet_type"], "cat")
        self.assertEqual(profile["name"], "")
        self.assertEqual(profile["description"], "")
        self.assertEqual(profile["age_months"], 0)  # default fallback
        self.assertEqual(profile["breed1"], "")
        self.assertNotEqual(profile["breed2"], "")
        self.assertNotEqual(profile["color1"], "")
        self.assertEqual(profile["color2"], "")
        self.assertEqual(profile["color3"], "")
        built = feat.build_features(profile)
        self.assertEqual(built["type"], 2.0)
        self.assertEqual(built["age_months"], 0.0)
        self.assertEqual(built["age_is_unknown"], 1.0)
        self.assertEqual(built["breed_count"], 1.0)
        self.assertEqual(built["color_count"], 1.0)
        self.assertEqual(built["has_name"], 0.0)
        self.assertEqual(built["name_len"], 0.0)
        self.assertEqual(built["desc_len"], 0.0)
        self.assertEqual(built["desc_words"], 0.0)

    def test_numeric_strings_and_missing_columns(self):
        row = self._row(
            Age="24",
            Gender="2",
            Fee="12.5",
            State="5",
            Quantity="2",
            Vaccinated="1",
            Name=" 猫猫 ",
            Description="  un deux trois ",
        )
        profile = feat.raw_row_to_profile(row)
        built = feat.build_features(profile)
        self.assertEqual(built["age_months"], 24.0)
        self.assertEqual(built["gender"], 2.0)
        self.assertEqual(built["fee"], 12.5)
        self.assertEqual(built["state_code"], 5.0)
        self.assertEqual(built["quantity"], 2.0)
        self.assertEqual(built["vaccinated"], 1.0)
        self.assertEqual(built["name_len"], 2.0)
        self.assertEqual(built["desc_words"], 3.0)

        # Sparse dict: missing keys fall back cleanly, unknown Type -> 0.
        sparse = feat.raw_row_to_profile({"Type": 9, "PetID": "x"})
        self.assertEqual(sparse["pet_type"], "")
        built_sparse = feat.build_features(sparse)
        self.assertEqual(built_sparse["type"], 0.0)
        self.assertEqual(built_sparse, feat.build_features({}))

        # String pet_type already in profile form is accepted too.
        self.assertEqual(feat.raw_row_to_profile({"Type": "cat"})["pet_type"], "cat")


class TestDataLoader(unittest.TestCase):
    def _write_train_csv(self, path: Path, n_valid: int = 30) -> None:
        import pandas as pd

        rows = []
        for i in range(n_valid):
            rows.append(
                {
                    "PetID": f"pet-{i}",
                    "AdoptionSpeed": i % 5,
                    "Type": 1 if i % 2 == 0 else 2,
                    "Name": "" if i % 4 == 0 else f"Pet{i}",
                    "Age": 0 if i % 7 == 0 else (i % 36) + 1,
                    "Breed1": 100 + (i % 5),
                    "Breed2": 0 if i % 3 == 0 else 200,
                    "Gender": (i % 3) + 1,
                    "Color1": 1,
                    "Color2": 0 if i % 2 == 0 else 2,
                    "Color3": 0,
                    "MaturitySize": i % 5,
                    "FurLength": i % 4,
                    "Vaccinated": (i % 3) + 1,
                    "Dewormed": (i % 3) + 1,
                    "Sterilized": (i % 3) + 1,
                    "Health": i % 4,
                    "Quantity": (i % 3) + 1,
                    "Fee": 0 if i % 2 == 0 else 50 * (i % 4),
                    "State": (i % 15) + 1,
                    "RescuerID": f"rescuer-{i % 9}",
                    "VideoAmt": i % 2,
                    "PhotoAmt": i % 6,
                    "Description": f"  Cat {i} 😺 description  " if i % 2 else f"Dog {i} text",
                }
            )
        # Two invalid rows that must be filtered out.
        invalid = dict(rows[0])
        invalid.update({"PetID": "bad-1", "AdoptionSpeed": 9, "RescuerID": "rescuer-x"})
        rows.append(invalid)
        bad_blank = dict(rows[1])
        bad_blank.update({"PetID": "bad-2", "AdoptionSpeed": None, "RescuerID": "rescuer-y"})
        rows.append(bad_blank)
        pd.DataFrame(rows).to_csv(path, index=False)

    def test_find_train_csv_nested_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "petfinder-adoption-prediction" / "train"
            nested.mkdir(parents=True)
            target = nested / "train.csv"
            target.write_text("PetID,AdoptionSpeed,RescuerID\n1,2,r1\n", encoding="utf-8")
            self.assertEqual(data_mod.find_train_csv(root).resolve(), target.resolve())
            # Direct file path is accepted too.
            self.assertEqual(data_mod.find_train_csv(target).resolve(), target.resolve())

    def test_find_train_csv_skips_pawpularity_train(self):
        # Real arena layout: a shallow pawpularity train.csv without
        # AdoptionSpeed/RescuerID must be skipped in favour of the adoption
        # train.csv even though it is deeper.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shallow = root / "petfinder-pawpularity-score" / "train.csv"
            shallow.parent.mkdir(parents=True)
            shallow.write_text(
                "Id,Pawpularity,Subject Focus,Eyes,Face,Near,Action,Accessory,"
                "Group,Collage,Human,Info,Blur\n0008c5398-1,25.0,1,1,1,1,0,0,0,0,0,0,0\n",
                encoding="utf-8",
            )
            good = root / "petfinder-adoption-prediction" / "train" / "train.csv"
            good.parent.mkdir(parents=True)
            good.write_text(
                "PetID,AdoptionSpeed,RescuerID,Type,Age\n1,2,r1,1,12\n",
                encoding="utf-8",
            )
            self.assertEqual(data_mod.find_train_csv(root).resolve(), good.resolve())

            # Also a direct file path to the wrong train.csv is rejected clearly.
            with self.assertRaises(ValueError) as ctx:
                data_mod.find_train_csv(shallow)
            self.assertIn("AdoptionSpeed", str(ctx.exception))
            self.assertIn("RescuerID", str(ctx.exception))

    def test_find_train_csv_only_invalid_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "a" / "train.csv"
            bad.parent.mkdir(parents=True)
            bad.write_text("Id,Pawpularity\nx,25.0\n", encoding="utf-8")
            other = root / "b" / "train.csv"
            other.parent.mkdir(parents=True)
            other.write_text("PetID,AdoptionSpeed\n1,2\n", encoding="utf-8")  # missing RescuerID
            with self.assertRaises(ValueError) as ctx:
                data_mod.find_train_csv(root)
            message = str(ctx.exception)
            self.assertIn("AdoptionSpeed", message)
            self.assertIn("RescuerID", message)
            self.assertIn("a/train.csv", message.replace("\\", "/"))
            self.assertIn("b/train.csv", message.replace("\\", "/"))

    def test_find_train_csv_zip_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "data" / "train.csv.zip"
            zip_path.parent.mkdir(parents=True)
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("train.csv", "PetID,AdoptionSpeed,Type,Age,RescuerID\n1,2,1,12,r\n")
            found = data_mod.find_train_csv(root)
            self.assertEqual(found.name.lower(), "train.csv.zip")

    def test_find_train_csv_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError) as ctx:
                data_mod.find_train_csv(empty)
            self.assertIn("train.csv", str(ctx.exception))
            with self.assertRaises(FileNotFoundError):
                data_mod.find_train_csv(Path(tmp) / "does-not-exist")
            other = Path(tmp) / "other.csv"
            other.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as ctx:
                data_mod.find_train_csv(Path(tmp))
            self.assertIn("Could not find train.csv", str(ctx.exception))

    def test_load_adoption_train_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "kaggle" / "train"
            nested.mkdir(parents=True)
            self._write_train_csv(nested / "train.csv", n_valid=30)

            X, y, groups, meta = data_mod.load_adoption_train(root, verbose=False)
            self.assertEqual(X.shape, (30, 22))
            self.assertEqual(list(X.columns), feat.FEATURE_NAMES)
            self.assertEqual(len(y), 30)
            self.assertEqual(set(y.tolist()), {0, 1, 2, 3, 4})
            self.assertEqual(len(groups), 30)
            self.assertEqual(len(meta), 30)
            self.assertTrue(all(isinstance(g, str) for g in groups.tolist()))
            self.assertNotIn("bad-1", meta["PetID"].astype(str).tolist())
            self.assertNotIn("bad-2", meta["PetID"].astype(str).tolist())
            self.assertTrue(all(v == v and abs(v) != float("inf") for v in X.to_numpy().ravel()))

            # Feature values agree with the per-row pipeline.
            record0 = meta.iloc[0].to_dict()
            expected0 = feat.build_features(feat.raw_row_to_profile(record0))
            got0 = X.iloc[0].to_dict()
            for name in feat.FEATURE_NAMES:
                self.assertAlmostEqual(got0[name], expected0[name], places=12)

            # Row 0: i=0 -> dog, no name, age 0, description "Dog 0 text".
            self.assertEqual(got0["type"], 1.0)
            self.assertEqual(got0["has_name"], 0.0)
            self.assertEqual(got0["age_is_unknown"], 1.0)
            self.assertEqual(got0["desc_words"], 3.0)

            # Row 1: i=1 -> cat, name "Pet1", description with emoji.
            got1 = X.iloc[1].to_dict()
            self.assertEqual(got1["type"], 2.0)
            self.assertEqual(got1["has_name"], 1.0)
            self.assertEqual(got1["name_len"], 4.0)
            self.assertEqual(got1["desc_words"], 4.0)
            self.assertEqual(got1["age_months"], 2.0)

            # limit subsample is stratified and deterministic.
            X_small, y_small, g_small, meta_small = data_mod.load_adoption_train(
                root, limit=10, verbose=False
            )
            self.assertEqual(X_small.shape, (10, 22))
            self.assertEqual(len(meta_small), 10)
            self.assertEqual(set(y_small.tolist()), {0, 1, 2, 3, 4})
            X_small2, y_small2, _, _ = data_mod.load_adoption_train(root, limit=10, verbose=False)
            self.assertTrue((y_small == y_small2).all())
            self.assertTrue(X_small.equals(X_small2))

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "train.csv"
            csv_path.write_text("PetID,Type\n1,1\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                data_mod.load_adoption_train(root, verbose=False)
            self.assertIn("AdoptionSpeed", str(ctx.exception))

            csv_path.write_text("PetID,AdoptionSpeed,RescuerID\n1,9,r\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                data_mod.load_adoption_train(root, verbose=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
