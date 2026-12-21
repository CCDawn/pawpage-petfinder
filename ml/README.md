# PawPage ML pipeline (`petfinder/ml/`)

Scaffolding for the **PetFinder.my - AI Fur Good** entry PawPage. The code is
written against the known schema of the legacy *PetFinder.my Adoption
Prediction (2019)* dataset (train.csv, 14,993 rows, `AdoptionSpeed` 0–4,
QWK metric) so that it can run unchanged once `train.csv` is downloaded.
No real data is bundled here and nothing is trained yet (`metrics.json` stays
`pending` until `train.py` runs).

| File | Purpose |
| --- | --- |
| `features.py` | Python mirror of `site/js/features.js`: 22 canonical features, `PROFILE_DEFAULTS`, `build_features`, `feature_vector`, `raw_row_to_profile` |
| `data.py` | `find_train_csv`, `load_adoption_train` → `(X, y, groups, meta)` |
| `evaluate.py` | QWK, majority baseline, threshold optimisation, bootstrap CI, calibration, per-class recall, slice metrics |
| `train.py` | CLI training pipeline: StratifiedGroupKFold LightGBM CV → OOF metrics → baselines → `model.lgb.txt`, `metrics.json`, `feature_importance.csv` |
| `export_js.py` | Export booster to the `pawpage-gbdt-v1` JSON contract + pure-Python engine + LightGBM parity check |
| `metrics_example.json` | Pending placeholder with the same top-level schema `train.py` writes |
| `tests/` | `unittest` suites (pure Python parts run on the laptop; LightGBM parity runs in the msa2 contest venv) |

Dependencies: Python 3.12, `numpy`, `pandas`, `scikit-learn` (present on the
laptop) and `lightgbm` (only available in the msa2 contest arena venv,
lightgbm 4.7.0). Nothing else is imported.

## Feature contract (must match the site)

`FEATURE_NAMES` (order is the model contract, identical to
`site/js/features.js`):

1 `type` (dog=1, cat=2, other/missing=0) · 2 `age_months` (clamp 0..360, not
rounded) · 3 `age_log1p` = ln(1+age_months) · 4 `age_is_unknown`
(age_months ≤ 0 → 1) · 5 `gender` (1/2/3, fallback 3) · 6 `breed_count`
(non-empty breed1 + breed2) · 7 `color_count` (non-empty color1..3) ·
8 `maturity_size` (trunc, clamp 0..4, fallback 0) · 9 `fur_length` (trunc,
clamp 0..3) · 10 `vaccinated` (1..3 fallback 3) · 11 `dewormed` · 12
`sterilized` · 13 `health` (trunc, clamp 0..3) · 14 `quantity`
(max(1, floor), fallback 1) · 15 `fee` (≥0, decimals kept) · 16 `state_code`
(trunc, clamp 0..20) · 17 `video_amt` (floor if >0 else 0) · 18 `photo_amt` ·
19 `has_name` (trimmed non-empty) · 20 `name_len` (code points of trimmed
name) · 21 `desc_len` (code points of trimmed description) · 22 `desc_words`
(JS-whitespace token count of trimmed description).

Details:

* Text trimming and word splitting use the JavaScript whitespace set
  (including NBSP and U+FEFF); length is Unicode code points, matching
  `[...text].length` in JS.
* `build_features` mirrors `buildFeatures`: it does **not** merge
  `PROFILE_DEFAULTS` and does not truncate `name`/`description`. Therefore a
  missing `pet_type` yields `type = 0`, while `PROFILE_DEFAULTS["pet_type"]`
  is `"dog"` (the form default). `PROFILE_LIMITS` matches features.js;
  `sanitizeProfile` (not mirrored here) applies truncation when sharing or
  encoding profiles in the browser.
* `raw_row_to_profile(row)` maps Kaggle columns to profile keys: `Type` 1→
  `'dog'` / 2→`'cat'`; `Age`→`age_months`; `Gender`→`gender`;
  `MaturitySize`→`maturity_size`; `FurLength`→`fur_length`;
  `Vaccinated`/`Dewormed`/`Sterilized`/`Health`/`Quantity`/`Fee`→ lowercase
  keys; `State`→`state_code`; `VideoAmt`/`PhotoAmt`→`video_amt`/`photo_amt`;
  `Breed1/2` and `Color1..3` become non-empty string placeholders when
  present (code 0, blank or missing → `''`); `Name`/`Description` pass
  through unchanged (missing → `''`). `PetID` and `AdoptionSpeed` are not
  features.
* The Python mirror was cross-checked against `features.js` under Node 24 on
  edge-case profiles (numeric strings, JS whitespace/BOM, emoji code points,
  clamping/enums, hex strings): zero mismatches.

## Data directory

`--data-dir` (default `/srv/contest/arena/petfinder-ai-fur-good/data`, or env
`PAWPAGE_DATA_DIR`) is searched recursively for `train.csv`:

* `find_train_csv` inspects candidate headers: it checks the path itself if
  it is `train.csv`/`train.csv.zip`, then `**/train.csv` and
  `**/train.csv.zip` (shallowest first), skipping any candidate that does not
  contain **both `AdoptionSpeed` and `RescuerID`** (the real data root also
  holds `petfinder-pawpularity-score/train.csv`, which must be ignored).
  Only when no train.csv candidate exists does it fall back to any `*.csv`
  containing `AdoptionSpeed, RescuerID, Type, Age`. If train.csv candidates
  exist but none is usable it raises `ValueError` listing each candidate and
  its missing columns; if nothing train-like exists it raises
  `FileNotFoundError` listing what was searched.
* `load_adoption_train(data_dir, limit=None)` requires `AdoptionSpeed` and
  `RescuerID`, drops rows whose `AdoptionSpeed` is not in 0..4, builds the
  22-column float matrix `X`, `y` (int 0..4), `groups` (RescuerID strings,
  missing → `"__missing__"`), and `meta` (raw columns row-aligned with X/Y
  plus helper columns `y`, `has_name`, `age_is_unknown`, `age_bucket`,
  `photo_bucket`). It prints the CSV path, kept/dropped row counts, group
  count and class distribution. `limit` takes a deterministic class-stratified
  subsample (`random_state=0`); `--quick` uses `limit=3000`.

## Running in the msa2 contest arena

Run training inside the arena environment (contest venv with lightgbm
4.7.0); adjust the path to `ml/` if the repo is mounted elsewhere inside the
arena. Notebook/editors should not run LightGBM locally.

```bash
# Smoke run (3000-row stratified subsample, 60 rounds, small trees) — fast sanity check
sudo contest-run -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  python ml/train.py \
    --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
    --out-dir  /srv/contest/arena/petfinder-ai-fur-good/artifacts/quick \
    --quick
'

# Full run (5-fold StratifiedGroupKFold by RescuerID, seed 42)
sudo contest-run -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  python ml/train.py \
    --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
    --out-dir  /srv/contest/arena/petfinder-ai-fur-good/artifacts/full \
    --folds 5 --seed 42 --tabular-only
'

# Optional group holdout (writes validation.qwk_holdout)
sudo contest-run -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  python ml/train.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
    --out-dir /srv/contest/arena/petfinder-ai-fur-good/artifacts/holdout --holdout-frac 0.1
'

# Export the booster to the site contract and verify parity on 200 rows of train.csv
sudo contest-run -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  python ml/export_js.py \
    --model-in /srv/contest/arena/petfinder-ai-fur-good/artifacts/full/model.lgb.txt \
    --out /srv/contest/arena/petfinder-ai-fur-good/artifacts/full/model.json \
    --verify-data /srv/contest/arena/petfinder-ai-fur-good/data/train.csv \
    --model-version lightgbm-v1
'

# All tests, including LightGBM export/parity tests (auto-skipped without lightgbm)
sudo contest-run -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  cd ml && python -I -m unittest discover -s tests -v
'
```

Local (laptop) pure-Python tests, no lightgbm required:

```bash
cd petfinder/ml
python -I -m unittest discover -s tests -v   # 4 parity tests auto-skip
```

### `train.py` arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `/srv/contest/arena/petfinder-ai-fur-good/data` (or `PAWPAGE_DATA_DIR`) | directory searched for `train.csv` |
| `--out-dir` | `artifacts` | output directory (created) |
| `--folds` | `5` | `StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed, groups=RescuerID)` |
| `--seed` | `42` | fold split + LightGBM seeds + bootstrap seed |
| `--quick` | off | 3000-row stratified subsample, 60 rounds, early stop 20, smaller trees/rates |
| `--tabular-only` | off | use only the 22 canonical tabular features; currently identical to the default because no other feature sets exist yet (kept for forward compatibility) |
| `--limit N` | none | optional explicit row cap (class-stratified) |
| `--holdout-frac F` | `0.0` | optional `GroupShuffleSplit` holdout by RescuerID; `0` writes `qwk_holdout: null` |
| `--model-version` | `lightgbm-v1-<YYYY-MM-DD>` | string stored in metrics |
| `--n-jobs` | `8` | LightGBM `num_threads` (the n_jobs equivalent) |

Pipeline: per fold LightGBM multiclass (`objective=multiclass`,
`num_class=5`, `metric=multi_logloss`, `num_leaves` 31 full / 15 quick,
`learning_rate` 0.03 / 0.1, `feature_fraction` 0.9, `bagging_fraction` 0.8
(`bagging_freq=1`), `lambda_l2=1.0`, `num_threads=8`, early stopping on
`multi_logloss` (100 / 20 rounds; up to 1500 / 60 rounds) → pooled OOF
probabilities. The exported booster is then trained on all rows with the
mean CV `best_iteration` rounds (no early stopping on the full data).

### Outputs (`--out-dir`)

* `model.lgb.txt` — LightGBM text model of the final all-rows booster.
* `metrics.json` — same top-level keys as
  `metrics_example.json`: `status` (`"complete"`), `model_version`,
  `training_date`, `dataset` (`name`, `train_rows`, `classes`, plus `groups`,
  `class_distribution`), `validation`, `feature_sets`, `notes`.
  `validation` fills all placeholder keys (`scheme`, `qwk_mean`, `qwk_std`
  from per-fold OOF QWK, `qwk_holdout`, `baseline_majority_qwk`,
  `baseline_tabular_qwk`, `macro_f1`, `per_class_recall` for classes 0..4,
  `calibration_ece`) and adds diagnostics: `qwk_oof`, `fold_qwk`,
  `qwk_threshold_optimized`, `thresholds`, `bootstrap_qwk`,
  `calibration` (per-class mean prob vs actual frequency + bin table),
  `baseline_majority_class`, `holdout_details`, `training_details`
  (`params`, `folds_detail`, `final_num_boost_rounds`, ...).
  Written with `allow_nan=False`; non-finite values become `null`.
* `feature_importance.csv` — `feature,gain,split,gain_share` from the final
  booster, sorted by gain (gain is summed over all classes/trees).

Baselines: majority class (QWK analytically 0.0, verified) and an sklearn
`HistGradientBoostingClassifier` (120 iters full / 30 quick) evaluated OOF on
the same folds/features. Threshold-optimised QWK fits 4 ordered cumulative
cuts (`C_k = P(y ≤ k)`; predict the smallest `k` with `C_k ≥ cut_k`, else 4)
by coordinate search on OOF probabilities; it is a diagnostic only — the
site serves `argmax` probabilities.

Handoff to the site (done by the site owner once real metrics exist):
copy `model.json` → `site/model/model.json` (schema `pawpage-gbdt-v1`,
`is_fixture: false`) and `metrics.json` → `site/model/metrics.json`.

## Exp1: real-data audit and feature ablation (`exp/`)

`exp/` holds the first feature-engineering round on the real dataset; see
`exp/exp1-results.md` for the full Chinese report (audit, table, deployment
analysis) and `work/artifacts/exp1/{audit.json,ablation.json}` in the arena.

* `exp/audit.py` — lightweight data audit: Description/Name lengths &
  missingness, RescuerID group sizes, sentiment JSON coverage, metadata JSON
  coverage (labels / colours / crop hints, metadata files vs PhotoAmt),
  image file counts, label CSV coverage. Writes `audit.json`.
* `exp/extra_features.py` — fold-safe extra feature builders:
  `build_sentiment_table`, `build_metadata_table` (label scores + colour /
  crop aggregates), `build_rescuer_table` (leave-one-out non-target
  aggregates from canonical feature columns only), `FoldTextSVD` (TF-IDF
  word 1–2 grams, min_df=5, sublinear_tf, max_features=20000, float32 +
  TruncatedSVD fitted on the training fold only), and fold-local top-K label
  helpers.
* `exp/run_exp1.py` — grouped 5-fold ablation on the same folds/params as
  the baseline full run. Variants: `A` base22, `B32`/`B64` + text SVD,
  `C` + sentiment, `D` + metadata, `E` + rescuer LOO, `H` (extra) C+D+E
  without text, `F32`/`F64` everything, `G` 4 cumulative binary models.
  Each variant writes `variants/<key>.json` and `oof/<key>.npy`; results are
  cached in `cache/` and merged into `ablation.json` (resumable with
  `--variants ...`; `--assemble-only` rebuilds only the JSON).

```bash
# real-data audit
python work/ml/exp/audit.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
  --out work/artifacts/exp1/audit.json
# ablation (all variants, or pass --variants A,D,H,G to run a subset)
python work/ml/exp/run_exp1.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
  --out-dir work/artifacts/exp1 --variants A,B32,B64,C,D,E,H,F32,F64,G
```

Headline results (QWK mean ± std, 5-fold grouped by RescuerID, seed 42):
A base22 0.2799 ± 0.0181; B32 0.2602 ± 0.0234; B64 0.2552 ± 0.0248;
C 0.2694 ± 0.0186; D 0.3170 ± 0.0227; E 0.2825 ± 0.0131; H 0.3300 ± 0.0149
(threshold QWK 0.3760); F32 0.3238 ± 0.0188; F64 0.3165 ± 0.0231;
G 0.2850 ± 0.0164. Deployment recommendation: keep **A base22** (no extra
payload); text TF-IDF+SVD, metadata, sentiment and rescuer features are
research-only extensions (not deployable in the current browser form).

## Export contract (`pawpage-gbdt-v1`) and parity

`export_js.py` converts a 5-class LightGBM booster:

* Iterates `dump_model()["tree_info"]`; class = `tree_index % num_class`
  (5-class multiclass enforced, `num_tree_per_iteration == 5`).
* Flattens each recursive `tree_structure` into a node array (root 0,
  children get fresh pre-order indices): leaves `{"v": float}`, internal
  nodes `{"f","t","l","r","dl","mt"}`.
* `decision_type` must be `"<="`; any other type (e.g. categorical `"=="`)
  raises a clear `ValueError`.
* `missing_type`: `None`/`"None"` → 0, `Zero` → 1, `NaN` → 2.
* `base_score`: derived empirically by comparing `booster.predict(probes,
  raw_score=True)` with the sum of exported tree outputs on 8 deterministic
  probe rows. If tree sums already match the booster (offset 0), it is the
  scalar `0.0`; if LightGBM's raw scores include a boost-from-average offset
  absent from the dump, the constant per-class offset is emitted as a
  5-element list. A non-constant residual raises an error.
* `feature_names`: canonical 22 `FEATURE_NAMES` for real runs (a model whose
  dump names differ from canonical and are not `Column_*` is rejected);
  `feature_names=` can be passed for non-canonical parity-test models.
* Verification: `verify_parity(booster, model_json, X)` compares
  `predict_exported` (pure Python/NumPy, mirrors `model_engine.js` including
  `dl`/`mt` handling) and softmax against `booster.predict(..., num_iteration=
  len(trees)//5)` — raw max abs diff ≤ 1e-5, probabilities ≤ 1e-6. The
  iteration count is taken from the dumped trees so early-stopped
  `best_iteration` defaults cannot desynchronise the comparison.

CLI: `--model-in model.lgb.txt --out model.json [--verify-data CSV]
[--verify-rows 200] [--model-version STR] [--created YYYY-MM-DD]
[--feature-names f0,f1,...] [--is-fixture] [--pretty]`. `--feature-names`
takes a comma-separated list of column names passed to `export_booster` for
non-canonical/test models (e.g. the 8-feature parity test model); omit it for
real 22-feature pawpage-gbdt-v1 models so the canonical `FEATURE_NAMES` check
stays in force. `--verify-data` accepts either a feature CSV containing the
model's `feature_names` columns, or a raw Kaggle `train.csv` (canonical
22-feature models only; rows are converted through `raw_row_to_profile` +
`build_features`). It samples up to `--verify-rows` rows with
`random_state=0`, prints raw/probability max abs differences and exits
non-zero if parity fails. Output JSON is compact (`--pretty` to indent); file
size scales with the number of trees.

`export_js.py` was also cross-checked under Node 24 against
`site/js/model_engine.js` (`predictRaw`, `predictProbabilities`,
`validateModel`) on the site fixture and handcrafted `mt`/`dl` models: max
raw diff ≈ 2e-16, identical validator verdicts.

## Known limitations / extension points

* **Numeric splits only.** Categorical splits (`decision_type "=="`) cannot
  be exported; all 22 features are numeric so LightGBM never produces them.
  Categorical encodings (breed IDs, state one-hot) would require a contract
  extension first.
* **No pHash / image grouping.** Near-duplicate photos across rescuers are
  not detected, so OOF QWK can be optimistic if duplicates straddle folds.
  Extension: compute pHash (or embeddings) offline, add image-hash groups or
  duplicate flags to the grouping / features (JS engine would need matching
  features).
* **No text features.** Only `desc_len`, `desc_words`, `has_name`,
  `name_len` are used. TF-IDF/SVD or embeddings would need to be mirrored in
  `site/js/features.js` before training on them (keep the 22-feature contract
  or bump the schema).
* **`--tabular-only` is currently a no-op** (same as default) because no
  image/text/pHash feature set exists yet.
* **Threshold tuning is diagnostic.** The exported model serves argmax
  probabilities; cumulative cuts are written to `metrics.json` only.
* **`missing_type=Zero` edge:** the JS engine treats only exact `0.0` as
  zero-missing while LightGBM uses `|x| < 1e-35`; the feature builder never
  emits values in `(0, 1e-35)`, so parity on real feature vectors is
  unaffected.
* **Text truncation nuance:** `build_features` mirrors `buildFeatures` and
  does not truncate name/description; `sanitizeProfile` in the browser
  truncates description to 5000 code points. A raw listing whose description
  exceeds 5000 code points can therefore have a larger training `desc_len`
  than the same profile sanitized on the site (rare; `raw_row_to_profile`
  keeps text verbatim as specified).
* **Final booster is fit on all rows** (mean CV best iteration, no holdout
  validation); OOF metrics come from the CV boosters. Holdout is optional
  (`--holdout-frac`), uses `GroupShuffleSplit` (not class-stratified).
* **Quick mode is a smoke test only** (3000-row subsample, few rounds,
  bootstrap 100); never report its numbers as results.
* **Baseline** is a single sklearn `HistGradientBoostingClassifier`; no
  hyperparameter search. `feature_importance.csv` comes from the final
  all-rows booster.
