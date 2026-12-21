# PawPage — an adoption outlook and fundraising page builder for PetFinder.my

Research prototype built for the **Kaggle PetFinder.my – AI Fur Good** hackathon.

One short pet profile becomes two things:

1. **An adoption outlook computed in the browser** — a small gradient-boosted tree model (475 trees, 22 features, 1.26 MB JSON) predicts the five PetFinder.my adoption-speed classes and a *long-stay risk* (`P(class 3) + P(class 4)`). All inference happens locally in the visitor's browser; there is no prediction API.
2. **A shareable PawPage** — a fundraising page with suggested donation tiers, a simulated checkout and receipt, a $3 "Boost this PawPage" upgrade and a capped sponsor match. **Every payment, receipt, Boost and sponsor match is simulated** (no real money, no card data, local-only state).

Live site: **https://ccdawn.github.io/pawpage-petfinder/** (GitHub Pages, served from this repository root).

## What is in this repository

| Path | Contents |
| --- | --- |
| `index.html`, `builder.html`, `pawpage.html`, `judge.html`, `transparency.html` | Static site (five pages, English UI, no build step, no external fonts/scripts/images) |
| `css/`, `js/` | Styles and ES modules, including `model_engine.js` (pure-JS GBDT inference) and `features.js` (22 canonical features) |
| `model/model.json` | Trained LightGBM export (`pawpage-gbdt-v1`, `is_fixture: false`, 475 trees) |
| `model/metrics.json` | Validation metrics + feature-set ablation shown on the transparency page |
| `data/examples.json` | Six synthetic example profiles (clearly labelled as synthetic) |
| `tests/` | Node 24 tests (`node --test tests/`, 35 tests) |
| `ml/` | Reproducible pipeline: feature contract, grouped CV training, QWK/threshold/calibration evaluation, LightGBM → browser JSON export with parity checks, experiment code |
| `notebook/pawpage_petfinder.ipynb` | Public Kaggle Notebook (data audit, validation, deployed model, ablation, error analysis, limitations) |

## Local preview and tests

Serve the repository root over HTTP (ES modules and `fetch` do not run from `file://`):

```bash
python -m http.server 8080
# open http://localhost:8080/
```

Run the site tests (Node 24+, no dependencies):

```bash
node --test tests/
```

The model pipeline is documented in `ml/README.md`. It needs `numpy`, `pandas`, `scikit-learn` and `lightgbm`; training and export were executed CPU-only (8 cores, 8 GB RAM, no GPU).

## Model card (short)

- **Task:** 5-class ordinal adoption speed (AdoptionSpeed 0–4) from the legacy **PetFinder.my Adoption Prediction (2019)** training set (14,993 profiles).
- **Validation:** 5-fold `StratifiedGroupKFold` grouped by `RescuerID` (a rescuer's pets never straddle folds), seed 42. Primary metric: quadratic weighted kappa (QWK).
- **Deployed model (A, base 22 features):** QWK **0.280 ± 0.018** (pooled OOF 0.2798), majority-class baseline 0.00, sklearn HistGradientBoosting baseline 0.255, macro-F1 0.274, ECE 0.007. Threshold-tuned QWK 0.315 is reported as a diagnostic only; the site serves argmax probabilities.
- **Ablation (same folds):** adding Google Vision image metadata reaches 0.317 (+0.037); sentiment + metadata + rescuer-history research upper bound 0.330 (threshold 0.376); description TF-IDF+SVD hurt validation (0.255–0.260). Only the 22 profile features are deployable in a browser form with zero extra payload, so that is what ships; the gap is stated openly on the transparency page and in the notebook.
- **Browser parity:** the site's JS engine and LightGBM predictions differ by at most 1.1e-16 on 200 real rows (argmax identical). The exported JSON is verified against the booster during export.
- **Limitations:** 2019 data; class 4 is "100+ days / not adopted at snapshot" (right-censored); class 0 (same-day) recall is 0; the outlook is a prompt for profile improvements, never a decision about a pet or adopter.

## Data and rules

- Uses only the public legacy Kaggle competition data (PetFinder.my Adoption Prediction) and synthetic example profiles.
- **Does not scrape, crawl, or call the live PetFinder.my website, app or endpoints.** No live listing data is copied into the system.
- Payments, upgrades and sponsor matches are simulated in the browser; no payment processor is connected. Production payment/sponsor hooks are described on the transparency page.
- Competition data is not sent to third-party model APIs; the exported model runs client-side and no prediction API exists.

## License

Code and model artifacts: MIT (see `LICENSE`). Written documentation and the notebook narrative: CC BY 4.0. The winning-entry license obligations of the hackathon are met by these terms.
