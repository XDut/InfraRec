# InfraRec — Latent Dynamics Model for Infrastructure Reconstruction

InfraRec is a research prototype for forecasting **aggregate infrastructure reconstruction trajectories** after a disaster. It learns a compact latent representation from historical recovery counts and pooled regional covariates, then evolves that representation recurrently to predict future cumulative reconstruction counts.

**This is a latent-dynamics forecasting model, not a complete world model.** It does not learn a general-purpose, spatially grounded representation of the world; simulate all relevant physical or social processes; model interventions or actions; or reconstruct infrastructure at building level. The browser's 3D city is a procedural illustration of aggregate forecasts, not a learned environment.

## Access the application

**To open the live application, click the Netlify deployment link above**

## What the model does

- Uses two years of historical cumulative reconstruction counts, category information, time, and pooled regional covariates.
- Regional covariates include annual Black Marble nighttime-light statistics and NASA POWER temperature and precipitation summaries.
- Encodes the input into a 12-dimensional latent state.
- Applies two recurrent latent transition steps and a non-negative output increment to forecast the next two fiscal years.
- Averages three independently seeded latent-dynamics models for the main ensemble forecast.
- Includes GRU, no-satellite/weather ablation, persistence, and linear-count baselines for comparison.

The model predicts cumulative counts in the supplied reconstruction dataset. It does not predict physical condition, functionality, damage, asset-level restoration, or a final recovery-plan completion percentage.

## Data and experimental scope

The bundled benchmark concerns **one historical disaster in Japan**. It combines Japan Reconstruction Agency reconstruction records with pooled regional covariates derived from World Bank Black Marble annual ADM2 statistics and NASA POWER monthly temperature (`T2M`) and precipitation (`PRECTOTCORR`) data.

The main training pipeline creates windows at forecast origins 2013, 2014, and 2015. Training and validation use origins through 2014; the held-out test uses origin 2015 and forecasts FY2016–FY2017. Communities are split using `split.json`. This is a retrospective, within-event benchmark, not evidence of transfer to other disasters or countries. FY2016 outcomes occur in training/validation windows for other groups, so the test is not a fully year-disjoint evaluation.

The model uses pooled regional statistics, not asset-specific or pixel-level observations. It does not receive future weather or satellite covariates, and it has no final-plan denominator.

### Reported benchmark results

The values below are from the bundled `report.json` and are reproduced by `train.py`:

| Test model / baseline | Log-count MAE | Count MAE |
|---|---:|---:|
| Three-model latent ensemble | 0.5744 | 260.17 |
| GRU | 0.5773 | 281.90 |
| No satellite/weather ablation | 0.5758 | 263.90 |
| Persistence | 0.7974 | 364.56 |
| Linear counts | 0.6290 | 229.58 |

The ensemble has slightly lower log-count MAE than the ablation, but the difference is small. The linear-count baseline has lower count MAE than the ensemble. These results do **not** establish a robust or practically important benefit from the geospatial/weather covariates.

## Chronological audit

`chronological_audit.py` is a separate, stricter retrospective experiment. It creates a group-disjoint train/validation/calibration/test split, fits a separate ensemble, and writes `chronological_audit.json` and five `audit_*.pt` checkpoints.

Its test has 12 held-out groups and 18 series, with forecasts through FY2017. The latent ensemble's test log-count MAE is 0.6115; the no-satellite/weather ablation's is 0.6023. The paired group bootstrap interval for the difference includes zero. The nominal 90% group-residual interval is extremely wide (median individual width about 39,713 counts). Coverage is a diagnostic, not a guarantee: group/time exchangeability is unverified. Earlier project development examined these test communities, so this is not fresh prospective validation.

## Browser visualization

For the hosted version, use the Netlify deployment link in [Access the application](#access-the-application). To run the bundled copy locally, open `InfraResWM.html` in a modern browser. It is a self-contained interactive dashboard with an illustrative procedural 3D scene, cohort and trajectory selection, timeline playback, forecast/observed/persistence views, context plots, CSV export, and optional external data-provider controls.

The scene is **not** a learned spatial reconstruction. Building-like elements are illustrative; their displayed capacity fraction is scaled relative to the maximum count among the selected trajectories. Intermediate timeline values are linearly interpolated for display. The visualization should not be interpreted as building-level predictions or a physical restoration percentage.

The browser dashboard embeds the forecast report, covariates, image-sample statistics, and supporting audit data at build time. `template.html` is the source template; `build_html.py` embeds the JSON/CSV-derived data to regenerate `InfraResWM.html`.

## Optional TerraMind / image audit

TerraMind is **not integrated into the recovery model**. `TerraMind_acceptance.ipynb` is an unexecuted Colab acceptance experiment for loading the official pretrained TerraMind model and checking inference on public demonstration Sentinel-2 samples. Those samples are not aligned to the Japanese recovery observations and were not used to train the recovery forecaster.

`image_audit.py` computes aggregate raw-band statistics from official sample TIFFs; it does not produce learned embeddings, detect assets, geolocate infrastructure, or predict damage. `image_sample.json` contains a permuted sample of raw pixel values used by the browser spectral audit. No TerraMind weights are included, and the recorded diagnostics show an incomplete/invalid checkpoint and missing dependencies in the prior runtime. Do not describe this repository as having a trained satellite-image encoder or image-conditioned recovery model.

## Reproduction

Use Python 3.10+ in a virtual environment. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the main models and regenerate `report.json` plus the main checkpoints:

```bash
python train.py
```

Regenerate the browser dashboard:

```bash
python build_html.py
```

Run the browser tests (requires Playwright and a Chromium browser; `test.py` currently hard-codes `/usr/bin/chromium`):

```bash
python -m playwright install chromium
python test.py
```

Run the separate chronological audit:

```bash
python chronological_audit.py
```

Run the exploratory Nepal auxiliary growth experiment:

```bash
python external_test.py
```

This Nepal experiment trains a separate normalized growth model and compares it with simple baselines on one country-level programme series. It is **not** a test of the main latent-dynamics ensemble and does not establish cross-disaster generalization.

Rebuild pooled regional covariates if the original Black Marble annual ADM2 CSV is available:

```bash
python prepare.py /path/to/ntl_adm2_annual.csv temperature_source.csv precipitation_source.csv
```

Re-run the raw Sentinel-2 sample statistics audit if the official TerraMind source archive is available:

```bash
python image_audit.py /path/to/terramind-main.zip
```

## Repository guide

### Core model and dashboard
- `train.py` — main latent-dynamics, GRU and ablation training; evaluates baselines and writes `report.json` and model checkpoints.
- `observations.csv` — reconstruction observations used by the benchmark.
- `regional_context.csv` — pooled regional covariates used by training.
- `split.json` — community split for the main benchmark.
- `latent_10.pt`, `latent_11.pt`, `latent_12.pt` — main ensemble checkpoints.
- `gru_10.pt`, `ablation_10.pt` — comparison checkpoints.
- `report.json` — benchmark metrics, cohort values and serialized ensemble weights used by the dashboard.
- `template.html`, `build_html.py`, `InfraResWM.html` — dashboard source template, build script and generated self-contained dashboard.

### Reproducibility and supplementary experiments
- `chronological_audit.py`, `audit_split.json`, `chronological_audit.json`, `audit_*.pt` — separate chronological/group-disjoint audit.
- `external_test.py`, `external_test.json`, `aux_growth.pt` — separate exploratory Nepal auxiliary growth experiment.
- `test.py`, `smoke_tests.json`, `studio_tests.json` — browser test script and recorded test results.
- `prepare.py` — optional regeneration of pooled covariates from original Black Marble data and NASA POWER CSVs.
- `image_audit.py`, `image_audit.json`, `image_sample.json`, `TerraMind_acceptance.ipynb` — optional raw image-statistics and unexecuted TerraMind acceptance work.
- `temperature_source.csv`, `precipitation_source.csv` — historical NASA POWER source files used to construct/refresh covariates.
- `integration_diagnostics*.json` — recorded environment/checkpoint integration diagnostics.

## Limitations

- One disaster and a small retrospective community-level benchmark.
- Aggregate counts and pooled covariates; no building-level, pixel-level, or physically grounded state.
- No action-conditioned or intervention simulation.
- No future exogenous covariates.
- No demonstrated transfer to another disaster, region, or country.
- Uncertainty results are exploratory and do not provide a validated guarantee.
- External API fixture tests are not proof of live provider connectivity.
- The 3D scene is procedural and illustrative.
- TerraMind sample inference and learned image conditioning are not completed or part of the trained forecasting pipeline.
