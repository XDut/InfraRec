# InfraResWM Studio — v4.2 visualization release

Open `InfraResWM.html` in a modern browser. The World Studio is a dependency-free, interactive, orthographic 3D canvas visualization. Choose a reconstruction category and a trajectory (neural forecast, observed, persistence), then scrub the timeline or play it. Drag to orbit, scroll or use +/- to zoom; keyboard arrows operate the focused canvas. Auto orbit can be disabled. The visual city is fictional, and the fraction of illustrative building capacity corresponds to the selected count divided by the maximum count among the compared trajectories; it is not an estimated physical restoration percentage. Between fiscal-year points the counts are linearly interpolated solely for display. No building-level predictions or live surveillance are performed.

All existing model weights, benchmark data, API handlers and the chronological audit are retained; no new training or real-world validation is claimed. The main dashboard still uses the v4.0 forecast ensemble, while the v4.1 audit is separate. See `studio_tests.json` for the additional UI checks. Screenshots are from Chromium. Live API connectivity remains unverified, and TerraMind remains future work.

## Prior research release documentation
# InfraResWM v4.1 — chronological validation release

The main HTML forecast retains the v4.0 trained weights and fixed benchmark. The new uncertainty audit tab reports a **separate** experiment with stricter chronological and community-disjoint splitting. Run `python chronological_audit.py` to reproduce the five audit checkpoints, audit split, and report. All outcomes used for fitting, early stopping and calibration end FY2015. Test outcomes are FY2016–17. The test communities have been examined in earlier releases, so this is not new external validation.

The 90% nominal group residual interval covers all 12 held-out groups, but is extremely wide (median individual interval width about 39,713 units). Group/time exchangeability is unverified. The paired group bootstrap comparison with the ablation is inconclusive. This does not establish useful calibrated prediction or generalization.

`TerraMind_acceptance.ipynb` is an **unexecuted** internet-enabled Colab setup and official sample inference check, not the final model. It uses the public official TerraTorch model registry, downloads the full checkpoint, verifies its ZIP integrity, normalizes the official sample images with published pretraining statistics, and attempts pooled embeddings and server-side provider checks. Notebook Python cells were syntax-checked only. Successful sample inference would still not establish recovery-prediction validity, event-aligned embeddings, or browser CORS. The current mounted checkpoint is incomplete and external DNS fails; see `integration_diagnostics_v4_1.json`. No TerraMind model weights bundled. The v4.0 Nepal external comparison is unchanged.

## Original v4.0 notes (retained for reproducibility)

# InfraResWM v4.0 — weather-conditioned research release

## Run the application
Open `InfraResWM.html` in Chrome or Edge. Model inference, embedded historical
data and the spectral sample audit run locally. Internet is required only for
optional data-provider requests. No API keys are embedded. No server is required.
This release is a research prototype, not an operational resilience assessment.

## What changed
The uploaded NASA POWER precipitation file (735 grid-year records, 8,820
monthly values) is now part of real-data training, alongside temperature,
Black Marble nighttime-light statistics and actual cumulative reconstruction
counts. Three latent recurrent networks, a GRU, and an ablation were trained
on CPU. The model observes two historical years and forecasts two years.
Features are pooled regional statistics, not asset-specific conditions.
No future plan totals or future-year weather values enter inputs.

NASA POWER historical temperature/precipitation responses, or locally imported
CSV files, can refresh the corresponding historical FY2014–2015 input fields
after validating the complete grid. Refreshed inference is separate from the
fixed benchmark. A reset returns to the original inputs. FEMA and GIBS
are context/metadata only. AppEEARS remains a portal link. Live DNS failed
in the development runtime; fixture tests are not live connectivity tests.

The dashboard has a dark responsive layout, navigation, cohort controls,
forecast visualization, context trend plots, metrics, CSV export, API status,
and the satellite sample audit and Nepal stress test.

## Evaluation
See report.json. Community-separated test set: 18 series in 12 groups;
112 training windows and 32 validation windows. One event only.
Log-count MAE 0.574416, absolute count MAE 260.165. The no-geospatial baseline
has log MAE 0.575825, and linear forecasting has count MAE 229.583.
These results do not demonstrate a robust benefit from the added features.
The previous independent Nepal auxiliary-model test is retained, not
relabelled as a test of the new model: its error was 30.1% vs 1.8% for
linear growth. No new independent longitudinal observations were supplied.
Validation residual coverage is exploratory, not a calibrated guarantee.

## TerraMind blockers
The mounted checkpoint is 182190080 bytes rather than the expected 211873402
and is not a complete ZIP-format PyTorch archive. The supplied TerraTorch
source archive is intact; several dependencies (including timm and torchgeo)
are unavailable and external DNS fails. See integration_diagnostics.json.
No TerraMind inference, embedding integration or ONNX export was completed.
The included spectral audit computes aggregate raw-band statistics from
official Sentinel-2 examples, not neural embeddings. These sample images
are not aligned with the recovery series. No learned image-conditioned
recovery forecasting is claimed.

## Reproduce
Install dependencies in requirements.txt in a compatible Python environment.
From this directory:
- `python train.py` trains on the included processed CSVs.
- `python build_html.py` embeds the report, context and audit.
- `python test.py` runs browser fixture/parity tests with Chromium at
  /usr/bin/chromium (adjust path for other systems).
- `python prepare.py /path/to/ntl_adm2_annual.csv temperature_source.csv precipitation_source.csv`
  rebuilds pooled covariates from the original Black Marble CSV (not
  bundled due to size) and the included NASA files.
- `python image_audit.py /path/to/terramind-main.zip` reproduces sample audit.
- `python external_test.py` reproduces the previous auxiliary Nepal experiment.

Original Japanese Reconstruction Agency counts are retained in observations.csv.
The benchmark uses the existing group split (split.json), and pooled regional
features in regional_context.csv. External source links are in external_test.json.
No raw location-specific infrastructure outputs are provided.

## Final UI label revision
Removed the header subtitle suffix only. All model code and weights are unchanged. Included screenshots document the preceding v4.2 layout and may still show the former suffix.
