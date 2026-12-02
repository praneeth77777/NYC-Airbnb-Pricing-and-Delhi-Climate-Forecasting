# CMPE 255 — Data Preparation and Agentic EDA

**Praneeth Kalangi**

Two Kaggle datasets, two complete preparation/modeling workflows, and a separate experiment using an agentic EDA tool listed in the lecture. The notebooks contain executed outputs. HTML copies, raw and prepared data, figures, model comparisons, and narration materials are included.

**Submission status:** the computational artifacts are supplied in this directory. Public GitHub and YouTube publication is a separate unfinished step until the real URLs below are filled in. The supplied MP4s use synthetic narration and visible code/results; they are artifact walkthroughs, not footage of the student personally operating a notebook. See [recording guidance](docs/USER_JOURNEYS.md).

## Public submission links

<!-- PUBLICATION_LINKS_START -->
| Deliverable | Public link |
|---|---|
| Public GitHub repository | Not published yet — add the real URL before submission |
| Part 1A: Airbnb code and user journey | Not published yet — add the real URL before submission |
| Part 1B: Climate code and user journey | Not published yet — add the real URL before submission |
| Part 2: Agentic EDA code and user journey | Not published yet — add the real URL before submission |
<!-- PUBLICATION_LINKS_END -->

Upload the final videos to your YouTube channel, put their actual URLs and the public repository URL in [submission_links.json](submission_links.json), then run `python update_readme_links.py`. Verify access while signed out. Private or invented links do not satisfy the rubric. If the instructor expects your personal explanation, record the supplied user journeys in your own voice.

## Start here

| Work | Executed notebook | Browser-readable copy | Main evidence |
|---|---|---|---|
| Part 1A: mixed-type Airbnb data | [01_airbnb_preparation.ipynb](notebooks/01_airbnb_preparation.ipynb) | [HTML](reports/01_airbnb_preparation.html) | [Outputs](outputs/airbnb/) |
| Part 1B: daily climate time series | [02_climate_preparation.ipynb](notebooks/02_climate_preparation.ipynb) | [HTML](reports/02_climate_preparation.html) | [Outputs](outputs/climate/) |
| Part 2: AI Data Science Team | [03_agentic_eda.ipynb](notebooks/03_agentic_eda.ipynb) | [HTML](reports/03_agentic_eda.html) | [Original agent evidence](outputs/agent/) |

Download HTML files and open them locally if GitHub displays their source instead of rendering them. The notebooks display figures directly on GitHub.

## Part 1 — EDA, preparation, and AutoViML

### A. NYC Airbnb Open Data

[Kaggle dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) · original `AB_NYC_2019.csv` · 48,895 listings and 16 fields.

Predict the advertised nightly price of existing listings in the 2019 snapshot. The input includes free text, identifiers, categorical locations/room types, dates, coordinates, integer counts, and missing review information. Prices are historical asking prices, not revenue or current market recommendations.

The workflow includes a schema/missingness audit, a custom automated HTML profile, manual distribution/category/location/correlation plots, explicit domain cleaning with a quarantine ledger, host-disjoint splits, date and count engineering, justified zero handling, training-only imputation/encoding/scaling, constant removal, F-test feature selection, K-means with silhouette selection, a DBSCAN diagnostic, Isolation Forest, and an anomaly-removal ablation. Statistical anomalies are removed from training only when validation improves; eligible unusual evaluation examples remain.

The raw file has 48,895 unique listing records. Eleven nonpositive-price records are quarantined. The host-group split contains 29,466 training, 9,674 validation, and 9,744 test listings. The runnable modeling comparison uses a saved sample of 4,000 training and 2,000 rows per evaluation partition, after the selected training anomaly policy. No host overlaps across the partitions.

### B. Delhi daily climate

[Kaggle dataset](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data) · original training and test CSVs · daily temperature, humidity, wind, and pressure.

Predict daily mean temperature one day ahead. Use 2013–2015 for training, 2016 for validation, and the original 2017 period for test. The original files overlap on January 1, 2017; the test-file observation takes precedence. The protocol is rolling one-day-ahead prediction: an observed test day can inform tomorrow's forecast, not today's.

The workflow includes raw sensor/seasonality/autocorrelation/correlation EDA, calendar integrity checks, explicit physical plausibility screening, a correction ledger, causal forward filling, missingness indicators, prior-day weather and lagged rolling features, training-only imputation/scaling/selection, weather-regime clustering, density diagnostics, training-only anomaly ablation, persistence and weekly baselines, manual estimators, three AutoViML families, and a separate rolling-origin Ridge diagnostic.

Eight sensor fields across the combined calendar fall outside the declared plausibility intervals. They are set missing and preserved in the ledger. The supervised split, after history warm-up, contains 1,081 training dates, 366 validation dates, and 114 test dates. The selected anomaly policy excludes 22 supervised training examples without deleting days from the underlying calendar.

### Actual model results

Models are selected on validation MAE. This table reports the resulting fixed test evaluation, not the best model found by looking at test scores.

| Dataset | Validation-selected model | Test MAE | Test RMSE | Test R² | Test rows |
|---|---|---:|---:|---:|---:|
| NYC Airbnb | Histogram gradient boosting | $68.24 | $235.17 | 0.114 | 2,000 |
| Delhi climate | AutoViML linear, returned `LinearSVR` | 1.310°C | 1.690°C | 0.929 | 114 |

The climate persistence baseline is effectively tied on test MAE (1.314°C versus 1.310°C) and has slightly lower RMSE (1.684°C versus 1.690°C). AutoViML linear won on the predeclared validation criterion, but this does not establish a meaningful advantage over persistence. Airbnb errors remain large for expensive listings; a small typical-error improvement does not establish robust luxury-price estimation. AutoViML reruns can vary slightly; these figures match the bundled final execution.

For each dataset, the executed AutoViML flags are `None`, `False`, and `'CatBoost'`, returning `LinearSVR`, `RandomForestRegressor`, and `CatBoostRegressor`. The [Airbnb comparison](outputs/airbnb/models/model_comparison.csv) and [climate comparison](outputs/climate/all_model_comparison.csv) also include manual references and baselines. Each AutoViML run saves a complete `run.log`, returned-feature list, actual estimator class, and its generated train/test/submission CSVs.

AutoViML 0.2.2 does not expose a temporal CV splitter. Its internal climate CV scores are not treated as forecasting estimates. The external chronology and separate rolling-origin check are documented in the notebook. The attempted XGBoost option hit a QuantileDMatrix compatibility error; the supported CatBoost option is used instead. See [reproducibility notes](docs/REPRODUCIBILITY.md).

## Part 2 — Agentic EDA

**Selected lecture tool:** [AI Data Science Team](https://github.com/business-science/ai-data-science-team), listed on slides 225–226 of the [professor's deck](https://docs.google.com/presentation/d/12V4wXjPd0ymc4tcFSsQdpeQFYdtKwzQglG81nXYEO0k/edit#slide=id.h6feac13f30564201_0_522).

The actual `EDAToolsAgent` uses a local Qwen3-1.7B model through llama.cpp to call EDA tools. Three natural-language requests per dataset ask for a schema/statistical overview, missingness figures, and a Sweetviz report. The training dataset is injected into tool state. Original prompts, tool calls, observations, unedited answers, and exported artifacts are retained.

The default Part 2 notebook is explicitly an **evidence replay** of the separately executed inference, not a fresh LLM run. A live-run path and setup instructions are included. Read [agent setup](docs/AGENT_SETUP.md), [independent review](docs/AGENT_REVIEW.md), and the [fact checks](outputs/agent/independent_fact_checks.csv). The experiment uses one EDA agent with several tools, not a claimed multi-agent evaluation.

## Video walkthroughs and narration

| Walkthrough | MP4 | Script | YouTube chapter timestamps |
|---|---|---|---|
| Part 1A: Airbnb | [Video](videos/Part1A_Airbnb_Walkthrough.mp4) | [Narration](videos/Part1A_Airbnb_Walkthrough_Narration.txt) | [Chapters](videos/Part1A_Airbnb_Walkthrough_Chapters.txt) |
| Part 1B: Climate | [Video](videos/Part1B_Climate_Walkthrough.mp4) | [Narration](videos/Part1B_Climate_Walkthrough_Narration.txt) | [Chapters](videos/Part1B_Climate_Walkthrough_Chapters.txt) |
| Part 2: Agentic EDA | [Video](videos/Part2_Agentic_EDA_Walkthrough.mp4) | [Narration](videos/Part2_Agentic_EDA_Walkthrough_Narration.txt) | [Chapters](videos/Part2_Agentic_EDA_Walkthrough_Chapters.txt) |

These videos explain code snippets, the file/notebook journey, outputs, and limitations. The visual footer and audio disclose synthetic narration and that these are not live screen recordings. [USER_JOURNEYS.md](docs/USER_JOURNEYS.md) gives a step-by-step plan for a personal recording or fresh live demonstration.

## Rubric-to-artifact map

| Requirement | Evidence |
|---|---|
| One diverse tabular Kaggle dataset | Notebook 01, raw Airbnb CSV, data dictionary |
| One time-series Kaggle dataset | Notebook 02, original climate CSVs, chronology manifest |
| Detailed EDA before preparation | Raw/training audit cells, distribution/category/geographic/sensor/seasonality/correlation charts |
| Automated EDA plus manual insight | Per-dataset `training_profile.html` plus notebook interpretations |
| Cleaning and imputation | Source feature functions, quarantine/correction ledgers, preparation summaries |
| Feature engineering and processing | Dates/text lengths/log counts; causal weather lags/rolling/cyclic features |
| Feature selection | Per-dataset `feature_selection.csv`, prepared feature CSVs, AutoViML returned features |
| Clustering | K-means k comparison, silhouettes, cluster profiles, figures, DBSCAN diagnostics |
| Anomaly elimination | Domain exclusions/corrections, Isolation Forest assignments, validation removal ablation |
| Various models using AutoViML | Three successful runs per dataset with logs and actual returned classes |
| Executed notebooks | All three notebooks and HTML exports |
| An approved agentic analysis tool | AI Data Science Team, original inference traces and generated reports |
| Code and user-journey videos | Three supplied walkthrough MP4s, narration, and chapters; public YouTube URLs still required |
| Public GitHub URL with README | Repository-ready directory supplied; public upload and URL still required |

## Reproduce Part 1

Use Python 3.12 and an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python execute_notebooks.py
```

Open the executed `.ipynb` files in Jupyter, VS Code, or Colab. The execution runner uses in-process IPython to capture actual text, tables, and figures because the build host restricts Jupyter's random TCP ports. There are no fabricated execution counts or results. A normal notebook runtime can execute the same code cells.

For Colab, upload and extract the whole repository, install `requirements.txt` in a fresh Python 3.12 runtime, restart after installation, change to the extracted repository directory, and run the notebook. This package was executed standalone; it is not falsely labeled as an executed hosted Colab session. Dependency availability in a future Colab image may differ.

Part 2 has its own [requirements](requirements-agent.txt) and [setup](docs/AGENT_SETUP.md). Large inference and speech models are not included in GitHub artifacts. `build_notebooks.py` regenerates notebook source and clears outputs; do not run it merely to inspect existing results. `execute_notebooks.py` regenerates actual outputs.

## Verification and interpretation

Run `python verify_submission.py --allow-unpublished` to check local artifacts. Without that flag, missing publication URLs prevent a submission-ready result. The report checks notebook outputs, model-run evidence, feature completeness, split boundaries, predictions, trace files, and video streams. Passing local checks does not publish anything or guarantee a grade.

The serialized selected estimator is a research artifact, not a complete raw-input deployment pipeline. Refer to the notebook and feature code when reproducing transformations. Do not load untrusted pickle/joblib files from unknown sources.

Small validation differences are not evidence of statistically significant improvement. The Airbnb removal ablation improves MAE by only about four cents; the selected rule is recorded, but the benefit is practically tiny and requires replication. The climate test covers only January–April 2017.

## Provenance and assistance

See [DATA_SOURCES.md](docs/DATA_SOURCES.md) for original Kaggle and software sources, the field dictionary, and dataset scope. [data/manifest.json](data/manifest.json) records exact file hashes and download endpoints. No existing Kaggle analysis notebook was copied.

This assignment was prepared with coding-agent assistance, which the provided rubric permits when the student clearly explains the work. Review the code and results, make the explanations your own, and accurately disclose assistance and synthetic narration according to your instructor's requirements.
