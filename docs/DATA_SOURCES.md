# Data provenance and data dictionary

Both datasets were downloaded directly from their public Kaggle dataset-download API on December 1, 2026 (America/Los_Angeles; December 2 UTC). The original CSV bytes are bundled in `data/raw/`; hashes and exact download endpoints are in `data/manifest.json`. No Kaggle notebook or another student's analysis was copied.

## Tabular: NYC Airbnb Open Data

- Publisher: Dgomonov on Kaggle.
- Dataset: https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
- Download: https://www.kaggle.com/api/v1/datasets/download/dgomonov/new-york-city-airbnb-open-data
- File: `AB_NYC_2019.csv`.
- Snapshot: 2019; this is not current NYC data.
- Kaggle data card identifies CC0/public-domain licensing; preserve upstream attribution.

| Field | Meaning | Preparation decision |
|---|---|---|
| id | Listing identifier | Deduplicate; exclude from features |
| name | Listing text | Missing indicator and text length; no copied text in report |
| host_id | Host identifier | Group split only; exclude from features |
| host_name | Host name | Exclude |
| neighbourhood_group | Borough | Training-fitted categorical encoding |
| neighbourhood | Local neighborhood | Pool rare training categories, encode |
| latitude, longitude | Geographic coordinates | Broad domain screening, scale |
| room_type | Accommodation category | Encode |
| price | Advertised nightly price, USD | Positive labels; log-target regression |
| minimum_nights | Minimum permitted stay | Positive domain rule; log feature |
| number_of_reviews | Cumulative review count | Nonnegative domain rule; log feature |
| last_review | Latest review date | Parse; fixed-snapshot recency and missing indicator |
| reviews_per_month | Observed review rate | Zero only when no reviews; otherwise train median |
| calculated_host_listings_count | Listings associated with host | Log feature |
| availability_365 | Available calendar days | Valid interval 0–365; not occupancy |

## Time series: Daily Climate

- Publisher: Sumanth V. Rao on Kaggle.
- Dataset: https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data
- Download: https://www.kaggle.com/api/v1/datasets/download/sumanthvrao/daily-climate-time-series-data
- Files: `DailyDelhiClimateTrain.csv`, `DailyDelhiClimateTest.csv`.
- Dataset date coverage: January 2013 through April 2017.
- Kaggle data card license should be checked when redistributing a changed version; the manifest records the downloaded bytes.

| Field | Meaning/unit used | Preparation decision |
|---|---|---|
| date | Daily date | Parse, sort, deduplicate, reindex daily |
| meantemp | Daily mean temperature, °C | Prediction target; lags/rolling history |
| humidity | Daily mean relative humidity, % | Broad physical bounds; prior-day predictor |
| wind_speed | Daily mean wind speed, km/h per dataset description | Broad bounds; prior-day predictor |
| meanpressure | Daily mean pressure, hPa | Broad bounds; invalid values set missing |

The dataset's upstream measurement process and units are not independently audited here. Plausibility thresholds are stated assumptions, and the correction ledger preserves every flagged value. The overlapping January 1, 2017 observation is assigned to the original test file, not duplicated.

## Course and software sources

- Course Data Preparation deck: https://docs.google.com/presentation/d/12V4wXjPd0ymc4tcFSsQdpeQFYdtKwzQglG81nXYEO0k/edit#slide=id.h6feac13f30564201_0_522
- AutoViML: https://github.com/AutoViML/Auto_ViML
- AI Data Science Team: https://github.com/business-science/ai-data-science-team
- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B
- GGUF quantization: https://huggingface.co/unsloth/Qwen3-1.7B-GGUF
- llama.cpp: https://github.com/ggml-org/llama.cpp

Original coursework analysis and engineering were produced with coding-agent assistance. The student should review every notebook, explain the design choices in the video, and follow the professor's AI-use disclosure requirements.
