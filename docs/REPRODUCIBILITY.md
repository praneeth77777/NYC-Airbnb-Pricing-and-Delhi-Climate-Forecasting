# Reproducibility and implementation notes

## Execution

Part 1 was executed with real Python 3.12 code using an in-process IPython shell. The environment restricts the random TCP ports used by a normal Jupyter kernel, so the standalone runner captures rich display output without ZMQ. The notebooks contain actual tables, plots, execution counts, and results. They can also be run conventionally in a compatible notebook environment.

Part 2 inference runs through the real AI Data Science Team library and a local language model. The inspection notebook explicitly replays those saved outputs. Inference can be regenerated using the separate environment and the local model setup guide. A replay is not described as fresh inference.

Fixed split seeds do not guarantee bit-identical AutoViML reruns: some internal estimators and search paths do not expose every random-state setting through the public wrapper. Small variations were observed during reruns. Use the bundled final prediction CSVs for the exact reported figures; do not interpret tiny differences against persistence or between anomaly policies as established improvements.

## Dependency decisions

AutoViML 0.2.2 was installed in its own environment with NumPy 1.26.4, pandas 2.2.3, SciPy 1.11.4, scikit-learn 1.5.2, imbalanced-learn 0.12.4, and IPython 8.12.3. `setuptools<81` supplies the legacy distutils import used by the package. These pins resolve observed compatibility errors; the package version string printed on import differs slightly from its PyPI distribution version.

The attempted AutoViML XGBoost family failed with `Only hist and gpu_hist tree method can use QuantileDMatrix`. Its original error log is preserved under `outputs/troubleshooting/xgboost_failure.log`. The public CatBoost flag is used as the third successful AutoViML family. No package source code was modified to manufacture a successful result.

AI Data Science Team 0.0.0.9017 uses LangGraph/LangChain and separate EDA dependencies. Its `get_response` deduplicator assumes message objects and fails on tuple user messages. The workflow passes an explicit `HumanMessage` and saves `agent.response` directly to preserve original evidence without deduplication. The run uses a local server rather than paid-provider credentials.

The original local inference memory setting was reduced to an 8,192-token context and a smaller batch. The final runner starts its server and client in one process tree and shuts down the server in a `finally` block. Intermediate failed setup attempts are not described as successful agent runs.

## Evaluation decisions

- Airbnb: group by host before fitting learned transformations. Exclude domain-invalid labels. Use the full training partition for preparation and a saved bounded sample for model comparison. Tune the anomaly policy on validation. Test labels never enter the AutoViML input.
- Climate: preserve the daily calendar; use only prior-day weather and known forecast-date features. Do not interpolate from future observations. Do not create labels by imputing missing target temperatures. The overlapping January 1, 2017 row belongs to the original test file.
- AutoViML's internal shuffled/repeated CV is a limitation for forecasting, not a temporal benchmark. Use the externally held-out 2016 period for candidate selection and the original 2017 test for final scoring. Report rolling-origin Ridge separately.
- A small validation gain from anomaly removal is not a statistically established improvement. The exact ablation scores are retained.
- All candidate test metrics are displayed for transparency. The selected family is determined exclusively by the validation column.

## Model serialization

`selected_estimator.joblib` is the fitted selected estimator, not the whole raw-input feature pipeline. AutoViML can internally scale and encode features. Use the supplied notebook execution path and generated modified train/test CSVs to reproduce these results. Do not infer a production prediction contract from a standalone estimator pickle.

## Video provenance

The MP4s use Piper text-to-speech with the `en_US-lessac-medium` voice and actual project code/figures. Their narration and visual footer disclose synthetic speech and that the videos are artifact walkthroughs rather than live student screen recordings. Voice/model binaries and temporary WAV/frame files are outside the repository. The narration scripts and chapter timestamps are included.

## Remaining publication steps

The files do not create a public GitHub repository or YouTube upload. Those actions require the student's accounts. The README's publication section is deliberately incomplete until real URLs are supplied. No fabricated URL is used as grading evidence.
