# User journeys for the video demonstrations

## Part 1: tabular analysis

1. Open the public repository README; identify Part 1A, the dataset, and the prediction question.
2. Open `notebooks/01_airbnb_preparation.ipynb`. Show the executed outputs rather than only the notebook filename.
3. Explain the type/missingness audit and show the raw price histogram, room-type chart, borough medians, geographic scatter, and correlations.
4. Open the host split cell. Explain why the host sets must not overlap. Show `outputs/airbnb/split_manifest.csv`.
5. Explain each cleaning rule and show the domain quarantine. Explain why expensive listings are retained in the evaluation set.
6. Walk through `airbnb_features`, the imputation/encoding/scaling transformer, and the training-only feature selector. Point out the identifiers that were removed.
7. Show the silhouette table, geographic cluster plot, cluster profiles, Isolation Forest scores, and the anomaly-removal ablation. Explain the selected removal policy from the actual table.
8. Show the three AutoViML calls and one `run.log` plus `execution.json`. Explain the difference between internal CV and the external validation/test scores.
9. Show `model_comparison.csv`, the validation-selected model, test residuals, and the limitations of a historical log-price model.

## Part 1: time series

1. Open `notebooks/02_climate_preparation.ipynb` and state the one-day-ahead forecast question.
2. Show the overlap date between the original files and explain the 2013–2015 / 2016 / 2017 chronological split.
3. Show raw sensor plots, seasonality, autocorrelation, correlations, and extreme pressure measurements.
4. Walk through domain screening and its correction ledger. Explain why filling a predictor from yesterday is allowed but backward filling from tomorrow is not.
5. Show `shift(1).rolling(...)`, lag variables, calendar sine/cosine, training-only imputation/selection, and the future-mutation assertion.
6. Show weather regimes, anomaly scores, and the validation ablation. Explain why the daily calendar stays intact.
7. Compare persistence and weekly lag with learned estimators and the three AutoViML runs. State AutoViML's temporal-CV limitation.
8. Show rolling-origin Ridge results, the validation-selected overall model, and the final 2017 forecast chart. Clarify that daily test observations become available for the next day's forecast.

## Part 2: agentic EDA

1. Show the professor's approved-tool reference and the AI Data Science Team repository.
2. Open `notebooks/03_agentic_eda.ipynb`. State whether this demonstration is reading recorded evidence or running fresh inference.
3. Explain the local Qwen3 model, the `EDAToolsAgent` wrapper, dataset injection, and recursion limits.
4. Open `src/agent_workflow.py` and show the exact natural-language requests. Explain that the agent selects tool calls; the prompts constrain the available task.
5. Inspect the real trace: user message, assistant tool-call arguments, tool response, then assistant interpretation. Show a figure and the Sweetviz report.
6. Repeat for the climate dataset. Explain that a file can contain no explicit missing values but still contain implausible measurements.
7. Compare the agent's statements with `docs/AGENT_REVIEW.md`; point out any numerical or reasoning errors rather than hiding them.
8. Show the saved artifacts and how to reproduce a live run. End with what the agent accelerated and what still required human judgment.

## Recording and publication

The bundled videos are narrated artifact walkthroughs using synthetic speech and visible code/results. They are not footage of the student personally operating Colab, and they do not claim to be. Use them as study material and a recording reference. If the instructor expects the student's own explanation, record these journeys in your own voice and demonstrate the actual interface. Upload the final videos to your YouTube channel, then update `submission_links.json` and run `python update_readme_links.py`.

Verify the repository and each video in a signed-out browser. An unlisted YouTube video works only if the instructor accepts unlisted access; a private video is not publicly gradeable. A local MP4 does not satisfy the separate requirement for a YouTube URL.
