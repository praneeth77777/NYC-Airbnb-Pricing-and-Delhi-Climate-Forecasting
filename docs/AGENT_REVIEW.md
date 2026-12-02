# Review of the real agent outputs

The original answers and tool messages are preserved under `outputs/agent/`. The observations below were checked independently after inference. They do not replace or retroactively edit the agent's prose.

## What the agent actually did

AI Data Science Team's `EDAToolsAgent` ran on each dataset with a local Qwen3-1.7B Q4_K_M model. Each dataset has three completed requests: an overview using `explain_data` and `describe_dataset`, figures using `visualize_missing`, and an HTML report using `generate_sweetviz_report`. Original tool arguments and observations are saved in trace JSON. The agent used 29,466 Airbnb training listings with identifiers/names removed and 1,095 pre-2016 climate days.

The requests are deliberately constrained. This demonstrates real LLM tool calling and interpretation, not unrestricted autonomous research. The missingness tool samples 500 rows, whereas the statistical overview uses the full supplied dataset. A sampled missingness figure does not establish exact full-file percentages.

## Airbnb: useful overview, several mistakes

| Agent statement or behavior | Independent check | Assessment |
|---|---|---|
| 29,466 rows and 12 columns | Matches the redacted training input | Correct |
| Missing review date/rate: about 21.05% | Both have 6,202 missing entries out of 29,466 | Correct percentage |
| Calls that missingness minimal | More than one in five listings is affected | Misleading characterization; use a neutral description |
| Availability spans 1–365 | Tool statistics show a minimum of 0 and maximum of 365 | Factual error; zero is valid in this schema |
| A review rate of 0.01 suggests no reviews | A small nonzero rate is not zero reviews | Unsupported inference; use the explicit review count |
| No obvious outliers or suspicious measurements | Asking price reaches $10,000 and minimum nights reaches 999 | Overconfident; these values need review, although they are not automatically errors |
| Price/count distributions are skewed | Mean price about $152.92 versus median $105; long count tails | Reasonable descriptive finding |
| Missingness plots reveal causes only indirectly | The plot does not identify why a field is missing | Appropriate limitation |

The agent truncates the means to 152.91 and 6.83; conventional two-decimal rounding of the tool values is 152.92 and 6.84. This is minor compared with its substantive availability and review-rate errors. It should not infer realized occupancy, bookings, or revenue from availability and review columns.

## Climate: correct summary statistics, unsupported distribution claim

The overview correctly reports 1,095 rows, five columns, zero explicit missing cells, and approximate means of 24.97°C, 61.41% humidity, 6.69 wind speed units, and 1008.27 hPa pressure. The statistics are consistent with the supplied pre-2016 window.

Its statement that the data is evenly distributed with no outliers is not established by those statistics. Temperature has seasonal structure and wind speed has a long upper tail. A summary table alone does not establish uniformity, stationarity, absence of outliers, or suitability for a particular prediction task. Its generic missingness response also discusses columns with high missingness even though this window has none; it should state the actual absence of nulls explicitly.

Crucially, this input has **zero pressure violations** under the project's 870–1085 hPa screen. The seven historical pressure errors are in 2016, and the eighth combined-calendar correction is January 1, 2017. These dates are outside the agent's input. It would be unfair to mark their absence from the answer as an agent failure. Instead, the example shows why an early clean period cannot certify future measurement quality and why ongoing input checks remain necessary.

## A real failed tool request and guided recovery

An initial unconstrained Sweetviz request invented a target named `Member_Status`, which does not exist in this dataset. The tool raised a `KeyError`; it was not counted as a successful report. The original failure log is retained at `outputs/troubleshooting/agent_sweetviz_invalid_target.log`.

The request was revised to list the real columns and explicitly select `price` for Airbnb and `meantemp` for climate. Both report-generation calls then completed. Their actual corrected prompts and tool calls are in the successful step-3 trace files. This was a user-guided retry through a more specific prompt, not a claim that the model autonomously repaired its own error.

## What still needs judgment

The agent speeds up a first pass over types, distributions, missingness, and automated reports. It does not establish causality or validate source-system units. It does not automatically make downstream train/test boundaries or lag availability correct. Part 1's split rules, causal feature construction, anomaly ablations, baseline comparisons, and holdout evaluation remain explicit engineering decisions.

The conclusion is not that the agent always succeeds or fails. It performs useful tool operations, produces some accurate summaries, and also makes concrete errors that remain visible. The recorded evidence and fact-check table allow a grader to assess both.
