# Findings and discussion

## Airbnb

The workflow preserves 48,884 domain-valid listings from the 48,895-row snapshot. Eleven records have invalid nonpositive price labels and are quarantined. The host-group split tests generalization to listings from hosts absent from training, rather than mixing a host's listings across partitions.

Price is strongly right-skewed. In the training partition, the median asking price is $105 and the mean is about $152.92. Room type and borough have meaningful descriptive differences, but these are not causal estimates. Location, accommodation characteristics, and unobserved quality can be related in ways this snapshot cannot disentangle.

Isolation Forest flags 589 training rows under the chosen 2% contamination setting. Removing these rows improves the Ridge validation MAE from $60.4765 to $60.4389 on the full validation partition. The difference is only about four cents. The notebook follows its predeclared improvement rule, but this is weak evidence of a practically useful removal policy. A stronger study would assess uncertainty and repeat the experiment across multiple host-group splits.

The bounded model comparison selects histogram gradient boosting by validation MAE. Test MAE is $68.24, RMSE is $235.17, and R² is 0.114 on 2,000 held-out listings. The large gap between MAE and RMSE reflects expensive misses. It would be misleading to summarize the result as strong universal pricing accuracy. The Ridge model has a slightly lower test MAE, but changing the selection after observing that would use the test set for tuning.

All three required AutoViML workflows execute successfully. They are compared fairly with manual baselines rather than assumed to outperform them. Review history means this analysis is about existing listings; a true cold-start system needs an availability audit and a different feature set.

## Climate

The files overlap on January 1, 2017; the original test observation is retained for that date. The calendar stays daily throughout feature construction. After the fourteen-day history warm-up, 1,081 pre-2016 examples are available before statistical anomaly exclusion. Validation uses all 366 days of 2016, and test uses the 114-day original 2017 interval.

Explicit null counts alone fail to reveal questionable numeric measurements. The broad domain screen flags eight fields over the combined historical/test calendar. A ledger records their dates and original values. Predictor filling is causal, while missing target temperatures would not become invented labels.

The anomaly exclusion experiment improves the Ridge validation MAE from 1.2317°C to 1.2247°C while excluding 22 training examples. This is a small difference. It does not prove that every excluded day was an erroneous observation.

AutoViML's linear family returns `LinearSVR` and wins the fixed 2016 validation comparison, with validation MAE 1.2053°C. Its test MAE is 1.3101°C, RMSE 1.6904°C, and R² 0.9287. Persistence achieves test MAE 1.3136°C and RMSE 1.6844°C. The MAE difference is only about 0.0035°C and persistence has a lower RMSE, so the learned model does not convincingly surpass this simple baseline. A high R² partly reflects a predictable seasonal trajectory and is not a substitute for comparison with persistence. The reported figures match the final bundled execution; AutoViML reruns can differ slightly.

AutoViML's internal validation remains a limitation because its public interface does not accept a time-series splitter. The independent rolling-origin Ridge table makes strictly chronological historical performance visible. The experiment is one-day-ahead prediction with daily updates, not a one-shot multi-month forecast or a study of climate-change causality.

## Agentic EDA

See [AGENT_REVIEW.md](AGENT_REVIEW.md) for the claim-by-claim review. The agent provides a useful first pass, but original answers are retained even when they contain mistakes. Exact prompts, real tool calls, tool observations, and generated reports support the experiment. Deterministic fact checks are clearly separated from what the agent said.
