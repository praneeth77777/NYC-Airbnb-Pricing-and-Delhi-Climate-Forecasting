"""Create explicitly synthetic narrated walkthroughs of real code and artifacts.

Requires piper-tts, Pillow, and ffmpeg. Voice assets are supplied as CLI inputs,
not bundled. Intermediate frames/audio stay outside the repository by default.
"""
from pathlib import Path
import argparse,json,textwrap,wave,subprocess,os
from PIL import Image,ImageDraw,ImageFont
from piper import PiperVoice,SynthesisConfig

ROOT=Path(__file__).resolve().parent
scenes={}
def S(title,path,code,voice,figure=None):return dict(title=title,path=path,code=code.strip(),voice=voice.strip(),figure=figure)

scenes['Part1A_Airbnb_Walkthrough']=[
S('Start with the question','notebooks/01_airbnb_preparation.ipynb', '''raw = pd.read_csv("AB_NYC_2019.csv")
display(raw.head())
schema = audit(raw, OUT, "raw")''','''This is the tabular half of Part One. The question is whether characteristics of existing Airbnb listings help estimate their advertised nightly prices in the 2019 New York City snapshot. Start at the repository README, open the first notebook, and read the executed outputs. This is a narrated artifact walkthrough with synthetic speech, not a recording of the student operating Colab. The code, tables, and charts come from the real execution. The raw file combines identifiers, names, categories, dates, geographic coordinates, counts, and missing values. An advertised price is not realized revenue. Availability is not occupancy. Those distinctions determine what conclusions the analysis can support.''','outputs/airbnb/eda_missing_price.png'),
S('Audit before changing values','outputs/airbnb/raw_schema.csv','''df.dtypes
df.isna().sum()
df.nunique(dropna=True)
df.duplicated().sum()
df.describe(include="all")''','''The first code snippet audits the data without silently cleaning it. Types tell us which columns need numerical, categorical, or date handling. Missing counts reveal that review information requires interpretation. Unique counts identify possible identifiers and high-cardinality categories. Exact duplicate counts are different from duplicate listing identifiers, so the notebook checks both. The custom automatic profile creates an HTML overview, while the manual analysis asks specific questions using separate charts. A profile report is not an AI agent. Before accepting any cleaning operation, compare the raw audit with the later preparation summary and the saved row-flow ledger. This gives the grader evidence of what actually changed.''','outputs/airbnb/eda_missing_price.png'),
S('Keep hosts out of both partitions','notebooks/01_airbnb_preparation.ipynb','''split = GroupShuffleSplit(
    test_size=.2, random_state=42)
dev_i, test_i = next(split.split(
    df, groups=df.host_id))
assert not set(train.host_id) & set(test.host_id)''','''The split happens before fitting imputation, scaling, or feature selection. A host may own several listings. A row-wise random split could place the same host in training and test, making the test less independent. Group shuffle splitting holds out complete hosts. A second group split creates validation from the development partition. The notebook asserts that the three host sets do not overlap. Open the split manifest to inspect the source row, host identifier, and partition. The identifier is used for partitioning and is removed from the predictors. Validation chooses among candidates; the test set provides the final assessment for unseen hosts in this historical snapshot.''','outputs/airbnb/eda_geography_correlation.png'),
S('Read the distributions','outputs/airbnb/eda_room_borough.png','''sns.histplot(np.log1p(train.price))
sns.boxplot(data=train,
    x="room_type", y="price")
train.groupby("neighbourhood_group")\
    .price.median()''','''Now inspect the training-only visualizations. The raw price distribution has a long right tail, so modeling log one plus price can reduce the influence of very expensive observations during fitting. The final errors are still computed in dollars. Compare room types and borough medians without claiming that these associations are causal. The geographic scatter checks whether coordinates are plausible and whether prices vary spatially. The correlation heatmap is a guide to associations and redundancy, not proof of a causal mechanism. Expensive observations remain in validation and test. Deleting them merely because they are difficult would artificially improve the reported model performance.''','outputs/airbnb/eda_room_borough.png'),
S('Engineer meaning, then impute','src/workflows.py — airbnb_features','''x["name_length"] = name.fillna("").str.len()
x["review_date_missing"] = last_review.isna()
dates = pd.to_datetime(last_review)
recency = snapshot_date - dates
x.loc[no_reviews, "reviews_per_month"] = 0''','''The feature function removes listing and host identifiers and host names. It converts listing text into length and missingness features rather than feeding unrestricted names into the model. It parses the last review and uses a fixed 2019 reference date, so rerunning the notebook next year does not change historical recency. A missing review rate is filled with zero only when the original review count explicitly says there were no reviews. Other missing numerical values use training medians. Skewed count features receive log transforms. These decisions preserve meaning: unknown information, no reviews, and a genuine zero are not automatically the same situation.''','outputs/airbnb/eda_missing_price.png'),
S('Fit transformations on training','src/workflows.py — fit_transformer','''numeric = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler())
encoder = OneHotEncoder(
    handle_unknown="ignore",
    min_frequency=30)''','''The column transformer learns numerical medians, scaling statistics, categorical modes, and category vocabulary from training only. Validation and test use transform, not fit-transform. Rare training categories are pooled, and unseen categories are tolerated. The notebook removes constant columns and applies a training-only F-test filter to select at most twenty-four predictors. This filter evaluates individual linear associations, so it can miss nonlinear interactions. AutoViML performs additional reduction inside its own runs. The preparation summary and prepared feature CSV files let a reviewer inspect the result. Do not present the encoder or selected estimator alone as a complete deployment pipeline; the original feature transformations must also be applied consistently.''','outputs/airbnb/eda_geography_correlation.png'),
S('Cluster and inspect anomalies','src/workflows.py — cluster_and_anomalies','''for k in range(2, 7):
    model = KMeans(n_clusters=k).fit(X)
    score = silhouette_score(X, model.labels_)
iso = IsolationForest(contamination=.02)
keep = iso.fit_predict(X) == 1''','''K-means compares two through six clusters using the same reproducible silhouette sample. Open the cluster profiles and geographic plot to interpret what the groups represent. Labels are arbitrary; cluster zero does not have an inherent business meaning. Isolation Forest flags two percent of training examples from predictor patterns. Two percent is a chosen assumption, not a measured fraud rate. DBSCAN provides a density-based diagnostic on a fixed sample; its noise rate depends strongly on scale, dimension, and the neighborhood radius. None of these methods proves that a listing is invalid. The important next step is to test whether excluding flagged training rows helps validation performance.''','outputs/airbnb/cluster_diagnostics.png'),
S('Make removal earn its place','outputs/airbnb/anomaly_ablation.csv','''for mask in [all_rows, keep]:
    ridge.fit(X_train.loc[mask],
              np.log1p(y_train.loc[mask]))
    prediction = np.expm1(ridge.predict(X_val))
    compare_validation_MAE(prediction)''','''The anomaly ablation keeps the estimator and validation set fixed while changing the training-row policy. Compare the two MAE values in the saved table. Statistical exclusion is selected only if validation improves. Domain-invalid records, such as nonpositive price labels, are already quarantined using explicit rules. Those rules are distinct from an unsupervised anomaly score. The evaluation partitions keep all domain-valid observations, including unusual and expensive listings. This is an example of why data preparation should be evaluated rather than treated as a checklist. A clean-looking dataset is not automatically a better training dataset, and removing hard cases from the test set is not a legitimate improvement.''','outputs/airbnb/cluster_map.png'),
S('Run actual AutoViML families','src/workflows.py — model_comparison','''for flag in [None, False, "CatBoost"]:
    model, features, trainm, testm = Auto_ViML(
        training, "response_value", external,
        Boosting_Flag=flag,
        hyper_param="RS",
        feature_reduction=True)''','''The modeling cell compares a median baseline, three manual estimators, and three real AutoViML families. The flags request linear, bagging, and CatBoost workflows. Inspect the actual returned estimator class in each execution JSON because AutoViML can apply its own heuristics. Each run uses randomized search and automatic feature reduction. Only predictor columns are sent for the external evaluation rows. Training targets are assigned positionally after resetting the index, with an assertion that no labels became missing. The demonstration uses a documented sample of four thousand training rows and up to two thousand rows per evaluation partition. The sample manifest makes those choices reproducible.''','outputs/airbnb/models/prediction_diagnostics.png'),
S('Choose on validation, report test','outputs/airbnb/models/model_comparison.csv','''table.sort_values("validation_MAE")
winner = table.iloc[0]["model"]
MAE = mean_absolute_error(y_test, prediction)
RMSE = mean_squared_error(y_test,
    prediction) ** .5''','''Finish by opening the comparison table and the final notebook interpretation. The winner is selected using validation MAE in dollars, not by searching for the best test result. MAE expresses a typical absolute dollar error, RMSE emphasizes large misses, and R-squared compares squared error with predicting the test mean. The residual plot reveals where performance is weak, especially at the expensive end. A log-target model can systematically underpredict luxury prices, and exponentiating its output is not an unbiased mean-price estimate. This is a historical existing-listing exercise. It does not establish current pricing accuracy or readiness for real-world use. The final README points directly to these artifacts.''','outputs/airbnb/models/prediction_diagnostics.png')]

scenes['Part1B_Climate_Walkthrough']=[
S('Forecast tomorrow using yesterday','notebooks/02_climate_preparation.ipynb','''raw = pd.read_csv("DailyDelhiClimateTrain.csv")
test = pd.read_csv("DailyDelhiClimateTest.csv")
historical = raw[raw.date < test.date.min()]''','''This is the time-series half of Part One. Open the second notebook from the README. The goal is one-day-ahead prediction of Delhi's daily mean temperature. The original Kaggle files contain temperature, humidity, wind speed, pressure, and a daily date. This walkthrough uses synthetic narration and real executed artifacts. Forecasting requires a precise availability rule: to predict a day's temperature, use weather observed before that day. The experiment is rolling one day ahead, so once a test day finishes its observations can support tomorrow's prediction. It is not a forecast of the entire test interval made once at the beginning of January.''','outputs/climate/eda_raw_series.png'),
S('Preserve chronological boundaries','outputs/climate/split_manifest.csv','''train = X[X.index < "2016-01-01"]
valid = X[(X.index >= "2016-01-01") &
          (X.index < "2017-01-01")]
test = X[X.index >= "2017-01-01"]
assert train.index.max() < valid.index.min()''','''The original training and test files overlap on January first, 2017. The notebook explicitly gives precedence to the test-file observation and removes that date from the historical file. It then uses 2013 through 2015 for training, 2016 for validation, and the original 2017 period for test. The manifest records every forecast date and its partition. A shuffled split would allow later weather regimes into training while scoring earlier days, which does not match the forecast question. The code also checks duplicate timestamps and missing calendar dates. Calendar integrity is part of preparation because a lag must mean an actual day, not simply the previous remaining row.''','outputs/climate/eda_seasonality_autocorrelation.png'),
S('Completeness is not validity','outputs/climate/eda_raw_series.png','''raw.isna().sum()
raw.nlargest(8, "meanpressure")
pd.plotting.autocorrelation_plot(
    training.meantemp)
training.groupby(month).meantemp.describe()''','''Inspect raw series before filling or scaling. The pre-2016 pressure plot stays within the declared interval. The later fixed-rule audit finds pressure errors on 2016 and 2017 dates, showing that a clean early period does not certify future data quality. Monthly temperature distributions show seasonal structure. Autocorrelation suggests that yesterday's temperature is a serious baseline, not a trivial competitor to omit. Raw correlations describe simultaneous measurements, but same-day humidity cannot be used when predicting that day's temperature before it occurs. The automatic HTML profile provides a broad inventory, while the manual plots ask these availability and quality questions. This distinction matters: an attractive chart can still support a model that has accidentally seen the future.''','outputs/climate/eda_raw_series.png'),
S('Screen sensors and keep the ledger','src/workflows.py — climate_clean','''rules = {"humidity": (0,100),
         "meanpressure": (870,1085)}
bad = ~data[column].between(low, high)
data.loc[bad, column] = np.nan
predictor_history = data.ffill()''','''Broad plausibility rules screen temperature, humidity, wind speed, and pressure. The intervals are declared assumptions for daily mean measurements in Delhi, not independently verified station specifications. The code writes every changed field to a correction ledger with its date and original value. It sets implausible sensor fields to missing instead of deleting the whole day. Predictor history is forward-filled from the past. Missing target temperatures do not become invented training labels. A missingness indicator records whether the previous day's field was unavailable. In a real deployment, station metadata and source-system corrections would be preferable to relying indefinitely on these screening assumptions.''','outputs/climate/eda_raw_series.png'),
S('Shift before computing rolling values','src/workflows.py — climate_features','''X["temp_lag1"] = history.meantemp.shift(1)
X["temp_roll7"] = (
    history.meantemp.shift(1).rolling(7).mean())
X["year_sin"] = np.sin(2*np.pi*day/365.25)
X["year_cos"] = np.cos(2*np.pi*day/365.25)''','''The placement of shift is the most important code detail in the notebook. Shift by one before calculating a rolling mean, otherwise today's target enters today's feature. Temperature lags include short and weekly histories. The previous day's humidity, wind, and pressure are also allowed. Seasonal sine and cosine features encode a yearly cycle smoothly, so December and January are adjacent rather than opposite ends of a numeric scale. The first fourteen days are excluded because they do not have enough observed history. A future-mutation assertion changes later observations and verifies that earlier feature rows remain identical. That is a concrete check on the causal direction of the feature transformations.''','outputs/climate/eda_seasonality_autocorrelation.png'),
S('Fit only on the historical training period','outputs/climate/feature_selection.csv','''imputer.fit(train_features)
scaler.fit(imputed_train)
selector.fit(scaled_train, y_train)
valid_ready = transform(valid_features)
test_ready = transform(test_features)''','''The imputer, scaler, constant-column filter, and feature selector all fit on the pre-2016 training period. Validation and test use those learned transformations. The notebook selects at most sixteen predictors using a univariate F-test, and the selected feature table records the scores. Forward filling is different from fitting on future data: for a rolling one-day-ahead forecast, the previous day's observation is legitimately available even when that previous day belongs to the test period. This would not be allowed in a multi-step forecast made once at the start. The notebook states the forecast protocol so that a reader can judge whether the information used matches the task.''','outputs/climate/weather_regimes.png'),
S('Weather regimes and anomaly ablation','outputs/climate/anomaly_ablation.csv','''clusters = KMeans(n_clusters=k).fit(X_train)
keep = IsolationForest(
    contamination=.02).fit_predict(X_train)==1
ridge.fit(X_train.loc[keep], y_train.loc[keep])
score_entire_2016_validation_period()''','''K-means identifies groups of standardized historical feature patterns. The temperature timeline and cluster profiles help interpret these groups as weather regimes, although seasonality itself may drive the separation. Isolation Forest flags two percent of training examples. Compare Ridge with all training rows against Ridge with flagged supervised examples excluded, using the full 2016 validation period. Keep the daily calendar intact when building lag features. Removing a day first would make later rows refer to the wrong time interval. Validation and test retain unusual but domain-valid observations. The saved ablation table determines whether exclusion is selected rather than assuming that every flagged day must be removed.''','outputs/climate/cluster_diagnostics.png'),
S('Give naive forecasts a fair comparison','outputs/climate/naive_baselines.csv','''persistence = raw_features.meantemp_lag1
weekly = raw_features.temp_lag7
for flag in [None, False, "CatBoost"]:
    Auto_ViML(training, target, external,
              Boosting_Flag=flag)''','''The comparison includes persistence, which predicts yesterday's temperature, and a weekly-lag baseline. These are compared with manual estimators and three actual AutoViML families on the same external periods. AutoViML has an important limitation: its public function does not expose a temporal cross-validation splitter and it uses internal randomized or repeated splits. Therefore its internal cross-validation score is not presented as a forecasting estimate. Training is restricted to pre-2016 data, model choice uses external 2016 MAE, and final scoring uses 2017. A separate rolling-origin Ridge diagnostic refits its transformations within each historical fold to provide a strictly chronological comparison.''','outputs/climate/models/prediction_diagnostics.png'),
S('Read the rolling-origin check','outputs/climate/rolling_origin_ridge.csv','''for train_i, next_i in TimeSeriesSplit(
        n_splits=4, test_size=120).split(X):
    pipeline.fit(X.iloc[train_i], y.iloc[train_i])
    pred = pipeline.predict(X.iloc[next_i])
    record_metrics(y.iloc[next_i], pred)''','''The rolling-origin check trains on a growing historical prefix and scores the next one hundred twenty days. All learned transformations are inside the pipeline and refitted for each fold. The saved table includes training end dates and scoring start and end dates, so chronological separation is visible. Different folds may have different errors because season and weather variability change. This does not retroactively make AutoViML's internal validation temporal; the two procedures answer different diagnostic questions. For the main model comparison, use the fixed 2016 validation period consistently. Never switch the chosen model simply because another candidate happened to score better on the final test period.''','outputs/climate/test_forecast.png'),
S('Explain the final forecast honestly','outputs/climate/all_model_comparison.csv','''overall.sort_values("validation_MAE")
winner = overall.iloc[0]["model"]
final_forecast.to_csv("final_forecast.csv")
score(y_test, final_prediction)''','''Conclude with the overall comparison table, which includes naive and learned candidates together. The selected model is the one with the lowest validation MAE. If persistence wins, that is a useful result rather than a failed assignment. The forecast chart overlays observed temperature, the selected model, and persistence across the held-out 2017 dates. Errors are reported in degrees Celsius. This test interval covers only part of a year, so it cannot establish full-year forecasting reliability or future-climate accuracy. The prepared CSVs, correction ledger, clustering evidence, AutoViML logs, and executed notebook give the grader a complete path from the original files to the final interpretation.''','outputs/climate/test_forecast.png')]

scenes['Part2_Agentic_EDA_Walkthrough']=[
S('Use a tool named in the lecture','notebooks/03_agentic_eda.ipynb','''from ai_data_science_team.ds_agents \
    import EDAToolsAgent
agent = EDAToolsAgent(model=llm)
agent.invoke_agent(
    user_instructions=prompt, data_raw=data)''','''Part Two uses AI Data Science Team, which is listed in the professor's Data Preparation slides. Open the third notebook and the agent setup guide. Unlike the manual Part One workflow, this experiment delegates the first-pass exploratory analysis to a real tool-calling EDA agent. The library runs a graph in which a language model chooses a tool, receives its output, and responds. This video is a synthetic narrated walkthrough of the actual saved code and evidence. The notebook's default path replays recorded inference artifacts. It explicitly says replay, so displaying an old answer is never misrepresented as a new language-model call.'''),
S('Separate the model from the tools','src/agent_workflow.py','''llm = ChatOpenAI(
    model="qwen3-local",
    base_url="http://127.0.0.1:41751/v1",
    api_key="local-only", temperature=0)
agent = EDAToolsAgent(model=llm)''','''A local Qwen3 language model supplies the decisions and interpretation. Llama dot C P P exposes a compatible chat and tool-call interface on a local port. The value local-only is a dummy credential for that local server, not a paid provider key. The EDA tools run Python computations against the dataset injected into graph state. This separates language generation from numerical calculation. The environment is distinct from AutoViML because their dependency requirements differ. The setup guide explains how to download model assets outside the repository, start inference, and reproduce the run. The saved model metadata identifies the quantization and runtime used for this experiment.'''),
S('Make the request inspectable','outputs/agent/airbnb/step_1_trace.json','''prompt = "First use explain_data ...\n"
         "Then use describe_dataset ...\n"
         "Do not guess numbers ..."
agent.invoke_agent(prompt, data_raw=data)
save_original_messages_and_tool_calls()''','''The first natural-language request asks for a schema and statistical overview, and specifically instructs the agent to use explain-data and describe-dataset. Constraining a task is still agentic tool use: the model must produce valid tool calls, interpret their observations, and finish its answer. It is not a claim of unrestricted autonomous discovery. The exact prompt is saved, together with dataset shape, tool names, elapsed time, and all original messages. Open the trace JSON and identify the user request, assistant tool-call arguments, tool message, and final assistant response. This evidence distinguishes a real execution from a hand-written report that merely claims an agent was involved.'''),
S('Review the first-pass statistics','outputs/agent/airbnb/step_1_answer.md','''for message in trace["messages"]:
    if message.get("tool_calls"):
        print(message["tool_calls"])
    if message.get("type") == "tool":
        print(message["content"])''','''The Airbnb run uses the same training partition as Part One, with listing and host identifiers and names removed. This avoids analyzing held-out test labels and avoids sending direct person identifiers into the agent workflow. Read the final answer alongside the numerical tool observations. Check every price, missingness count, and row count before accepting it. A fluent statement is not evidence by itself. The notebook abbreviates long observations only for display; the full original response remains in the trace file. The independent fact-check table provides a small set of explicit checks after the agent finishes and does not rewrite its original answer.'''),
S('Request missingness visualizations','outputs/agent/airbnb/step_2_trace.json','''prompt = "Use visualize_missing exactly once,\n"
         "with n_sample=500."
agent.invoke_agent(prompt, data_raw=data)
export_returned_plot_artifacts()''','''The second request asks the agent to invoke the missingness visualization tool once, using five hundred rows. The tool produces figures as artifacts, and the workflow exports those figures to PNG for direct inspection. The sample restriction matters: a small visualization is not proof of the exact full-dataset missing percentage. Use the full summary for counts. Missing review dates and review rates may reflect no reviews rather than a sensor failure or arbitrary corruption. The agent can highlight that pattern, but the final imputation policy still requires a domain decision. Part One explicitly distinguishes a justified zero from a generally unknown numerical value.''','outputs/agent/airbnb/step_2_matrix_plot.png'),
S('Generate an automated report','outputs/agent/airbnb/step_3_trace.json','''prompt = "Create an automated EDA report\n"
         "using generate_sweetviz_report."
agent.invoke_agent(prompt, data_raw=data)
preserve_report_and_original_tool_response()''','''The third request asks for a Sweetviz report through the agent's report-generation tool. Open the saved HTML report locally, and inspect variable distributions, categorical counts, relationships, and the report's automatic warnings. This is different from manually calling Sweetviz and saying that an AI agent did the analysis: the trace records the actual assistant tool call and tool response. It is also different from claiming that the report automatically solves the whole preparation task. A report cannot determine whether a feature will be known at prediction time, choose an appropriate host split, or prove a causal interpretation. Those decisions are documented separately.'''),
S('Repeat the journey for climate','outputs/agent/climate/step_1_trace.json','''climate = raw[raw.date < "2016-01-01"]
agent.invoke_agent(
    user_instructions=prompt,
    data_raw=climate)
inspect_original_answer_and_tools()''','''Repeat the same requests on the pre-2016 climate period. This is a useful contrast with Airbnb because an apparently complete numeric table can still have quality problems. The pre-2016 input contains no pressure violations under our declared bounds. The pressure errors in the later calendar are outside the agent input, so failing to mention them is not a missed finding. Instead, review its unsupported statement that the data is evenly distributed with no outliers. This is why automated EDA should be followed by measurement-aware review. The original answer stays unedited so that mistakes, omissions, and overly confident statements remain visible to the grader.''','outputs/climate/eda_raw_series.png'),
S('Verify, document, and reproduce','docs/AGENT_REVIEW.md','''assert original_trace_is_retained
facts = independently_check_selected_claims()
compare_with_agent_answer(facts)
write_review_without_rewriting_evidence()''','''The review document separates verified observations from limitations and any unsupported claims. The deterministic verification table is not presented as agent output. The actual run metadata, prompts, and tool messages establish what the agent did. The setup guide supports a fresh local inference run; the default notebook path supports inspection without downloading a one-gigabyte model. This makes the submission gradeable without hiding the distinction between replay and regeneration. The agent accelerates the first exploratory pass, but physical measurement validity, forecast leakage, model evaluation, and causal claims still need explicit judgment. End by showing the README links to the notebooks, evidence, walkthroughs, and final publication URLs.''')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--voice',required=True);p.add_argument('--work',required=True);p.add_argument('--only',default='');a=p.parse_args()
    work=Path(a.work);work.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'videos';dest.mkdir(exist_ok=True)
    voice=PiperVoice.load(a.voice)
    cfg=SynthesisConfig(length_scale=1.12)
    fontdir=Path('/usr/share/fonts/truetype/dejavu')
    def font(size,mono=False,bold=False):return ImageFont.truetype(str(fontdir/('DejaVuSansMono.ttf' if mono else 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    for name,items in scenes.items():
        if a.only and a.only not in name:continue
        folder=work/name;folder.mkdir(exist_ok=True)
        chapters=[];transcript=[];elapsed=0;segments=[]
        for i,s in enumerate(items):
            wav=folder/f'{i:02}.wav';png=folder/f'{i:02}.png';mp4=folder/f'{i:02}.mp4'
            textcache=folder/f'{i:02}.voice.txt'
            if not wav.exists() or not textcache.exists() or textcache.read_text()!=s['voice']:
                with wave.open(str(wav),'wb') as f:voice.synthesize_wav(s['voice'],f,syn_config=cfg)
                textcache.write_text(s['voice'])
            with wave.open(str(wav),'rb') as f:duration=f.getnframes()/f.getframerate()
            duration+=2
            stamp=f'{int(elapsed)//60:02}:{int(elapsed)%60:02}';chapters.append(f'{stamp} {s["title"]}')
            transcript.append(f'{stamp} — {s["title"]}\nArtifact: {s["path"]}\n\n{s["voice"]}\n')
            image=Image.new('RGB',(1600,900),'#f3f6f8');d=ImageDraw.Draw(image)
            d.rectangle((0,0,1600,170),fill='#15374a');d.text((48,24),'CMPE 255  |  CODE AND USER JOURNEY',font=font(22,bold=True),fill='#9fd7e6')
            d.text((48,72),s['title'],font=font(40,bold=True),fill='white')
            d.text((48,135),s['path'],font=font(19),fill='#c8d9e3')
            d.rounded_rectangle((40,200,775,730),radius=14,fill='#102430')
            d.text((65,222),'CODE EXCERPT',font=font(18,bold=True),fill='#91d9bc')
            lines=[]
            for line in s['code'].splitlines():lines.extend(textwrap.wrap(line,width=48,replace_whitespace=False,drop_whitespace=False) or [''])
            for j,line in enumerate(lines):d.text((65,270+j*34),line,font=font(22,mono=True),fill='#eff8fb')
            fig=ROOT/s['figure'] if s.get('figure') else None
            if fig and fig.is_file():
                chart=Image.open(fig).convert('RGB');chart.thumbnail((735,530));image.paste(chart,(810+(735-chart.width)//2,200+(530-chart.height)//2))
            else:
                d.rounded_rectangle((810,200,1560,730),radius=14,fill='white',outline='#ccd7dd',width=2)
                d.text((850,240),'FOLLOW THE EVIDENCE',font=font(23,bold=True),fill='#15374a')
                steps=['1  Open the named artifact','2  Inspect the executed output','3  Explain the code decision','4  Check the stated limitation']
                for j,line in enumerate(steps):d.text((850,330+j*80),line,font=font(23),fill='#294b5e')
            caption=' '.join(s['voice'].split()[:36])+'…'
            for j,line in enumerate(textwrap.wrap(caption,115)[:3]):d.text((48,760+j*30),line,font=font(21),fill='#244859')
            d.text((48,865),'Synthetic narration • Real code and saved outputs • Not a live screen recording',font=font(17),fill='#58717e')
            d.text((1470,865),f'{i+1}/{len(items)}',font=font(17),fill='#58717e')
            image.save(png)
            cmd=['ffmpeg','-y','-loglevel','error','-loop','1','-framerate','2','-i',str(png),'-i',str(wav),'-t',str(duration),'-c:v','libx264','-preset','ultrafast','-crf','27','-pix_fmt','yuv420p','-c:a','aac','-b:a','80k','-af','apad','-threads','2',str(mp4)]
            subprocess.run(cmd,check=True)
            segments.append(mp4);elapsed+=duration
            print(name,i+1,'/',len(items),'seconds',round(duration,1),flush=True)
        concat=folder/'concat.txt';concat.write_text('\n'.join("file '"+str(x)+"'" for x in segments))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(dest/f'{name}.mp4')],check=True)
        (dest/f'{name}_Narration.txt').write_text('SYNTHETIC NARRATION: artifact walkthrough, not a live student recording.\n\n'+'\n'.join(transcript))
        (dest/f'{name}_Chapters.txt').write_text('\n'.join(chapters)+'\n')
        (dest/f'{name}_Metadata.json').write_text(json.dumps({'duration_seconds':elapsed,'scene_count':len(items),'synthetic_narration':True,'live_screen_recording':False},indent=2))
        print('COMPLETED',name,round(elapsed/60,2),'minutes',flush=True)

if __name__=='__main__':main()
