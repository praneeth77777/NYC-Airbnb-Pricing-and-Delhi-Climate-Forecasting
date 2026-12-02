"""Author the assignment notebooks. Execution is a separate, recorded step."""
from pathlib import Path
import sys
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
def md(s):return nbf.v4.new_markdown_cell(s.strip())
def code(s):return nbf.v4.new_code_cell(s.strip())
setup="""
from pathlib import Path
import sys, os, json, inspect
ROOT=Path.cwd()
while not (ROOT/'src'/'workflows.py').exists():
    if ROOT.parent==ROOT: raise FileNotFoundError('Run inside the extracted repository')
    ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
from src.workflows import *
pd.set_option('display.max_columns',30)
pd.set_option('display.max_rows',35)
print('Project root:',ROOT.name,'| Python:',sys.version.split()[0])
"""
def write(name,cells):
    if len(sys.argv)>1 and name not in sys.argv[1:]:return
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (CMPE255)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}})
    p=ROOT/'notebooks'/name;p.parent.mkdir(exist_ok=True);nbf.write(nb,p)

air=[md('''# Part 1A — NYC Airbnb: from a messy snapshot to price estimates
Praneeth Kalangi · CMPE 255 Data Mining

**Question:** For existing listings in the 2019 NYC snapshot, how much can listing characteristics tell us about the advertised nightly price?

This is a historical regression exercise, not a current price recommendation. Advertised price is not realized revenue, and availability is not occupancy. The data combines text, identifiers, dates, coordinates, categories, counts, and missing values.

**Journey:** load → audit → split by host → training EDA → domain cleaning → engineer/impute/encode/scale → select features → cluster and flag anomalies → compare removal ablation → AutoViML model families → validation choice → final test assessment.

Run from the extracted repository using `requirements.txt`. For Colab, upload the extracted repository into `/content` and install the requirements in a fresh Python 3.12 runtime. Restart the runtime after installation, then run all cells. All required results are already executed in this copy.'''),code(setup),code("""
OUT=ROOT/'outputs'/'airbnb'; OUT.mkdir(parents=True,exist_ok=True)
raw=pd.read_csv(ROOT/'data'/'raw'/'AB_NYC_2019.csv')
raw.index.name='source_row'
display(raw.head())
schema=audit(raw,OUT,'raw')
"""),md('''## 1. Define quality rules and independent partitions

Remove exact duplicate records and duplicate listing IDs. Quarantine nonpositive price labels instead of inventing a price. Impossible locations, negative review counts, invalid availability, or nonpositive minimum nights are excluded using predeclared rules. High prices and long minimum stays remain: an unusual value is not automatically an error.

Hold out entire hosts with `GroupShuffleSplit`. A random row split could put multiple listings from the same host on both sides. Host IDs never become predictors. Validation selects the model; the test partition is reserved for final assessment.'''),code("""
dedup=raw.drop_duplicates().drop_duplicates('id',keep='first').copy()
valid=(dedup.price>0)&dedup.latitude.between(40,42)&dedup.longitude.between(-75,-72)&(dedup.minimum_nights>=1)&(dedup.number_of_reviews>=0)&dedup.availability_365.between(0,365)
quarantine=dedup.loc[~valid].copy(); quarantine.to_csv(OUT/'domain_quarantine.csv',index=True)
df=dedup.loc[valid].copy()
split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
dev_i,test_i=next(split.split(df,groups=df.host_id))
dev,test=df.iloc[dev_i],df.iloc[test_i]
train_i,val_i=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(dev,groups=dev.host_id))
train,val=dev.iloc[train_i],dev.iloc[val_i]
assert not (set(train.host_id)&set(val.host_id) or set(train.host_id)&set(test.host_id) or set(val.host_id)&set(test.host_id))
partitions=pd.concat([pd.DataFrame({'host_id':d.host_id,'partition':n},index=d.index) for n,d in [('train',train),('validation',val),('test',test)]]).sort_index()
partitions.to_csv(OUT/'split_manifest.csv',index_label='source_row')
flow={'raw':len(raw),'deduplicated':len(dedup),'domain_quarantined':len(quarantine),'eligible':len(df),'train':len(train),'validation':len(val),'test':len(test)}
save_json(flow,OUT/'row_flow.json');display(pd.Series(flow,name='rows').to_frame())
"""),md('''## 2. Detailed EDA before learned preprocessing

All price plots and detailed distribution decisions below use the training partition. Full-file completeness and schema auditing above do not tune a model. The automatic HTML profile complements the manual charts; it is a custom deterministic report, not an AI agent.

Questions: Where are fields missing? Is the price distribution skewed? Do room types and boroughs have different distributions? Is the geographic pattern plausible? Which numeric relationships are redundant?'''),code("""
auto_profile(train,OUT/'training_profile.html','NYC Airbnb — training-only automated profile')
fig,ax=plt.subplots(1,2,figsize=(13,4))
train.isna().mean().sort_values(ascending=False).head(8).mul(100).plot.bar(ax=ax[0],color='#277b91')
ax[0].set(title='Missing fields before preparation',ylabel='Missing rows (%)')
sns.histplot(np.log1p(train.price),bins=50,ax=ax[1],color='#277b91');ax[1].set(xlabel='log(1 + advertised nightly price in USD)',title='Price has a long right tail')
finish_plot(OUT/'eda_missing_price.png')
fig,ax=plt.subplots(1,2,figsize=(13,5))
sns.boxplot(data=train,x='room_type',y='price',showfliers=False,ax=ax[0]);ax[0].set(yscale='log',xlabel='',ylabel='Nightly price (USD, log scale)',title='Room type and asking price')
train.groupby('neighbourhood_group').price.median().sort_values().plot.barh(ax=ax[1],color='#277b91');ax[1].set(xlabel='Median nightly price (USD)',ylabel='',title='Borough medians, training data')
finish_plot(OUT/'eda_room_borough.png')
fig,ax=plt.subplots(1,2,figsize=(13,5))
sample=train.sample(min(6000,len(train)),random_state=SEED)
sc=ax[0].scatter(sample.longitude,sample.latitude,c=np.log1p(sample.price),s=5,alpha=.5,cmap='viridis');plt.colorbar(sc,ax=ax[0],label='log(1 + price)')
ax[0].set(xlabel='Longitude',ylabel='Latitude',title='Listing locations, no external map tiles')
cols=['price','minimum_nights','number_of_reviews','reviews_per_month','calculated_host_listings_count','availability_365']
sns.heatmap(train[cols].corr(method='spearman'),annot=True,fmt='.2f',cmap='vlag',center=0,ax=ax[1]);ax[1].set_title('Spearman associations')
finish_plot(OUT/'eda_geography_correlation.png')
"""),code("""
zero_review_missing=((train.number_of_reviews==0)&train.reviews_per_month.isna()).sum()
display(Markdown(f'''### Interpretation grounded in these outputs
- Median asking price is **${train.price.median():.0f}**, while the mean is **${train.price.mean():.0f}**. The gap motivates a log-target model; final errors are still reported in USD.
- **{zero_review_missing:,}** training listings have zero reviews and missing reviews-per-month. Filling those with zero expresses no observed reviews; it is different from replacing every missing rate with zero.
- Borough and room-type differences are associations. They do not establish a causal effect on price.
- A zero in availability is valid in this schema and does not prove full occupancy. Reviews are not a direct booking count.
- We retain rare expensive listings in validation and test. Removing them there would make evaluation artificially easy.'''))
"""),md('''## 3. Feature processing, imputation, scaling, and selection

Remove listing/host identifiers and host names. Keep a listing-name length feature instead of unrestricted text processing. Parse the last review, preserve its missingness, and express recency relative to the fixed 2019 snapshot date. Log-transform skewed counts.

Numerical median imputation and scaling fit on training only. Categorical imputation uses the training mode; one-hot encoding tolerates unseen categories and pools categories appearing fewer than 30 times in training. Remove constant columns, then select at most 24 features by a training-only F test against log price. This univariate filter can miss nonlinear interactions; AutoViML performs its own further feature reduction.

The source excerpt below is the exact preparation code called by this notebook.'''),code("""
print(inspect.getsource(airbnb_features));print(inspect.getsource(fit_transformer))
train_f,val_f,test_f=[airbnb_features(d) for d in [train,val,test]]
prep,xtrain=fit_transformer(train_f)
xval=pd.DataFrame(prep.transform(val_f),index=val.index,columns=xtrain.columns)
xtest=pd.DataFrame(prep.transform(test_f),index=test.index,columns=xtrain.columns)
(xtrain,xval,xtest),selected=select_features(xtrain,np.log1p(train.price),xval,xtest,out=OUT,k=24)
assert all(np.isfinite(a.to_numpy()).all() for a in [xtrain,xval,xtest])
save_json({'encoded_features':list(prep.get_feature_names_out()),'selected_features':selected,
           'missing_before_training':int(train_f.isna().sum().sum()),'missing_after_training':int(xtrain.isna().sum().sum())},OUT/'preparation_summary.json')
print('Selected design matrix:',xtrain.shape)
"""),md('''## 4. Clustering and anomaly elimination with an ablation

K-means compares k=2 through 6 using a fixed silhouette sample, and cluster profiles help interpret groups. Isolation Forest flags 2% of training rows based only on prepared predictors, not the price label. The 2% rate is a modeling assumption, not a measured ground-truth anomaly rate. DBSCAN provides a density-based comparison on a reproducible sample.

The removal experiment compares the same Ridge model with and without flagged training rows. Validation and test retain all eligible rows. Remove flagged training rows only if validation MAE improves; otherwise keep them and document why. Domain-invalid observations were already eliminated independently of this statistical rule.'''),code("""
km,iso,keep,assign=cluster_and_anomalies(xtrain,OUT)
profile=train[['price','minimum_nights','number_of_reviews','availability_365']].join(assign)
cp=profile.groupby('cluster').agg(rows=('price','size'),median_price=('price','median'),median_min_nights=('minimum_nights','median'),median_reviews=('number_of_reviews','median'),median_availability=('availability_365','median'))
cp.to_csv(OUT/'cluster_profiles.csv');display(cp)
fig,ax=plt.subplots(figsize=(9,5)); sc=ax.scatter(train.longitude,train.latitude,c=assign.cluster,cmap='tab10',s=3,alpha=.4);ax.set(xlabel='Longitude',ylabel='Latitude',title='Training clusters in geographic context');finish_plot(OUT/'cluster_map.png')
abl=[]
for label,mask in [('all_training',np.ones(len(train),dtype=bool)),('exclude_flagged',keep)]:
    m=Ridge(alpha=10).fit(xtrain.loc[mask],np.log1p(train.loc[mask,'price']))
    pv=np.expm1(m.predict(xval)).clip(0)
    abl.append({'policy':label,'training_rows':int(mask.sum()),**score(val.price,pv)})
abl=pd.DataFrame(abl);abl.to_csv(OUT/'anomaly_ablation.csv',index=False);display(abl)
use_removal=abl.iloc[1].MAE<abl.iloc[0].MAE
mask=keep if use_removal else np.ones(len(train),dtype=bool)
print('Statistical removal selected by validation:',use_removal)
save_json({'statistical_removal_selected':bool(use_removal),'domain_quarantine_rows':len(quarantine),'training_flagged':int((~keep).sum())},OUT/'anomaly_policy.json')
"""),md('''## 5. Build various models using AutoViML

Use a fixed, seeded sample of at most 4,000 training rows and 2,000 rows in each evaluation partition to keep the demonstration runnable on a laptop. This sample is saved in `model_sample_manifest.csv`; it does not change the original raw data or group split.

Compare a median baseline and three manual reference estimators with three real AutoViML runs: linear (`Boosting_Flag=None`), bagging (`False`), and CatBoost (`'CatBoost'`). AutoViML uses randomized search and automatic feature reduction. Its returned estimator may differ from the family label when its own heuristics intervene; inspect each `execution.json` for the actual class. The XGBoost option failed with a QuantileDMatrix compatibility error in this environment; the supported CatBoost option is used instead, with the failure documented in `docs/REPRODUCIBILITY.md`.

Train on log price. Select the family with the smallest validation MAE in USD. Report test MAE, RMSE, and R² without filtering expensive test listings. MAE is the primary metric because a typical dollar error is easier to interpret; RMSE exposes large misses. AutoViML's internal scores are not the external holdout result.'''),code("""
ix=xtrain.loc[mask].sample(min(4000,int(mask.sum())),random_state=SEED).index
iv=xval.sample(min(2000,len(xval)),random_state=SEED).index
it=xtest.sample(min(2000,len(xtest)),random_state=SEED).index
pd.concat([pd.Series(n,index=idx) for n,idx in [('train',ix),('validation',iv),('test',it)]]).rename('partition').to_csv(OUT/'model_sample_manifest.csv',index_label='source_row')
print(inspect.getsource(model_comparison))
results,predictions,winner=model_comparison(xtrain.loc[ix],train.loc[ix,'price'],xval.loc[iv],val.loc[iv,'price'],xtest.loc[it],test.loc[it,'price'],OUT/'models',inverse_log=True)
"""),code("""
best=results.iloc[0]
display(Markdown(f'''## 6. What the held-out results mean
The validation-selected model is **{winner}**. Its test MAE is **${best.test_MAE:.2f}**, RMSE is **${best.test_RMSE:.2f}**, and R² is **{best.test_R2:.3f}** on {len(it):,} held-out listings from unseen hosts.

The residual chart shows whether error grows at the expensive end. A log-target model often underpredicts luxury prices; exponentiating a log prediction estimates something closer to a conditional median and is not an unbiased estimate of the mean price. We do not apply an unvalidated bias correction.

This result applies to the fixed 2019 snapshot and the documented sample. It should not be described as current NYC pricing accuracy. The analysis uses review history and therefore represents existing listings, not newly created listings without history. Geographical fairness, property quality, and neighborhood effects need a separate review before operational use.'''))
""")]
write('01_airbnb_preparation.ipynb',air)

cl=[md('''# Part 1B — Delhi daily climate: prepare history without seeing tomorrow
Praneeth Kalangi · CMPE 255 Data Mining

**Question:** Can daily weather history predict tomorrow's mean temperature, and does preparing questionable measurements improve the result?

Use the Kaggle Daily Climate dataset's original training and test files. The task is **rolling one-day-ahead prediction**: once a day has occurred, its observed weather can inform the next forecast. This is not a single 114-day forecast from January 1.

**Journey:** inspect both schemas → reserve 2017 → train-only EDA → chronological quality rules and causal imputation → lag/rolling features → clustering and anomaly ablation → baseline/manual/AutoViML comparison → validation choice → 2017 test evaluation.'''),code(setup),code("""
OUT=ROOT/'outputs'/'climate';OUT.mkdir(parents=True,exist_ok=True)
raw=pd.read_csv(ROOT/'data'/'raw'/'DailyDelhiClimateTrain.csv')
external=pd.read_csv(ROOT/'data'/'raw'/'DailyDelhiClimateTest.csv')
display(raw.head());schema=audit(raw,OUT,'original_train')
print('Original test shape:',external.shape,'dates:',external.date.min(),external.date.max())
"""),md('''## 1. Calendar integrity and raw EDA

The files overlap on January 1, 2017. Keep the original test-file observation for that date and use training-file observations only through December 31, 2016. This policy is defined before scoring. Training uses 2013–2015, validation uses 2016, and the original 2017 test period stays held out.

Check duplicate dates, missing calendar days, pressure extremes, yearly seasonality, autocorrelation, and multivariate relationships before learned transformations.'''),code("""
raw['date']=pd.to_datetime(raw.date);external['date']=pd.to_datetime(external.date)
overlap=sorted(set(raw.date)&set(external.date)); print('Overlap dates:',overlap)
historical=raw.loc[raw.date<external.date.min()].copy()
eda=historical.loc[historical.date<'2016-01-01'].copy()
print('Historical duplicate dates:',historical.date.duplicated().sum())
calendar=pd.date_range(historical.date.min(),historical.date.max(),freq='D')
print('Historical missing calendar dates:',len(calendar.difference(historical.date)))
auto_profile(eda,OUT/'training_profile.html','Delhi daily climate — pre-2016 automated profile')
fig,ax=plt.subplots(2,2,figsize=(13,8))
for c,a in zip(['meantemp','humidity','wind_speed','meanpressure'],ax.flat):
    a.plot(eda.date,eda[c],lw=.7);a.set(title=c,xlabel='Date',ylabel=c)
finish_plot(OUT/'eda_raw_series.png')
fig,ax=plt.subplots(1,3,figsize=(15,4))
sns.boxplot(data=eda.assign(month=eda.date.dt.month),x='month',y='meantemp',ax=ax[0]);ax[0].set(title='Seasonal temperature pattern',ylabel='Mean temperature (°C)')
pd.plotting.autocorrelation_plot(eda.meantemp,ax=ax[1]);ax[1].set_xlim(0,400);ax[1].set_title('Raw temperature autocorrelation')
sns.heatmap(eda.drop(columns='date').corr(),annot=True,fmt='.2f',center=0,cmap='vlag',ax=ax[2]);ax[2].set_title('Raw numeric correlations')
finish_plot(OUT/'eda_seasonality_autocorrelation.png')
display(eda.nlargest(8,'meanpressure')[['date','meanpressure']])
"""),md('''## 2. Quality rules and causal imputation

Predeclare broad plausibility intervals: temperature −10 to 55°C, humidity 0–100%, wind speed 0–150 km/h, pressure 870–1085 hPa. These are screening assumptions for Delhi daily means, not a substitute for station metadata. The pre-2016 EDA window contains no violations of these intervals. The later calendar audit identifies pressure errors in 2016 and 2017; compare those records with neighboring days. Set implausible sensor fields to missing, preserving rows and a correction ledger.

Forward-fill predictors from the past. Keep a missingness indicator for each previous-day variable. Never backward-fill or interpolate across future observations. Do not impute a target temperature to create a training label. A training-only median fallback handles any remaining predictor gaps.

Removing rows from a time axis before constructing lags can silently turn a one-day lag into a multi-day lag. Preserve the daily calendar; anomaly exclusion happens only after feature creation.'''),code("""
combined=pd.concat([historical,external],ignore_index=True)
clean,ledger=climate_clean(combined)
ledger.to_csv(OUT/'domain_corrections.csv',index=False);display(ledger)
clean.to_csv(OUT/'calendar_with_invalid_fields_missing.csv')
print(inspect.getsource(climate_clean));print(inspect.getsource(climate_features))
x,y=climate_features(clean)
train_mask=x.index<'2016-01-01'; val_mask=(x.index>='2016-01-01')&(x.index<'2017-01-01'); test_mask=x.index>='2017-01-01'
tr,va,te=x.loc[train_mask],x.loc[val_mask],x.loc[test_mask]
ytr,yva,yte=y.loc[tr.index],y.loc[va.index],y.loc[te.index]
assert tr.index.max()<va.index.min() and va.index.max()<te.index.min()
pd.concat([pd.Series(n,index=idx) for n,idx in [('train',tr.index),('validation',va.index),('test',te.index)]]).rename('partition').to_csv(OUT/'split_manifest.csv',index_label='date')
save_json({'original_train':len(raw),'original_test':len(external),'overlap_policy':'test file takes precedence','overlap_dates':overlap,
           'train':len(tr),'validation':len(va),'test':len(te),'forecast_horizon':'rolling one day ahead'},OUT/'row_flow.json')
print('Feature rows by period:',len(tr),len(va),len(te))
display(tr.head())
"""),md('''## 3. Feature processing and selection

Every weather predictor is lagged at least one day. Rolling means and standard deviations apply `shift(1)` before rolling. The forecast date's seasonal sine/cosine and elapsed time are known in advance. Current-day humidity, wind, or pressure are not predictors.

Fit imputation and scaling on 2013–2015 only. Remove constant indicators and select at most 16 features using the training labels. The F filter measures one-feature association; redundant lag variables may survive. AutoViML further reduces features for its own runs.

The assertion below recalculates features after modifying future observations. Past feature rows must remain identical; this checks the direction of the transformations.'''),code("""
prep,xtr=fit_transformer(tr)
xva=pd.DataFrame(prep.transform(va),index=va.index,columns=xtr.columns)
xte=pd.DataFrame(prep.transform(te),index=te.index,columns=xtr.columns)
(xtr,xva,xte),selected=select_features(xtr,ytr,xva,xte,out=OUT,k=16)
changed=clean.copy();changed.loc[changed.index>='2016-01-01','meanpressure']=999
changed_x,_=climate_features(changed)
pd.testing.assert_frame_equal(x.loc[x.index<'2016-01-01'],changed_x.loc[x.index<'2016-01-01'])
assert all(np.isfinite(a.to_numpy()).all() for a in [xtr,xva,xte])
save_json({'selected_features':selected,'future_mutation_check':'passed','all_features_use_past_weather':True},OUT/'preparation_summary.json')
display(Markdown(f'''The historical input has **{historical.isna().sum().sum()}** explicit missing cells. The fixed plausibility check identifies **{len(ledger[ledger.date<'2016-01-01'])}** questionable fields before 2016 and **{len(ledger[ledger.date>='2016-01-01'])}** on later dates. A clean early window does not certify future measurement quality. Seasonal structure motivates calendar features; autocorrelation motivates lag baselines. A historical correlation with same-day temperature would not justify using same-day observations to predict it in advance.'''))
"""),md('''## 4. Cluster weather regimes and test anomaly removal

K-means compares standardized past-weather and calendar features. Inspect average original measurements by cluster to interpret weather regimes, while remembering that seasonality may drive these groups. Isolation Forest flags 2% of training feature rows. Compare Ridge with and without flagged rows on the entire 2016 validation period. Keep validation/test rows even when unusual.

If removal is selected, omit those supervised training examples only; do not remove days from the original calendar or erase the historical observations needed by later lags.'''),code("""
km,iso,keep,assign=cluster_and_anomalies(xtr,OUT)
cp=clean.loc[xtr.index].join(assign).groupby('cluster').agg(days=('meantemp','size'),mean_temp=('meantemp','mean'),mean_humidity=('humidity','mean'),mean_wind=('wind_speed','mean'),mean_pressure=('meanpressure','mean'))
cp.to_csv(OUT/'cluster_profiles.csv');display(cp)
fig,ax=plt.subplots(figsize=(12,4));ax.scatter(xtr.index,ytr,c=assign.cluster,cmap='tab10',s=8);ax.set(xlabel='Date',ylabel='Mean temperature (°C)',title='Training weather regimes');finish_plot(OUT/'weather_regimes.png')
abl=[]
for label,mask in [('all_training',np.ones(len(xtr),dtype=bool)),('exclude_flagged',keep)]:
    m=Ridge(alpha=10).fit(xtr.loc[mask],ytr.loc[mask]);abl.append({'policy':label,'training_rows':int(mask.sum()),**score(yva,m.predict(xva))})
abl=pd.DataFrame(abl);abl.to_csv(OUT/'anomaly_ablation.csv',index=False);display(abl)
use_removal=abl.iloc[1].MAE<abl.iloc[0].MAE
mask=keep if use_removal else np.ones(len(xtr),dtype=bool)
save_json({'statistical_removal_selected':bool(use_removal),'training_flagged':int((~keep).sum()),'invalid_sensor_fields_set_missing':len(ledger)},OUT/'anomaly_policy.json')
print('Selected training anomaly removal:',use_removal)
"""),md('''## 5. Model comparison including actual AutoViML runs

First record persistence (yesterday's temperature) and weekly-lag baselines. Then compare manual estimators and three AutoViML families on the same train/validation/test periods. Choose the best candidate by validation MAE; never choose from test scores.

**AutoViML limitation:** version 0.2.2 uses repeated/shuffled internal cross-validation and internal holdouts. It does not expose a temporal splitter in its public function. Its internal scores are unsuitable as a forecasting estimate. We fit it only on pre-2016 data and evaluate its predictions on external 2016/2017 periods. This limits, but does not remove, the mismatch in its internal hyperparameter selection. A separate rolling-origin Ridge check below supplies a strictly chronological diagnostic.'''),code("""
baseline_rows=[]
for name,col in [('Persistence','meantemp_lag1'),('Weekly lag','temp_lag7')]:
    baseline_rows.append({'model':name,**{'validation_'+k:v for k,v in score(yva,va[col]).items()},**{'test_'+k:v for k,v in score(yte,te[col]).items()}})
baselines=pd.DataFrame(baseline_rows);baselines.to_csv(OUT/'naive_baselines.csv',index=False);display(baselines.round(3))
results,predictions,winner=model_comparison(xtr.loc[mask],ytr.loc[mask],xva,yva,xte,yte,OUT/'models')
overall=pd.concat([baselines,results],ignore_index=True).sort_values('validation_MAE')
overall.to_csv(OUT/'all_model_comparison.csv',index=False);display(overall.round(3))
overall_winner=overall.iloc[0]['model']
if overall_winner in predictions: final_pred=predictions[overall_winner][1]
else: final_pred=te['meantemp_lag1' if overall_winner=='Persistence' else 'temp_lag7'].to_numpy()
pd.DataFrame({'actual':yte,'prediction':final_pred,'persistence':te.meantemp_lag1}).to_csv(OUT/'final_forecast.csv',index_label='date')
save_json({'winner':overall_winner,'selected_by':'2016 MAE','test_metrics':score(yte,final_pred),'forecast_protocol':'one-day-ahead with observed previous days'},OUT/'final_summary.json')
fig,ax=plt.subplots(figsize=(12,4));ax.plot(yte.index,yte,label='Observed',lw=1.5);ax.plot(yte.index,final_pred,label=overall_winner,lw=1);ax.plot(yte.index,te.meantemp_lag1,label='Persistence',alpha=.5,lw=.8);ax.set(xlabel='2017 date',ylabel='Mean temperature (°C)',title='Untouched test period: rolling one-day-ahead forecasts');ax.legend();finish_plot(OUT/'test_forecast.png')
"""),code("""
# Refit all learned steps inside each rolling-origin fold, using the pre-2016 raw features.
folds=[]
for fold,(a,b) in enumerate(TimeSeriesSplit(n_splits=4,test_size=120).split(tr),1):
    pipeline=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10))
    pipeline.fit(tr.iloc[a],ytr.iloc[a]);p=pipeline.predict(tr.iloc[b])
    folds.append({'fold':fold,'train_end':str(tr.index[a].max().date()),'test_start':str(tr.index[b].min().date()),'test_end':str(tr.index[b].max().date()),**score(ytr.iloc[b],p)})
rolling=pd.DataFrame(folds);rolling.to_csv(OUT/'rolling_origin_ridge.csv',index=False);display(rolling)
metrics=score(yte,final_pred)
display(Markdown(f'''## 6. Interpretation and limitations
Validation selects **{overall_winner}** across both learned and naive candidates. Test MAE is **{metrics['MAE']:.3f}°C**, RMSE is **{metrics['RMSE']:.3f}°C**, and R² is **{metrics['R2']:.3f}** on {len(yte)} forecast dates.

If persistence wins, that is a valid finding: additional model complexity did not earn its place on the validation period. A low error during this short 2017 period does not establish full-year or future-climate reliability. The rolling-origin table shows how much the manual Ridge result changes across historical windows.

The original Kaggle test period covers only part of 2017. It is not a full annual climate evaluation. Plausibility bounds need station-level validation; a flagged extreme could be real. The data supports historical prediction, not claims about the causes of climate change.'''))
""")]
write('02_climate_preparation.ipynb',cl)
print('Created',ROOT/'notebooks')
