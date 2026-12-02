"""Reproducible preparation helpers. All learned operations fit on training data."""
from pathlib import Path
import os, json, time, contextlib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_regression, VarianceThreshold
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit
from IPython.display import display, Markdown

SEED = 42
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.figsize': (10, 5), 'figure.dpi': 110})

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def finish_plot(path):
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.show()
    plt.close('all')

def audit(df, out, name):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(),
                          'missing_pct': df.isna().mean().mul(100).round(2),
                          'unique': df.nunique(dropna=True)})
    table.to_csv(out / f'{name}_schema.csv')
    display(table)
    print(f'{len(df):,} rows, {df.shape[1]} columns; exact duplicates: {df.duplicated().sum():,}')
    display(df.describe(include='all').T)
    return table

def auto_profile(df, path, title):
    """Small automated profiling report; complements, never replaces, manual EDA."""
    import html
    schema = pd.DataFrame({'type': df.dtypes.astype(str), 'missing': df.isna().sum(),
                           'missing_percent': (df.isna().mean()*100).round(2), 'unique': df.nunique()})
    content = f'<h1>{html.escape(title)}</h1><p>{len(df):,} rows; {df.shape[1]} columns; {df.duplicated().sum()} exact duplicates.</p>'
    content += '<h2>Types and completeness</h2>' + schema.to_html()
    content += '<h2>Numeric distributions</h2>' + df.describe().T.to_html()
    content += '<h2>Category frequencies</h2>'
    for c in df.select_dtypes(include=['object','category']):
        content += '<h3>'+html.escape(c)+'</h3>'+df[c].value_counts(dropna=False).head(15).to_frame('count').to_html()
    content += '<h2>Correlations (association, not causation)</h2>'+df.select_dtypes(include='number').corr().round(3).to_html()
    Path(path).write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px}table{border-collapse:collapse}th,td{border:1px solid #ddd;padding:7px}h1,h2{color:#17384d}</style>'+content)

def airbnb_features(df):
    """Features available for existing listings; not a cold-start price model."""
    x = df.drop(columns=['price', 'id', 'host_id', 'host_name', 'name', 'last_review']).copy()
    x['name_length'] = df['name'].fillna('').str.len()
    x['name_missing'] = df['name'].isna().astype(int)
    x['review_date_missing'] = df['last_review'].isna().astype(int)
    # Snapshot reference fixed before analysis; never use today's date for a 2019 snapshot.
    dates = pd.to_datetime(df['last_review'], errors='coerce')
    x['days_since_review'] = (pd.Timestamp('2019-07-09')-dates).dt.days.clip(lower=0)
    x['has_reviews'] = (df['number_of_reviews'] > 0).astype(int)
    # Zero is semantically justified only for listings explicitly reporting no reviews.
    x.loc[(df['number_of_reviews']==0)&x['reviews_per_month'].isna(),'reviews_per_month'] = 0
    for c in ['minimum_nights','number_of_reviews','calculated_host_listings_count']:
        x['log1p_'+c] = np.log1p(x[c].clip(lower=0))
        x = x.drop(columns=c)
    return x

def fit_transformer(x):
    nums = x.select_dtypes(include='number').columns.tolist()
    cats = x.columns.difference(nums).tolist()
    prep = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()), nums),
        ('category', make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False,min_frequency=30)),cats)
    ],verbose_feature_names_out=False)
    a = prep.fit_transform(x)
    names = prep.get_feature_names_out()
    return prep, pd.DataFrame(a, index=x.index,columns=names)

def select_features(x, y, *others, out, k=24):
    # Constant removal precedes univariate filtering; both fit on training only.
    vt=VarianceThreshold(); a=vt.fit_transform(x)
    cols=x.columns[vt.get_support()]
    sel=SelectKBest(f_regression,k=min(k,a.shape[1])).fit(a,y)
    selected=cols[sel.get_support()].tolist()
    scores=pd.DataFrame({'feature':cols,'F_score':sel.scores_,'selected':sel.get_support()}).sort_values('F_score',ascending=False)
    scores.to_csv(Path(out)/'feature_selection.csv',index=False)
    display(scores.head(30))
    for name,frame in zip(['train','validation','test'],(x,)+others):
        frame.loc[:,selected].to_csv(Path(out)/f'prepared_{name}_features.csv',index_label='source_row')
    return [frame.loc[:,selected].copy() for frame in (x,)+others], selected

def cluster_and_anomalies(x, out, k_values=range(2,7)):
    """X is already imputed/scaled on training; target is deliberately excluded."""
    out=Path(out)
    scores=[]; models={}
    for k in k_values:
        m=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(x)
        scores.append({'k':k,'silhouette':silhouette_score(x,m.labels_,sample_size=min(2000,len(x)),random_state=SEED),'inertia':m.inertia_})
        models[k]=m
    scores=pd.DataFrame(scores); scores.to_csv(out/'cluster_selection.csv',index=False)
    display(scores)
    best=int(scores.loc[scores.silhouette.idxmax(),'k']); km=models[best]
    iso=IsolationForest(contamination=0.02,n_estimators=150,random_state=SEED,n_jobs=2).fit(x)
    keep=iso.predict(x)==1
    assignments=pd.DataFrame({'cluster':km.labels_,'anomaly':~keep,'anomaly_score':-iso.score_samples(x)},index=x.index)
    assignments.to_csv(out/'cluster_anomaly_assignments.csv',index_label='source_row')
    # Density-based alternative: report noise as a diagnostic, not automatic deletion.
    sample=x.sample(min(2000,len(x)),random_state=SEED)
    db=DBSCAN(eps=1.5,min_samples=10).fit_predict(sample)
    save_json({'kmeans_k':best,'isolation_forest_training_removed':int((~keep).sum()),'contamination':0.02,
               'dbscan_sample_size':len(sample),'dbscan_noise_fraction':float(np.mean(db==-1)),
               'dbscan_clusters':len(set(db)-{-1}),'note':'DBSCAN eps=1.5 on standardized selected features; sensitivity depends on dimension.'},out/'clustering_summary.json')
    fig,ax=plt.subplots(1,2,figsize=(11,4)); ax[0].plot(scores.k,scores.silhouette,'o-');ax[0].set(xlabel='k',ylabel='Silhouette',title='Training cluster separation')
    ax[1].hist(assignments.anomaly_score,bins=40); ax[1].set(xlabel='Isolation Forest anomaly score',ylabel='Rows',title='Training anomaly scores')
    finish_plot(out/'cluster_diagnostics.png')
    return km, iso, keep, assignments

def score(y, p):
    return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p))}

def model_comparison(train_x, train_y, val_x, val_y, test_x, test_y, out, inverse_log=False, include_autoviml=True):
    """Tune on train internally; choose family on validation; report fixed test scores."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fitted={}; features={}; preds={}; results=[]
    candidates={'Median baseline':DummyRegressor(strategy='median'),'Ridge':Ridge(alpha=10),
                'Random forest':RandomForestRegressor(n_estimators=200,min_samples_leaf=5,max_features=.8,random_state=SEED,n_jobs=2),
                'Histogram boosting':HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=20,l2_regularization=2,random_state=SEED)}
    ytrain=np.asarray(np.log1p(train_y) if inverse_log else train_y)
    inv=lambda p: np.expm1(p).clip(0) if inverse_log else np.asarray(p)
    for name,m in candidates.items():
        start=time.time();m.fit(train_x,ytrain)
        pv,pt=inv(m.predict(val_x)),inv(m.predict(test_x))
        fitted[name]=m;preds[name]=(pv,pt);features[name]=list(train_x)
        results.append({'model':name,'engine':'scikit-learn','seconds':round(time.time()-start,2),**{'validation_'+k:v for k,v in score(val_y,pv).items()},**{'test_'+k:v for k,v in score(test_y,pt).items()}})
    if include_autoviml:
        from autoviml.Auto_ViML import Auto_ViML
        for name,flag in [('AutoViML linear',None),('AutoViML bagging',False),('AutoViML CatBoost','CatBoost')]:
            start=time.time();target='response_value'
            tr=train_x.reset_index(drop=True).copy();tr[target]=ytrain
            assert tr[target].notna().all(), 'Target assignment must be positional after resetting index'
            # No evaluation labels are sent to AutoViML.
            external=pd.concat([val_x,test_x],ignore_index=True)
            run=out/name.lower().replace(' ','_');run.mkdir(exist_ok=True)
            previous=Path.cwd()
            try:
                os.chdir(run)
                with open('run.log','w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    m,cols,tm,em=Auto_ViML(tr,target,external.copy(),sample_submission='',hyper_param='RS',
                        feature_reduction=True,scoring_parameter='rmse',Boosting_Flag=flag,
                        KMeans_Featurizer=False,Add_Poly=0,Stacking_Flag=False,Binning_Flag=False,
                        Imbalanced_Flag=False,GPU_flag=False,verbose=0)
                if not isinstance(em,pd.DataFrame) or target+'_predictions' not in em:
                    raise RuntimeError('AutoViML returned no prediction column; inspect run.log')
                p=inv(em[target+'_predictions'].to_numpy())
                pv,pt=p[:len(val_x)],p[len(val_x):]
                assert len(pt)==len(test_y) and np.isfinite(p).all()
                preds[name]=(pv,pt);fitted[name]=m;features[name]=list(cols)
                save_json({'status':'executed','returned_features':list(cols),'model_class':type(m).__name__},'execution.json')
                results.append({'model':name,'engine':'AutoViML','seconds':round(time.time()-start,2),**{'validation_'+k:v for k,v in score(val_y,pv).items()},**{'test_'+k:v for k,v in score(test_y,pt).items()}})
            finally:
                os.chdir(previous);plt.close('all')
            print(name,'completed in',round(time.time()-start,1),'seconds',flush=True)
    results=pd.DataFrame(results).sort_values('validation_MAE');results.to_csv(out/'model_comparison.csv',index=False)
    winner=results.iloc[0]['model']; pv,pt=preds[winner]
    pd.DataFrame({'actual':np.asarray(test_y),'prediction':pt,'residual':np.asarray(test_y)-pt},index=test_x.index).to_csv(out/'test_predictions.csv',index_label='source_row')
    save_json({'selected_on':'lowest validation MAE','winner':winner,'selected_features':features[winner],
               'test_metrics':score(test_y,pt),'train_rows':len(train_x),'validation_rows':len(val_x),'test_rows':len(test_x)},out/'model_summary.json')
    import joblib
    joblib.dump(fitted[winner],out/'selected_estimator.joblib')
    display(results.round(3));print('Selected by validation MAE:',winner)
    fig,ax=plt.subplots(1,2,figsize=(12,4)); ax[0].scatter(test_y,pt,s=9,alpha=.35);lims=[min(test_y.min(),pt.min()),max(test_y.max(),pt.max())];ax[0].plot(lims,lims,'k--');ax[0].set(xlabel='Actual',ylabel='Predicted',title='Untouched test predictions')
    ax[1].scatter(pt,np.asarray(test_y)-pt,s=9,alpha=.35);ax[1].axhline(0,color='black');ax[1].set(xlabel='Predicted',ylabel='Actual minus prediction',title='Residual diagnostic')
    finish_plot(out/'prediction_diagnostics.png')
    return results,preds,winner

def climate_clean(df):
    """Physical plausibility rules fixed independently of test outcomes."""
    d=df.copy();d['date']=pd.to_datetime(d['date'],errors='coerce')
    d=d.dropna(subset=['date']).sort_values('date').drop_duplicates('date',keep='first').set_index('date').asfreq('D')
    rules={'meantemp':(-10,55),'humidity':(0,100),'wind_speed':(0,150),'meanpressure':(870,1085)}
    ledger=[]
    for c,(lo,hi) in rules.items():
        d[c]=pd.to_numeric(d[c],errors='coerce')
        bad=d[c].notna()&~d[c].between(lo,hi)
        for dt,value in d.loc[bad,c].items():ledger.append({'date':str(dt.date()),'column':c,'value':value,'action':'set missing; predictor forward fill only'})
        d.loc[bad,c]=np.nan
    # Do not fill targets. Predictor history uses only observations available by forecast origin.
    return d,pd.DataFrame(ledger,columns=['date','column','value','action'])

def climate_features(clean):
    filled=clean.ffill()
    x=pd.DataFrame(index=clean.index)
    for c in clean:
        x[c+'_lag1']=filled[c].shift(1)
        x[c+'_was_missing_lag1']=clean[c].isna().astype(int).shift(1)
    for lag in [2,3,7,14]:x[f'temp_lag{lag}']=filled.meantemp.shift(lag)
    for w in [3,7,14]:
        x[f'temp_roll{w}']=filled.meantemp.shift(1).rolling(w).mean()
        x[f'temp_std{w}']=filled.meantemp.shift(1).rolling(w).std()
    day=x.index.dayofyear
    x['year_sin']=np.sin(2*np.pi*day/365.25);x['year_cos']=np.cos(2*np.pi*day/365.25)
    x['trend_days']=(x.index-pd.Timestamp('2013-01-01')).days
    # Earliest 14 days have insufficient observed history; missing targets never become labels.
    valid=x.index>=clean.index.min()+pd.Timedelta(days=14)
    valid &= clean.meantemp.notna()
    return x.loc[valid],clean.loc[valid,'meantemp']
