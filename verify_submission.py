"""Verify substantive artifact invariants without retraining or generating results."""
from pathlib import Path
import argparse,json,hashlib,re,subprocess
import pandas as pd
import numpy as np
import nbformat
from PIL import Image

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--allow-unpublished',action='store_true');a=p.parse_args()
checks=[]
def check(condition,label):
    if not condition:raise AssertionError(label)
    checks.append(label)

manifest=json.loads((root/'data/manifest.json').read_text())
for item in manifest['files']:
    f=root/item['file'];check(hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256'],'Raw hash: '+f.name)

for name in ['01_airbnb_preparation','02_climate_preparation','03_agentic_eda']:
    nb=nbformat.read(root/'notebooks'/f'{name}.ipynb',as_version=4)
    codes=[c for c in nb.cells if c.cell_type=='code']
    check(all(c.execution_count is not None for c in codes),'Every code cell executed: '+name)
    check(not any(o.output_type=='error' or ('Traceback (most recent call last)' in str(o.get('text',''))) for c in codes for o in c.outputs),'No execution errors: '+name)
    check((root/'reports'/f'{name}.html').stat().st_size>1000,'HTML export: '+name)

split=pd.read_csv(root/'outputs/airbnb/split_manifest.csv')
hosts={k:set(d.host_id) for k,d in split.groupby('partition')}
check(not(hosts['train']&hosts['test'] or hosts['train']&hosts['validation'] or hosts['validation']&hosts['test']),'Airbnb host-disjoint partitions')
dates=pd.read_csv(root/'outputs/climate/split_manifest.csv',parse_dates=['date'])
check(dates.loc[dates.partition=='train','date'].max()<dates.loc[dates.partition=='validation','date'].min()<dates.loc[dates.partition=='test','date'].min(),'Climate chronological boundaries')
for dataset in ['airbnb','climate']:
    out=root/'outputs'/dataset
    for part in ['train','validation','test']:
        f=out/f'prepared_{part}_features.csv';frame=pd.read_csv(f,index_col=0)
        check(len(frame)>0 and np.isfinite(frame.to_numpy()).all(),f'Finite prepared features: {dataset} {part}')
    table=pd.read_csv(out/'models/model_comparison.csv')
    check((table.engine=='AutoViML').sum()==3,'Three AutoViML results: '+dataset)
    for family in ['linear','bagging','catboost']:
        run=out/'models'/f'autoviml_{family}'
        evidence=json.loads((run/'execution.json').read_text())
        check(evidence['status']=='executed' and len(evidence['returned_features'])>0,f'Executed AutoViML: {dataset} {family}')
        check((run/'run.log').stat().st_size>1000,f'AutoViML log: {dataset} {family}')
    summary=json.loads((out/'models/model_summary.json').read_text())
    check(table.sort_values('validation_MAE').iloc[0]['model']==summary['winner'],'Winner chosen by validation: '+dataset)
    predictions=pd.read_csv(out/'models/test_predictions.csv')
    check(len(predictions)==summary['test_rows'] and predictions[['actual','prediction']].notna().all().all(),'Test prediction completeness: '+dataset)
    scores=pd.read_csv(out/'cluster_selection.csv')
    check(set(scores.k)==set(range(2,7)),'K-means k comparison: '+dataset)

for dataset in ['airbnb','climate']:
    out=root/'outputs/agent'/dataset
    meta=json.loads((out/'run_summary.json').read_text());check(meta['status']=='executed','Real agent run summary: '+dataset)
    names=[]
    for step in [1,2,3]:
        trace=json.loads((out/f'step_{step}_trace.json').read_text())
        msgs=trace['messages']
        check(any(m.get('tool_calls') for m in msgs),f'Assistant tool call: {dataset} {step}')
        check(any(m.get('type')=='tool' for m in msgs),f'Actual tool observation: {dataset} {step}')
        names+=trace['tool_calls']
    check({'explain_data','describe_dataset','visualize_missing','generate_sweetviz_report'}<=set(names),'All EDA tools recorded: '+dataset)
    check(any(out.glob('*.png')),'Agent figure exported: '+dataset)
    check(any(out.glob('*.html')),'Agent HTML report exported: '+dataset)

for f in (root/'outputs').rglob('*.png'):
    with Image.open(f) as im:im.verify()
checks.append('All exported PNG files decode')
for name in ['Part1A_Airbnb_Walkthrough','Part1B_Climate_Walkthrough','Part2_Agentic_EDA_Walkthrough']:
    f=root/'videos'/f'{name}.mp4'
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(f)],text=True))
    check({'video','audio'}<=set(s['codec_type'] for s in meta['streams']),'Video and audio streams: '+name)
    check(float(meta['format']['duration'])>120,'Substantive video duration: '+name)
    check(f.stat().st_size<100*1024*1024,'Video within individual GitHub file limit: '+name)

links=json.loads((root/'submission_links.json').read_text());pending=[k for k,v in links.items() if not v.strip()]
summary={'local_artifacts':'passed','checks_passed':len(checks),'checks':checks,'publication_ready':not pending,'missing_publication_fields':pending}
(root/'verification_report.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='checks'},indent=2))
if pending and not a.allow_unpublished:raise SystemExit('Local artifacts verified; real public links are required before submission.')
