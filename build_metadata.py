from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,subprocess,sys

root=Path(__file__).resolve().parent
sources={'AB_NYC_2019.csv':('dgomonov/new-york-city-airbnb-open-data','https://www.kaggle.com/api/v1/datasets/download/dgomonov/new-york-city-airbnb-open-data'),
         'DailyDelhiClimateTrain.csv':('sumanthvrao/daily-climate-time-series-data','https://www.kaggle.com/api/v1/datasets/download/sumanthvrao/daily-climate-time-series-data'),
         'DailyDelhiClimateTest.csv':('sumanthvrao/daily-climate-time-series-data','https://www.kaggle.com/api/v1/datasets/download/sumanthvrao/daily-climate-time-series-data')}
items=[]
for name,(slug,url) in sources.items():
    p=root/'data/raw'/name
    items.append({'file':'data/raw/'+name,'kaggle_dataset':slug,'download_endpoint':url,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(root/'data/manifest.json').write_text(json.dumps({'retrieved_utc_date':'2026-12-02','files':items},indent=2))
(root/'environment').mkdir(exist_ok=True)
label=sys.argv[1] if len(sys.argv)>1 else 'part1'
frozen=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(root/'environment'/f'{label}-freeze.txt').write_text(frozen)
(root/'environment'/f'{label}-runtime.json').write_text(json.dumps({'python':sys.version,'platform':sys.platform,'generated_utc':datetime.now(timezone.utc).isoformat()},indent=2))
