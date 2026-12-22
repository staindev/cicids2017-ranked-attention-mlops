import json
from fastapi.testclient import TestClient
from src.api import app
from src.common import ROOT,save_json
from pathlib import Path
meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text())
with TestClient(app) as c:
 h=c.get('/health');h.raise_for_status();s=c.get('/schema');s.raise_for_status()
 data={'features':dict(zip(meta['features'],meta['median']))}
 p=c.post('/predict',json=data);p.raise_for_status()
 bad=c.post('/predict',json={'features':{}});assert bad.status_code==422
 f=c.post('/feedback',json={'prediction_id':p.json()['prediction_id'],'label':meta['classes'][0]});f.raise_for_status()
 save_json(ROOT/'evidence'/f"api_smoke_{h.json()['model']}.json",{'health':h.json(),'schema':s.json(),'prediction':p.json(),'invalid_schema_status':bad.status_code,'feedback':f.json(),'note':'Local TestClient request, not a Docker or GitHub Actions execution; median vector is a smoke input, not a measured flow.'})
 print('API smoke checks passed')
