"""Collect actual run metadata and real HTTP responses, without screenshot dependency."""
import json,subprocess,sys,time,os,urllib.request
import mlflow
from src.common import ROOT,save_json
mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'tracking.db'))
e=mlflow.get_experiment_by_name('CICIDS2017-ranked-attention')
rows=mlflow.search_runs([e.experiment_id],output_format='list')
save_json(ROOT/'evidence/mlflow_runs.json',[{'run_id':r.info.run_id,'name':r.info.run_name,'status':r.info.status,'params':r.data.params,'metrics':r.data.metrics,'artifact_uri':r.info.artifact_uri} for r in rows])
meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text())
def call(url,body=None):
 data=json.dumps(body).encode() if body is not None else None
 req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=20) as r:return json.loads(r.read())
for name in ['ann','ranked']:
 env=os.environ.copy();env['CIC_MODEL']=name;env['CIC_RUNTIME']=str(ROOT/'runtime'/f'http_{name}')
 with open(ROOT/'evidence'/f'http_{name}_server.log','w') as f:
  p=subprocess.Popen([sys.executable,'-m','uvicorn','src.api:app','--host','127.0.0.1','--port','8001'],env=env,stdout=f,stderr=subprocess.STDOUT)
  try:
   base='http://127.0.0.1:8001'
   for _ in range(40):
    try:h=call(base+'/health');break
    except Exception:time.sleep(.5)
   else:raise RuntimeError('Server did not start')
   s=call(base+'/schema');r=call(base+'/predict',{'features':dict(zip(meta['features'],meta['median']))});b=call(base+'/feedback',{'prediction_id':r['prediction_id'],'label':'BENIGN'})
   save_json(ROOT/'evidence'/f'http_{name}_prediction.json',{'health':h,'schema':s,'prediction':r,'feedback':b,'note':'Actual HTTP requests to local Uvicorn process. Input is train medians, not a measured flow.'})
  finally:p.terminate();p.wait(timeout=15)
