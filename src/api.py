import json,uuid,datetime,os,math,threading
from pathlib import Path
import numpy as np, torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from .common import ROOT,sha
from .prepare import transform
from .evaluate import load_model
app=FastAPI(title='CICIDS2017 flow classifier')
lock=threading.Lock()
runtime=Path(os.environ.get('CIC_RUNTIME',ROOT/'runtime'));runtime.mkdir(parents=True,exist_ok=True)
meta=None;model=None;digest=None;model_name=None
def initialize():
 global meta,model,digest,model_name
 if model is not None:return
 meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text());sel=json.loads((ROOT/'artifacts/selected.json').read_text());model_name=os.environ.get("CIC_MODEL",sel["model"]);registry=json.loads((ROOT/"artifacts/model_registry.json").read_text());
 if model_name not in registry:raise RuntimeError("Unknown model release")
 p=ROOT/'artifacts'/f"{model_name}.pt"
 digest=sha(p)
 if digest!=registry[model_name]['sha256']:raise RuntimeError('Checkpoint checksum mismatch')
 torch.set_num_threads(2);model=load_model(model_name)
class Request(BaseModel):
 features:dict[str,float]
class Feedback(BaseModel):
 prediction_id:str
 label:str
def append(name,item):
 with lock,open(runtime/name,'a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
@app.get('/health')
def health():
 initialize();return {'status':'ok','model':model_name,'model_sha256':digest}
@app.get('/schema')
def schema():
 initialize();return {'features':meta['features'],'classes':meta['classes']}
@app.post('/predict')
def predict(req:Request):
 initialize()
 if set(req.features)!=set(meta['features']) or not all(math.isfinite(v) for v in req.features.values()):raise HTTPException(422,'Expected exact finite numeric feature schema')
 z=transform([[req.features[k] for k in meta['features']]],meta)
 with torch.inference_mode():p=model(torch.tensor(z)).softmax(1).numpy()[0]
 i=int(p.argmax());record={'prediction_id':str(uuid.uuid4()),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'label':meta['classes'][i],'confidence':float(p[i]),'model_sha256':digest}
 append('predictions.jsonl',{**record,'features':z[0].tolist()});return record
@app.post('/feedback')
def feedback(req:Feedback):
 initialize()
 if req.label not in meta['classes']:raise HTTPException(422,'Unknown label')
 path=runtime/'predictions.jsonl'
 if not path.exists() or not any(json.loads(s)['prediction_id']==req.prediction_id for s in path.read_text().splitlines()):raise HTTPException(404,'Unknown prediction')
 append('feedback.jsonl',req.model_dump());return {'status':'recorded'}
