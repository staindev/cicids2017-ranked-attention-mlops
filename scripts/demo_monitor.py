import json,uuid
import numpy as np,torch
from src.common import ROOT,save_json
from src.train import read
from src.evaluate import load_model
from src.monitor import report
def main():
 torch.set_num_threads(2);x,y=read('test');m=json.loads((ROOT/'data/processed/preprocessor.json').read_text());sel=json.loads((ROOT/'artifacts/selected.json').read_text());net=load_model(sel['model']);ix=np.random.default_rng(42).choice(len(y),500,replace=False)
 for stress in (False,True):
  z=x[ix].copy()
  if stress:z[:,:4]=np.clip(z[:,:4]+5,-12,12)
  with torch.inference_mode():p=net(torch.tensor(z)).softmax(1).numpy()
  path=ROOT/'runtime'/('stress' if stress else 'normal');path.mkdir(parents=True,exist_ok=True)
  with open(path/'predictions.jsonl','w') as pred,open(path/'feedback.jsonl','w') as feed:
   for j,i in enumerate(ix):
    k=int(p[j].argmax());u=str(uuid.uuid4());pred.write(json.dumps({'prediction_id':u,'model_sha256':sel['sha256'],'label':m['classes'][k],'confidence':float(p[j,k]),'features':z[j].tolist()})+'\n');feed.write(json.dumps({'prediction_id':u,'label':m['classes'][int(y[i])]})+'\n')
  r=report(path);r['scenario']='synthetic covariate shift, original labels retained' if stress else 'held-out flow replay';save_json(ROOT/'metrics'/f'monitor_{path.name}.json',r)
if __name__=='__main__':main()
