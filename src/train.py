import argparse,time,copy,os
import numpy as np, pandas as pd, torch, yaml
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, precision_score, recall_score
from .common import ROOT,save_json,sha
from .model import make_model
def read(which):
 z=np.load(ROOT/'data/processed'/f'{which}.npz');return z['x'],z['y']
def metrics(y,p):
 return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',labels=np.arange(15),zero_division=0)),'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_precision':float(precision_score(y,p,average='macro',labels=np.arange(15),zero_division=0)),'macro_recall':float(recall_score(y,p,average='macro',labels=np.arange(15),zero_division=0))}
def evaluate(model,x,y,batch=2048,probs=False):
 model.eval();pred=[];ps=[];loss=0.
 with torch.inference_mode():
  for i in range(0,len(y),batch):
   out=model(torch.from_numpy(x[i:i+batch])); yy=torch.from_numpy(y[i:i+batch]);loss+=nn.functional.cross_entropy(out,yy,reduction='sum').item()
   pred.append(out.argmax(1).numpy())
   if probs:ps.append(out.softmax(1).numpy())
 p=np.concatenate(pred);return {**metrics(y,p),'cross_entropy':loss/len(y)},p,np.concatenate(ps) if probs else None
def sample(y,cap,rng):
 return rng.permutation(np.concatenate([rng.choice(np.flatnonzero(y==k),min(cap,int((y==k).sum())),replace=False) for k in range(15)]))
def main():
 p=argparse.ArgumentParser();p.add_argument('--no-mlflow',action='store_true');p.add_argument('--params',default=str(ROOT/'params.yaml'));a=p.parse_args();cfg=yaml.safe_load(open(a.params))
 torch.set_num_threads(cfg['threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);x,y=read('train');vx,vy=read('validation')
 rng=np.random.default_rng(cfg['seed']);v_idx=sample(vy,1000,rng)
 # For validation checkpoint selection we use a fixed class-stratified subset; final
 # validation on every row determines the champion. Holdout test is not opened here.
 history=[];runs=[]
 if not a.no_mlflow:
  import mlflow
  mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'tracking.db'));mlflow.set_experiment('CICIDS2017-ranked-attention')
 for name in cfg['models']:
  start=time.time();torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed']);kwargs={k:cfg[k] for k in ('d','heads','layers','dropout')};model=make_model(name,x.shape[1],**kwargs);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-4)
  best=-1;best_state=None;best_epoch=0;runhist=[];pools=[rng.permutation(np.flatnonzero(y==k)) for k in range(15)];seen=set()
  for epoch in range(1,cfg['epochs']+1):
   cap=cfg['cap_per_class']; groups=[]
   for pool in pools:
    n=len(pool); m=min(cap,n); start_index=((epoch-1)*cap)%n; groups.append(pool[(start_index+np.arange(m))%n])
   ids=rng.permutation(np.concatenate(groups));seen.update(ids.tolist());counts=np.bincount(y[ids],minlength=15);alpha=np.minimum(10,np.sqrt(counts.max()/np.maximum(counts,1)));alpha=alpha/(np.sum(alpha*counts)/len(ids));alpha=torch.tensor(alpha,dtype=torch.float32)
   model.train();total=0;ce_total=0;correct=0
   for i in range(0,len(ids),cfg['batch_size']):
    ix=ids[i:i+cfg['batch_size']];xx=torch.from_numpy(x[ix]);yy=torch.from_numpy(y[ix]);out=model(xx);ce=nn.functional.cross_entropy(out,yy,reduction='none')
    # Per-epoch cap preserves all rare rows and rotates majority rows, with square-root
    # inverse-frequency weighting plus focal modulation. No resampling of holdouts.
    loss=(alpha[yy]*(1-torch.exp(-ce))**cfg['focal_gamma']*ce).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=loss.item()*len(ix);ce_total+=ce.detach().sum().item();correct+=int((out.argmax(1)==yy).sum())
   t,_,_=evaluate(model,vx[v_idx],vy[v_idx])
   row={'model':name,'epoch':epoch,'trained_rows':len(ids),'cumulative_unique_train_rows':len(seen),'train_focal_loss':total/len(ids),'train_cross_entropy':ce_total/len(ids),'train_accuracy':correct/len(ids),'validation_cross_entropy':t['cross_entropy'],'validation_accuracy':t['accuracy'],'validation_macro_f1':t['macro_f1']};history.append(row);runhist.append(row)
   print(row,flush=True)
   if t['macro_f1']>best:best=t['macro_f1'];best_state=copy.deepcopy(model.state_dict());best_epoch=epoch
  model.load_state_dict(best_state);v,_,_=evaluate(model,vx,vy)
  ckpt=ROOT/'artifacts'/f'{name}.pt';torch.save({'state':best_state,'model':name,'f':x.shape[1],'kwargs':kwargs},ckpt)
  r={'model':name,'best_epoch':best_epoch,'parameters':sum(p.numel() for p in model.parameters()),'unique_train_rows':len(seen),'train_population':len(y),'seconds':time.time()-start,**v,'sha256':sha(ckpt)};runs.append(r)
  if not a.no_mlflow:
   with mlflow.start_run(run_name=name):
    mlflow.log_params({**{k:str(v) for k,v in cfg.items()},'model':name,'features':x.shape[1],'parameters':r['parameters'],'best_epoch':best_epoch,'data_manifest_sha256':sha(ROOT/'data/raw/manifest.json')})
    for h in runhist:mlflow.log_metrics({k:v for k,v in h.items() if k not in ('model','epoch')},step=h['epoch'])
    mlflow.log_metrics({f'full_val_{k}':v for k,v in r.items() if isinstance(v,(int,float))})
    mlflow.log_artifact(str(ckpt));mlflow.log_artifact(str(ROOT/'data/processed/preprocessor.json'))
  pd.DataFrame(history).to_csv(ROOT/'metrics/training_history.csv',index=False);pd.DataFrame(runs).to_csv(ROOT/'metrics/validation_comparison.csv',index=False)
  print('FULL VALIDATION',r,flush=True)
 champion=max(runs,key=lambda r:r['macro_f1']);save_json(ROOT/'artifacts/selected.json',champion)
if __name__=='__main__':main()
