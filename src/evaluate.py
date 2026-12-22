import json,torch,numpy as np,pandas as pd
from sklearn.metrics import confusion_matrix,classification_report
from .common import ROOT,save_json,sha
from .model import make_model
from .train import read,evaluate
def load_model(name):
 p=ROOT/'artifacts'/f'{name}.pt';obj=torch.load(p,map_location='cpu',weights_only=True);m=make_model(obj['model'],obj['f'],**obj['kwargs']);m.load_state_dict(obj['state']);m.eval();return m
def main():
 torch.set_num_threads(4);meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text());x,y=read('test');chosen=json.loads((ROOT/'artifacts/selected.json').read_text());m=load_model(chosen['model']);scores,p,_=evaluate(m,x,y)
 report=classification_report(y,p,labels=np.arange(15),target_names=meta['classes'],output_dict=True,zero_division=0)
 cm=confusion_matrix(y,p,labels=np.arange(15));save_json(ROOT/'metrics/test.json',{'model':chosen['model'],'model_sha256':sha(ROOT/'artifacts'/f"{chosen['model']}.pt"),'rows':len(y),'metrics':scores,'per_class':report,'confusion_matrix':cm.tolist(),'classes':meta['classes']});print(scores,flush=True)
 # Prespecified fixed-checkpoint comparison on the same holdout; no selection from test.
 comparison=[]
 for name in ('ann','unmasked','ranked'):
  if name==chosen['model']: sm,pr=scores,p
  else:sm,pr,_=evaluate(load_model(name),x,y)
  comparison.append({'model':name,**sm})
  if name=='ranked':
   save_json(ROOT/'metrics/ranked_test.json',{'model':'ranked','rows':len(y),'metrics':sm,'classes':meta['classes'],'confusion_matrix':confusion_matrix(y,pr,labels=np.arange(15)).tolist(),'per_class':classification_report(y,pr,labels=np.arange(15),target_names=meta['classes'],output_dict=True,zero_division=0)})
 pd.DataFrame(comparison).to_csv(ROOT/'metrics/test_comparison.csv',index=False)
 registry=pd.read_csv(ROOT/'metrics/validation_comparison.csv')
 save_json(ROOT/'artifacts/model_registry.json',{r['model']:{'sha256':r['sha256'],'validation_macro_f1':float(r['macro_f1'])} for _,r in registry.iterrows()})
 # training feature distribution reference, in deployed transformed coordinates
 tr,_=read('train');bins=np.linspace(-12,12,25);hist=np.array([np.histogram(tr[:,i],bins)[0] for i in range(tr.shape[1])]);save_json(ROOT/'artifacts/monitor_reference.json',{'bins':bins.tolist(),'probabilities':(hist/hist.sum(1,keepdims=True)).tolist(),'baseline_macro_f1':scores['macro_f1'],'baseline_accuracy':scores['accuracy']})
if __name__=='__main__':main()
