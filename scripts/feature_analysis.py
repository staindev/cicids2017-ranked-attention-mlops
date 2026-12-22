"""Model-specific validation permutation importance; not a causal explanation."""
import json
import numpy as np,pandas as pd,torch,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT
from src.train import read,sample,evaluate
from src.evaluate import load_model
def main():
 torch.set_num_threads(4)
 x,y=read('validation');meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text());rng=np.random.default_rng(42);idx=sample(y,500,rng);x=x[idx];y=y[idx];model=load_model('ranked');base,_,_=evaluate(model,x,y)
 output=[]
 for j,k in enumerate(meta['features']):
  drops=[]
  for repeat in range(3):
   z=x.copy();z[:,j]=rng.permutation(z[:,j]);s,_,_=evaluate(model,z,y);drops.append(base['macro_f1']-s['macro_f1'])
  output.append({'feature':k,'train_mutual_information':meta['importance'][j],'mean_validation_macro_f1_drop':np.mean(drops),'std_drop':np.std(drops,ddof=1),'validation_rows':len(y),'baseline_macro_f1':base['macro_f1']})
 d=pd.DataFrame(output);d.to_csv(ROOT/'metrics/feature_importance.csv',index=False);d=d.sort_values('mean_validation_macro_f1_drop')
 plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(figsize=(7,5));ax.barh(d.feature,d.mean_validation_macro_f1_drop*100,xerr=d.std_drop*100,color='#168A84',error_kw={'ecolor':'#40546b','capsize':2});ax.axvline(0,color='#40546b',lw=.7);ax.set_xlabel('Validation macro-F1 decrease (percentage points)');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(ROOT/'figures/validation_permutation_importance.pdf')
if __name__=='__main__':main()
