"""Leakage-aware cleaning, exact holdout splits, train-fitted transforms."""
import gc,re,unicodedata
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from .common import ROOT,save_json
from .acquire import NAMES
SEED=42
CLASSES=['BENIGN','Bot','DDoS','DoS GoldenEye','DoS Hulk','DoS Slowhttptest','DoS slowloris','FTP-Patator','Heartbleed','Infiltration','PortScan','SSH-Patator','Web Attack - Brute Force','Web Attack - Sql Injection','Web Attack - XSS']
def norm_label(s):
 t=unicodedata.normalize('NFKC',str(s)).strip()
 if t.startswith('Web Attack'):
  for k in ['Brute Force','Sql Injection','XSS']:
   if k.lower() in t.lower():return 'Web Attack - '+k
 return t
def split_indices(y,seed=SEED):
 idx=np.arange(len(y));tr,tmp=train_test_split(idx,test_size=.30,stratify=y,random_state=seed)
 va,te=train_test_split(tmp,test_size=.50,stratify=y[tmp],random_state=seed)
 return tr,va,te
def transform(x,meta):
 a=np.asarray(x,dtype=np.float32)
 a=np.where(np.isfinite(a),a,np.asarray(meta['median'],np.float32))
 a=np.sign(a)*np.log1p(np.abs(a))
 return np.clip((a-np.asarray(meta['mean'],np.float32))/np.asarray(meta['scale'],np.float32),-12,12).astype('float32')
def main():
 out=ROOT/'data/processed';out.mkdir(parents=True,exist_ok=True)
 chunks=[];ys=[];files=[]; columns=None
 for fname in NAMES:
  total=0
  for df in pd.read_csv(ROOT/'data/raw'/fname,encoding='latin1',chunksize=100000,low_memory=False):
   df.columns=df.columns.str.strip()
   labels=df.pop('Label').map(norm_label)
   unknown=set(labels)-set(CLASSES)
   if unknown: raise ValueError(f'Unknown labels: {unknown}')
   df=df.drop(columns=[c for c in df.columns if c.lower() in {'flow id','source ip','destination ip','timestamp','source port','destination port'} or c.startswith('Unnamed')],errors='ignore')
   if columns is None:columns=list(df.columns)
   if list(df.columns)!=columns:raise ValueError('Inconsistent schema')
   x=df.apply(pd.to_numeric,errors='coerce').astype('float32').replace([np.inf,-np.inf],np.nan)
   chunks.append(x);ys.append(labels.map({k:i for i,k in enumerate(CLASSES)}).to_numpy('int16'));total+=len(x)
  files.append({'file':fname,'rows':total});print(fname,total,flush=True)
 x=pd.concat(chunks,ignore_index=True);y=np.concatenate(ys);del chunks,ys;gc.collect()
 raw_counts=np.bincount(y,minlength=len(CLASSES));missing=int(x.isna().sum().sum())
 hashes=pd.util.hash_pandas_object(x,index=False).to_numpy()
 h=pd.DataFrame({'hash':hashes,'label':y});conflict=h.groupby('hash').label.nunique();bad=conflict[conflict>1].index
 conflict_mask=h.hash.isin(bad).to_numpy(); duplicate=h.hash.duplicated().to_numpy()
 keep=~(conflict_mask|duplicate);del h,conflict,hashes
 x=x.loc[keep].reset_index(drop=True);y=y[keep];gc.collect()
 tr,va,te=split_indices(y)
 # only training observations enter feature selection, imputation and scale
 rng=np.random.default_rng(SEED)
 rank_sample=np.concatenate([rng.choice(tr[y[tr]==k],min(3000,int(np.sum(y[tr]==k))),replace=False) for k in range(len(CLASSES))])
 train_sample=x.iloc[rank_sample]
 constants=[c for c in columns if train_sample[c].nunique(dropna=True)<=1]
 eligible=[c for c in columns if c not in constants]
 a=train_sample[eligible].to_numpy(dtype='float32');med=np.nanmedian(a,axis=0);a=np.where(np.isfinite(a),a,med)
 a=np.sign(a)*np.log1p(np.abs(a))
 scores=mutual_info_classif(a,y[rank_sample],random_state=SEED,n_neighbors=3)
 rank=np.argsort(-scores,kind='stable')
 # discard nearly identical features, using training sample only
 corr=np.nan_to_num(np.corrcoef(a,rowvar=False))
 selected=[]
 for i in rank:
  if all(abs(corr[i,j])<.995 for j in selected):selected.append(i)
  if len(selected)>=16:break
 names=[eligible[i] for i in selected]
 full_train=x.iloc[tr][names].to_numpy(dtype='float32'); med=np.nanmedian(full_train,axis=0)
 full_train=np.where(np.isfinite(full_train),full_train,med);v=np.sign(full_train)*np.log1p(np.abs(full_train))
 mean=v.mean(axis=0,dtype='float64');scale=v.std(axis=0,dtype='float64');scale=np.maximum(scale,1e-6)
 meta={'features':names,'importance':[float(scores[i]) for i in selected],'median':med.tolist(),'mean':mean.tolist(),'scale':scale.tolist(),'classes':CLASSES,'rank_rule':'descending train-only class-stratified mutual information; remove |correlation| >= .995','source_features':columns,'constant_on_ranking_sample':constants,'seed':SEED}
 save_json(out/'preprocessor.json',meta)
 for k,idx in [('train',tr),('validation',va),('test',te)]:
  z=transform(x.iloc[idx][names],meta)
  np.savez(out/f'{k}.npz',x=z,y=y[idx].astype('int64'),row_id=idx)
 counts={k:np.bincount(y[i],minlength=len(CLASSES)).tolist() for k,i in [('train',tr),('validation',va),('test',te)]}
 save_json(ROOT/'metrics/data_summary.json',{'files':files,'raw_rows':int(sum(raw_counts)),'raw_counts':raw_counts.tolist(),'cleaned_rows':len(y),'conflicting_rows_removed':int(conflict_mask.sum()),'duplicate_rows_removed':int((duplicate&~conflict_mask).sum()),'nonfinite_cells_before_imputation':missing,'classes':CLASSES,'split_counts':counts,'split_sizes':{k:sum(v) for k,v in counts.items()},'selected_features':names,'original_feature_count':len(columns),'rank_sample_size':len(rank_sample),'split':'70/15/15 stratified after duplicate/conflict removal; rounding by sklearn','dedup_note':'float32 normalized feature-row hash, before splitting; identical-feature conflicting labels removed'})
 print('splits', {k:sum(v) for k,v in counts.items()},flush=True)
if __name__=='__main__':main()
