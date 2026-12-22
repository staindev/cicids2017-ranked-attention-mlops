"""Monitor distribution shift and feedback-based performance, keyed by release hash."""
import json,argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,accuracy_score
from .common import ROOT,save_json
def read(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def report(path):
 sel=json.loads((ROOT/'artifacts/selected.json').read_text());meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text());ref=json.loads((ROOT/'artifacts/monitor_reference.json').read_text());rows=[r for r in read(path/'predictions.jsonl') if r['model_sha256']==sel['sha256']][-1000:];feedback={r['prediction_id']:r['label'] for r in read(path/'feedback.jsonl')};flags=[];drift={}
 if len(rows)>=100:
  x=np.array([r['features'] for r in rows])
  for j,k in enumerate(meta['features']):
   h=np.histogram(x[:,j],ref['bins'])[0];q=(h+1e-6)/(h.sum()+len(h)*1e-6);p=np.asarray(ref['probabilities'][j])+1e-6;p/=p.sum();psi=float(np.sum((q-p)*np.log(q/p)));drift[k]=psi
   if psi>.25:flags.append('drift:'+k)
 pairs=[(feedback[r['prediction_id']],r['label']) for r in rows if r['prediction_id'] in feedback];performance={}
 if len(pairs)>=50:
  y,p=zip(*pairs);performance={'accuracy':float(accuracy_score(y,p)),'macro_f1_observed_classes':float(f1_score(y,p,average='macro',zero_division=0))}
  if performance['accuracy']<ref['baseline_accuracy']-.1:flags.append('accuracy drop > 0.10')
 return {'predictions':len(rows),'matched_feedback':len(pairs),'mean_confidence':float(np.mean([r['confidence'] for r in rows])) if rows else None,'drift_psi':drift,'performance':performance,'alerts':flags,'status':'alert' if flags else ('ok' if len(rows)>=100 and len(pairs)>=50 else 'insufficient_data'),'note':'PSI and accuracy thresholds are demonstration heuristics; observed-class macro F1 is not directly comparable to a 15-class baseline.'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--log-dir',type=Path,default=ROOT/'runtime');p.add_argument('--output',type=Path,default=ROOT/'metrics/monitor.json');a=p.parse_args();r=report(a.log_dir);save_json(a.output,r);print(r)
if __name__=='__main__':main()
