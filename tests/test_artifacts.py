import json
import numpy as np,pytest
from src.common import ROOT,sha
def test_actual_partition():
 base=ROOT/'data/processed'
 if not (base/'test.npz').exists():pytest.skip('regenerate dataset first')
 sets=[];counts=[]
 for name in ('train','validation','test'):
  z=np.load(base/f'{name}.npz');assert np.isfinite(z['x']).all();assert z['x'].shape[1]==16;assert len(np.unique(z['y']))==15;sets.append(z['row_id']);counts.append(len(z['y']))
 assert len(np.unique(np.concatenate(sets)))==sum(counts)
 assert np.allclose(np.array(counts)/sum(counts),[.7,.15,.15],atol=2/sum(counts))
def test_checkpoint():
 path=ROOT/'artifacts/selected.json'
 if not path.exists():pytest.skip('train first')
 data=json.loads(path.read_text());assert sha(ROOT/'artifacts'/f"{data['model']}.pt")==data['sha256']
