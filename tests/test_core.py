import numpy as np,torch
from src.prepare import split_indices,transform,norm_label
from src.model import RankedTransformer,ANN
def test_mask_and_shape():
 m=RankedTransformer(4,layers=2);assert m.mask.tolist()==[[False,True,True,True,True],[False,False,True,True,True],[False,False,False,True,True],[False,False,False,False,True],[False,False,False,False,False]];assert m(torch.randn(3,4)).shape==(3,15);assert ANN(4)(torch.randn(3,4)).shape==(3,15)
def test_split():
 y=np.repeat(np.arange(15),100);a,b,c=split_indices(y);assert [len(a),len(b),len(c)]==[1050,225,225];assert len(set(a)|set(b)|set(c))==1500;assert not(set(a)&set(b))
def test_transform():
 meta={'median':[2,0],'mean':[0,0],'scale':[1,1]};x=transform([[np.inf,-2]],meta);assert np.allclose(x,[[np.log(3),-np.log(3)]])
 assert norm_label('Web Attack â€“ XSS')=='Web Attack - XSS'
