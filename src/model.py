"""Feature-ranked, semi-permeable attention as specified in supplied diagram."""
import torch
from torch import nn
class Block(nn.Module):
 def __init__(self,d,heads,dropout):
  super().__init__(); self.norm1=nn.LayerNorm(d);self.attn=nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True);self.norm2=nn.LayerNorm(d);self.w1=nn.Linear(d,d);self.w2=nn.Linear(d,d);self.drop=nn.Dropout(dropout)
 def forward(self,x,mask):
  z=self.norm1(x);x=x+self.drop(self.attn(z,z,z,attn_mask=mask,need_weights=False)[0]);z=self.norm2(x)
  return x+self.drop(torch.tanh(self.w1(z))*self.w2(z))
class RankedTransformer(nn.Module):
 def __init__(self,f,c=15,d=16,heads=2,layers=2,dropout=.1,masked=True):
  super().__init__();self.weight=nn.Parameter(torch.randn(f,d)*.1);self.bias=nn.Parameter(torch.randn(f,d)*.1);self.cls=nn.Parameter(torch.randn(1,1,d)*.1);self.blocks=nn.ModuleList([Block(d,heads,dropout) for _ in range(layers)]);self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,c))
  # Features are ranked by descending importance. Each feature sees itself and all
  # more important features. CLS attends all tokens and is invisible to feature queries.
  mask=torch.triu(torch.ones(f+1,f+1,dtype=torch.bool),diagonal=1)
  if not masked:mask.zero_()
  self.register_buffer('mask',mask)
 def forward(self,x):
  z=x.unsqueeze(-1)*self.weight+self.bias
  z=torch.cat([z,self.cls.expand(x.shape[0],-1,-1)],dim=1)
  for b in self.blocks:z=b(z,self.mask)
  return self.head(z[:,-1])
class ANN(nn.Module):
 def __init__(self,f,c=15,**kw):
  super().__init__();self.net=nn.Sequential(nn.Linear(f,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU(),nn.Linear(32,c))
 def forward(self,x):return self.net(x)
def make_model(name,f,**kwargs):
 return ANN(f,**kwargs) if name=='ann' else RankedTransformer(f,masked=name!='unmasked',**kwargs)
