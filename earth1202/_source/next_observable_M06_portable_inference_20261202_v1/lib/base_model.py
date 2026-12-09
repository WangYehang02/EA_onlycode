
import math,torch
from torch import nn
class DenseLagResidual(nn.Module):
 def __init__(self):
  super().__init__();self.q=nn.Sequential(nn.Linear(42,32),nn.GELU(),nn.LayerNorm(32),nn.Dropout(.1));self.k=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.LayerNorm(32),nn.Dropout(.1));self.v=nn.Linear(32,32);self.lag=nn.Sequential(nn.Linear(9,16),nn.GELU(),nn.Linear(16,1));self.out=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1));nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
 def forward(self,query,query_time,base,keys,key_time,key_valid,has_peer):
  n,ph,c,_=query.shape;phase=torch.eye(2,device=query.device,dtype=query.dtype)[None,:,None].expand(n,-1,c,-1);q=self.q(torch.cat((query,phase),-1)).reshape(n,ph*c,32);k=self.k(keys);v=self.v(k);delta=(key_time[:,None].double()-query_time.reshape(n,ph*c,1).double()).float();features=[torch.sign(delta)*torch.log1p(delta.abs())/5]
  for scale in (1.,5.,20.,80.):features.extend((torch.sin(delta/scale),torch.cos(delta/scale)))
  lag=self.lag(torch.stack(features,-1)).squeeze(-1).float();score=(q@k.transpose(1,2)).float()/math.sqrt(32)+lag;score=score.masked_fill(~key_valid[:,None],-1e4);att=score.softmax(-1)*key_valid[:,None];att=att/att.sum(-1,keepdim=True).clamp_min(1e-6);context=att@v.float();r=self.out(torch.cat((q.float(),context),-1)).squeeze(-1).float().reshape(n,2,c);return r*has_peer[:,None,None]
