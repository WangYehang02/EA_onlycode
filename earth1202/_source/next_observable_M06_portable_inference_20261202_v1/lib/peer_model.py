import torch
from torch import nn
import math
from base_model import DenseLagResidual as BaseModel
class DenseLagResidual(BaseModel):
 def __init__(self):
  super().__init__();self.lag=nn.Sequential(nn.Linear(22,16),nn.GELU(),nn.Linear(16,1))
 def forward(self,query,query_time,base,keys,key_time,key_valid,has_peer):
  n,ph,c,_=query.shape;phase=torch.eye(2,device=query.device,dtype=query.dtype)[None,:,None].expand(n,-1,c,-1);q=self.q(torch.cat((query,phase),-1)).reshape(n,ph*c,32);k=self.k(keys);v=self.v(k);delta=(key_time[:,None].double()-query_time.reshape(n,ph*c,1).double()).float();features=[torch.sign(delta)*torch.log1p(delta.abs())/5]
  for scale in (1.,5.,20.,80.):features.extend((torch.sin(delta/scale),torch.cos(delta/scale)))
  lag=self.lag(torch.cat((torch.stack(features,-1),keys[:,None].expand(-1,ph*c,-1,-1),phase.reshape(n,ph*c,1,2).expand(-1,-1,keys.shape[1],-1)),-1)).squeeze(-1).float();score=(q@k.transpose(1,2)).float()/math.sqrt(32)+lag;score=score.masked_fill(~key_valid[:,None],-1e4);att=score.softmax(-1)*key_valid[:,None];att=att/att.sum(-1,keepdim=True).clamp_min(1e-6);context=att@v.float();r=self.out(torch.cat((q.float(),context),-1)).squeeze(-1).float().reshape(n,2,c);return r*has_peer[:,None,None]
