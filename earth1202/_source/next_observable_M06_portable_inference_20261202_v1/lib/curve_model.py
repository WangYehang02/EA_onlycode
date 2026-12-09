import torch
from torch import nn

class PointChannelNorm(nn.Module):
 def __init__(self):super().__init__();self.norm=nn.LayerNorm(16)
 def forward(self,x):return self.norm(x.transpose(1,2)).transpose(1,2)

class Block(nn.Module):
 def __init__(self,dilation):
  super().__init__();self.norm=PointChannelNorm();self.conv=nn.Conv1d(16,16,5,dilation=dilation,padding=2*dilation);self.act=nn.GELU()
 def forward(self,x):return x+.1*self.act(self.conv(self.norm(x)))

class CurveContextModel(nn.Module):
 def __init__(self,variant):
  super().__init__();assert variant in ('local_dilation1','full_context_dilation_powers2');self.input=nn.Conv1d(6,16,1);self.blocks=nn.ModuleList([Block(1 if variant=='local_dilation1' else 2**i) for i in range(14)]);self.point=nn.Conv1d(16,2,1);self.null=nn.Linear(16,2)
 def forward(self,x):
  live=x[:,3:4]>.5;h=self.input(x)
  for block in self.blocks:h=block(h)*live
  point=self.point(h).float().masked_fill(~live,-1e4);pool=(h*live).sum(-1)/live.sum(-1).clamp_min(1);null=self.null(pool).float();return torch.cat((point,null[:,:,None]),-1)
