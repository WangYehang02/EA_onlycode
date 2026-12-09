"""A matched raw/probability local residual-time posterior; import on healthy GPU only."""
import torch
from torch import nn

class PointNorm(nn.Module):
    def __init__(self,n):super().__init__();self.norm=nn.LayerNorm(n)
    def forward(self,x):return self.norm(x.transpose(1,2)).transpose(1,2)

class Residual(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(16,16,7,padding=3*dilation,dilation=dilation),PointNorm(16),nn.GELU(),nn.Conv1d(16,16,1))
    def forward(self,x):return x+.1*self.net(x)

class LocalResidualPosterior(nn.Module):
    def __init__(self):
        super().__init__();self.stem=nn.Sequential(nn.Conv1d(6,16,11,padding=5),PointNorm(16),nn.GELU());self.context=nn.Sequential(nn.Linear(42,32),nn.GELU(),nn.Linear(32,16));self.blocks=nn.Sequential(*[Residual(d) for d in (1,2,4,8)]);self.point=nn.Conv1d(16,1,1);self.null=nn.Linear(32,1)
    def forward(self,patch,context,phase):
        assert patch.shape[1:]==(6,401) and context.shape[-1]==40
        tag=torch.nn.functional.one_hot(phase.long(),2).to(context.dtype);c=self.context(torch.cat((context,tag),-1));h=self.blocks(self.stem(patch)+c[:,:,None]);valid=patch[:,5:6]>.5
        point=self.point(h)[:,0,150:251];point=point.masked_fill(~valid[:,0,150:251],-10000.);pool=(h*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        return torch.cat((point,self.null(torch.cat((pool,c),-1))),-1)
