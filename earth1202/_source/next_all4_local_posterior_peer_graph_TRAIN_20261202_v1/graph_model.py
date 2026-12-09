"""Observed station-clock messages between automatic phase candidates."""
import math
import torch
from torch import nn

class CandidatePeerGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=nn.Sequential(nn.Linear(179,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
        self.q=nn.Linear(48,48,bias=False);self.k=nn.Linear(48,48,bias=False);self.v=nn.Linear(48,48,bias=False)
        self.edge=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,4))
        self.project=nn.Linear(48,48,bias=False);self.norm=nn.LayerNorm(48)
        self.score=nn.Sequential(nn.Linear(48,48),nn.GELU(),nn.Linear(48,1))
        self.null=nn.Linear(48,1)
        self.register_buffer('phase',torch.arange(2).repeat_interleave(19),persistent=False)

    def forward(self,node,reference,valid,reference_valid,time,reference_time,clock,distance,elevation,no_peer=False):
        b=node.shape[0];h=self.node(node);r=self.node(reference)
        q=self.q(h).reshape(b,38,4,12).transpose(1,2)
        k=self.k(r).reshape(b,228,4,12).transpose(1,2)
        v=self.v(r).reshape(b,228,4,12).transpose(1,2)
        dt=reference_time[:,None,:]+clock[:,None,:]-time[:,:,None]
        pbound=distance/3.+2.;sbound=distance/1.7+2.
        qp=self.phase[None,:,None].expand(b,38,228);rp=self.phase.repeat(6)[None,None,:].expand(b,38,228)
        same=qp==rp
        bound=torch.where(qp==0,pbound[:,None,:],sbound[:,None,:])
        live=valid[:,:,None]&reference_valid[:,None,:]&(~same|(dt.abs()<=bound))
        if no_peer:live=torch.zeros_like(live)
        edge=torch.stack((dt.div(30).clamp(-20,20),dt.div(pbound[:,None,:]).clamp(-10,10),dt.div(sbound[:,None,:]).clamp(-10,10),distance[:,None,:].expand_as(dt).div(1000).clamp(0,10),elevation[:,None,:].expand_as(dt).div(10).clamp(-10,10),qp.to(dt.dtype),rp.to(dt.dtype),same.to(dt.dtype)),-1)
        bias=self.edge(edge).permute(0,3,1,2)
        affinity=(q@k.transpose(-1,-2))/math.sqrt(12.)+bias
        attention=affinity.float().masked_fill(~live[:,None],-10000.).softmax(-1)*live[:,None]
        attention=attention/attention.sum(-1,keepdim=True).clamp_min(1e-20)
        message=(attention.to(v.dtype)@v).transpose(1,2).reshape(b,38,48)
        combined=self.norm(h+self.project(message))
        point=self.score(combined).reshape(b,2,19).masked_fill(~valid.reshape(b,2,19),-10000.)
        pooled=(combined.reshape(b,2,19,48)*valid.reshape(b,2,19,1)).sum(2)/valid.reshape(b,2,19,1).sum(2).clamp_min(1)
        return torch.cat((point,self.null(pooled)),-1)
