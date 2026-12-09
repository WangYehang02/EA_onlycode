"""Same-input MLP and symmetric P/S lag attention, no event origin."""
import math
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.attention=attention
        self.norm=nn.LayerNorm(64)
        if attention:
            self.qkv=nn.Linear(64,192)
            self.proj=nn.Linear(64,64)
            self.bias=nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,4))
        self.feed=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
        self.drop=nn.Dropout(.1)
    def forward(self,h,pair,valid):
        if self.attention:
            n,k,d=h.shape
            qkv=self.qkv(self.norm(h)).view(n,k,3,4,16).permute(2,0,3,1,4)
            q,key,value=qkv.unbind(0)
            scores=(q@key.transpose(-1,-2))*.25+self.bias(pair).permute(0,3,1,2)
            scores=scores.masked_fill(~valid[:,None,None,:],-1e4)
            z=(scores.softmax(-1)@value).transpose(1,2).reshape(n,k,64)
            h=h+self.drop(self.proj(z))
        return h+self.drop(self.feed(h))

class Picker(nn.Module):
    def __init__(self,features,kind):
        super().__init__()
        self.kind=kind
        self.encode=nn.Sequential(nn.Linear(features,64),nn.LayerNorm(64),nn.GELU())
        self.phase=nn.Embedding(2,64)
        self.blocks=nn.ModuleList([Block(kind=="attention") for _ in range(2)])
        self.score=nn.Linear(64,1)
        self.null=nn.Linear(64,1)
        self.null_bias=nn.Parameter(torch.zeros(2))
    def forward(self,x,t,valid):
        n,ph,k,d=x.shape
        assert ph==2
        flat=valid.reshape(n,2*k)
        phase=torch.arange(2,device=x.device).repeat_interleave(k)
        h=self.encode(x.reshape(n,2*k,d))+self.phase(phase)[None]
        pair=None
        if self.kind=="attention":
            # Subtract in float64 before casting, keeping the relative clock precise.
            tt=t.reshape(n,2*k).double()
            delta=tt[:,:,None]-tt[:,None,:]
            same=(phase[:,None]==phase[None,:]).expand(n,-1,-1)
            pair=torch.stack((delta.sign()*delta.abs().log1p(),
                delta.clamp(-600,600)/60.,torch.exp(-delta.abs()/.25),
                torch.exp(-delta.abs()/3.),same),-1).float()
        for block in self.blocks:h=block(h,pair,flat)
        candidate=self.score(h).reshape(n,2,k).masked_fill(~valid,-1e4)
        shaped=h.reshape(n,2,k,64)
        pooled=(shaped*valid[...,None]).sum(2)/valid.sum(2).clamp_min(1)[...,None]
        null=self.null(pooled).squeeze(-1)+self.null_bias[None]
        return torch.cat((candidate,null[...,None]),dim=-1).float()

def phase_loss(logits,target,known,phase_weight):
    logp=logits.log_softmax(-1)
    mass=torch.logsumexp(logp.masked_fill(~target,-1e4),-1)
    weight=known.float()*phase_weight[None]
    return -(mass*weight).sum()/weight.sum().clamp_min(1.)
