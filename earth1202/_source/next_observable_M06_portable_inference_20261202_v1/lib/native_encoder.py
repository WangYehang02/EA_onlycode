"""Frozen waveform-probability teacher and19-candidate encoder; no label or catalogue I/O."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from curve_model import CurveContextModel
from point_helpers import point_fields
from native_decoding import decode


class NativeEncoder:
    def __init__(self,teacher_checkpoint,encoder_checkpoint,max_length,prior,device='cuda'):
        self.device=device;self.max_length=int(max_length);self.prior=np.asarray(prior,float)
        self.teacher=CurveContextModel('full_context_dilation_powers2').to(device)
        self.encoder=CurveContextModel('full_context_dilation_powers2').to(device)
        for model,path in [(self.teacher,teacher_checkpoint),(self.encoder,encoder_checkpoint)]:
            model.load_state_dict(torch.load(Path(path),map_location='cpu',weights_only=True)['state'])
            model.eval().requires_grad_(False)

    def state_hash(self):
        h=hashlib.sha256()
        for model in (self.teacher,self.encoder):
            for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    @torch.inference_mode()
    def encode(self,curves,valid,parent,duration):
        curves=np.asarray(curves);valid=np.asarray(valid,bool);old=np.asarray(parent,np.float64)
        length=len(valid);ll=self.max_length;assert curves.shape==(3,length) and 0<length<=ll and old.shape==(2,) and duration>0
        assert np.isfinite(curves[:,valid]).all()
        # Preserve the original float16 cache and batch4 numerical contracts.
        xx=np.zeros((4,6,ll),np.float32);xx[:,:3,:length]=curves.astype(np.float16).astype(np.float32)[None]
        xx[:,3,:length]=valid;xx*=xx[:,3:4];live=xx[:,3]>.5;parents=np.repeat(old[None],4,0)
        x0=torch.as_tensor(xx,device=self.device)
        with torch.autocast(self.device,dtype=torch.bfloat16):first=self.teacher(x0).softmax(-1)
        native=point_fields(first.cpu().numpy(),np.full((4,2),np.nan),live)
        context=native['proposal'];grid=np.arange(ll,dtype=np.float64)/100
        for k in range(4):
            for ph in (0,1):
                if np.isfinite(context[k,ph]):xx[k,4+ph]=np.exp(-.5*((grid-context[k,ph])/.5)**2)
        xx[:,4:6]*=xx[:,3:4];x=torch.as_tensor(xx,device=self.device);saved=[]
        def hook(module,args):saved.append(args[0])
        handle=self.encoder.point.register_forward_pre_hook(hook)
        try:
            with torch.autocast(self.device,dtype=torch.bfloat16):prob=self.encoder(x).softmax(-1)
        finally:handle.remove()
        p=prob.cpu().numpy();field=point_fields(p,parents,live)
        times=np.concatenate((parents[:,:,None],field['top16_time'],context[:,:,None],np.full((4,2,1),np.nan)),2)
        mass=np.concatenate((field['mass_old'][:,:,None],field['top16_mass'],np.zeros((4,2,1)),field['NULL_mass'][:,:,None]),2)
        idx=np.clip(np.rint(np.nan_to_num(times[:,:,:18],nan=0)*100).astype(int),0,ll-1)
        candidate_valid=np.isfinite(times)&(times>=0)&(times<duration);candidate_valid[:,:,:18]&=np.take_along_axis(live[:,None].repeat(2,1),idx,2);candidate_valid[:,:,-1]=True
        for k in range(4):
            for ph in (0,1):
                if np.isfinite(times[k,ph,17]):mass[k,ph,17]=p[k,ph,max(0,idx[k,ph,17]-10):min(ll,idx[k,ph,17]+11)].astype(np.float64).sum()
        h=saved[-1];ind=torch.as_tensor(idx.reshape(4,36),device=self.device)
        emb=h.gather(2,ind[:,None].expand(-1,16,-1)).transpose(1,2).reshape(4,2,18,16).float().cpu().numpy()
        pool=((h*(x[:,3:4]>.5)).sum(-1)/(x[:,3:4]>.5).sum(-1).clamp_min(1)).float().cpu().numpy()
        f=np.zeros((4,2,19,40),np.float32);f[:,:,:18,:16]=emb;f[:,:,18,:16]=pool[:,None]
        for k in range(4):
            for ph in (0,1):
                for j in range(19):
                    if not candidate_valid[k,ph,j]:continue
                    time=times[k,ph,j];f[k,ph,j,25]=mass[k,ph,j];f[k,ph,j,26]=field['NULL_mass'][k,ph]
                    f[k,ph,j,27]=native['mass_best'][k,ph];f[k,ph,j,28]=native['NULL_mass'][k,ph]
                    f[k,ph,j,33]=np.log1p(duration)/10;f[k,ph,j,35]=float(np.isfinite(context[k,ph]));f[k,ph,j,38]=float(np.isfinite(old[ph]))
                    if j==18:continue
                    q=idx[k,ph,j];sl=slice(max(0,q-10),min(ll,q+11));ok=live[k,sl]
                    f[k,ph,j,16:19]=xx[k,:3,q];block=xx[k,:3,sl]
                    f[k,ph,j,19:22]=block[:,ok].mean(-1) if ok.any() else 0
                    f[k,ph,j,22:25]=block[:,ok].max(-1) if ok.any() else 0
                    f[k,ph,j,29:32]=[j==0,1<=j<=16,j==17];f[k,ph,j,32]=time/duration;f[k,ph,j,36]=np.log1p(max(0,time))/10;f[k,ph,j,39]=ok.mean()
                    if np.isfinite(context[k,ph]):d=time-context[k,ph];f[k,ph,j,34]=np.sign(d)*np.log1p(abs(d))/5
                    if np.isfinite(old[ph]):d=time-old[ph];f[k,ph,j,37]=np.sign(d)*np.log1p(abs(d))/5
        assert np.isfinite(f).all() and np.isfinite(mass).all()
        hard=np.stack([decode(parents,times,mass,self.prior,np.full(4,duration),mode)[0] for mode in ('finite_only','NULL_aware')])
        return dict(teacher_time=context[0],teacher_mass_best=native['mass_best'][0],teacher_NULL_mass=native['NULL_mass'][0],
            times=times[0],base_mass=mass[0],candidate_valid=candidate_valid[0],features=f[0].astype(np.float16),hard_P_S=hard)
