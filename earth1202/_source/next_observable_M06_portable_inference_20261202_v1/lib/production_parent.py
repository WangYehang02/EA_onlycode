"""One common observable-only parent factory with fixed per-library trained weights."""
from pathlib import Path
import numpy as np
import torch
from b1_model import Ranker
from own53_model import Picker
from native_candidates import row_candidates
from raw128_nomination import nominate
from raw_patches import patches
from local53 import local_features
from signal53 import one
from raw_pick import raw_pick
from adoption_features import proposal
from frozen_forest import FrozenForest


class ParentPredictor:
    def __init__(self,config,device='cuda'):
        self.config=config;self.device=device
        b=torch.load(Path(config['B1']),map_location='cpu',weights_only=True);self.cuts=np.asarray(b['thresholds'],float)
        self.b1=Ranker(False).to(device);self.b1.load_state_dict(b['model']);self.b1.eval().requires_grad_(False)
        self.heads={};self.norm={};self.forests={}
        for arm in ('core32','tail_wave'):
            model=Picker(53,'attention').to(device);model.load_state_dict(torch.load(Path(config['own53'][arm]),map_location='cpu',weights_only=True)['state']);model.eval().requires_grad_(False);self.heads[arm]=model
            with np.load(config['normalization'][arm],allow_pickle=False) as f:self.norm[arm]={k:f[k] for k in f.files}
        for ph in (0,1):self.forests[ph]=FrozenForest(config['forests'][ph]['path'])

    @torch.inference_mode()
    def predict(self,wave,valid,curves,record):
        pp,ps,qp=np.asarray(curves);valid=np.asarray(valid,bool)
        native_t,native_f=row_candidates(pp,ps,qp,valid,int(self.config['separation_samples']),32);native_t=native_t.astype(np.float32);native_p=native_f[...,0].astype(np.float32)
        front_t,front_p=nominate(pp,ps,qp,valid)
        def b1(t,p):
            x=patches(wave,pp,ps,qp,valid,t)
            score,offset=self.b1(dict(x=torch.as_tensor(x.astype(np.float32)[None],device=self.device),t=torch.as_tensor(t[None],device=self.device),p=torch.as_tensor(p[None],device=self.device)))
            ok=np.isfinite(t);return np.where(ok,score[0].cpu().numpy(),np.nan),np.where(ok,t+offset[0].cpu().numpy(),np.nan)
        score,refined=b1(native_t,native_p);front_score,front_refined=b1(front_t,front_p)
        times=np.concatenate((refined,front_t),-1)[None];raw=np.concatenate((native_t,front_t),-1)[None];scores=np.concatenate((score,front_score),-1)[None]
        native_valid=np.isfinite(native_t);available=np.concatenate((native_valid,np.isfinite(front_t)),-1)[None]
        local,ok=local_features(dict(refined=times,raw=raw,score=scores,thresholds=self.cuts[None],native_valid_slot=available))
        ticks=np.rint(np.nan_to_num(times[0],nan=0.).astype(float)*100).astype(int);signal=np.concatenate([one(c,valid,ticks) for c in (qp,pp,ps)],-1)[None]
        delta=times[...,None]-refined[None,:,None,:];pair=ok[...,None]&native_valid[None,:,None,:];previous=pair&(delta>.1000001);following=pair&(delta<-.1000001);den=np.maximum(native_valid.sum(-1),1)[None,:,None]
        before=np.min(np.where(previous,delta,np.inf),-1);after=np.min(np.where(following,-delta,np.inf),-1)
        chrono=np.stack((previous.sum(-1)/den,following.sum(-1)/den,np.log1p(np.where(np.isfinite(before),before,0)),np.log1p(np.where(np.isfinite(after),after,0)),np.isfinite(before),np.isfinite(after)),-1).astype(np.float32)
        lat=float(record.get('station_latitude',np.nan));lon=float(record.get('station_longitude',np.nan));live=np.isfinite(lat) and np.isfinite(lon)
        pl=np.deg2rad(lat if live else 0.);po=np.deg2rad(lon if live else 0.);elevation=float(record.get('station_elevation_m',0.))/1000
        geo=np.array([np.sin(pl),np.cos(pl),np.sin(po),np.cos(po),np.nan_to_num(elevation,nan=0.),live],np.float32);geo=np.broadcast_to(geo,(1,2,160,6))
        family=np.zeros((1,2,160,2),np.float32);family[:,:,:32,0]=1;family[:,:,32:,1]=1;offset=np.nan_to_num(np.concatenate((refined-native_t,front_refined-front_t),-1),nan=0.)[None,...,None]
        features=np.concatenate((local,signal,chrono,geo,family,offset),-1).astype(np.float32);features=np.where(ok[...,None],features,0.)
        probability={}
        for arm,lo,k in [('core32',0,32),('tail_wave',32,128)]:
            v=ok[:,:,lo:lo+k];norm=self.norm[arm];x=np.where(v[...,None],np.clip((features[:,:,lo:lo+k]-norm['mean'])/norm['scale'],-8,8),0.).astype(np.float32)
            with torch.autocast(self.device,dtype=torch.bfloat16):z=self.heads[arm](torch.as_tensor(np.repeat(x,32,0),device=self.device),torch.as_tensor(np.repeat(np.where(v,times[:,:,lo:lo+k],0.),32,0),dtype=torch.float64,device=self.device),torch.as_tensor(np.repeat(v,32,0),device=self.device))
            probability[arm]=z[:1].softmax(-1).cpu().numpy()[0]
        parent=raw_pick(dict(probability=probability['core32'][None],times=times[:,:,:32],valid=ok[:,:,:32]))[0]
        duration=int(record['n_samples'])/float(record['sampling_rate_hz']);start=float(record.get('trace_start_epoch_s',np.nan))
        if np.isfinite(start):duration=(start+duration)-start
        result=parent.copy();classifier_calls=0
        for ph in (0,1):
            cfg=self.config['forests'][ph];threshold=cfg['missing_threshold']
            if np.isfinite(parent[ph]) or threshold is None:continue
            t,v,x=proposal(times[0],ok[0],features[0],probability['core32'],probability['tail_wave'],parent,ph,duration)
            if v.any():
                gain=np.full(17,-np.inf);gain[v]=self.forests[ph].probability(x[v])-float(cfg['parent_F1'])/2;classifier_calls+=1;k=int(gain.argmax())
                if gain[k]>threshold:result[ph]=t[k]
        assert np.array_equal(result[np.isfinite(parent)],parent[np.isfinite(parent)])
        return dict(parent=result.astype(np.float64),core_parent=parent.astype(np.float64),duration=duration,classifier_calls=classifier_calls)
