"""Frozen joint lag head with observed-reference inputs and native missing-clock fallback."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from peer_model import DenseLagResidual
from corrected_mass import corrected
from native_decoding import decode
from peer_inputs import reference_batch


class PeerHead:
    def __init__(self,checkpoint,prior,maxbins,device='cuda'):
        self.device=device;self.prior=np.asarray(prior,float);self.maxbins=int(maxbins)
        self.model=DenseLagResidual().to(device)
        self.model.load_state_dict(torch.load(Path(checkpoint),map_location='cpu',weights_only=True)['state'])
        self.model.eval().requires_grad_(False)

    def state_hash(self):
        h=hashlib.sha256()
        for k,v in sorted(self.model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    @torch.inference_mode()
    def predict(self,encoded,parent,duration,query,peers,profiles):
        maxbins=max([self.maxbins]+[len(profiles[str(r['trace_id'])]['valid']) for r,d in peers])
        key,time,valid,has_peer=reference_batch(query,peers,profiles,maxbins)
        repeat=lambda a:np.repeat(np.asarray(a)[None],4,0)
        values=dict(query=repeat(encoded['features'].astype(np.float32)),query_time=repeat(np.nan_to_num(encoded['times'],nan=0.)),base=repeat(encoded['base_mass']),
            keys=repeat(key),key_time=repeat(time),key_valid=repeat(valid),has_peer=np.full(4,has_peer))
        batch={k:torch.as_tensor(v,device=self.device) for k,v in values.items()}
        with torch.autocast(self.device,dtype=torch.bfloat16):residual=self.model(**batch)
        mass,_=corrected(batch['base'],residual,torch);mass=mass.cpu().numpy()
        old=repeat(np.asarray(parent,np.float64));times=repeat(encoded['times']);duration=np.full(4,duration)
        joint=np.stack([decode(old,times,mass,self.prior,duration,mode)[0] for mode in ('finite_only','NULL_aware')])
        native=np.asarray(encoded['hard_P_S']);result=native.copy();result[:,1]=joint[:,1]
        conflict=np.isfinite(result).all(1)&(result[:,0]>=result[:,1]);result[conflict]=native[conflict]
        if not has_peer:assert np.array_equal(result,native,equal_nan=True)
        return dict(joint_P_S=joint,S_only_P_S=result,prob_correct=mass[0],has_peer=has_peer,reference_count=len(peers),
            input_keys=key,input_key_time=time,input_key_valid=valid)
