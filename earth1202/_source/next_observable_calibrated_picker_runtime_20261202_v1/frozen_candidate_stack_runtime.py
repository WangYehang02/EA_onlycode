"""Frozen source-free P/S composition. Inputs are observations and automatically generated native candidates."""
from pathlib import Path
import sys,numpy as np
X=Path(__file__).resolve().parent;R=X.parent
W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';B=R/'next_all4_train_size_scaled_peer_graph_TRAIN_20261202_v2';M=R/'next_all4_grouped_CAL_candidate_stack_20261202_v1';G=R/'next_all4_matched_frontend_broader_TRAIN_population_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';J=R/'next_observable_M06_portable_inference_20261202_v1'
sys.path[:0]=[str(X),str(W),str(H),str(B),str(M),str(G),str(P),str(J/'lib')]
from keep_io import read,load,bind
from observed_peer_rule import observed_peers
from matched_graph_inputs_per_library_v2 import node179
from graph_inputs import torch_batch
from graph_method import fields,decode
from meta_features import build
from meta_stack_method import probability,predict
from frozen_forest import FrozenForest

class FrozenCandidateStack:
 def __init__(self,dataset,arm='with_peers',device='cuda'):
  assert dataset in ('hinet','ncedc','scedc','instance') and arm in ('with_peers','zero_peer')
  import torch
  from model import LocalResidualPosterior
  from graph_model import CandidatePeerGraph
  self.torch=torch;self.dataset=dataset;self.arm=arm;self.device=device
  assert device=='cuda','The registered neural numeric contract is CUDA BF16; AMAX is CPU-only and must never instantiate this class.'
  self.w=read(W/'ALL8_RAW_NEURAL_WEIGHTS_POLICIES_AND_FIELDS_FROZEN_NO_HELD_LABELS.json')['datasets'][dataset]['raw_wave_and_prob']
  self.h=read(H/'ALL8_GRAPH_MODELS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json')['datasets'][dataset][arm]
  self.b=read(B/'ALL8_SCALED_METHODS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json')['datasets'][dataset][arm]
  self.m=read(M/'ALL8_SINGLE_FINAL_CAL_HEADS_AND_POLICIES_FROZEN.json')['datasets'][dataset][arm]
  self.dependencies={}
  def neural(cls,rec):
   ref=rec['checkpoint'];assert bind(R/ref['path'])==ref
   saved=torch.load(R/ref['path'],map_location='cpu',weights_only=True);model=cls().to(device);model.load_state_dict(saved['state']);model.eval().requires_grad_(False)
   self.dependencies[ref['path']]=ref
   return model,saved
  self.local,saved=neural(LocalResidualPosterior,self.w);self.mean=saved['context_mean'].numpy();self.scale=saved['context_scale'].numpy()
  self.graph,_=neural(CandidatePeerGraph,self.h)
  self.child=None
  if not self.b['policy']['identity']:self.child,_=neural(CandidatePeerGraph,self.b)
  assert bind(R/self.m['forest']['path'])==self.m['forest'];self.forest=FrozenForest(R/self.m['forest']['path']);self.dependencies[self.m['forest']['path']]=self.m['forest']

 def _local(self,patch,context,time,valid):
  torch=self.torch;n=len(time);indices=np.argwhere(valid);prob=np.zeros(time.shape+(102,),np.float16);prob[...,101]=1.;latent=np.zeros(time.shape+(32,),np.float16);capture={}
  def hook(module,args):capture['latent']=args[0]
  handle=self.local.null.register_forward_pre_hook(hook)
  try:
   with torch.inference_mode():
    for start in range(0,len(indices),128):
     at=indices[start:start+128];real=len(at);batch=at if real==128 else np.r_[at,np.repeat(at[-1:],128-real,axis=0)];row,phase,slot=batch.T
     x=patch[row,phase,slot].astype(np.float32);c=np.clip((context[row,phase,slot].astype(np.float32)-self.mean)/self.scale,-8,8).astype(np.float32)
     with torch.autocast('cuda',dtype=torch.bfloat16):logit=self.local(torch.as_tensor(x,device=self.device),torch.as_tensor(c,device=self.device),torch.as_tensor(phase,device=self.device))
     prob[tuple(at.T)]=logit.float().softmax(-1).cpu().numpy().astype(np.float16)[:real];latent[tuple(at.T)]=capture['latent'].float().cpu().numpy().astype(np.float16)[:real]
  finally:handle.remove()
  return latent,prob

 def _graph(self,model,data,hidden=False):
  torch=self.torch;n=len(data['node']);q=np.zeros((n,2,20),np.float16);h=np.zeros((n,2,19,48),np.float16);capture={}
  def hook(module,args):capture['hidden']=args[0]
  handle=model.score[0].register_forward_pre_hook(hook) if hidden else None
  try:
   with torch.inference_mode():
    for start in range(0,n,16):
     row=np.arange(start,min(n,start+16));real=len(row);row=row if real==16 else np.r_[row,np.repeat(row[-1],16-real)]
     with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(*torch_batch(data,row,torch),no_peer=self.arm=='zero_peer')
     q[start:start+real]=logit.float().sigmoid().cpu().numpy().astype(np.float16)[:real]
     if hidden:h[start:start+real]=capture['hidden'].float().cpu().numpy().astype(np.float16).reshape(16,2,19,48)[:real]
  finally:
   if handle is not None:handle.remove()
  return q,h

 def predict_encoded(self,rows,automatic,patches,return_fields=False):
  """automatic contains only times, candidate_valid, context40, duration and the native NULL-aware pair."""
  n=len(rows);time=np.asarray(automatic['times']);context=np.asarray(automatic['context40'],np.float16);duration=np.asarray(automatic['duration']);native=np.asarray(automatic['native_baseline']);valid=np.asarray(automatic['candidate_valid'],bool)&np.isfinite(time)
  assert time.shape==(n,2,19) and context.shape==(n,2,19,40) and native.shape==(n,2) and duration.shape==(n,) and np.isfinite(context).all() and (duration>0).all()
  assert patches.shape==(n,2,19,6,401) and patches.dtype==np.float16
  # Only whitelisted observation keys are accessed. No phase target, source location or source time is accepted.
  names=('trace_id','event_id','physical_site_id','station_id','trace_start_epoch_s','station_latitude','station_longitude','station_elevation_m')
  observed=[{k:r.get(k) for k in names} for r in rows]
  for row in observed:
   assert row['trace_id'] is not None
   for k in ('trace_start_epoch_s','station_latitude','station_longitude'):row[k]=np.nan if row[k] is None else float(row[k])
   row['station_elevation_m']=0. if row['station_elevation_m'] is None else float(row['station_elevation_m'])
  metadata=observed_peers(observed,duration);latent,prob=self._local(patches,context,time,valid);norm=dict(context_mean=self.mean,context_scale=self.scale)
  node=node179(latent,prob,context,norm,time,valid,duration,native);peer=metadata['peer_index'];safe=np.maximum(peer,0);live=(peer>=0)&np.isfinite(metadata['peer_distance_km'])&np.isfinite(metadata['peer_clock_difference'])&metadata['station_coordinates_valid'][:,None]&metadata['station_coordinates_valid'][safe]
  data=dict(node=node,metadata=metadata,time=np.nan_to_num(time,nan=0.).reshape(n,38).astype(np.float32),valid=valid.reshape(n,38),peer=safe,peer_live=live)
  quality,hidden=self._graph(self.graph,data,hidden=True);cfg=self.h['policy'];parentH=decode(fields(quality,time,valid,native),cfg['parent_F1'],cfg['gamma'],True)
  child_quality=np.zeros_like(quality);parentB=parentH
  if self.child is not None:
   child_quality,_=self._graph(self.child,data);cfg=self.b['policy'];parentB=decode(fields(child_quality,time,valid,parentH),cfg['parent_F1'],cfg['gamma'],True)
  obs=dict(coarse_times=time,candidate_valid=valid,parent_B=parentB,native=native,H_quality=quality,child_quality=child_quality,child_active=np.bool_(self.child is not None))
  x=build(node,hidden,obs,duration);score=probability(self.forest,x,valid);point=predict(obs,score,self.m['policy']);assert not(np.isfinite(parentB)&~np.isfinite(point)).any()
  out=dict(trace_id=np.asarray([r['trace_id'] for r in observed]),predicted_time=point)
  if return_fields:out.update(x239=x,correctness_probability=score,parent_B=parentB,parent_H=parentH,H_quality=quality,hidden48=hidden,probability=prob,latent32=latent,peer_metadata=metadata)
  return out

def waveform_candidate_patches(wave,valid,curves,time,candidate_valid):
 """Exactly the registered401-tick patch recipe, with automatically nominated centers."""
 wave=np.asarray(wave,np.float32);valid=np.asarray(valid,bool);curves=np.asarray(curves)
 assert wave.shape==(3,len(valid)) and curves.shape==(3,len(valid))
 tick=np.rint(np.nan_to_num(time,nan=0.)*100).astype(int);grid=tick[:,:,None]+np.arange(-200,201);inside=(grid>=0)&(grid<len(valid));clamped=np.clip(grid,0,len(valid)-1);live=inside&valid[clamped]&candidate_valid[:,:,None]&np.isfinite(time[:,:,None])
 x=wave[:,clamped].transpose(1,2,0,3);x=np.where(live[:,:,None],x,0.);count=np.maximum(live.sum(-1),1);rms=np.sqrt((x.astype(np.float64)**2).sum((-1,-2))/(3*count));x=np.clip(x/np.maximum(rms[:,:,None,None],1e-10),-12,12)
 prob=np.stack((.5*(curves[0]+curves[2])[clamped],curves[1][clamped],live),axis=2);prob=np.where(live[:,:,None],prob,0.)
 return np.concatenate((x,prob),axis=2).astype(np.float16)
