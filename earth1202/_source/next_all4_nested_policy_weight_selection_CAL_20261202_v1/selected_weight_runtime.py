"""One observation-only runtime with dataset-trained weight configurations selected by the same nested rule."""
from pathlib import Path
import sys,numpy as np
N=Path(__file__).resolve().parent;R=N.parent;X=R/'next_observable_calibrated_picker_runtime_20261202_v1'
sys.path.insert(0,str(X))
from frozen_candidate_stack_runtime import FrozenCandidateStack,node179,observed_peers,build,probability,predict,fields,decode,FrozenForest,read,bind
from frozen_waveform_ps_runtime_v2 import FrozenWaveformPS
class EncoderView:
 _local=FrozenCandidateStack._local
 _graph=FrozenCandidateStack._graph
 def __init__(self,reference,arm,torch):
  from model import LocalResidualPosterior
  from graph_model import CandidatePeerGraph
  self.torch=torch;self.device='cuda';self.arm=arm
  for b in (reference['raw_checkpoint'],reference['graph_checkpoint']):assert bind(R/b['path'])==b
  saved=torch.load(R/reference['raw_checkpoint']['path'],map_location='cpu',weights_only=True);self.local=LocalResidualPosterior().cuda();self.local.load_state_dict(saved['state']);self.local.eval().requires_grad_(False);self.mean=saved['context_mean'].numpy();self.scale=saved['context_scale'].numpy()
  saved=torch.load(R/reference['graph_checkpoint']['path'],map_location='cpu',weights_only=True);self.graph=CandidatePeerGraph().cuda();self.graph.load_state_dict(saved['state']);self.graph.eval().requires_grad_(False)
class SelectedWeightStack:
 def __init__(self,dataset,arm='with_peers'):
  assert arm in ('with_peers','zero_peer')
  self.base=FrozenCandidateStack(dataset,arm);self.arm=arm;self.torch=self.base.torch
  assert read(N/'ALL8_SELECTED_FINAL_HEADS_AND_WEIGHTS_DUAL_VERIFIED_BEFORE_RUNTIME.json')['both_hosts_verified']
  self.config=read(N/'ALL8_SELECTED_WEIGHT_FINAL_CAL_HEADS_FROZEN_NO_TEST.json')['datasets'][dataset][arm];self.family=self.config['family'];self.profile=self.config['neural']['profile']
  self.view=self.base if self.family=='M239' else EncoderView(self.config['neural'],arm,self.torch)
  self.head=self.config['record'];assert bind(R/self.head['forest']['path'])==self.head['forest'];self.forest=FrozenForest(R/self.head['forest']['path'])
 def _encode(self,view,metadata,patches,context,time,valid,duration,native):
  latent,prob=view._local(patches,context,time,valid);node=node179(latent,prob,context,dict(context_mean=view.mean,context_scale=view.scale),time,valid,duration,native);peer=metadata['peer_index'];safe=np.maximum(peer,0);live=(peer>=0)&np.isfinite(metadata['peer_distance_km'])&np.isfinite(metadata['peer_clock_difference'])&metadata['station_coordinates_valid'][:,None]&metadata['station_coordinates_valid'][safe]
  data=dict(node=node,metadata=metadata,time=np.nan_to_num(time,nan=0.).reshape(len(time),38).astype(np.float32),valid=valid.reshape(len(time),38),peer=safe,peer_live=live);quality,hidden=view._graph(view.graph,data,hidden=True)
  return dict(node=node,data=data,quality=quality,hidden=hidden,probability=prob,latent=latent)
 def predict_encoded(self,rows,automatic,patches,return_fields=False):
  n=len(rows);assert n>0
  time=np.asarray(automatic['times']);valid=np.asarray(automatic['candidate_valid'],bool)&np.isfinite(time);context=np.asarray(automatic['context40'],np.float16);duration=np.asarray(automatic['duration']);native=np.asarray(automatic['native_baseline'])
  assert time.shape==(n,2,19) and context.shape==(n,2,19,40) and native.shape==(n,2) and duration.shape==(n,) and patches.shape==(n,2,19,6,401) and patches.dtype==np.float16
  names=('trace_id','event_id','physical_site_id','station_id','trace_start_epoch_s','station_latitude','station_longitude','station_elevation_m');obsrows=[{k:r.get(k) for k in names} for r in rows]
  for row in obsrows:
   assert row['trace_id'] is not None
   for k in ('trace_start_epoch_s','station_latitude','station_longitude'):row[k]=np.nan if row[k] is None else float(row[k])
   row['station_elevation_m']=0. if row['station_elevation_m'] is None else float(row['station_elevation_m'])
  metadata=observed_peers(obsrows,duration);old=self._encode(self.base,metadata,patches,context,time,valid,duration,native);cfg=self.base.h['policy'];parent=decode(fields(old['quality'],time,valid,native),cfg['parent_F1'],cfg['gamma'],True);child_quality=np.zeros_like(old['quality'])
  if self.base.child is not None:
   child_quality,_=self.base._graph(self.base.child,old['data']);cfg=self.base.b['policy'];parent=decode(fields(child_quality,time,valid,parent),cfg['parent_F1'],cfg['gamma'],True)
  chosen=old if self.view is self.base else self._encode(self.view,metadata,patches,context,time,valid,duration,native)
  feature_obs=dict(coarse_times=time,candidate_valid=valid,parent_B=parent,native=native,H_quality=chosen['quality'],child_quality=child_quality if self.view is self.base else chosen['quality'],child_active=np.bool_(self.view is self.base and self.base.child is not None))
  x=build(chosen['node'],chosen['hidden'],feature_obs,duration);score=probability(self.forest,x,valid);point=predict(feature_obs,score,self.head['policy'])
  assert not(np.isfinite(parent)&~np.isfinite(point)).any()
  out=dict(trace_id=np.asarray([r['trace_id'] for r in obsrows]),predicted_time=point)
  if return_fields:out.update(x239=x,correctness_probability=score,parent_B=parent,H_quality=chosen['quality'],hidden48=chosen['hidden'],probability=chosen['probability'],latent32=chosen['latent'],peer_metadata=metadata,family=self.family)
  return out
class SelectedWaveformPS(FrozenWaveformPS):
 def __init__(self,dataset,arm='with_peers'):
  super().__init__(dataset,arm);self.stack=SelectedWeightStack(dataset,arm)
