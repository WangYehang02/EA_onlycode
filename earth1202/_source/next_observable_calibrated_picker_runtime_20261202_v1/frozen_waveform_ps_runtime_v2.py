"""Frozen raw-waveform frontend and candidate stack, using observed metadata only."""
from pathlib import Path
import sys,numpy as np
X=Path(__file__).resolve().parent;R=X.parent;J=R/'next_observable_M06_portable_inference_20261202_v1'
sys.path[:0]=[str(X),str(J/'lib'),str(R/'next_all4_frozen_full_method_validation_readiness_20261201/native_lineage_replay_20261201_225921/native')]
from frozen_candidate_stack_runtime import FrozenCandidateStack,waveform_candidate_patches
from observable_pipeline import observation,portable_config
from native_detector import NativeDetector
from production_parent import ParentPredictor
from native_encoder import NativeEncoder
from keep_io import read,bind
class FrozenWaveformPS:
 def __init__(self,dataset,arm='with_peers'):
  self.dataset=dataset;self.arm=arm
  folder=J/'production_factory_20261202_000052';p=folder/'configs'/(dataset+'.json');ref=read(folder/'ALL4_PRODUCTION_FACTORY_PARAMETERS_READY.json')['configs'][dataset]
  actual=bind(p);assert actual['bytes']==ref['bytes'] and actual['sha256']==ref['sha256']
  self.config=portable_config(p);self.detector=NativeDetector(self.config['detector_weights']);self.parent=ParentPredictor(self.config)
  self.encoder=NativeEncoder(self.config['native_teacher'],self.config['native_encoder'],self.config['native_max_length'],self.config['prior'])
  self.stack=FrozenCandidateStack(dataset,arm)
 def predict(self,waves,valid_masks,rows,curves=None,return_fields=False):
  """Waves are the existing canonical ZNE100Hz arrays; rows retain actual observed trace start times."""
  n=len(rows);assert 0<n<=2048 and len(waves)==len(valid_masks)==n
  assert curves is None or len(curves)==n
  metadata=[observation(r) for r in rows];times=[];valids=[];contexts=[];durations=[];native=[];patches=[];parents=[]
  for i,row in enumerate(metadata):
   wave=np.asarray(waves[i],np.float32);valid=np.asarray(valid_masks[i],bool);assert wave.shape==(3,len(valid)) and valid.any() and np.isfinite(wave).all()
   if curves is None:
    ps,qp=self.detector.curves(wave,valid);c=np.vstack((ps,qp[None]))
   else:c=np.asarray(curves[i]);assert c.shape==(3,len(valid))
   parent=self.parent.predict(wave,valid,c,row);duration=parent['duration'];self.encoder.max_length=max(int(self.config['native_max_length']),len(valid));e=self.encoder.encode(c,valid,parent['parent'],duration)
   times.append(e['times']);valids.append(e['candidate_valid']);contexts.append(e['features']);durations.append(duration);native.append(e['hard_P_S'][1]);parents.append(parent['parent'])
   patches.append(waveform_candidate_patches(wave,valid,c,e['times'],e['candidate_valid']))
  automatic=dict(times=np.asarray(times),candidate_valid=np.asarray(valids),context40=np.asarray(contexts),duration=np.asarray(durations),native_baseline=np.asarray(native))
  output=self.stack.predict_encoded(metadata,automatic,np.asarray(patches),return_fields=return_fields)
  if return_fields:output.update(automatic=automatic,frontend_parent=np.asarray(parents))
  return output
