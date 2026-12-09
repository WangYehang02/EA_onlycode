import numpy as np

def raw_pick(a):
 p,t,valid=a['probability'],a['times'],a['valid'];k=t.shape[-1]
 candidate=np.where(valid,p[...,:k],-np.inf);ix=candidate.argmax(-1)
 confidence=np.take_along_axis(candidate,ix[...,None],-1)[...,0]
 out=np.take_along_axis(t,ix[...,None],-1)[...,0]
 out=np.where((confidence>=p[...,-1])&np.isfinite(confidence),out,np.nan)
 bad=np.isfinite(out).all(1)&(out[:,0]>=out[:,1]);weak=confidence.argmin(-1)
 out[np.flatnonzero(bad),weak[bad]]=np.nan
 return out
