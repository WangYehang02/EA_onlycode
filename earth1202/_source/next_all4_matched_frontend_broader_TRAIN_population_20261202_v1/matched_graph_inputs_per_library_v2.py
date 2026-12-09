import numpy as np


def node179(latent,probability,context,norm,time,candidate_valid,duration,baseline,active=None):
    n=len(time);assert time.shape==(n,2,19) and latent.shape==(n,2,19,32) and probability.shape==(n,2,19,102) and context.shape==(n,2,19,40)
    assert np.asarray(norm['context_mean']).shape==np.asarray(norm['context_scale']).shape==(40,) and (norm['context_scale']>0).all()
    assert duration.shape==(n,) and baseline.shape==(n,2) and (duration>0).all()
    valid=candidate_valid&np.isfinite(time)
    if active is not None:assert active.shape==(n,);valid=valid&active[:,None,None]
    result=np.empty((n,2,19,179),np.float32)
    for start in range(0,n,128):
        sl=slice(start,start+128);t=time[sl];d=duration[sl,None,None];base=baseline[sl]
        normalized=np.clip((context[sl].astype(np.float32)-norm['context_mean'])/norm['context_scale'],-8,8)
        phase=np.broadcast_to(np.eye(2,dtype=np.float32)[None,:,None,:],t.shape+(2,))
        relative=np.nan_to_num(t/d,nan=0.,posinf=0.,neginf=0.)
        delta=np.nan_to_num((t-base[:,:,None])/d,nan=0.,posinf=0.,neginf=0.)
        close=np.isfinite(base[:,:,None])&(abs(t-base[:,:,None])<=.1000001)
        # Preserve the old F concatenate->float32 numerical contract in bounded chunks.
        block=np.concatenate((latent[sl],probability[sl],normalized,phase,np.clip(relative,-1,1)[...,None],np.clip(delta,-1,1)[...,None],close[...,None]),-1).astype(np.float32)
        block[~valid[sl]]=0.;assert np.isfinite(block).all();result[sl]=block
    return result.reshape(n,38,179)
