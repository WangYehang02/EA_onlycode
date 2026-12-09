import numpy as np

def one(prob,valid,ticks):
    p=np.where(valid,np.clip(np.nan_to_num(prob,nan=0.),0.,1.),0.).astype(float)
    idx=np.clip(ticks,0,len(p)-1)
    out=[]
    for power in (1,2,4):
        w=p**power
        cum=np.concatenate(([0.],np.cumsum(w)))
        mass=max(cum[-1],1e-30)
        before=cum[idx+1]/mass
        near=[]
        for half in (50,200):
            low=np.maximum(idx-half,0);high=np.minimum(idx+half+1,len(p))
            near.append((cum[high]-cum[low])/mass)
        out.extend((before,*near))
    return np.stack(out,-1).astype(np.float32)
