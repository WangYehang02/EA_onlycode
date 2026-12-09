import numpy as np
from scipy.signal import find_peaks

def ranked(q,valid):
    idx,_=find_peaks(q,distance=10)
    idx=idx[valid[idx]]
    return idx[np.lexsort((idx,-q[idx]))]

def nominate(p,s,q,valid):
    result=np.full((2,128),np.nan,np.float32)
    probability=np.zeros_like(result)
    for ph,curve in enumerate((np.maximum(p,q),s)):
        curve=np.where(valid,np.clip(np.nan_to_num(curve,nan=0.),0.,1.),0.)
        pool=[ranked(curve,valid)[:64]]
        for delay,quota in zip((3,10,25),(21,21,22)):
            prev=np.concatenate((np.zeros(delay),curve[:-delay]))
            pool.append(ranked(np.maximum(curve-prev,0.),valid)[:quota])
        unique=[];seen=set()
        for part in pool:
            for tick in part:
                if int(tick) not in seen:unique.append(int(tick));seen.add(int(tick))
        ticks=np.array(unique[:128],int)
        result[ph,:len(ticks)]=ticks/100.
        pc=(p+q)*.5 if ph==0 else s
        probability[ph,:len(ticks)]=pc[ticks]
    return result,probability
