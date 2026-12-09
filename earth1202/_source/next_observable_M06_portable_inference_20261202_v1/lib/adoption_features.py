import numpy as np
def proposal(t,v,x,cp,tp,parent,ph,duration):
    old=parent[ph];present=np.isfinite(old);oldslot=int(np.nanargmin(abs(t[ph,:32]-old))) if present else -1
    probabilities=np.r_[cp[ph,:-1],tp[ph,:-1]];eligible=v[ph]&np.isfinite(t[ph])&(t[ph]>=0)&(t[ph]<duration)
    if present:eligible&=abs(t[ph]-old)<=2
    choices=[] if not present else [oldslot]
    for lo,hi in [(0,32),(32,160)]:
        ii=np.flatnonzero(eligible[lo:hi])+lo;choices.extend(ii[np.argsort(-probabilities[ii],kind='stable')[:8]].tolist())
    keep=[];seen=set()
    for k in choices:
        value=old if present and k==oldslot else t[ph,k];token=round(float(value),4)
        if token not in seen:keep.append(k);seen.add(token)
    assert len(keep)<=17
    times=np.full(17,np.nan);valid=np.zeros(17,bool);features=np.zeros((17,133),np.float32)
    times[:len(keep)]=t[ph,keep];valid[:len(keep)]=True
    if present:times[0]=old
    core=cp[ph];tail=tp[ph];oldprob=float(core[oldslot]) if present else 0.
    other=parent[1-ph];op=np.isfinite(other);otherprob=float(cp[1-ph,np.nanargmin(abs(t[1-ph,:32]-other))]) if op else 0.
    entropy=lambda p:float(-(p*np.log(np.maximum(p,1e-12))).sum())
    oldx=np.array(x[ph,oldslot],float) if present else np.zeros(53)
    for j,k in enumerate(keep):
        value=times[j];delta=value-old if present else 0.;own=np.array(x[ph,k],float)
        extra=[not present,probabilities[k],oldprob,core[-1],tail[-1],np.log(max(float(probabilities[k]),1e-8)),np.log(max(oldprob,1e-8)),np.clip(delta,-30,30),np.log1p(abs(delta)),entropy(core),entropy(tail),op,np.clip(value-other,-210,210) if op else 0,otherprob,cp[1-ph,-1],value/max(duration,1),old/max(duration,1) if present else 0]
        features[j]=np.nan_to_num(np.r_[own,own-oldx,extra,np.zeros(10)],nan=0,posinf=0,neginf=0)
    return times,valid,features
