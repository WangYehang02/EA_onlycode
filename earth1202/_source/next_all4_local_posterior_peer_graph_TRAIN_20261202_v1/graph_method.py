"""Frozen coarse-time graph candidate decoding and TRAIN-only policy selection."""
import numpy as np
GRID=(0.,.005,.01,.02,.05,.1,None)
def fields(score,time,valid,baseline):
    distance=np.where(np.isfinite(time)&np.isfinite(baseline[:,:,None]),abs(time-baseline[:,:,None]),np.inf)
    index=distance.argmin(-1);index[~np.isfinite(baseline)]=18
    assert np.all((distance.min(-1)<=1e-4)|~np.isfinite(baseline))
    return dict(times=time,mass=score[:,:,:19].astype(float),keep_mass=np.take_along_axis(score[:,:,:19],index[:,:,None],2)[:,:,0].astype(float),baseline=baseline,valid=valid&np.isfinite(time))

def decode(f,parent_F1,gamma,keep_finite=True):
    old=f['baseline'];prior=np.asarray(parent_F1);g=np.asarray([np.inf if x is None else x for x in gamma])
    time=np.concatenate((old[:,:,None],f['times'],np.full(old.shape+(1,),np.nan)),2)
    utility=np.concatenate((np.where(np.isfinite(old),f['keep_mass']-prior[None]/2,0.)[:,:,None],np.where(f['valid'],f['mass']-prior[None,:,None]/2,-np.inf),np.zeros(old.shape+(1,))),2)
    if keep_finite:utility[:,:,-1]=np.where(np.isfinite(old),-np.inf,0.)
    best=utility.argmax(-1);gain=np.take_along_axis(utility,best[:,:,None],2)[:,:,0]-utility[:,:,0]
    pred=np.take_along_axis(time,best[:,:,None],2)[:,:,0];pred=np.where(gain>g[None]+1e-12,pred,old)
    conflict=np.isfinite(pred).all(1)&(pred[:,0]>=pred[:,1]);pred[conflict]=old[conflict]
    if keep_finite:assert not (np.isfinite(old)&~np.isfinite(pred)).any()
    return pred

def counts(y,negative,p):
    known=np.isfinite(y);issued=np.isfinite(p);correct=known&issued&(abs(p-y)<=.1000001)
    return np.stack((correct,(known|negative)&issued&~correct,known&~correct),-1).sum(0)
def f1(c):
    den=2*c[:,0]+c[:,1]+c[:,2]
    return np.divide(2*c[:,0],den,out=np.full(2,np.nan),where=den>0)
def select(f,y,negative,policy):
    rows=np.flatnonzero(policy);a={k:v[rows] for k,v in f.items()};old=a['baseline'];base=counts(y[rows],negative[rows],old);prior=np.nan_to_num(f1(base),nan=.5)
    best=dict(parent_F1=prior.tolist(),gamma=[None,None],keep_finite=True);bestkey=(float(np.nanmean(f1(base))),0);feasible=0
    for gp in GRID:
        for gs in GRID:
            pred=decode(a,prior,(gp,gs),True);c=counts(y[rows],negative[rows],pred)
            if (c[:,0]<base[:,0]).any() or (np.isfinite(f1(base))&(f1(c)+1e-12<f1(base))).any():continue
            if (np.isfinite(y[rows])&(abs(old-y[rows])<=.5000001)&(abs(pred-y[rows])>30)).any():continue
            same=(~np.isfinite(old)&~np.isfinite(pred))|(np.isfinite(old)&np.isfinite(pred)&(abs(old-pred)<=1e-5));key=(float(np.nanmean(f1(c))),-int((~same).sum()));feasible+=1
            if key>bestkey:bestkey=key;best=dict(parent_F1=prior.tolist(),gamma=[gp,gs],keep_finite=True)
    return dict(best,policy_rows=len(rows),feasible_grid_points=feasible,baseline_counts=base.tolist(),objective=bestkey[0])
