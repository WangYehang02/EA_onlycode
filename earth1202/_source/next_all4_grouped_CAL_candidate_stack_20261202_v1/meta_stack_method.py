"""One common CAL candidate correctness head; prediction has no target argument."""
import hashlib,numpy as np
from pathlib import Path
import sys
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1'))
from graph_method import fields,decode,counts,f1,GRID
EPS=.1000001
def target_arrays(x,a,y,negative,fit):
    valid=a['candidate_valid']&np.isfinite(a['coarse_times'])
    known=(np.isfinite(y)|negative)&fit[:,None]
    ok=valid&known[:,:,None]
    positive=np.isfinite(y[:,:,None])&(abs(a['coarse_times']-y[:,:,None])<=EPS)
    row_count=np.maximum(valid.sum(-1),1)
    phase_count=np.maximum(known.sum(0),1)
    balance=known.sum()/2/phase_count
    weight=np.broadcast_to((balance[None,:]/row_count)[:,:,None],ok.shape)[ok].astype(np.float64)
    weight/=weight.mean()
    target=positive[ok].astype(np.uint8);indices=np.argwhere(ok).astype(np.int64)
    digest=hashlib.sha256()
    for v in (indices,target,weight):
        digest.update(str(v.dtype).encode());digest.update(str(v.shape).encode());digest.update(v.tobytes())
    assert len(target)>0 and set(target.tolist())=={0,1}
    return np.asarray(x[ok],np.float32),target,weight,dict(target_weight_sampling_sha256=digest.hexdigest(),candidate_rows=len(target),positive_candidates=int(target.sum()),fit_known_phase_rows=known.sum(0).tolist(),mean_weight=float(weight.mean()))
def probability(model,x,valid):
    score=np.zeros(valid.shape,np.float64)
    index=np.argwhere(valid)
    for start in range(0,len(index),32768):
        at=index[start:start+32768];z=np.asarray(x[at[:,0],at[:,1],at[:,2]],np.float32)
        p=model.predict_proba(z)[:,1] if hasattr(model,'predict_proba') else model.probability(z)
        score[at[:,0],at[:,1],at[:,2]]=p
    assert np.isfinite(score).all() and (score>=0).all() and (score<=1).all()
    return score
def predict(a,score,config):
    return decode(fields(score,a['coarse_times'],a['candidate_valid'],a['parent_B']),config['parent_F1'],config['gamma'],True)
def select(a,score,y,negative,policy):
    rows=np.flatnonzero(policy);assert len(rows)>0
    subset={k:a[k][rows] for k in ('coarse_times','candidate_valid','parent_B','native')}
    fields_local=fields(score[rows],subset['coarse_times'],subset['candidate_valid'],subset['parent_B'])
    truth=y[rows];neg=negative[rows];old=subset['parent_B'];base=counts(truth,neg,old);prior=np.nan_to_num(f1(base),nan=.5)
    best=dict(parent_F1=prior.tolist(),gamma=[None,None],keep_finite=True);bestkey=(float(np.nanmean(f1(base))),0);feasible=0
    for gp in GRID:
        for gs in GRID:
            pred=decode(fields_local,prior,(gp,gs),True);c=counts(truth,neg,pred)
            if (c[:,0]<base[:,0]).any() or (np.isfinite(f1(base))&(f1(c)+1e-12<f1(base))).any():continue
            if any((np.isfinite(truth)&(abs(ref-truth)<=.5000001)&(abs(pred-truth)>30)).any() for ref in (old,subset['native'])):continue
            same=(~np.isfinite(old)&~np.isfinite(pred))|(np.isfinite(old)&np.isfinite(pred)&(abs(old-pred)<=1e-5))
            key=(float(np.nanmean(f1(c))),-int((~same).sum()));feasible+=1
            if key>bestkey:bestkey=key;best=dict(parent_F1=prior.tolist(),gamma=[gp,gs],keep_finite=True)
    prediction=decode(fields_local,best['parent_F1'],best['gamma'],True);after=counts(truth,neg,prediction)
    assert (after[:,0]>=base[:,0]).all() and (f1(after)+1e-12>=f1(base)).all()
    return dict(best,policy_rows=len(rows),parent_counts=base.tolist(),selected_counts=after.tolist(),objective=bestkey[0],feasible_grid_points=feasible,policy_labels_only=True)
