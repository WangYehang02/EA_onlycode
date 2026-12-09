import numpy as np
# Only len(FEATURES) is read by the copied function.
FEATURES=range(11)

def local_features(a):
    times,raw,score=a['refined'],a['raw'],a['score']
    ok=a['native_valid_slot'].astype(bool)&np.isfinite(times)&np.isfinite(raw)&np.isfinite(score)
    n,ph,k=ok.shape
    assert ph==2 and a['thresholds'].shape==(n,2) and np.isfinite(a['thresholds']).all()
    x=np.zeros((n,ph,k,len(FEATURES)),np.float32)
    for j in range(0,n,16):
        step=slice(j,min(n,j+16))
        for p in range(2):
            oth=1-p
            t=times[step,p];v=score[step,p]
            ot=times[step,oth];ov=score[step,oth]
            valid=ok[step,p];other=ok[step,oth]
            tt=t[:,:,None]
            distinct=valid[:,None,:]&(np.abs(tt-t[:,None,:])>.1)
            rscore=np.max(np.where(distinct,v[:,None,:],-np.inf),axis=-1)
            fraction=np.sum(valid[:,None,:]&(v[:,None,:]>v[:,:,None]),axis=-1)/np.maximum(1,valid.sum(1))[:,None]
            delta=(ot[:,None,:]-tt)*(1 if p==0 else -1)
            ordered=other[:,None,:]&(delta>0)
            overlap=other[:,None,:]&(np.abs(delta)<=.25)
            osc=np.where(ordered,ov[:,None,:],-np.inf)
            best=osc.argmax(-1)
            os=np.take_along_axis(osc,best[:,:,None],axis=-1)[:,:,0]
            gap=np.take_along_axis(delta,best[:,:,None],axis=-1)[:,:,0]
            same=np.max(np.where(overlap,ov[:,None,:],-np.inf),axis=-1)
            cut=a['thresholds'][step,oth,None]
            present_r=np.isfinite(rscore);present_o=np.isfinite(os);present_x=np.isfinite(same)
            f=np.stack((v,v-a['thresholds'][step,p,None],np.where(present_r,v-rscore,0.),fraction,
                   np.log1p(np.abs(t-raw[step,p])),np.where(present_o,os-cut,0.),
                   np.log1p(np.where(present_o,np.maximum(gap,0.),0.)),np.where(present_x,same-cut,0.),
                   present_r,present_o,present_x),axis=-1)
            x[step,p]=np.where(valid[:,:,None],f,0.)
    assert np.isfinite(x).all()
    return x,ok
