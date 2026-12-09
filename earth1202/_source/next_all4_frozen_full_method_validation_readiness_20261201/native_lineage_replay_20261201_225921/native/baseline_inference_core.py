"""Label-free sliding inference; explicit time-preserving stitching."""
import numpy as np
import torch

def window_starts(n,length):
    if n<1 or length<2:raise ValueError('Positive record and window lengths required')
    last=max(0,n-length);starts=list(range(0,last+1,length//2))
    if starts[-1]!=last:starts.append(last)
    return starts

@torch.inference_mode()
def predict_record(model,x,valid,method,length,device='cpu',batch_size=16):
    x=np.asarray(x,np.float32);valid=np.asarray(valid,bool);n=x.shape[-1]
    if x.shape!=(3,n) or valid.shape!=(n,):raise ValueError('Invalid input dimensions')
    x=np.where(valid[None,:],x,0);starts=window_starts(n,length)
    weights=np.maximum(.05,1-np.abs((np.arange(length)-(length-1)/2)/((length-1)/2))).astype(np.float64)
    total=np.zeros((2,n),np.float64);denom=np.zeros(n,np.float64)
    for offset in range(0,len(starts),batch_size):
        selected=starts[offset:offset+batch_size];batch=np.zeros((len(selected),3,length),np.float32)
        for i,start in enumerate(selected):
            count=min(length,n-start);batch[i,:,:count]=x[:,start:start+count]
        tensor=torch.from_numpy(batch).to(device);normalized=model.annotate_batch_pre(tensor,{})
        output=model(normalized)
        ps=output[:,1:3] if method=='phasenet' else torch.stack([output[1],output[2]],dim=1)
        probs=ps.detach().cpu().numpy()
        if probs.shape!=(len(selected),2,length) or not np.isfinite(probs).all() or np.any(probs<0) or np.any(probs>1):raise RuntimeError('Invalid network probability output')
        for i,start in enumerate(selected):
            count=min(length,n-start);w=weights[:count]*valid[start:start+count]
            total[:,start:start+count]+=probs[i,:,:count]*w;denom[start:start+count]+=w
    covered=denom>0
    if not np.array_equal(covered,valid):raise RuntimeError('Sliding grid lost valid input support')
    total[:,covered]/=denom[covered];total[:,~covered]=0
    return total.astype(np.float32),covered

def peak(curve,valid,source_fs):
    valid=np.asarray(valid,bool)
    if not valid.any():return float('nan'),0.
    index=int(np.argmax(np.where(valid,curve,-np.inf)))
    return index*float(source_fs)/100.,float(curve[index])
