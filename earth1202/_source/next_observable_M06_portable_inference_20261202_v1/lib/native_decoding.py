import numpy as np
import decode_primitives as Q

def decode(old,time,mass,prior,duration,mode):
 out=old.copy()
 for i in range(len(old)):
  tt,uu,vv,ee,ss=Q.candidates(old[i],time[i,:,1:17],mass[i,:,1:17],mass[i,:,0],prior,float(duration[i]),mode)
  aux=time[i,:,17];am=mass[i,:,17];av=np.isfinite(aux)&(aux>=0)&(aux<duration[i])
  if mode=='finite_only':av&=np.isfinite(old[i])
  best=np.where(vv[:,:17]&np.isfinite(tt[:,:17]),mass[i,:,:17],-np.inf).max(-1);av&=am>best+1e-8
  au=np.where(np.isfinite(aux),am-prior/2,0);ae=~Q.same(aux,old[i]);ash=np.where(np.isfinite(aux)&np.isfinite(old[i]),abs(aux-old[i]),np.inf)
  tt=np.concatenate((tt[:,:17],aux[:,None],tt[:,17:]),-1);uu=np.concatenate((uu[:,:17],au[:,None],uu[:,17:]),-1);vv=np.concatenate((vv[:,:17],av[:,None],vv[:,17:]),-1);ee=np.concatenate((ee[:,:17],ae[:,None],ee[:,17:]),-1);ss=np.concatenate((ss[:,:17],ash[:,None],ss[:,17:]),-1);ix=[Q.choose_phase(uu[p],vv[p],ee[p],ss[p]) for p in (0,1)];out[i]=tt[np.arange(2),ix]
 conflict=np.isfinite(out).all(1)&(out[:,0]>=out[:,1]);out[conflict]=old[conflict]
 if mode=='finite_only':assert np.array_equal(np.isfinite(out),np.isfinite(old))
 return out
