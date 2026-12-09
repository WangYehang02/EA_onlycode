import numpy as np
EPS=1e-12

def same(a,b):return (~np.isfinite(a)&~np.isfinite(b))|(np.isfinite(a)&np.isfinite(b)&(abs(a-b)<=1e-6))

def candidates(old,token_time,token_mass,old_mass,prior,duration,mode):
 time=np.concatenate((old[:,None],token_time,np.full((2,1),np.nan)),1).astype(np.float64);mass=np.concatenate((old_mass[:,None],token_mass,np.zeros((2,1))),1).astype(np.float64);assert time.shape==mass.shape==(2,18)
 valid=np.isfinite(time)&(time>=0)&(time<duration);valid[:,0]=True;valid[:,17]=True
 if mode=='finite_only':valid[:,1:17]&=np.isfinite(old)[:,None];valid[:,17]=~np.isfinite(old)
 assert np.isfinite(mass).all() and (mass>=-1e-6).all() and (mass<=1.00001).all();utility=np.where(np.isfinite(time),mass-prior[:,None]/2,0.);edit=~same(time,old[:,None]);shift=np.where(np.isfinite(time)&np.isfinite(old)[:,None],abs(time-old[:,None]),np.where(~np.isfinite(time)&~np.isfinite(old)[:,None],0.,np.inf));return time,utility,valid,edit,shift

def choose_phase(value,valid,edit,shift):
 score=np.where(valid,value,-np.inf);peak=score.max();take=valid&(score>=peak-EPS);take&=edit==edit[take].min();take&=shift<=shift[take].min()+EPS;return int(np.flatnonzero(take)[0])
