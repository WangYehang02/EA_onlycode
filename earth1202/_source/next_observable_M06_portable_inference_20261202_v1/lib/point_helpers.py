import numpy as np

def point_fields(prob,old,live):
 n,_,ll=prob.shape;length=ll-1;grid=np.arange(length,dtype=np.float64)/100;proposal=np.full((n,2),np.nan);gain=np.full((n,2),-np.inf);inc=np.zeros((n,2));best=np.zeros((n,2));null=prob[:,:,-1].astype(np.float64);top_t=np.full((n,2,16),np.nan);top_mass=np.zeros((n,2,16))
 for k in range(n):
  for ph in (0,1):
   p=prob[k,ph,:length].astype(np.float64);cum=np.r_[0.,np.cumsum(p)];ix=np.arange(length);mass=cum[np.minimum(ix+11,length)]-cum[np.maximum(ix-10,0)];mass[~live[k]]=-np.inf;peak=float(mass.max());best[k,ph]=peak
   if not np.isfinite(peak):continue
   ties=np.flatnonzero(mass>=peak-1e-8);pick=int(ties[np.argmin(abs(grid[ties]-old[k,ph]))]) if np.isfinite(old[k,ph]) else int(ties[0]);time=float(grid[pick]);inc[k,ph]=p[abs(grid-old[k,ph])<=.1000001].sum() if np.isfinite(old[k,ph]) else 0.
   if np.isfinite(old[k,ph]) and inc[k,ph]>=peak-1e-8:time=float(old[k,ph])
   if peak>null[k,ph]:proposal[k,ph]=time;gain[k,ph]=peak-inc[k,ph]
   work=mass.copy()
   for j in range(16):
    pos=int(np.argmax(work))
    if not np.isfinite(work[pos]):break
    top_t[k,ph,j]=grid[pos];top_mass[k,ph,j]=work[pos];work[max(0,pos-20):min(length,pos+21)]=-np.inf
 return dict(proposal=proposal,gain=gain,mass_old=inc,mass_best=best,NULL_mass=null,top16_time=top_t,top16_mass=top_mass)
