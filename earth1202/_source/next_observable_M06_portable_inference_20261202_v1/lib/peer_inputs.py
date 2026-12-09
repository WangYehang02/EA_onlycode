"""Observation-only station selection and dense reference features."""
import numpy as np

def station(row):
    return np.array([float(row.get('station_latitude',np.nan)),float(row.get('station_longitude',np.nan)),float(row.get('station_elevation_m',np.nan))/1000],float)

def observed_clock(row):
    try:
        start=float(row.get('trace_start_epoch_s',np.nan));duration=int(row['n_samples'])/float(row['sampling_rate_hz'])
    except (TypeError,ValueError,KeyError):return np.nan,np.nan
    return start,start+duration

def physical_site(row):return str(row.get('physical_site_id') or row.get('station_id') or row['trace_id'])

def select_peers(rows,query,max_peers=6):
    q=rows[query];start,end=observed_clock(q);a=station(q)
    if not np.isfinite([start,end,*a]).all() or end<=start:return []
    distinct={}
    for i,r in enumerate(rows):
        if str(r['event_id'])!=str(q['event_id']) or physical_site(r)==physical_site(q):continue
        s,e=observed_clock(r);b=station(r)
        if not np.isfinite([s,e,*b]).all() or e<=s or s>end or e<start:continue
        key=(-max(0.,min(e,end)-max(s,start)),abs(s-start),str(r['trace_id']));site=physical_site(r)
        if site not in distinct or key<distinct[site][0]:distinct[site]=(key,i)
    candidates=[]
    for _,i in distinct.values():
        b=station(rows[i]);lat1,lat2=np.radians([a[0],b[0]]);dl=np.radians(b[1]-a[1])
        dd=6371.0088*2*np.arcsin(np.sqrt(np.clip(np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dl/2)**2,0,1)))
        candidates.append((float(dd),physical_site(rows[i]),str(rows[i]['trace_id']),i))
    return [(i,dd) for dd,_,_,i in sorted(candidates)[:max_peers]]

def pool_curves(curves,valid):
    p=np.asarray(curves).astype(np.float16).astype(np.float32);valid=np.asarray(valid,bool);length=len(valid);nb=(length+49)//50;native=nb*50
    grid=np.arange(native,dtype=np.int64).reshape(nb,50);mask=np.zeros(native,bool);mask[:length]=valid;mask=mask.reshape(nb,50);count=mask.sum(-1)
    block=np.zeros((3,native),np.float32);block[:,:length]=np.where(valid[None],p,0);block=block.reshape(3,nb,50)
    maximum=block.max(-1);mean=block.sum(-1,dtype=np.float64)/np.maximum(count,1)[None];denom=np.minimum(50,np.maximum(0,length-np.arange(nb)*50));fraction=count/np.maximum(denom,1)
    pooled=np.empty((7,nb),np.float32);pooled[0:6:2]=maximum;pooled[1:6:2]=mean;pooled[6]=fraction
    centres=np.where(count>0,(grid*mask).sum(-1)/np.maximum(count,1),(grid[:,0]+np.minimum(grid[:,-1],length-1))/2)/100
    return dict(keys=pooled.astype(np.float16),valid=count>0,time=centres.astype(np.float32))

def reference_batch(query,peers,profiles,maxbins):
    keys=np.zeros((6*maxbins,11),np.float32);time=np.zeros(6*maxbins,np.float64);valid=np.zeros(6*maxbins,bool);qstart,_=observed_clock(query);a=station(query)
    if not np.isfinite([qstart,*a]).all():return keys,time,valid,False
    for slot,(r,distance) in enumerate(peers[:6]):
        p=profiles[str(r['trace_id'])];b=station(r);start,_=observed_clock(r)
        if not np.isfinite([start,*b]).all():continue
        n=len(p['valid']);assert n<=maxbins;sl=slice(slot*maxbins,slot*maxbins+n)
        keys[sl,:7]=p['keys'].T;valid[sl]=p['valid'];time[sl]=(float(start)-float(qstart))+p['time'].astype(np.float64)
        lat=np.radians((a[0]+b[0])/2);dx=np.radians(((b[1]-a[1]+180)%360)-180)*6371.0088*np.cos(lat);dy=np.radians(b[0]-a[0])*6371.0088;dz=b[2]-a[2]
        keys[sl,7:]=np.nan_to_num(np.array([dx/100,dy/100,dz/10,distance/100]),nan=0.,posinf=0.,neginf=0.)
    return keys,time,valid,bool(valid.any())
