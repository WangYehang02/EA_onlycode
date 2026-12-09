"""Shared observation-only event/station peer rule, exactly matching frozen CAL metadata."""
from collections import defaultdict
import numpy as np

def observed_peers(rows,duration,active=None,component=None):
    n=len(rows);ids=np.asarray([str(r['trace_id']) for r in rows]);event=np.asarray([str(r.get('event_id') or '') for r in rows]);site=np.asarray([str(r.get('physical_site_id') or r.get('station_id') or '') for r in rows])
    start=np.asarray([r.get('trace_start_epoch_s',np.nan) for r in rows],float);duration=np.asarray(duration,float);end=start+duration
    station=np.asarray([[r.get('station_latitude',np.nan),r.get('station_longitude',np.nan),float(r.get('station_elevation_m',np.nan))/1000] for r in rows],float)
    clock=np.isfinite(start)&np.isfinite(end)&(end>start);coord=np.isfinite(station).all(1)&(abs(station[:,0])<=90)&(abs(station[:,1])<=180)
    active=np.ones(n,bool) if active is None else np.asarray(active,bool);assert active.shape==(n,)
    peer=np.full((n,6),-1,np.int32);distance=np.full((n,6),np.nan);groups=defaultdict(list)
    for i,e in enumerate(event):
        if e and active[i]:groups[e].append(i)
    for group in groups.values():
        for row in group:
            others=[v for v in group if site[v] and site[v]!=site[row] and clock[v] and clock[row] and start[v]<=end[row] and end[v]>=start[row] and (component is None or component[v]==component[row])]
            distinct={}
            for v in others:
                key=(-max(0.,min(float(end[v]),float(end[row]))-max(float(start[v]),float(start[row]))),abs(float(start[v]-start[row])),str(ids[v]))
                if site[v] not in distinct or key<distinct[site[v]][0]:distinct[site[v]]=(key,v)
            candidates=[]
            for _,v in distinct.values():
                if coord[row] and coord[v]:
                    lat1,lat2=np.radians(station[[row,v],0]);dl=np.radians(station[v,1]-station[row,1]);dd=6371.0088*2*np.arcsin(np.sqrt(np.clip(np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dl/2)**2,0,1)))
                else:dd=float('inf')
                candidates.append((dd,site[v],str(ids[v]),v))
            for slot,(dd,_,_,v) in enumerate(sorted(candidates)[:6]):peer[row,slot]=v;distance[row,slot]=dd if np.isfinite(dd) else np.nan
    safe=np.maximum(peer,0);live=peer>=0
    assert np.all(~live|((event[:,None]==event[safe])&(site[:,None]!=site[safe])&active[:,None]&active[safe]))
    return dict(trace_id=ids,event_id=event,physical_site_id=site,station_lat_lon_elevation=station,station_coordinates_valid=coord,peer_index=peer,peer_distance_km=distance,peer_clock_difference=start[safe]-start[:,None],duration=duration)
