import numpy as np


def numpy_batch(a,row):
    m=a['metadata'];peer=a['peer'][row];b=len(row)
    rv=a['valid'][peer]&a['peer_live'][row,:,None]
    elevation=m['station_lat_lon_elevation'][peer,2]-m['station_lat_lon_elevation'][row,None,2]
    clock=np.nan_to_num(m['peer_clock_difference'][row],nan=0.)
    distance=np.nan_to_num(m['peer_distance_km'][row],nan=0.,posinf=0.)
    return (a['node'][row],a['node'][peer].reshape(b,228,179),a['valid'][row],rv.reshape(b,228),a['time'][row],a['time'][peer].reshape(b,228),np.repeat(clock,38,axis=1).astype(np.float32),np.repeat(distance,38,axis=1).astype(np.float32),np.repeat(np.nan_to_num(elevation,nan=0.),38,axis=1).astype(np.float32))


def torch_batch(a,row,torch):
    return tuple(torch.as_tensor(v,device='cuda') for v in numpy_batch(a,row))
