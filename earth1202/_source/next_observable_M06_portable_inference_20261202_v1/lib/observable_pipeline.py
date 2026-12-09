"""The common frozen method: waveform -> automatic parent -> native and peer decoding."""
import json
from pathlib import Path
import numpy as np
from native_detector import NativeDetector
from production_parent import ParentPredictor
from native_encoder import NativeEncoder
from peer_head import PeerHead
from peer_inputs import pool_curves, select_peers

ALLOW = ('trace_id','event_id','station_id','physical_site_id','waveform_path',
         'waveform_key','component_order','sampling_rate_hz','n_samples',
         'trace_start_epoch_s','station_latitude','station_longitude','station_elevation_m')


def observation(row):
    # Do not iterate over or convert any field outside this list.
    out={k:row.get(k) for k in ALLOW}
    assert out['trace_id'] is not None
    for k in ('trace_start_epoch_s','station_latitude','station_longitude'):
        out[k]=np.nan if out[k] is None else float(out[k])
    out['station_elevation_m']=0. if out['station_elevation_m'] is None else float(out['station_elevation_m'])
    out['n_samples']=int(out['n_samples']);out['sampling_rate_hz']=float(out['sampling_rate_hz'])
    assert out['n_samples']>0 and out['sampling_rate_hz']>0
    return out


def portable_config(path):
    def convert(x):
        if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
        if isinstance(x,list):return [convert(v) for v in x]
        if isinstance(x,str) and x.startswith('/data/mnt_data/yehang/'):
            return '/mnt/yehang/'+x[len('/data/mnt_data/yehang/'):]
        return x
    return convert(json.loads(Path(path).read_text()))


def peer_selection(rows,query):
    # Absent grouping is unknown membership, never one giant event.
    if rows[query].get('event_id') in (None,''):return []
    return select_peers(rows,query)


class SourceFreePipeline:
    def __init__(self,config):
        self.config=config
        self.detector=NativeDetector(config['detector_weights'])
        self.parent=ParentPredictor(config)
        self.encoder=NativeEncoder(config['native_teacher'],config['native_encoder'],config['native_max_length'],config['prior'])
        self.peer=PeerHead(config['joint_S_head'],config['prior'],config['peer_maxbins'])

    def first_pass(self,wave,valid,row,curves=None):
        obs=observation(row);wave=np.asarray(wave,np.float32);valid=np.asarray(valid,bool)
        assert wave.shape==(3,len(valid)) and valid.any() and np.isfinite(wave).all()
        if curves is None:
            left,right=self.detector.curves(wave,valid);curves=np.vstack((left,right[None]))
        parent=self.parent.predict(wave,valid,curves,obs)
        # The registered length is a minimum padding size, never a crop bound.
        self.encoder.max_length=max(int(self.config['native_max_length']),len(valid))
        encoded=self.encoder.encode(curves,valid,parent['parent'],parent['duration'])
        return dict(parent=parent['parent'],core_parent=parent['core_parent'],duration=parent['duration'],
                    classifier_calls=parent['classifier_calls'],encoded=encoded,profile=pool_curves(curves,valid))

    def finish(self,first,query,peers,profiles):
        return self.peer.predict(first['encoded'],first['parent'],first['duration'],
                                 observation(query),[(observation(r),d) for r,d in peers],profiles)

    def frozen_models(self):
        return list(self.detector.models)+[self.parent.b1,*self.parent.heads.values(),self.encoder.teacher,self.encoder.encoder,self.peer.model]
