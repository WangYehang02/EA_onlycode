"""Read-only NumPy inference for exported binary continuous HistGradientBoosting trees."""
import numpy as np

class FrozenForest:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.baseline=float(f['baseline'].reshape(-1)[0]);self.nodes=[f[f'tree_{i:03d}'] for i in range(int(f['n_trees']))]
        assert all(not n['is_categorical'].any() for n in self.nodes)

    def raw_decision(self,x):
        x=np.asarray(x,np.float64);assert x.ndim==2
        raw=np.full(len(x),self.baseline,np.float64)
        for nodes in self.nodes:
            at=np.zeros(len(x),np.int64)
            for depth in range(128):
                active=~nodes['is_leaf'][at].astype(bool)
                if not active.any():break
                rows=np.flatnonzero(active);n=at[rows];value=x[rows,nodes['feature_idx'][n]]
                left=np.where(np.isnan(value),nodes['missing_go_to_left'][n].astype(bool),value<=nodes['num_threshold'][n])
                at[rows]=np.where(left,nodes['left'][n],nodes['right'][n])
            else:raise RuntimeError('Invalid tree traversal')
            raw+=nodes['value'][at]
        return raw

    def probability(self,x):
        return 1/(1+np.exp(-self.raw_decision(x)))
