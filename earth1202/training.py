from pathlib import Path
import argparse
import json
import sys
from ._modules import module
from .settings import DATASETS


def export_forest(model, path):
    import numpy as np

    fields = dict(baseline=np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1),
                  n_trees=np.array(len(model._predictors), dtype=np.int64))
    for index, trees in enumerate(model._predictors):
        if len(trees) != 1 or trees[0].nodes['is_categorical'].any():
            raise ValueError('Expected continuous binary classification trees')
        fields[f'tree_{index:03d}'] = trees[0].nodes
    with path.open('xb') as stream:
        np.savez_compressed(stream, **fields)


def fit_head(dataset, features, observations, supervision, output):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    if 'torch' in sys.modules:
        raise RuntimeError('Run calibration in a separate CPU process')
    import joblib
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    method = module('meta_stack_method')
    forest_class = module('frozen_forest').FrozenForest
    with np.load(observations, allow_pickle=False) as stream:
        data = {k: stream[k] for k in stream.files}
    with np.load(supervision, allow_pickle=False) as stream:
        sup = {k: stream[k] for k in stream.files}
    x = np.load(features, mmap_mode='r', allow_pickle=False)
    fit, policy, held = (np.asarray(sup[k], bool) for k in ('fit', 'policy_cal', 'outer_held'))
    if not np.array_equal(data['trace_id'], sup['trace_id']):
        raise ValueError('Feature/supervision trace ordering differs')
    if x.shape != data['coarse_times'].shape + (239,) or x.dtype != np.float16:
        raise ValueError('Expected frozen float16 candidate239 features')
    if not fit.any() or not policy.any() or (fit & policy).any() or ((fit | policy) & held).any():
        raise ValueError('Fitting, policy and held roles must be disjoint')
    groups = sup['unit'] if 'unit' in sup else sup['component']
    for left, right in ((fit, policy), (fit, held), (policy, held)):
        if set(groups[left].tolist()) & set(groups[right].tolist()):
            raise ValueError('Component leakage across supervision roles')
    if np.isfinite(sup['y'][held]).any() or sup['negative'][held].any():
        raise ValueError('Outer-held annotations must be masked')
    train, target, weight, audit = method.target_arrays(x, data, sup['y'], sup['negative'], fit)
    params = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=10., learning_rate=.05, early_stopping=False,
                  random_state=20261202 + 100 * DATASETS.index(dataset) + 3)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=2):
        model = HistGradientBoostingClassifier(**params)
        model.fit(train, target, sample_weight=weight)
        joblib.dump(model, folder / 'MODEL.joblib', compress=3)
        forest_path = folder / 'FROZEN_FOREST.npz'
        export_forest(model, forest_path)
        valid = data['candidate_valid'] & np.isfinite(data['coarse_times'])
        score = method.probability(model, x, valid)
        forest_score = method.probability(forest_class(forest_path), x, valid)
        error = float(abs(score - forest_score).max(initial=0.))
        if error > 1e-12:
            raise RuntimeError('Frozen tree export changed probabilities')
        config = method.select(data, score, sup['y'], sup['negative'], policy)
    (folder / 'POLICY.json').write_text(json.dumps(dict(dataset=dataset, parameters=params,
        policy=config, target_audit=audit,
        probability_error=error), allow_nan=False, indent=2), encoding='utf-8')
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--supervision', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fit_head(args.dataset, args.features, args.observations, args.supervision, args.output)


if __name__ == '__main__':
    main()
