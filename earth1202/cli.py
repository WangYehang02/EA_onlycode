from pathlib import Path
import argparse
import json


def main():
    from .settings import ARMS, DATASETS
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--arm', choices=ARMS, default='with_peers')
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--parameters', type=Path)
    parser.add_argument('--waveforms', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--retuned', action='store_true')
    parser.add_argument('--return-candidates', action='store_true')
    args = parser.parse_args()
    if args.return_candidates and not args.retuned:
        parser.error('--return-candidates requires --retuned')
    import h5py
    import numpy as np
    from .picker import SourceFreePicker
    rows = json.loads(args.metadata.read_text(encoding='utf-8'))
    routing = {}
    if isinstance(rows, dict):
        if args.retuned:
            routing = {name: rows[name] for name in ('positions', 'groups', 'eligible', 'observation_rows')
                       if name in rows}
        rows = rows['inference']
    waves, valid = [], []
    with h5py.File(args.waveforms, 'r') as source:
        for i in range(len(rows)):
            group = source[f'{i:08d}']
            waves.append(group['wave'][:])
            valid.append(group['valid'][:])
    model = SourceFreePicker(args.dataset, args.weights, args.arm, parameters=args.parameters)
    if args.retuned:
        result = model.predict_retuned(waves, valid, rows, return_candidates=args.return_candidates, **routing)
    else:
        result = model.predict(waves, valid, rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **result)


if __name__ == '__main__':
    main()
