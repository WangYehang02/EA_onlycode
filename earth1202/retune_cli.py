import argparse
from pathlib import Path

import numpy as np

from .readout import CalibratedReadout
from .settings import DATASETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parameters", type=Path)
    args = parser.parse_args()
    with np.load(args.candidates, allow_pickle=False) as packet:
        trace_id = packet["trace_id"]
        anchor = packet["anchor"]
        if trace_id.shape != (len(anchor),):
            raise ValueError("Expected one trace identifier per candidate record")
        picks = CalibratedReadout(args.dataset, args.parameters).predict(
            packet["times"],
            packet["valid"],
            packet["probability"],
            anchor,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, trace_id=trace_id, predicted_time=picks)


if __name__ == "__main__":
    main()
