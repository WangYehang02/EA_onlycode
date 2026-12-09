from pathlib import Path
class NativeDetector:
    def __init__(self, checkpoints):
        import torch
        import family_adapter
        from seisbench.models import PhaseNet
        self.torch = torch
        self.family = family_adapter
        self.models = []
        for name, model in [('M01', PhaseNet()), ('M05', family_adapter.build_model('M05'))]:
            path = Path(checkpoints[name])
            saved = torch.load(path, map_location='cpu', weights_only=True)
            model.load_state_dict(saved['model'], strict=True)
            model.eval().cuda()
            for p in model.parameters():
                p.requires_grad_(False)
            self.models.append(model)

    def curves(self, wave, valid):
        import numpy as np
        from baseline_inference_core import predict_record, window_starts
        left, support = predict_record(self.models[0], wave, valid, 'phasenet', 3001, 'cuda', 16)
        assert np.array_equal(support, valid)
        n = len(valid)
        length = 6000
        starts = window_starts(n, length)
        total = np.zeros(n, np.float64)
        count = np.zeros(n, np.int32)
        with self.torch.inference_mode():
            for off in range(0, len(starts), 2):
                selected = starts[off:off + 2]
                batch = np.zeros((len(selected), 3, length), np.float32)
                for j, start in enumerate(selected):
                    used = min(length, n - start)
                    batch[j, :, :used] = wave[:, start:start + used]
                    batch[j, :, np.flatnonzero(~valid[start:start + used])] = 0
                output = self.family.p_probabilities(self.models[1], self.torch.from_numpy(batch).cuda(), 'M05').cpu().numpy()
                for j, start in enumerate(selected):
                    used = min(length, n - start)
                    ii = np.arange(start, start + used)[valid[start:start + used]]
                    total[ii] += output[j, :used][valid[start:start + used]]
                    count[ii] += 1
        assert np.array_equal(count > 0, valid)
        right = np.zeros(n, np.float32)
        right[valid] = (total[valid] / count[valid]).astype(np.float32)
        return left, right
