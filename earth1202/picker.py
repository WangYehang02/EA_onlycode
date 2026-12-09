from copy import deepcopy
from pathlib import Path
import numpy as np
from ._modules import activate, module
from .assets import resolve, verify
from .settings import ARMS, CONFIG, DATASETS


class SourceFreePicker:
    def __init__(self, dataset, weights, arm='with_peers', memory_limit_gib=3, *, parameters=None):
        if dataset not in DATASETS or arm not in ARMS:
            raise ValueError((dataset, arm))
        activate()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Frozen neural inference requires a CUDA device')
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if memory_limit_gib is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., memory_limit_gib * 2**30 / total))
        runtime = module('selected_weight_runtime')
        local_class = module('model').LocalResidualPosterior
        graph_class = module('graph_model').CandidatePeerGraph
        forest_class = module('frozen_forest').FrozenForest
        base_class = runtime.FrozenCandidateStack
        root = Path(weights).resolve()
        cfg = deepcopy(CONFIG[dataset])
        chosen = cfg['arms'][arm]
        checked = set()

        def path(name):
            if name not in checked:
                verify(root, name)
                checked.add(name)
            return resolve(root, name)

        def neural(cls, name):
            saved = torch.load(path(name), map_location='cpu', weights_only=True)
            model = cls().cuda()
            model.load_state_dict(saved['state'])
            model.eval().requires_grad_(False)
            return model, saved

        def view(raw, graph):
            obj = object.__new__(base_class)
            obj.torch, obj.device, obj.arm = torch, 'cuda', arm
            obj.local, saved = neural(local_class, raw)
            obj.mean = saved['context_mean'].numpy()
            obj.scale = saved['context_scale'].numpy()
            obj.graph, _ = neural(graph_class, graph)
            return obj

        base = view(chosen['raw_checkpoint'], chosen['graph_checkpoint'])
        base.h = {'policy': chosen['graph_policy']}
        base.b = {'policy': chosen['child_policy']}
        base.child = None
        if chosen['child_checkpoint'] is not None:
            base.child, _ = neural(graph_class, chosen['child_checkpoint'])
        stack = object.__new__(runtime.SelectedWeightStack)
        stack.base, stack.arm, stack.torch = base, arm, torch
        stack.family, stack.profile = chosen['family'], chosen['profile']
        stack.view = base if chosen['family'] == 'M239' else view(chosen['selected_raw_checkpoint'], chosen['selected_graph_checkpoint'])
        stack.head = {'policy': chosen['policy']}
        stack.forest = forest_class(path(chosen['forest']))

        frontend = cfg['frontend']
        for key in ('B1', 'native_teacher', 'native_encoder'):
            frontend[key] = str(path(frontend[key]))
        for key in ('own53', 'normalization', 'detector_weights'):
            frontend[key] = {k: str(path(v)) for k, v in frontend[key].items()}
        for forest in frontend['forests']:
            forest['path'] = str(path(forest['path']))
        pipeline_class = module('frozen_waveform_ps_runtime_v2').FrozenWaveformPS
        pipe = object.__new__(pipeline_class)
        pipe.dataset, pipe.arm, pipe.config, pipe.stack = dataset, arm, frontend, stack
        pipe.detector = module('native_detector').NativeDetector(frontend['detector_weights'])
        pipe.parent = module('production_parent').ParentPredictor(frontend)
        pipe.encoder = module('native_encoder').NativeEncoder(frontend['native_teacher'], frontend['native_encoder'], frontend['native_max_length'], frontend['prior'])
        self.pipeline, self.stack, self.dataset, self.arm = pipe, stack, dataset, arm
        self.parameters = None if parameters is None else Path(parameters).resolve()
        self._guard = None
        self._readout = None

    def predict(self, waves, valid_masks, rows, curves=None, return_fields=False):
        for wave, valid, row in zip(waves, valid_masks, rows, strict=True):
            if float(row['sampling_rate_hz']) != 100.:
                raise ValueError('Supply canonical ZNE waveforms sampled at 100 Hz')
            if int(row['n_samples']) != len(valid) or np.asarray(wave).shape != (3, len(valid)):
                raise ValueError('Waveform length or component shape differs from metadata')
        return self.pipeline.predict(waves, valid_masks, rows, curves=curves, return_fields=return_fields)

    def predict_encoded(self, rows, automatic, patches, return_fields=False):
        return self.stack.predict_encoded(rows, automatic, patches, return_fields=return_fields)

    def predict_retuned(self, waves, valid_masks, rows, curves=None, *,
                        positions=None, groups=None, eligible=None, observation_rows=None,
                        return_candidates=False):
        from .readout import CalibratedReadout
        from .receiver_guard import ReceiverGuard

        payload = self.predict(waves, valid_masks, rows, curves=curves, return_fields=True)
        if self._guard is None:
            guard = ReceiverGuard(self.dataset, device=self.stack.base.device, parameters=self.parameters)
            readout = CalibratedReadout(self.dataset, parameters=self.parameters)
            self._guard, self._readout = guard, readout
        anchor = self._guard.apply(
            rows, waves, valid_masks, payload, positions=positions, groups=groups, eligible=eligible,
            observation_rows=observation_rows,
        )
        automatic = payload['automatic']
        times = automatic['times']
        valid = automatic['candidate_valid']
        probability = payload['correctness_probability']
        prediction = self._readout.predict(times, valid, probability, anchor)
        result = dict(trace_id=payload['trace_id'], predicted_time=prediction)
        if return_candidates:
            result.update(times=times, valid=valid, probability=probability, anchor=anchor)
        return result
