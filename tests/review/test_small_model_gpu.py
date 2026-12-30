"""Opt-in Distill contract test. NNSLR_TEST_BIG_SOURCES points to a cache of SHA-named ONNX files.

Run with Distill's interpreter and one free V100. Synthetic inputs only, no download or optimizer.
"""
import os
from pathlib import Path

import pytest

from nnslr_tools import big_model as bm
from nnslr_tools import big_model_train as worker


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get('NNSLR_TEST_BIG_SOURCES'), reason='needs cached Impala and Small Models')
@pytest.mark.parametrize('key', bm.SMALL)
def test_original_student_gradients_and_streaming_round_trip(key, tmp_path):
    import numpy as np
    import onnx
    import torch

    from nnslr_tools.small_model import SmallStudent

    assert torch.cuda.device_count() == 1
    cache = Path(os.environ['NNSLR_TEST_BIG_SOURCES'])
    teacher_sha = bm.CATALOG['0468a55e-bf03-45c9-a32e-e5d05f42b412/24576'][1]
    student_sha = bm.SMALL[key][1]
    source = worker.verified(cache / (student_sha + '.onnx'), student_sha)
    teacher, model = worker.load_models(worker.verified(cache / (teacher_sha + '.onnx'), teacher_sha), source, False)
    assert isinstance(model, SmallStudent)
    rng = np.random.default_rng(83)
    inputs = {k: rng.integers(0, 256, (2, 9, 12, 128, 256), dtype='uint8') for k in ('img', 'big_img')}
    inputs.update(desire_pulse=np.zeros((2, 33, 8), 'f'), traffic_convention=np.tile(np.array([1., 0.], 'f'), (2, 33, 1)),
                  action_t=np.full((2, 33, 2), .3, 'f'))
    targets = {k: np.zeros((2, 9, d), 'f') for k, d in [('pose', 6), ('plan', 495), ('wide_from_device_euler', 3), ('action', 2)]}
    targets['action'][:, :, 1] = np.nan  # A regression to the recorded acceleration would poison the loss.
    targets.update(smart_dt=np.full((2, 8), .2, 'f'), smart_mps=np.full((2, 9), 10., 'f'))
    loss, error = worker.batch_loss(teacher, model, inputs, targets, tune=False, check=True)
    assert torch.isfinite(loss) and torch.isfinite(error)
    gradients = torch.autograd.grad(loss, tuple(p for p in model.parameters() if p.requires_grad))
    assert all(torch.isfinite(g).all() for g in gradients)

    # Change one tensor in each graph by hand. The original streaming queues and every other tensor must survive.
    changed = set()
    with torch.no_grad():
        for layer in (model.vision, model.policies):
            k, param = next((k, t) for k, t in layer.params.items() if t.requires_grad and t.ndim >= 2)
            changed.add(layer.initializer_names[k])
            param.flatten()[0] = .5 if param.flatten()[0] != .5 else -.5
    dest = tmp_path / bm.SMALL_OUTPUT
    worker.save_policy(source, model, dest)
    orig, saved = (onnx.load(path, load_external_data=False) for path in (source, dest))
    assert orig.graph.node == saved.graph.node and orig.metadata_props == saved.metadata_props
    assert orig.graph.input == saved.graph.input and orig.graph.output == saved.graph.output
    assert {a.name for a, b in zip(orig.graph.initializer, saved.graph.initializer, strict=True) if a != b} == changed
    vision, policies = worker.split_model(dest)
    reloaded = SmallStudent(vision, policies, worker.gpu_reference(vision, policies)).cuda()
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reloaded.parameters(), strict=True))
