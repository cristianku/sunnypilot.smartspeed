"""Train the original comma Small Model graphs. Imported only by the Distill worker."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from supervised.big_model import OnnxModule
from torch import nn


class Vision(OnnxModule):
    """The Small Model's convolutional encoder, using Distill's ONNX interpreter."""

    @staticmethod
    def _run(op, x, a, dtype):
        if op == 'Conv':
            pads = a.get('pads', [0] * 4)
            if a.get('auto_pad', b'NOTSET') != b'NOTSET' or len(pads) != 4 or pads[:2] != pads[2:]:
                raise ValueError('Unsupported Small Model convolution padding.')
            return F.conv2d(*x, stride=a.get('strides', 1), padding=pads[:2],
                            dilation=a.get('dilations', 1), groups=a.get('group', 1))
        if op == 'Relu':
            return F.relu(x[0])
        return OnnxModule._run(op, x, a, dtype)


def trainable(module: OnnxModule) -> None:
    # Linear weights can have generated ONNX names. Select them by use, leaving
    # the masks, scale factors, normalization constants and padding untouched.
    matrices = {node.input[1] for node in module.nodes if node.op_type in ('MatMul', 'Gemm', 'Conv')}
    for key, param in module.params.items():
        name = module.initializer_names[key]
        param.requires_grad_(name in matrices or name.endswith(('.weight', '.bias', '.weight_bias', '.gamma')))


class SmallStudent(nn.Module):
    def __init__(self, vision, policies, reference):
        super().__init__()
        if (reference.history_len != 9 or reference.temporal_len != 33 or reference.feature_shape != (1, 512)
                or any(tuple(v.shape[1:]) != (12, 128, 256) for v in reference.vision_inputs.values())
                or reference.policy_output_names != ('outputs',) or 'action' not in reference.output_slices):
            raise ValueError('Unsupported Small Model camera history or action head.')
        self.vision = Vision(vision)
        self.policies = OnnxModule(policies)
        trainable(self.vision)
        trainable(self.policies)
        self.slices = {name: part for name, part in reference.output_slices.items()
                       if name not in ('hidden_state', 'pad')}
        self.reference = reference

    def forward(self, inputs):
        images = {name: inputs[name].flatten(0, 1) for name in ('img', 'big_img')}
        batch, steps = inputs['img'].shape[:2]
        features = self.vision(**images)['features'].reshape(batch, steps, 1, 512)
        flat = self.policies(features=features, desire_pulse=inputs['desire_pulse'],
                             traffic_convention=inputs['traffic_convention'][:, -1],
                             action_t=inputs['action_t'][:, -1])['outputs']
        return {name: flat[..., part] for name, part in self.slices.items()}

    def check_actions(self, inputs, action):
        """Compare to the selected ONNX before the first update, then release its GPU sessions."""
        from supervised.dataset import prefill_supercombo_batch
        from supervised.model_for_inference import InputQueues

        queues = InputQueues.from_model(self.reference, batch_size=len(inputs['img']))
        expected = prefill_supercombo_batch(self.reference, queues, inputs)['action']
        torch.testing.assert_close(action.detach(), torch.as_tensor(expected, device=action.device).float(),
                                   rtol=.02, atol=.02, msg='The student does not reproduce the Small Model ONNX actions.')
        self.reference = None


def driving_loss(prediction, targets, answer, weights):
    """Distill's driving terms without a reconstruction decoder or a shared visual embedding."""
    from supervised.train import TARGET_OUTPUTS

    losses = []
    for name in TARGET_OUTPUTS:
        target = targets[name].float()
        value = prediction[name][..., :target.shape[-1]].float()
        if value.shape != target.shape:
            raise ValueError(f'Incompatible Small Model target: {name}.')
        losses.append(weights.get(f'gt/{name}', 1.) * F.mse_loss(value, target))
    for name, value in prediction.items():
        if name not in answer or value.shape != answer[name].shape:
            raise ValueError(f'Incompatible driving teacher output: {name}.')
        losses.append(weights.get(f'distill/{name}', 1.) * F.mse_loss(value.float(), answer[name].float()))
    return sum(losses)
