import numpy as np
import pytest

from nnslr_tools.brain_targets import future_speed_targets, speed_class


def drive():
    kph = np.r_[np.full(5, 40), np.arange(40, 57), np.arange(56, 36, -1)]
    return {'speed': speed_class(kph), 'ns': np.arange(len(kph)) * 250_000_000,
            'speed_weight': np.ones(len(kph)), 'stand_weight': np.zeros(len(kph)),
            'partitions': np.full(len(kph), 'train', dtype='<U10'), 'cuts': set()}


def test_future_speed_uses_signed_kph_and_checks_each_horizon():
    data = drive()
    targets, mask = future_speed_targets(data, 'train', stand=False)
    assert list(targets[0]) == [3, 11]
    assert list(targets[8]) == [8, 11]
    assert list(targets[23]) == [-8, -16]
    assert list(mask[-12]) == [True, False]
    assert not mask[-8:].any()


@pytest.mark.parametrize('barrier', ['partition', 'cut', 'gap', 'exclude', 'unknown', 'clip', 'augment'])
def test_future_speed_does_not_cross_barriers(barrier):
    data = drive()
    if barrier == 'partition':
        data['partitions'][12] = 'validation'
    elif barrier == 'cut':
        data['cuts'].add(12)
    elif barrier == 'gap':
        data['ns'][12:] += 250_000_000
    elif barrier == 'exclude':
        data['speed_weight'][12] = 0
    elif barrier == 'unknown':
        data['speed'][12] = -1
    elif barrier == 'clip':
        data['future_speed_clip'] = np.r_[np.ones(12), np.full(len(data['ns']) - 12, 2)]
    else:
        data['future_speed_excluded'] = np.arange(len(data['ns'])) == 12
    _, mask = future_speed_targets(data, 'train', stand=False)
    assert list(mask[2]) == [True, False]
    assert not mask[4].any()
    assert mask[13].all()


def test_future_speed_only_uses_zero_when_standstill_is_taught():
    data = drive()
    data['speed'][0] = -1
    data['speed_weight'][0] = 0
    data['stand_weight'][0] = 1
    assert not future_speed_targets(data, 'train', stand=False)[1][0].any()
    targets, mask = future_speed_targets(data, 'train', stand=True)
    assert mask[0].all()
    assert list(targets[0]) == [43, 51]


def test_constant_target_has_zero_change_at_both_horizons():
    data = drive()
    data['speed'][:] = speed_class(50)
    targets, mask = future_speed_targets(data, 'train', stand=False)
    assert mask[0].all()
    assert not targets.any()
