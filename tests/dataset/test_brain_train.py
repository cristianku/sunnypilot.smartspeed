"""The training loop on a tiny drive, and the measure by hand. The measure needs only numpy: the rest is skipped without
torch (see test_brain_net.py for how to run it)."""
import json
import random
import re

import pytest

NS = 1_000_000_000
T = 8
# The groups of the tiny brains of these tests: those of a brain of 8 Nov 2026 with the driver's inputs (pedals, speed), which
# no brain learns since 10 Nov, and the metres to the sign ahead (sign_distance), which none learns since 12 Nov
# (brain_targets.LEFT_OUT); a brain of before keeps packing what it took.
GROUPS = ('signs', 'plate', 'plate_hours', 'hour', 'lead', 'country', 'pedals', 'speed', 'plate_wet', 'sign_distance')


def fake_drive(partitions, *, speed=None, works=None, marks=(), route='00000001--abcdef0123'):
    """A drive of brain_targets.drive_targets: his speed 100 km/h (speed: a class) everywhere, unless speed says another."""
    import numpy
    from nnslr_tools.brain_targets import INPUT_SIZES, pack_inputs, speed_class
    speed = speed_class(100) if speed is None else speed
    count = len(partitions)
    inputs = {name: numpy.zeros((count, size), dtype=numpy.float32) for name, size in INPUT_SIZES.items()}
    drive = {'route': route, 'frames': [{}] * count, 'ns': numpy.arange(count, dtype=numpy.int64) * NS, 'partitions': list(partitions),
             'cuts': set(),
             'speed': numpy.full(count, speed, dtype=numpy.int64), 'speed_weight': numpy.ones(count, dtype=numpy.float32),
             'works': numpy.zeros(count, dtype=numpy.float32) if works is None else numpy.array(works, dtype=numpy.float32),
             'works_weight': numpy.ones(count, dtype=numpy.float32), 'inputs': inputs, 'marks': list(marks),
             'own_kph': numpy.full(count, numpy.nan, dtype=numpy.float32)}
    drive['extra'] = pack_inputs(inputs, GROUPS)
    return drive


def said(kph, works=None):
    import numpy
    return {'kph': numpy.array(kph), 'works': None if works is None else numpy.array(works, dtype=numpy.float32)}


def test_the_measure_counts_only_the_frames_of_its_partition():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test', 'test', 'train', 'test'])
    found = measure([drive], [said([100, 110, 30, 100])], 'test')
    assert found['speed']['frames'] == 3
    assert found['speed']['right'] == pytest.approx(2 / 3)
    assert found['speed']['mean_error_kph'] == pytest.approx(10 / 3)


def test_a_speed_within_2_km_h_of_his_is_right():
    from nnslr_tools.brain_train import RIGHT_KPH, measure
    drive = fake_drive(['test'] * 5)
    found = measure([drive], [said([100, 102, 98, 103, 97])], 'test')['speed']
    assert RIGHT_KPH == 2
    assert found == {'frames': 5, 'right': pytest.approx(3 / 5), 'mean_error_kph': pytest.approx(10 / 5)}


def test_inside_a_block_the_network_is_measured_against_the_block_and_against_the_car():
    import numpy
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 6)
    drive['speed'][:4] = speed_class(80)
    drive['own_kph'][:] = 100, 100, 81, numpy.nan, 100, 100
    drive['blocked'] = numpy.array([True, True, True, True, False, False])
    found = measure([drive], [said([101, 80, 81, 80, 100, 100])], 'test')['in_blocks']
    assert found == {'frames': 4, 'right': pytest.approx(3 / 4), 'mean_error_kph': pytest.approx(22 / 4),
                     'copy_own_speed': pytest.approx(1 / 2)}


def test_with_no_block_apart_from_the_car_there_is_no_copy_to_count():
    import numpy
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 2)
    drive['own_kph'][:] = 101
    drive['blocked'] = numpy.ones(2, dtype=bool)
    assert measure([drive], [said([100, 100])], 'test')['in_blocks']['copy_own_speed'] is None
    assert measure([fake_drive(['test'] * 2)], [said([100, 100])], 'test')['in_blocks'] == {
        'frames': 0, 'right': None, 'mean_error_kph': None, 'copy_own_speed': None}


def test_the_frames_without_gas_are_measured_apart():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 3)
    drive['inputs']['pedals'][1, 0] = 1
    found = measure([drive], [said([100, 130, 100])], 'test')
    assert found['speed']['mean_error_kph'] == pytest.approx(10)
    assert found['no_gas'] == {'frames': 2, 'right': 1.0, 'mean_error_kph': 0.0}


def test_a_network_that_follows_the_car_shows_where_the_car_is_far_from_the_label():
    import numpy
    from nnslr_tools.brain_train import measure
    from nnslr_tools.brain_targets import speed_class
    drive = fake_drive(['test'] * 4, speed=speed_class(120))
    drive['own_kph'][:] = 90, 90, 115, numpy.nan
    found = measure([drive], [said([90, 120, 115, 120])], 'test')
    assert found['speed']['frames'] == 4
    assert found['far_from_own_speed'] == {'frames': 2, 'right': 0.5, 'mean_error_kph': 15.0, 'nearer_own_speed': 0.5}


def test_with_the_car_near_the_label_the_measure_is_empty():
    from nnslr_tools.brain_train import measure
    from nnslr_tools.brain_targets import speed_class
    drive = fake_drive(['test'] * 2, speed=speed_class(120))
    drive['own_kph'][:] = 118
    assert measure([drive], [said([120, 120])], 'test')['far_from_own_speed']['nearer_own_speed'] is None


def test_the_works_output_is_measured_on_its_own_answers():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 4, works=[1, 1, 0, 0])
    drive['works_weight'][3] = 0
    found = measure([drive], [said([100] * 4, [.9, .1, .9, .9])], 'test')['works']
    assert (found['true_positive'], found['false_positive'], found['false_negative']) == (1, 1, 1)
    assert found['precision'] == pytest.approx(.5) and found['recall'] == pytest.approx(.5)


def test_a_site_says_how_late_the_speed_came_back_and_how_much_was_said_too_early():
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 10, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS, 'route': 'r'}])
    drive['speed'][:6] = speed_class(100)
    drive['speed'][6:] = speed_class(120)
    found = measure([drive], [said([100, 100, 100, 120, 100, 100, 100, 100, 120, 120])], 'test')['sites']
    assert len(found) == 1
    assert found[0]['above_label'] == pytest.approx(.25)
    assert found[0]['end_delay_s'] == pytest.approx(2)


def test_the_speed_after_works_is_the_one_he_reaches_not_the_first_on_the_way_up():
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 20, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS}])
    drive['speed'][:6] = speed_class(60)
    drive['speed'][6:] = [speed_class(kph) for kph in (63, 70, 80, 90, 100, 110, 118, 119, 120, 120, 120, 120, 120, 120)]
    kph = [60] * 6 + [64, 70, 80, 90, 100, 110, 118, 119, 120, 120, 120, 120, 120, 120]
    found = measure([drive], [said(kph)], 'test')['sites'][0]
    assert found['end_delay_s'] == pytest.approx(6)
    assert measure([drive], [said([60] * 6 + [64] * 14)], 'test')['sites'][0]['end_delay_s'] is None


def test_a_site_whose_speed_after_is_his_inside_within_2_km_h_has_no_end():
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 10, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS}])
    drive['speed'][:6] = speed_class(80)
    drive['speed'][6:] = speed_class(82)
    assert measure([drive], [said([80] * 6 + [82] * 4)], 'test')['sites'][0]['end_delay_s'] is None


def test_a_site_where_the_restriction_goes_on_has_no_delay():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 10, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS}])
    assert measure([drive], [said([100] * 10)], 'test')['sites'][0]['end_delay_s'] is None


def test_a_site_counts_where_any_of_it_is_held_out():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 3 + ['buffer'] * 7, marks=[{'start_ns': 2 * NS, 'end_ns': 8 * NS}])
    assert len(measure([drive], [said([100] * 10)], 'test')['sites']) == 1


def test_a_label_far_after_the_end_of_works_is_no_end_of_works():
    import numpy
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import END_WINDOW_S, measure
    count = END_WINDOW_S + 20
    drive = fake_drive(['test'] * count, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS}])
    drive['speed'][:] = speed_class(100)
    drive['speed'][END_WINDOW_S + 10:] = speed_class(120)
    drive['speed_weight'][6:END_WINDOW_S + 10] = 0
    found = measure([drive], [{'kph': numpy.full(count, 120), 'works': None}], 'test')
    assert found['sites'][0]['end_delay_s'] is None


def test_the_measure_says_which_speeds_the_network_said():
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test', 'test', 'test', 'train'], speed=speed_class(100))
    assert measure([drive], [said([100, 120, 100, 80])], 'test')['speeds_said'] == [100, 120]


def test_the_log_says_how_many_speeds_and_from_where_to_where():
    from nnslr_tools.brain_train import _spoken
    assert _spoken([52, 60, 61, 118]) == '4 speeds, 52-118 km/h'
    assert _spoken([100]) == '1 speed, 100-100 km/h'
    assert _spoken([]) == 'nothing'


def test_the_network_has_to_beat_the_sign_on_the_frames_with_a_number_in_force():
    from nnslr_tools.brain_targets import BRAIN_INPUTS, speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 4 + ['train'], speed=speed_class(100))
    signs = drive['inputs']['signs']
    signs[:3, 0], signs[:3, 1] = 80 / BRAIN_INPUTS.SIGN_KPH_SCALE, 1
    signs[0, 0] = 100 / BRAIN_INPUTS.SIGN_KPH_SCALE
    signs[2, 6] = 1
    signs[4, 0], signs[4, 1] = 100 / BRAIN_INPUTS.SIGN_KPH_SCALE, 1
    found = measure([drive], [said([100, 120, 90, 90, 90])], 'test')['follow_the_sign']
    assert found['sign'] == {'frames': 2, 'right': 0.5, 'mean_error_kph': 10.0}
    assert found['network'] == {'frames': 2, 'right': 0.5, 'mean_error_kph': 10.0}


def test_the_network_has_to_beat_one_speed_said_everywhere():
    from nnslr_tools.brain_targets import speed_class
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 4, speed=speed_class(120))
    drive['speed'][0] = speed_class(100)
    found = measure([drive], [said([120] * 4)], 'test')
    assert found['one_speed'] == {'kph': 120, 'mean_error_kph': pytest.approx(5)}
    assert measure([], [], 'test')['one_speed'] == {'kph': None, 'mean_error_kph': None}


def test_with_only_marks_a_constant_yes_has_no_precision_to_show():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 3, works=[1, 1, 1])
    found = measure([drive], [said([100] * 3, [.9, .9, .9])], 'test')['works']
    assert found['precision'] is None and found['recall'] == 1.0
    drive = fake_drive(['test'] * 3)
    found = measure([drive], [said([100] * 3, [.1, .1, .1])], 'test')['works']
    assert found['recall'] is None and found['precision'] == 0


def test_marks_alone_leave_the_loss_of_train_and_stay_in_the_measure():
    from nnslr_tools.brain_train import _works_needs_both
    said_to = []
    drive = fake_drive(['train', 'train', 'test'], works=[1, 1, 1])
    _works_needs_both([drive], said_to.append)
    assert list(drive['works_weight']) == [0, 0, 1] and 'checked to here' in said_to[0]


def test_marks_with_a_stretch_checked_stay_in_the_loss():
    from nnslr_tools.brain_train import _works_needs_both
    said_to = []
    drive = fake_drive(['train', 'train', 'test'], works=[1, 0, 1])
    _works_needs_both([drive], said_to.append)
    assert list(drive['works_weight']) == [1, 1, 1] and not said_to


def roads(drive, road, weight=None):
    """The drive with two kinds of road, narrow and gravel: road their answers per frame, weight 1 everywhere unless said."""
    import numpy
    drive['road_kinds'] = ['narrow', 'gravel']
    drive['road'] = numpy.array(road, dtype=numpy.float32)
    drive['road_weight'] = numpy.ones_like(drive['road']) if weight is None else numpy.array(weight, dtype=numpy.float32)
    return drive


def test_a_kind_of_road_with_one_side_alone_leaves_the_loss_of_train_and_the_other_stays():
    from nnslr_tools.brain_train import _road_needs_both
    said_to = []
    drive = roads(fake_drive(['train', 'train', 'test']), [[1, 1], [0, 1], [1, 1]])
    _road_needs_both([drive, fake_drive(['train'])], said_to.append)
    assert drive['road_weight'].tolist() == [[1, 0], [1, 0], [1, 1]]
    assert 'Road "narrow" in train: 1 frames inside and 1 outside.' in said_to
    assert any('"gravel"' in line and 'checked to here' in line for line in said_to)


def test_each_kind_of_road_is_measured_on_its_own_answers_and_the_speed_inside_its_marks():
    import numpy
    from nnslr_tools.brain_train import measure
    drive = roads(fake_drive(['test'] * 4), [[1, 0], [1, 0], [0, 0], [0, 1]], [[1, 1], [1, 1], [1, 1], [0, 1]])
    answer = said([100, 90, 100, 100])
    answer['road'] = numpy.array([[.9, .9], [.1, .1], [.9, .1], [.9, .9]], dtype=numpy.float32)
    found = measure([drive], [answer], 'test')
    narrow, gravel = found['road']['narrow'], found['road']['gravel']
    assert (narrow['true_positive'], narrow['false_positive'], narrow['false_negative']) == (1, 1, 1)
    assert (gravel['true_positive'], gravel['false_positive'], gravel['false_negative']) == (1, 1, 0)
    assert found['in_road']['narrow']['frames'] == 2 and found['in_road']['gravel']['frames'] == 1
    # A network without the road head: the speed inside each kind is still measured, no precision.
    found = measure([drive], [said([100] * 4)], 'test')
    assert found['road']['narrow']['precision'] is None and found['in_road']['narrow']['frames'] == 2


def typed(drive, types, by_person=None):
    """The drive with a road type per frame (a ROAD_TYPES name, None: none), as drive_targets(types=True) leaves it."""
    import numpy
    from nnslr_tools.brain_targets import NO_TYPE
    from nnslr_tools.road_types import ROAD_TYPES
    drive['road_type'] = numpy.array([-1 if kind is None else ROAD_TYPES.index(kind) for kind in types], dtype=numpy.int64)
    drive['type_weight'] = (drive['road_type'] >= 0).astype(numpy.float32)
    drive['typed_by_person'] = numpy.zeros(len(types), dtype=bool) if by_person is None else numpy.array(by_person)
    drive['speed_out'] = numpy.where(drive['road_type'] >= 0, 0, NO_TYPE)
    drive['speed_weight'] = (drive['speed_out'] == 0).astype(numpy.float32)
    drive['types'] = True
    return drive


def test_the_road_type_is_measured_on_the_frames_with_one_and_the_speed_on_each_type():
    import numpy
    from nnslr_tools.brain_train import measure
    from nnslr_tools.road_types import ROAD_TYPES
    drive = typed(fake_drive(['test'] * 4 + ['train']), ['town', 'town', 'motorway', None, 'town'])
    answer = said([100, 90, 100, 100, 100])
    answer['types'] = numpy.eye(len(ROAD_TYPES), dtype=numpy.float32)[[ROAD_TYPES.index(kind) for kind in
                                                                         ('town', 'rural', 'motorway', 'town', 'town')]]
    found = measure([drive], [answer], 'test')
    assert found['types']['frames'] == 3 and found['types']['right'] == pytest.approx(2 / 3)
    assert found['types']['per_type']['town'] == {'frames': 2, 'right': .5}
    assert found['types']['per_type']['motorway'] == {'frames': 1, 'right': 1.0}
    assert set(found['in_type']) == {'town', 'motorway'} and found['in_type']['town']['frames'] == 2
    # A network without the type head: no measure of the type, the speed on each type still.
    found = measure([drive], [said([100] * 5)], 'test')
    assert found['types'] is None and found['in_type']['motorway']['frames'] == 1


def test_the_log_says_the_seconds_with_a_road_type_and_the_drives_with_none():
    from nnslr_tools.brain_train import _types_in_train
    lines = []
    one = typed(fake_drive(['train'] * 4 + ['test']), ['town', None, 'rural', 'rural', 'town'])
    bare = typed(fake_drive(['train'] * 2, route='00000002--abcdef0123'), [None, None])
    _types_in_train([one, bare, fake_drive(['train'])], lines.append)
    assert lines[0] == 'Road types in train: 3 seconds with one; 3 seconds with a speed and no road type, left out.'
    assert '00000002--abcdef0123' in lines[1] and 'Read the map in Data › Prepare' in lines[1]
    lines.clear()
    _types_in_train([fake_drive(['train'])], lines.append)
    assert lines == []


CROSSED = ['narrow', 'person_crossing', 'vehicle_crossing']


def crossed(drive, road, weight=None):
    """The drive with a kind of road and the two crossings (speed_review.EVENT_KINDS), CROSSED: road their answers per
    frame, weight 1 everywhere unless said."""
    import numpy
    drive['road_kinds'] = list(CROSSED)
    drive['road'] = numpy.array(road, dtype=numpy.float32)
    drive['road_weight'] = numpy.ones_like(drive['road']) if weight is None else numpy.array(weight, dtype=numpy.float32)
    return drive


def test_a_crossing_is_lifted_by_how_rare_it_is_in_train_and_every_other_kind_weighs_one():
    from nnslr_tools.brain_net import ROAD_EVENT_POS_WEIGHT_MAX
    from nnslr_tools.brain_train import road_pos_weight
    from nnslr_tools.speed_review import EVENT_KINDS
    assert set(EVENT_KINDS) == set(CROSSED[1:])
    # 20 frames of train: a person crossing on 2 of them, the narrow road on 2 too, a vehicle on none; 2 frames of test
    # with a person on both, and 2 of train with no answer for the person (weight 0): neither counts.
    road = [[0, 0, 0]] * 22
    road[0], road[1], road[20], road[21] = [1, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]
    weight = [[1, 1, 1]] * 22
    weight[2], weight[3] = [1, 0, 1], [1, 0, 1]
    drive = crossed(fake_drive(['train'] * 20 + ['test'] * 2), road, weight)
    lift = road_pos_weight([drive, fake_drive(['train'])], CROSSED)
    assert list(lift) == CROSSED
    # The person: 16 frames of no over 2 of yes. The narrow road as rare, but a stretch of road: 1, as before #112.
    assert lift == {'narrow': 1.0, 'person_crossing': 8.0, 'vehicle_crossing': 1.0}
    assert all(type(value) is float for value in lift.values())
    # A crossing on 1 frame of 400: lifted no more than ROAD_EVENT_POS_WEIGHT_MAX.
    lonely = crossed(fake_drive(['train'] * 401), [[0, 1, 0]] + [[0, 0, 0]] * 400)
    assert road_pos_weight([lonely], CROSSED)['person_crossing'] == ROAD_EVENT_POS_WEIGHT_MAX == 100.0
    # A crossing on every frame it answers is not lowered under 1, and nothing of a road at all lifts nothing.
    always = crossed(fake_drive(['train'] * 4), [[0, 1, 0]] * 4)
    assert road_pos_weight([always], CROSSED)['person_crossing'] == 1.0
    assert road_pos_weight([fake_drive(['train'])], CROSSED) == dict.fromkeys(CROSSED, 1.0)
    assert road_pos_weight([drive], []) == {}


def roaded(drive, cells):
    """The drive with whose road its speed signs are of, as drive_targets gives it: cells, {(frame, column): of another
    road}, the columns of sign_boxes a reviewed box answers."""
    import numpy
    shape = (len(drive['partitions']), 8)
    drive['applicability'], drive['applicability_weight'] = (numpy.zeros(shape, dtype=numpy.float32) for _ in range(2))
    for (frame, column), another in cells.items():
        drive['applicability'][frame, column], drive['applicability_weight'][frame, column] = another, 1
    return drive


def test_the_head_is_measured_only_against_the_reviewed_signs():
    """#89, #90: of the signs a reviewed box gives to another road, how many the head finds (recall), and of those it
    calls so, how many are (precision); every frame with a reviewed sign, not one a second. No network beside it."""
    import numpy
    from nnslr_tools.brain_train import measure
    # Test: frame 0 a sign of another road in column 0 and one of ours in column 6; frame 1 one of another road in
    # column 2; frame 2 one of ours in column 5. Frame 3 is of train.
    drive = roaded(fake_drive(['test'] * 3 + ['train']), {(0, 0): True, (0, 6): False, (1, 2): True, (2, 5): False, (3, 0): True})
    drive['measured'] = numpy.array([True, False, False, True])  # a measure a second for the speed: not for these
    answer = said([100] * 4)
    answer['applicability'] = numpy.zeros((4, 8), dtype=numpy.float32)
    answer['applicability'][0, 0] = answer['applicability'][1, 2] = .9  # finds both, calls none wrongly
    answer['applicability'][1, 7] = .9  # a column nobody reviewed: not counted
    found = measure([drive], [answer], 'test')['applicability']
    assert (found['ours'], found['another']) == (2, 2)
    assert found['head']['recall'] == 1.0 and found['head']['precision'] == 1.0 and found['head']['false_positive'] == 0
    assert set(found) == {'ours', 'another', 'head'}
    # One of the two missed, one of ours called another's
    missed = said([100] * 4)
    missed['applicability'] = numpy.zeros((4, 8), dtype=numpy.float32)
    missed['applicability'][0, 0] = missed['applicability'][2, 5] = .9
    worse = measure([drive], [missed], 'test')['applicability']['head']
    assert worse['recall'] == 0.5 and worse['precision'] == 0.5 and worse['false_negative'] == 1
    assert measure([drive], [answer], 'train')['applicability']['another'] == 1
    # A network without the head: the reviewed signs are counted, nothing measured
    plain = measure([drive], [said([100] * 4)], 'test')['applicability']
    assert plain == {'ours': 2, 'another': 2, 'head': None}
    # No sign of another road in the partition: no recall to show; a drive without those answers: no measure
    ours = roaded(fake_drive(['test'] * 2), {(0, 3): False})
    told = said([100] * 2)
    told['applicability'] = numpy.zeros((2, 8), dtype=numpy.float32)
    found = measure([ours], [told], 'test')['applicability']
    assert found['head']['recall'] is None and found['head']['precision'] == 0.0 and found['another'] == 0
    assert measure([fake_drive(['test'] * 2)], [said([100] * 2)], 'test')['applicability'] is None


def test_a_sign_of_another_road_is_lifted_by_how_rare_it_is_and_one_side_alone_teaches_nothing():
    from nnslr_tools.brain_train import _applicability_needs_both, applicability_pos_weight
    cells = {(frame, 6): False for frame in range(6)} | {(0, 0): True, (1, 0): True, (7, 3): True}
    drive = roaded(fake_drive(['train'] * 7 + ['test']), cells)
    assert applicability_pos_weight([drive, fake_drive(['train'])]) == 3.0  # 6 of ours, 2 of another in train
    rare = roaded(fake_drive(['train'] * 40), {(frame, 6): False for frame in range(39)} | {(39, 0): True})
    assert applicability_pos_weight([rare]) == 10.0
    lines = []
    _applicability_needs_both([drive], lines.append)
    assert not lines and drive['applicability_weight'][:7].sum() == 8
    # Only signs of our road in train: the task leaves its loss, the test's answers stay for the measure
    alone = roaded(fake_drive(['train'] * 3 + ['test']), {(0, 6): False, (1, 6): False, (3, 0): True})
    assert applicability_pos_weight([alone]) is None
    _applicability_needs_both([alone], lines.append)
    assert '2 of our road and 0 of another' in lines[0] and not alone['applicability_weight'][:3].any()
    assert alone['applicability_weight'][3, 0] == 1
    _applicability_needs_both([fake_drive(['train'])], lines.append)
    assert lines[1].startswith('No reviewed speed sign in train')


def test_the_epoch_line_says_the_signs_of_another_road_the_head_finds():
    from nnslr_tools.brain_train import _applicability_words
    told = {'ours': 5, 'another': 4, 'network': {}, 'head': {'precision': .6, 'recall': .75}}
    assert _applicability_words(told) == ' val_another_road_recall 0.7500 val_another_road_precision 0.6000 (4 signs)'
    assert _applicability_words({**told, 'another': 1, 'head': {'precision': None, 'recall': 1.0}}).endswith('precision - (1 sign)')
    assert _applicability_words(None) == '' and _applicability_words({**told, 'head': None}) == ''
    assert _applicability_words({**told, 'head': {'precision': .5, 'recall': None}}) == ''


def test_a_site_of_another_partition_is_not_here():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['train'] * 10, marks=[{'start_ns': 2 * NS, 'end_ns': 6 * NS}])
    assert measure([drive], [said([100] * 10)], 'test')['sites'] == []


def test_no_limit_ahead_is_measured_or_weighed():
    # The speed to hold is the brain's only word (12 Nov 2026): an answer with a next limit (a brain of 7 to 11 Nov,
    # as predict still gives it for the export's check) is measured on its speed alone.
    import numpy
    from nnslr_tools import brain_train
    drive = fake_drive(['test'] * 6)
    answer = {**said([100] * 6), 'next': numpy.zeros(6, dtype=numpy.int64), 'metres': numpy.zeros(6), 'none': 200}
    found = brain_train.measure([drive], [answer], 'test')
    assert 'ahead' not in found and found['speed']['frames'] == 6
    for gone in ('next_balance', '_balanced', '_ahead_measure', '_number_given'):
        assert not hasattr(brain_train, gone)


def test_no_frames_is_no_measure():
    from nnslr_tools.brain_train import measure
    assert measure([], [], 'test')['speed'] == {'frames': 0, 'right': None, 'mean_error_kph': None}


def torch_or_skip():
    pytest.importorskip('torchvision')
    return pytest.importorskip('torch')


def tiny(torch, works=True, groups=GROUPS, **options):
    from nnslr_tools.brain_net import build_brain_net
    torch.manual_seed(0)
    model = build_brain_net(groups, pretrained=False, works=works, **options)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.running_var.mul_(0.2)  # or an encoder that learned nothing makes every picture the same: 1e-8 apart
    return model


def pictures(drive, seed=0):
    import numpy
    return numpy.random.default_rng(seed).integers(0, 255, (len(drive['partitions']), 144, 256, 3), dtype=numpy.uint8)


def one_epoch(torch, model, drive, array, augment=False):
    from nnslr_tools.brain_train import train_epoch
    from nnslr_tools.road_type_net import FrameStore
    store = FrameStore({drive['route']: array}, torch.device('cpu'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    return train_epoch(model, optimizer, [drive], store, chunk=4, rng=random.Random(0), device=torch.device('cpu'), augment=augment)


def test_a_drive_of_labels_moves_the_shared_weights():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T, works=[0, 0, 0, 1, 1, 1, 0, 0])
    model = tiny(torch)
    before = {name: value.clone() for name, value in model.named_parameters()}
    assert one_epoch(torch, model, drive, pictures(drive)) > 0
    assert all(not torch.equal(before[name], value) for name, value in model.named_parameters()
               if name.startswith(('gru', 'project', 'speed_head', 'works_head')))


def test_a_held_out_picture_is_never_run_in_training():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * 3 + ['test'] * 3 + ['train'] * 5)
    model = tiny(torch)
    seen = []
    model.backbone.register_forward_pre_hook(lambda _layer, args: seen.append(args[0].shape[0]))
    one_epoch(torch, model, drive, pictures(drive))
    assert sum(seen) == 8


@pytest.mark.parametrize('partitions', [['train'] * 6 + ['test'] * 4 + ['train'] * 6,
                                        ['train'] * 6 + ['test'] * 3 + ['buffer'] + ['train'] * 6])
def test_a_held_out_picture_moves_no_weight_also_through_the_memory(partitions):
    torch = torch_or_skip()
    drive = fake_drive(partitions)
    array, other = pictures(drive), pictures(drive)
    held = [name == 'test' for name in partitions]
    other[held] = 255 - other[held]
    trained = []
    for pictures_of_run in (array, other):
        model = tiny(torch)
        one_epoch(torch, model, drive, pictures_of_run)
        trained.append(model.state_dict())
    assert all(torch.equal(value, trained[1][name]) for name, value in trained[0].items())


def test_the_memory_goes_through_a_train_stretch_from_piece_to_piece():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T)
    drive['speed_weight'][:T - 1] = 0  # the piece of the last frame starts after the fourth, whatever the offset
    drive['works_weight'][:] = 0
    array, other = pictures(drive), pictures(drive, 1)
    other[4:] = array[4:]
    trained = []
    for pictures_of_run in (array, other):
        model = tiny(torch)
        one_epoch(torch, model, drive, pictures_of_run)
        trained.append(model.state_dict())
    assert not all(torch.equal(value, trained[1][name]) for name, value in trained[0].items())


def test_a_cut_stops_the_memory_in_training():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T)
    drive['speed_weight'][:4] = 0
    drive['works_weight'][:] = 0
    drive['cuts'] = {4}
    array, other = pictures(drive), pictures(drive, 1)
    other[4:] = array[4:]
    trained = []
    for pictures_of_run in (array, other):
        model = tiny(torch)
        one_epoch(torch, model, drive, pictures_of_run)
        trained.append(model.state_dict())
    assert all(torch.equal(value, trained[1][name]) for name, value in trained[0].items())


def test_without_the_works_task_a_works_answer_is_no_step():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T, works=[1] * T)
    drive['speed_weight'][:] = 0
    model = tiny(torch, works=False)
    before = [value.clone() for value in model.parameters()]
    assert one_epoch(torch, model, drive, pictures(drive)) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_a_kind_of_road_alone_is_a_step_of_its_head_and_the_prediction_says_each_kind():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    drive = roads(fake_drive(['train'] * T), [[1, 0]] * 4 + [[0, 0]] * 4)
    drive['speed_weight'][:], drive['works_weight'][:] = 0, 0
    model = tiny(torch, road_kinds=2)
    before = {name: value.clone() for name, value in model.named_parameters()}
    array = pictures(drive)
    assert one_epoch(torch, model, drive, array) > 0
    assert not torch.equal(before['road_head.weight'], model.road_head.weight)
    said = predict(model, drive, FrameStore({drive['route']: array}, torch.device('cpu')), chunk=3, device=torch.device('cpu'))
    assert said['road'].shape == (T, 2) and ((said['road'] >= 0) & (said['road'] <= 1)).all()
    # A network without the head: no road said.
    assert predict(tiny(torch), drive, FrameStore({drive['route']: array}, torch.device('cpu')), chunk=3,
                   device=torch.device('cpu'))['road'] is None


def test_a_road_type_alone_is_a_step_of_its_head_and_the_prediction_says_the_chance_of_each():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    from nnslr_tools.road_types import ROAD_TYPES
    drive = typed(fake_drive(['train'] * T), ['town'] * 4 + ['motorway'] * 3 + [None])
    drive['speed_weight'][:], drive['works_weight'][:] = 0, 0
    model = tiny(torch, road_types=len(ROAD_TYPES))
    before = {name: value.clone() for name, value in model.named_parameters()}
    array = pictures(drive)
    assert one_epoch(torch, model, drive, array) > 0
    assert not torch.equal(before['type_head.weight'], model.type_head.weight)
    said = predict(model, drive, FrameStore({drive['route']: array}, torch.device('cpu')), chunk=3, device=torch.device('cpu'))
    assert said['types'].shape == (T, len(ROAD_TYPES)) and numpy_sum_is_one(said['types'])
    assert predict(tiny(torch), drive, FrameStore({drive['route']: array}, torch.device('cpu')), chunk=3,
                   device=torch.device('cpu'))['types'] is None


def test_a_crossing_lifted_weighs_more_in_its_steps_and_a_lift_of_one_on_every_kind_is_no_lift_to_the_last_bit():
    """train_epoch hands road_pos_weight to brain_loss (test_brain_net: every other kind's error stays as it was, to the
    last bit). The steps clip the whole gradient (CLIP), so a lifted crossing moves the other rows too: only a lift of 1
    everywhere leaves every weight as without one."""
    torch = torch_or_skip()
    from nnslr_tools.brain_train import train_epoch
    from nnslr_tools.road_type_net import FrameStore
    drive = crossed(fake_drive(['train'] * T), [[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0]] + [[0, 0, 1]] * 4)
    array = pictures(drive)

    def stepped(lift):
        model = tiny(torch, road_kinds=len(CROSSED))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        loss = train_epoch(model, optimizer, [drive], FrameStore({drive['route']: array}, torch.device('cpu')), chunk=4,
                           rng=random.Random(0), device=torch.device('cpu'), augment=False,
                           road_pos_weight=None if lift is None else torch.tensor(lift, dtype=torch.float32))
        return loss, model.state_dict()

    plain, ones, lifted = stepped(None), stepped([1.0, 1.0, 1.0]), stepped([1.0, 40.0, 1.0])
    assert plain[0] > 0 and plain[0] == ones[0]
    assert all(torch.equal(value, ones[1][name]) for name, value in plain[1].items())
    assert lifted[0] > plain[0]
    assert not torch.equal(lifted[1]['road_head.weight'][1], plain[1]['road_head.weight'][1])


BOXED = (*GROUPS, 'sign_boxes')


def test_a_reviewed_sign_alone_is_a_step_of_its_head_and_the_prediction_says_each_column():
    torch = torch_or_skip()
    from nnslr_tools.brain_targets import pack_inputs
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    drive = roaded(fake_drive(['train'] * T), {(1, 6): False, (2, 0): True})
    drive['extra'] = pack_inputs(drive['inputs'], BOXED)
    drive['speed_weight'][:], drive['works_weight'][:] = 0, 0
    model = tiny(torch, groups=BOXED, applicability=True)
    before = {name: value.clone() for name, value in model.named_parameters()}
    array = pictures(drive)
    assert one_epoch(torch, model, drive, array) > 0
    assert not torch.equal(before['applicability_head.weight'], model.applicability_head.weight)
    store = FrameStore({drive['route']: array}, torch.device('cpu'))
    said = predict(model, drive, store, chunk=3, device=torch.device('cpu'))
    assert said['applicability'].shape == (T, 8) and ((said['applicability'] >= 0) & (said['applicability'] <= 1)).all()
    assert predict(tiny(torch, groups=BOXED), drive, store, chunk=3, device=torch.device('cpu'))['applicability'] is None
    # No reviewed sign: no answer, no step, nothing moves.
    drive['applicability_weight'][:] = 0
    model = tiny(torch, groups=BOXED, applicability=True)
    before = [value.clone() for value in model.parameters()]
    assert one_epoch(torch, model, drive, array) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def numpy_sum_is_one(chances):
    return bool((abs(chances.sum(axis=-1) - 1) < 1e-4).all())


def test_one_drive_has_one_look_in_all_its_pieces():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import _same_augment
    images = torch.rand(1, 2, 3, 144, 256)
    device = torch.device('cpu')
    assert torch.equal(_same_augment(torch, images, 7, device), _same_augment(torch, images, 7, device))
    assert not torch.equal(_same_augment(torch, images, 7, device), _same_augment(torch, images, 8, device))


def test_a_look_of_a_drive_leaves_the_random_numbers_of_the_training_alone():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import _same_augment
    torch.manual_seed(0)
    expected = torch.rand(1)
    torch.manual_seed(0)
    _same_augment(torch, torch.rand(1, 1, 3, 144, 256) * 0, 7, torch.device('cpu'))
    torch.manual_seed(0)
    state = torch.get_rng_state()
    _same_augment(torch, torch.zeros(1, 1, 3, 144, 256), 7, torch.device('cpu'))
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(torch.rand(1), expected)


def test_an_augmented_epoch_runs():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T, works=[0, 0, 0, 1, 1, 1, 0, 0])
    assert one_epoch(torch, tiny(torch), drive, pictures(drive), augment=True) > 0


def test_a_piece_with_no_answer_is_no_step():
    torch = torch_or_skip()
    drive = fake_drive(['train'] * T)
    drive['speed_weight'][:] = 0
    drive['works_weight'][:] = 0
    model = tiny(torch)
    before = [value.clone() for value in model.parameters()]
    assert one_epoch(torch, model, drive, pictures(drive)) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def predicted(torch, drive, array, **options):
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    store = FrameStore({drive['route']: array}, torch.device('cpu'))
    return predict(tiny(torch), drive, store, chunk=3, device=torch.device('cpu'), **options)['works']


def after_something_else_at_the_start(torch, drive, **options):
    """What is said from the fourth frame on, with and without other inputs in the first three."""
    array = pictures(drive)
    plain = predicted(torch, drive, array, **options)[3:]
    drive['extra'] = drive['extra'].copy()
    drive['extra'][:3] = 1
    return plain, predicted(torch, drive, array, **options)[3:]


def test_on_a_drive_the_memory_goes_from_piece_to_piece():
    torch = torch_or_skip()
    plain, other = after_something_else_at_the_start(torch, fake_drive(['test'] * T))
    assert not (plain == other).all()


def test_a_cut_stops_the_memory_on_a_drive_too():
    torch = torch_or_skip()
    drive = fake_drive(['test'] * T)
    drive['cuts'] = {3}
    plain, other = after_something_else_at_the_start(torch, drive)
    assert (plain == other).all()


def test_cold_starts_the_memory_again_where_a_stretch_out_of_train_begins():
    torch = torch_or_skip()
    partitions = ['train'] * 3 + ['buffer'] * 2 + ['test'] * 3
    plain, other = after_something_else_at_the_start(torch, fake_drive(partitions))
    assert not (plain == other).all()
    plain, other = after_something_else_at_the_start(torch, fake_drive(partitions), cold=True)
    assert (plain == other).all()


BUILT = []  # what the last run_training asked of build_brain_net


ASKED = []  # the options the last training asked its drives with (brain_targets.dataset)


def run_training(torch, tmp_path, monkeypatch, scores, change=lambda _drive: None, map_limit=False, **training):
    """Every epoch's validation scores what scores says: nothing may follow from it. training: more options of
    train_brain."""
    from nnslr_tools import brain_train
    from nnslr_tools.brain_net import stand_table
    drive = fake_drive(['train'] * 4 + ['validation'] * 2 + ['test'] * 2)
    change(drive)
    drive['reader'], drive['reader_current'], drive['signs_read'] = {'vision': 'abc'}, True, True
    def dataset(*_args, **options):
        ASKED[:] = [options]
        return [drive]

    monkeypatch.setattr(brain_train, 'dataset', dataset)
    monkeypatch.setattr(brain_train, 'read_split', lambda _root: {'sha256': 'split'})
    monkeypatch.setattr(brain_train, '_pictures', lambda *_args, **_options: {drive['route']: pictures(drive)})
    # The network of the number path the training asks for (the bell unless number_path says the class, #104).
    model = tiny(torch, groups=brain_train.learned_inputs(map_limit), number_path=training.get('number_path', 'bell'),
                 **({'kph': stand_table()} if training.get('stand') else {}))

    def build(*_args, **options):
        BUILT[:] = [options]
        return model

    monkeypatch.setattr(brain_train, 'build_brain_net', build)
    real, left = brain_train.measure, list(scores)

    def scripted(drives, answers, partition, *more, **options):
        found = real(drives, answers, partition, *more, **options)
        if partition == 'validation' and left:
            found['speed']['mean_error_kph'] = left.pop(0)
        return found

    monkeypatch.setattr(brain_train, 'measure', scripted)
    result = brain_train.train_brain(tmp_path, tmp_path / 'run', None, epochs=len(scores), chunk=4, device='cpu',
                                     **{'log': lambda _text: None, 'map_limit': map_limit, **training})
    return result, torch.load(tmp_path / 'run' / 'brain-last.pt', weights_only=False), model


def test_a_brain_with_the_map_is_also_measured_without_it_and_another_brain_is_not(tmp_path, monkeypatch):
    """validation_no_map and test_no_map: the same frames with no map at all, as past a border with no map downloaded."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train

    def mapped(drive):
        from nnslr_tools.brain_targets import BRAIN_INPUTS, pack_inputs
        drive['inputs']['map_limit'][:] = BRAIN_INPUTS.map_limit_row(50)
        drive['extra'] = pack_inputs(drive['inputs'], brain_train.learned_inputs(True))

    result, _saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], change=mapped, map_limit=True)
    assert result['map_limit'] is True and result['groups'][-1] == 'map_limit'
    for part, real in (('validation_no_map', 'validation'), ('test_no_map', 'test')):
        assert result[part]['speed']['frames'] == result[real]['speed']['frames'] > 0
    result, _saved, _model = run_training(torch, tmp_path / 'plain', monkeypatch, [1.0])
    assert 'validation_no_map' not in result and 'test_no_map' not in result


def test_keep_last_keeps_the_last_epoch_and_the_checkpoint_says_what_it_came_from(tmp_path, monkeypatch):
    torch = torch_or_skip()
    result, saved, model = run_training(torch, tmp_path, monkeypatch, [1.0, 9.0, 9.0, 9.0, 9.0], keep='last')
    assert saved['epoch'] == 4 and len(result['history']) == 5
    assert all(torch.equal(value, saved['weights'][name]) for name, value in model.state_dict().items())
    assert saved['split'] == 'split' and saved['reader'] == {'vision': 'abc'}
    assert saved['features'] == 128 and saved['hidden'] == 128
    assert {'validation_cold', 'test_cold'} <= set(result)
    assert saved['weights']['class_kph'].tolist() == [float(kph) for kph in range(1, 201)]
    assert result['right_kph'] == 2 and 'in_blocks' in result['test']


def test_a_training_teaches_and_keeps_no_limit_ahead(tmp_path, monkeypatch):
    torch = torch_or_skip()
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0])
    # The network is asked without the heads of the next limit and its metres, and nothing of them is kept or measured.
    assert not BUILT[0].get('ahead')
    assert 'ahead' not in saved and 'ahead' not in result and 'next_balance' not in result
    assert not [name for name in saved['weights'] if name.startswith(('next_head.', 'trust_next.', 'metres_head.',
                                                                      'metres_gate.'))]
    assert all('ahead' not in result[part] for part in ('train', 'validation', 'test', 'validation_cold', 'test_cold'))
    # And the step exported for the car says the speed alone.
    from nnslr_tools.brain_export import load_brain, output_names
    assert output_names(load_brain(tmp_path / 'run' / 'brain-last.pt')[0]) == ['speed', 'hidden_out']


def test_a_training_takes_the_bell_path_unless_asked_for_the_class_and_says_what_its_trust_holds(tmp_path, monkeypatch):
    """#104: the number path is a choice of the training, the bell unless the class is asked. The checkpoint keeps the
    word, for whoever builds the network from it, and result.json keeps it with what the trust layer holds at the start
    and at the epoch kept; the last line of the log says it beside moved of test_swapped."""
    torch = torch_or_skip()
    from nnslr_tools.brain_export import load_brain
    from nnslr_tools.brain_train import NUMBER_PATH, trust_size
    assert NUMBER_PATH == 'bell'
    lines = []
    result, saved, model = run_training(torch, tmp_path, monkeypatch, [1.0, 1.0], log=lines.append)
    assert BUILT[0]['number_path'] == 'bell' and saved['number_path'] == 'bell' and result['number_path'] == 'bell'
    assert load_brain(tmp_path / 'run' / 'brain-last.pt')[0].number_path == 'bell'
    # The bell's trust starts at zero: whatever it holds at the end, it learnt.
    assert result['trust']['start'] == {'trust': {'weights_l2': 0.0, 'weights_l1': 0.0, 'bias': 0.0}}
    assert result['trust']['kept'] == trust_size(model)
    assert set(result['trust']['kept']['trust']) == {'weights_l2', 'weights_l1', 'bias'}
    swapped = result['test_swapped']
    assert lines[-1].startswith("The number’s path (bell), trust in the sign’s number: weights L2 0.00 -> ")
    assert lines[-1].endswith(f"A swapped number moved the answer on {swapped['moved']} of "
                              f"{swapped['network']['frames']} test frames.")
    lines.clear()
    result, saved, model = run_training(torch, tmp_path / 'class', monkeypatch, [1.0], number_path='class', log=lines.append)
    assert BUILT[0]['number_path'] == 'class' and saved['number_path'] == 'class' and result['number_path'] == 'class'
    assert load_brain(tmp_path / 'class' / 'run' / 'brain-last.pt')[0].number_path == 'class'
    assert result['trust']['start']['trust']['weights_l2'] > 0  # a fresh layer of the class path: its random start
    assert lines[-1].startswith("The number’s path (class), trust in the sign’s number: weights L2 ")
    # A path this code does not know is refused before anything is written.
    from nnslr_tools import brain_train
    with pytest.raises(ValueError, match='number path'):
        brain_train.train_brain(tmp_path, tmp_path / 'wrong', None, number_path='gauss', device='cpu')
    assert not (tmp_path / 'wrong').exists()


def test_the_command_line_gives_the_number_path_to_the_training(tmp_path, monkeypatch, capsys):
    """nnslr train-brain --number-path, the last step of the choice of Train › Brain (the panel's option, the
    script's NNSLR_BRAIN_NUMBER_PATH): the bell when not given, and what it prints at the end names the path and its
    trust beside test_swapped."""
    import json

    from nnslr_tools import brain_train, cli
    asked = []

    def train(_root, _run_dir, _merged_of, **options):
        asked.append(options)
        part = {'speed': {}, 'speeds_said': [], 'one_speed': {}, 'follow_the_sign': {}}
        return {'train': part, 'validation': part, 'test': part, 'validation_swapped': {}, 'test_swapped': {'moved': 3},
                'number_path': options['number_path'], 'trust': {'start': {}, 'kept': {}}}

    monkeypatch.setattr(brain_train, 'train_brain', train)
    run = ['train-brain', '--run-dir', str(tmp_path / 'run'), '--data-root', str(tmp_path), '--dry-run']
    assert cli.main(run) == 0
    assert json.loads(capsys.readouterr().out)['number_path'] == 'bell'
    assert cli.main([*run, '--number-path', 'class']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['number_path'] == 'class' and 'trust' in printed and printed['test_swapped'] == {'moved': 3}
    assert [options['number_path'] for options in asked] == ['bell', 'class']
    with pytest.raises(SystemExit):
        cli.main([*run, '--number-path', 'gauss'])
    assert len(asked) == 2


def test_the_trust_size_is_the_layers_norms_and_bias_for_the_sign_and_for_the_map():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import learned_inputs, trust_size
    model = tiny(torch, groups=learned_inputs(True), map_path=True, number_path='bell')
    with torch.no_grad():
        model.trust.weight.fill_(0.5)
        model.trust.bias.fill_(-1.0)
        model.trust_map.weight[0, 0] = 2.0
    found = trust_size(model)
    assert found['trust'] == {'weights_l2': pytest.approx(0.5 * 128 ** 0.5), 'weights_l1': pytest.approx(64.0), 'bias': -1.0}
    assert found['trust_map'] == {'weights_l2': 2.0, 'weights_l1': 2.0, 'bias': 0.0}
    assert set(trust_size(tiny(torch))) == {'trust'}  # no map's path: no trust in the map


def test_a_brain_never_learns_the_driver(tmp_path, monkeypatch):
    torch = torch_or_skip()
    from nnslr_tools.brain_train import LEARNED_INPUTS
    _result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0])
    assert tuple(saved['groups']) == LEARNED_INPUTS and not {'pedals', 'speed'} & set(saved['groups'])


def test_the_epoch_line_keeps_what_the_site_reads_and_says_the_speeds_in_short(tmp_path, monkeypatch):
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    lines = []
    real = brain_train.train_brain

    def logged(*args, **options):
        return real(*args, **{**options, 'log': lines.append})

    monkeypatch.setattr(brain_train, 'train_brain', logged)
    run_training(torch, tmp_path, monkeypatch, [1.0])
    epoch = next(line for line in lines if ' epoch 1/1 ' in line)
    assert 'val_error_kph 1.00 ' in epoch and ' val_accuracy ' in epoch
    assert re.search(r' says (nothing|\d+ speeds?, \d+-\d+ km/h) \d+s$', epoch), epoch


def test_the_log_says_how_much_the_crossings_weigh_and_the_result_keeps_every_kind_s_pos_weight(tmp_path, monkeypatch):
    """#112: the crossings are kinds of road, lifted by how rare they are in train; nothing of the road users is asked of
    the network, kept in the checkpoint or measured."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    lines = []
    real = brain_train.train_brain

    def logged(*args, **options):
        return real(*args, **{**options, 'log': lines.append})

    monkeypatch.setattr(brain_train, 'train_brain', logged)
    # 4 frames of train: the narrow road on 2, a person crossing on 1, a vehicle on none (left out: one side alone).
    road = [[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], change=lambda drive: crossed(drive, road))
    assert ('The crossings weigh in road_head (pos_weight, frames of no over yes in train, at most 100): '
            'person_crossing 3.0, vehicle_crossing 1.0') in lines, lines
    assert result['road_kinds'] == CROSSED and saved['road_kinds'] == CROSSED and BUILT[0]['road_kinds'] == 3
    assert result['road_pos_weight'] == {'narrow': 1.0, 'person_crossing': 3.0, 'vehicle_crossing': 1.0}
    assert 'users' not in BUILT[0]
    assert not [key for key in (*saved, *result) if key.startswith(('users', 'user_'))]
    assert all(key not in result[part] for part in ('train', 'validation', 'test') for key in ('users', 'users_speed'))
    assert not [name for name in saved['weights'] if name.startswith('users_head.')]
    # A brain without the crossings says nothing of them, and nothing is lifted.
    lines.clear()
    result, _saved, _model = run_training(torch, tmp_path / 'plain', monkeypatch, [1.0])
    assert not [line for line in lines if 'crossings' in line] and result['road_pos_weight'] == {}


def test_a_dry_run_on_the_cpu_teaches_the_crossings_to_the_whole_network_and_keeps_their_rows(tmp_path, monkeypatch):
    """The dry run of train-brain on a drive of its own: the network as a training builds it (no pretrained encoder), its
    road_head with a row for each crossing, their pos_weight through train_epoch to brain_loss, and a checkpoint the car's
    export loads."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    from nnslr_tools.brain_export import load_brain
    drive = fake_drive(['train'] * 12 + ['validation'] * 2 + ['test'] * 2)
    road = [[0, 0, 0]] * 16
    road[2], road[3], road[5], road[6], road[8], road[13] = [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]
    crossed(drive, road)
    drive['reader'], drive['reader_current'], drive['signs_read'] = {'vision': 'abc'}, True, True
    monkeypatch.setattr(brain_train, 'dataset', lambda *_args, **_options: [drive])
    monkeypatch.setattr(brain_train, 'read_split', lambda _root: {'sha256': 'split'})
    monkeypatch.setattr(brain_train, '_pictures', lambda _root, drives, **_options: {one['route']: pictures(one) for one in drives})
    lines = []
    result = brain_train.train_brain(tmp_path, tmp_path / 'run', None, dry_run=True, device='cpu', log=lines.append)
    # The 12 frames of train the dry run keeps: the person on 2 (10 without), the vehicle on 1 (11 without).
    assert ('The crossings weigh in road_head (pos_weight, frames of no over yes in train, at most 100): '
            'person_crossing 5.0, vehicle_crossing 11.0') in lines, lines
    assert result['road_pos_weight'] == {'narrow': 1.0, 'person_crossing': 5.0, 'vehicle_crossing': 11.0}
    saved = torch.load(tmp_path / 'run' / 'brain-last.pt', weights_only=False)
    assert saved['road_kinds'] == CROSSED and saved['weights']['road_head.weight'].shape[0] == len(CROSSED)
    assert not [name for name in saved['weights'] if name.startswith('users_head.')]
    model, said = load_brain(tmp_path / 'run' / 'brain-last.pt')
    assert getattr(model, 'road_head', None) is None and said['road_kinds'] == CROSSED


def test_a_brain_learns_whose_road_a_sign_is_of_with_every_sign_s_box_unless_asked_not_to(tmp_path, monkeypatch):
    """#89: on by default: the head, the drives made with the boxes of every sign read, and the checkpoint says so for
    the export; --no-applicability: no head, the reviewed signs only counted."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    lines = []
    cells = {(0, 6): False, (1, 6): False, (2, 0): True, (4, 0): True, (6, 6): False}
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], log=lines.append,
                                         change=lambda drive: roaded(drive, cells))
    assert ASKED[0]['other_road_boxes'] is True and BUILT[0]['applicability'] is True
    assert saved['applicability'] is True and saved['other_road_boxes'] is True
    assert result['applicability'] is True and result['other_road_boxes'] is True and result['applicability_pos_weight'] == 2.0
    assert result['applicability_answers']['partitions']['train'] == {'ours': 2, 'another': 1}
    assert result['validation']['applicability']['another'] == 1 and result['test']['applicability']['ours'] == 1
    assert result['history'][0]['applicability']['another'] == 1
    assert any(line.startswith('Whose road a sign is of: ') and 'every speed sign read' in line for line in lines), lines
    assert any('weighs 2.0 times one of ours' in line for line in lines)
    lines.clear()
    result, saved, _model = run_training(torch, tmp_path / 'without', monkeypatch, [1.0], log=lines.append, applicability=False,
                                         change=lambda drive: roaded(drive, cells))
    assert ASKED[0]['other_road_boxes'] is False and BUILT[0]['applicability'] is False
    assert saved['applicability'] is False and saved['other_road_boxes'] is False
    assert result['applicability'] is False and result['applicability_pos_weight'] is None
    assert result['test']['applicability']['head'] is None and result['test']['applicability']['ours'] == 1
    assert any('applicability_head off (--no-applicability)' in line for line in lines)
    assert 'test_no_network' not in result


def test_the_epoch_line_says_the_road_type_on_all_and_on_each_type_with_frames():
    from nnslr_tools.brain_train import _types_words
    types = {'frames': 30, 'right': 0.8, 'per_type': {'town': {'frames': 20, 'right': 0.9},
                                                       'ramp': {'frames': 0, 'right': None},
                                                       'motorway': {'frames': 10, 'right': 0.6}}}
    assert _types_words(types) == ' val_types 0.8000 val_type_town 0.9000 val_type_motorway 0.6000'
    assert _types_words({'frames': 0, 'right': None, 'per_type': {}}) == '' and _types_words(None) == ''


def at_two_in_the_afternoon(drive):
    from nnslr_tools.brain_targets import BRAIN_INPUTS
    drive['inputs']['hour'][:] = BRAIN_INPUTS.hour_row(14.0)


def plate_of_hours(drive):
    from nnslr_tools.brain_targets import BRAIN_INPUTS
    at_two_in_the_afternoon(drive)
    drive['inputs']['signs'][:, 0], drive['inputs']['signs'][:, 1] = 30 / BRAIN_INPUTS.SIGN_KPH_SCALE, 1
    drive['inputs']['plate'][:, BRAIN_INPUTS.PLATES.index('time')] = 1


def watched(monkeypatch):
    """What each epoch trains on and what the network is measured on: the hours of them, as rows."""
    from nnslr_tools import brain_train
    trained, measured = [], []
    train, predict = brain_train.train_epoch, brain_train.predict

    def train_watched(model, optimizer, drives, *args, **options):
        trained.append([drive['inputs']['hour'].copy() for drive in drives])
        return train(model, optimizer, drives, *args, **options)

    def predict_watched(model, drive, *args, **options):
        measured.append(drive['extra'].copy())
        return predict(model, drive, *args, **options)

    monkeypatch.setattr(brain_train, 'train_epoch', train_watched)
    monkeypatch.setattr(brain_train, 'predict', predict_watched)
    return trained, measured


def test_the_training_moves_the_clock_every_epoch_and_the_measure_has_the_real_one(tmp_path, monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import BRAIN_INPUTS, pack_inputs
    from nnslr_tools.brain_train import LEARNED_INPUTS
    torch = torch_or_skip()
    trained, measured = watched(monkeypatch)
    run_training(torch, tmp_path, monkeypatch, [5.0, 4.0], at_two_in_the_afternoon)
    real = BRAIN_INPUTS.hour_row(14.0)
    assert [len(epoch) for epoch in trained] == [1, 1]
    assert not numpy.allclose(trained[0][0][0], real) and not numpy.allclose(trained[0][0][0], trained[1][0][0])
    drive = fake_drive(['train'] * T)
    at_two_in_the_afternoon(drive)
    assert len(measured) >= 3 and all(numpy.array_equal(extra, pack_inputs(drive['inputs'], LEARNED_INPUTS)) for extra in measured)


def test_a_night_copy_goes_through_the_training_and_not_through_the_measure(tmp_path, monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import BRAIN_INPUTS
    torch = torch_or_skip()
    trained, measured = watched(monkeypatch)
    run_training(torch, tmp_path, monkeypatch, [5.0, 4.0], plate_of_hours)
    real = BRAIN_INPUTS.hour_row(14.0)
    assert [len(epoch) for epoch in trained] == [2, 2]
    for day, night in trained:
        assert numpy.allclose(day[0], real) and not numpy.allclose(night[0], real)
    assert len(measured) == 3


def test_a_brain_says_whether_it_learnt_the_plates(tmp_path, monkeypatch):
    torch = torch_or_skip()
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0])
    assert result['plates'] is False and saved['plates'] is False
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], plate_of_hours)
    assert result['plates'] is True and saved['plates'] is True


def test_a_brain_says_whether_it_learnt_the_hours(tmp_path, monkeypatch):
    torch = torch_or_skip()
    from nnslr_tools.brain_targets import BRAIN_INPUTS

    def plate_with_hours(drive):
        plate_of_hours(drive)
        drive['inputs']['plate_hours'][:] = [*BRAIN_INPUTS.hour_row(22)[:2], *BRAIN_INPUTS.hour_row(6)[:2], 1]

    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], plate_of_hours)
    assert result['hours'] is False and saved['hours'] is False
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], plate_with_hours)
    assert result['hours'] is True and saved['hours'] is True


def test_the_result_has_the_roads_seen_beside_those_not_seen(tmp_path, monkeypatch):
    torch = torch_or_skip()
    result, _saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0])
    assert result['train']['speed']['frames'] == 4 and result['test']['speed']['frames'] == 2
    assert result['test_swapped']['network']['frames'] == 0 and result['validation_swapped']['moved'] == 0
    assert result['answers'] == {'00000001--abcdef0123': 8}


def test_the_result_counts_the_labelled_frames_of_each_drive(tmp_path, monkeypatch):
    torch = torch_or_skip()

    def one_frame_less(drive):
        drive['speed_weight'][0] = 0

    result, _saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], one_frame_less)
    assert result['answers'] == {'00000001--abcdef0123': 7}


def signed_drive(partitions=('test',) * 7):
    """A number that its answers say, no number, and a number its answers do not say."""
    import numpy
    from nnslr_tools.brain_targets import BRAIN_INPUTS, pack_inputs, speed_class
    drive = fake_drive(list(partitions))
    kph = numpy.array([100, 100, 100, 0, 0, 60, 60])
    drive['inputs']['signs'][:, 0], drive['inputs']['signs'][:, 1] = kph / BRAIN_INPUTS.SIGN_KPH_SCALE, kph > 0
    drive['speed'] = numpy.array([speed_class(value) for value in [100, 100, 100, 90, 90, 70, 70]])
    drive['extra'] = pack_inputs(drive['inputs'], GROUPS)
    return drive


def swapped_measure(monkeypatch, answer, *drives, partition='test'):
    from nnslr_tools import brain_train
    monkeypatch.setattr(brain_train, 'predict', lambda _model, seen, _store, **_options: said(answer(seen)))
    before = [said(answer(drive)) for drive in drives]
    return brain_train._swapped_measure(None, list(drives), before, partition, GROUPS, None, chunk=4, device='cpu')


def test_test_swapped_asks_only_the_frames_whose_number_changed_and_the_network_must_change_with_it(monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import sign_kph
    follows = swapped_measure(monkeypatch, lambda seen: sign_kph(seen['inputs']['signs']), signed_drive())
    assert follows['network'] == {'frames': 3, 'right': 1.0, 'mean_error_kph': 0.0} and follows['sign']['right'] == 1.0
    assert follows['moved'] == 3
    stays = swapped_measure(monkeypatch, lambda seen: numpy.full(7, 100), signed_drive())
    assert stays['network'] == {'frames': 3, 'right': 0.0, 'mean_error_kph': 20.0} and stays['moved'] == 0


def test_a_network_deaf_to_the_sign_can_be_right_on_a_swap_and_moves_nothing(monkeypatch):
    import numpy
    found = swapped_measure(monkeypatch, lambda seen: numpy.full(7, 120), signed_drive())
    assert found['network']['right'] == 1.0 and found['moved'] == 0


def test_a_passage_his_speed_keeps_within_5_km_h_of_the_number_is_swapped_with_his_answers(monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import sign_kph, speed_class
    drive = signed_drive()
    drive['speed'][:3] = [speed_class(kph) for kph in (98, 102, 103)]
    follows = swapped_measure(monkeypatch, lambda seen: sign_kph(seen['inputs']['signs']), drive)
    assert follows['network'] == {'frames': 3, 'right': pytest.approx(2 / 3), 'mean_error_kph': pytest.approx(7 / 3)}
    assert follows['moved'] == 3
    drive['speed'][2] = speed_class(106)
    assert swapped_measure(monkeypatch, lambda seen: numpy.full(7, 100), drive)['network']['frames'] == 0


def test_an_answer_that_moves_2_km_h_has_not_moved(monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import BRAIN_INPUTS
    found = swapped_measure(monkeypatch, lambda seen: numpy.where(
        seen['inputs']['signs'][:, 0] * BRAIN_INPUTS.SIGN_KPH_SCALE > 110, 102, 100), signed_drive())
    assert found['moved'] == 0
    found = swapped_measure(monkeypatch, lambda seen: numpy.where(
        seen['inputs']['signs'][:, 0] * BRAIN_INPUTS.SIGN_KPH_SCALE > 110, 103, 100), signed_drive())
    assert found['moved'] == 3


@pytest.mark.parametrize('partitions, frames', [(['validation'] * 7, 3), (['validation'] * 2 + ['test'] * 5, 2)])
def test_the_swap_asks_the_frames_of_its_partition_alone(monkeypatch, partitions, frames):
    from nnslr_tools.brain_targets import sign_kph
    drive = signed_drive(partitions)
    found = swapped_measure(monkeypatch, lambda seen: sign_kph(seen['inputs']['signs']), drive, partition='validation')
    assert found['network']['frames'] == frames and found['moved'] == frames


def test_each_drive_is_compared_with_its_own_answers(monkeypatch):
    from nnslr_tools.brain_targets import BRAIN_INPUTS, sign_kph
    from nnslr_tools.brain_targets import speed_class
    plain = signed_drive()
    plain['speed'][:] = speed_class(85)
    plain['inputs']['signs'][:3, 0] = 120 / BRAIN_INPUTS.SIGN_KPH_SCALE
    found = swapped_measure(monkeypatch, lambda seen: sign_kph(seen['inputs']['signs']), plain, signed_drive())
    assert found['network']['frames'] == 3 and found['moved'] == 3


def test_a_frame_after_an_end_read_is_not_asked_to_move(monkeypatch):
    from nnslr_tools.brain_targets import pack_inputs, sign_kph
    drive = signed_drive()
    drive['inputs']['signs'][2, 6] = 1
    drive['extra'] = pack_inputs(drive['inputs'], GROUPS)
    found = swapped_measure(monkeypatch, lambda seen: sign_kph(seen['inputs']['signs']), drive)
    assert found['network']['frames'] == 2 and found['moved'] == 2


def test_the_swap_is_measured_on_validation_and_on_test_each_on_its_own(tmp_path, monkeypatch):
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    real = brain_train.predict
    monkeypatch.setattr(brain_train, 'predict', lambda *args, cold=False, **options: {**real(*args, cold=cold, **options), 'cold': cold})
    # With what the training's last line reads of it (moved and the frames, #104).
    monkeypatch.setattr(brain_train, '_swapped_measure', lambda *found, **_options: {
        'asked': [found[3], found[2][0]['cold']], 'moved': 0, 'network': {'frames': 0}})
    result, _saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0])
    assert result['validation_swapped']['asked'] == ['validation', False]
    assert result['test_swapped']['asked'] == ['test', False]


def test_test_swapped_with_no_passage_to_change_has_no_frames(monkeypatch):
    import numpy
    from nnslr_tools.brain_targets import speed_class
    drive = signed_drive()
    drive['speed'][:] = speed_class(85)
    assert swapped_measure(monkeypatch, lambda seen: numpy.zeros(7), drive)['network']['frames'] == 0


def test_the_network_goes_through_a_whole_drive_as_on_the_car():
    torch = torch_or_skip()
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    drive = fake_drive(['test'] * T)
    store = FrameStore({drive['route']: pictures(drive)}, torch.device('cpu'))
    found = predict(tiny(torch), drive, store, chunk=3, device=torch.device('cpu'))
    assert found['kph'].shape == (T,) and found['works'].shape == (T,)
    assert found['kph'].min() >= 1 and found['kph'].max() <= 200
    assert predict(tiny(torch, works=False), drive, store, chunk=3, device=torch.device('cpu'))['works'] is None


def test_a_brain_of_before_says_its_speeds_in_its_own_table():
    import numpy
    torch = torch_or_skip()
    from nnslr_tools.brain_train import predict
    from nnslr_tools.road_type_net import FrameStore
    drive = fake_drive(['test'] * T)
    store = FrameStore({drive['route']: pictures(drive)}, torch.device('cpu'))
    model = tiny(torch, ahead=True, kph=list(range(5, 205, 5)))
    with torch.no_grad():
        model.speed_head.bias[9] = 100
        model.next_head.bias[40] = 100
    found = predict(model, drive, store, chunk=3, device=torch.device('cpu'))
    assert found['kph'].tolist() == [50] * T and (found['kph'] % 5 == 0).all()
    assert found['next'].tolist() == [40] * T and found['none'] == 40
    assert numpy.issubdtype(found['kph'].dtype, numpy.integer)


def test_no_brain_learns_engaged_the_pedals_the_speed_or_the_sign_distance():
    import inspect
    from nnslr_tools import brain_train
    # country and hour since 13 Nov 2026 (#81: country_iso and hour_tz instead); map_limit only when asked (#85);
    # sign_boxes since 17 Nov 2026 (#110: sign_slots instead).
    assert set(brain_train.INPUT_SIZES) - set(brain_train.LEARNED_INPUTS) == {'engaged', 'pedals', 'speed', 'sign_distance',
                                                                             'country', 'hour', 'map_limit', 'sign_boxes'}
    assert brain_train.learned_inputs(map_limit=True)[-1] == 'map_limit' and brain_train.learned_inputs() == brain_train.LEARNED_INPUTS
    assert inspect.signature(brain_train.train_brain).parameters['map_limit'].default is False
    assert 'sign_slots' in brain_train.LEARNED_INPUTS  # the signs one by one with their numbers (#110)
    assert 'driver' not in inspect.signature(brain_train.train_brain).parameters


def test_the_log_says_the_dashcam_drives_and_a_train_without_them_says_how_to_get_one(tmp_path, monkeypatch):
    """Every dashcam drive is learnt, each whole: the first line says how many, how long and how many had sunnypilot on,
    before the dry run keeps a piece of the first. Nothing is trained: it stops at the labels, before any network is
    built."""
    import types

    from nnslr_tools import brain_train
    monkeypatch.setattr(brain_train, '_torch', lambda: types.SimpleNamespace(manual_seed=lambda _seed: None,
                                                                             device=lambda name: name))
    counts = {'drives': 0, 'hours': 0.0, 'sunnypilot_on': 1}
    monkeypatch.setattr(brain_train, 'training_counts', lambda root: counts)
    monkeypatch.setattr(brain_train, 'dataset', lambda *_args, **_options: [])
    lines = []
    with pytest.raises(ValueError, match='no dashcam drive to learn from: drive with sunnylink'):
        brain_train.train_brain(tmp_path, tmp_path / 'run', None, dry_run=True, log=lines.append)
    # Dashcam drives, none of them usable (no frame, no pictures...): the lines of the dataset say why.
    counts.update(drives=2, hours=1.25)
    lines.clear()
    with pytest.raises(ValueError, match='none of the 2 dashcam drives gave the brain a drive to learn'):
        brain_train.train_brain(tmp_path, tmp_path / 'run', None, dry_run=True, log=lines.append)
    assert lines == ['Dashcam drives: 2, 1.2 h; 1 drive with sunnypilot on, left out whole.']
    # Dashcam drives, but none of them in train: the split put them in val and test, and the message says to drive more.
    monkeypatch.setattr(brain_train, 'dataset', lambda *_args, **_options: [{'route': 'r1', 'inputs': None}])
    monkeypatch.setattr(brain_train, '_short', lambda drive, _frames: drive)
    monkeypatch.setattr(brain_train, 'pack_inputs', lambda _inputs, _groups, *_sizes: None)
    monkeypatch.setattr(brain_train, 'loss_weights', lambda _drive, _part: (brain_train.np.zeros(4, dtype=bool),))
    with pytest.raises(ValueError, match='fall in val and test of the split; drive more'):
        brain_train.train_brain(tmp_path, tmp_path / 'run', None, dry_run=True, log=lines.append)


def test_the_dry_run_takes_the_first_drive_with_an_answer_in_train(tmp_path, monkeypatch):
    """A drive the frozen split put all in val or test comes first by route: the dry run passes it by and takes the next
    one with an answer in train, instead of saying the dashcam drives fall in val and test."""
    import types

    import numpy

    from nnslr_tools import brain_train
    monkeypatch.setattr(brain_train, '_torch', lambda: types.SimpleNamespace(manual_seed=lambda _seed: None,
                                                                             device=lambda name: name))
    monkeypatch.setattr(brain_train, 'training_counts',
                        lambda root: {'drives': 2, 'hours': 1.0, 'sunnypilot_on': 0})

    def drive(route, partition):
        return {'route': route, 'partitions': [partition] * 4, 'speed_weight': numpy.ones(4, dtype=numpy.float32),
                'works_weight': numpy.zeros(4, dtype=numpy.float32), 'inputs': None}

    asked = []

    def dataset(_root, _merged_of, routes, **_options):
        asked.append(routes)
        return [drive('a', 'validation'), drive('b', 'train')]

    monkeypatch.setattr(brain_train, 'dataset', dataset)
    taken = []

    class Taken(Exception):
        pass

    def short(drive, _frames):
        taken.append(drive['route'])
        raise Taken

    monkeypatch.setattr(brain_train, '_short', short)
    lines = []
    with pytest.raises(Taken):
        brain_train.train_brain(tmp_path, tmp_path / 'run', None, dry_run=True, routes=['a', 'b'], log=lines.append)
    assert taken == ['b'] and asked == [['a', 'b']]
    assert lines[1] == 'Only the 2 drives of the start of this run (--route): one added since waits for the next run.'
    # Every drive it takes, before the dry run's cut: what run_brain.sh keeps for its steps and seeds.
    assert json.loads((tmp_path / 'run' / brain_train.ROUTES).read_text()) == ['a', 'b']


def test_the_export_checks_the_brain_along_a_drive_it_learnt_from_with_its_pictures(tmp_path, monkeypatch):
    """Publish's check of the car's step along a real drive (brain_export.rollout_drive): with no route, a dashcam drive
    with its pictures (the ones run_brain.sh made); a route named may be any dashcam drive. A drive without the brain's
    pictures is refused: the check would run on black pictures."""
    from nnslr_tools import brain_export
    asked = []
    found = [{'route': 'r1', 'partitions': ['test'], 'inputs': None, 'pictures': True}]

    every = []

    def dataset(_root, _merged_of, routes, *, rate, networks=None, other_road_boxes=False):
        asked.append(routes)
        every.append(other_road_boxes)
        return [dict(drive) for drive in found]

    monkeypatch.setattr(brain_export, 'dataset', dataset)
    monkeypatch.setattr(brain_export, 'pack_inputs', lambda _inputs, _groups, *_sizes: None)
    monkeypatch.setattr(brain_export, '_pictures', lambda *_args, **_options: None)
    monkeypatch.setattr(brain_export, 'BrainFrameStore', lambda pictures, device: (pictures, device))
    assert brain_export.rollout_drive(tmp_path, None, ())[0]['route'] == 'r1'
    brain_export.rollout_drive(tmp_path, None, (), 'r1', other_road_boxes=True)
    assert asked == [None, ['r1']]
    # #89: a brain that learnt with the boxes of every sign read is checked along a drive made so
    assert every == [False, True]
    # r1 driven after the training (more seconds in test, no pictures yet) is passed by: Publish still checks along r2.
    found[:] = [{'route': 'r1', 'partitions': ['test'] * 3, 'inputs': None, 'pictures': False},
                {'route': 'r2', 'partitions': ['test'], 'inputs': None, 'pictures': True}]
    assert brain_export.rollout_drive(tmp_path, None, ())[0]['route'] == 'r2'
    found[1]['pictures'] = False
    with pytest.raises(ValueError, match="pictures are not made. Run nnslr road-type-signs --labelled --route r1 --route r2"):
        brain_export.rollout_drive(tmp_path, None, ())
    found[:] = found[:1]
    with pytest.raises(ValueError, match="r1: the brain's pictures are not made"):
        brain_export.rollout_drive(tmp_path, None, (), 'r1')


# -- going on from an earlier brain (brain_start) -----------------------------------------------------------------
def start_file(torch, tmp_path, model, groups=GROUPS, **saved):
    """The brain-last.pt of an earlier run, as train_brain writes it."""
    from nnslr_tools.road_type_net import FEATURES, HIDDEN
    path = tmp_path / 'runs' / 'b1-s1' / 'brain-last.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'weights': model.state_dict(), 'epoch': 39, 'groups': list(groups), 'pool': 'grid', 'works': True,
                'road_kinds': ['tunnel'], 'road_types': [], 'features': FEATURES, 'hidden': HIDDEN, 'rate_hz': 4.0,
                'picture': 'brain', 'split': 'a' * 64, 'inputs_sha256': 'b' * 64, **saved}, path)
    return path


def source_of(groups, **changed):
    from nnslr_tools.road_type_net import FEATURES, HIDDEN
    return {'groups': tuple(groups), 'pool': 'grid', 'features': FEATURES, 'hidden': HIDDEN, 'rate_hz': 4.0,
            'picture': 'brain', 'road_kinds': ['tunnel'], 'road_types': [], 'split': 'a' * 64, 'inputs_sha256': 'b' * 64,
            **changed}


def said_by(torch, model, groups, drive, array):
    from nnslr_tools.brain_targets import pack_inputs
    model.eval()
    images = torch.from_numpy(array).permute(0, 3, 1, 2).float()[None] / 255
    with torch.no_grad():
        speed, _works, _state, road = model(images, torch.from_numpy(pack_inputs(drive['inputs'], groups))[None], road=True)
    return speed, road


def test_a_brain_going_on_from_another_says_what_it_said_without_the_inputs_it_drops_and_with_those_it_adds(tmp_path):
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    # The start has the heads of the limit ahead (a brain of 7 to 11 Nov 2026); the new one, as every brain since, not.
    old = tiny(torch, ahead=True, road_kinds=1)
    for value in old.parameters():  # not the fresh numbers both start from
        value.data.add_(torch.randn_like(value) * 0.05)
    path = start_file(torch, tmp_path, old, ahead=True)
    # Without the driver's pedals and speed, with an input of its own the start never took.
    groups = tuple(name for name in GROUPS if name not in ('pedals', 'speed')) + ('engaged',)
    new = tiny(torch, groups=groups, road_kinds=1)
    start = brain_start(torch, new, path, source_of(groups))
    # The start's next limit and metres are simply not taken: nothing of them in the new brain, nothing left fresh.
    assert not [name for name in new.state_dict() if name.startswith(('next_head.', 'trust_next.', 'metres_head.',
                                                                       'metres_gate.'))]
    assert (start['run'], start['epoch'], start['split_sha256'], start['fresh']) == ('b1-s1', 39, 'a' * 64, [])
    assert (start['inputs_added'], start['inputs_left_out'], start['same_inputs_file']) == (['engaged'], ['pedals', 'speed'], True)
    drive = fake_drive(['train'] * T)
    for name in ('signs', 'lead', 'engaged'):
        drive['inputs'][name][:] = numpy_random(drive['inputs'][name].shape)
    array = pictures(drive)
    # The start with its dropped inputs at zero; the new one whatever its new input says.
    for got, wanted in zip(said_by(torch, new, groups, drive, array), said_by(torch, old, GROUPS, drive, array)):
        assert torch.allclose(got, wanted, atol=1e-5)


def test_a_brain_goes_on_from_one_trained_with_fewer_kinds_of_other_sign_and_says_what_it_said(tmp_path):
    """#103: a kind added at the end of road_signs. The start (no road_sign_kinds: the 49 of before) keeps its columns
    in the new brain, whose new ones start at zero; nothing of the group is thrown away."""
    from nnslr_tools.brain_targets import BRAIN_INPUTS, ROAD_SIGN_KINDS, brain_sizes, pack_inputs
    from nnslr_tools.brain_train import _start_text, brain_start
    torch = torch_or_skip()
    assert ROAD_SIGN_KINDS == len(BRAIN_INPUTS.ROAD_SIGNS) > BRAIN_INPUTS.ROAD_SIGN_KINDS == 49
    groups = ('signs', 'road_signs', 'lead')
    before = brain_sizes({})
    assert before['road_signs'] == 98 and brain_sizes()['road_signs'] == 2 * ROAD_SIGN_KINDS
    old = tiny(torch, groups=groups, road_kinds=1, sizes=before)
    for value in old.parameters():
        value.data.add_(torch.randn_like(value) * 0.05)
    path = start_file(torch, tmp_path, old, groups=groups)
    new = tiny(torch, groups=groups, road_kinds=1)
    assert new.gru.weight_ih_l0.shape[1] == old.gru.weight_ih_l0.shape[1] + 2 * (ROAD_SIGN_KINDS - 49)
    start = brain_start(torch, new, path, source_of(groups, road_sign_kinds=ROAD_SIGN_KINDS))
    assert (start['inputs_added'], start['inputs_left_out'], start['fresh']) == ([], [], [])
    assert start['inputs_grown'] == {'road_signs': [98, 2 * ROAD_SIGN_KINDS]}
    assert f'road_signs grew from 98 to {2 * ROAD_SIGN_KINDS} numbers' in _start_text(start)
    drive = fake_drive(['train'] * T)
    for name in groups:
        drive['inputs'][name][:] = numpy_random(drive['inputs'][name].shape)
    array = pictures(drive)
    images = torch.from_numpy(array).permute(0, 3, 1, 2).float()[None] / 255

    def says(model, sizes):
        model.eval()
        with torch.no_grad():
            return model(images, torch.from_numpy(pack_inputs(drive['inputs'], groups, sizes))[None], road=True)[0]
    # Whatever the new kind reads, the new brain starts saying what the start said on its own kinds.
    assert torch.allclose(says(new, brain_sizes()), says(old, before), atol=1e-5)
    # A source that does not say its kinds is a training of today's: the same layout, every new column at zero.
    again = tiny(torch, groups=groups, road_kinds=1)
    assert brain_start(torch, again, path, source_of(groups))['inputs_grown'] == {'road_signs': [98, 2 * ROAD_SIGN_KINDS]}
    assert torch.equal(again.gru.weight_ih_l0, new.gru.weight_ih_l0)
    # And a brain built otherwise than its source says is refused.
    with pytest.raises(ValueError, match='this brain takes'):
        brain_start(torch, tiny(torch, groups=groups, road_kinds=1, sizes=before), path, source_of(groups))
    # A start that says more kinds than its inputs are wide is refused, as any start whose width is not its groups'.
    wrong = start_file(torch, tmp_path, old, groups=groups, road_sign_kinds=ROAD_SIGN_KINDS)
    with pytest.raises(ValueError, match='its groups say'):
        brain_start(torch, tiny(torch, groups=groups, road_kinds=1), wrong, source_of(groups, road_sign_kinds=ROAD_SIGN_KINDS))


def test_a_brain_goes_on_from_one_of_12_to_17_nov_that_learnt_the_road_users_without_them(tmp_path):
    """#112: the brains of 12 to 17 Nov 2026 have a users_head (48 = 3 kinds x 8 columns x presence and height) and say
    so in the checkpoint: a brain of today goes on from one of them with every other layer, nothing left fresh."""
    from nnslr_tools.brain_train import _start_text, brain_start
    torch = torch_or_skip()
    old = tiny(torch, road_kinds=1)
    for value in old.parameters():
        value.data.add_(torch.randn_like(value) * 0.05)
    weights = {**old.state_dict(), 'users_head.weight': torch.randn(48, 128), 'users_head.bias': torch.randn(48)}
    path = start_file(torch, tmp_path, old, weights=weights, users=True,
                      user_kinds=['person', 'two_wheeler', 'vehicle'], user_columns=8)
    new = tiny(torch, road_kinds=1)
    start = brain_start(torch, new, path, source_of(GROUPS))
    assert start['fresh'] == [] and getattr(new, 'users_head', None) is None
    assert 'users_head' not in _start_text(start)
    assert all(torch.equal(value, old.state_dict()[name]) for name, value in new.state_dict().items())
    drive = fake_drive(['train'] * T)
    array = pictures(drive)
    for got, wanted in zip(said_by(torch, new, GROUPS, drive, array), said_by(torch, old, GROUPS, drive, array)):
        assert torch.equal(got, wanted)


def test_a_brain_with_the_crossings_goes_on_from_one_without_them_with_its_kinds_by_name_and_theirs_fresh(tmp_path):
    from nnslr_tools.brain_train import _start_text, brain_start
    torch = torch_or_skip()
    before = ['narrow', 'country', 'gravel', 'potholes', 'speed_bump', 'tunnel']
    old = tiny(torch, road_kinds=len(before))
    for value in old.parameters():
        value.data.add_(torch.randn_like(value) * 0.05)
    path = start_file(torch, tmp_path, old, road_kinds=before)
    kinds = [*before, 'person_crossing', 'vehicle_crossing']
    new = tiny(torch, road_kinds=len(kinds))
    fresh = {name: value.clone() for name, value in new.road_head.state_dict().items()}
    start = brain_start(torch, new, path, source_of(GROUPS, road_kinds=kinds))
    assert start['fresh'] == ['road_head.weight (person_crossing, vehicle_crossing)',
                              'road_head.bias (person_crossing, vehicle_crossing)']
    assert 'road_head.weight (person_crossing, vehicle_crossing)' in _start_text(start)
    # The kinds it had, row by row; the crossings' rows as this brain was built; every other layer the start's.
    assert torch.equal(new.road_head.weight[:6], old.road_head.weight) and torch.equal(new.road_head.bias[:6], old.road_head.bias)
    assert torch.equal(new.road_head.weight[6:], fresh['weight'][6:]) and torch.equal(new.road_head.bias[6:], fresh['bias'][6:])
    assert all(torch.equal(value, old.state_dict()[name]) for name, value in new.state_dict().items()
               if not name.startswith('road_head.'))


def number_drive(kph=60):
    """A drive of train with the number kph in force on every frame (brain_inputs: known, no end read since)."""
    from nnslr_tools.brain_targets import BRAIN_INPUTS
    drive = fake_drive(['train'] * T)
    drive['inputs']['signs'][:, 0], drive['inputs']['signs'][:, 1] = kph / BRAIN_INPUTS.SIGN_KPH_SCALE, 1.0
    return drive


def test_a_brain_of_the_bell_path_going_on_from_one_of_the_class_path_starts_from_what_its_speed_head_says(tmp_path):
    """#104: the trust of the class path multiplies one class, the bell's a bell over all of them: taken over, a trust
    of 5 would take 90 from every class far from the number. So the new trust starts at zero, as trust_map does, and
    with a number in force the new brain says what the start's speed_head says there."""
    import copy

    from nnslr_tools.brain_train import _start_text, brain_start
    torch = torch_or_skip()
    old = tiny(torch, road_kinds=1)
    for value in old.parameters():  # not the fresh numbers both start from
        value.data.add_(torch.randn_like(value) * 0.05)
    with torch.no_grad():
        old.trust.bias.fill_(5.0)
    path = start_file(torch, tmp_path, old)  # a checkpoint of before 16 Nov 2026: it does not say its path
    new = tiny(torch, road_kinds=1, number_path='bell')
    start = brain_start(torch, new, path, source_of(GROUPS, number_path='bell'))
    assert not new.trust.weight.any() and not new.trust.bias.any()
    assert sorted(start['fresh']) == ['trust.bias', 'trust.weight']
    assert (start['number_path'], start['same_number_path']) == ('class', False)
    assert 'its number path is another (class): the trust in the number starts again' in _start_text(start)
    drive = number_drive(60)
    array = pictures(drive)
    silent = copy.deepcopy(old)  # the start with its trust taken away: its speed_head alone
    with torch.no_grad():
        silent.trust.weight.zero_()
        silent.trust.bias.zero_()
    for got, wanted in zip(said_by(torch, new, GROUPS, drive, array), said_by(torch, silent, GROUPS, drive, array)):
        assert torch.allclose(got, wanted, atol=1e-5)
    # And not what the start says with its trust: 5 more on the class of the 60.
    from nnslr_tools.brain_targets import speed_class
    there = speed_class(60)
    gap = said_by(torch, old, GROUPS, drive, array)[0][0, :, there] - said_by(torch, new, GROUPS, drive, array)[0][0, :, there]
    assert float(gap.min()) > 4.0


def test_the_trust_in_the_number_is_kept_from_a_start_of_the_same_number_path(tmp_path):
    from nnslr_tools.brain_train import _start_text, brain_start
    torch = torch_or_skip()
    old = tiny(torch, road_kinds=1, number_path='bell')
    with torch.no_grad():
        old.trust.weight.normal_()
        old.trust.bias.fill_(0.8)
    path = start_file(torch, tmp_path, old, number_path='bell')
    new = tiny(torch, road_kinds=1, number_path='bell')
    start = brain_start(torch, new, path, source_of(GROUPS, number_path='bell'))
    assert start['fresh'] == [] and (start['number_path'], start['same_number_path']) == ('bell', True)
    assert torch.equal(new.trust.weight, old.trust.weight) and torch.equal(new.trust.bias, old.trust.bias)
    assert 'number path' not in _start_text(start)
    drive = number_drive(60)
    array = pictures(drive)
    for got, wanted in zip(said_by(torch, new, GROUPS, drive, array), said_by(torch, old, GROUPS, drive, array)):
        assert torch.allclose(got, wanted, atol=1e-5)
    # The other way, the comparison trained from a brain of the bell path: the class path's trust starts fresh too.
    back = tiny(torch, road_kinds=1)
    fresh = back.trust.weight.clone()
    start = brain_start(torch, back, path, source_of(GROUPS))
    assert sorted(start['fresh']) == ['trust.bias', 'trust.weight'] and torch.equal(back.trust.weight, fresh)
    # A start that says a path this code does not know is refused, never built as another.
    with pytest.raises(ValueError, match='number path'):
        brain_start(torch, tiny(torch, road_kinds=1), start_file(torch, tmp_path / 'odd', old, number_path='gauss'),
                    source_of(GROUPS))


def numpy_random(shape):
    import numpy
    return numpy.random.default_rng(1).random(shape).astype(numpy.float32)


def test_a_brain_of_today_going_on_from_the_one_of_11_nov_drops_its_sign_distance_and_adds_the_boxes(tmp_path):
    """The brain on the car (2026-11-11_2241-brain-s0) took the metres to the sign ahead and had the heads of the limit
    ahead; a brain of today takes the boxes of the signs instead, and starts from it saying the same speed wherever the
    metres were 0 (no sign ahead), whatever its new inputs say."""
    from nnslr_tools.brain_train import LEARNED_INPUTS, brain_start
    torch = torch_or_skip()
    theirs = ('signs', 'plate', 'plate_hours', 'hour', 'lead', 'country', 'plate_wet', 'sign_distance', 'motion')
    old = tiny(torch, ahead=True, groups=theirs, road_kinds=1)
    for value in old.parameters():
        value.data.add_(torch.randn_like(value) * 0.05)
    path = start_file(torch, tmp_path, old, groups=theirs, ahead=True)
    assert 'sign_slots' in LEARNED_INPUTS and 'sign_distance' not in LEARNED_INPUTS and 'sign_boxes' not in LEARNED_INPUTS
    new = tiny(torch, groups=LEARNED_INPUTS, road_kinds=1)
    start = brain_start(torch, new, path, source_of(LEARNED_INPUTS))
    assert start['fresh'] == [] and start['inputs_left_out'] == ['hour', 'country', 'sign_distance']
    assert start['inputs_added'] == ['road_signs', 'light_boxes', 'country_iso', 'hour_tz', 'sign_slots', 'standstill']
    drive = fake_drive(['train'] * T)
    for name in ('signs', 'lead', 'motion', 'road_signs', 'sign_slots', 'standstill'):
        drive['inputs'][name][:] = numpy_random(drive['inputs'][name].shape)
    array = pictures(drive)
    for got, wanted in zip(said_by(torch, new, LEARNED_INPUTS, drive, array), said_by(torch, old, theirs, drive, array)):
        assert torch.allclose(got, wanted, atol=1e-5)


def test_the_speeds_go_on_by_km_h_and_a_speed_the_start_lacks_starts_fresh(tmp_path):
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    old = tiny(torch, ahead=True, kph=[10, 20, 30], road_kinds=1)
    path = start_file(torch, tmp_path, old, ahead=True)
    new = tiny(torch, kph=[20, 30, 40], road_kinds=1)
    start = brain_start(torch, new, path, source_of(GROUPS))
    assert sorted(start['fresh']) == ['speed_head.bias (40)', 'speed_head.weight (40)']
    weights = old.state_dict()
    assert torch.equal(new.speed_head.weight[:2], weights['speed_head.weight'][1:])
    assert new.class_kph.tolist() == [20, 30, 40]


def test_stand_still_goes_on_from_a_brain_of_before_by_km_h_and_back(tmp_path):
    """Start from with Stand still (#117 step B): the rows of the speed head go by km/h, never by index, so a stand brain
    from a brain of 1..200 has the class 0 alone fresh, and a brain of 1..200 from a stand brain leaves its 0 out."""
    from nnslr_tools.brain_net import stand_table, training_table
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    before = tiny(torch, road_kinds=1)
    stand = tiny(torch, kph=stand_table(), road_kinds=1)
    start = brain_start(torch, stand, start_file(torch, tmp_path / 'before', before), source_of(GROUPS))
    assert sorted(start['fresh']) == ['speed_head.bias (0)', 'speed_head.weight (0)']
    assert torch.equal(stand.speed_head.weight[1:], before.state_dict()['speed_head.weight'])
    assert torch.equal(stand.speed_head.bias[1:], before.state_dict()['speed_head.bias'])
    assert stand.class_kph.tolist() == stand_table() and stand.number_kph[0] < 0
    back = tiny(torch, road_kinds=1)
    start = brain_start(torch, back, start_file(torch, tmp_path / 'stand', stand), source_of(GROUPS))
    assert start['fresh'] == []
    assert torch.equal(back.speed_head.weight, stand.state_dict()['speed_head.weight'][1:])
    assert back.class_kph.tolist() == training_table()


@pytest.mark.parametrize('changed,words', [({'pool': 'mean'}, 'stepped otherwise'), ({'rate_hz': 1.0}, 'stepped otherwise'),
                                           ({'split': 'c' * 64}, 'another split')])
def test_a_start_stepped_otherwise_or_on_another_split_is_refused(tmp_path, changed, words):
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    path = start_file(torch, tmp_path, tiny(torch, ahead=True, road_kinds=1), **changed)
    with pytest.raises(ValueError, match=words):
        brain_start(torch, tiny(torch, road_kinds=1), path, source_of(GROUPS))


def test_a_file_that_is_not_a_brain_is_refused(tmp_path):
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    path = tmp_path / 'brain-last.pt'
    torch.save({'state_dict': {}}, path)
    with pytest.raises(ValueError, match='not a brain'):
        brain_start(torch, tiny(torch), path, source_of(GROUPS))


def _a_number_in_force(drive):
    """A toy drive whose every frame has the 60 in force and the driver at 60: the number's path has something to learn."""
    from nnslr_tools import brain_train
    from nnslr_tools.brain_targets import BRAIN_INPUTS, pack_inputs, speed_class
    drive['inputs']['signs'][:, 0], drive['inputs']['signs'][:, 1] = 60 / BRAIN_INPUTS.SIGN_KPH_SCALE, 1.0
    drive['speed'][:] = speed_class(60)
    if 'extra' in drive:
        drive['extra'] = pack_inputs(drive['inputs'], brain_train.learned_inputs(False))


def test_the_trust_result_json_calls_kept_is_the_one_after_the_training(tmp_path, monkeypatch):
    """#104: he reads trust.start and trust.kept to judge a run. With a number in force the bell's trust leaves zero,
    kept is the model's at the end, the checkpoint's own, and never the start's."""
    torch = torch_or_skip()
    from nnslr_tools.brain_train import trust_size
    lines = []
    result, saved, model = run_training(torch, tmp_path, monkeypatch, [1.0, 1.0], change=_a_number_in_force,
                                        log=lines.append)
    assert result['trust']['start']['trust']['weights_l2'] == 0.0
    assert result['trust']['kept'] == trust_size(model)
    assert result['trust']['kept']['trust']['weights_l2'] > 0.0
    assert float(saved['weights']['trust.weight'].float().norm()) == pytest.approx(
        result['trust']['kept']['trust']['weights_l2'])


def test_the_trust_at_the_start_is_read_after_the_start_is_taken(tmp_path, monkeypatch):
    """#104: a training that goes on from a brain says, as its trust at the start, the trust it took from that brain
    (the same number path) or zero (the other path), and the log says which."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    groups = brain_train.learned_inputs(False)
    old = tiny(torch, groups=groups, number_path='bell')
    with torch.no_grad():
        old.trust.weight.fill_(0.25)
        old.trust.bias.fill_(0.5)
    shared = dict(groups=groups, split='split', rate_hz=1.0, picture='road_type', road_kinds=[],
                  inputs_sha256=brain_train.inputs_sha256(), road_sign_kinds=brain_train.ROAD_SIGN_KINDS)
    bell = start_file(torch, tmp_path / 'bell', old, number_path='bell', **shared)
    lines = []
    result, saved, model = run_training(torch, tmp_path / 'a', monkeypatch, [1.0], init_from=bell, log=lines.append)
    assert result['start']['same_number_path'] is True and result['start']['number_path'] == 'bell'
    assert result['trust']['start']['trust']['weights_l2'] == pytest.approx(0.25 * 128 ** 0.5)
    assert result['trust']['start']['trust']['bias'] == pytest.approx(0.5)
    assert 'weights L2 2.83 -> ' in lines[-1]
    # The same weights saved without the word, a brain of before: the bell's trust starts at zero and the log says so.
    before = start_file(torch, tmp_path / 'class', old, **shared)
    lines.clear()
    result, saved, model = run_training(torch, tmp_path / 'b', monkeypatch, [1.0], init_from=before, log=lines.append)
    assert result['start']['same_number_path'] is False and result['start']['number_path'] == 'class'
    assert result['trust']['start']['trust'] == {'weights_l2': 0.0, 'weights_l1': 0.0, 'bias': 0.0}
    assert any('its number path is another (class): the trust in the number starts again' in line for line in lines)
    assert saved['number_path'] == 'bell'


def test_the_trust_in_the_maps_limit_of_the_other_path_starts_again(tmp_path):
    """#104: trust_map multiplies another thing on the other number path, as trust does: it is not carried over."""
    from nnslr_tools.brain_train import brain_start
    torch = torch_or_skip()
    groups = (*GROUPS, 'map_limit')
    old = tiny(torch, road_kinds=1, groups=groups, map_path=True)
    with torch.no_grad():
        old.trust_map.weight.normal_()
        old.trust_map.bias.fill_(3.0)
        old.trust.bias.fill_(5.0)
    path = start_file(torch, tmp_path, old, groups=groups)
    new = tiny(torch, road_kinds=1, groups=groups, map_path=True, number_path='bell')
    start = brain_start(torch, new, path, source_of(groups, number_path='bell'))
    assert not new.trust_map.weight.any() and not new.trust_map.bias.any()
    assert not new.trust.weight.any() and not new.trust.bias.any()
    assert sorted(start['fresh']) == ['trust.bias', 'trust.weight', 'trust_map.bias', 'trust_map.weight']
    again = tiny(torch, road_kinds=1, groups=groups, map_path=True)
    start = brain_start(torch, again, path, source_of(groups))
    assert torch.equal(again.trust_map.weight, old.trust_map.weight) and float(again.trust_map.bias) == 3.0



# Stand still (#117 step B): a brain whose table starts at 0, taught by the seconds he stood with a picture.

def stood(drive, at=(0, 1, 4, 6)):
    """His dashboard 0 on these frames (brain_targets.drive_targets: STOPPED, no class, no weight of today's), a stop to
    learn for a brain trained to stand."""
    import numpy
    drive['speed'][list(at)], drive['speed_weight'][list(at)] = -1, 0
    drive['stand_weight'] = numpy.zeros(len(drive['partitions']), dtype=numpy.float32)
    drive['stand_weight'][list(at)] = 1


def test_a_brain_trained_to_stand_is_built_on_0_to_200_and_learns_and_is_measured_on_his_stops(tmp_path, monkeypatch):
    torch = torch_or_skip()
    from nnslr_tools.brain_export import load_brain
    from nnslr_tools.brain_net import stand_table
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], change=stood, stand=True)
    assert BUILT[0]['kph'] == stand_table() and saved['stand'] is True and result['stand'] is True
    assert result['kph'] == {'from': 0, 'to': 200, 'step': 1}
    assert load_brain(tmp_path / 'run' / 'brain-last.pt')[0].class_kph[0] == 0
    # Measured on its stops and on the moving frames, by partition: validation has one stop, test one.
    for part, stops, moving in (('validation', 1, 1), ('test', 1, 1)):
        found = result[part]['stand']
        assert (found['stopped'], found['moving']) == (stops, moving)
        assert found['stopped_said_0'] in (0.0, 1.0) and found['moving_said_0'] in (0.0, 1.0)
    # The speed's measure stays on the moving frames alone.
    assert result['validation']['speed']['frames'] == 1


def test_a_brain_of_today_is_built_on_1_to_200_and_has_no_stand_measure(tmp_path, monkeypatch):
    torch = torch_or_skip()
    result, saved, _model = run_training(torch, tmp_path, monkeypatch, [1.0], change=stood)
    assert BUILT[0]['kph'] is None and saved['stand'] is False and result['stand'] is False
    assert result['kph']['from'] == 1 and 'stand' not in result['validation']


def test_stand_still_with_no_stop_in_train_is_refused_before_anything_is_trained(tmp_path, monkeypatch):
    torch = torch_or_skip()
    with pytest.raises(ValueError, match='Stand still is on'):
        run_training(torch, tmp_path, monkeypatch, [1.0], stand=True)
    assert not (tmp_path / 'run' / 'brain-last.pt').exists()


def test_the_measure_of_a_stand_brain_counts_its_0_on_stops_and_on_moving_frames():
    from nnslr_tools.brain_train import measure
    drive = fake_drive(['test'] * 6)
    stood(drive, at=(0, 1))
    found = measure([drive], [said([0, 30, 0, 100, 100, 100])], 'test', stand=True)['stand']
    assert found == {'stopped': 2, 'stopped_said_0': 0.5, 'moving': 4, 'moving_said_0': 0.25}
    assert 'stand' not in measure([drive], [said([0, 30, 0, 100, 100, 100])], 'test')


def test_a_brain_tunes_the_encoder_s_last_stage_at_a_tenth_of_the_learning_rate_only_when_asked(tmp_path, monkeypatch):
    """#165: encoder='last' gives the blocks from TUNED_FROM on their own group of the optimizer, at ENCODER_LR_SCALE of
    the rate; they move, the blocks before do not; checkpoint and result.json say it. The usual 'frozen' moves no weight
    of the encoder."""
    torch = torch_or_skip()
    from nnslr_tools import brain_train
    from nnslr_tools.brain_net import ENCODER_LR_SCALE, TUNED_FROM
    from nnslr_tools.road_type_net import LEARNING_RATE
    groups = []
    real = torch.optim.AdamW

    def adamw(params, **options):
        found = real(params, **options)
        groups[:] = [group['lr'] for group in found.param_groups]
        return found

    monkeypatch.setattr(torch.optim, 'AdamW', adamw)
    start = tiny(torch, groups=brain_train.learned_inputs(False)).state_dict()
    result, saved, model = run_training(torch, tmp_path, monkeypatch, [1.0], encoder='last')
    assert groups == [LEARNING_RATE, LEARNING_RATE * ENCODER_LR_SCALE]
    assert result['encoder'] == saved['encoder'] == {'tuned': 'last', 'from_block': TUNED_FROM,
                                                      'lr': LEARNING_RATE * ENCODER_LR_SCALE}
    moved = {name.split('.')[1] for name, value in saved['weights'].items()
             if name.startswith('backbone.') and not name.endswith('num_batches_tracked')
             and not torch.equal(value.cpu(), start[name])}
    assert moved and all(int(block) >= TUNED_FROM for block in moved)
    result, saved, _model = run_training(torch, tmp_path / 'frozen', monkeypatch, [1.0])
    assert groups == [LEARNING_RATE] and result['encoder']['tuned'] == 'frozen'
    assert all(torch.equal(value.cpu(), start[name]) for name, value in saved['weights'].items() if name.startswith('backbone.'))
    with pytest.raises(ValueError, match='no encoder'):
        run_training(torch, tmp_path / 'blind', monkeypatch, [1.0], encoder='last', picture=False)
