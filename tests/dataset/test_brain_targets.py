"""What Speed review and Sign review become for the training: the answers, what stays out of the loss, the split, the
inputs. numpy comes in only inside the tests: collecting them must leave it out (tests/cli/test_import_isolation.py)."""
import json
import sqlite3

import pytest

NS = 1_000_000_000
ROUTE = '00000001--abcdef0123'


def _np():
    import numpy
    return numpy


def _targets():
    from nnslr_tools import brain_targets
    return brain_targets


def block(start, end, kph):
    return {'start_ns': start * NS, 'end_ns': end * NS, 'kph': kph}


def mark(start, end):
    return {'start_ns': start * NS, 'end_ns': None if end is None else end * NS}


def seconds(*values):
    return (_np().array(values, dtype=_np().float64) * NS).astype(_np().int64)


def test_a_label_is_a_class_of_one_kilometre_and_below_one_there_is_none():
    np, targets = _np(), _targets()
    assert targets.speed_class(1) == 0 and targets.speed_class(100) == 99 and targets.speed_class(200) == 199
    assert targets.speed_class(250) == 199 and targets.speed_class(52.6) == 52
    assert targets.speed_class(0) == -1 and targets.speed_class(0.6) == -1 and targets.speed_class(None) == -1
    assert targets.class_kph(targets.speed_class(123)) == 123
    assert targets.speed_class(np.array([0, 1, 1.4, 50, 300, np.nan])).tolist() == [-1, 0, 0, 49, 199, -1]
    assert targets.class_kph(np.arange(3)).tolist() == [1, 2, 3]
    assert targets.SPEED_CLASSES == 200 and not hasattr(targets, 'GRID_KPH')


def test_the_kph_of_the_classes_come_out_of_a_tensor_too():
    torch = pytest.importorskip('torch')
    assert _targets().class_kph(torch.arange(3)).tolist() == [1, 2, 3]


def test_his_speed_is_the_answer_where_no_block_says_otherwise():
    targets = _targets()
    classes, out = targets.speed_answers(seconds(5, 15, 25, 35), [80, None, 0, 120], [])
    assert list(classes) == [79, -1, -1, 119]
    assert list(out) == [0, targets.NO_SPEED, targets.STOPPED, 0]


def test_a_block_says_the_speed_and_the_moments_around_its_edges_are_out():
    targets = _targets()
    classes, out = targets.speed_answers(seconds(5, 8, 9, 11, 15, 19, 21, 22), [80] * 8, [block(10, 20, 100)])
    assert list(classes) == [79, 79, -1, -1, 99, -1, -1, 79]
    boundary = targets.BOUNDARY
    assert list(out) == [0, 0, boundary, boundary, 0, boundary, boundary, 0]


def test_a_block_with_no_speed_takes_its_moments_out():
    targets = _targets()
    classes, out = targets.speed_answers(seconds(5, 9, 15, 21, 25), [80] * 5, [block(10, 20, None)])
    assert list(classes) == [79, -1, -1, -1, 79]
    assert list(out) == [0, targets.BOUNDARY, targets.BLOCKED_OUT, targets.BOUNDARY, 0]


def test_a_block_of_his_own_speed_is_no_jump_and_neither_is_his_speed_changing():
    targets = _targets()
    classes, out = targets.speed_answers(seconds(9, 11, 19, 21), [100, 100, 100, 100], [block(10, 20, 100)])
    assert list(out) == [0, 0, 0, 0] and list(classes) == [99] * 4
    classes, out = targets.speed_answers(seconds(9, 10, 11), [80, 90, 100], [])
    assert list(out) == [0, 0, 0] and list(classes) == [79, 89, 99]
    # Two blocks of one speed side by side are one, and an edge with no moment on one side of it is no jump.
    _classes, out = targets.speed_answers(seconds(1, 9, 11, 19), [80] * 4, [block(0, 10, 100), block(10, 20, 100)])
    assert list(out) == [0, 0, 0, 0]


def test_a_block_of_naught_is_a_car_that_stands_and_has_no_class():
    targets = _targets()
    classes, out = targets.speed_answers(seconds(5, 15), [80, 80], [block(10, 30, 0)])
    assert list(classes) == [79, -1] and out[1] == targets.STOPPED


def test_where_a_machine_held_the_speed_his_foot_gave_no_answer_but_his_block_still_does():
    targets = _targets()
    held = [False, True, True, True, False]
    classes, out = targets.speed_answers(seconds(5, 15, 25, 35, 45), [80] * 5, [], held)
    assert list(classes) == [79, -1, -1, -1, 79] and list(out) == [0] + [targets.CRUISE] * 3 + [0]
    classes, out = targets.speed_answers(seconds(5, 15, 25, 35, 45), [80] * 5, [block(20, 30, 100)], held)
    assert list(classes) == [79, -1, 99, -1, 79] and list(out) == [0, targets.CRUISE, 0, targets.CRUISE, 0]
    # No speed stays no speed.
    assert list(targets.speed_answers(seconds(5), [None], [], [True])[1]) == [targets.NO_SPEED]
    assert targets.OUT_REASONS[targets.CRUISE] == 'cruise'


def test_a_moment_with_no_time_has_no_answer_from_a_block_either():
    targets = _targets()
    ns = _np().array([-1, 15 * NS], dtype=_np().int64)
    classes, out = targets.speed_answers(ns, [None, 80], [block(0, 20, 100)])
    assert list(classes) == [-1, 99] and list(out) == [targets.NO_SPEED, 0]


def test_no_mark_is_no_answer_at_all():
    target, weight = _targets().works_answers(seconds(5, 50, 500), [], None)
    assert weight.sum() == 0 and target.sum() == 0


def test_inside_a_mark_is_works_also_past_where_the_drive_was_checked():
    target, weight = _targets().works_answers(seconds(20, 30, 40), [mark(10, 50)], None)
    assert list(target) == [1, 1, 1]
    assert list(weight) == [1, 1, 1]


def test_outside_the_marks_is_no_works_only_up_to_where_a_person_looked():
    target, weight = _targets().works_answers(seconds(5, 20, 60, 90, 120), [mark(10, 50)], 100 * NS)
    assert list(target) == [0, 1, 0, 0, 0]
    assert list(weight) == [1, 1, 1, 1, 0]


def test_a_mark_with_no_end_tells_nothing_from_its_start_on():
    target, weight = _targets().works_answers(seconds(5, 20, 60), [mark(10, None)], 100 * NS)
    assert list(target) == [0, 0, 0]
    assert list(weight) == [1, 0, 0]


def test_a_tap_is_only_so_exact():
    _target, weight = _targets().works_answers(seconds(9, 11, 13, 47, 49, 51, 53), [mark(10, 50)], 100 * NS)
    assert list(weight) == [0, 0, 1, 1, 0, 0, 1]


def kind_mark(kind, start, end):
    return {**mark(start, end), 'kind': kind}


def test_each_kind_of_road_is_the_roadworks_of_its_own_marks_and_its_own_check():
    targets = _targets()
    ns = seconds(5, 20, 60, 90)
    road = [kind_mark('narrow', 10, 50), kind_mark('gravel', 0, 100), kind_mark('gone', 0, 100)]
    target, weight = targets.road_answers(ns, road, {'narrow': 70 * NS}, ('narrow', 'country', 'gravel'))
    assert target.shape == weight.shape == (4, 3)
    # Narrow: inside its mark, checked to 70 s.
    assert target[:, 0].tolist() == [0, 1, 0, 0] and weight[:, 0].tolist() == [1, 1, 1, 0]
    # Country: no mark and nobody looked, nothing to say.
    assert not target[:, 1].any() and not weight[:, 1].any()
    # Gravel at the same time as narrow: a road can be both.
    assert target[:, 2].tolist() == [1, 1, 1, 1] and target[1].tolist() == [1, 0, 1]
    # A kind not asked for is not read.
    assert targets.road_answers(ns, road, {}, ())[0].shape == (4, 0)


def test_a_crossing_is_out_of_the_loss_only_half_a_second_around_its_taps_the_other_kinds_two_seconds():
    import numpy as np
    targets = _targets()
    ns = np.array([int(t * NS) for t in np.arange(8, 16.01, 0.25)])
    road = [kind_mark('person_crossing', 10, 13), kind_mark('narrow', 10, 13)]
    target, weight = targets.road_answers(ns, road, {'person_crossing': 20 * NS, 'narrow': 20 * NS},
                                          ('person_crossing', 'narrow'))
    taught = {round(t / NS, 2) for t, w, y in zip(ns, weight[:, 0], target[:, 0]) if w and y}
    # A crossing of 3 s keeps 2 s of yes: 10.5 to 12.5 (0.5 s from each tap is out).
    assert min(taught) == 10.5 and max(taught) == 12.5 and len(taught) == 9
    assert weight[ns == 9.5 * NS, 0][0] == 1 and weight[ns == 9.75 * NS, 0][0] == 0
    # The same mark of another kind keeps nothing: every frame is within 2 s of a tap.
    assert not (weight[:, 1] * target[:, 1]).any()
    assert targets.edge_seconds('vehicle_crossing') == targets.EVENT_EDGE_SECONDS == 0.5
    assert targets.edge_seconds(None) == targets.edge_seconds('narrow') == targets.EDGE_SECONDS == 2


def test_marked_junction_is_a_one_second_pulse_at_brain_rate():
    import numpy as np

    targets = _targets()
    kind = targets.JUNCTION_PASSED
    ns = np.array([int(t * NS) for t in np.arange(8, 13.01, 0.25)])
    marks = [kind_mark(kind, 10.07, 11.07)]
    y, w = targets.road_answers(ns, marks, {}, (kind,))
    assert ns[(y * w)[:, 0] > 0].tolist() == [int(t * NS) for t in (10.25, 10.5, 10.75, 11)]
    assert int(w.sum()) == 4  # Unreviewed moments do not become negative examples.
    _, w_checked = targets.road_answers(ns, marks, {kind: 12 * NS}, (kind,))
    assert w_checked[0, 0] == 1 and w_checked[-1, 0] == 0


def test_the_kinds_of_road_are_read_in_their_order_and_a_file_without_them_has_the_first_ones(tmp_path):
    import sqlite3 as sql
    from nnslr_tools.speed_review import FIRST_ROAD_KINDS, SpeedReviewStore, db_path
    targets = _targets()
    first = tuple(kind for kind, _label in FIRST_ROAD_KINDS)
    assert targets.road_kinds(tmp_path) == first
    SpeedReviewStore(tmp_path)
    connection = sql.connect(db_path(tmp_path))
    connection.execute("INSERT INTO speed_road_kinds (kind, label, position, reviewer, at) VALUES ('cobbles', 'Cobbles', -1, 'a', 'now')")
    connection.commit()
    connection.close()
    assert targets.road_kinds(tmp_path) == ('cobbles', *first)
    # A file of before the kinds of road.
    old = tmp_path / 'old'
    path = db_path(old)
    path.parent.mkdir(parents=True)
    connection = sql.connect(path)
    connection.execute('CREATE TABLE speed_works (route TEXT, start_ns INTEGER, end_ns INTEGER, reviewer TEXT, revision INTEGER)')
    connection.close()
    assert targets.road_kinds(old) == first


def test_the_end_of_works_leaves_the_speed_alone():
    targets = _targets()
    ns = seconds(20, 60)
    classes, _out = targets.speed_answers(ns, [80, 80], [])
    target, _weight = targets.works_answers(ns, [mark(10, 50)], 100 * NS)
    assert list(target) == [1, 0]
    assert list(classes) == [targets.speed_class(80)] * 2



SPLIT = {'cells': {'10,10': 'train', '20,20': 'test', '30,30': 'validation'},
         'partitions': {'old': ['train', 'test']}, 'frame_keys': {'old': ['0/0', '0/1']}}


def at_cell(key, cell):
    from nnslr_tools.road_type_data import PLACE_CELL
    if cell is None:
        return {'key': key, 'latitude': None, 'longitude': None}
    return {'key': key, 'latitude': (cell[0] + .5) * PLACE_CELL[0], 'longitude': (cell[1] + .5) * PLACE_CELL[1]}


def test_a_frozen_drive_keeps_its_split_frame_by_frame():
    frames = [at_cell('0/0', (10, 10)), at_cell('0/1', (20, 20))]
    assert _targets().frame_partitions('old', frames, SPLIT) == ['train', 'test']


def test_a_frozen_drive_with_other_frames_stops_loudly():
    with pytest.raises(ValueError):
        _targets().frame_partitions('old', [at_cell('0/0', (10, 10))], SPLIT)
    with pytest.raises(ValueError):
        _targets().frame_partitions('old', [at_cell('0/0', (10, 10)), at_cell('0/9', (20, 20))], SPLIT)


def test_a_later_drive_goes_by_the_area_of_each_frame():
    frames = [at_cell('0/0', (10, 10)), at_cell('0/1', (20, 20)), at_cell('0/2', (30, 30)),
              at_cell('0/3', (21, 21)), at_cell('0/4', (50, 50))]
    assert _targets().frame_partitions('new', frames, SPLIT) == ['train', 'test', 'validation', 'buffer', 'train']


def test_a_later_drive_without_any_position_is_held_back():
    assert _targets().frame_partitions('new', [at_cell('0/0', None)], SPLIT) == ['buffer']


def site_drive(partitions, cells, marks):
    return {'ns': _np().arange(len(partitions), dtype=_np().int64) * 30 * NS, 'partitions': list(partitions), 'cells': list(cells),
            'marks': marks}


def test_a_site_in_test_has_no_frame_in_train_approach_and_exit_included():
    drive = site_drive(['train', 'train', 'test', 'train', 'train', 'train', 'train', 'train'],
                       [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8)], [mark(60, 90)])
    _targets().keep_sites_whole([drive])
    near = [i for i, t in enumerate(drive['ns']) if 0 * NS <= t < 150 * NS]
    assert all(drive['partitions'][i] != 'train' for i in near)
    assert drive['partitions'][-1] == 'train'


def test_the_same_site_on_another_drive_leaves_train_too():
    held = site_drive(['test'] * 4, [(1, 1), (1, 2), (1, 3), (1, 4)], [mark(30, 60)])
    again = site_drive(['train'] * 4, [(1, 1), (1, 2), (1, 3), (1, 4)], [mark(30, 60)])
    other = site_drive(['train'] * 4, [(9, 1), (9, 2), (9, 3), (9, 4)], [mark(30, 60)])
    _targets().keep_sites_whole([held, again, other])
    assert set(again['partitions']) == {'buffer'}
    assert set(other['partitions']) == {'train'}


def test_a_site_all_in_train_stays():
    drive = site_drive(['train'] * 4, [(1, 1), (1, 2), (1, 3), (1, 4)], [mark(30, 60)])
    _targets().keep_sites_whole([drive])
    assert set(drive['partitions']) == {'train'}


def test_the_rest_of_a_drive_stays_in_the_sequence_and_only_its_loss_is_masked():
    numpy = _np()
    drive = {'partitions': ['train', 'test', 'train'], 'speed_weight': numpy.ones(3, dtype=numpy.float32),
             'works_weight': numpy.array([1, 1, 0], dtype=numpy.float32)}
    speed, works = _targets().loss_weights(drive, 'train')
    assert list(speed) == [1, 0, 1]
    assert list(works) == [1, 0, 0]


def test_a_drive_goes_in_order_in_pieces_covering_every_frame_once():
    chunks = _targets().drive_chunks
    assert chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert chunks(10, 4, 3) == [(0, 3), (3, 7), (7, 10)]
    assert chunks(3, 4) == [(0, 3)]
    assert chunks(0, 4) == []


def test_a_piece_that_learns_has_only_train_frames():
    pieces = _targets().learning_pieces
    names = ['train'] * 5 + ['buffer'] + ['train'] * 3
    assert pieces(names, 4) == [(0, 4, True, True), (4, 5, True, False), (5, 6, False, False), (6, 9, True, False)]
    assert pieces(names, 4, 2) == [(0, 2, True, True), (2, 5, True, False), (5, 6, False, False), (6, 8, True, False),
                                   (8, 9, True, False)]
    assert pieces([], 4) == []


def test_a_held_out_frame_is_in_no_piece_and_the_memory_starts_again_after_it():
    pieces = _targets().learning_pieces
    names = ['train'] * 3 + ['test'] * 2 + ['buffer'] + ['validation'] + ['train'] * 2
    assert pieces(names, 4) == [(0, 3, True, True), (5, 6, False, True), (7, 9, True, True)]
    assert pieces(['test'] * 3, 2) == []


def test_the_memory_starts_again_at_a_cut_inside_a_stretch():
    pieces = _targets().learning_pieces
    assert pieces(['train'] * 6, 4, cuts={2}) == [(0, 2, True, True), (2, 6, True, True)]
    assert pieces(['train'] * 6, 4, cuts={4}) == [(0, 4, True, True), (4, 6, True, True)]


def test_a_gap_in_the_frames_cuts_the_memory():
    targets = _targets()
    assert targets.memory_cuts(seconds(0, 1, 2, 8, 9)) == {3}
    assert targets.memory_cuts(seconds(0, 1, 6)) == set()
    assert targets.memory_cuts(_np().array([0, -1, -1, 9 * NS, 10 * NS])) == {3}


def checked(**changes):
    numpy = _np()
    return {'route': 'r1', 'frames': [{}] * 3, 'partitions': ['train', 'validation', 'test'], 'signs_read': True,
            'reader_current': True, 'speed_weight': numpy.ones(3, dtype=numpy.float32),
            'works_weight': numpy.zeros(3, dtype=numpy.float32), **changes}


def test_the_training_runs_on_drives_read_by_todays_reader():
    _targets().check_drives([checked()])


@pytest.mark.parametrize('change, says', [({'signs_read': False, 'reader_current': False}, 'no reading of the signs'),
                                          ({'reader_current': False}, 'another reader'), ({'frames': []}, 'no frame'),
                                          ({'boxes_read': False}, 'before the boxes of the signs were kept')])
def test_the_training_refuses_what_would_go_wrong_without_a_word(change, says):
    targets = _targets()
    with pytest.raises(ValueError, match=says) as found:
        targets.check_drives([checked(), checked(route='r2', **change)])
    if 'reader' in str(found.value) or 'reading' in str(found.value) or 'boxes' in str(found.value):
        assert 'r2' in str(found.value) and 'r1' not in str(found.value) and targets.READ_COMMAND in str(found.value)


def test_a_sign_read_counts_from_its_second_on_and_never_before():
    numpy = _np()
    readings = [[10.0, [['maximum_speed:100', .9]]], [10.2, [['maximum_speed:100', .9]]], [20.0, [['cancellation', .9]]],
                [20.2, [['cancellation', .9]]], [30.0, [['variable_display:80', .9]]], [30.2, [['variable_display:80', .9]]],
                [31.0, [['other_sign:give_way', .9]]]]
    found, plates, _hours, _wet = _targets().sign_inputs(numpy.array([9.0, 10.0, 11.0, 15.0, 21.0, 31.0, 40.0]), readings)
    assert found[0].sum() == 0
    assert found[1][:2].sum() == 0 and found[1][8] == pytest.approx(100 / 130)
    assert found[2][:3] == pytest.approx([100 / 130, 1, 0])
    assert found[2][7] == 1 and found[3][7] == 0
    assert found[3][6] == 0 and found[4][6] == 1
    assert found[5][:3] == pytest.approx([80 / 130, 1, 1]) and found[5][6] == 0
    assert (plates[:, -1] == 1).all()


def test_every_other_sign_reaches_the_brain_once_confirmed():
    numpy = _np()
    targets = _targets()
    from nnslr_tools.sign_types import SIGN_TYPES
    assert targets.BRAIN_INPUTS.ROAD_SIGNS == SIGN_TYPES  # all of them, none picked out
    # A kind is only ever added at the end: a brain of before keeps its numbers (brain_sizes, #103).
    assert SIGN_TYPES[48] == 'road_user_other' and SIGN_TYPES[49:] == ('merging_traffic',)
    assert targets.brain_sizes({})['road_signs'] == 98 and targets.brain_sizes({'road_sign_kinds': 50})['road_signs'] == 100
    assert targets.brain_sizes() == targets.INPUT_SIZES
    stop = 2 * SIGN_TYPES.index('stop')
    readings = [[10.0, [['other_sign:stop', .9]]], [10.2, [['other_sign:stop', .9]]], [30.0, [['other_sign:give_way', .9]]]]
    rows = targets.road_sign_inputs(numpy.array([9.0, 10.0, 10.2, 20.0, 31.0]), readings)
    assert rows[0].sum() == 0 and rows[1].sum() == 0  # one reading is not confirmed
    assert rows[2][stop:stop + 2] == pytest.approx([1, 0])
    assert rows[3][stop + 1] > rows[2][stop + 1]
    give_way = 2 * SIGN_TYPES.index('give_way')
    assert rows[4][give_way] == 0  # read once only
    assert targets.road_sign_inputs(numpy.array([1.0]), None).sum() == 0


def test_a_drive_not_read_yet_has_its_signs_unknown():
    numpy = _np()
    signs, plates, _hours, _wet = _targets().sign_inputs(numpy.array([1.0, 2.0]), None)
    assert signs.sum() == 0 and (plates[:, -1] == 1).all() and plates.sum() == 2


def test_the_boxes_of_the_signs_reach_the_brain_from_the_record_of_the_drive():
    numpy = _np()
    targets = _targets()
    frames = [{'segment': 0, 'index': second, 'seconds': second} for second in (9.75, 10.0, 10.25, 10.5)]
    ns = (numpy.array([frame['seconds'] for frame in frames]) * NS).astype(numpy.int64)
    readings = [[10.0, [['maximum_speed:80', .9], ['other_sign:give_way', .9]]], [10.25, [['maximum_speed:80', .9]]]]
    boxes = [[[1008.0, 190.0, 1050.0, 232.0], [84.0, 304.0, 168.0, 380.0]], [[1100.0, 180.0, 1150.0, 230.0]]]
    found = targets.drive_inputs(frames, ns, {}, readings, None, boxes)['sign_boxes']
    cells = found[:, :-2].reshape(4, 2, 8, 3)
    assert not found[0].any()  # before the first sign
    assert cells[1, 0, 6] == pytest.approx([42 / 1344, 42 / 760, 211 / 760]) and cells[1, 1, 0] == pytest.approx([84 / 1344, 76 / 760, 342 / 760])
    assert cells[2, 0, 6] == pytest.approx([50 / 1344, 50 / 760, 205 / 760]) and not cells[2, 1].any()  # the give way is gone
    assert not cells[3].any() and found[3, -2] == 1 and found[3, -1] > 0  # no reading at 10.5: no sign there, the age runs
    # a drive read before the boxes were kept: nothing, and the training refuses it (check_drives)
    assert not targets.drive_inputs(frames, ns, {}, readings, None)['sign_boxes'].any()


def inputs_of(ns, series, readings=None, gps=()):
    frames = [{'segment': 0, 'index': int(t // NS)} for t in ns]
    return _targets().drive_inputs(frames, ns, {'series': series, 'gps': gps}, readings, None)


def test_the_map_limit_is_the_one_the_comma_had_and_none_where_it_was_not_valid():
    """#85, 14 Nov 2026: the group map_limit, made for every drive and learned only by a brain asked for it (OPTIONAL)."""
    targets, numpy = _targets(), _np()
    scale = targets.BRAIN_INPUTS.SIGN_KPH_SCALE
    series = {'map_limit': [[2 * NS, 80.0], [25 * NS, 50.0]], 'map_valid': [[2 * NS, True], [15 * NS, False], [25 * NS, True]]}
    found = inputs_of(seconds(1, 10, 20, 30), series)['map_limit']
    assert numpy.allclose(found, [[0, 0], [80 / scale, 1], [0, 0], [50 / scale, 1]])
    assert not inputs_of(seconds(1, 10), {})['map_limit'].any()  # a drive whose logs have no map
    assert targets.OPTIONAL == ('map_limit',) and 'map_limit' not in targets.LEFT_OUT


def test_no_input_of_a_frame_knows_what_comes_after_it():
    numpy = _np()
    ns = seconds(10, 20, 30)
    past = {'gas': [[1 * NS, False], [9 * NS, True], [10 * NS, False]], 'brake': [[1 * NS, False]],
            'v_ego': [[1 * NS, 50.0]], 'lead_d': [[1 * NS, 40.0]], 'lead_v': [[1 * NS, 50.0]]}
    future = {name: [*points, [21 * NS, points[-1][1] if name == 'brake' else 99.0]] for name, points in past.items()}
    future['gas'] = [*past['gas'], [21 * NS, True]]
    future['brake'] = [*past['brake'], [21 * NS, True]]
    readings = [[5.0, [['maximum_speed:80', .9]]], [5.2, [['maximum_speed:80', .9]]]]
    later = [*readings, [21.0, [['maximum_speed:120', .9]]]]
    fixes = [[5 * NS, 47.0, 8.0, 1_750_000_000_000]]
    before, after = inputs_of(ns, past, readings, fixes), inputs_of(ns, future, later, [*fixes, [21 * NS, 47.0, 8.0, 1_760_000_000_000]])
    for name in before:
        assert numpy.array_equal(before[name][:2], after[name][:2]), name
        assert before[name].shape[1] == _targets().INPUT_SIZES[name]
    assert not numpy.array_equal(before['signs'][2], after['signs'][2])


def test_gas_pressed_in_the_last_second_counts_and_unknown_is_not_released():
    ns = seconds(10, 20)
    pedals = inputs_of(ns, {'gas': [[1 * NS, False], [9 * NS + 500_000_000, True], [10 * NS - 1, False]],
                            'brake': [[1 * NS, False]]})['pedals']
    assert list(pedals[0]) == [1, 0, 1]
    assert list(pedals[1]) == [0, 0, 1]
    assert list(inputs_of(ns, {})['pedals'][0]) == [0, 0, 0]


def test_the_lead_and_the_speed_are_unknown_until_they_are_known():
    ns = seconds(5, 15)
    found = inputs_of(ns, {'lead_d': [[1 * NS, None], [10 * NS, 300.0]], 'lead_v': [[1 * NS, None], [10 * NS, 65.0]],
                           'v_ego': [[10 * NS, 36.0]]})
    assert list(found['lead'][0]) == [0, 0, 0]
    assert list(found['lead'][1]) == pytest.approx([2, .5, 1])
    assert found['speed'][0][1] == 0 and found['speed'][1][1] == 1


def test_a_country_outside_the_list_is_one_of_its_own(monkeypatch):
    targets = _targets()
    monkeypatch.setattr(targets, 'frame_country', lambda latitude, _longitude, _root: {1.0: 'CH', 2.0: 'SM'}.get(latitude))
    gps = [[1 * NS, 1.0, 8.0, 1000], [2 * NS, 2.0, 8.0, 2000], [3 * NS, 3.0, 8.0, 3000]]
    frames = [{'segment': 0, 'index': second} for second in (1, 2, 3)]
    found = targets.drive_inputs(frames, seconds(1, 2, 3), {'series': {}, 'gps': gps}, None, None)['country']
    assert found[0][targets.COUNTRIES.index('CH')] == 1
    assert found[1][-1] == 1 and found[2][-1] == 1
    assert found.sum() == 3


def test_a_frame_has_the_country_of_its_last_fix_and_never_of_a_later_one(monkeypatch):
    numpy, targets = _np(), _targets()
    monkeypatch.setattr(targets, 'frame_country', lambda latitude, _longitude, _root: {1.0: 'DE', 2.0: 'CH'}[latitude])
    gps = [[10 * NS, 1.0, 8.0, 1000], [20 * NS, 2.0, 8.0, 2000]]
    assert targets.countries_so_far(gps, seconds(5, 10, 19, 20, 30), None) == [None, 'DE', 'DE', 'CH', 'CH']
    assert targets.countries_so_far(gps, numpy.array([-1]), None) == [None]
    assert targets.countries_so_far([], seconds(5), None) == [None]


def test_before_the_first_fix_neither_the_country_nor_the_hour_is_known():
    targets = _targets()
    found = inputs_of(seconds(5, 11), {}, gps=[[10 * NS, 47.0, 8.0, 1_750_000_000_000]])
    assert found['country'][0][-1] == 1 and not found['hour'][0].any()
    assert found['country'][1][targets.COUNTRIES.index('CH')] == 1 and found['hour'][1][2] == 1


def test_the_gps_clock_runs_on_from_its_last_fix_and_says_nothing_before_the_first():
    numpy = _np()
    gps = [[10 * NS, 47.0, 8.0, 1_000_000], [20 * NS, 47.0, 8.0, None], [30 * NS, 47.0, 8.0, 1_020_000]]
    assert _targets().unix_at(gps, numpy.array([5 * NS, 10 * NS, 25 * NS, 31 * NS, -1])) == [None, 1000, 1015, 1021, None]


def test_the_hour_of_a_frame_is_the_local_one_from_the_gps_clock():
    ns = seconds(10, 20)
    summer_noon_utc = 1_751_371_200_000  # 1 July 2025 12:00 UTC
    hour = inputs_of(ns, {}, gps=[[15 * NS, 47.0, 8.0, summer_noon_utc]])['hour']
    assert list(hour[0]) == [0, 0, 0]
    assert hour[1][2] == 1
    assert hour[1][0] == pytest.approx(-.5, abs=.01)  # 14:05 on the circle


def test_engaged_the_pedals_the_speed_and_the_sign_distance_are_made_and_never_learned():
    """openpilot on or off only confused the network (7 Nov 2026), and with his pedals and the car's speed in, the brain
    followed his speed on the road (10 Nov 2026); no metres worked out by a formula go into the brain, which gets the boxes
    of the signs instead (12 Nov 2026): the groups are still made as on the car, no brain learns them. A brain of before
    keeps packing every group it took."""
    numpy = _np()
    targets = _targets()
    # country and hour: #81; sign_boxes: #110, sign_slots in its place
    assert targets.LEFT_OUT == ('engaged', 'pedals', 'speed', 'sign_distance', 'country', 'hour', 'sign_boxes')
    assert set(targets.LEFT_OUT) <= set(targets.INPUT_SIZES) and 'sign_slots' not in targets.LEFT_OUT
    made = inputs_of(seconds(10, 20), {})
    assert set(made) == set(targets.INPUT_SIZES) and made['sign_distance'].shape == (2, 2) and made['sign_boxes'].shape == (2, 50)
    assert made['sign_slots'].shape == (2, 16 * 9 + 2)
    inputs = {name: numpy.zeros((2, size), dtype=numpy.float32) for name, size in targets.INPUT_SIZES.items()}
    learned = tuple(name for name in targets.INPUT_SIZES if name not in targets.LEFT_OUT)
    assert targets.pack_inputs(inputs, learned).shape == (2, sum(targets.INPUT_SIZES[name] for name in learned))
    assert targets.pack_inputs(inputs, tuple(targets.INPUT_SIZES)).shape == (2, sum(targets.INPUT_SIZES.values()))


def write_drive(root, route, frames):
    """frames: [(segment, index)], each with a picture and a decoded frame index of index * 20."""
    for segment in {segment for segment, _index in frames}:
        folder = root / 'derived' / 'frames' / route / str(segment)
        folder.mkdir(parents=True, exist_ok=True)
        lines = [{'segment_index': s, 'output_index': i, 'decoded_frame_index': i * 20} for s, i in frames if s == segment]
        (folder / 'frames.jsonl').write_text('\n'.join(json.dumps(line) for line in lines) + '\n', encoding='utf-8')
        for _s, i in [(s, i) for s, i in frames if s == segment]:
            (folder / f'frame_{i:08d}.png').write_bytes(b'x')


def label_db(root, blocks=(), works=(), checked=(), road=(), road_checked=()):
    from nnslr_tools.speed_review import SpeedReviewStore, db_path
    SpeedReviewStore(root)
    connection = sqlite3.connect(db_path(root))
    for route, kind, start, end, *who in road:
        connection.execute('INSERT INTO speed_road (route, kind, start_ns, end_ns, reviewer, revision) VALUES (?, ?, ?, ?, ?, ?)',
                           (route, kind, start, end, who[0] if who else 'a', 1))
    for route, kind, end in road_checked:
        connection.execute('INSERT INTO speed_road_checked (route, kind, end_ns, reviewer, revision) VALUES (?, ?, ?, ?, ?)',
                           (route, kind, end, 'a', 1))
    for route, start, end, kph in blocks:
        connection.execute('INSERT INTO speed_blocks (route, start_ns, end_ns, kph, note, reviewer, revision) '
                           'VALUES (?, ?, ?, ?, ?, ?, ?)', (route, start, end, kph, '', 'a', 1))
    for route, start, end in works:
        connection.execute('INSERT INTO speed_works (route, start_ns, end_ns, reviewer, revision) VALUES (?, ?, ?, ?, ?)',
                           (route, start, end, 'a', 1))
    for route, end in checked:
        connection.execute('INSERT INTO speed_works_checked (route, end_ns, reviewer, revision) VALUES (?, ?, ?, ?)', (route, end, 'a', 1))
    connection.commit()
    connection.close()


def encoded(seconds, missing=()):
    """The encode index of one segment, an exposure every decoded frame (20 a second), without the decoded frames missing."""
    ids = [i for i in range(seconds * 20) if i not in missing]
    return {'0': {'sof': [i * NS // 20 for i in ids], 'ids': ids}}


def test_a_block_set_on_top_of_another_clips_it_and_the_answers_follow(tmp_path):
    from nnslr_tools.speed_review import SpeedReviewStore
    targets = _targets()
    store = SpeedReviewStore(tmp_path)
    revision = store.set_block(ROUTE, 0, 100 * NS, 120, '', 0, 'a')
    store.set_block(ROUTE, 10 * NS, 20 * NS, None, '', revision, 'a')
    classes, out = targets.speed_answers(seconds(5, 15, 40), [80] * 3, targets.read_labels(tmp_path)[ROUTE]['blocks'])
    assert list(classes) == [119, -1, 119] and out[1] == targets.BLOCKED_OUT


def test_from_the_database_to_the_answers_of_a_drive(tmp_path, monkeypatch):
    targets = _targets()
    borders = []
    monkeypatch.setattr(targets, 'frame_country', lambda _latitude, _longitude, root: borders.append(root) or 'CH')
    frames = [(0, i) for i in range(40)]
    write_drive(tmp_path, ROUTE, frames)
    for second in (22, 30):
        (tmp_path / 'derived' / 'frames' / ROUTE / '0' / f'frame_{second:08d}.png').unlink()
    label_db(tmp_path, blocks=[(ROUTE, 10 * NS, 20 * NS, 100), (ROUTE, 25 * NS, 28 * NS, None)],
             works=[(ROUTE, 5 * NS, 15 * NS)], checked=[(ROUTE, 25 * NS)],
             road=[(ROUTE, 'narrow', 5 * NS, 15 * NS), (ROUTE, 'gravel', 10 * NS, None)],
             road_checked=[(ROUTE, 'narrow', 25 * NS)])
    # His speed from the third second on: vEgo + 3 km/h on a Peugeot log without its own vEgoCluster, 80 on the dashboard.
    # openpilot held the speed from 32 to 34 s: not his foot.
    merged = {'frames': encoded(40, missing={23 * 20}),
              'series': {'v_ego': [[3 * NS, 77.0]], 'long_active': [[32 * NS, True], [34 * NS, False]]},
              'meta': {'car': {'fingerprint': 'PSA_PEUGEOT_3008'}}, 'span': [0, 40 * NS],
              'gps': [[1 * NS, 47.0, 8.0, 1_750_000_000_000]]}
    split = {'cells': {}, 'partitions': {}, 'frame_keys': {}}
    labels = targets.read_labels(tmp_path)
    assert labels[ROUTE]['checked_ns'] == 25 * NS and len(labels[ROUTE]['blocks']) == 2
    assert labels[ROUTE]['road_checked'] == {'narrow': 25 * NS} and len(labels[ROUTE]['road']) == 2
    drive = targets.drive_targets(tmp_path, ROUTE, labels[ROUTE], merged, split, kinds=('narrow', 'gravel'))
    assert [frame['key'] for frame in drive['frames']][:2] == ['0/0', '0/1']
    # The kinds of road, a column each, answered as the roadworks; a frame with no picture teaches none of them.
    assert drive['road_kinds'] == ['narrow', 'gravel'] and drive['road'].shape == drive['road_weight'].shape == (40, 2)
    assert drive['road'][10].tolist() == [1, 0] and drive['road_weight'][10].tolist() == [1, 0]
    assert drive['road'][20, 0] == 0 and drive['road_weight'][20, 0] == 1 and drive['road_weight'][22, 0] == 0
    assert drive['road_weight'][30, 0] == 0 and not drive['road_weight'][:, 1].any()
    assert list(drive['speed_out'][:3]) == [targets.NO_SPEED] * 3
    assert drive['speed'][5] == 79 and drive['speed'][15] == 99 and drive['speed'][35] == 79
    assert drive['speed_out'][8] == 0 and drive['speed_out'][9] == drive['speed_out'][10] == targets.BOUNDARY
    assert drive['speed_out'][26] == targets.BLOCKED_OUT
    assert drive['speed_out'][30] == targets.NO_FRAME
    assert drive['speed_out'][32] == drive['speed_out'][33] == targets.CRUISE and drive['speed'][32] == -1
    assert drive['speed_out'][34] == 0 and drive['speed_weight'][33] == 0
    assert drive['blocked'][15] and not drive['blocked'][26] and not drive['blocked'][5]
    assert drive['works'][10] == 1 and drive['works_weight'][10] == 1
    assert drive['works'][20] == 0 and drive['works_weight'][20] == 1
    assert drive['works_weight'][30] == 0
    # A frame with no picture or no time teaches nothing.
    assert drive['speed_out'][22] == drive['speed_out'][23] == targets.NO_FRAME
    assert drive['works_weight'][22] == drive['works_weight'][23] == 0 and drive['works_weight'][21] == 1
    assert borders == [tmp_path]
    assert drive['partitions'] == ['buffer'] * 40
    # The car's speed of the measure is the dashboard's, in the labels' units; the speed input stays vEgo, as the car
    # gives it.
    assert {kph for kph in drive['own_kph'].tolist() if kph == kph} == {80.0} and drive['ns'][23] == -1
    assert drive['inputs']['speed'][10].tolist() == _np().float32(targets.BRAIN_INPUTS.speed_row(77 / 3.6)).tolist()
    # Seconds with his speed and no picture: 22 and 30 without one, 23 without its time.
    assert drive['no_picture_s'] == 3
    found = targets.summary([drive])
    assert found['drives'][0]['works_in'] == drive['works'][drive['works_weight'] > 0].sum()
    assert found['partitions']['buffer']['speed'] == found['drives'][0]['speed']
    assert found['drives'][0]['blocks'] == 2 and found['drives'][0]['out']['left_out'] == 3
    assert found['road_kinds'] == ['narrow', 'gravel'] and set(found['drives'][0]['road']) == {'narrow'}
    narrow = found['partitions']['buffer']['road']['narrow']
    assert narrow['in'] == int(drive['road'][drive['road_weight'][:, 0] > 0, 0].sum()) and narrow['out'] > 0
    assert found['drives'][0]['out']['cruise'] == 2
    text = targets.summary_text(found)
    assert 'signs NOT read' in text and '3 seconds with a speed and no picture' in text and '2 blocks' in text
    assert drive['cuts'] == set() and drive['reader'] is None
    found['drives'][0].update(signs_read=True, reader_current=False)
    assert 'signs read by ANOTHER reader' in targets.summary_text(found)


def road_type_lines(root, route, types, corrections=()):
    """The map's road type of each second of segment 0 (None: the map does not know) and a person's corrections over it:
    [(from second, to second, road type or None)]."""
    folder = root / 'derived' / 'road_types'
    folder.mkdir(parents=True, exist_ok=True)
    lines = [{'frame_key': f'0/{second}', 'segment_index': 0, 'output_index': second, 'road_type': kind}
             for second, kind in enumerate(types)]
    (folder / f'{route}.jsonl').write_text('\n'.join(json.dumps(line) for line in lines) + '\n', encoding='utf-8')
    if corrections:
        folder = root / 'annotations' / 'road_types'
        folder.mkdir(parents=True, exist_ok=True)
        rows = [{'from': f'0/{start}', 'to': f'0/{end}', 'road_type': kind, 'reviewer': 'a', 'at': 'x'}
                for start, end, kind in corrections]
        (folder / f'{route}.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')


def test_with_the_road_types_only_the_seconds_with_one_answer_and_a_person_s_type_wins(tmp_path):
    from nnslr_tools.road_types import ROAD_TYPES
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(40)])
    label_db(tmp_path, works=[(ROUTE, 5 * NS, 15 * NS)], checked=[(ROUTE, 39 * NS)])
    road_type_lines(tmp_path, ROUTE, ['town'] * 20 + [None] * 10 + ['motorway'] * 10,
                    corrections=[(25, 27, 'rural'), (35, 36, None)])
    merged = {'frames': encoded(40), 'series': {'v_ego': [[3 * NS, 77.0]]}, 'meta': {}, 'span': [0, 40 * NS]}
    split = {'cells': {}, 'partitions': {}, 'frame_keys': {}}
    labels = targets.read_labels(tmp_path)[ROUTE]
    drive = targets.drive_targets(tmp_path, ROUTE, labels, merged, split, inputs=False, types=True)
    assert drive['types'] is True
    assert drive['road_type'][5] == ROAD_TYPES.index('town') and not drive['typed_by_person'][5]
    assert drive['road_type'][26] == ROAD_TYPES.index('rural') and drive['typed_by_person'][26]
    assert drive['road_type'][32] == ROAD_TYPES.index('motorway') and drive['type_weight'][32] == 1
    # The map does not know, or a person cannot tell: the second answers nothing, the speed included.
    for second in (21, 35):
        assert drive['road_type'][second] == -1 and drive['type_weight'][second] == 0
        assert drive['speed_out'][second] == targets.NO_TYPE and drive['speed'][second] == -1
        assert drive['speed_weight'][second] == 0 and drive['works_weight'][second] == 0
    assert drive['speed_out'][1] == targets.NO_SPEED and drive['speed_out'][10] == 0 and drive['works_weight'][10] == 1
    found = targets.summary([drive])
    assert found['types'] is True and found['road_types'] == list(ROAD_TYPES)
    assert found['partitions']['buffer']['types']['town'] == 20 and found['partitions']['buffer']['types']['rural'] == 3
    assert found['drives'][0]['typed_s'] == 40 - 10 + 3 - 2 and found['drives'][0]['typed_by_person_s'] == 3
    assert found['drives'][0]['out']['no_road_type'] == 7 + 2
    assert 'road types in buffer: town 20' in targets.summary_text(found)
    # Without the road types they are read all the same, and every second keeps its speed.
    plain = targets.drive_targets(tmp_path, ROUTE, labels, merged, split, inputs=False)
    assert plain['types'] is False and plain['speed_out'][21] == 0 and plain['speed'][21] == drive['speed'][19]
    assert (plain['road_type'] == drive['road_type']).all()


def test_a_crossing_is_a_kind_of_road_and_a_drive_has_no_road_users_answers_any_more(tmp_path):
    """A person or a vehicle crossing our path (#112) is answered from its marks as every kind of road, in the order of
    the kinds, after those of before; the answers of the road users' detector and rule (12 to 17 Nov 2026) are gone."""
    from nnslr_tools.speed_review import EVENT_KINDS
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(40)])
    label_db(tmp_path, road=[(ROUTE, 'person_crossing', 10 * NS, 20 * NS)], road_checked=[(ROUTE, 'person_crossing', 30 * NS)])
    kinds = targets.road_kinds(tmp_path)
    assert kinds[-len(EVENT_KINDS):] == EVENT_KINDS
    assert kinds[:2] == ('narrow', 'country') and EVENT_KINDS[:2] == ('person_crossing', 'vehicle_crossing')
    merged = {'frames': encoded(40), 'series': {'v_ego': [[3 * NS, 77.0]]}, 'meta': {}, 'span': [0, 40 * NS]}
    split = {'cells': {}, 'partitions': {}, 'frame_keys': {}}
    drive = targets.drive_targets(tmp_path, ROUTE, targets.read_labels(tmp_path)[ROUTE], merged, split, inputs=False,
                                  kinds=kinds)
    person, vehicle = kinds.index('person_crossing'), kinds.index('vehicle_crossing')
    assert drive['road'][15, person] == 1 and drive['road_weight'][15, person] == 1
    assert drive['road'][25, person] == 0 and drive['road_weight'][25, person] == 1
    assert drive['road_weight'][35, person] == 0 and not drive['road_weight'][:, vehicle].any()
    assert not [key for key in drive if key.startswith('users')]
    found = targets.summary([drive])
    assert 'users' not in found and 'user_kinds' not in found and 'person_crossing' in found['drives'][0]['road']
    assert 'road users' not in targets.summary_text(found)
    assert not hasattr(targets, 'users_answers') and not hasattr(targets, 'users_counts')


def test_a_drive_the_map_was_never_asked_about_has_no_road_type(tmp_path):
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(10)])
    found, person = targets.type_answers(tmp_path, ROUTE, [{'segment': 0, 'index': i} for i in range(10)])
    assert (found == -1).all() and not person.any()


def test_reading_the_labels_changes_nothing(tmp_path):
    from nnslr_tools.speed_review import db_path
    label_db(tmp_path, works=[(ROUTE, 1, 2)])
    before = db_path(tmp_path).read_bytes()
    assert _targets().read_labels(tmp_path)[ROUTE]['works'][0]['start_ns'] == 1
    assert db_path(tmp_path).read_bytes() == before


def test_a_database_of_before_the_blocks_still_reads(tmp_path):
    from nnslr_tools.speed_review import db_path
    path = db_path(tmp_path)
    path.parent.mkdir(parents=True)
    connection = sqlite3.connect(path)
    connection.execute('CREATE TABLE speed_works (route TEXT, start_ns INTEGER, end_ns INTEGER, reviewer TEXT, revision INTEGER)')
    connection.execute('INSERT INTO speed_works VALUES (?, 1, 2, ?, 1)', (ROUTE, 'a'))
    connection.commit()
    connection.close()
    assert _targets().read_labels(tmp_path) == {ROUTE: {'blocks': [], 'works': [{'route': ROUTE, 'start_ns': 1, 'end_ns': 2,
                                                                                    'reviewer': 'a', 'revision': 1}],
                                                        'checked_ns': None, 'road': [], 'road_checked': {}}}
    assert _targets().read_labels(tmp_path / 'nothing') == {}


# A drive the brain learns from: openpilot passive in every carParams and never engaged (speed_review.dashcam_drive).
DASHCAM = {'meta': {'car': {'brand': 'psa', 'dashcam_only': False, 'passive': True}}, 'coverage': {'engaged': 0}}


def scanned(root, route, summary=None):
    from nnslr_tools import drive_review
    path = drive_review.db_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    for statement in drive_review.SCHEMA_STATEMENTS:
        connection.execute(statement)
    summary = {'t0_ns': 0, 'span_ns': [0, 40 * NS], **DASHCAM} if summary is None else summary
    connection.execute("INSERT INTO scans (route, state, summary) VALUES (?, 'done', ?)", (route, json.dumps(summary)))
    connection.commit()
    connection.close()


def frozen(root, partitions=(), frame_keys=()):
    folder = root / 'splits'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'speed-brain-split.json').write_text(json.dumps({'sha256': 'x', 'cells': {}, 'partitions': dict(partitions)}))
    (folder / 'speed-brain-frames.json').write_text(json.dumps({'split_sha256': 'x', 'frames': dict(frame_keys)}))


def test_the_drives_are_those_scanned_with_their_frames_with_a_block_or_not(tmp_path):
    targets = _targets()
    other, unfinished, bare = '00000002--abcdef0123', '00000003--abcdef0123', '00000004--abcdef0123'
    for route in (ROUTE, other, unfinished):
        write_drive(tmp_path, route, [(0, i) for i in range(3)])
    scanned(tmp_path, ROUTE)
    scanned(tmp_path, other)
    scanned(tmp_path, unfinished, {'t0_ns': 0, 'span_ns': [0, None], **DASHCAM})
    scanned(tmp_path, bare)
    assert targets.training_routes(tmp_path) == [ROUTE, other]
    assert targets.training_routes(tmp_path / 'nothing') == []
    # Labels of a drive with no frames: said, and left out.
    label_db(tmp_path, blocks=[(bare, 0, NS, 50)])
    frozen(tmp_path, partitions={other: ['train', 'train']}, frame_keys={other: ['0/0', '0/1']})
    said = []
    merged = {'frames': encoded(3), 'series': {'v_ego': [[0, 50.0]]}, 'span': [0, 3 * NS], 'gps': []}
    drives = targets.dataset(tmp_path, lambda route: merged, log=said.append)
    # A drive with no block is a drive; one of the frozen split with other frames is left out with a word.
    assert [drive['route'] for drive in drives] == [ROUTE]
    assert drives[0]['speed'].tolist() == [49, 49, 49] and drives[0]['blocks'] == []
    assert any(other in line and 'frames changed' in line and 'left out' in line for line in said)
    assert any(bare in line and 'left out' in line for line in said)
    assert targets.dataset(tmp_path, lambda route: None, routes=[ROUTE], log=said.append) == []
    assert said[-1] == f'{ROUTE}: no scan, left out'


def test_the_brain_learns_only_from_dashcam_drives_and_says_why_it_leaves_the_others_out(tmp_path):
    targets = _targets()
    engaged, unknown, old, older, steered = (f'0000000{i}--abcdef0123' for i in range(5, 10))
    for route in (ROUTE, engaged, unknown, old, older, steered):
        write_drive(tmp_path, route, [(0, i) for i in range(3)])
    scanned(tmp_path, ROUTE)
    # sunnypilot on: passive False, or engaged once.
    scanned(tmp_path, engaged, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {'car': {'passive': True}},
                                'coverage': {'engaged': 3.5}})
    # No carParams: not a dashcam drive.
    scanned(tmp_path, unknown, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {}})
    # An extract before carParams.passive: dashcamOnly says it.
    scanned(tmp_path, old, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {'car': {'dashcam_only': True}}})
    scanned(tmp_path, older, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {'car': {'dashcam_only': False}}})
    scanned(tmp_path, steered)
    left_out = {}
    assert targets.training_routes(tmp_path, left_out) == [ROUTE, old, steered]
    assert sorted(left_out) == [engaged, unknown, older] and all('sunnypilot was on' in why for why in left_out.values())
    frozen(tmp_path)
    said = []
    plain = {'frames': encoded(3), 'series': {'v_ego': [[0, 50.0]]}, 'span': [0, 3 * NS], 'gps': []}
    # MADS steered though the summary says passive: the logs win.
    madsed = {**plain, 'series': {**plain['series'], 'mads_active': [[0, False], [NS, True]]}}
    drives = targets.dataset(tmp_path, lambda route: madsed if route == steered else plain, log=said.append)
    assert [drive['route'] for drive in drives] == [ROUTE, old]
    assert f'{steered}: openpilot drove (mads_active on), left out' in said
    assert all(any(route in line and 'sunnypilot was on' in line for line in said) for route in (engaged, unknown, older))


def test_a_dashcam_drive_of_another_car_is_learnt_as_one_of_ours(tmp_path):
    """A drive downloaded from comma connect (raw/connect/<route>.json) goes into the brain when it is a dashcam drive,
    and stays out when sunnypilot was on, like a drive of ours (Cristian, 12 Nov 2026)."""
    targets = _targets()
    on = '00000004--abcdef0123'
    for route in (ROUTE, on):
        write_drive(tmp_path, route, [(0, i) for i in range(3)])
        (tmp_path / 'raw' / 'connect').mkdir(parents=True, exist_ok=True)
        (tmp_path / 'raw' / 'connect' / f'{route}.json').write_text(json.dumps({'route': route}))
    scanned(tmp_path, ROUTE)
    scanned(tmp_path, on, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {'car': {'passive': False}}})
    left_out = {}
    assert targets.training_routes(tmp_path, left_out) == [ROUTE]
    assert left_out == {on: targets.SUNNYPILOT_ON}

def test_every_dashcam_drive_is_learnt_each_whole_with_nothing_to_mark(tmp_path):
    """The switch "OK for brain training" went on the evening of 9 Nov 2026: every dashcam drive is learnt, whole, with
    or without a review, even with the switch's old tables in the file; the log and the page count them and their hours,
    and the drives with sunnypilot on, left out whole."""
    from nnslr_tools.speed_review import SpeedReviewStore
    targets = _targets()
    unreviewed, on = '00000002--abcdef0123', '00000004--abcdef0123'
    for route in (ROUTE, unreviewed, on):
        write_drive(tmp_path, route, [(0, i) for i in range(3)])
    scanned(tmp_path, ROUTE, {'t0_ns': 0, 'span_ns': [0, 1800 * NS], **DASHCAM})
    scanned(tmp_path, unreviewed)
    scanned(tmp_path, on, {'t0_ns': 0, 'span_ns': [0, 40 * NS], 'meta': {'car': {'passive': False}}})
    SpeedReviewStore(tmp_path)
    left_out = {}
    assert targets.training_routes(tmp_path, left_out) == [ROUTE, unreviewed]
    assert left_out == {on: targets.SUNNYPILOT_ON}
    counts = targets.training_counts(tmp_path)
    assert counts == {'drives': 2, 'hours': 0.51, 'sunnypilot_on': 1}
    assert targets.training_counts_text(counts) == ('Dashcam drives: 2, 0.5 h; 1 drive with sunnypilot on, '
                                                    'left out whole.')
    frozen(tmp_path)
    said = []
    plain = {'frames': encoded(3), 'series': {'v_ego': [[0, 50.0]]}, 'span': [0, 3 * NS], 'gps': []}
    drives = targets.dataset(tmp_path, lambda route: plain, log=said.append)
    assert [drive['route'] for drive in drives] == [ROUTE, unreviewed]
    assert said == [f'{on}: {targets.SUNNYPILOT_ON}, left out']


def test_assisted_drive_learns_automatic_or_corrected_intervals_in_one_frozen_partition(tmp_path):
    from nnslr_tools import drive_review, interventions, speed_review
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(50)])
    info = {'t0_ns': 0, 'span_ns': [0, 50 * NS], 'civil_ms': interventions.RECORD_FROM_MS, 'meta': {'car': {'passive': False}}}
    scanned(tmp_path, ROUTE, info)
    frozen(tmp_path, {ROUTE: ['train'] * 50}, {ROUTE: [f'0/{i}' for i in range(50)]})
    store = speed_review.store_for(tmp_path)
    merged = {'frames': encoded(50), 'span': info['span_ns'], 'series': {'v_ego': [[0, 41], [30*NS, 42]],
              'long_active': [[0, True], [20*NS, False], [33*NS, True], [40*NS, False]],
              'cruise_enabled': [[0, False]], 'gas': [[0, False], [20*NS, True], [30*NS, False]],
              'brake': [[0, False], [40*NS, True]]}}
    class Logs:
        def summary(self, route):
            return info
        def merged(self, route):
            return merged

    def read():
        return targets.dataset(tmp_path, lambda route: merged, inputs=False, log=lambda msg: None)

    def answers(drive):
        return [(int(t//NS), int(targets.class_kph(c))) for t, c, w in
                zip(drive['ns'], drive['speed'], drive['speed_weight']) if w]

    road_type_lines(tmp_path, ROUTE, ['town'] * 50, [(20, 21, 'rural')])
    merged['series']['v_ego_cluster'] = [[0, 44], [30*NS, 45]]
    events = interventions.candidates(merged)
    interventions.index_drive(tmp_path, ROUTE, info, merged)
    automatic, = read()
    assert answers(automatic) == [(i, 44) for i in range(20, 30)] + [(i, 45) for i in [30, 31, 32, *range(40, 50)]]
    assert automatic['ns'].tolist() == [i * NS for i in range(5, 50)]  # overlapping context counted only once
    assert automatic['typed_by_person'][15] and automatic['type_weight'].sum() == 23
    assert targets.training_counts(tmp_path)['intervention_seconds'] == 23
    merged['series']['long_active'][1][0] += 7_000_000
    interventions.index_drive(tmp_path, ROUTE, info, merged)
    live_rate, = targets.dataset(tmp_path, lambda route: merged, inputs=False, rate=4, need_pictures=False)
    selected_ns = live_rate['ns'][live_rate['speed_weight'] > 0]
    assert selected_ns[0] == 20*NS + NS//4 and len(selected_ns) == 23*4 - 1
    assert answers(live_rate)[0] == (20, 44)
    merged['series']['long_active'][1][0] = 20*NS
    merged['series']['v_ego_cluster'] = []
    for revision, (kind, a, b, kph) in enumerate([('driver', 20, 24, None), ('block', 38, 42, 30)]):
        interventions.decide(store, Logs(), ROUTE, {'event': events[revision][0], 'decision': kind, 'base_revision': revision,
                             'event_revision': 0, 'start_ns': a*NS, 'end_ns': b*NS, 'kph': kph}, 'driver')
    drive, = read()
    assert drive['ns'][0] == 5*NS  # pre-roll, with no target
    assert answers(drive) == [(i, 41) for i in range(20,24)] + [(i, 30) for i in range(38,42)]
    assert all((drive['speed_weight'] == 0) <= (drive['type_weight'] == 0))
    live_rate, = targets.dataset(tmp_path, lambda route: merged, inputs=False, rate=4, need_pictures=False)
    assert live_rate['speed_weight'].sum() == 32  # two 4 s intervals, 4 steps/s
    assert live_rate['frames'][0]['decoded'] == 100 and not live_rate['cuts']  # post-roll overlaps the next pre-roll
    assert live_rate['ns'][-1] == 50*NS - NS//4 and not live_rate['speed_weight'][-1]
    # A rescan that no longer proves human ownership must not silently teach the dashboard speed.
    merged['series']['long_active'][1][1] = None
    assert answers(read()[0]) == [(i, 30) for i in range(38,42)]
    # Second event crosses train/validation: never split it to make two samples.
    frozen(tmp_path, {ROUTE: ['train'] * 39 + ['validation'] * 11}, {ROUTE: [f'0/{i}' for i in range(50)]})
    assert not answers(read()[0])
    # A drive whose corrected GPS start places it before this review must no longer contribute, even with saved decisions.
    with sqlite3.connect(drive_review.db_path(tmp_path)) as db:
        db.execute("UPDATE scans SET summary=json_set(summary,'$.civil_ms',?) WHERE route=?",
                   (interventions.RECORD_FROM_MS - 1, ROUTE))
    assert not targets.training_routes(tmp_path)


def test_overlapping_intervention_windows_cannot_serve_as_a_bridge_between_partitions():
    frames = [{'ns': i*NS} for i in range(55)]
    parts = ['train'] * 23 + ['buffer'] * 8 + ['test'] * 24
    clips = [dict(block(i, i + 2, None), event=str(i), at_ns=i*NS) for i in (15, 38)]
    kept, _, _, accepted, cuts = _targets()._clip_frames(frames, parts, [None]*55, clips, pytest.fail)
    assert accepted == clips and kept == frames[:53] and cuts == {23}


def test_a_frozen_drive_whose_frames_changed_is_named():
    with pytest.raises(_targets().FramesChanged, match='frames changed'):
        _targets().frame_partitions('old', [at_cell('0/0', (10, 10))], SPLIT)


def test_a_second_of_a_drive_is_its_frame_and_the_readings_after_it(tmp_path):
    from nnslr_tools.road_type_signs import picture_path
    targets = _targets()
    picture = picture_path(tmp_path, ROUTE, 0)
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b'x')
    frames = [{'route': ROUTE, 'key': f'0/{second}', 'segment': 0, 'index': second, 'decoded': second * 20,
               'seconds': float(second), 'present': True} for second in (0, 1)]
    merged = {'frames': encoded(2, missing={10})}
    found, partitions, cells = targets.brain_frames(tmp_path, frames, ['train', 'test'], [(1, 1), None], merged,
                                                    {'pictures': {'0': 6}})
    assert [frame['key'] for frame in found] == ['0/0', '0/0.25', '0/0.5', '0/0.75', '0/1', '0/1.25', '0/1.5', '0/1.75']
    assert [frame['step'] for frame in found] == [0, 1, 2, 3] * 2 and [frame['picture'] for frame in found] == list(range(8))
    assert [frame['ns'] for frame in found][:4] == [0, NS // 4, None, 3 * NS // 4]
    assert [frame['present'] for frame in found] == [True] * 6 + [False] * 2
    assert partitions == ['train'] * 4 + ['test'] * 4 and cells == [(1, 1)] * 4 + [None] * 4
    assert not any(frame['present'] for frame in targets.brain_frames(tmp_path, frames, ['train'] * 2, [None] * 2,
                                                                       merged, None)[0])
    with pytest.raises(ValueError, match='off the readings'):
        targets.brain_frames(tmp_path, [{**frames[0], 'decoded': 7}], ['train'], [None], merged, None)


def test_a_drive_has_no_answer_of_a_limit_ahead(tmp_path):
    # The speed to hold is the brain's only word (12 Nov 2026): no next limit, no metres to it, no second reading of the
    # signs to make them from.
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(70)])
    merged = {'frames': encoded(70), 'series': {'v_ego': [[0, 36.0]]}, 'span': [0, 70 * NS], 'meta': {}, 'gps': []}
    drive = targets.drive_targets(tmp_path, ROUTE, targets.NO_LABELS, merged, {'cells': {}, 'partitions': {},
                                                                              'frame_keys': {}})
    assert not {'next', 'next_weight', 'metres', 'metres_weight', 'sign_review'} & set(drive)
    found = targets.summary([drive])
    assert not {'next', 'signs', 'covered_s', 'networks_read'} & set(found['drives'][0])
    assert all('next' not in part for part in found['partitions'].values())
    assert 'next' not in targets.summary_text(found)
    for gone in ('reviewed_signs', 'ahead_from_signs', 'ahead_weights', 'NONE_AHEAD'):
        assert not hasattr(targets, gone)


GROUPS = ('signs', 'plate', 'hour', 'lead', 'country')


def plated(hours=(14.0, 14.0, 14.0), label=50, number=30, plate='time', ended=0, partitions=None):
    """A drive with a number and a plate on every frame, at these hours, his label on all of them."""
    np, targets = _np(), _targets()
    inputs = {name: np.zeros((len(hours), size), dtype=np.float32) for name, size in targets.INPUT_SIZES.items()}
    inputs['signs'][:, 0], inputs['signs'][:, 1], inputs['signs'][:, 6] = number / targets.BRAIN_INPUTS.SIGN_KPH_SCALE, 1, ended
    inputs['plate'][:, targets.BRAIN_INPUTS.PLATES.index(plate) if plate else -1] = 1
    inputs['hour'][:] = [targets.BRAIN_INPUTS.hour_row(hour) for hour in hours]
    return {'route': 'r', 'partitions': partitions or ['train'] * len(hours), 'inputs': inputs,
            'extra': targets.pack_inputs(inputs, GROUPS), 'speed': np.full(len(hours), targets.speed_class(label)),
            'speed_weight': np.ones(len(hours), dtype=np.float32), 'works': np.ones(len(hours), dtype=np.float32),
            'works_weight': np.ones(len(hours), dtype=np.float32)}


def in_an_epoch(drive, seed=0):
    import random
    return _targets().epoch_drives([drive], GROUPS, random.Random(seed))


def clock_of(drive):
    return _targets()._clock(drive['inputs']['hour'])


@pytest.mark.parametrize('hour, moved, after', [(10.0, 3.0, 13.0), (23.0, 2.0, 1.0), (1.0, -2.0, 23.0), (7.5, 24.0, 7.5)])
def test_a_moved_clock_is_what_the_car_says_at_that_hour(hour, moved, after):
    np, targets = _np(), _targets()
    row = targets.BRAIN_INPUTS.hour_row
    assert np.allclose(targets.other_hour(row(hour)[None], moved)[0], row(after), atol=1e-5)


def test_a_moved_clock_leaves_an_unknown_hour_unknown():
    np, targets = _np(), _targets()
    assert not targets.other_hour(targets.BRAIN_INPUTS.hour_row(None)[None], 5.0).any()


def test_a_drive_takes_one_clock_for_all_its_frames_and_nothing_else_changes():
    np, targets = _np(), _targets()
    drive = plated(hours=(10.0, 10.5, 11.0), plate=None)
    real, extra = drive['inputs']['hour'].copy(), drive['extra'].copy()
    (seen,) = in_an_epoch(drive)
    moved = clock_of(seen)
    assert not np.allclose(moved, clock_of(drive))
    assert np.allclose((moved - moved[0]) % 24, [0, .5, 1], atol=1e-3)
    assert seen['speed'] is drive['speed'] and seen['speed_weight'] is drive['speed_weight']
    assert np.array_equal(seen['extra'], targets.pack_inputs(seen['inputs'], GROUPS))
    assert np.array_equal(drive['inputs']['hour'], real) and np.array_equal(drive['extra'], extra)


def test_the_moved_clock_reaches_the_clock_a_brain_of_today_learns():
    """Since 13 Nov 2026 a brain learns hour_tz and not hour: a move of hour alone changed nothing of what it is given."""
    import random
    np, targets = _np(), _targets()
    groups = ('signs', 'plate', 'hour_tz', 'lead')
    drive = plated(hours=(10.0, 10.5, 11.0), plate=None)
    drive['inputs']['hour_tz'][:] = drive['inputs']['hour']
    drive['extra'] = targets.pack_inputs(drive['inputs'], groups)
    (seen,) = targets.epoch_drives([drive], groups, random.Random(0))
    assert np.allclose(seen['inputs']['hour_tz'], seen['inputs']['hour'])
    assert not np.allclose(seen['inputs']['hour_tz'], drive['inputs']['hour_tz'])
    assert not np.array_equal(seen['extra'], drive['extra'])


def test_every_epoch_has_another_clock_and_a_seed_the_same_ones():
    import random
    np, targets = _np(), _targets()
    drive = plated(plate=None)
    rng = random.Random(0)
    first, second = (targets.epoch_drives([drive], GROUPS, rng)[0] for _ in range(2))
    assert not np.allclose(clock_of(first), clock_of(second))
    assert np.array_equal(first['extra'], in_an_epoch(drive)[0]['extra'])


def test_a_drive_with_a_plate_of_hours_keeps_its_real_clock():
    drive = plated()
    assert in_an_epoch(drive)[0] is drive


def test_a_plate_of_hours_read_by_day_goes_through_the_night_with_the_number_as_the_answer():
    np, targets = _np(), _targets()
    drive = plated(hours=(14.0, 14.5, 15.0))
    speed = drive['speed'].copy()
    for seed in range(30):
        _day, night = in_an_epoch(drive, seed)
        answered = night['speed_weight'] > 0
        assert answered[0] and targets._inside(clock_of(night), targets._plate_window(night))[answered].all()
        assert not targets._inside(clock_of(night), targets._plate_window(night))[~answered].any()
        assert np.allclose((clock_of(night) - clock_of(night)[0]) % 24, [0, .5, 1], atol=1e-3)
        assert set(night['speed'][answered]) == {targets.speed_class(30)}
        assert not night['works_weight'].any()
        assert np.array_equal(night['extra'], targets.pack_inputs(night['inputs'], GROUPS))
    assert np.array_equal(drive['speed'], speed)


@pytest.mark.parametrize('drive', [
    {'label': 30}, {'label': 20}, {'number': 33}, {'number': 0}, {'number': 250}, {'hours': (23.0, 23.1)}, {'hours': (5.5,)}, {'plate': 'other'},
    {'plate': 'none'}, {'ended': 1}, {'hours': (14.0, 14.0), 'partitions': ['validation', 'test']},
    {'hours': (14.0, 14.0), 'partitions': ['buffer', 'buffer']}], ids=str)
def test_no_night_copy_of_what_does_not_say_the_number_holds_at_night(drive):
    assert not _targets().night_frames(plated(**drive))[0].any()
    assert len(in_an_epoch(plated(**drive))) == 1


def test_a_plate_of_hours_outside_train_leaves_the_clock_of_train_moving():
    np = _np()
    drive = plated(hours=(14.0, 14.0), partitions=['validation', 'train'])
    drive['inputs']['plate'][1] = 0
    drive['inputs']['plate'][1, -1] = 1
    (seen,) = in_an_epoch(drive)
    assert not np.allclose(clock_of(seen), clock_of(drive))


def test_a_label_equal_to_the_number_takes_its_whole_passage_out():
    targets = _targets()
    drive = plated(hours=(14.0,) * 4)
    drive['speed'][2] = targets.speed_class(30)
    assert not targets.night_frames(drive)[0].any()


def test_a_label_equal_to_the_number_says_nothing_of_the_next_number():
    targets = _targets()
    drive = plated(hours=(14.0,) * 4)
    drive['inputs']['signs'][2:, 0] = 40 / targets.BRAIN_INPUTS.SIGN_KPH_SCALE
    drive['speed'][3] = targets.speed_class(40)
    assert list(targets.night_frames(drive)[0]) == [True, True, False, False]


def test_a_label_equal_to_the_number_says_nothing_of_another_plate_with_that_number():
    targets = _targets()
    drive = plated(hours=(14.0,) * 5)
    drive['inputs']['plate'][2] = 0
    drive['inputs']['plate'][2, -1] = 1
    drive['speed'][4] = targets.speed_class(30)
    assert list(targets.night_frames(drive)[0]) == [True, True, False, False, False]


def test_a_label_out_of_the_loss_says_nothing_of_its_passage():
    targets = _targets()
    drive = plated(hours=(14.0,) * 4)
    drive['speed'][2], drive['speed_weight'][2] = targets.speed_class(30), 0
    assert list(targets.night_frames(drive)[0]) == [True, True, False, True]


def test_a_label_equal_to_the_number_at_night_says_nothing_of_the_day():
    targets = _targets()
    drive = plated(hours=(5.0, 7.0, 7.5))
    drive['speed'][0] = targets.speed_class(30)
    assert list(targets.night_frames(drive)[0]) == [False, True, True]


def test_no_night_copy_at_an_unknown_hour():
    drive = plated()
    drive['inputs']['hour'][:] = 0
    assert len(in_an_epoch(drive)) == 1


def test_no_night_copy_of_a_frame_with_no_speed_of_his():
    drive = plated()
    drive['speed_weight'][:] = 0
    assert len(in_an_epoch(drive)) == 1


def test_a_night_copy_answers_only_its_frames():
    np, targets = _np(), _targets()
    drive = plated(hours=(14.0,) * 5, partitions=['train', 'train', 'validation', 'buffer', 'train'])
    drive['speed_weight'][1] = 0
    drive['road'], drive['road_weight'] = np.ones((5, 2), dtype=np.float32), np.ones((5, 2), dtype=np.float32)
    day, night = in_an_epoch(drive)
    assert list(night['speed_weight']) == [1, 0, 0, 0, 1]
    assert not night['road_weight'].any() and day['road_weight'].all()
    assert night['partitions'] == drive['partitions']
    assert night['speed'][1] == drive['speed'][1]


def test_a_frame_that_falls_after_the_night_has_no_answer():
    for seed in range(30):
        _day, night = in_an_epoch(plated(hours=(10.0, 19.0)), seed)
        assert list(night['speed_weight']) == [1, 0]


@pytest.mark.parametrize('label, copied', [(32, False), (28, False), (35, False), (36, True)])
def test_a_label_within_a_few_kilometres_of_the_number_is_the_number(label, copied):
    """His speed is the dashboard's to the kilometre: 32 past a 30 said the 30 holds by day too."""
    assert _targets().night_frames(plated(label=label))[0].all() == copied


def test_a_label_two_off_the_number_takes_its_whole_passage_out():
    targets = _targets()
    drive = plated(hours=(14.0,) * 4)
    drive['speed'][2] = targets.speed_class(32)
    assert not targets.night_frames(drive)[0].any()


@pytest.mark.parametrize('number', [32, 4, 205])
def test_a_number_no_sign_has_has_no_night_copy(number):
    assert not _targets().night_frames(plated(number=number, label=number + 20))[0].any()


def numbered(kphs, labels, *, singles=None, ended=None, partitions=None, plate=None):
    """A drive with this number in force on each frame (0: none) and these answers."""
    np, targets = _np(), _targets()
    drive = plated(hours=[14.0] * len(kphs), plate=plate, partitions=partitions)
    scale, signs = targets.BRAIN_INPUTS.SIGN_KPH_SCALE, drive['inputs']['signs']
    signs[:, 0], signs[:, 1] = np.array(kphs) / scale, np.array(kphs) > 0
    signs[:, 6] = ended or 0
    signs[:, 8] = np.array(singles or [0] * len(kphs)) / scale
    drive['speed'] = np.array([targets.speed_class(label) for label in labels])
    drive['extra'] = targets.pack_inputs(drive['inputs'], GROUPS)
    return drive


def numbers(drive):
    return _targets().sign_kph(drive['inputs']['signs']).tolist()


def answers(drive):
    return _targets().class_kph(drive['speed']).tolist()


def passages(drive, partition='train'):
    return [passage.tolist() for passage in _targets().swap_passages(drive, partition)]


def all_swapped(drive, partition='train'):
    return _targets().swapped(drive, _targets().swap_passages(drive, partition), GROUPS)


def test_a_passage_that_says_its_number_changes_with_its_answers_and_the_rest_stays():
    drive = numbered([100, 100, 0, 0], [100, 100, 90, 90])
    seen = all_swapped(drive)
    assert passages(drive) == [[0, 1]]
    assert numbers(seen) == [120, 120, 0, 0] and answers(seen) == [120, 120, 90, 90]
    assert _np().array_equal(seen['extra'], _targets().pack_inputs(seen['inputs'], GROUPS))
    assert numbers(drive) == [100, 100, 0, 0] and answers(drive) == [100, 100, 90, 90]


@pytest.mark.parametrize('number, other', [(30, 40), (40, 30), (50, 60), (60, 50), (70, 80), (80, 70), (100, 120), (120, 100)])
def test_the_numbers_of_a_family_change_into_each_other(number, other):
    seen = all_swapped(numbered([number] * 2, [number] * 2))
    assert numbers(seen) == [other] * 2 and answers(seen) == [other] * 2


@pytest.mark.parametrize('number', [20, 90, 110, 130])
def test_a_number_with_no_family_stays(number):
    assert passages(numbered([number] * 2, [number] * 2)) == []


def test_two_numbers_are_two_passages():
    seen = all_swapped(numbered([100, 100, 60, 60], [100, 100, 60, 60]))
    assert numbers(seen) == [120, 120, 50, 50] and answers(seen) == [120, 120, 50, 50]


def test_a_passage_with_one_answer_off_the_number_stays_as_a_mistake_of_the_sign():
    assert passages(numbered([100, 100, 100], [100, 100, 120])) == []


def test_a_passage_with_no_answer_stays():
    drive = numbered([100, 100], [100, 100])
    drive['speed_weight'][:] = 0
    assert passages(drive) == []


def test_only_the_answers_of_the_partition_count():
    drive = numbered([100, 100, 100], [100, 100, 90], partitions=['train', 'train', 'test'])
    assert passages(drive) == [[0, 1, 2]] and passages(drive, 'test') == []
    assert answers(all_swapped(drive)) == [120, 120, 90]
    assert passages(numbered([100, 100], [100, 100], partitions=['test', 'test'])) == []


def test_an_end_read_keeps_the_answer_after_it_and_asks_nothing_of_the_passage():
    seen = all_swapped(numbered([100, 100, 100], [100, 100, 130], ended=[0, 0, 1]))
    assert numbers(seen) == [120, 120, 120] and answers(seen) == [120, 120, 130]
    assert answers(all_swapped(numbered([100, 100, 100], [100, 100, 100], ended=[0, 0, 1]))) == [120, 120, 100]


def test_a_single_reading_changes_only_where_it_says_the_number():
    np, targets = _np(), _targets()
    seen = all_swapped(numbered([100, 100, 100, 0], [100, 100, 100, 90], singles=[100, 80, 0, 100]))
    assert np.rint(seen['inputs']['signs'][:, 8] * targets.BRAIN_INPUTS.SIGN_KPH_SCALE).tolist() == [120, 80, 0, 100]


def test_the_map_that_says_the_number_changes_with_it_and_any_other_stays():
    """A map left at 100 beside a sign moved to 120 would teach a disagreement nobody saw."""
    np, targets = _np(), _targets()
    groups, scale = (*GROUPS, 'map_limit'), targets.BRAIN_INPUTS.SIGN_KPH_SCALE
    drive = numbered([100, 100, 100, 100], [100, 100, 100, 100])
    drive['inputs']['map_limit'][:] = [targets.BRAIN_INPUTS.map_limit_row(kph) for kph in (100, 80, None, 100)]
    before = drive['inputs']['map_limit'].copy()
    seen = targets.swapped(drive, targets.swap_passages(drive, 'train'), groups)
    assert numbers(seen) == [120] * 4
    assert np.rint(seen['inputs']['map_limit'][:, 0] * scale).tolist() == [120, 80, 0, 120]
    assert seen['inputs']['map_limit'][:, 1].tolist() == [1, 1, 0, 1]
    assert np.array_equal(seen['extra'], targets.pack_inputs(seen['inputs'], groups))
    assert np.array_equal(drive['inputs']['map_limit'], before)


def test_a_brain_with_the_map_goes_through_a_stretch_without_it_every_epoch_and_another_brain_never():
    """On the car the map can go anywhere (a border with no map downloaded, no GPS): the training turns it off on a stretch
    taken at random, another every epoch."""
    import random
    np, targets = _np(), _targets()
    groups = (*GROUPS, 'map_limit')
    drive = plated(hours=[14.0] * 40, plate=None)
    drive['inputs']['map_limit'][:] = targets.BRAIN_INPUTS.map_limit_row(80)
    drive['extra'], before = targets.pack_inputs(drive['inputs'], groups), drive['inputs']['map_limit'].copy()
    rng, stretches = random.Random(0), set()
    for _ in range(50):
        (seen,) = targets.epoch_drives([drive], groups, rng)
        off = np.flatnonzero(seen['inputs']['map_limit'][:, 1] == 0)
        assert not seen['inputs']['map_limit'][off].any() and np.array_equal(seen['inputs']['map_limit'][:, 1] > 0,
                                                                              seen['inputs']['map_limit'][:, 0] > 0)
        assert not len(off) or np.array_equal(off, np.arange(off[0], off[-1] + 1))  # one stretch
        assert np.array_equal(seen['extra'], targets.pack_inputs(seen['inputs'], groups))
        stretches.add((int(off[0]), int(off[-1])) if len(off) else None)
    assert len(stretches) > 30 and np.array_equal(drive['inputs']['map_limit'], before)
    assert .2 < np.mean([0 if s is None else s[1] - s[0] + 1 for s in stretches]) / 40 < .5
    for seed in range(20):
        assert in_an_epoch(drive, seed)[0]['inputs']['map_limit'] is drive['inputs']['map_limit']
    blind = targets.without_map(drive, groups)
    assert not blind['inputs']['map_limit'].any() and np.array_equal(drive['inputs']['map_limit'], before)


def test_an_epoch_swaps_half_of_the_passages_with_a_new_clock_and_leaves_the_drive_as_it_is():
    drive = numbered([100, 100], [100, 100])
    seen = [in_an_epoch(drive, seed)[0] for seed in range(200)]
    swaps = [item for item in seen if numbers(item) == [120, 120]]
    assert 60 < len(swaps) < 140 and all(answers(item) == [120, 120] for item in swaps)
    assert all(answers(item) == [100, 100] for item in seen if numbers(item) == [100, 100])
    assert all(not _np().allclose(clock_of(item), 14.0) for item in swaps[:10])
    assert numbers(drive) == [100, 100]


def test_the_night_copy_takes_no_swap_and_the_day_of_its_drive_does():
    drive = numbered([30, 30, 60, 60], [50, 50, 60, 60], plate='time')
    seen = [in_an_epoch(drive, seed) for seed in range(40)]
    assert all(len(epoch) == 2 and numbers(epoch[1]) == [30, 30, 60, 60] for epoch in seen)
    assert {tuple(numbers(epoch[0])) for epoch in seen} == {(30, 30, 60, 60), (30, 30, 50, 50)}


def test_answers_a_few_kilometres_off_the_number_move_with_it_by_as_much():
    seen = all_swapped(numbered([100, 100, 100, 0], [98, 102, 100, 90]))
    assert numbers(seen) == [120, 120, 120, 0] and answers(seen) == [118, 122, 120, 90]
    assert answers(all_swapped(numbered([30, 30], [27, 32]))) == [37, 42]


@pytest.mark.parametrize('label, swaps', [(105, True), (95, True), (106, False), (94, False)])
def test_an_answer_off_the_number_by_more_than_the_tolerance_keeps_the_passage(label, swaps):
    assert passages(numbered([100, 100, 100], [100, label, 100])) == ([[0, 1, 2]] if swaps else [])


def test_a_passage_with_a_block_of_speed_review_stays():
    np = _np()
    drive = numbered([100, 100, 60, 60], [100, 100, 60, 60])
    drive['blocked'] = np.array([False, True, False, False])
    assert passages(drive) == [[2, 3]]
    assert answers(all_swapped(drive)) == [100, 100, 50, 50]


def test_a_number_with_hours_gives_its_number_and_its_plate():
    numpy = _np()
    targets = _targets()
    read = [[10.0, [['maximum_speed_hours:30', .9]]], [10.2, [['maximum_speed_hours:30', .9]]]]
    found, plates, _hours, _wet = targets.sign_inputs(numpy.array([9.0, 11.0]), read)
    time = targets.BRAIN_INPUTS.PLATES.index('time')
    assert found[1][0] == pytest.approx(30 / 130) and plates[1][time] == 1 and plates[0][time] == 0
    plain = targets.sign_inputs(numpy.array([9.0, 11.0]), [[second, [['maximum_speed:30', .9]]] for second, _ in read])
    assert (plain[0] == found).all() and plain[1][1][time] == 0


def test_a_number_with_its_hours_gives_them_as_the_car_does():
    numpy, targets = _np(), _targets()
    read = [[10.0, [['maximum_speed_hours:30:22-6', .9]]], [10.2, [['maximum_speed_hours:30:22-6', .9]]]]
    found, plates, hours, _wet = targets.sign_inputs(numpy.array([9.0, 11.0]), read)
    row = targets.BRAIN_INPUTS.hour_row
    assert found[1][0] == pytest.approx(30 / 130) and plates[1][targets.BRAIN_INPUTS.PLATES.index('time')] == 1
    assert not hours[0].any() and hours[1][4] == 1
    assert numpy.allclose(hours[1][:2], row(22)[:2]) and numpy.allclose(hours[1][2:4], row(6)[:2])


def with_hours(drive, start, end):
    """The drive with these hours read on the plate of every frame."""
    row = _targets().BRAIN_INPUTS.hour_row
    drive['inputs']['plate_hours'][:] = [*row(start)[:2], *row(end)[:2], 1]
    return drive


@pytest.mark.parametrize('start, end, clock, copied', [(22, 6, 14.0, True), (7, 17, 19.0, True), (7, 17, 10.0, False),
                                                       (22, 6, 23.0, False), (13, 15, 14.0, False), (15, 13, 14.0, True)])
def test_a_copy_needs_a_frame_outside_the_hours_read(start, end, clock, copied):
    assert _targets().night_frames(with_hours(plated(hours=(clock, clock)), start, end))[0].all() == copied


@pytest.mark.parametrize('seed', range(8))
def test_the_copy_of_a_plate_goes_to_the_hours_read_with_the_number_as_the_answer(seed):
    np, targets = _np(), _targets()
    _day, copy = in_an_epoch(with_hours(plated(hours=(19.0, 19.0)), 7, 17), seed)
    assert ((clock_of(copy) >= 7) & (clock_of(copy) < 17)).all()
    assert (copy['speed'] == targets.speed_class(30)).all() and (copy['speed_weight'] == 1).all()


def test_a_frame_in_the_hours_read_says_nothing_of_the_frames_outside_them():
    np, targets = _np(), _targets()
    drive = with_hours(plated(hours=(16.0, 16.5, 19.0, 19.5)), 7, 17)
    drive['speed'][:2] = targets.speed_class(30)
    assert list(targets.night_frames(drive)[0]) == [False, False, True, True]


def test_a_brain_learns_the_hours_only_when_a_frame_of_train_has_them():
    targets = _targets()
    assert not targets.hours_in_train([plated()])
    assert targets.hours_in_train([with_hours(plated(), 22, 6)])
    assert not targets.hours_in_train([with_hours(plated(partitions=['validation'] * 3), 22, 6)])


def test_a_plate_counts_for_a_brain_only_on_frames_of_train():
    numpy = _np()
    targets = _targets()
    plate = numpy.zeros((2, targets.INPUT_SIZES['plate']), dtype=numpy.float32)
    plate[1, targets.BRAIN_INPUTS.PLATES.index('time')] = 1

    def drive(plates, partitions, answered=(1, 1)):
        weights = numpy.array(answered, dtype=numpy.float32)
        return {'inputs': {'plate': plates}, 'partitions': partitions, 'speed_weight': weights,
                'works_weight': numpy.zeros_like(weights)}

    plain = drive(numpy.zeros_like(plate), ['train', 'train'])
    assert targets.plates_in_train([drive(plate, ['validation', 'train']), plain])
    assert not targets.plates_in_train([drive(plate, ['train', 'validation']), plain])
    assert not targets.plates_in_train([plain])
    # A plate on a frame nobody gave a speed: its weights get no answer, though the frame is of train.
    assert not targets.plates_in_train([drive(plate, ['train', 'train'], answered=(1, 0))])


WET_GROUPS = (*GROUPS, 'plate_wet')


def wet_plated(label=100, number=80, hours=(14.0, 14.0, 14.0), **given):
    """A drive past a plate for wet roads."""
    drive = plated(hours=hours, label=label, number=number, plate=None, **given)
    drive['inputs']['plate_wet'][:] = 1
    return drive


def test_a_number_for_wet_roads_gives_its_number_and_its_plate():
    numpy, targets = _np(), _targets()
    read = [[10.0, [['maximum_speed_wet:80', .9]]], [10.2, [['maximum_speed_wet:80', .9]]]]
    found, plates, _hours, wet = targets.sign_inputs(numpy.array([9.0, 11.0]), read)
    assert found[1][0] == pytest.approx(80 / 130) and list(wet[:, 0]) == [0, 1]
    assert list(plates[1]) == [0, 0, 0, 1]


@pytest.mark.parametrize('seed', range(8))
def test_a_wet_plate_has_no_copy_since_the_picture_of_one_is_of_a_dry_road(seed):
    import random
    targets = _targets()
    seen = targets.epoch_drives([wet_plated()], WET_GROUPS, random.Random(seed))
    assert len(seen) == 1 and (seen[0]['speed'] == targets.speed_class(100)).all()


def test_a_brain_learns_the_wet_plate_only_when_a_frame_of_train_has_it():
    targets = _targets()
    assert targets.wet_in_train([wet_plated()])
    assert not targets.wet_in_train([plated()])
    assert not targets.wet_in_train([wet_plated(partitions=['validation'] * 3)])


def test_the_server_gives_a_number_with_hours_the_speed_of_the_car():
    from nnslr_tools import comma_trial
    for name in ('maximum_speed_hours:30', 'maximum_speed:30', 'cancellation', 'other_sign:give_way', 'not_a_sign'):
        assert comma_trial.speed_of(name) == _targets().VISION.class_speed(name), name


def by_labeler(start, end, run='net/run'):
    return {**mark(start, end), 'reviewer': run}


def test_a_mark_of_the_labeler_is_an_answer_like_a_person_s():
    targets = _targets()
    ns = seconds(5, 20, 30, 60, 80, 90, 120)
    marks = [by_labeler(10, 40), by_labeler(70, 110), {**mark(50, 65), 'reviewer': 'osm'}]
    target, weight = targets.works_answers(ns, marks, 100 * NS)
    # Nobody confirms them: inside every mark a yes, before the check a no, past it nothing.
    assert list(target) == [0, 1, 1, 1, 1, 1, 0]
    assert list(weight) == [1, 1, 1, 1, 1, 1, 0]
    target, weight = targets.works_answers(ns, marks, None)
    assert list(target) == [0, 1, 1, 1, 1, 1, 0] and list(weight) == [0, 1, 1, 1, 1, 1, 0]


def test_the_brain_takes_the_labeler_s_road_types_over_the_map_and_a_person_s_over_both(tmp_path):
    from nnslr_tools.road_types import ROAD_TYPES, write_labeler_types
    targets = _targets()
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(20)])
    label_db(tmp_path, road=[(ROUTE, 'narrow', 2 * NS, 8 * NS, 'net/run')])
    road_type_lines(tmp_path, ROUTE, ['town'] * 20, corrections=[(15, 17, 'rural')])
    write_labeler_types(tmp_path, ROUTE, 'run', {f'0/{i}': ('motorway', 0.95) for i in range(10, 17)}, ['motorway'])
    merged = {'frames': encoded(20), 'series': {'v_ego': [[3 * NS, 77.0]]}, 'meta': {}, 'span': [0, 20 * NS]}
    split = {'cells': {}, 'partitions': {}, 'frame_keys': {}}
    labels = targets.read_labels(tmp_path)[ROUTE]
    drive = targets.drive_targets(tmp_path, ROUTE, labels, merged, split, inputs=False, types=True, kinds=('narrow',))
    assert drive['road_type'][5] == ROAD_TYPES.index('town') and not drive['typed_by_person'][5]
    assert drive['road_type'][12] == ROAD_TYPES.index('motorway') and not drive['typed_by_person'][12]
    assert drive['type_weight'][12] == 1
    assert drive['road_type'][16] == ROAD_TYPES.index('rural') and drive['typed_by_person'][16]
    # The labeler's mark of a kind of road is an answer with no "checked to here" of a person.
    column = drive['road_kinds'].index('narrow')
    assert drive['road'][5, column] == 1 and drive['road_weight'][5, column] == 1


# -- whose road a sign is of (#89): the reviewed boxes as an answer, and every sign's box as an input ---------------------
OURS, THEIRS = [1008.0, 190.0, 1050.0, 232.0], [100.0, 300.0, 160.0, 360.0]  # right and left: THEIRS takes the first slot


def reviewed(decoded, box, road, **changes):
    return {'route_id': ROUTE, 'segment_index': 0, 'decoded_frame_index': decoded, 'bbox_xyxy': box, 'width': 1344,
            'height': 760, 'review_state': 'corrected', 'sign_family': 'maximum_speed', 'applicability': road, **changes}


def write_reviews(root, rows):
    path = root / 'annotations' / 'objects.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')


def read_record():
    """A drive read by the three networks: an 80 of our road at 0.5 s and 0.75 s (with a stop sign), and at 0.5 s a 40
    the applicability network gave to another road."""
    return {'readings': [[0.5, [['maximum_speed:80', .9]]], [0.75, [['maximum_speed:80', .9], ['other_sign:stop', .9]]]],
            'boxes': [[OURS], [[1010.0, 188.0, 1054.0, 232.0], [84.0, 304.0, 168.0, 380.0]]],
            'other_road': [[0.5, [['maximum_speed:40', .95]]]], 'other_boxes': [[THEIRS]]}


def reading_frames():
    return [{'segment': 0, 'decoded': decoded, 'seconds': decoded / 20} for decoded in (0, 5, 10, 15, 20)]


def test_whose_road_a_sign_is_of_comes_from_the_reviewed_boxes(tmp_path):
    """#89: a reviewed box of a speed family says whose road the sign of its slot is of (#110), at the reading nearest to its
    frame. Only the reviews: no applicability network's verdict beside it (#90)."""
    numpy = _np()
    targets = _targets()
    write_reviews(tmp_path, [
        reviewed(10, [1006.0, 188.0, 1052.0, 234.0], 'own_road'),
        reviewed(10, [98.0, 298.0, 162.0, 362.0], 'other_road'),
        reviewed(10, [600.0, 100.0, 640.0, 140.0], 'own_road'),  # SignNet found nothing there: it teaches nothing
        reviewed(12, [1006.0, 188.0, 1052.0, 234.0], 'other_road'),  # further from the reading than frame 10: not read
        reviewed(14, [1010.0, 188.0, 1054.0, 232.0], 'unresolved'),  # no label
        reviewed(16, [1010.0, 188.0, 1054.0, 232.0], 'own_road', sign_family='not_a_sign', sign_type='on_vehicle'),
        reviewed(16, [84.0, 304.0, 168.0, 380.0], 'other_road', sign_family='other_sign'),  # not a speed sign
        reviewed(10, OURS, 'other_road', review_state='proposed'),  # nobody reviewed it
        reviewed(10, OURS, 'other_road', route_id='another--drive'),
    ])
    found = targets.applicability_answers(tmp_path, ROUTE, reading_frames(), read_record())
    answered = {(int(row), int(column)): float(found['target'][row, column])
                for row, column in zip(*numpy.nonzero(found['weight']))}
    # At 0.5 s the 40 (left, slot 0) is another's and the 80 (slot 1) ours; at 0.75 s the stop takes slot 0 and the 80,
    # on a vehicle, is another's in slot 1
    assert answered == {(2, 1): 0.0, (2, 0): 1.0, (3, 1): 1.0}
    assert 'network' not in found
    assert found['reviewed'] == 5 and found['matched'] == 3 and found['target'].shape == (5, 16)
    # A drive read before the boxes of the signs of another road were kept, or not read, answers nothing
    old = {key: value for key, value in read_record().items() if key != 'other_boxes'}
    assert not targets.applicability_answers(tmp_path, ROUTE, reading_frames(), old)['weight'].any()
    assert not targets.applicability_answers(tmp_path, ROUTE, reading_frames(), None)['weight'].any()
    assert not targets.applicability_answers(tmp_path, 'no--reviews', reading_frames(), read_record())['weight'].any()


def test_the_last_frames_of_a_minute_go_to_the_first_reading_of_the_next(tmp_path):
    """Frames 1198 and 1199 of a segment's video are nearest to frame 0 of the next one, which is a reading too."""
    numpy = _np()
    targets = _targets()
    record = {'readings': [[60.0, [['maximum_speed:80', .9]]]], 'boxes': [[OURS]], 'other_road': [], 'other_boxes': []}
    frames = [{'segment': 0, 'decoded': 1195}, {'segment': 1, 'decoded': 0}, {'segment': 1, 'decoded': 5}]
    for decoded in (1198, 1199):
        write_reviews(tmp_path, [reviewed(decoded, OURS, 'other_road')])
        targets._REVIEWED.clear()
        found = targets.applicability_answers(tmp_path, ROUTE, frames, record)
        assert [(int(row), int(slot)) for row, slot in zip(*numpy.nonzero(found['weight']))] == [(1, 0)], decoded
        assert found['target'][1, 0] == 1
    # The nearer frame wins across the two minutes too: frame 1 of the next one over frame 1198 of this one
    write_reviews(tmp_path, [reviewed(1198, OURS, 'other_road'), reviewed(1, OURS, 'own_road', segment_index=1)])
    targets._REVIEWED.clear()
    found = targets.applicability_answers(tmp_path, ROUTE, frames, record)
    assert found['weight'][1, 0] == 1 and found['target'][1, 0] == 0
    # A drive that ends there has no such reading: nothing is answered
    write_reviews(tmp_path, [reviewed(1199, OURS, 'other_road')])
    targets._REVIEWED.clear()
    assert not targets.applicability_answers(tmp_path, ROUTE, frames[:1], record)['weight'].any()


def test_the_reviewed_boxes_are_read_again_when_the_dataset_changes(tmp_path):
    import os
    targets = _targets()
    assert targets.reviewed_roads(tmp_path) == {}  # no dataset yet
    write_reviews(tmp_path, [reviewed(10, OURS, 'own_road', width=2688, height=1520)])
    # A box of a frame at full definition is brought to the pixels of the brain's frame
    assert targets.reviewed_roads(tmp_path) == {ROUTE: [(0, 10, (504.0, 95.0, 525.0, 116.0), False)]}
    write_reviews(tmp_path, [reviewed(10, OURS, 'other_road'), reviewed(30, THEIRS, 'own_road')])
    path = tmp_path / 'annotations' / 'objects.jsonl'
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert [row[3] for row in targets.reviewed_roads(tmp_path)[ROUTE]] == [True, False]


def test_a_slot_holds_the_sign_the_cars_own_slots_keep():
    """The label goes to the sign the brain is given in a slot, by SlotInputs' own rule (#110): two speed signs side by
    side are two slots, each with its own label."""
    targets = _targets()
    signs = [('maximum_speed:80', .9, tuple(OURS), False), ('maximum_speed:60', .9, (1020.0, 300.0, 1090.0, 370.0), True),
             ('other_sign:stop', .9, (84.0, 304.0, 168.0, 380.0), False), ('maximum_speed:30', .4, tuple(THEIRS), True),
             ('cancellation', .9, (-30.0, 100.0, 50.0, 180.0), False), ('zone:30', .9, (700.0, 10.0, 700.0, 50.0), False)]
    slots = targets._speed_slots(signs)
    memory = targets._box_memory('sign_slots')
    memory.add(0.0, [(name, confidence, box) for name, confidence, box, _other in signs], *targets.FRAME_SIZE)
    cells = memory.row(0.0)[:-2].reshape(16, 9)
    # Left to right: the end (clipped to the frame), the stop, the 80, the 60; the unsure 30 and the empty zone nowhere
    assert [int(cell[0]) for cell in cells] == [1, 1, 1, 1] + [0] * 12
    assert sorted(slots) == [slot for slot in range(16) if cells[slot, 0] and not cells[slot, 5]] == [0, 2, 3]
    for slot, (box, _other) in slots.items():
        assert cells[slot, 1:5] == pytest.approx([(box[0] + box[2]) / 2 / 1344, (box[1] + box[3]) / 2 / 760,
                                                  (box[2] - box[0]) / 1344, (box[3] - box[1]) / 760])
    assert slots == {0: ((0.0, 100.0, 50.0, 180.0), False), 2: (tuple(OURS), False),
                     3: ((1020.0, 300.0, 1090.0, 370.0), True)}


def test_a_brain_that_learns_whose_road_a_sign_is_of_gets_the_box_of_every_sign_read():
    """The signs the applicability network gives to another road reach sign_boxes only; the number in force and every
    other group still come from the signs taken."""
    numpy = _np()
    targets = _targets()
    frames = [{'segment': 0, 'index': second, 'seconds': second} for second in (0.25, 0.5, 0.75)]
    ns = (numpy.array([frame['seconds'] for frame in frames]) * NS).astype(numpy.int64)
    record = read_record()
    every = targets.all_readings(record)
    assert every[0][0] == [0.5, [['maximum_speed:80', .9], ['maximum_speed:40', .95]]] and every[1][0] == [OURS, THEIRS]
    assert every[0][1] == record['readings'][1] and every[1][1] == record['boxes'][1]
    taken = targets.drive_inputs(frames, ns, {}, record['readings'], None, record['boxes'])
    seen = targets.drive_inputs(frames, ns, {}, record['readings'], None, record['boxes'], every)

    def speed_columns(inputs, row):
        return [column for column in range(8) if inputs['sign_boxes'][row, :-2].reshape(2, 8, 3)[0, column].any()]

    def speed_slots(inputs, row):
        return [round(float(cell[6]) * 130) for cell in inputs['sign_slots'][row, :-2].reshape(16, 9) if cell[0] and not cell[5]]

    assert [speed_columns(taken, row) for row in range(3)] == [[], [6], [6]]
    assert [speed_columns(seen, row) for row in range(3)] == [[], [0, 6], [6]]
    assert [speed_slots(taken, row) for row in range(3)] == [[], [80], [80]]
    assert [speed_slots(seen, row) for row in range(3)] == [[], [40, 80], [80]]
    for group in taken:
        if group not in ('sign_boxes', 'sign_slots'):
            assert numpy.array_equal(taken[group], seen[group]), group
    assert seen['signs'][2, 0] == pytest.approx(80 / 130)  # the 40 of the other road is never the number in force
    # A drive read before those boxes were kept gives the signs taken (and check_drives refuses it for such a brain)
    old = {key: value for key, value in record.items() if key != 'other_boxes'}
    assert targets.all_readings(old) == (record['readings'], record['boxes']) and targets.all_readings(None) == (None, None)


def test_a_brain_given_every_box_refuses_a_drive_read_before_they_were_kept():
    targets = _targets()
    targets.check_drives([checked(other_road_boxes=True, other_boxes_read=True), checked(other_boxes_read=False)])
    with pytest.raises(ValueError, match='boxes of the signs of another road') as found:
        targets.check_drives([checked(), checked(route='r2', other_road_boxes=True, other_boxes_read=False)])
    assert 'r2' in str(found.value) and targets.READ_COMMAND in str(found.value)


def test_the_answers_of_whose_road_count_by_partition_and_a_night_copy_has_none():
    numpy = _np()
    targets = _targets()
    target = numpy.zeros((3, 8), dtype=numpy.float32)
    weight = numpy.zeros((3, 8), dtype=numpy.float32)
    weight[0, 6] = weight[0, 0] = weight[1, 3] = weight[2, 3] = 1
    target[0, 0] = target[2, 3] = 1
    drive = checked(applicability=target, applicability_weight=weight, applicability_reviewed=9)
    assert targets.applicability_weights(drive, 'validation').sum() == 1 and targets.applicability_weights({}, 'train') is None
    counts = targets.applicability_counts([drive, checked()])
    assert counts == {'reviewed': 9, 'unread': 0,
                      'partitions': {'train': {'ours': 1, 'another': 1}, 'validation': {'ours': 1, 'another': 0},
                                     'test': {'ours': 0, 'another': 1}, 'buffer': {'ours': 0, 'another': 0}}}
    assert targets.applicability_counts_text(counts).startswith('Whose road a sign is of: 9 reviewed speed signs')
    assert 'not read yet' not in targets.applicability_counts_text(counts)
    # A drive read before the boxes of the signs of another road were kept answers nothing until it is read again
    unread = targets.applicability_counts([drive, checked(other_boxes_read=False)])
    assert unread['unread'] == 1 and '(1 drive not read yet' in targets.applicability_counts_text(unread)
    copy = targets.night_copy({**plated(), 'applicability_weight': numpy.ones((3, 8), dtype=numpy.float32)}, GROUPS,
                              __import__('random').Random(0))
    assert copy is not None and not copy['applicability_weight'].any()


# Stand still (#117 step B): the seconds he stood with a picture are answers of a brain trained to stand.

def test_a_second_he_stood_with_a_picture_is_a_stop_to_learn_and_the_speed_of_today_stays(tmp_path, monkeypatch):
    targets = _targets()
    monkeypatch.setattr(targets, 'frame_country', lambda _latitude, _longitude, root: 'CH')
    write_drive(tmp_path, ROUTE, [(0, i) for i in range(12)])
    (tmp_path / 'derived' / 'frames' / ROUTE / '0' / 'frame_00000003.png').unlink()
    label_db(tmp_path, works=[(ROUTE, 0, NS)])
    # Standing until 6 s: below DASH_MIN_KPH the dashboard says 0, without the Peugeot's offset (drive_logs.dashboard_speed).
    merged = {'frames': encoded(12), 'series': {'v_ego': [[0, 0.0], [6 * NS, 47.0]]},
              'meta': {'car': {'fingerprint': 'PSA_PEUGEOT_3008'}}, 'span': [0, 12 * NS],
              'gps': [[1 * NS, 47.0, 8.0, 1_750_000_000_000]]}
    split = {'cells': {}, 'partitions': {}, 'frame_keys': {}}
    drive = targets.drive_targets(tmp_path, ROUTE, targets.read_labels(tmp_path)[ROUTE], merged, split)
    stood = [second for second in range(12) if drive['speed_out'][second] == targets.STOPPED]
    assert stood and max(stood) < 6 and 3 not in stood
    # The second without a picture answers nothing, as before.
    assert drive['speed_out'][3] == targets.NO_FRAME and drive['stand_weight'][3] == 0
    assert [int(value) for value in drive['stand_weight']] == [int(second in stood) for second in range(12)]
    # Nothing of today's answers changes: a stop has no class and no weight in drive['speed'].
    assert all(drive['speed'][second] == -1 and drive['speed_weight'][second] == 0 for second in stood)
    found = targets.summary([drive])
    assert found['drives'][0]['stand'] == len(stood) and found['partitions']['buffer']['stand'] == len(stood)
    assert 'stopped' in targets.summary_text(found)


def test_the_answers_of_a_stand_brain_are_0_where_he_stood_and_a_class_further_on_elsewhere():
    np, targets = _np(), _targets()
    drive = {'partitions': ['train', 'train', 'train', 'validation', 'train'],
             'speed': np.array([-1, 49, -1, -1, 0]), 'stand_weight': np.array([1, 0, 0, 1, 0], dtype=np.float32)}
    speed, stopped = targets.stand_answers(drive, 'train')
    assert speed.tolist() == [0, 50, -1, -1, 1] and stopped.tolist() == [1, 0, 0, 0, 0]
    speed, stopped = targets.stand_answers(drive, 'validation')
    assert speed.tolist() == [-1, 50, -1, 0, 1] and stopped.tolist() == [0, 0, 0, 1, 0]
    # A drive of before (no stand_weight) has no stop to learn.
    speed, stopped = targets.stand_answers({k: v for k, v in drive.items() if k != 'stand_weight'}, 'train')
    assert speed.tolist() == [-1, 50, -1, -1, 1] and not stopped.any()


def test_a_night_copy_has_no_stop_to_learn():
    np, targets = _np(), _targets()
    copy = targets.night_copy({**plated(), 'stand_weight': np.ones(3, dtype=np.float32)}, GROUPS,
                              __import__('random').Random(0))
    assert copy is not None and not copy['stand_weight'].any()
