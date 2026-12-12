"""End-to-end intervention review on synthetic cached logs. No real reviews, videos or training."""
import contextlib
import gzip
import json
import os
import subprocess
from pathlib import Path

import pytest

from nnslr_tools import drive_logs, drive_review, interventions, road_types, sign_reads, speed_review
from nnslr_tools.speed_review import NS
from review_helpers import ROUTE, TOKEN, RunningServer, make_report, sign_in

T0 = 100 * NS


def t(s):
    return T0 + round(s * NS)


def signal(*changes):
    return [[t(s), v] for s, v in changes]


def log_data():
    return {'span': [T0, t(60)], 'meta': {'car': {'passive': False}}, 'events': [],
            'series': {'gas': signal((0, False), (20, True), (26, False)), 'brake': signal((0, False), (44, True)),
                       'long_active': signal((0, True), (20, False), (40, True), (44, False)),
                       'cruise_enabled': signal((0, False)), 'sd_enabled': signal((0, True), (44, False)),
                       'v_ego': signal((0, 40), (21, 45), (45, 35)), 'vis_limit': signal((0, 50)),
                       'v_cruise': signal((0, 55))}}


def test_only_manual_longitudinal_edges_with_known_ownership_are_proposed():
    data = log_data()
    data['series']['long_active'] = signal((0, True), (19.95, False), (40, True), (44, False))
    data['series']['cruise_enabled'] = signal((0, False), (30, True), (33, False))
    data['series']['gas'] += signal((46, None), (48, True), (50, False), (52, True))
    data['events'] = [[t(20), 'sign', 50], [t(32), 'button', 'cancel', True], [t(32.2), 'button', 'cancel', False],
                      [t(44), 'onroad', 'onroadEvents', [['pedalPressed', ['userDisable']]]]]
    rows = interventions.candidates(data)
    assert [(s, k, owner) for _, s, k, owner in rows] == [
        (t(20), 'gas', 'openpilot'), (t(32), 'cancel', 'cruise'), (t(44), 'brake', 'openpilot')]
    data['series']['brake'] = []
    assert interventions.candidates(data)[-1][2] == 'cancel'
    data['events'][-1][3] = [['fault', ['immediateDisable']]]
    assert all(row[1] != t(44) for row in interventions.candidates(data))
    # A hole immediately before the pedal is not evidence that longitudinal control was active.
    data['series']['long_active'].insert(1, [t(19.93), None])
    assert all(row[1] != t(20) for row in interventions.candidates(data))


def test_automatic_interval_follows_the_controller_not_the_pedal_or_traffic():
    data = log_data()
    data['series'].update(long_active=signal((0, True), (20.007, False), (40, True), (44.005, False)),
                          cruise_enabled=signal((0, False), (44, True), (44.09, False)),
                          lead_present=signal((0, True)))
    gas, brake = events = interventions.candidates(data)
    selected = interventions.selections(data, events)
    assert selected == {gas[0]: (t(20.007), t(40)), brake[0]: (t(44.09), t(60))}
    assert interventions.window(gas[1], *selected[gas[0]]) == (t(5), t(40))
    data['series']['long_active'][2:2] = signal((21, None), (32, False))
    short = interventions.selections(data, events)[gas[0]]
    assert short == (t(20.007), t(21))
    assert interventions.window(gas[1], *short) == (t(5), t(35))
    # No evidence of a handover until after the pedal has been released.
    data['series']['long_active'] = signal((0, True), (35, False))
    assert gas[0] not in interventions.selections(data, interventions.candidates(data))


def test_a_missing_speed_cannot_be_learnt_or_bridge_a_gap():
    data = log_data()
    events = interventions.candidates(data)
    data['series']['v_ego'] = signal((20.1, 42), (24, None), (28, 50), (43, None))
    assert interventions.selections(data, events) == {events[0][0]: (t(20.1), t(24))}


def test_scan_indexes_a_connect_drive_without_a_separate_find(tmp_path, monkeypatch):
    monkeypatch.setenv('COMMA_VIDEOS_DIR', str(tmp_path / 'empty'))
    segment = tmp_path / 'raw/routes' / ROUTE / '0'
    segment.mkdir(parents=True)
    (segment / 'rlog.zst').write_bytes(b'synthetic')
    (tmp_path / 'raw/connect').mkdir()
    (tmp_path / f'raw/connect/{ROUTE}.json').write_text('{}')
    data = dict(log_data(), messages=100, counts={}, gps=[[T0, 47, 8, interventions.RECORD_FROM_MS]])
    monkeypatch.setattr(drive_logs, 'extract', lambda *a, **kw: data)
    drives = drive_review.store_for(tmp_path)
    drives.scan(ROUTE)
    store = speed_review.store_for(tmp_path)
    assert [(c['kind'], c['decision']) for c in interventions.queue(store, drives)['events']] == [
        ('gas', 'auto'), ('brake', 'auto')]
    data['gps'][0][-1] -= 1
    drives.scan(ROUTE)
    with contextlib.closing(store._connect()) as db:
        assert not interventions.approved(db)


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.setenv('COMMA_VIDEOS_DIR', str(tmp_path / 'empty'))
    monkeypatch.setenv('NNSLR_PROGRESS_FILE', str(tmp_path / 'progress.json'))
    route_root = tmp_path / 'raw/routes' / ROUTE
    route_root.mkdir(parents=True)
    data = log_data()
    data['frames'] = {'ids': list(range(1200)), 'sof': [t(i / 20) for i in range(1200)]}
    path = drive_logs.extract_path(tmp_path, ROUTE, 0, 'abcd')
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    drives = drive_review.store_for(tmp_path)
    files = {'0': {'sha256': 'abcd', 'kind': 'rlog'}}
    summary = {'t0_ns': T0, 'span_ns': data['span'], 'meta': data['meta'], 'civil_ms': interventions.RECORD_FROM_MS}
    drives._run([("INSERT INTO scans(route,state,files,summary) VALUES(?,'done',?,?)",
                  (ROUTE, json.dumps(files), json.dumps(summary)))])
    interventions.prepare(tmp_path)
    return speed_review.store_for(tmp_path), drives


def test_prepare_upgrades_a_cached_scan_without_rereading_the_log(tmp_path, indexed, monkeypatch):
    store, drives = indexed
    (tmp_path / 'raw/routes' / ROUTE / '0').mkdir()
    (tmp_path / 'derived/frames' / ROUTE / '0').mkdir(parents=True)
    interventions.replace_candidates(store, ROUTE, interventions.candidates(drives.merged(ROUTE)))
    monkeypatch.setattr(drive_review.DriveReviewStore, 'scan_state', lambda *_: {'state': 'done'})
    monkeypatch.setattr(drive_review.DriveReviewStore, 'needs_scan', lambda *_: False)
    monkeypatch.setattr(drive_review.DriveReviewStore, 'scan', lambda *_: pytest.fail('unexpected log scan'))
    sign_reads.extract_reads(tmp_path, ROUTE, scan=False)
    assert [row['decision'] for row in interventions.queue(store, drives)['events']] == ['pending', 'pending']
    sign_reads.extract_reads(tmp_path, ROUTE)
    assert [row['decision'] for row in interventions.queue(store, drives)['events']] == ['auto', 'auto']


@pytest.mark.parametrize(('recorded', 'reason'), [(interventions.RECORD_FROM_MS - 1, 'historical'), (None, 'undated')])
def test_old_or_undated_recordings_stay_out_even_when_imported_again(tmp_path, indexed, recorded, reason, monkeypatch):
    store, drives = indexed
    candidates = interventions.queue(store, drives)['events']
    assert candidates
    drives._run([("UPDATE scans SET summary=json_set(summary,'$.civil_ms',?), finished_at='2027-01-01' WHERE route=?",
                  (recorded, ROUTE))])
    # Even a direct link to a previously found clip is not a way to review an old drive before the next Find.
    assert interventions.queue(store, drives, ROUTE) == {'events': [], 'scope': reason}
    assert not interventions.queue(store, drives)['events']
    with pytest.raises(speed_review.SpeedReviewError, match='newly recorded'):
        interventions.decide(store, drives, ROUTE, {'event': candidates[0]['event'], 'decision': 'skip'}, 'driver')
    monkeypatch.setattr(drives, 'merged', lambda *a, **kw: pytest.fail('opened a historical drive'))
    interventions.prepare(tmp_path)
    assert store._rows("SELECT count(*) AS n FROM speed_interventions WHERE active=1")[0]['n'] == 0


def test_a_rescan_respects_existing_blocks_and_does_not_retire_clips_on_missing_extracts(tmp_path, indexed):
    store, drives = indexed
    gas, brake = interventions.queue(store, drives)['events']
    interventions.decide(store, drives, ROUTE, {'event': brake['event'], 'decision': 'block', 'kph': 35,
                         'start_ns': t(40), 'end_ns': t(48), 'base_revision': 0, 'event_revision': 0}, 'driver')
    merged = drives.merged(ROUTE)
    merged['series']['long_active'][2][0] = t(43)  # the new automatic interval would overlap the block
    summary = drives.summary(ROUTE)
    interventions.index_drive(tmp_path, ROUTE, summary, merged)
    with pytest.raises(ValueError, match='missing or incomplete'):
        interventions.index_drive(tmp_path, ROUTE, summary, {**merged, 'segments': []})
    with contextlib.closing(store._connect()) as db:
        assert [(c['event'], c['start_ns'], c['end_ns'], c['kph']) for c in interventions.approved(db)[ROUTE]] == [
            (gas['event'], t(20), t(40), None), (brake['event'], t(40), t(48), 35)]


def test_only_intervention_road_edits_are_available_on_assisted_drives(indexed):
    store, drives = indexed
    event = interventions.queue(store, drives)['events'][0]['event']
    body = {'tap': 'start', 'at_ns': t(23), 'base_revision': 0, 'kind': 'narrow', 'intervention': event}
    with pytest.raises(speed_review.SpeedReviewError, match='sunnypilot was on'):
        speed_review.save_road(store, drives, ROUTE, {**body, 'intervention': 'missing'}, 'driver')
    with pytest.raises(speed_review.SpeedReviewError, match='sunnypilot was on'):
        speed_review.save_block(store, drives, ROUTE, {**body, 'start_ns': t(23), 'end_ns': t(26), 'kph': 40}, 'driver')
    view = speed_review.save_road(store, drives, ROUTE, body, 'driver')
    assert view['road'][0]['kind'] == 'narrow' and not view['blocks']


def test_refresh_preserves_a_persons_decision_over_automatic_intervals(tmp_path, indexed):
    store, drives = indexed
    path = f'/api/speed-review/drives/{ROUTE}/interventions'
    server = RunningServer(tmp_path, token=TOKEN, require_token=True)
    try:
        session = sign_in(server)
        server.app.panel.actions_enabled = True
        tok = {'X-Review-Token': TOKEN}
        def request(method, path, headers=session, body=None):
            status, _, data = server.request(method, path, body=body, headers=headers)
            return status, json.loads(data)

        events = request('GET', '/api/speed-review/interventions')[1]['events']
        gas, brake = events
        assert [(e['kind'], e['second'], e['decision']) for e in events] == [('gas', 20, 'auto'), ('brake', 44, 'auto')]
        assert not store.history(ROUTE)
        with contextlib.closing(store._connect()) as db:
            assert [(c['start_ns'], c['end_ns']) for c in interventions.approved(db)[ROUTE]] == [
                (t(20), t(40)), (t(44), t(60))]
        assert request('GET', '/api/speed-review/interventions?drive=' + ROUTE)[1] == {'events': events, 'scope': 'eligible'}
        assert request('GET', '/api/speed-review/interventions?drive=00000002--abcdef1234')[1] == {'events': [], 'scope': 'not_scanned'}
        detail = request('GET', path)[1]
        assert detail['vision'] == [[T0, 50]] and detail['pre_roll_ns'] == detail['post_roll_ns'] == 15 * NS
        body = {'decision': 'driver', 'event': gas['event'], 'event_revision': 0, 'start_ns': t(21), 'end_ns': t(26),
                'base_revision': detail['revision']}
        assert request('POST', path, tok, body)[0] == 403
        assert request('POST', path, {**session, 'Origin': 'http://elsewhere.example'}, body)[0] == 403
        assert request('POST', path, body={**body, 'start_ns': t(18)})[1]['error'] == 'not_driver'
        assert request('POST', path, body={**body, 'decision': 'block', 'end_ns': t(46), 'kph': 30})[1]['error'] == 'overlap'
        # A person can correct the approach even while the machine controlled it.
        assert request('POST', path, body={**body, 'decision': 'block', 'event': brake['event'], 'kph': 30,
                                           'start_ns': t(40), 'end_ns': t(46)})[1]['revision'] == 1
        assert request('POST', path, body=body)[1]['error'] == 'stale_revision'
        assert request('POST', path, body={**body, 'base_revision': 1})[1]['revision'] == 2
        interventions.prepare(tmp_path)
        # A proposal going away on a later scan cannot retract a person's approved answer.
        interventions.replace_candidates(store, ROUTE, [])
        with contextlib.closing(store._connect()) as db:
            rows = interventions.approved(db)[ROUTE]
            assert [(r['decision'], r['start_ns'], r['end_ns'], r['kph']) for r in rows] == [
                ('driver', t(21), t(26), None), ('block', t(40), t(46), 30)]
            # Withdraw the target, then reopen the queue: no stale speed block survives it.
            assert request('POST', path, body={'event': brake['event'], 'decision': 'skip',
                                               'event_revision': 1, 'base_revision': 2})[1]['revision'] == 3
            assert len(interventions.approved(db)[ROUTE]) == 1
            interventions.prepare(tmp_path)
            assert len(interventions.approved(db)[ROUTE]) == 1
            assert request('POST', path, body={'event': brake['event'], 'decision': 'auto',
                                               'event_revision': 3, 'base_revision': 3})[1]['revision'] == 4
            restored = interventions.approved(db)[ROUTE][-1]
            assert restored['decision'] == 'auto' and restored['start_ns'] == t(44) and restored['kph'] is None
        assert store.history(ROUTE)[-1]['reviewer'] == 'admin'
        server.app.panel.actions_enabled = False
        assert request('POST', path, body=body)[1]['error'] == 'actions_disabled'
    finally:
        server.close()


@pytest.mark.skipif(not os.getenv('NNSLR_TEST_BROWSER_PYTHON') or not os.getenv('NNSLR_TEST_CHROMIUM'),
                    reason='needs the local Playwright browser')
def test_review_in_browser(tmp_path, indexed, monkeypatch):
    # The real UI and review API with isolated data. No media transcoding or GPU job.
    make_report(tmp_path, keys=[(0, 20), (0, 44)])
    types = road_types.road_types_path(tmp_path, ROUTE)
    types.parent.mkdir(parents=True)
    types.write_text(''.join(json.dumps({'frame_key': f'0/{i}', 'segment_index': 0, 'output_index': i,
                                         'road_type': 'town'}) + '\n' for i in range(60)))
    interventions.replace_candidates(indexed[0], ROUTE, [])
    server = RunningServer(tmp_path, token=TOKEN, require_token=False)
    try:
        page_test = Path(__file__).with_name('intervention_browser.py')
        monkeypatch.setattr(server.app.panel, 'activities', lambda: [])
        server.app.panel.actions_enabled = True
        subprocess.run([os.environ['NNSLR_TEST_BROWSER_PYTHON'], str(page_test), str(server.port), ROUTE,
                        os.environ['NNSLR_TEST_CHROMIUM'], str(tmp_path)], check=True, timeout=90)
        history = indexed[0].history(ROUTE)
        assert [r['state'] for r in history if r['action'] == 'intervention_review'] == ['driver', 'block', 'skip', 'auto']
        assert [(r['action'], r['state']) for r in history[:1]] == [('type_corrected', 'rural')]
    finally:
        server.close()
