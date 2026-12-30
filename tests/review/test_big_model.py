"""Real panel HTTP and child process, with a fake Distill interpreter. No GPU, network or training."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from review_helpers import OTHER_ROUTE, ROUTE, RunningServer, json_of, make_report

from nnslr_tools import big_model as bm
from nnslr_tools import big_model_teacher as teacher
from nnslr_tools import big_model_train as worker
from nnslr_tools import drive_review, job_progress, localized, panel
from nnslr_tools.manifest import sha256_of

SOURCE = next(iter(bm.CATALOG))
SMALL = next(iter(bm.SMALL))
BRAIN = '2026-12-11_0837-brain-s0'
OPTIONS = {'big_task': 'tune', 'big_source': SOURCE, 'big_steps': '100', 'big_batch': '2', 'big_student': 'fresh',
           'big_brain': BRAIN}
RUN = '/api/panel/run/train_big_model'
PREPARE = '/api/panel/run/prepare_big_model'
TUNED = '20261230-125500-train_big_model'
STUDENT = '20261230-125600-train_big_model'


def recording(root, route, index):
    folder = root / 'raw/routes' / route / str(index)
    track = localized.output_dir(root, route, index)
    for directory in (folder, track):
        directory.mkdir(parents=True)
    for name in ('fcamera.hevc', 'ecamera.hevc'):
        (folder / name).touch()
    for name in ('frame_info.safetensors', 'localizer.safetensors'):
        (track / name).touch()


def trained_brain(root, name=BRAIN):
    folder = root / 'runs' / name
    folder.mkdir(parents=True)
    (folder / bm.CHECKPOINT).write_bytes(name.encode())
    (folder / 'routes.json').write_text(json.dumps([ROUTE]))
    (folder / 'result.json').write_text(json.dumps({'rate_hz': 4, 'groups': ['signs'],
        'sign_networks': {'cutter': 'test', 'classifier': 'fixture'},
        'kept': {'epoch': 2}, 'dry_run': False, 'split_sha256': 'test-split'}))
    return folder / bm.CHECKPOINT


def options(root):
    return {**OPTIONS, 'big_speeds': bm.prepared(root, BRAIN)['sha256']}


def result(root, run, task, key):
    folder = root / 'big_model/runs' / run
    folder.mkdir(parents=True)
    artifact = folder / bm.OUTPUT[task]
    artifact.write_bytes(b'fixture')
    (folder / 'result.json').write_text(json.dumps({
        'task': task, 'base': SOURCE, 'source': key, 'steps': 100, 'batch': 2, 'brain': BRAIN,
        'brain_sha256': bm.prepared(root, BRAIN)['brain_sha256'], 'speeds_sha256': options(root)['big_speeds'],
        'loss': 1.25, 'finished': '2026-12-30T12:57:00Z', 'sha256': sha256_of(artifact)}))
    return artifact


@pytest.fixture
def served(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    make_report(data)
    repo = tmp_path / 'repo'
    (repo / 'helpers').mkdir(parents=True)
    for name in ('route_status.py', '1_prepare.sh', '3_train.sh', 'update.sh'):
        shutil.copy(Path(panel.REPO) / 'helpers' / name, repo / 'helpers' / name)
    distill = tmp_path / 'distill'
    monkeypatch.setenv('NNSLR_DISTILL_ROOT', str(distill))
    monkeypatch.setenv('COMMA_VIDEOS_DIR', str(tmp_path / 'no-videos'))
    python = distill / '.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\necho "fake $* gpu=$CUDA_VISIBLE_DEVICES index=$NNSLR_GPU_INDEX"\n'
                      'echo "== 1/3 Check =="\necho "== 2/3 Train =="\n'
                      'if [ "$HOLD_FAKE_WORKER" = 1 ]; then exec sleep 15; fi\necho "== 3/3 Save =="\n')
    python.chmod(0o755)
    (repo / '.venv-gpu/bin').mkdir(parents=True)
    (repo / '.venv-gpu/bin/python').symlink_to(python)
    (distill / 'supervised').mkdir()
    for name in ('dataset.py', 'train.py', 'big_model.py', 'onnx_helpers.py', 'model_for_inference.py', 'checkpoints.py', 'model.py'):
        (distill / 'supervised' / name).touch()
    monkeypatch.setattr(panel, '_gpu_lock_holders', lambda path=None: [])
    monkeypatch.setattr(panel.Panel, 'activities', lambda self: [])
    monkeypatch.setattr(panel.Panel, 'system', lambda self: {'gpus': [{'index': 0, 'processes': 1}, {'index': 1}]})
    server = RunningServer(data)
    server.app.panel = panel.Panel(data, repo=repo)
    db = drive_review.DriveReviewStore(data)
    with sqlite3.connect(db.path) as conn:
        for route, passive in ((ROUTE, True), (OTHER_ROUTE, False)):
            summary = json.dumps({'meta': {'car': {'passive': passive}}})
            conn.execute("INSERT INTO scans(route,state,summary) VALUES (?,'done',?)", (route, summary))
            for i in range(10):
                recording(data, route, i)
    weights = trained_brain(data)
    teacher.save(data, BRAIN, sha256_of(weights), {next(iter(bm.segments(data))): [[0, 0, 36, 10.]]},
                 'test-split', bm.brain_info(data, BRAIN)['sign_networks'])
    try:
        yield server
    finally:
        server.close()


def test_inventory_excludes_assisted_drives_holdout_and_incomplete_segments(served, tmp_path):
    root = served.app.panel.root
    first = next(iter(bm.segments(root).values()))[0]
    (first / 'ecamera.hevc').unlink()
    status, _, body = served.request('GET', '/api/panel/big-model')
    data = json_of(body)
    assert status == 200 and data['segments'] == 8 and data['runs'] == []
    assert data['brains'][0]['key'] == BRAIN and data['brains'][0]['speeds'] == options(root)['big_speeds']
    assert data['sources'][0]['key'] == SOURCE and bm.REVISION in data['sources'][0]['url']
    assert {s['key']: s['sha256'] for s in data['students']} == {k: v[1] for k, v in bm.SMALL.items()}
    segments = bm.segments(root)
    worker.link_dataset(tmp_path / 'linked', segments)
    assert len(segments) == 8
    for key, (video, track) in segments.items():
        assert video.parent.name == ROUTE and hash(int(key, 16)) % 10
        linked = tmp_path / 'linked/data' / key
        assert (linked / 'fcamera.hevc').samefile(video / 'fcamera.hevc')
        assert (linked / 'localizer.safetensors').samefile(track / 'localizer.safetensors')


@pytest.mark.parametrize('task,source,student', [('tune', SOURCE, 'fresh'), ('distill', TUNED, STUDENT),
                                                 ('distill', TUNED, SMALL)])
def test_start_over_http_preserves_choices_and_reserves_one_gpu(served, task, source, student):
    service = served.app.panel
    result(service.root, TUNED, 'tune', SOURCE)
    result(service.root, STUDENT, 'distill', TUNED)
    assert bm.choices(service.root)['runs'][0]['source'] == TUNED
    body = {**options(service.root), 'big_task': task, 'big_source': source, 'big_student': student}
    status, _, data = served.request('POST', RUN, body=body)
    assert status == 200, data
    job = json_of(data)['id']
    assert bm.JOB.fullmatch(job)
    deadline = time.monotonic() + 5
    while (record := service.jobs()[0])['state'] == 'running' and time.monotonic() < deadline:
        time.sleep(.02)
    assert record['state'] == 'ok' and record['gpus'] == [1]
    expected = 'Fine-tune Impala v1.2' if task == 'tune' else 'Distill from Impala v1.2'
    assert record['label'] == expected + (' → Scarab (Crumbly Cheddar)' if student == SMALL else '')
    assert (f'fake -u -m nnslr_tools.big_model_train {source} {task} 100 2 {student} {BRAIN} '
            f'{body["big_speeds"]} gpu=1 index=1') in service.log(job, 0)['text']


def test_finished_brain_then_prepare_before_training(served):
    service = served.app.panel
    other = '2026-12-30_0900-brain-s1'
    trained_brain(service.root, other)
    body = options(service.root)
    for bad in (OPTIONS, {key: value for key, value in OPTIONS.items() if key != 'big_brain'},
                {**body, 'big_brain': other}, {**body, 'big_speeds': 'a' * 64}, {**body, 'big_brain': '../escape'}):
        assert served.request('POST', RUN, body=bad)[0] == 400
    for bad in (body, {}, {'big_brain': 'unknown'}, {'big_brain': '../escape'}):
        assert served.request('POST', PREPARE, body=bad)[0] == 400
    assert not service.jobs()
    status, _, data = served.request('POST', PREPARE, body={'big_brain': other})
    assert status == 200, data
    job = json_of(data)['id']
    deadline = time.monotonic() + 5
    while (record := service.jobs()[0])['state'] == 'running' and time.monotonic() < deadline:
        time.sleep(.02)
    assert record['state'] == 'ok' and record['gpus'] == [1]
    assert f'nnslr_tools.big_model_teacher {other} gpu=1 index=1' in service.log(job, 0)['text']


def test_no_defaults_or_arbitrary_paths_and_no_cpu_fallback(served, monkeypatch):
    body = options(served.app.panel.root)
    for change in ({'big_source': '../runs'}, {'big_steps': 100}, {'big_task': 'other'}, {'dry': True},
                   {'big_batch': '0'}, {'big_steps': '100001'}, {'big_student': TUNED}, {'big_student': None},
                   {'big_student': SMALL}, {'big_source': SMALL}, {'big_task': 'distill', 'big_student': SOURCE},
                   {'big_task': 'distill', 'big_student': '../student.onnx'},
                   {'big_task': 'distill', 'big_student': 'a' * 40}):
        assert served.request('POST', RUN, body={**body, **change})[0] == 400
    assert served.request('POST', RUN, body={})[0] == 400
    assert served.request('POST', '/api/panel/run/train_brain', body=OPTIONS)[0] == 400
    for cards in ([], [{'index': 0, 'processes': 1}]):
        monkeypatch.setattr(panel.Panel, 'system', lambda self, gpus=cards: {'gpus': gpus})
        assert served.request('POST', RUN, body=body)[0] == 409
        assert served.request('POST', PREPARE, body={'big_brain': BRAIN})[0] == 409
    assert served.app.panel.jobs() == []


def test_stop_after_restart_and_no_second_launch(served, monkeypatch):
    monkeypatch.setenv('HOLD_FAKE_WORKER', '1')
    service = served.app.panel
    body = options(service.root)
    job = service.start('train_big_model', body)['id']
    restart = panel.Panel(service.root, repo=service.repo)
    try:
        deadline = time.monotonic() + 4
        while '== 2/3' not in restart.log(job, 0)['text'] and time.monotonic() < deadline:
            time.sleep(.02)
        assert restart.jobs()[0]['stoppable']
        assert served.request('POST', RUN, body=body)[0] == 409
        assert served.request('POST', PREPARE, body={'big_brain': BRAIN})[0] == 409
        assert restart.stop(job)['stopping']
    finally:
        if service._group(job):
            service.stop(job)
    assert not bm.runs(service.root)


@pytest.mark.parametrize('key', [SOURCE, SMALL])
def test_download_pinned_verified_and_reused(tmp_path, monkeypatch, key):
    content = b'public weights'
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(bm.SMALL if key == SMALL else bm.CATALOG, key, ('Fixture', digest))
    downloads = []
    progress = []

    def get(url, timeout):
        downloads.append(url)
        response = io.BytesIO(b'wrong' if len(downloads) == 1 else content)
        response.headers = {'Content-Length': str(len(content))}
        return response

    monkeypatch.setattr(worker.urllib.request, 'urlopen', get)
    monkeypatch.setattr(worker, 'report', lambda *args: progress.append(args))
    with pytest.raises(ValueError, match='Checksum'):
        worker.checkpoint(tmp_path, key, {})
    assert not list((tmp_path / 'big_model/sources').iterdir())
    path = worker.checkpoint(tmp_path, key, {})
    assert worker.checkpoint(tmp_path, key, {}) == path
    assert path.read_bytes() == content and progress[-1][1:3] == (len(content), len(content))
    expected = (f'{bm.SMALL_BUCKET}/{digest}' if key == SMALL else
                f'{bm.REPOSITORY}/resolve/{bm.REVISION}/{SOURCE}/big_driving_supercombo.onnx')
    assert downloads == [expected] * 2


def test_corrupt_and_unfinished_results_cannot_supply_weights(served):
    root = served.app.panel.root
    artifact = result(root, TUNED, 'tune', SOURCE)
    assert worker.checkpoint(root, TUNED, bm.runs(root)) == artifact
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Checksum'):
        worker.checkpoint(root, TUNED, bm.runs(root))
    (artifact.parent / 'result.json').unlink()
    with pytest.raises(ValueError, match='finished'):
        bm.validate(root, {**options(root), 'big_source': TUNED})


def test_worker_chains_fine_tune_and_distill_and_keeps_only_complete_artifacts(served, monkeypatch):
    root = served.app.panel.root
    (root / 'tmp').mkdir(exist_ok=True)
    monkeypatch.setenv('NNSLR_DATA_ROOT', str(root))
    monkeypatch.setattr(worker.signal, 'signal', lambda *_: None)
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, set_device=lambda index: None)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, 'supervised.train', SimpleNamespace(
        write_run_info=lambda path, payload: path.write_text(json.dumps(payload))))
    cache = root / 'big_model/sources'
    cache.mkdir(parents=True)
    digest = hashlib.sha256(b'catalog').hexdigest()
    monkeypatch.setitem(bm.CATALOG, SOURCE, ('Fixture', digest))
    (cache / (digest + '.onnx')).write_bytes(b'catalog')
    small_digest = hashlib.sha256(b'small').hexdigest()
    monkeypatch.setitem(bm.SMALL, SMALL, ('Small fixture', small_digest))
    (cache / (small_digest + '.onnx')).write_bytes(b'small')
    inputs = []

    def fake_worker(directory, source, student, options, data, snapshot):
        assert [p.parent.name for p in (data / 'data').glob('*/fcamera.hevc')] == list(snapshot['rows'])
        assert snapshot['brain'] == BRAIN and len(snapshot['rows']) == 1
        inputs.append((source.read_bytes(), student.read_bytes() if student else None))
        task = options['big_task']
        if student and student.suffix == '.onnx':
            (directory / 'driving_supercombo.onnx').write_bytes(student.read_bytes() + b'-updated')
            return .25
        (directory / bm.OUTPUT[task]).write_bytes(task.encode())
        if student:
            raise InterruptedError
        return 0.375

    def run(job, task, source, student='fresh'):
        monkeypatch.setenv('NNSLR_JOB_RECORD', str(root / 'logs/panel' / (job + '.json')))
        monkeypatch.setattr(sys, 'argv', ['worker', source, task, '42', '4', student, BRAIN, options(root)['big_speeds']])
        worker.main()

    monkeypatch.setattr(worker, 'train', fake_worker)
    run(TUNED, 'tune', SOURCE)
    run(STUDENT, 'distill', TUNED)
    with pytest.raises(InterruptedError):
        run('20261230-130000-train_big_model', 'distill', SOURCE, STUDENT)
    assert inputs == [(b'catalog', None), (b'tune', None), (b'catalog', b'distill')]
    results = bm.choices(root)['runs']
    assert [r['key'] for r in results] == [STUDENT, TUNED]
    assert results[0]['source'] == TUNED and results[0]['batch'] == 4 and results[0]['loss'] == .375
    assert results[0]['brain'] == BRAIN and results[0]['speeds'] == options(root)['big_speeds']
    first = '20261230-130100-train_big_model'
    second = '20261230-130200-train_big_model'
    run(first, 'distill', TUNED, SMALL)
    run(second, 'distill', SOURCE, first)
    assert inputs[-2:] == [(b'tune', b'small'), (b'catalog', b'small-updated')]
    runs = bm.runs(root)
    assert runs[second]['student'] == first and runs[second]['student_sha256'] == runs[first]['sha256']
    assert runs[second]['student_base'] == SMALL and runs[second]['student_base_sha256'] == small_digest
    assert bm.choices(root)['runs'][0]['student_base'] == SMALL
    artifact = worker.checkpoint(root, second, runs)
    assert artifact.read_bytes() == b'small-updated-updated'
    (artifact.parent / 'result.json').write_text(json.dumps({**runs[second], 'student_base_sha256': '0' * 64}))
    assert second not in bm.runs(root)
    worker.checkpoint(root, first, runs).write_bytes(b'overwritten')
    with pytest.raises(ValueError, match='Checksum'):
        worker.checkpoint(root, first, runs)
    assert not list((root / 'tmp').iterdir())


def test_worker_steps_are_progress_not_epochs():
    action = 'train_big_model'
    log = '== 1/3 Check ==\n== 2/3 Distill the student ==\n'
    progress = job_progress.progress(action, 'running', log)
    report = {'task': 'big_model', 'done': 10, 'total': 20, 'text': 'step 10/20 · loss 0.125'}
    live = job_progress.with_step_progress(progress, action, report)
    assert live['percent'] == 50 and live['step_progress']['text'] == report['text']
    assert job_progress.progress(action, 'running', log + '== 3/3 Save ==\n')['percent'] == 95


def test_prepared_speeds_are_bound_to_the_exact_checkpoint_and_snapshot(served):
    root = served.app.panel.root
    body = options(root)
    assert worker.speed_snapshot(root, body)['brain'] == BRAIN
    weights = root / 'runs' / BRAIN / bm.CHECKPOINT
    stamp = weights.stat().st_mtime_ns
    original = weights.read_bytes()
    weights.write_bytes(b'other weights')
    os.utime(weights, ns=(stamp, stamp))
    with pytest.raises(ValueError, match='Checksum'):
        worker.speed_snapshot(root, body)
    weights.write_bytes(original)
    os.utime(weights, ns=(stamp, stamp))
    path = root / 'big_model/teachers' / BRAIN / (body['big_speeds'] + '.json')
    path.write_bytes(b'{}')
    with pytest.raises(ValueError, match='Checksum'):
        worker.speed_snapshot(root, body)


def test_teacher_uses_brain_speed_excludes_held_out_and_keeps_zero():
    drive = {'frames': [{'segment': 7, 'decoded': i * 5, 'ns': i * 250_000_000, 'present': True} for i in range(6)],
             'partitions': ['train', 'test', 'validation', 'buffer', 'train', 'train'],
             'speed_out': [0, 0, 0, 0, 3, 2], 'own_kph': [83.] * 6}
    rows = teacher.speed_rows(drive, [57, 80, 90, 40, 30, 0], [80.] * 6, {7: 'seg'}, {3, 5})
    assert rows == {'seg': [[0, 0, 57, 15.], [25, 1_250_000_000, 0, 0.]]}


def test_held_out_brain_and_distill_pictures_cannot_prime_the_teacher_memory():
    drive = {'frames': [{'segment': i} for i in [1, 1, 1, 1, 2, 3, 3]],
             'partitions': ['train', 'validation', 'buffer', 'train', 'train', 'train', 'train'], 'cuts': {6}}
    assert teacher.replay_cuts(drive, {1: 'first', 3: 'third'}, ('validation', 'test')) == {2, 5, 6}


def test_preparation_uses_selected_weights_and_their_readings_not_the_active_reader(served, monkeypatch):
    import nnslr_tools

    root = served.app.panel.root
    key, (folder, _) = next(iter(bm.segments(root).items()))
    saved = {'reader': 'original', 'epoch': 2, 'split': 'test-split', 'groups': ['signs'],
             'inputs_sha256': 'the-inputs', 'rate_hz': 4}
    drive = {'route': ROUTE, 'frames': [{'segment': int(folder.name), 'decoded': 10, 'ns': 500_000_000, 'present': True}],
             'reader': 'original', 'reader_current': False, 'inputs': {}, 'ns': [500_000_000],
             'partitions': ['train'], 'cuts': set(), 'speed_out': [0], 'own_kph': [83.]}
    model = SimpleNamespace(picture=True, to=lambda device: model, eval=lambda: model)

    def dataset(path, merged, routes, **kwargs):
        assert routes == [ROUTE] and kwargs['networks']['classifier'] == 'fixture'
        merged(ROUTE)
        return [drive]

    def predict(net, sample, pictures, **kwargs):
        assert net is model and sample['reader_current'] and sample['extra'] == ('signs',)
        assert pictures == 'camera' and kwargs['device'] == 'fixture-device'
        return {'kph': [39]}

    def load_brain(path):
        assert path == root / 'runs' / BRAIN / bm.CHECKPOINT
        return model, saved

    monkeypatch.setattr(drive_review.DriveReviewStore, 'merged', lambda *a, **kw: {'series': {'v_ego': [[0, 80.]]}})
    monkeypatch.setattr(teacher, 'report', lambda *a: None)
    monkeypatch.setattr(nnslr_tools, 'brain_targets', SimpleNamespace(
        RATE_HZ=4, HELD_OUT=('validation', 'test'), inputs_sha256=lambda: 'the-inputs', BRAIN_INPUTS=SimpleNamespace(SAME_GROUPS=()),
        read_split=lambda path: {'sha256': 'test-split'}, check_drives=lambda drives: None, dataset=dataset,
        pack_inputs=lambda data, groups, sizes: groups, brain_sizes=lambda saved: {},
        _last_at=lambda series, ns: [series[0][1]], BLOCKED_OUT=3, NO_FRAME=5), raising=False)
    monkeypatch.setattr(nnslr_tools, 'brain_train', SimpleNamespace(
        _pictures=lambda *a, **kw: 'camera', BrainFrameStore=lambda pictures, device: pictures,
        predict=predict, CHUNK=256), raising=False)
    monkeypatch.setattr(nnslr_tools, 'sign_networks', SimpleNamespace(of_brain=lambda p, networks: networks), raising=False)
    monkeypatch.setitem(sys.modules, 'nnslr_tools.brain_export', SimpleNamespace(load_brain=load_brain))
    previous = options(root)
    teacher.prepare(root, BRAIN, 'fixture-device')
    snapshot = worker.speed_snapshot(root, options(root))
    assert snapshot['rows'] == {key: [[10, 500_000_000, 39, 10.]]}
    assert snapshot['sign_networks'] == {'cutter': 'test', 'classifier': 'fixture'}
    with pytest.raises(ValueError, match='changed'):
        worker.speed_snapshot(root, previous)


def test_teacher_alignment_holds_until_next_tick_but_never_across_a_gap():
    import numpy as np

    rows = [[i, i * 50_000_000, speed, speed / 3.6] for i, speed in [(0, 36), (5, 72), (10, 0), (20, 54)]]
    times = np.arange(30) / 20 + .003
    valid, speeds, dt = worker.align_speeds(rows, times, np.array([[0, 4, 8, 12], [8, 12, 16, 20]]), 20, 4)
    assert valid.tolist() == [True, False]
    assert speeds[0].tolist() == [10., 10., 20., 0.]
    np.testing.assert_allclose(dt, .2)
    with pytest.raises(ValueError, match='camera frames'):
        worker.align_speeds(rows, times + 1, np.array([[0, 4, 8]]), 20, 4)


def test_rollout_tracks_the_speed_chosen_by_the_brain_on_real_intervals():
    import numpy as np

    actions = np.array([[0., 2., 4.], [0., -2., -4.]])
    dt = np.array([[.15, .25], [.15, .25]])
    speeds = worker.rollout_speed(actions, np.array([[10.], [10.]]), dt)
    np.testing.assert_allclose(speeds, [[10.15, 10.9], [9.85, 9.1]])
    for desired, best in [(12., 0), (8., 1)]:
        assert np.abs(speeds - desired).mean(axis=1).argmin() == best


def test_speed_batch_uses_only_the_random_samples_kept_by_both_cameras_and_teacher(monkeypatch):
    import numpy as np

    rows = [[i, i * 50_000_000, i, i / 3.6] for i in (0, 5, 10, 15)]
    snapshot = {'rate_hz': 4, 'rows': {'seg': rows}}
    temporal = np.array([[4, 8, 12], [12, 16, 20], [8, 12, 16]])
    times = np.arange(30) / 20
    ds = SimpleNamespace(CAMERA_FPS=20, decode_frames=None, _load_images=lambda *a: (0, 0, 0, np.array([False, True, True])))

    def sample():
        *_, keep = ds._load_images(None, 'data/seg', {'fcamera/t': times}, temporal[:, -1], temporal, None, 4, 2, 0)
        return {'img': temporal[keep]}, {}

    def dataset():
        yield ds._load_segment()

    ds._load_segment = sample
    monkeypatch.setitem(sys.modules, 'supervised', SimpleNamespace(dataset=ds))
    (inputs, targets), = worker.smart_batches(dataset(), snapshot)
    assert inputs['img'].tolist() == [[8, 12, 16]]
    np.testing.assert_allclose(targets['smart_mps'], np.array([[5., 10., 15.]]) / 3.6)
    np.testing.assert_allclose(targets['smart_dt'], [[.2, .2]])
    rows.pop(0)  # The only candidate left would read frame 4 from a held-out part.
    assert list(worker.smart_batches(dataset(), snapshot)) == [(None, None)]
    assert ds._load_segment is sample and ds.decode_frames is None
