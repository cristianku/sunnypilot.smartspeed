"""The brain in the panel: "Train the brain" (scripts/run_brain.sh) from Train › Brain, what it learns, its progress read from
its log (nnslr_tools.job_progress), what the labels give it, and which brains can be chosen for the car. Nothing is trained: the script is a stand-in, the log has the lines nnslr_tools.brain_train writes."""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time

import pytest

from nnslr_tools import drive_review
from nnslr_tools.job_progress import progress
from nnslr_tools.model_roles import selectable
from nnslr_tools.panel import Panel, PanelError, _run_of, _settings_of
from review_helpers import RunningServer, json_of
from test_panel import checkout, finished, full_log, root  # noqa: F401  (fixtures and helpers)

# The lines of scripts/run_brain.sh and of brain_train.py: the dry run's epoch is not a seed's.
LOG = """== Brain ==
run:          2026-11-05_1500-brain
output:       /data/runs/2026-11-05_1500-brain-s{0,1,2}
settings:     --epochs 40 --pool mean
== 1/6 Check the labels, the split and the training (CPU-only) ==
dry_run epoch 1/1 train_loss 2.8000 val_error_kph - val_accuracy - on 0 frames (always 120: 31.2, the sign: 12.4), says [] 5s
== 2/6 Explicit CUDA smoke test ==
== 3/6 Read the signs of the drives as the car does today ==
== 4/6 Train seed 0 ==
brain_s0 epoch 1/40 train_loss 2.5000 val_error_kph 11.32 val_accuracy 0.4120 on 357 frames (always 120: 31.2, the sign: 12.4), says [80, 120] 4s
brain_s0 epoch 2/40 train_loss 2.1000 val_error_kph 9.75 val_accuracy 0.5012 on 357 frames (always 120: 31.2, the sign: 12.4), says [50, 80, 120] 4s
"""


@pytest.fixture(autouse=True)
def no_cards(monkeypatch):
    """No card on this machine: a start takes none and is never refused for the server's own GPUs, busy or not."""
    monkeypatch.setattr(Panel, 'system', lambda self: {'gpu': {'processes': 0}})


# The networks in use that read the brain's signs (models/active.json): without an applicability network the brain is
# refused (#31).
IN_USE = {'cutter': 'cutter:c1/signnet', 'classifier': 'classifier:k1/classifier', 'decider': 'decider:d1/experiment-b/crop_geom'}


@pytest.fixture(autouse=True)
def sign_networks_in_use(monkeypatch):
    from nnslr_tools import preannotate
    in_use = dict(IN_USE)
    monkeypatch.setattr(preannotate, 'networks_in_use', lambda root: dict(in_use))
    return in_use


def ready_payload(gpu_processes=0):
    return {'actions_enabled': True, 'routes': [], 'reviewed_routes': 0, 'min_routes': 3,
            'system': {'gpu': {'processes': gpu_processes}}}


def brain_script(checkout):
    script = checkout / 'scripts' / 'run_brain.sh'
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text('#!/usr/bin/env bash\necho "== Brain =="\necho "run:          $1"\n'
                      'echo "choices: $NNSLR_BRAIN_WORKS $NNSLR_BRAIN_ROAD $NNSLR_BRAIN_POOL"\n'
                      'echo "road types: $NNSLR_BRAIN_TYPES"\n'
                      'echo "driver: ${NNSLR_BRAIN_DRIVER-unset}"\n'
                      'echo "init=${NNSLR_BRAIN_INIT_FROM:-fresh}"\n'
                      'echo "signs: ${NNSLR_BRAIN_CUTTER-unset} ${NNSLR_BRAIN_CLASSIFIER-unset} ${NNSLR_BRAIN_DECIDER-unset}"\n'
                      'echo "users: ${NNSLR_BRAIN_USERS-unset}"\n'
                      'echo "map: ${NNSLR_BRAIN_MAP-unset}"\n'
                      'echo "applicability: ${NNSLR_BRAIN_APPLICABILITY-unset}"\n'
                      'echo "number path: ${NNSLR_BRAIN_NUMBER_PATH-unset}"\n'
                      'echo "situation options: $NNSLR_BRAIN_PICTURE $NNSLR_BRAIN_KEEP $NNSLR_BRAIN_BALANCE"\n'
                      'echo "stand still: ${NNSLR_BRAIN_STAND-unset}"\n'
                      'echo "future speed: ${NNSLR_BRAIN_FUTURE_SPEED-unset}"\n'
                      'echo "speed tolerance: ${NNSLR_BRAIN_SPEED_TOLERANCE-unset}"\n'
                      'echo "epochs: ${NNSLR_BRAIN_EPOCHS:-40}"\n'
                      'echo "routes from: ${NNSLR_BRAIN_ROUTES_FROM-unset}"\n')
    script.chmod(0o755)
    return script


NS = 1_000_000_000


def scanned(root, route='r1', frames=True, passive=True):
    """A drive the brain can learn from (brain_targets.training_routes): its logs read to the end and, with frames, its
    frames; with passive False, sunnypilot was on. Nothing to mark: no block, the driver's own speed is the answer."""
    path = drive_review.db_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    for statement in drive_review.SCHEMA_STATEMENTS:
        connection.execute(statement)
    connection.execute("INSERT INTO scans (route, state, summary) VALUES (?, 'done', ?)",
                       (route, json.dumps({'t0_ns': 0, 'span_ns': [0, 40 * NS],
                                           'meta': {'car': {'brand': 'psa', 'passive': passive}}})))
    connection.commit()
    connection.close()
    if frames:
        listed = root / 'derived' / 'frames' / route / '0' / 'frames.jsonl'
        listed.parent.mkdir(parents=True, exist_ok=True)
        listed.write_text('{}\n')


# -- its progress -------------------------------------------------------------------------------------------------
def test_the_progress_follows_the_steps_and_the_seeds_not_the_dry_run():
    result = progress('train_brain', 'running', LOG)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'done'), ('brain_s0', 'current'), ('brain_s1', 'todo'), ('brain_s2', 'todo')]
    assert result['detail'] == 'Seed 0 · epoch 2 of 40'
    # 6 + 22 done, then 2 of the 40 epochs of the 24 of the seed.
    assert result['percent'] == pytest.approx(29.2)
    assert list(result['curves']) == ['brain_s0']
    points = result['curves']['brain_s0']['points']
    assert [(point['epoch'], point['val_error_kph'], point['val_accuracy']) for point in points] == [
        (1, 11.32, 0.412), (2, 9.75, 0.5012)]
    assert points[0]['train_loss'] == 2.5 and points[0]['seconds'] == 4


def test_a_log_of_today_has_six_steps_and_one_of_12_to_17_nov_its_road_users():
    """Since 17 Nov 2026 (#112) the script has six steps again, as before 12 Nov 2026, and no road users in its header:
    no step for them. A log of 12-17 Nov 2026 had seven, the road users the fourth: read as it was, with their step
    when on ("road users:   on") and without it when off."""
    six = ('== Brain ==\nrun:          r\nseeds:        0\n'
           '== 1/6 Check the labels, the split and the training (CPU-only) ==\n== 2/6 Explicit CUDA smoke test ==\n'
           '== 3/6 Read the signs of the drives as the car does today ==\n')
    seed = ('brain_s0 epoch 1/40 train_loss 2.5000 val_error_kph 11.32 val_accuracy 0.4120 on 357 frames '
            '(always 120: 31.2, the sign: 12.4), says [80, 120] 4s\n')
    result = progress('train_brain', 'running', six)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'current'), ('brain_s0', 'todo')]
    result = progress('train_brain', 'running', six + '== 4/6 Train seed 0 ==\n' + seed)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'done'), ('brain_s0', 'current')]
    # 6 + 22 done of 52, then 1 of the 40 epochs of the 24 of the seed.
    assert result['percent'] == pytest.approx(round((28 + 24 / 40) * 100 / 52, 1))
    seven = ('== Brain ==\nrun:          r\nseeds:        0\nroad users:   on\n'
             '== 1/7 Check the labels, the split and the training (CPU-only) ==\n== 2/7 Explicit CUDA smoke test ==\n'
             '== 3/7 Read the signs of the drives as the car does today ==\n== 4/7 Read the road users ==\n')
    result = progress('train_brain', 'running', seven)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'done'), ('users', 'current'), ('brain_s0', 'todo')]
    result = progress('train_brain', 'running', seven + '== 5/7 Train seed 0 ==\n' + seed)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'done'), ('users', 'done'), ('brain_s0', 'current')]
    # 6 + 22 + 10 done of 62, then 1 of the 40 epochs of the 24 of the seed.
    assert result['percent'] == pytest.approx(round((38 + 24 / 40) * 100 / 62, 1))
    off = seven.replace('road users:   on', 'road users:   off') + 'skip: road users off (NNSLR_BRAIN_USERS=0)\n'
    result = progress('train_brain', 'running', off + '== 5/7 Train seed 0 ==\n' + seed)
    assert [(step['key'], step['state']) for step in result['steps']] == [
        ('checks', 'done'), ('signs', 'done'), ('brain_s0', 'current')]
    assert progress('train_brain', 'ok', seven + '== 5/7 Train seed 0 ==\n' + seed)['percent'] == 100.0


def test_the_seeds_have_a_curve_each_and_a_seed_without_a_measure_still_counts():
    log = LOG + ('== 5/6 Train seed 1 ==\n'
                 'brain_s1 epoch 1/40 train_loss 2.5000 val_error_kph - val_accuracy - on 0 frames '
                 '(always 120: 31.2, the sign: 12.4), says [] 4s\n')
    result = progress('train_brain', 'running', log)
    assert [step['state'] for step in result['steps']] == ['done', 'done', 'done', 'current', 'todo']
    assert list(result['curves']) == ['brain_s0', 'brain_s1']
    assert 'val_error_kph' not in result['curves']['brain_s1']['points'][0]


def test_an_epoch_says_the_road_type_named_right_in_all_and_on_each_type():
    log = LOG + ('brain_s0 epoch 3/40 train_loss 2.0000 val_error_kph 9.10 val_accuracy 0.5200 val_types 0.8123 '
                 'val_type_town 0.9100 val_type_motorway 0.9500 on 357 frames (always 120: 31.2, the sign: 12.4), '
                 'says 3 speeds, 50-120 km/h 4s\n')
    points = progress('train_brain', 'running', log)['curves']['brain_s0']['points']
    assert points[2]['val_types'] == 0.8123 and points[2]['val_type'] == {'town': 0.91, 'motorway': 0.95}
    assert points[2]['val_error_kph'] == 9.1 and 'val_type' not in points[0]


@pytest.mark.parametrize('band', [2, 10])
def test_only_epochs_scored_with_the_band_are_labelled_as_such(tmp_path, band):
    header = tmp_path / 'brain.log'
    header.write_text(f'== Brain ==\nspeed tolerance: {band}% of moving speed (symmetric)\nsettings: --speed-tolerance\n')
    assert _settings_of(header, 'train_brain') == [f'{band}% speed tolerance']
    log = LOG + ('brain_s0 epoch 3/40 train_loss 0.05 val_error_kph 7.86 val_accuracy 0.6250 '
                 f'val_tolerance_pct {band} val_relative_error_pct 13.25 on 8 frames 4s\n')
    points = progress('train_brain', 'running', log)['curves']['brain_s0']['points']
    assert 'val_tolerance_pct' not in points[0]
    assert points[-1]['val_tolerance_pct'] == band and points[-1]['val_accuracy'] == .625
    assert points[-1]['val_relative_error_pct'] == 13.25


def test_the_reading_of_the_signs_moves_with_the_segments():
    head = LOG[:LOG.index('== 4/6')]
    result = progress('train_brain', 'running', head)
    # Nothing read yet: the 6 of the checks.
    assert result['steps'][1]['state'] == 'current' and result['percent'] == pytest.approx(6.0)
    log = head + 'road-type signs: 100/400 segments\n'
    result = progress('train_brain', 'running', log)
    assert result['step_progress']['text'] == 'as the car reads · 100 of 400 segments'
    # A quarter of its 22: the reading as the car does is the whole step, no second reading after it.
    assert result['percent'] == pytest.approx(6 + 22 * 0.25, abs=0.1)
    log += 'road-type signs: 300/400 segments\n'
    result = progress('train_brain', 'running', log)
    assert result['step_progress']['text'] == 'as the car reads · 300 of 400 segments'
    assert result['percent'] == pytest.approx(6 + 22 * 0.75, abs=0.1)
    # The seeds after it: the step is done whatever its last line said.
    assert progress('train_brain', 'running', log + LOG[LOG.index('== 4/6'):])['percent'] == pytest.approx(29.2)
    # The same NAME again from a terminal, its log written on: its step 3 starts from nothing.
    again = progress('train_brain', 'running', log + '== 3/6 Read the signs of the drives as the car does today ==\n')
    assert again['percent'] == pytest.approx(6.0) and again['step_progress'] is None


def test_a_seed_already_trained_is_a_step_done():
    log = LOG + '== 5/6 Train seed 1 ==\nskip seed 1: already trained\n== 6/6 Train seed 2 ==\n'
    assert [step['state'] for step in progress('train_brain', 'running', log)['steps']] == ['done', 'done', 'done', 'done', 'current']


# -- "Train the brain" --------------------------------------------------------------------------------------------
def test_the_brain_is_trained_from_the_train_tab_once_a_drive_has_its_logs_read(root, checkout, monkeypatch):
    panel = Panel(root, repo=checkout)
    assert panel._action_states(ready_payload(), [])['train_brain'] == {
        'label': 'Train the brain', 'allowed': False, 'reason': 'scripts/run_brain.sh is missing in this installation'}
    brain_script(checkout)
    nothing = 'no drive to learn from yet: prepare one, then Read the logs on Data › Speed review'
    assert panel._action_states(ready_payload(), [])['train_brain']['reason'] == nothing
    # Its logs read but not its frames: still nothing to learn from.
    scanned(root, frames=False)
    assert panel._action_states(ready_payload(), [])['train_brain']['reason'] == nothing
    # Read and prepared, but driven with sunnypilot on: it says so, not to prepare one.
    scanned(root, 'r3', passive=False)
    assert panel._action_states(ready_payload(), [])['train_brain']['reason'] == (
        'no drive to learn from: sunnypilot was on in every drive with its logs read (1); '
        'drive with sunnylink › Toggles › Enable sunnypilot off')
    # A dashcam drive with its logs read and its frames: nothing to mark, it is learnt.
    scanned(root, 'r2')
    assert panel._action_states(ready_payload(gpu_processes=1), [])['train_brain']['reason'] == 'the GPU is busy with another process'
    # Its labels are the driver's own speed: no switch, no block and no reviewed drive of signs.
    assert panel._action_states(ready_payload(), [])['train_brain']['allowed'] is True

    monkeypatch.setattr(panel, 'activities', lambda: [])
    job = panel.start('train_brain', None)
    done = finished(panel, job['id'])
    lines = full_log(panel, job['id']).splitlines()
    first = lines[0].split()
    assert first[:2] == ['==', 'scripts/run_brain.sh'] and re.fullmatch(r'\d{4}-\d{2}-\d{2}_\d{4}-brain', first[2])
    assert (done['state'], done['run'], done['label']) == ('ok', first[2], 'Train the brain')
    assert _run_of(panel.logs / (job['id'] + '.log'), 'train_brain') == first[2]
    # The usual choices: the roadworks and the kinds of road on, the picture as a grid; the driver's inputs are gone
    # (10 Nov 2026).
    assert {'choices: 1 1 grid', 'road types: 1', 'driver: unset'} <= set(lines)


def test_a_step_of_the_pipeline_takes_every_choice_of_the_brain(root, checkout, monkeypatch):
    # driver "off": what a page loaded before 10 Nov 2026 still sends.
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    monkeypatch.setattr(panel, 'system', lambda: {'gpu': {'processes': 0}})
    view = panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {
        'works': 'on', 'road': 'on', 'types': 'off', 'driver': 'off', 'pool': 'grid'}}]}, 'admin')
    assert view['state'] == 'running' and view['steps'][0]['options']['types'] == 'off'
    done = finished(panel, view['steps'][0]['job'])
    assert done['state'] == 'ok' and 'road types: 0' in full_log(panel, view['steps'][0]['job']).splitlines()


def test_a_start_or_a_pipeline_is_refused_while_there_is_no_dashcam_drive(root, checkout, monkeypatch):
    """Not only the button: a POST of its own and a pipeline's Brain step are refused the same way, before any job."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root, passive=False)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    monkeypatch.setattr(panel, 'system', lambda: {'gpu': {'processes': 0}})
    refused = ('No drive to learn from: sunnypilot was on in every drive with its logs read (1); '
               'drive with sunnylink › Toggles › Enable sunnypilot off.')
    with pytest.raises(PanelError) as error:
        panel.start('train_brain', None)
    assert (error.value.status, error.value.reason, error.value.message) == (409, 'not_available', refused)
    with pytest.raises(PanelError) as error:
        panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {}}]}, 'admin')
    assert (error.value.status, error.value.message) == (409, refused)
    assert not list(panel.logs.glob('*.log')) and panel.pipeline_view() is None
    scanned(root, 'r2')
    assert finished(panel, panel.start('train_brain', None)['id'])['state'] == 'ok'


def test_what_it_learns_reaches_the_script_and_is_shown_on_the_job(root, checkout, monkeypatch):
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    job = panel.start('train_brain', {'works': 'off', 'road': 'off', 'types': 'off', 'driver': 'off', 'pool': 'mean'})
    done = finished(panel, job['id'])
    assert {'choices: 0 0 mean', 'road types: 0', 'driver: unset'} <= set(full_log(panel, job['id']).splitlines())
    assert done['state'] == 'ok'
    # The job's chips, from the settings line of the script: the runs of before 10 Nov 2026 that had the driver's inputs
    # (--driver), and those of before 8 Nov that left them out (--no-driver), still say so.
    log = root / 'brain.log'
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool mean --no-works --no-road '
                   '--no-road-types --no-driver\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'no roadworks', 'no kinds of road', 'no road types',
                                                'no driver’s inputs', 'picture as a mean']
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --driver\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'driver’s inputs']
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs']
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --map-limit\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'map’s limit']
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --no-applicability\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'no applicability head']


def kept_drives(root, name, routes, *, seed=None, at=None):
    """An earlier brain run that kept its drives (brain_train.ROUTES): runs/NAME/routes.json, or with seed a seed's
    runs/NAME-sN/routes.json alone; at, its time (seconds)."""
    folder = root / 'runs' / (name if seed is None else f'{name}-s{seed}')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'routes.json').write_text(json.dumps(routes))
    if at is not None:
        import os
        os.utime(folder / 'routes.json', (at, at))


def test_the_map_limit_is_an_input_only_when_turned_on(root, checkout, monkeypatch):
    """#85, 14 Nov 2026: Train › Brain's switch "Map's limit": off unless turned on (the script's NNSLR_BRAIN_MAP), and
    only the brain takes it."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])

    def told(options):
        job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return {line for line in full_log(panel, job['id']).splitlines() if line.startswith('map:')}

    assert told({}) == {'map: 0'} and told({'map': 'off'}) == {'map: 0'}
    assert told({'map': 'on'}) == {'map: 1'}
    for wrong in ('yes', True):
        with pytest.raises(PanelError):
            panel.start('train_brain', {'map': wrong})
    with pytest.raises(PanelError) as refused:
        panel.start('train_decider', {'map': 'on'})
    assert refused.value.status == 400


def test_the_applicability_head_is_on_unless_turned_off(root, checkout, monkeypatch):
    """#89, 15 Nov 2026: Train › Brain's switch "Applicability": the brain learns whose road a speed sign is of, on unless
    turned off (the script's NNSLR_BRAIN_APPLICABILITY), and only the brain takes it."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])

    def told(options):
        job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return {line for line in full_log(panel, job['id']).splitlines() if line.startswith('applicability:')}

    assert told({}) == {'applicability: 1'} and told({'applicability': 'on'}) == {'applicability: 1'}
    assert told({'applicability': 'off'}) == {'applicability: 0'}
    for wrong in ('no', False):
        with pytest.raises(PanelError):
            panel.start('train_brain', {'applicability': wrong})
    with pytest.raises(PanelError) as refused:
        panel.start('train_decider', {'applicability': 'off'})
    assert refused.value.status == 400


def test_the_number_path_is_the_bell_unless_the_class_is_asked(root, checkout, monkeypatch):
    """#104, 16 Nov 2026: Train › Brain's Number, how the number in force reaches the answer: the bell unless the class
    is chosen (the script's NNSLR_BRAIN_NUMBER_PATH), only for the brain, and a run of the class says so on its job."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])

    def told(options):
        job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return {line for line in full_log(panel, job['id']).splitlines() if line.startswith('number path:')}

    assert told({}) == {'number path: bell'} and told({'number_path': 'bell'}) == {'number path: bell'}
    assert told({'number_path': 'class'}) == {'number path: class'}
    for wrong in ('gauss', 'on', True, ['class']):
        with pytest.raises(PanelError) as refused:
            panel.start('train_brain', {'number_path': wrong})
        assert refused.value.status == 400 and refused.value.reason == 'bad_option'
    with pytest.raises(PanelError) as refused:
        panel.start('train_decider', {'number_path': 'class'})
    assert refused.value.status == 400
    # The job's chip, from the settings line of the script: only the path that is not the usual one.
    log = root / 'brain.log'
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --number-path class\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'number on its class']
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --number-path bell\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs']


def test_the_number_path_goes_through_the_site_and_is_never_dropped(root, checkout, monkeypatch):
    """review.py's list of options: a key missing there is dropped without a word and the job starts with the usual
    path. One sent as something else than a word is refused, never dropped into a training of the bell."""
    from nnslr_tools import brain_targets
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(brain_targets, 'dataset', lambda *args, **kwargs: [])
    server = RunningServer(root)
    server.app.panel = Panel(root, repo=checkout)
    server.app.panel.activities = list
    try:
        for body in ({'number_path': 'gauss'}, {'number_path': True}, {'number_path': 1}):
            status, _, data = server.request('POST', '/api/panel/run/train_brain', body=body)
            assert status == 400 and json_of(data)['error'] == 'bad_option', body
        assert server.app.panel.jobs() == []
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={'number_path': 'class'})
        assert status == 200, data
        job = json_of(data)['id']
        finished(server.app.panel, job)
        assert 'number path: class' in full_log(server.app.panel, job).splitlines()
    finally:
        server.close()


def test_models_say_the_number_path_of_a_brain():
    """One key of brain_digest: bell for a result that says so, class for one that says it and for every brain of
    before 16 Nov 2026, whose result does not say."""
    from nnslr_tools.model_roles import brain_digest
    result = {'groups': ['signs'], 'test': {}}
    assert brain_digest(result)['number_path'] == 'class'
    assert brain_digest({**result, 'number_path': 'class'})['number_path'] == 'class'
    assert brain_digest({**result, 'number_path': 'bell'})['number_path'] == 'bell'


def test_situation_options_reach_train_and_pipeline_and_are_never_dropped(root, checkout, monkeypatch):
    from nnslr_tools import train_settings

    brain_script(checkout)
    scanned(root)
    server = RunningServer(root)
    panel = server.app.panel = Panel(root, repo=checkout)
    panel.activities = list
    choices = {'keep': 'last', 'balance': 'on', 'stand': 'on', 'future_speed': 'on', 'speed_tolerance': 'on'}
    try:
        for key in (*choices, 'picture', 'epochs'):
            for wrong in (None, True, 1, [], {}, '', 'invalid'):
                status, _, data = server.request('POST', '/api/panel/run/train_brain', body={key: wrong})
                assert (status, json_of(data)['error']) == (400, 'bad_option'), data
        for body in ({'picture': 'off'}, {'epochs': '0'}, {'epochs': '201'}, {'epochs': '1.5'}):
            status, _, data = server.request('POST', '/api/panel/run/train_brain', body=body)
            assert (status, json_of(data)['error']) == (400, 'bad_option'), data
        assert panel.jobs() == []
        train_settings.save(root, {'training': 'train_brain', 'values': {'epochs': 75}}, 'admin')
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={**choices, 'epochs': '12'})
        assert status == 200, data
        job = json_of(data)['id']
        finished(panel, job)
        assert 'situation options: 1 last 1' in full_log(panel, job)
        assert 'stand still: 1' in full_log(panel, job)
        assert 'future speed: 1' in full_log(panel, job)
        assert 'speed tolerance: 1' in full_log(panel, job)
        assert 'epochs: 12' in full_log(panel, job)
        assert train_settings.values(root, 'train_brain')['epochs'] == 75
        assert {key: panel._brain_choices({})[key] for key in
                ('NNSLR_BRAIN_PICTURE', 'NNSLR_BRAIN_KEEP', 'NNSLR_BRAIN_BALANCE', 'NNSLR_BRAIN_STAND')} == {
                     'NNSLR_BRAIN_PICTURE': '1', 'NNSLR_BRAIN_KEEP': 'best', 'NNSLR_BRAIN_BALANCE': '0',
                     'NNSLR_BRAIN_STAND': '0'}
        # #165: the encoder frozen unless asked, its last stage when asked, and any other word refused.
        assert panel._brain_choices({})['NNSLR_BRAIN_ENCODER'] == 'frozen'
        assert panel._brain_choices({'encoder': 'last'})['NNSLR_BRAIN_ENCODER'] == 'last'
        with pytest.raises(PanelError, match='encoder frozen or last'):
            panel._brain_choices({'encoder': 'all'})
        time.sleep(1.1)  # a job's log is named by its second
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={'picture': 'on', 'stand': 'off'})
        assert status == 200, data
        job = json_of(data)['id']
        finished(panel, job)
        assert 'epochs: 75' in full_log(panel, job)
        assert 'future speed: 0' in full_log(panel, job)
        assert 'speed tolerance: 0' in full_log(panel, job)
        pipeline_panel = Panel(root / 'pipeline-case', repo=checkout)
        scanned(pipeline_panel.root)
        monkeypatch.setattr(pipeline_panel, 'activities', list)
        train_settings.save(pipeline_panel.root, {'training': 'train_brain', 'values': {'epochs': 75}}, 'admin')
        pipeline_choices = {**choices, 'stand': 'off', 'epochs': '80'}
        pipeline = pipeline_panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': pipeline_choices}]}, 'admin')
        assert pipeline['steps'][0]['options'] == pipeline_choices
        job = pipeline['steps'][0]['job']
        finished(pipeline_panel, job)
        assert 'situation options: 1 last 1' in full_log(pipeline_panel, job)
        assert 'stand still: 0' in full_log(pipeline_panel, job)
        assert 'future speed: 1' in full_log(pipeline_panel, job)
        assert 'speed tolerance: 1' in full_log(pipeline_panel, job)
        assert 'epochs: 80' in full_log(pipeline_panel, job)
        with pytest.raises(PanelError, match='always uses the picture'):
            pipeline_panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'picture': 'off'}}]}, 'admin')
        with pytest.raises(PanelError, match='options of a training are strings'):
            pipeline_panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'keep': None}}]}, 'admin')
        with pytest.raises(PanelError, match='Balance and Stand still'):
            pipeline_panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'keep': 'invalid'}}]}, 'admin')
    finally:
        server.close()


def test_diagnostic_brain_cannot_be_published_and_models_show_situation(root, checkout):
    from nnslr_tools.car_release import _brain, brain_refused

    panel = Panel(root, repo=checkout)
    runs = root / 'runs' / 'diagnostic'
    runs.mkdir(parents=True)
    (runs / 'brain-last.pt').write_bytes(b'synthetic weights')
    states = dict(zip(('none yet', 'after an end', 'number, fresh', 'number, old'), (
        {'ticks': 3, 'mean_error_kph': 4, 'baseline_mean_error_kph': 7},
        {'ticks': 1, 'mean_error_kph': 8, 'baseline_mean_error_kph': 15},
        {'ticks': 1, 'mean_error_kph': 1, 'baseline_mean_error_kph': 2},
        {'ticks': 2, 'mean_error_kph': 4, 'baseline_mean_error_kph': 5},
    )))
    result = {'groups': ['signs'], 'test': {'speed': {}}, 'picture': False, 'balance': True, 'keep': 'best',
              'situation': {'validation': {'ticks': 0}, 'test': {'by': {'state': states},
                            'all': {'mean_error_by_place_kph': 6}, 'within_number': {'slope': .75}}}}
    (runs / 'result.json').write_text(json.dumps(result))
    key = 'brain:diagnostic/brain'
    panel.models_index.set_active('brain', key, who='admin', via='local')
    version, _why = panel.models_index.in_use('brain')
    assert version['picture'] is False and version['balance'] is True
    assert version['situation']['test'] == {
        'all': None, 'no_sign': {'ticks': 4, 'mean_error_kph': 5, 'baseline_mean_error_kph': 9},
        'with_sign': {'ticks': 3, 'mean_error_kph': 3, 'baseline_mean_error_kph': 4},
        'after_end_first_10s': None, 'entries': None,
        'mean_error_by_place_kph': 6, 'within_number_slope': .75}
    assert version['situation']['validation']['no_sign'] is None
    assert 'without the picture' in brain_refused(panel.models_index)
    with pytest.raises(ValueError, match='without the picture'):
        _brain(root, panel.models_index.runs, panel.models_index)


def test_the_drives_of_an_earlier_brain_reach_the_script(root, checkout, monkeypatch):
    """Drives every dashcam drive unless an earlier brain run that kept its drives is chosen (NNSLR_BRAIN_ROUTES_FROM),
    its seeds counted as that run, newest first. The script is never told of the road users (#112, 17 Nov 2026)."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    assert panel.brain_route_runs() == []
    kept_drives(root, 'b1', ['00000001--abcdef0123', '00000002--abcdef0123'], at=1000)
    kept_drives(root, 'b1', ['00000001--abcdef0123'], seed=0, at=1001)
    kept_drives(root, 'b2', ['00000003--abcdef0123'], seed=1, at=2000)
    # Not a brain run that kept its drives: no routes.json, an empty one, a broken one.
    (root / 'runs' / 'old-brain-s0').mkdir(parents=True)
    kept_drives(root, 'empty', [])
    (root / 'runs' / 'broken').mkdir()
    (root / 'runs' / 'broken' / 'routes.json').write_text('{')
    assert [(run['run'], run['drives']) for run in panel.brain_route_runs()] == [('b2', 1), ('b1', 2)]

    def told(options):
        job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return {line for line in full_log(panel, job['id']).splitlines() if line.startswith(('users:', 'routes from:'))}

    assert told({}) == {'users: unset', 'routes from: unset'}
    assert told({'routes_from': 'b2'}) == {'users: unset', 'routes from: b2'}
    assert told({'routes_from': ''}) == {'users: unset', 'routes from: unset'}
    for name in ('old-brain', 'empty', 'broken', 'b1-s0'):
        with pytest.raises(PanelError) as refused:
            panel.start('train_brain', {'routes_from': name})
        assert refused.value.reason == 'bad_option', name


def test_the_road_users_are_refused_and_a_page_of_before_still_starts(root, checkout, monkeypatch):
    """The brain no longer learns the road users (#112, 17 Nov 2026): "on", what a page loaded before sends by default,
    is refused before any job, alone or in a pipeline, never dropped into a training without them; "off" starts as
    usual, and the script is not told about them. A log of 12-17 Nov 2026 that said --no-users has no chip for it:
    no brain of today learns them."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    for options in ({'users': 'on'}, {'users': 'on', 'works': 'off'}):
        with pytest.raises(PanelError) as refused:
            panel.start('train_brain', options)
        assert refused.value.status == 400 and refused.value.reason == 'bad_option'
        assert refused.value.message == 'The brain no longer learns the road users (17 Nov 2026): reload the page.'
    with pytest.raises(PanelError) as refused:
        panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'users': 'on'}}]}, None)
    assert refused.value.status == 400 and refused.value.reason == 'bad_option'
    assert 'road users' in refused.value.message
    assert panel.jobs() == []
    job = panel.start('train_brain', {'users': 'off'})
    finished(panel, job['id'])
    assert {'choices: 1 1 grid', 'users: unset'} <= set(full_log(panel, job['id']).splitlines())
    log = root / 'brain.log'
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --no-users\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs']


def test_the_drivers_inputs_are_refused_and_a_page_of_before_still_starts(root, checkout, monkeypatch):
    """No brain takes the pedals nor the car's speed since 10 Nov 2026: "on" is refused before any job, alone or in a
    pipeline; "off", what a page loaded before sends, starts as usual, and the script is not told about them."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    with pytest.raises(PanelError) as refused:
        panel.start('train_brain', {'driver': 'on'})
    assert refused.value.status == 400 and refused.value.reason == 'bad_option'
    assert 'followed your speed' in refused.value.message
    with pytest.raises(PanelError) as refused:
        panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'driver': 'on'}}]}, None)
    assert refused.value.status == 400 and panel.jobs() == []
    job = panel.start('train_brain', {'driver': 'off'})
    finished(panel, job['id'])
    assert {'choices: 1 1 grid', 'driver: unset'} <= set(full_log(panel, job['id']).splitlines())


@pytest.mark.parametrize('options', [{'works': 'x'}, {'road': 'no'}, {'driver': 'maybe'}, {'pool': 'max'}, {'works': ['on']},
                                     {'road': ['off']}, {'pool': {'a': 1}}, {'users': 'on'}, {'users': 'maybe'},
                                     {'users': True}, {'routes_from': 'no-such-run'}, {'routes_from': '../runs'},
                                     {'routes_from': 3}])
def test_bad_choices_are_refused_before_it_starts(root, checkout, monkeypatch, options):
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    with pytest.raises(PanelError) as refused:
        panel.start('train_brain', options)
    assert refused.value.status == 400 and refused.value.reason == 'bad_option'
    assert panel.jobs() == []


@pytest.mark.parametrize('key,value', [('works', 'off'), ('road', 'off'), ('driver', 'off'), ('pool', 'mean'),
                                       ('users', 'off'), ('routes_from', 'b1'), ('number_path', 'class')])
def test_its_choices_are_refused_on_another_training(root, checkout, key, value):
    with pytest.raises(PanelError) as refused:
        Panel(root, repo=checkout).start('train_decider', {key: value})
    assert refused.value.reason == 'bad_option'


def test_it_is_a_step_of_the_pipeline_with_its_choices(root, checkout, monkeypatch):
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    with pytest.raises(PanelError) as refused:
        panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'pool': 'max'}}]}, None)
    assert refused.value.status == 400
    view = panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'works': 'off', 'pool': 'mean'}}]}, None)
    assert view['steps'][0]['action'] == 'train_brain'
    job = next(item for item in panel.jobs() if item['action'] == 'train_brain')
    finished(panel, job['id'])
    assert 'choices: 0 1 mean' in full_log(panel, job['id']).splitlines()


def brain_run(root, name, *, groups=('signs', 'plate', 'hour'), finished=True, start=None):
    """A brain of Models: its weights, and with finished its result.json."""
    run = root / 'runs' / name
    run.mkdir(parents=True)
    (run / 'brain-last.pt').write_text('weights')
    if finished:
        (run / 'result.json').write_text(json.dumps({'groups': list(groups), 'seed': 1, 'test': {}, 'split_sha256': 'a' * 64,
                                                     'start': start}))


def test_it_goes_on_from_a_finished_brain_of_models(root, checkout, monkeypatch):
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    brain_run(root, 'b1-s1')
    brain_run(root, 'b0-s1', groups=('signs', 'pedals', 'speed'))
    brain_run(root, 'b2-s0', finished=False)

    def init_of(options, pipeline=False):
        if pipeline:
            panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': options}]}, None)
            job = next(item for item in panel.jobs() if item['action'] == 'train_brain' and item['state'] == 'running')
        else:
            job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return re.search(r'^init=(.*)$', full_log(panel, job['id']), re.M).group(1)

    # The usual start, as before: nothing in the environment; a brain of Models by its id: its weights, alone or in a step.
    assert init_of({}) == init_of({'start': 'fresh'}) == 'fresh'
    assert init_of({'start': 'brain:b1-s1/brain', 'pool': 'mean'}).endswith('/runs/b1-s1/brain-last.pt')
    assert init_of({'start': 'brain:b1-s1/brain'}, pipeline=True).endswith('/runs/b1-s1/brain-last.pt')
    # One that took your pedals and the car's speed too: the new one leaves those inputs out.
    assert init_of({'start': 'brain:b0-s1/brain'}).endswith('/runs/b0-s1/brain-last.pt')
    refused = {'brain:b2-s0/brain': 'That network has not finished its training: choose a finished one.',
               'cutter:b1-s1/signnet': 'Unknown network to start from: choose one of Models.',
               '/etc/passwd': 'Unknown network to start from: choose one of Models.'}
    for start, message in refused.items():
        with pytest.raises(PanelError) as error:
            panel.start('train_brain', {'start': start})
        assert (error.value.status, error.value.message) == (400, message), start
    # Models say what a brain went on from; the job's chip too.
    brain_run(root, 'b3-s0', start={'path': '/d/runs/b1-s1/brain-last.pt', 'run': 'b1-s1', 'epoch': 39,
                                    'split_sha256': 'a' * 64})
    found = {entry['id']: entry for entry in panel.models_index.artifacts(('brain',))['brain']}
    assert (found['brain:b3-s0/brain']['initialization'], found['brain:b3-s0/brain']['start']) == \
        ('start', {'run': 'b1-s1', 'epoch': 39, 'another_split': False})
    assert (found['brain:b1-s1/brain']['initialization'], found['brain:b1-s1/brain']['start']) == ('ImageNet', None)
    log = root / 'brain.log'
    log.write_text('== scripts/run_brain.sh r\nrun:          r\nsettings:     --epochs 40 --pool grid --init-from '
                   '/d/runs/b1-s1/brain-last.pt\n')
    assert _settings_of(log, 'train_brain') == ['40 epochs', 'from b1-s1']


def test_a_brain_training_started_from_a_terminal_has_the_progress_of_its_run_log(root, checkout):
    panel = Panel(root, repo=checkout)
    log = root / 'runs' / '2026-11-05_1500-brain' / 'brain.log'
    log.parent.mkdir(parents=True)
    log.write_text(LOG)
    payload = {'jobs': [], 'activities': [{'group': 'train', 'label': 'brain training', 'pid': 1}]}
    panel._terminal_training(payload)
    assert payload['activities'][0]['progress']['detail'] == 'Seed 0 · epoch 2 of 40'


# -- what can go to the car ---------------------------------------------------------------------------------------
def test_a_brain_that_takes_the_drivers_inputs_cannot_be_chosen():
    """With the car's speed in, the brain of 10 Nov 2026 followed his speed: one that takes the pedals or the speed stays
    in its run, to compare, and cannot be put in use; its groups as names or as [name, size]."""
    usual = {'role': 'brain', 'finished': True, 'groups': ['signs', 'plate', 'hour', 'lead', 'country']}
    assert selectable(usual) == (True, None)
    assert selectable({**usual, 'groups': None}) == (True, None)
    for groups in ([*usual['groups'], 'pedals', 'speed'], [*usual['groups'], 'speed'], [*usual['groups'], 'pedals'],
                   [[name, 1] for name in [*usual['groups'], 'speed']]):
        assert selectable({**usual, 'groups': groups}) == (False, 'takes_the_driver'), groups
    assert selectable({**usual, 'groups': [*usual['groups'], 'engaged', 'motion']}) == (True, None)
    assert selectable({**usual, 'finished': False}) == (False, 'not_finished')


# -- the signs it reads -------------------------------------------------------------------------------------------
def test_road_type_signs_labelled_reads_every_drive_the_brain_learns_from(root, monkeypatch, capsys):
    from nnslr_tools import brain_targets, cli, road_type_signs
    asked = []
    monkeypatch.setattr(road_type_signs, 'build_signs', lambda data, routes, **kwargs: asked.append(routes) or {})
    monkeypatch.setattr(brain_targets, 'training_routes', lambda data: [])
    assert cli.main(['road-type-signs', '--labelled', '--data-root', str(root)]) == 2
    assert 'no drive to learn from' in capsys.readouterr().err and asked == []
    # A drive is the brain's without a mark of Speed review (read_labels is not asked).
    monkeypatch.setattr(brain_targets, 'read_labels', lambda data: pytest.fail('read_labels asked'))
    monkeypatch.setattr(brain_targets, 'training_routes', lambda data: ['r1', 'r2'])
    assert cli.main(['road-type-signs', '--labelled', '--data-root', str(root)]) == 0
    assert asked == [['r1', 'r2']]


# -- the command line ---------------------------------------------------------------------------------------------
def test_train_brain_has_no_drivers_inputs(tmp_path, monkeypatch, capsys):
    """nnslr train-brain: the driver's inputs are gone since 10 Nov 2026, train_brain is not asked about them and
    --driver, --no-driver are no flags any more. Nothing is trained: brain_train is a stand-in."""
    import types

    import nnslr_tools
    from nnslr_tools import cli
    asked = []
    measure = {'speed': 1.0, 'speeds_said': [80], 'one_speed': 2.0, 'follow_the_sign': 3.0}

    def train_brain(*args, **kwargs):
        asked.append(kwargs)
        return {'train': measure, 'validation': measure, 'test': measure,
                'validation_swapped': measure, 'test_swapped': measure}
    fake = types.SimpleNamespace(EPOCHS=40, train_brain=train_brain)
    monkeypatch.setitem(sys.modules, 'nnslr_tools.brain_train', fake)
    monkeypatch.setattr(nnslr_tools, 'brain_train', fake, raising=False)
    command = ['train-brain', '--data-root', str(tmp_path / 'data'), '--run-dir', str(tmp_path / 'out')]
    cli.main(command)
    assert len(asked) == 1 and 'driver' not in asked[0]
    assert tuple(asked[0][key] for key in ('picture', 'keep', 'balance')) == (True, 'best', False)
    cli.main([*command, '--no-picture', '--keep', 'last', '--balance'])
    assert tuple(asked[1][key] for key in ('picture', 'keep', 'balance')) == (False, 'last', True)
    for flag in ('--driver', '--no-driver'):
        with pytest.raises(SystemExit):
            cli.main([*command, flag])
    with pytest.raises(SystemExit):
        cli.main([*command, '--keep', 'invalid'])
    assert len(asked) == 2


# -- what the labels give it --------------------------------------------------------------------------------------
def test_the_labels_say_the_drives_to_read_again_and_a_problem_is_words(root, checkout, monkeypatch):
    from nnslr_tools import brain_targets
    panel = Panel(root, repo=checkout)
    rows = [{'route': 'r1', 'reader_current': False}, {'route': 'r2', 'reader_current': True}]
    monkeypatch.setattr(brain_targets, 'dataset', lambda *args, **kwargs: [])
    monkeypatch.setattr(brain_targets, 'summary', lambda drives: {'partitions': {}, 'drives': rows})
    # The networks in use not exported yet for the brain (sign_networks): every drive is read again first.
    assert panel.brain_labels()['to_read'] == 2
    from nnslr_tools import sign_networks
    seen = []
    monkeypatch.setattr(sign_networks, 'exported', lambda root, ids: seen.append(ids) or root / 'set')
    labels = panel.brain_labels()
    assert labels['to_read'] == 1 and seen == [{part: IN_USE[part] for part in ("cutter", "classifier")}]
    assert labels['training'] == {'drives': 0, 'hours': 0.0, 'sunnypilot_on': 0}
    # The names of the kinds of road, the first ones while Speed review has no file yet (a person or a vehicle crossing
    # our path among them since #112).
    assert labels['road_labels'] == {'narrow': 'Narrow road', 'country': 'Country road', 'gravel': 'Gravel road',
                                     'potholes': 'Potholes', 'speed_bump': 'Speed bump',
                                     'person_crossing': 'Person crossing', 'vehicle_crossing': 'Vehicle crossing'}

    def broken(*args, **kwargs):
        raise OSError('the sunnypilot clone is missing')
    monkeypatch.setattr(brain_targets, 'dataset', broken)
    assert panel.brain_labels() == {'problem': 'the sunnypilot clone is missing', 'same_drives': []}


def test_the_labels_and_the_choices_go_through_the_site(root, checkout, monkeypatch):
    from nnslr_tools import brain_targets
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(brain_targets, 'dataset', lambda *args, **kwargs: [])
    server = RunningServer(root)
    server.app.panel = Panel(root, repo=checkout)
    server.app.panel.activities = list
    try:
        # Train › Brain's own button: a wrong choice is refused, never dropped (nothing starts).
        for body in ({'pool': 'max'}, {'types': 'maybe'}):
            status, _, data = server.request('POST', '/api/panel/run/train_brain', body=body)
            assert status == 400 and json_of(data)['error'] == 'bad_option', body
        status, _, data = server.request('POST', '/api/panel/run/train_brain',
                                         body={'works': 'off', 'road': 'off', 'pool': 'mean'})
        assert status == 200, data
        job = json_of(data)['id']
        finished(server.app.panel, job)
        assert 'choices: 0 0 mean' in full_log(server.app.panel, job).splitlines()
        status, _, data = server.request('GET', '/api/panel/brain-labels')
        assert status == 200 and json_of(data)['to_read'] == 0
        assert json_of(data)['training'] == {'drives': 1, 'hours': 0.01, 'sunnypilot_on': 0}
        # The drives of an earlier brain go through the site (review.py's list of options), and so do the road users
        # of a page loaded before 17 Nov 2026 (#112): "off" starts, "on" is refused, never dropped.
        time.sleep(1.1)  # a job's log is named by its second
        kept_drives(root, 'b1', ['00000001--abcdef0123'])
        assert [run['run'] for run in json_of(server.request('GET', '/api/panel/brain-labels')[2])['same_drives']] == ['b1']
        jobs = len(server.app.panel.jobs())
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={'users': 'on', 'routes_from': 'b1'})
        assert status == 400 and json_of(data)['error'] == 'bad_option', data
        assert len(server.app.panel.jobs()) == jobs
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={'users': 'off', 'routes_from': 'b1'})
        assert status == 200, data
        job = json_of(data)['id']
        finished(server.app.panel, job)
        assert {'users: unset', 'routes from: b1'} <= set(full_log(server.app.panel, job).splitlines())
        status, _, data = server.request('POST', '/api/panel/run/train_brain', body={'routes_from': 'nope'})
        assert status == 400 and json_of(data)['error'] == 'bad_option'
    finally:
        server.close()


def test_models_say_whether_a_brain_reads_the_plates():
    from nnslr_tools.model_roles import brain_digest
    result = {'groups': ['signs', 'plate'], 'test': {}}
    assert brain_digest(result)['plates'] is False  # a brain trained before there were plates
    assert brain_digest({**result, 'plates': False})['plates'] is False
    assert brain_digest({**result, 'plates': True})['plates'] is True
    assert brain_digest(result)['hours'] is False
    assert brain_digest({**result, 'hours': True})['hours'] is True


def test_models_say_how_the_car_steps_a_brain():
    from nnslr_tools.model_roles import brain_digest
    old = brain_digest({'groups': ['signs'], 'test': {}})  # a brain of before 8 Nov 2026
    assert (old['rate_hz'], old['ahead'], old['hidden'], old['kph']) == (1.0, False, None, {'from': 5, 'to': 200, 'step': 5})
    new = brain_digest({'groups': ['signs'], 'test': {}, 'rate_hz': 4, 'ahead': True, 'hidden': 128,
                        'kph': {'from': 1, 'to': 200, 'step': 1}})
    assert (new['rate_hz'], new['ahead'], new['hidden'], new['kph']) == (4, True, 128, {'from': 1, 'to': 200, 'step': 1})


def sign_network_entries(panel, monkeypatch):
    """Models with a SignNet of the car and an old Detector, a classifier and an old Reader, a whole applicability run and
    a smoke run."""
    entries = {
        'cutter': [{'id': 'cutter:c2/signnet', 'run': 'c2', 'part': 'signnet', 'finished': True, 'kind': 'signnet',
                    'fits_the_car': True},
                   {'id': 'cutter:c0/detector', 'run': 'c0', 'part': 'detector', 'finished': True, 'kind': 'detector'}],
        'classifier': [{'id': 'classifier:k2/classifier', 'run': 'k2', 'part': 'classifier', 'finished': True},
                       {'id': 'classifier:k0/reader', 'run': 'k0', 'part': 'reader', 'finished': True},
                       {'id': 'classifier:k3/classifier', 'run': 'k3', 'part': 'classifier', 'finished': False}],
        'decider': [{'id': 'decider:d2/experiment-b/crop_geom', 'run': 'd2', 'part': 'experiment-b/crop_geom',
                     'finished': True, 'smoke_limit': None},
                    {'id': 'decider:d3/experiment-b/crop_geom', 'run': 'd3', 'part': 'experiment-b/crop_geom',
                     'finished': True, 'smoke_limit': 20}]}
    monkeypatch.setattr(panel.models_index, 'artifacts', lambda roles=tuple(entries): {role: entries.get(role, []) for role in roles})


def test_the_networks_that_read_its_signs_are_chosen_and_reach_the_script(root, checkout, monkeypatch, sign_networks_in_use):
    """Train › Brain's Signs: the cutter and the classifier that read the signs it learns from (#31), those in use when
    none is given (the script takes them), else finished versions of Models the comma runs. No applicability network
    since #90: the brain reads every sign."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    sign_network_entries(panel, monkeypatch)

    def signs_of(options, pipeline=False):
        if pipeline:
            panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': options}]}, None)
            job = next(item for item in panel.jobs() if item['action'] == 'train_brain' and item['state'] == 'running')
        else:
            job = panel.start('train_brain', options)
        finished(panel, job['id'])
        time.sleep(1.1)  # a job's log is named by its second
        return re.search(r'^signs: (.*)$', full_log(panel, job['id']), re.M).group(1)

    assert signs_of({}) == 'unset unset unset'
    chosen = {'sign_cutter': 'cutter:c2/signnet', 'sign_classifier': 'classifier:k2/classifier'}
    assert signs_of(chosen) == 'cutter:c2/signnet classifier:k2/classifier unset'
    assert signs_of({'sign_classifier': 'classifier:k2/classifier'}, pipeline=True) == 'unset classifier:k2/classifier unset'
    refused = {('sign_cutter', 'cutter:c0/detector'): 'The comma reads its signs with a SignNet of its band and grid.',
               ('sign_classifier', 'classifier:k0/reader'): 'The comma reads its signs with a classifier with “not a sign”.',
               ('sign_classifier', 'classifier:k3/classifier'): 'That network has not finished its training: choose a finished one.',
               ('sign_cutter', 'decider:d2/experiment-b/crop_geom'): 'Unknown network to read the signs with: choose one of Models.'}
    for (key, value), message in refused.items():
        with pytest.raises(PanelError) as error:
            panel.start('train_brain', {key: value})
        assert (error.value.status, error.value.message) == (400, message), (key, value)
    # Without an applicability network in use the brain goes all the same: it needs none.
    del sign_networks_in_use['decider']
    assert signs_of({}) == 'unset unset unset'
    # An applicability network sent as before never reaches the script.
    assert signs_of({'sign_decider': 'decider:d2/experiment-b/crop_geom'}) == 'unset unset unset'
    # Only the brain takes them.
    with pytest.raises(PanelError) as error:
        panel.start('train_decider', {'sign_cutter': 'cutter:c2/signnet'})
    assert error.value.status == 400


def test_models_say_which_networks_read_a_brains_signs():
    from nnslr_tools.model_roles import brain_digest
    base = {'groups': ['signs'], 'test': {}}
    assert brain_digest(base)['sign_networks'] is None
    networks = {'cutter': 'cutter:c1/signnet', 'classifier': 'classifier:k1/classifier', 'decider': 'decider:d1/x'}
    assert brain_digest({**base, 'sign_networks': networks})['sign_networks'] == networks
    assert brain_digest({**base, 'sign_networks': {'cutter': 'cutter:c1/signnet'}})['sign_networks'] is None


def test_models_keep_the_two_networks_a_brain_records_since_15_nov():
    """#104: a brain records the cutter and the classifier alone since #90 (no applicability network). Models asked for
    all three and kept nothing, so Publish checked no network of such a brain."""
    from nnslr_tools.model_roles import brain_digest
    base = {'groups': ['signs'], 'test': {}}
    networks = {'cutter': 'cutter:c1/signnet', 'classifier': 'classifier:k1/classifier'}
    assert brain_digest({**base, 'sign_networks': networks})['sign_networks'] == networks
    # A part that is no id is left out; without the cutter or the classifier nothing is kept.
    assert brain_digest({**base, 'sign_networks': {**networks, 'decider': None}})['sign_networks'] == networks
    assert brain_digest({**base, 'sign_networks': {'classifier': networks['classifier'],
                                                   'decider': 'decider:d1/x'}})['sign_networks'] is None


def test_a_step_of_the_pipeline_takes_the_number_path(root, checkout, monkeypatch):
    """#104: the page sends number_path with every brain step; the pipeline's own list of a step's options must have it."""
    panel = Panel(root, repo=checkout)
    brain_script(checkout)
    scanned(root)
    monkeypatch.setattr(panel, 'activities', lambda: [])
    monkeypatch.setattr(panel, 'system', lambda: {'gpu': {'processes': 0}})
    view = panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {
        'works': 'on', 'road': 'on', 'types': 'on', 'pool': 'grid', 'number_path': 'class', 'users': 'off',
        'applicability': 'on'}}]}, 'admin')
    done = finished(panel, view['steps'][0]['job'])
    assert done['state'] == 'ok'
    assert 'number path: class' in full_log(panel, view['steps'][0]['job']).splitlines()
    assert view['steps'][0]['options']['number_path'] == 'class'
    with pytest.raises(PanelError) as refused:
        panel.start_pipeline({'steps': [{'action': 'train_brain', 'options': {'number_path': 'gauss'}}]}, 'admin')
    assert refused.value.status == 400


def test_the_models_tab_gets_the_number_path_of_a_brain(root, checkout):
    """#104: Models › Brain › Details tells the two kinds of brain apart by the version's number_path."""
    panel = Panel(root, repo=checkout)
    brain_run(root, 'b1-s0')
    run = root / 'runs' / 'b2-s0'
    run.mkdir(parents=True)
    (run / 'brain-last.pt').write_text('weights')
    (run / 'result.json').write_text(json.dumps({
        'groups': ['signs'], 'seed': 0, 'test': {}, 'number_path': 'bell',
        'trust': {'start': {}, 'kept': {'trust': {'weights_l2': 1.0, 'weights_l1': 2.0, 'bias': 0.1}}}}))
    found = {entry['id']: entry for entry in panel.models_index.artifacts(('brain',))['brain']}
    assert found['brain:b2-s0/brain']['number_path'] == 'bell' and found['brain:b1-s0/brain']['number_path'] == 'class'
    versions = {version['id']: version for role in panel.models_index.index()['roles'] if role['role'] == 'brain'
                for version in role['versions']}
    assert versions['brain:b2-s0/brain']['number_path'] == 'bell'
    assert versions['brain:b1-s0/brain']['number_path'] == 'class'


def replay_script(checkout):
    script = checkout / 'scripts' / 'run_brain_replay.sh'
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text('#!/usr/bin/env bash\necho "== Replay of the brain $1 on GPU ${NNSLR_GPU_INDEX:-0}: validation and test =="\n')
    script.chmod(0o755)
    return script


def test_only_a_matching_replay_can_supply_a_missing_tolerance_score(root, checkout):
    index = Panel(root, repo=checkout).models_index
    run = root / 'runs' / 'test-brain-s0'
    run.mkdir(parents=True)
    (run / 'brain-last.pt').write_bytes(b'synthetic weights')
    old = {'frames': 10, 'right': .2, 'mean_error_kph': 7.5}
    scored = {**old, 'right': .6, 'right_2kph': .2, 'tolerance_pct': 10}
    result = {'groups': ['signs'], 'speed_loss': {'tolerance_pct': 10},
              'test': {'speed': old}, 'validation': {'speed': scored}}
    (run / 'result.json').write_text(json.dumps(result))

    def version():
        return next(v for v in index.artifacts(('brain',))['brain'] if v['run'] == run.name)

    assert version()['test'] == old
    assert version()['validation'] == scored
    for change in ({'ticks': 12}, {'right_2kph': .1}, {'mean_error_kph': 8}, {'tolerance_pct': 20}, {}):
        replay = {'run': run.name, 'partition': 'test', 'situation': {'all': {**scored, 'ticks': 10, **change}}}
        (run / 'replay-test.json').write_text(json.dumps(replay))
        assert version()['test'] == (old if change else scored)
    (run / 'replay-test.json').unlink()
    assert version()['test'] == old
    # A later replay can cover more frames after the driver fills gaps in the road types.
    original = run / 'replay-original-test.json'
    original.write_text(json.dumps(replay))
    current = {**replay, 'situation': {'all': {**scored, 'ticks': 12, 'right': .5}}}
    (run / 'replay-test.json').write_text(json.dumps(current))
    assert version()['test'] == scored
    assert version()['replay']['test']['speed']['frames'] == 12
    for invalid in ({'run': 'other-brain-s0'}, {'partition': 'validation'}, {'situation': current['situation']}):
        original.write_text(json.dumps({**replay, **invalid}))
        assert version()['test'] == old


def test_a_trained_brain_is_replayed_from_models_and_its_replay_shows_there(root, checkout):
    """Models › brain › Replay (#116): brain_replay takes the run of a trained brain, refuses anything else, runs
    scripts/run_brain_replay.sh with it, and Models reads its replay-<partition>.json."""
    replay_script(checkout)
    panel = Panel(root, repo=checkout)
    run = root / 'runs' / '2026-11-17_1935-brain-s0'
    run.mkdir(parents=True)
    (run / 'brain-last.pt').write_bytes(b'synthetic weights')
    (run / 'result.json').write_text(json.dumps({'groups': ['signs'], 'test': {'speed': {}}}))
    dry = root / 'runs' / 'dry'
    dry.mkdir()
    (dry / 'brain-last.pt').write_bytes(b'synthetic weights')
    (dry / 'result.json').write_text(json.dumps({'groups': ['signs'], 'test': {'speed': {}}, 'dry_run': True}))
    for options, message in (({}, 'Choose the brain'), ({'replay': None}, 'Choose the brain'),
                             ({'replay': '../etc'}, 'Choose the brain'), ({'replay': 'missing'}, 'not a trained brain'),
                             ({'replay': 'dry'}, 'dry run')):
        with pytest.raises(PanelError, match=message):
            panel.start('brain_replay', options)
    with pytest.raises(PanelError, match='does not take a brain'):
        panel.start('regression', {'replay': run.name})
    job = panel.start('brain_replay', {'replay': run.name})
    finished(panel, job['id'])
    assert 'Replay of the brain 2026-11-17_1935-brain-s0 on GPU' in full_log(panel, job['id'])
    assert _run_of(panel.logs / (job['id'] + '.log'), 'brain_replay') == run.name

    situation = {'all': {'ticks': 10, 'mean_error_kph': 9, 'baseline_mean_error_kph': 18,
                         'type_baseline_mean_error_kph': 11},
                 'by': {'state': {'none yet': {'ticks': 4, 'mean_error_kph': 10, 'baseline_mean_error_kph': 30}}},
                 'after_end': {'0-10s': {'ticks': 2, 'mean_error_kph': 16, 'baseline_mean_error_kph': 22}},
                 'entries': {'ramp': {'entries': 3, 'phases': {'before': {'ticks': 5, 'brain_minus_driver_kph': 4},
                                                               'first 10 s': {'ticks': 5, 'brain_minus_driver_kph': 8}}},
                             'merge': {'entries': 0, 'phases': {}}},
                 'within_number': {'slope': .9}}
    (run / 'replay-test.json').write_text(json.dumps({
        'partition': 'test', 'passages': 68, 'number_use': {'trust_median': .29, 'argmax_changed_share': .47},
        'decoders': {'test': {'argmax': {'mean_error_kph': 9.4}, 'median': {'mean_error_kph': 9.1}}},
        'decision': None, 'situation': situation}))
    version = next(entry for entry in panel.models_index.artifacts(('brain',))['brain'] if entry['run'] == run.name)
    assert version['replay']['validation'] is None
    test = version['replay']['test']
    assert test['decoders'] == {'argmax': 9.4, 'median': 9.1} and test['argmax_changed_share'] == .47
    assert test['situation']['all'] == {'ticks': 10, 'mean_error_kph': 9, 'baseline_mean_error_kph': 18,
                                        'type_baseline_mean_error_kph': 11}
    assert test['situation']['after_end_first_10s'] == {'ticks': 2, 'mean_error_kph': 16, 'baseline_mean_error_kph': 22}
    assert test['situation']['entries'] == {'ramp': {'entries': 3, 'before': 4, 'first 10 s': 8}}
