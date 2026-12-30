"""Training › Big Model. The panel and its isolated Distill worker share this contract."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from nnslr_tools import localized

PREPARE_OPTIONS = ('big_brain',)
OPTIONS = ('big_source', 'big_task', 'big_steps', 'big_batch', 'big_student', 'big_brain', 'big_speeds')
ACTION_OPTIONS = {'prepare_big_model': PREPARE_OPTIONS, 'train_big_model': OPTIONS}
CHECKPOINT = 'brain-last.pt'  # The epoch actually kept by Training › Brain, including "Keep best".
BRAIN = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}-brain(?:-[a-zA-Z0-9_-]+)?')
SHA = re.compile('[0-9a-f]{64}')
JOB = re.compile(r'[0-9]{8}-[0-9]{6}-train_big_model')
OUTPUT = {'tune': 'big_driving_supercombo.onnx', 'distill': 'supercombo.pt'}
SMALL_OUTPUT = 'driving_supercombo.onnx'
SMALL_BUCKET = 'https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256'
# commaai/openpilot revision -> name and LFS oid of openpilot/selfdrive/modeld/models/driving_supercombo.onnx.
# Scarab is the rename of Crumbly Cheddar (identical tensors). Earlier plan-only models lack the action head.
SMALL = {
    '64dce15d2592b306701995c1ab32ed09e2802be0': ('Scarab (Crumbly Cheddar) · 14 Dec 2026', '586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c'),
    'e170f08049b4d91f595a0a11378b0cf030f3afb1': ('Smoked Cheddar · 24 Nov 2026', '1fde7dcba06458495ceefed58cc62757ffa236972eb38446540208704d4c3716'),
    'b3ab22efe1be5d6c0ad46503f0985b26f8b7a36f': ('Sharp Cheddar · 17 Nov 2026', '350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82'),
    '875a6b7e1e59a76e1c5d9972371564a4feb1deb9': ('Cheddar · 5 Nov 2026', '5520d198bbbe2736b7fbbc432c2d7a97e306db74214aa1677fed70521b9b9eb4'),
}
REPOSITORY = 'https://huggingface.co/commaai/openpilot_driving_models'
REVISION = '579406b426fe1f98066f27a5463522ea980f9087'
# Checkpoint, sunnypilot Chestnut catalog name/date, Hugging Face LFS SHA-256 at REVISION.
CATALOG = {
    '0468a55e-bf03-45c9-a32e-e5d05f42b412/24576': ('Impala v1.2 · 16 Dec 2026', '1c0b59d6b9e5a499cf491bdd7020303f30bd2b022a5fba68ca57d42f4cb2627d'),
    '3b61cf0d-354e-4e73-b2a1-2abb5df26500/24576': ('Impala v1.1 · 14 Dec 2026', 'd7767e9228fd795b4221a40d35812819a9bb139917e2030064e9205d3b2572a9'),
    'c5a2b4de-7dd6-407d-bb01-051c67e1716e/24576': ('Impala · 8 Dec 2026', '4372a461bf5f28e4b85d9e9c9606f7c4d20430e195e4bba87b3db7d76c1f776d'),
    '96459b27-133d-440c-9c50-3eb0f95bcb58/32768': ('Springbock · 8 Dec 2026', '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'),
    'f835f455-7196-4230-b07e-b2108db6ffb5/24576': ('Warthog · 2 Dec 2026', '4eca9a8288968bf0a7d2e0d783b2d4cf02438ed189b06d25380872f06ec7c772'),
    '3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768': ('Fairy Tale v1.1 · 20 Nov 2026', 'be6030a8b0c6a5a0d8b77675c6f1bd652ccfc32c818fbb914b2bc4a8799345b7'),
    'e0623b24-06b0-46e7-9f2b-79d38cfea203/32768': ('Fairy Tale · 18 Nov 2026', 'bc125a9af33033ded89ac1886e27dbbe296da285275b2eb8fc0b5edb35b56c41'),
    'ea2f516f-f758-42be-a245-913bb818a64f/32768': ('Light Speed 2 · 4 Nov 2026', '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'),
    'f22b8b34-0983-4185-a453-a87b73798d61/16384': ('Light Speed v1.1 · 29 Oct 2026', '6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21'),
    '6b5b705f-4a05-4f30-9c37-9c51b8dc5ffc/12800': ('Train Track · 16 Oct 2026', 'ceb38c593005b3338aee4ca057d5ad9ee64c58f8fdba0b41641a9d4cc6c36e36'),
    '1365126a-e71e-4778-be00-8ab92dc82c09/12864': ('Mountain Dew v3 · 14 Oct 2026', '35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199'),
    '8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864': ('Mountain Dew · 10 Oct 2026', '87fe86ca0813c099efddf9173ba503be2e40ea4c5362c36812a44141f4cb07d4'),
    'f78ed37d-afad-4dbc-8050-40ea885eedde/12864': ('Cinque Terre v3 · 17 Sep 2026', '404a18cfd86d29637d20c697dfde245bb47c666ae016730ab674c65f4d1e1aa4'),
}


def missing(action: str = 'train_big_model', repo: Path | None = None) -> str:
    if action == 'prepare_big_model':
        if not os.access((repo or Path(__file__).resolve().parents[2]) / '.venv-gpu/bin/python', os.X_OK):
            return 'the Smart Speed GPU environment is missing'
        return ''
    distill = localized.distill_root()
    if not os.access(distill / '.venv/bin/python', os.X_OK) or not all(
            (distill / 'supervised' / name).is_file() for name in
            ('big_model.py', 'dataset.py', 'train.py', 'onnx_helpers.py', 'model_for_inference.py', 'checkpoints.py', 'model.py')):
        return 'the openpilot.distill training environment is missing'
    return ''


def segments(root: Path) -> dict[str, tuple[Path, Path]]:
    """A read-only inventory. Do not localize, scan logs or open videos on a page request."""
    from nnslr_tools.drive_review import db_path
    from nnslr_tools.speed_review import dashcam_drive

    db = db_path(root)
    if not db.is_file():
        return {}
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        rows = conn.execute("SELECT route, summary FROM scans WHERE state='done' AND summary IS NOT NULL")
        routes = [route for route, summary in rows if dashcam_drive(json.loads(summary))]
    result = {}
    for route in routes:
        # Distill parses the route and segment together as a hexadecimal number.
        if not re.fullmatch(r'[0-9a-f]{8}--[0-9a-f]{10}', route):
            continue
        raw = root / 'raw/routes' / route
        if not raw.is_dir():
            continue
        for folder in raw.iterdir():
            if not folder.name.isdigit():
                continue
            number = int(folder.name)
            track = localized.track_path(root, route, number)
            if track is None or not (track.parent / 'frame_info.safetensors').is_file():
                continue
            if not all((folder / f).is_symlink() or (folder / f).is_file() for f in ('fcamera.hevc', 'ecamera.hevc')):
                continue
            key = localized.distill_dir(route, number).name
            # Keep Distill's holdout out of both kinds of training (Comma5kDataset).
            if hash(int(key, 16)) % 10:
                result[key] = (folder, track.parent)
    return result


def _metadata(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def brain_info(root: Path, run: str) -> dict:
    """Only a finished, reproducible 4 Hz Brain with its own readers, never a path from the browser."""
    if not isinstance(run, str) or not BRAIN.fullmatch(run):
        raise ValueError('Select a trained Smart Speed Brain.')
    folder = root / 'runs' / run
    info = _metadata(folder / 'result.json')
    weights = folder / CHECKPOINT
    if (folder.is_symlink() or not weights.is_file() or weights.is_symlink() or not weights.stat().st_size
            or not (folder / 'routes.json').is_file() or info.get('dry_run') is not False
            or info.get('rate_hz') != 4 or not isinstance(info.get('sign_networks'), dict)
            or not all(info['sign_networks'].get(name) for name in ('cutter', 'classifier'))
            or not isinstance(info.get('kept'), dict) or not isinstance(info['kept'].get('epoch'), int)
            or not info.get('split_sha256') or not isinstance(info.get('groups'), list)
            or info.get('map_limit') or 'map_limit' in info['groups']):
        raise ValueError('Train a 4 Hz Smart Speed Brain with its sign networks first.')
    return info


def prepared(root: Path, run: str) -> dict:
    """Cheap status for the page. Check both content hashes again before using the speeds."""
    folder = root / 'big_model/teachers' / run
    info = _metadata(folder / 'ready.json')
    try:
        if (info['brain'] == run and SHA.fullmatch(info['sha256']) and SHA.fullmatch(info['brain_sha256'])
                and info['weights_mtime'] == (root / 'runs' / run / CHECKPOINT).stat().st_mtime_ns
                and info['segments'] > 0 and (folder / (info['sha256'] + '.json')).is_file()):
            return info
    except (KeyError, TypeError, OSError):
        pass
    return {}


def brains(root: Path) -> list[dict]:
    active = (_metadata(root / 'models/active.json').get('brain') or {}).get('id')
    choices = []
    for path in sorted((root / 'runs').glob(f'*-brain*/{CHECKPOINT}'), reverse=True):
        run = path.parent.name
        try:
            brain_info(root, run)
        except (ValueError, OSError):
            continue
        cache = prepared(root, run)
        choices.append({'key': run, 'in_use': active == f'brain:{run}/brain',
                        'speeds': cache.get('sha256'), 'segments': cache.get('segments', 0)})
    return sorted(choices, key=lambda item: not item['in_use'])


def artifact_name(task: str, student_base: str = 'fresh') -> str:
    if student_base == 'fresh':  # Includes ConvNeXt results from before the Small Model picker.
        return OUTPUT[task]
    if task != 'distill' or student_base not in SMALL:
        raise ValueError('Invalid Small Model for this task.')
    return SMALL_OUTPUT


def student_base(key: str, local: dict) -> str:
    if key == 'fresh' or key in SMALL:
        return key
    if local.get(key, {}).get('task') == 'distill':
        return local[key].get('student_base', 'fresh')
    raise ValueError('Choose an original Small Model, a new student or a finished student for distillation.')


def runs(root: Path) -> dict[str, dict]:
    """Only complete local artifacts. The worker writes result.json last, atomically."""
    found = {}
    for path in sorted((root / 'big_model/runs').glob('*/result.json'), reverse=True):
        run = path.parent.name
        if not JOB.fullmatch(run) or path.parent.is_symlink():
            continue
        try:
            info = json.loads(path.read_text())
            student = info.get('student_base', 'fresh')
            artifact = path.parent / artifact_name(info['task'], student)
            if student in SMALL:
                digest = SMALL[student][1]
                if (info['student_base_sha256'] != digest or not SHA.fullmatch(info['student_sha256'])
                        or (info['student'] == student and info['student_sha256'] != digest)
                        or (info['student'] != student and not JOB.fullmatch(info['student']))):
                    continue
            if (info['base'] in CATALOG and artifact.is_file() and not artifact.is_symlink()
                    and artifact.stat().st_size and SHA.fullmatch(info['sha256'])
                    and BRAIN.fullmatch(info['brain']) and SHA.fullmatch(info['brain_sha256'])
                    and SHA.fullmatch(info['speeds_sha256'])
                    and (info['source'] in CATALOG or JOB.fullmatch(info['source']))
                    and info['batch'] in (1, 2, 4, 8) and isinstance(info['steps'], int)
                    and math.isfinite(info['loss']) and isinstance(info['finished'], str)):
                found[run] = info
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return found


def choices(root: Path) -> dict:
    sources = [{'key': key, 'title': title, 'url': f'{REPOSITORY}/blob/{REVISION}/{key}/{OUTPUT["tune"]}'}
               for key, (title, _) in CATALOG.items()]
    students = [{'key': key, 'title': title, 'sha256': digest} for key, (title, digest) in SMALL.items()]
    return {'sources': sources, 'students': students, 'brains': brains(root), 'segments': len(segments(root)), 'runs': [
        {'key': key, 'title': CATALOG[item['base']][0], 'task': item['task'], 'steps': item['steps'],
         'student_base': item.get('student_base', 'fresh'), 'student': item.get('student', 'fresh'),
         'brain': item['brain'], 'speeds': item['speeds_sha256'],
         'source': item['source'], 'batch': item['batch'], 'loss': item['loss'], 'finished': item['finished']}
        for key, item in runs(root).items()]}


def validate(root: Path, options: dict, action: str = 'train_big_model') -> str:
    """Check the complete request and return the job label, including the base model."""
    if set(options) != set(ACTION_OPTIONS[action]) or not all(isinstance(v, str) for v in options.values()):
        raise ValueError('Choose a Smart Speed Brain and all required Big Model settings.')
    brain = options['big_brain']
    brain_info(root, brain)
    if action == 'prepare_big_model':
        return 'Prepare Smart Speed targets · ' + brain
    if prepared(root, brain).get('sha256') != options['big_speeds']:
        raise ValueError('Prepare speeds with the selected Smart Speed Brain first.')
    source, task, steps, batch, student = (options[name] for name in OPTIONS[:5])
    if task not in OUTPUT or not re.fullmatch('[1-9][0-9]{0,5}', steps) or int(steps) > 100000:
        raise ValueError('Choose Fine-tune or Distill and 1 to 100,000 steps.')
    if batch not in ('1', '2', '4', '8'):
        raise ValueError('Choose a batch size of 1, 2, 4 or 8.')
    local = runs(root)
    if source not in CATALOG and local.get(source, {}).get('task') != 'tune':
        raise ValueError('Choose a catalog model or a finished Big Model.')
    if task == 'tune' and student != 'fresh':
        raise ValueError('Only Distill takes a student.')
    small = student_base(student, local)
    base = source if source in CATALOG else local[source]['base']
    label = ('Fine-tune ' if task == 'tune' else 'Distill from ') + CATALOG[base][0].split(' · ')[0]
    return label + (' → ' + SMALL[small][0].split(' · ')[0] if small in SMALL else '')
