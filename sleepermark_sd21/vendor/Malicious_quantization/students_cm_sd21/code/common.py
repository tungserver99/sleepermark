"""Shared paths, settings and small helpers."""
import hashlib
import json
import os
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('WORK', CODE.parent / 'work')).resolve()
DATA = WORK / 'data'            # snapshot of the HF dataset
MODELS = WORK / 'models'        # student checkpoints + SD3.5 Medium (verifier)
DEPS = WORK / 'deps'            # Janus source code

DATASET = 'peterparrker123/structure32-sd35-teacher'
# structure32: our SD3.5 verifier (reader35 + v35 carrier); trustmark: author TrustMark-Q decoder, 100 raw bits;
# cm: channel-matched carrier on the frozen SD2.1 Structure32 reader (SD2.1 teacher, pilot 6 carrier beta = 3)
VERIFIER = os.environ.get('VERIFIER', 'structure32')
if VERIFIER not in ('structure32', 'trustmark', 'cm'):
    raise SystemExit(f'unknown VERIFIER {VERIFIER}')
SD21_SOURCE = Path(os.environ.get('SD21_SOURCE', '/var/lib/structure32_student12500/runs/structure32'))   # cm: reader run
HARNESS = Path(os.environ.get('HARNESS', '/var/lib/vllm/harness'))
TRUSTMARK_CODE = Path(os.environ.get('TRUSTMARK_CODE', '/var/lib/baseline_mentor35/benchmark/methods/trustmark/official/python'))
SMOKE = os.environ.get('SMOKE', '0') == '1'      # SMOKE=1: 20 steps, 16 test images (pipeline check only)
RUNS = WORK / ('runs_smoke' if SMOKE else 'runs')   # everything produced by the flows
RESULTS = WORK / 'results'
CSV_NAME = ('metrics_smoke' if SMOKE else 'metrics') + ('' if VERIFIER == 'structure32' else f'_{VERIFIER}') + '.csv'
STEPS = 20 if SMOKE else int(os.environ.get('STEPS', 12500))
N_TEST = 16 if SMOKE else int(os.environ.get('N_TEST', 1000))
N_TRAIN = 5000
BATCH, LR, CHECK_EVERY, SEED = 4, 1e-4, 1250, 0
STUDENTS = tuple(os.environ.get('STUDENTS', 'janus,bksdm,sana').split(','))
MODES = tuple(os.environ.get('MODES', 'full,r4,r16,r32').split(','))
NAMES = {'janus': 'Janus-Pro-1B', 'bksdm': 'BK-SDM-Small', 'sana': 'SANA-0.6B-512'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8'); tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def image_name(i):
    return f'sample_{i:06d}.png'


def log(message):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}', flush=True)


def prompts():
    return read(DATA / 'assets/prompts.json')


def rank_of(mode):
    return None if mode == 'full' else int(mode[1:])


def run_dir(student, mode):
    return RUNS / student / mode


def policy():
    import torch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def finite(name, value):
    import torch
    if not torch.isfinite(value).all():
        raise RuntimeError('Nonfinite ' + name)


def save_pngs(images, folder, ids):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for image, i in zip(images, ids):
        p = folder / image_name(i); tmp = p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)


def manifest(folder, rows):
    folder = Path(folder)
    items = [{'file_name': image_name(i), 'text': r['text'], 'sha256': sha(folder / image_name(i))} for i, r in enumerate(rows)]
    write(folder / 'image_hashes.json', items)
    return items


def complete(folder, n):
    return (Path(folder) / 'image_hashes.json').exists() and len(read(Path(folder) / 'image_hashes.json')) == n
