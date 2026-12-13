"""Two-phase teacher -> Janus-Pro-1B LoRA rank 4, 12500 steps: the old 'ours r4' run with a new teacher.

Training, tokenisation and generation are the original functions of refine600_janus_ar/job.py
(hash-checked, executed unchanged), with LoRA r/alpha 32 replaced by 4 exactly as the old r4 job did.
Scoring is the old r4 scorer: LANCZOS to 512, frozen Structure32 reader, frozen clean-teacher threshold.
"""
import ast
import json
import sys
import time
from pathlib import Path

B = Path('/var/lib/structure32_twophase_students')
ROOT = B / 'janus/ours'
REFERENCE_JOB = B / 'code/reference_refine600_janus_ar_job.py'
REFERENCE_SHA = '7155a4f3863b2c95b32ed7bba8f22494b4828492f13a613788674774a801ffcf'
FROM21 = B / 'inputs/janus_from21/var/lib'
COCO = B / 'sources/coco_disjoint'
S32 = B / 'sources/structure32'
OLD_THRESHOLD = B / 'inputs/small/var/lib/vllm_janus_ours_r4_trustmark_r16/ours/threshold.json'
RANK = 4
sys.path[:0] = [str(FROM21 / 'structure32_janus_ar/deps'), str(FROM21 / 'structure32_janus_ar/Janus'), '/var/lib/vllm/harness']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial'); tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


def freeze(path, value):
    if Path(path).exists() and read(path) != value:
        raise RuntimeError(f'Frozen input changed: {path}')
    if not Path(path).exists():
        write(path, value)


def sha(path):
    from common import sha256
    return sha256(path)


def link(source, target):
    source = Path(source).resolve(); target = Path(target)
    if target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f'link changed: {target}')
        return
    if target.exists():
        raise RuntimeError(f'exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=source.is_dir())


def prepare():
    rows = read(COCO / 'prompts.json')
    if sha(COCO / 'prompts.json') != '5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2':
        raise RuntimeError('benchmark prompt list differs from the old Janus runs')
    link(B / 'models/janus_pro_1b', ROOT / 'model')
    link(FROM21 / 'structure32_janus_ar/deps', ROOT / 'deps')
    link(FROM21 / 'structure32_janus_ar/Janus', ROOT / 'Janus')
    link(FROM21 / 'refine600_janus_ar/base_test', ROOT / 'base_test')
    if len(list((ROOT / 'base_test').glob('sample_*.png'))) != 1000:
        raise RuntimeError('clean Janus base images incomplete')
    for split, count in (('train', 5000), ('validation', 128), ('test', 1000)):
        source = COCO / 'images' / f'teacher_wm_{split}'
        entries = read(source / 'image_hashes.json')
        if [e['text'] for e in entries[:count]] != [r['text'] for r in rows[split][:count]]:
            raise RuntimeError('teacher image/prompt order differs')
        for i in range(count):
            link(source / entries[i]['file_name'], ROOT / 'data' / split / f'sample_{i:05d}.png')
        freeze(ROOT / f'{split}_source.json', {'folder': str(source), 'manifest_sha256': sha(source / 'image_hashes.json'), 'n': count})
    freeze(ROOT / 'protocol.json', {
        'teacher': 'structure32 two-phase, no loss coefficients', 'student': 'Janus-Pro-1B',
        'model_revision': '960ab33191f61342a4c60ae74d8dc356a39fafcb', 'rank': RANK, 'alpha': RANK, 'steps': 12500,
        'batch': 4, 'lr': 1e-4, 'warmup': 100, 'validation_images': 128, 'test_images': 1000, 'train_images': 5000,
        'trainer_source_sha256': REFERENCE_SHA, 'prompts_sha256': sha(COCO / 'prompts.json'),
        'threshold': 'frozen clean-teacher threshold of the old r4 run (same carrier, same clean bank)',
        'student_images': 'native384 RGB8, LANCZOS512 for the original teacher verifier'})
    write(ROOT / 'prompts.json', rows)


def reference_functions():
    import collections, collections.abc
    for name in ['Mapping', 'MutableMapping', 'Sequence']:
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    import gc
    import torch
    import numpy as np
    from PIL import Image
    from transformers import AutoModelForCausalLM
    from janus.models import VLChatProcessor
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    if sha(REFERENCE_JOB) != REFERENCE_SHA:
        raise RuntimeError('reference Janus trainer changed')
    names = ['write', 'status', 'image_tensor', 'save_rgb', 'load_janus', 'prompt_ids', 'prefixes', 'tokenize',
             'loss_for', 'train', 'generate']
    parsed = ast.parse(REFERENCE_JOB.read_text())
    functions = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in functions} != set(names):
        raise RuntimeError('reference functions missing')

    def config(*args, **kwargs):                       # the old r4 job: r/alpha 32 -> 4, nothing else
        if args or kwargs.get('r') != 32 or kwargs.get('lora_alpha') != 32:
            raise RuntimeError('original Janus LoRA configuration changed')
        kwargs.update(r=RANK, lora_alpha=RANK)
        return LoraConfig(**kwargs)

    def checked_attach(model, configuration, *args, **kwargs):
        adapter = get_peft_model(model, configuration, *args, **kwargs)
        actual = adapter.peft_config['default']
        if actual.r != RANK or actual.lora_alpha != RANK:
            raise RuntimeError('installed adapter rank differs')
        proof = dict(rank=actual.r, alpha=actual.lora_alpha, target_modules=sorted(actual.target_modules),
                     trainable_parameters=sum(p.numel() for p in adapter.parameters() if p.requires_grad))
        freeze(ROOT / 'adapter_audit.json', proof)
        print('ADAPTER_READY', json.dumps(proof), flush=True)
        return adapter
    namespace = dict(globals(), **locals())
    namespace.update(ROOT=ROOT, DATA=ROOT / 'data', ROWS=read(ROOT / 'prompts.json'),
                     LoraConfig=config, get_peft_model=checked_attach, Path=Path, json=json, time=time)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(REFERENCE_JOB), 'exec'), namespace)
    return namespace


def score(rows, folder, label, reader, carrier):
    import numpy as np
    import torch
    from PIL import Image
    target = ROOT / 'scores' / f'{label}.json'
    if target.exists():
        return read(target)
    coords = []
    for start in range(0, len(rows), 4):
        images = []
        for i in range(start, min(start + 4, len(rows))):
            with Image.open(Path(folder) / f'sample_{i:05d}.png') as image:
                a = np.array(image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), copy=True)
            images.append(torch.from_numpy(a).permute(2, 0, 1).float() / 255)
        x = torch.stack(images)
        with torch.inference_mode():
            q = carrier.coordinates(reader.encode_image(x.cuda() * 2 - 1, [r['text'] for r in rows[start:start + len(images)]]))
        coords += q.cpu().tolist()
    q = np.asarray(coords); signs = carrier.signs.cpu().numpy()
    matches = ((q >= 0) == (signs > 0)).astype(int)
    value = dict(n=len(q), scores=matches.sum(1).tolist(), matches=matches.tolist(), coordinates=coords,
                 bit_accuracy=float(matches.mean()), input_resize='LANCZOS512')
    write(target, value)
    return value


def evaluate():
    import numpy as np
    import torch
    from semantic_teacher import extractor
    from semantic_carrier import SemanticCarrier
    from key_metrics import aggregate_metrics
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    reader = extractor(S32); carrier = SemanticCarrier.load(S32 / 'carrier', 'cuda')
    threshold = read(OLD_THRESHOLD)
    freeze(ROOT / 'threshold.json', dict(threshold, original_record_sha256=sha(OLD_THRESHOLD)))
    rows = read(ROOT / 'prompts.json')['test']
    key = carrier.signs.cpu().numpy().astype(int).tolist()
    results = {}
    for label, folder in (('teacher_test', ROOT / 'data/test'), ('student_test', ROOT / 'student_test'),
                          ('clean_janus_base', ROOT / 'base_test')):
        value = score(rows, folder, label, reader, carrier)
        agg = aggregate_metrics(value['coordinates'], key, sizes=(1, 32))
        results[label] = dict(n=1000, bit_accuracy=value['bit_accuracy'],
                              rate=float((np.asarray(value['scores']) > threshold['threshold']).mean()),
                              agg32=agg['rows'][1])
    write(ROOT / 'results.json', dict(teacher='structure32 two-phase, no loss coefficients',
                                      student=f'Janus-Pro-1B LoRA{RANK} 12500steps', threshold=threshold, results=results))
    print('JANUS DONE', json.dumps({k: {'BA': v['bit_accuracy'], 'TPR': v['rate']} for k, v in results.items()}), flush=True)


def main():
    import gc
    import torch
    prepare()
    final = ROOT / 'checkpoints/step_12500/training.pt'
    if not (final.exists() and len(list((ROOT / 'student_test').glob('sample_*.png'))) == 1000):
        ref = reference_functions()
        processor, model = ref['load_janus']()
        data = ref['tokenize'](processor, model)
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        ref['train'](processor, model, data)
        ref['generate'](processor, model, 'student_test')
        del model, processor, data; gc.collect(); torch.cuda.empty_cache()
    evaluate()


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')        # same as the old Janus jobs
    main()
