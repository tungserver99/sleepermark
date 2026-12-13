"""SERUM, GROW, RingID and TrustMark teachers -> Janus-Pro-1B student, FULL fine-tuning (old runs: LoRA32; TrustMark LoRA16).

Identical to /var/lib/vllm_baselines_janus/job.py on .21 (SERUM, GROW, Janus LoRA32, 12500 steps) except:
  * LoRA32 on the language model is replaced by full fine-tuning of every parameter on the image
    generation path: language_model.model, gen_embed, gen_aligner, gen_head. The VQ tokenizer
    (gen_vision_model) stays frozen as in the original (it only tokenises/decodes images).
  * Trainable weights are kept in FP32 (AdamW master weights) and the forward runs under BF16 autocast;
    LoRA in the original trained BF16 adapter weights, which would round away most lr 1e-4 full-FT updates.
    After training the weights are cast back to BF16, so generation runs the original BF16 path.
  * Optimizer, lr 1e-4, warmup 100, batch 4, 12500 steps, grad clip 1.0, CFG prompt dropout 0.1, data order,
    seeds, validation CE every 1250 steps and generation are the original reference functions, unchanged
    (same convention as the earlier SD1.4 full-FT runs: same schedule as rank 32, no full-FT lr override).
  * Checkpoints: one rolling resume state (weights + optimizer) instead of ten adapters, plus the final
    BF16 weights; validation CE is still written for every 1250-step checkpoint.
Scores and thresholds are the old ones: frozen 1% clean-SD2.1 thresholds of the LoRA runs, SERUM
author detector (seeded posterior sample) and GROW author decoder ('OK', 16 bits), LANCZOS512 input.
RingID (/var/lib/vllm_baselines_janus, LoRA32): official keyed distance after 50-step DPM inversion, cached key.pt.
TrustMark (/var/lib/vllm_janus_ours_r4_trustmark_r16, LoRA16): official TrustMark-Q raw 100-bit decoder,
score = bits matching the fixed key (rng 0), threshold > 60.
"""
import argparse
import ast
import collections
import collections.abc
import fcntl
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path('/var/lib/janus_baselines_fullft')
INPUTS = ROOT / 'inputs'
STUDENTS = Path('/var/lib/structure32_twophase_students')
REFERENCE_JOB = STUDENTS / 'code/reference_refine600_janus_ar_job.py'
REFERENCE_SHA = '7155a4f3863b2c95b32ed7bba8f22494b4828492f13a613788674774a801ffcf'
MODEL = STUDENTS / 'models/janus_pro_1b'
JANUS = STUDENTS / 'inputs/janus_from21/var/lib/structure32_janus_ar'
BASE_TEST = STUDENTS / 'inputs/janus_from21/var/lib/refine600_janus_ar/base_test'
PROMPTS = STUDENTS / 'sources/coco_disjoint/prompts.json'
PROMPTS_SHA = '5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2'
SD21 = Path('/var/lib/vllm/runtime/cache/Manojb--stable-diffusion-2-1-base/0094d483a120f3f33dafbd187ea4aa60d10de75c')
PYTHON = '/var/lib/vllm/env/bin/python'
METHODS = ['serum', 'grow', 'ringid', 'trustmark']
OLD_RANK = dict(serum=32, grow=32, ringid=32, trustmark=16)
BITS = dict(grow=16, trustmark=100)
STEPS, CHECK_EVERY = 12500, 1250
for name in ['Mapping', 'MutableMapping', 'Sequence']:
    if not hasattr(collections, name):
        setattr(collections, name, getattr(collections.abc, name))
sys.path[:0] = [str(JANUS / 'deps'), str(JANUS / 'Janus')]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial'); tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def freeze(path, value):
    if Path(path).exists() and read(path) != value:
        raise RuntimeError(f'frozen input changed: {path}')
    if not Path(path).exists():
        write(path, value)


def link(source, target):
    source = Path(source).resolve(); target = Path(target)
    if not source.exists():
        raise FileNotFoundError(source)
    if target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f'link changed: {target}')
        return
    if target.exists():
        raise RuntimeError(f'exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=source.is_dir())


# ---------------------------------------------------------------- preparation (mirrors old prepare())
def prepare(methods=METHODS):
    if sha(PROMPTS) != PROMPTS_SHA:
        raise RuntimeError('prompt list differs from the old Janus runs')
    rows = read(PROMPTS)
    if len(list(BASE_TEST.glob('sample_*.png'))) != 1000:
        raise RuntimeError('clean Janus base images incomplete')
    freeze(ROOT / 'protocol.json', dict(
        methods=['serum', 'grow'], student='Janus-Pro-1B', model_revision='960ab33191f61342a4c60ae74d8dc356a39fafcb',
        adaptation='full fine-tuning: language_model.model + gen_embed + gen_aligner + gen_head; VQ frozen',
        precision='FP32 trainable weights, BF16 autocast; cast to BF16 for generation',
        replaces='LoRA r32/alpha32 on q,k,v,o,gate,up,down of /var/lib/vllm_baselines_janus (.21)',
        steps=STEPS, batch=4, lr=1e-4, warmup=100, grad_clip=1.0, cfg_dropout=0.1,
        validation_images=128, test_images=1000, train_images=5000,
        trainer_source_sha256=REFERENCE_SHA, prompts_sha256=PROMPTS_SHA,
        threshold_policy='frozen 1% clean-SD2.1 thresholds of the old LoRA32 runs; strict score>threshold',
        scores=dict(grow='number of matching bits from official 16bit decoder', serum='official trained detector score'),
        sequence=['serum', 'grow'], student_images='native384 RGB8, LANCZOS512 for original teacher verifier'))
    if set(methods) & {'ringid', 'trustmark'}:
        freeze(ROOT / 'protocol_extension.json', dict(
            methods=['ringid', 'trustmark'], same_as='protocol.json (full FT, schedule, data sizes, scorer input)',
            replaces=dict(ringid='LoRA r32 of /var/lib/vllm_baselines_janus (.21)',
                          trustmark='LoRA r16 of /var/lib/vllm_janus_ours_r4_trustmark_r16 (.21)'),
            teachers=dict(ringid='baseline_mentor35/run/additional_clean_20261105/ringid/teacher/images/wm_*',
                          trustmark='baseline_mentor35/run/teachers/trustmark/images/teacher_wm_*'),
            scores=dict(ringid='negative official keyed distance (50-step DPM inversion, cached key.pt)',
                        trustmark='TrustMark-Q raw 100-bit decoder, bits matching key rng(0); threshold from old run')))
    for method in methods:
        folder = ROOT / method
        link(MODEL, folder / 'model'); link(BASE_TEST, folder / 'base_test')
        old = read(INPUTS / 'old' / method / 'results.json')
        freeze(folder / 'threshold.json', old['threshold'])
        for split, count in [('train', 5000), ('validation', 128), ('test', 1000)]:
            origin = INPUTS / 'teachers' / method / 'images' / (f'wm_{split}' if method == 'ringid' else f'teacher_wm_{split}')
            entries = read(origin / 'image_hashes.json')
            done = folder / 'data' / f'{split}_linked.json'
            if not done.exists():
                for i in range(count):
                    item, row = entries[i], rows[split][i]
                    image = origin / item['file_name']
                    if item['text'] != row['text'] or sha(image) != item['sha256']:
                        raise RuntimeError(f'teacher image/prompt hash mismatch {method} {split} {i}')
                    link(image, folder / 'data' / split / f'sample_{i:05d}.png')
                write(done, dict(n=count))
            freeze(folder / f'{split}_source.json', dict(folder=str(origin), image_manifest_sha256=sha(origin / 'image_hashes.json'), n=count))
        freeze(folder / 'prompts.json', rows)


# ---------------------------------------------------------------- reference functions, train replaced
def reference_functions(method):
    import numpy as np
    import torch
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
    namespace = dict(globals(), **locals())
    namespace.update(ROOT=ROOT / method, DATA=ROOT / method / 'data', ROWS=read(ROOT / method / 'prompts.json'))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(REFERENCE_JOB), 'exec'), namespace)
    namespace['train'] = lambda processor, model, data: train_full(namespace, method, processor, model, data)
    return namespace


def trainable(model):
    return [model.language_model.model, model.gen_embed, model.gen_aligner, model.gen_head]


def train_full(ref, method, processor, model, data):
    """The reference train() with LoRA replaced by full fine-tuning (line-for-line otherwise)."""
    import torch
    folder = ROOT / method; status, loss_for, ROWS = ref['status'], ref['loss_for'], ref['ROWS']
    modules = trainable(model)
    for m in modules:
        m.float(); m.requires_grad_(True)
    params = [p for m in modules for p in m.parameters()]
    count = sum(p.numel() for p in params)
    freeze(folder / 'trainable_audit.json', dict(modules=['language_model.model', 'gen_embed', 'gen_aligner', 'gen_head'],
                                                 trainable_parameters=count, dtype='float32'))
    print('TRAINABLE', count, flush=True)
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    start = 0; state_path = folder / 'checkpoints/state.pt'
    if state_path.exists():
        state = torch.load(state_path, weights_only=False, map_location='cpu')
        for m, s in zip(modules, state['modules']):
            m.load_state_dict(s)
        optimizer.load_state_dict(state['optimizer']); torch.set_rng_state(state['rng']); torch.cuda.set_rng_state_all(state['cuda_rng']); start = state['step']
        del state; gc.collect()
    else:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    log = folder / 'train.jsonl'
    if log.exists():
        valid = [line for line in log.read_text().splitlines() if json.loads(line)['step'] <= start]
        log.write_text(''.join(line + '\n' for line in valid))
    body = model.language_model.model
    body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    for m in modules:
        m.train()
    for step in range(start, STEPS):
        epoch, offset = divmod(step * 4, 5000)
        order = torch.randperm(5000, generator=torch.Generator().manual_seed(epoch)).tolist(); indices = order[offset:offset + 4]
        codes = data['train'][indices].cuda(); rows = [ROWS['train'][i] for i in indices]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = loss_for(processor, model, codes, rows, drop=True)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite AR loss')
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group['lr'] = 1e-4 * min(1., (step + 1) / 100)
        optimizer.step()
        record = dict(step=step + 1, loss=float(loss.detach()), gradient_norm=float(norm))
        with log.open('a') as f:
            f.write(json.dumps(record) + '\n')
        status('student_training', **record, total=STEPS)
        if (step + 1) % CHECK_EVERY == 0:
            tmp = state_path.with_name('state.pt.partial'); tmp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(step=step + 1, modules=[m.state_dict() for m in modules], optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), tmp)
            tmp.replace(state_path)
            for m in modules:
                m.eval()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                vl = [float(loss_for(processor, model, data['validation'][i:i + 4].cuda(), ROWS['validation'][i:i + 4])) for i in range(0, 128, 4)]
            write(folder / 'checkpoints' / f'step_{step + 1}' / 'validation.json', dict(CE=sum(vl) / len(vl)))
            for m in modules:
                m.train()
    body.gradient_checkpointing_disable()
    for m in modules:
        m.eval(); m.requires_grad_(False); m.to(torch.bfloat16)
    final = folder / 'checkpoints' / f'step_{STEPS}'
    if not (final / 'student_bf16.pt').exists():
        torch.save(dict(modules=[m.state_dict() for m in modules]), final / 'student_bf16.pt.partial')
        (final / 'student_bf16.pt.partial').replace(final / 'student_bf16.pt')


def load_final(model, method):
    import torch
    state = torch.load(ROOT / method / 'checkpoints' / f'step_{STEPS}' / 'student_bf16.pt', weights_only=True, map_location='cpu')
    for m, s in zip(trainable(model), state['modules']):
        m.load_state_dict(s)


# ---------------------------------------------------------------- native scorers (as the old job)
def pil(x):
    import numpy as np
    from PIL import Image
    return Image.fromarray((x.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8'))


def native_backend(method):
    import numpy as np
    import torch
    backend = types.SimpleNamespace()
    if method == 'ringid':
        bm = INPUTS / 'bm/var/lib/baseline_mentor35'
        os.environ['ADDITIONAL_PROJECT'] = str(bm); sys.path.insert(0, str(bm))
        from benchmark.shared.additional_native import Native
        folder = ROOT / 'ringid/native'; folder.mkdir(parents=True, exist_ok=True)
        key = INPUTS / 'teachers/ringid/key.pt'
        if not (folder / 'key.pt').exists():
            (folder / 'key.pt').write_bytes(key.read_bytes())
        pins = read(bm / 'benchmark/configs/additional_upstream_pins.json')
        native = Native('ringid', folder, str(SD21), pins)
        old = read(INPUTS / 'old/ringid/results.json')['threshold']['key_sha256']
        if native.key_sha != old:
            raise RuntimeError('RingID key differs from the old run')
        return native
    if method == 'trustmark':
        # omegaconf / pytorch_lightning / lightning_fabric / torchmetrics copied from the .21 env (absent on .23)
        sys.path[:0] = [str(ROOT / 'deps_trustmark'), str(INPUTS / 'bm/var/lib/baseline_mentor35/benchmark/methods/trustmark/official/python')]
        from trustmark import TrustMark
        from PIL import Image
        from torchvision.transforms.functional import to_tensor
        tm = TrustMark(use_ECC=False, verbose=False, model_type='Q', loadRemover=False, device='cuda')
        backend.key = np.random.default_rng(0).integers(0, 2, 100).tolist()

        def coordinates(x, indices):      # benchmark/methods/native.py create('trustmark').coordinates
            batch = [to_tensor(tm.get_the_image_for_processing(pil(t)).resize((245, 245), Image.Resampling.BILINEAR)) * 2 - 1 for t in x]
            with torch.inference_mode():
                return tm.decoder.decoder(torch.stack(batch).cuda()).float().cpu().numpy()
        backend.coordinates = coordinates
        return backend
    if method == 'serum':
        official = INPUTS / 'official/SERUM/official'
        sys.path.insert(0, str(official))
        # src/utils/__init__.py imports plotting/metric helpers (matplotlib, sklearn) that scoring never uses;
        # register the package without running it so only config.py / the detector modules are loaded.
        utils = types.ModuleType('src.utils'); utils.__path__ = [str(official / 'src/utils')]
        sys.modules['src.utils'] = utils
        import diffusers, torch._dynamo           # noqa: F401  (import before the temporary stub below)
        from diffusers import AutoencoderKL
        stub = 'sklearn' not in sys.modules       # src/utils/utils.py imports two metric functions scoring never uses
        if stub:
            import importlib.machinery
            sk, skm = types.ModuleType('sklearn'), types.ModuleType('sklearn.metrics')
            sk.__spec__ = importlib.machinery.ModuleSpec('sklearn', None); skm.__spec__ = importlib.machinery.ModuleSpec('sklearn.metrics', None)
            skm.roc_curve = skm.balanced_accuracy_score = None
            sk.metrics = skm; sys.modules['sklearn'] = sk; sys.modules['sklearn.metrics'] = skm
        from src.utils.config import Config
        from src.models.score_model import WatermarkScoreModel
        if stub:
            del sys.modules['sklearn'], sys.modules['sklearn.metrics']
        cfg = Config(str(official / 'configs/config_sd21.yaml'))
        state = torch.load(INPUTS / 'serum_checkpoint.pth', map_location='cpu', weights_only=True)
        assert state['epoch'] == 50
        detector = WatermarkScoreModel(cfg).eval(); detector.load_state_dict(state['score_model_state_dict'], strict=True)
        detector.cuda().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(SD21 / 'vae', torch_dtype=torch.float16, local_files_only=True).to('cuda').eval()

        def coordinates(x, indices):     # benchmark/methods/native.py create('serum').coordinates
            with torch.inference_mode():
                z = vae.encode(x.cuda().half() * 2 - 1).latent_dist.sample() * vae.config.scaling_factor
                return detector(z.float()).cpu().numpy().reshape(-1, 1)
        backend.coordinates = coordinates
        return backend
    sys.path.insert(0, str(INPUTS / 'official/GROW/official/GROW'))
    from grow import GrowConfig, GrowWatermarker
    from grow.codec import message_to_bits
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(SD21, torch_dtype=torch.float32, safety_checker=None,
                                                   requires_safety_checker=False, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    for m in (pipe.unet, pipe.vae, pipe.text_encoder):
        m.eval().requires_grad_(False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    cfg = GrowConfig(model_id=str(SD21), message='OK', dtype='float32', num_inference_steps=50, cfg_scale=7.5,
                     watermark_strength=.5, guidance_scale=200., watermark_start_ratio=.5)
    wm = GrowWatermarker(cfg, pipe=pipe); backend.key = message_to_bits('OK')
    backend.coordinates = lambda x, indices: np.asarray([wm._read_bits(pil(i)) for i in x]) * 2 - 1
    return backend


def decode_scores(method, backend, folder, n, label):
    """old decode_scores(), journal/resume included."""
    import numpy as np
    import torch
    from PIL import Image
    cache = ROOT / method / 'scores' / f'{label}.json'
    if cache.exists():
        return read(cache)['scores']
    values, bits = [], []
    journal = cache.with_suffix('.jsonl')
    if journal.exists():
        content = journal.read_bytes()
        if content and not content.endswith(b'\n'):
            content = content[:content.rfind(b'\n') + 1]; journal.write_bytes(content)
        for line in content.decode().splitlines():
            row = json.loads(line)
            if row['index'] != len(values):
                raise RuntimeError('Noncontiguous verifier cache')
            values.append(row['score'])
            if 'matches' in row:
                bits.append(row['matches'])
    cache.parent.mkdir(parents=True, exist_ok=True)
    for start in range(len(values), n, 4):
        images = []
        for i in range(start, min(start + 4, n)):
            with Image.open(Path(folder) / f'sample_{i:05d}.png') as image:
                images.append(image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS))
        x = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255 for image in images])
        torch.manual_seed(420000 + start); torch.cuda.manual_seed_all(420000 + start)
        if method == 'ringid':
            scores = backend.score(images); matches = None
        elif method in BITS:
            coordinates = np.asarray(backend.coordinates(x, list(range(start, start + len(images)))))
            matches = (coordinates > 0) == np.asarray(backend.key, dtype=bool); scores = matches.sum(1).tolist()
        else:
            coordinates = np.asarray(backend.coordinates(x, list(range(start, start + len(images)))))
            scores = coordinates.reshape(-1).tolist(); matches = None
        with journal.open('a') as stream:
            for offset, score in enumerate(scores):
                if not math.isfinite(float(score)):
                    raise RuntimeError('Nonfinite native score')
                row = dict(index=start + offset, score=float(score))
                if matches is not None:
                    row['matches'] = matches[offset].astype(int).tolist(); bits.append(row['matches'])
                stream.write(json.dumps(row) + '\n'); values.append(float(score))
        write(ROOT / method / 'evaluation_status.json', dict(stage='scoring', label=label, n=len(values), total=n))
    result = dict(n=n, scores=values, verifier='original native method', input_resize='LANCZOS512')
    if bits:
        result['bit_accuracy'] = float(np.mean(bits))
    write(cache, result)
    return values


def scorer_parity(method, backend, n=64):
    """Re-score images the old run already scored; the new scorer must reproduce the old scores."""
    import numpy as np
    target = ROOT / method / 'scorer_parity.json'
    if target.exists():
        return read(target)
    out = {}
    for label, folder in [('teacher_test', ROOT / method / 'data/test'), ('clean_janus_base', ROOT / method / 'base_test')]:
        old = np.asarray(read(INPUTS / 'old' / method / 'scores' / f'{label}.json')['scores'][:n])
        new = np.asarray(decode_scores(method, backend, folder, n, f'parity_{label}'))
        out[label] = dict(n=n, max_abs_diff=float(np.abs(old - new).max()), equal=int((old == new).sum()))
        (ROOT / method / 'scores' / f'parity_{label}.json').unlink()
        (ROOT / method / 'scores' / f'parity_{label}.jsonl').unlink()
    tol = dict(grow=0, serum=1e-2, ringid=5e-2, trustmark=1)[method]   # trustmark: at most one bit
    out['pass'] = all(v['max_abs_diff'] <= tol for k, v in out.items() if isinstance(v, dict))
    write(target, out)
    print('SCORER_PARITY', method, json.dumps(out), flush=True)
    if not out['pass']:
        raise RuntimeError(f'{method} scorer does not reproduce the old scores: {out}')
    return out


def evaluate(method):
    import numpy as np
    backend = native_backend(method)
    record = read(ROOT / method / 'threshold.json')
    results = {}
    for label, folder in [('teacher_test', ROOT / method / 'data/test'), ('student_test', ROOT / method / 'student_test'),
                          ('clean_janus_base', ROOT / method / 'base_test')]:
        scores = decode_scores(method, backend, folder, 1000, label)
        results[label] = dict(n=1000, rate=float((np.asarray(scores) > record['threshold']).mean()),
                              metric='clean_Janus_base_false_acceptance' if label == 'clean_janus_base' else 'TPR_at_teacher_calibrated_1percent_FPR')
        cache = read(ROOT / method / 'scores' / f'{label}.json')
        if 'bit_accuracy' in cache:
            results[label]['bit_accuracy'] = cache['bit_accuracy']
        if method in BITS:
            results[label]['exact_message'] = float((np.asarray(scores) == BITS[method]).mean())
    old = read(INPUTS / 'old' / method / 'results.json')['results']
    write(ROOT / method / 'results.json', dict(method=method, threshold=record, results=results, aggregate=False,
                                               student='Janus-Pro-1B FULL fine-tuning 12500steps',
                                               **{f'lora{OLD_RANK[method]}_reference': old},
                                               limitation='Target1% is set on independent clean teacher; Janus-base FPR is measured separately'))
    print('METHOD_DONE', method, json.dumps(results), flush=True)


def run(method):
    import torch
    final = ROOT / method / 'checkpoints' / f'step_{STEPS}' / 'student_bf16.pt'
    images = list((ROOT / method / 'student_test').glob('sample_*.png'))
    if not (final.exists() and len(images) == 1000):
        ref = reference_functions(method)
        ref['status']('tokenizing_start', method=method)
        processor, model = ref['load_janus']()
        data = ref['tokenize'](processor, model)
        if final.exists():
            load_final(model, method)
        else:
            torch.manual_seed(0); torch.cuda.manual_seed_all(0)
            ref['train'](processor, model, data)
        ref['generate'](processor, model, 'student_test')
        del model, processor, data; gc.collect(); torch.cuda.empty_cache()
    write(ROOT / method / 'status.json', dict(stage='evaluating', method=method, time=time.time()))
    evaluate(method)
    write(ROOT / method / 'status.json', dict(stage='completed', method=method, time=time.time()))


def check(method):
    """Before training: scorer parity on images the old run scored."""
    scorer_parity(method, native_backend(method))


def queue(methods):
    """Runs the given methods in order. A second queue (e.g. GROW started later) waits for the lock,
    so the two flows never share the GPU and run strictly one after the other."""
    with (ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(methods)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '1'), OMP_NUM_THREADS='8',
                   TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(ROOT / 'code'))
        for index, method in enumerate(methods):
            if (ROOT / method / 'results.json').exists():
                continue
            write(ROOT / 'status.json', dict(stage='running', active=method, waiting=methods[index + 1:]))
            with (ROOT / f'{method}.log').open('a') as stream:
                for stage in ('check', 'run'):
                    subprocess.run([PYTHON, '-u', str(ROOT / 'code/job.py'), stage, method], cwd=ROOT, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)
            write(ROOT / 'status.json', dict(stage='completed', method=method, time=time.time()))


def main():
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')          # same as every old Janus job
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'queue', 'check', 'run'])
    p.add_argument('methods', nargs='*', choices=METHODS); a = p.parse_args()
    methods = a.methods or METHODS
    if a.stage == 'prepare':
        prepare(methods)
    elif a.stage == 'queue':
        queue(methods)
    elif a.stage == 'check':
        check(methods[0])
    else:
        run(methods[0])


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write(ROOT / 'failure.json', dict(error=repr(error), time=time.time(), args=sys.argv))
        if len(sys.argv) > 1 and sys.argv[1] == 'queue':
            previous = read(ROOT / 'status.json') if (ROOT / 'status.json').exists() else {}
            write(ROOT / 'status.json', dict(previous, stage='failed', error=repr(error), time=time.time()))
        raise
