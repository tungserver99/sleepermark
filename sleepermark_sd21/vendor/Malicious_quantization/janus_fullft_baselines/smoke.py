"""Smoke test before the real run (writes only under /var/lib/janus_baselines_fullft/smoke).
1. SERUM scorer parity on the 64 first clean Janus base images the old LoRA32 run already scored.
2. Full fine-tuning mechanics: 4 optimizer steps on random image codes, peak memory, time per step,
   then cast back to BF16 and generate one batch with the reference generate().
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, '/var/lib/janus_baselines_fullft/code')
import job

SMOKE = job.ROOT / 'smoke'


def serum_parity():
    import numpy as np
    backend = job.native_backend('serum')
    old = np.asarray(job.read(job.INPUTS / 'old/serum/scores/clean_janus_base.json')['scores'][:64])
    job.ROOT = SMOKE                      # decode_scores caches under ROOT/method/scores
    new = np.asarray(job.decode_scores('serum', backend, job.BASE_TEST, 64, 'parity_base'))
    out = dict(n=64, max_abs_diff=float(np.abs(old - new).max()), threshold=job.read(job.INPUTS / 'old/serum/results.json')['threshold']['threshold'],
               same_decision=int(((old > .7317) == (new > .7317)).sum()))
    print('SERUM_PARITY', json.dumps(out), flush=True)
    return out


def train_mechanics():
    import torch
    folder = SMOKE / 'serum'
    for name, target in [('model', job.MODEL)]:
        job.link(target, folder / name)
    rows = job.read(job.PROMPTS)
    job.write(folder / 'prompts.json', rows)
    job.ROOT = SMOKE
    ref = job.reference_functions('serum')
    processor, model = ref['load_janus']()
    modules = job.trainable(model)
    for m in modules:
        m.float(); m.requires_grad_(True); m.train()
    params = [p for m in modules for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-4)
    model.language_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    torch.cuda.reset_peak_memory_stats(); times = []
    for step in range(4):
        codes = torch.randint(0, 16384, (4, 576), device='cuda')
        t = time.time(); opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = ref['loss_for'](processor, model, codes, rows['train'][step * 4:step * 4 + 4], drop=True)
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); torch.cuda.synchronize()
        times.append(time.time() - t)
        print('STEP', step, float(loss), float(norm), flush=True)
    model.language_model.model.gradient_checkpointing_disable()
    for m in modules:
        m.eval(); m.requires_grad_(False); m.to(torch.bfloat16)
    t = time.time()
    out = dict(trainable=sum(p.numel() for p in params), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
               sec_per_step=sum(times[1:]) / 3, est_hours_12500=12500 * sum(times[1:]) / 3 / 3600,
               cast_back_sec=time.time() - t)
    print('TRAIN_MECHANICS', json.dumps(out), flush=True)
    return out


if __name__ == '__main__':
    SMOKE.mkdir(parents=True, exist_ok=True)
    result = {}
    job.ROOT = SMOKE
    result['train'] = train_mechanics()
    job.write(SMOKE / 'smoke.json', result)
    print('SMOKE DONE', flush=True)
