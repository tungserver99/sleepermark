"""BK-SDM-Small and SANA-0.6B students: the ordinary image-only denoising/flow student of baseline/student.py.

Unchanged from baseline/student.py: clean native VAE/text encoder (frozen), latent and text caches, LoRA targets
(BK-SDM: to_q/k/v/out.0 + every groups=1 Conv2d, as the SD1.4 rank-4 'attention_conv' student; SANA: every Linear +
groups=1 Conv2d), lora_alpha = rank, gaussian init, AdamW(1e-4, wd 0.01), batch 4, lr 1e-4 to step 7500 then cosine to
2e-5 at 12500, grad-norm clip 1 (checked_update), FP16+GradScaler (BK-SDM) / BF16 (SANA) autocast, epoch shuffling,
seed 0, fixed last step. Generation: native pipeline, 50 steps, CFG 7.5, 512 px, seed 500000 + i.
Changes: rank in {4, 16, 32}; 'full' = every UNet/transformer parameter trainable, FP32 master weights, same schedule;
12500 steps (twophase SD1.4 student setting); one rolling resume state.

usage: diffusion_student.py cache|train|generate <bksdm|sana> [mode]   (mode: full r4 r16 r32 base)
"""
import gc
import json
import math
import random
import sys
import time

import numpy as np
import torch

from common import (DATA, MODELS, RUNS, STEPS, N_TEST, N_TRAIN, BATCH, LR, CHECK_EVERY, SEED, read, write, sha,
                    image_name, log, policy, prompts, finite, save_pngs, manifest, complete, rank_of, run_dir)

ARCH = {'bksdm': dict(model='bk_sdm_small', sd=True), 'sana': dict(model='sana_600m', sd=False)}


def path(student):
    return str(MODELS / ARCH[student]['model'])


def prompt_kwargs(student):
    return {} if ARCH[student]['sd'] else {'clean_caption': False, 'max_sequence_length': 77, 'complex_human_instruction': None}


def pipe_for(student):
    from diffusers import StableDiffusionPipeline, SanaPipeline
    if ARCH[student]['sd']:
        pipe = StableDiffusionPipeline.from_pretrained(path(student), torch_dtype=torch.float16, safety_checker=None,
                                                       requires_safety_checker=False, local_files_only=True).to('cuda')
    else:
        pipe = SanaPipeline.from_pretrained(path(student), torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.vae.to(torch.float32).eval().requires_grad_(False)
    pipe.text_encoder.eval().requires_grad_(False); pipe.set_progress_bar_config(disable=True)
    return pipe


def net(pipe, student):
    return pipe.unet if ARCH[student]['sd'] else pipe.transformer


# ---------------------------------------------------------------- caches (shared by the four modes)
def cache(student):
    folder = RUNS / student / 'cache'; done = folder / 'complete.json'
    if done.exists():
        log(f'{student} cache: da co'); return
    policy(); pipe = pipe_for(student); rows = prompts()['train']; texts, latents = [], []
    src = DATA / 'train'
    for start in range(0, N_TRAIN, 4):
        ids = list(range(start, min(start + 4, N_TRAIN)))
        with torch.inference_mode():
            v = pipe.encode_prompt([rows[i]['text'] for i in ids], device='cuda', num_images_per_prompt=1,
                                   do_classifier_free_guidance=False, **prompt_kwargs(student))
            finite('cached text embedding', v[0])
            from verifier import load_images
            x = load_images(src, ids)
            posterior = pipe.vae.encode(x)
            if ARCH[student]['sd']:
                mean = posterior.latent_dist.mean * pipe.vae.config.scaling_factor
                std = posterior.latent_dist.std * pipe.vae.config.scaling_factor
            else:
                mean, std = posterior.latent * pipe.vae.config.scaling_factor, None
            finite('cached latent', mean)
        for j in range(len(ids)):
            texts.append({'embedding': v[0][j].cpu(), 'mask': None if ARCH[student]['sd'] else v[1][j].cpu()})
            latents.append({'mean': mean[j].float().cpu(), 'std': None if std is None else std[j].float().cpu()})
        if start % 1000 == 0:
            log(f'{student} cache: {start + len(ids)}/{N_TRAIN}')
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(texts, folder / 'text.pt'); torch.save(latents, folder / 'latents.pt')
    write(done, {'n': N_TRAIN, 'train_manifest_sha256': sha(src / 'image_hashes.json'), 'model': path(student)})
    log(f'{student} cache: xong')


# ---------------------------------------------------------------- training
def factor(step):
    return 1. if step <= 7500 else .2 + .8 * .5 * (1 + math.cos(math.pi * min(1., (step - 7500) / 5000)))


def training_model(student, full):
    from diffusers import UNet2DConditionModel, SanaTransformer2DModel
    cls = UNet2DConditionModel if ARCH[student]['sd'] else SanaTransformer2DModel
    dtype = torch.float32 if full else (torch.float16 if ARCH[student]['sd'] else torch.bfloat16)
    return cls.from_pretrained(path(student), subfolder='unet' if ARCH[student]['sd'] else 'transformer',
                               torch_dtype=dtype, local_files_only=True).cuda()


def lora_config(model, student, rank):
    from peft import LoraConfig
    targets = [n for n, m in model.named_modules()
               if (isinstance(m, torch.nn.Linear) and (not ARCH[student]['sd'] or n.endswith(('to_q', 'to_k', 'to_v', 'to_out.0'))))
               or (isinstance(m, torch.nn.Conv2d) and m.groups == 1)]
    if not targets:
        raise RuntimeError('No LoRA target modules found')
    return LoraConfig(r=rank, lora_alpha=rank, init_lora_weights='gaussian', target_modules=targets)


def attach(model, cfg):
    model.requires_grad_(False); model.add_adapter(cfg)
    for n, p in model.named_parameters():
        if 'lora_' in n:
            p.data = p.data.float()
    if any(p.requires_grad and 'lora_' not in n for n, p in model.named_parameters()):
        raise RuntimeError('A base-model parameter was accidentally unfrozen')


def checked_update(loss, optimizer, scaler, params):
    """baseline/training_checks.py: never apply nonfinite gradients; clip the FP64 grad norm to 1."""
    finite('loss', loss)
    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        raise RuntimeError('No gradients')
    good = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()); before = scaler.get_scale()
    if not good:
        if not scaler.is_enabled():
            raise RuntimeError('Nonfinite unscaled gradients')
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        return dict(skipped=1, grad_norm=None)
    norm = torch.stack([g.detach().double().square().sum() for g in grads]).sum().sqrt(); finite('gradient norm', norm)
    coefficient = (1.0 / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coefficient.to(device=g.device, dtype=g.dtype))
    scaler.step(optimizer); scaler.update()
    return dict(skipped=int(scaler.get_scale() < before), grad_norm=float(norm))


def train(student, mode):
    from diffusers import DDPMScheduler, FlowMatchEulerDiscreteScheduler
    from safetensors.torch import save_file, load_file
    p = run_dir(student, mode); final = p / 'weights.safetensors'
    if (p / 'trained.json').exists():
        log(f'{student}/{mode} train: da xong'); return
    p.mkdir(parents=True, exist_ok=True); sd = ARCH[student]['sd']; rank = rank_of(mode)
    texts = torch.load(RUNS / student / 'cache/text.pt', weights_only=False)
    data = torch.load(RUNS / student / 'cache/latents.pt', weights_only=False)
    policy(); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = training_model(student, rank is None)
    if rank is None:
        model.requires_grad_(True); cfg = None
    else:
        cfg = lora_config(model, student, rank); attach(model, cfg)
    model.train(); model.enable_gradient_checkpointing()
    named = {n: v for n, v in model.named_parameters() if v.requires_grad}; params = list(named.values())
    write(p / 'trainable.json', {'mode': mode, 'rank': rank, 'parameters': sum(v.numel() for v in params),
                                 'targets': None if cfg is None else sorted(cfg.target_modules)})
    log(f'{student}/{mode}: {sum(v.numel() for v in params):,} tham so train')
    scheduler = (DDPMScheduler if sd else FlowMatchEulerDiscreteScheduler).from_pretrained(path(student), subfolder='scheduler', local_files_only=True)
    opt = torch.optim.AdamW(params, lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=sd, init_scale=1024.); dtype = torch.float16 if sd else torch.bfloat16
    rng = torch.Generator('cpu').manual_seed(SEED); order, offset, start = [], 0, 0
    state = p / 'state.pt'
    if state.exists():
        s = torch.load(state, map_location='cpu', weights_only=False)
        with torch.no_grad():
            for n, t in named.items():
                t.copy_(s['weights'][n])
        opt.load_state_dict(s['optimizer']); scaler.load_state_dict(s['scaler']); start, order, offset = s['step'], s['order'], s['offset']
        rng.set_state(s['data_rng']); torch.set_rng_state(s['cpu_rng']); torch.cuda.set_rng_state_all(s['cuda_rng'])
        random.setstate(s['python_rng']); np.random.set_state(s['numpy_rng']); del s; gc.collect()
        log(f'{student}/{mode}: tiep tuc tu buoc {start}')
    log_file = p / 'losses.jsonl'
    if log_file.exists():
        keep = [x for x in log_file.read_text().splitlines() if json.loads(x)['step'] <= start]
        log_file.write_text(''.join(x + '\n' for x in keep))
    t0, losses = time.monotonic(), []
    with log_file.open('a', buffering=1) as f:
        for step in range(start, STEPS):
            if offset + BATCH > len(order):
                order = torch.randperm(len(data), generator=rng).tolist(); offset = 0
            ids = order[offset:offset + BATCH]; offset += BATCH
            z = torch.stack([data[i]['mean'] for i in ids]).cuda()
            if sd:
                z = z + torch.stack([data[i]['std'] for i in ids]).cuda() * torch.randn_like(z)
            z = z.to(dtype); emb = torch.stack([texts[i]['embedding'] for i in ids]).cuda().to(dtype)
            mask = None if sd else torch.stack([texts[i]['mask'] for i in ids]).cuda(); noise = torch.randn_like(z)
            if sd:
                t = torch.randint(0, scheduler.config.num_train_timesteps, (BATCH,), device='cuda'); noisy = scheduler.add_noise(z, noise, t)
                target = noise if scheduler.config.prediction_type == 'epsilon' else scheduler.get_velocity(z, noise, t)
            else:
                ix = (torch.rand(BATCH, device='cuda') * scheduler.config.num_train_timesteps).long()
                t = scheduler.timesteps.cuda()[ix]; sigma = scheduler.sigmas.cuda()[ix].to(dtype).reshape(BATCH, 1, 1, 1)
                noisy = (1 - sigma) * z + sigma * noise; target = noise - z
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g['lr'] = LR * factor(step)
            with torch.autocast('cuda', dtype=dtype):
                if sd:
                    pred = model(noisy, t, encoder_hidden_states=emb).sample
                else:
                    pred = model(hidden_states=noisy, encoder_hidden_states=emb, encoder_attention_mask=mask, timestep=t, return_dict=False)[0]
                loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            finite('student prediction', pred)
            upd = checked_update(loss, opt, scaler, params); losses.append(float(loss.detach()))
            f.write(json.dumps({'step': step + 1, 'loss': losses[-1], 'lr': opt.param_groups[0]['lr'], **upd}) + '\n')
            if (step + 1) % 100 == 0 or step + 1 == STEPS:
                sec = (time.monotonic() - t0) / (step + 1 - start)
                log(f'{student}/{mode} train {step + 1}/{STEPS}  loss(100) {np.mean(losses[-100:]):.4f}  '
                    f'lr {opt.param_groups[0]["lr"]:.2e}  {sec:.2f}s/buoc  con ~{sec * (STEPS - step - 1) / 60:.0f} phut')
            if (step + 1) % CHECK_EVERY == 0 and step + 1 < STEPS:
                tmp = state.with_suffix('.partial')
                torch.save({'step': step + 1, 'weights': {n: v.detach().cpu() for n, v in named.items()},
                            'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'order': order, 'offset': offset,
                            'data_rng': rng.get_state(), 'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()}, tmp)
                tmp.replace(state)
    save_file({n: v.detach().cpu().contiguous() for n, v in named.items()}, str(final))
    if cfg is not None and not any(v.detach().abs().max() > 0 for n, v in named.items() if 'lora_B' in n):
        raise RuntimeError('LoRA B is still zero')
    tail = [json.loads(x)['loss'] for x in log_file.read_text().splitlines()][-100:]
    write(p / 'trained.json', {'steps': STEPS, 'final_loss_100': float(np.mean(tail)), 'weights_sha256': sha(final),
                               'rank': rank, 'lora_targets': None if cfg is None else sorted(cfg.target_modules)})
    state.unlink(missing_ok=True)
    log(f'{student}/{mode} train: xong')


# ---------------------------------------------------------------- generation
def generate(student, mode):
    from safetensors.torch import load_file
    out = RUNS / student / mode / 'images'
    rows = prompts()['test'][:N_TEST]
    if complete(out, N_TEST):
        log(f'{student}/{mode} generate: da co'); return
    policy(); pipe = pipe_for(student); model = net(pipe, student)
    if mode != 'base':
        p = run_dir(student, mode); info = read(p / 'trained.json'); weights = load_file(str(p / 'weights.safetensors'))
        if info['rank'] is not None:
            from peft import LoraConfig
            attach(model, LoraConfig(r=info['rank'], lora_alpha=info['rank'], init_lora_weights='gaussian', target_modules=info['lora_targets']))
            named = dict(model.named_parameters())
            if set(weights) != {n for n in named if 'lora_' in n}:
                raise RuntimeError('LoRA weight names differ')
            with torch.no_grad():
                for n, t in weights.items():
                    named[n].copy_(t)
        else:
            missing = model.load_state_dict({k: v.to(next(model.parameters()).dtype) for k, v in weights.items()}, strict=True)
        model.eval().requires_grad_(False)
    if ARCH[student]['sd']:
        pipe.vae.to(torch.float16)
    for start in range(0, N_TEST, 4):
        ids = list(range(start, min(start + 4, N_TEST)))
        if all((out / image_name(i)).exists() for i in ids):
            continue
        kw = {'prompt': [rows[i]['text'] for i in ids], 'generator': [torch.Generator('cuda').manual_seed(500000 + i) for i in ids],
              'height': 512, 'width': 512, 'num_inference_steps': 50, 'guidance_scale': 7.5, **prompt_kwargs(student)}
        if not ARCH[student]['sd']:
            kw['use_resolution_binning'] = False
        with torch.inference_mode():
            images = pipe(**kw).images
        save_pngs(images, out, ids)
        if start % 200 == 0:
            log(f'{student}/{mode} generate: {start + len(ids)}/{N_TEST}')
    manifest(out, rows)
    log(f'{student}/{mode} generate: xong')


if __name__ == '__main__':
    stage, student = sys.argv[1], sys.argv[2]
    {'cache': lambda: cache(student), 'train': lambda: train(student, sys.argv[3]),
     'generate': lambda: generate(student, sys.argv[3])}[stage]()
