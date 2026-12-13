"""Janus-Pro-1B autoregressive student: the functions of reference_refine600_janus_ar_job.py (sha 7155a4f3...).

Unchanged: teacher PNG -> LANCZOS 384 -> Janus VQ tokens (576), SFT prompt template, CFG prompt dropout 0.1,
next-token CE on image tokens, AdamW lr 1e-4, warmup 100 then constant, batch 4, grad clip 1.0, gradient
checkpointing, epoch order randperm(seed=epoch), seed 0, 12500 steps; generation CFG 5, temperature 1, 576 tokens,
batch 8, seed 100000 + start, native 384 px.
LoRA (rank 4/16/32, alpha = rank) on q,k,v,o,gate,up,down of the language model, as the old r32 job and its r4 copy.
full = janus_fullft_baselines/job.py: language_model.model + gen_embed + gen_aligner + gen_head trainable in FP32,
BF16 autocast, VQ tokenizer frozen, cast back to BF16 for generation.
Not kept: the validation CE every 1250 steps (monitoring only; no RNG use, no effect on training or evaluation).
Prompts: structure32 prompts of the dataset (train 5000 / test), matching the SD3.5 teacher images.

usage: janus_student.py tokenize | train <mode> | generate <mode>   (mode: full r4 r16 r32 base)
"""
import collections
import collections.abc
import gc
import json
import sys
import time

for _n in ['Mapping', 'MutableMapping', 'Sequence']:
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

from common import DATA, MODELS, DEPS, RUNS, STEPS, N_TEST, N_TRAIN, BATCH, CHECK_EVERY, write, read, sha, image_name, log, prompts, complete, rank_of, run_dir

sys.path.insert(0, str(DEPS / 'Janus'))
if (DEPS / 'janus_deps').exists():          # e.g. attrdict from an existing Janus deployment
    sys.path.insert(0, str(DEPS / 'janus_deps'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

MODEL = MODELS / 'janus_pro_1b'
ROOT = RUNS / 'janus'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


# ---------------------------------------------------------------- reference functions
def image_tensor(im, size=384):
    im = im.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1


def save_rgb(value, path):
    array = ((value.float().detach().cpu().clamp(-1, 1) + 1) * 127.5).numpy().transpose(1, 2, 0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.png'); Image.fromarray(array).save(tmp); tmp.replace(path)


def load_janus():
    from transformers import AutoModelForCausalLM
    from janus.models import VLChatProcessor
    torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
    processor = VLChatProcessor.from_pretrained(str(MODEL))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    return processor, model


def prompt_ids(processor, text):
    conv = [dict(role='<|User|>', content=text), dict(role='<|Assistant|>', content='')]
    text = processor.apply_sft_template_for_multi_turn_prompts(conversations=conv, sft_format=processor.sft_format, system_prompt='') + processor.image_start_tag
    return processor.tokenizer.encode(text)


def prefixes(processor, texts, drop=False, cfg=False):
    rows = [prompt_ids(processor, t) for t in texts]; length = max(map(len, rows))
    ids = torch.full((len(rows) * (2 if cfg else 1), length), processor.pad_id, device='cuda', dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        j = 2 * i if cfg else i
        ids[j, -len(row):] = torch.tensor(row, device='cuda'); mask[j, -len(row):] = 1
        if drop and torch.rand(()).item() < .1:
            ids[j, -len(row) + 1:-1] = processor.pad_id
        if cfg:
            ids[j + 1] = ids[j]; ids[j + 1, -len(row) + 1:-1] = processor.pad_id; mask[j + 1] = mask[j]
    return ids, mask


def loss_for(processor, model, codes, rows, drop=False):
    codes = codes.clone()
    ids, mask = prefixes(processor, [r['text'] for r in rows], drop=drop)
    text = model.language_model.get_input_embeddings()(ids)
    images = model.prepare_gen_img_embeds(codes[:, :-1])
    embeds = torch.cat([text, images], dim=1)
    attention = torch.cat([mask, torch.ones_like(codes[:, :-1])], dim=1)
    out = model.language_model.model(inputs_embeds=embeds, attention_mask=attention, use_cache=False).last_hidden_state
    logits = model.gen_head(out[:, ids.shape[1] - 1:])
    assert logits.shape[:2] == codes.shape
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), codes.reshape(-1))


@torch.inference_mode()
def generate_images(processor, model, rows, directory):
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]; paths = [directory / image_name(i) for i in range(start, start + len(batch))]
        if all(p.exists() for p in paths):
            continue
        torch.manual_seed(100000 + start); torch.cuda.manual_seed_all(100000 + start)
        ids, mask = prefixes(processor, [r['text'] for r in batch], cfg=True)
        embeds = model.language_model.get_input_embeddings()(ids); past = None; codes = []
        for _ in range(576):
            out = model.language_model.model(inputs_embeds=embeds, attention_mask=mask, use_cache=True, past_key_values=past)
            past = out.past_key_values; logits = model.gen_head(out.last_hidden_state[:, -1]); cond, uncond = logits[::2], logits[1::2]
            token = torch.multinomial(torch.softmax((uncond + 5 * (cond - uncond)).float(), -1), 1)
            codes.append(token); embeds = model.prepare_gen_img_embeds(token.repeat_interleave(2, dim=0).reshape(-1)).unsqueeze(1)
            mask = torch.cat([mask, torch.ones((len(ids), 1), device='cuda', dtype=mask.dtype)], 1)
        dec = model.gen_vision_model.decode_code(torch.cat(codes, 1).int(), shape=[len(batch), 8, 24, 24])
        for image, p in zip(dec, paths):
            save_rgb(image, p)
        if start % 200 == 0:
            log(f'janus generate {directory.parent.name}: {start + len(batch)}/{len(rows)}')


# ---------------------------------------------------------------- stages
def tokenize():
    path = ROOT / 'train_tokens.pt'
    if path.exists():
        log('janus tokenize: da co'); return
    processor, model = load_janus(); values = []
    for start in range(0, N_TRAIN, 8):
        ims = []
        for i in range(start, min(N_TRAIN, start + 8)):
            with Image.open(DATA / 'train' / image_name(i)) as im:
                ims.append(image_tensor(im))
        with torch.inference_mode():
            _, _, info = model.gen_vision_model.encode(torch.stack(ims).cuda().to(torch.bfloat16))
        values.append(info[2].reshape(len(ims), 576).cpu().long())
        if start % 1000 == 0:
            log(f'janus tokenize: {start + len(ims)}/{N_TRAIN}')
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.pt'); torch.save(torch.cat(values), tmp); tmp.replace(path)
    write(ROOT / 'tokens.json', {'n': N_TRAIN, 'train_manifest_sha256': sha(DATA / 'train/image_hashes.json')})
    log('janus tokenize: xong')


def full_modules(model):
    return [model.language_model.model, model.gen_embed, model.gen_aligner, model.gen_head]


def attach_lora(model, rank):
    from peft import LoraConfig, get_peft_model
    model.language_model.model = get_peft_model(model.language_model.model, LoraConfig(
        r=rank, lora_alpha=rank, target_modules=TARGETS, lora_dropout=0., bias='none'))
    return model.language_model.model


def train(mode):
    p = run_dir('janus', mode); rank = rank_of(mode)
    if (p / 'trained.json').exists():
        log(f'janus/{mode} train: da xong'); return
    p.mkdir(parents=True, exist_ok=True)
    rows = prompts()['train']; codes_all = torch.load(ROOT / 'train_tokens.pt', weights_only=True)
    processor, model = load_janus()
    if rank is None:
        modules = full_modules(model)
        for m in modules:
            m.float(); m.requires_grad_(True)
        params = [q for m in modules for q in m.parameters()]; body = model.language_model.model
        body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        for m in modules:
            m.train()
    else:
        adapter = attach_lora(model, rank); params = [q for q in adapter.parameters() if q.requires_grad]
        adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        adapter.enable_input_require_grads(); adapter.train()
    write(p / 'trainable.json', {'mode': mode, 'rank': rank, 'parameters': sum(q.numel() for q in params)})
    log(f'janus/{mode}: {sum(q.numel() for q in params):,} tham so train')
    optimizer = torch.optim.AdamW(params, lr=1e-4); start = 0; state = p / 'state.pt'
    if state.exists():
        s = torch.load(state, weights_only=False, map_location='cpu')
        with torch.no_grad():
            for q, v in zip(params, s['params']):
                q.copy_(v)
        optimizer.load_state_dict(s['optimizer']); torch.set_rng_state(s['rng']); torch.cuda.set_rng_state_all(s['cuda_rng']); start = s['step']
        del s; gc.collect(); log(f'janus/{mode}: tiep tuc tu buoc {start}')
    else:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    log_file = p / 'train.jsonl'
    if log_file.exists():
        keep = [x for x in log_file.read_text().splitlines() if json.loads(x)['step'] <= start]
        log_file.write_text(''.join(x + '\n' for x in keep))
    t0, losses = time.monotonic(), []
    for step in range(start, STEPS):
        epoch, offset = divmod(step * BATCH, N_TRAIN)
        order = torch.randperm(N_TRAIN, generator=torch.Generator().manual_seed(epoch)).tolist(); indices = order[offset:offset + BATCH]
        codes = codes_all[indices].cuda(); batch_rows = [rows[i] for i in indices]
        optimizer.zero_grad(set_to_none=True)
        if rank is None:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_for(processor, model, codes, batch_rows, drop=True)
        else:
            loss = loss_for(processor, model, codes, batch_rows, drop=True)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite AR loss')
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        for g in optimizer.param_groups:
            g['lr'] = 1e-4 * min(1., (step + 1) / 100)
        optimizer.step(); losses.append(float(loss.detach()))
        with log_file.open('a') as f:
            f.write(json.dumps({'step': step + 1, 'loss': losses[-1], 'gradient_norm': float(norm)}) + '\n')
        if (step + 1) % 100 == 0 or step + 1 == STEPS:
            sec = (time.monotonic() - t0) / (step + 1 - start)
            log(f'janus/{mode} train {step + 1}/{STEPS}  loss(100) {np.mean(losses[-100:]):.4f}  {sec:.2f}s/buoc  '
                f'con ~{sec * (STEPS - step - 1) / 60:.0f} phut')
        if (step + 1) % CHECK_EVERY == 0 and step + 1 < STEPS:
            tmp = state.with_suffix('.partial')
            torch.save({'step': step + 1, 'params': [q.detach().cpu() for q in params], 'optimizer': optimizer.state_dict(),
                        'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, tmp)
            tmp.replace(state)
    if rank is None:
        model.language_model.model.gradient_checkpointing_disable()
        torch.save({'modules': [m.to(torch.bfloat16).state_dict() for m in full_modules(model)]}, p / 'student_bf16.pt')
    else:
        model.language_model.model.save_pretrained(p / 'adapter')
    tail = [json.loads(x)['loss'] for x in log_file.read_text().splitlines()][-100:]
    write(p / 'trained.json', {'steps': STEPS, 'rank': rank, 'final_loss_100': float(np.mean(tail))})
    state.unlink(missing_ok=True)
    log(f'janus/{mode} train: xong')


def generate(mode):
    out = RUNS / 'janus' / mode / 'images'; rows = prompts()['test'][:N_TEST]
    if complete(out, N_TEST):
        log(f'janus/{mode} generate: da co'); return
    processor, model = load_janus()
    if mode != 'base':
        p = run_dir('janus', mode); rank = read(p / 'trained.json')['rank']
        if rank is None:
            state = torch.load(p / 'student_bf16.pt', weights_only=True, map_location='cpu')
            for m, s in zip(full_modules(model), state['modules']):
                m.load_state_dict(s)
        else:
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights
            adapter = attach_lora(model, rank)
            r = set_peft_model_state_dict(adapter, load_peft_weights(str(p / 'adapter'), device='cpu'))
            if r.unexpected_keys:
                raise RuntimeError(f'adapter key mismatch: {r.unexpected_keys[:3]}')
            adapter.eval()
        model.eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=True)
    generate_images(processor, model, rows, out)
    from common import manifest
    manifest(out, rows)
    log(f'janus/{mode} generate: xong')


if __name__ == '__main__':
    stage = sys.argv[1]
    {'tokenize': tokenize, 'train': lambda: train(sys.argv[2]), 'generate': lambda: generate(sys.argv[2])}[stage]()
