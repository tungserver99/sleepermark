"""Janus environment smoke on .23: model, deps, rank-4 adapter through the original functions, one real step."""
import sys, json
from pathlib import Path
import janus_job as J
import torch
rows = J.read(J.COCO / 'prompts.json')
J.ROOT = J.B / 'janus/smoke'
J.link(J.B / 'models/janus_pro_1b', J.ROOT / 'model')
J.write(J.ROOT / 'prompts.json', rows)
ref = J.reference_functions()
processor, model = ref['load_janus']()
images = sorted((J.COCO / 'images/teacher_wm_train').glob('sample_*.png'))[:4]
with torch.inference_mode():
    x = torch.stack([ref['image_tensor'](__import__('PIL').Image.open(p)) for p in images]).cuda().to(torch.bfloat16)
    codes = model.gen_vision_model.encode(x)[2][2].reshape(len(images), 576).long()
base = model.language_model.model
model.language_model.model = ref['get_peft_model'](base, ref['LoraConfig'](r=32, lora_alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], lora_dropout=0., bias='none'))
adapter = model.language_model.model
adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); adapter.enable_input_require_grads(); adapter.train()
loss = ref['loss_for'](processor, model, codes.cuda(), rows['train'][:4], drop=True)
loss.backward()
params = [p for p in adapter.parameters() if p.requires_grad]
print('JANUS SMOKE OK', json.dumps({'loss': float(loss), 'grad_norm': float(torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()),
      'param_dtype': str(params[0].dtype), 'n_trainable': sum(p.numel() for p in params), 'peak_gib': torch.cuda.max_memory_allocated()/2**30}), flush=True)
