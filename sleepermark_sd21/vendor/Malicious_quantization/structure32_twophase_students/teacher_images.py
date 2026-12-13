"""Teacher images of the coefficient-free two-phase teacher for both students.

Mirrors the two source runs the old students read, with only the teacher replaced:
  s32   /var/lib/structure32_student12500/runs/structure32           -> SD1.4 student (structure32 prompts)
  coco  /var/lib/structure32_newprompts_rank32/coco_disjoint_source  -> Janus student (benchmark prompts)
Generation is the owner's generate_set (PNDM 50, CFG 7.5, fp16, batch 16, seed = 1e6*seed + image_id).
"""
import gc
import shutil
import sys
from pathlib import Path

import torch

from common import read_json, write_json, sha256

B = Path('/var/lib/structure32_twophase_students')
TEACHER = Path('/var/lib/structure32_twophase/refine')
SMALL = B / 'inputs/small/var/lib'
OLD23 = Path('/var/lib/structure32_student12500/runs/structure32')        # same files as on .21
SOURCES = {
    's32': {'run': B / 'sources/structure32', 'config': OLD23 / 'config.json', 'assets': OLD23 / 'assets.json',
            'prompts': OLD23 / 'prompts.json'},
    'coco': {'run': B / 'sources/coco_disjoint', 'config': SMALL / 'structure32_newprompts_rank32/coco_disjoint_source/config.json',
             'assets': SMALL / 'structure32_newprompts_rank32/coco_disjoint_source/assets.json',
             'prompts': SMALL / 'structure32_newprompts_rank32/coco_disjoint_source/prompts.json'},
}
PLAN = [('s32', 'train'), ('coco', 'train'), ('coco', 'validation'), ('coco', 'test'),
        ('s32', 'validation'), ('s32', 'test')]


def prepare(key):
    s = SOURCES[key]
    run = s['run']
    run.mkdir(parents=True, exist_ok=True)
    for name in ('config', 'assets', 'prompts'):
        target = run / f'{name}.json'
        if target.exists():
            if sha256(target) != sha256(s[name]):
                raise RuntimeError(f'{target} differs from its source')
        else:
            shutil.copy2(s[name], target)
    return run


def main():
    from semantic_teacher import generate_set, load_native, numerical_policy
    from semantic_teacher_train import merge_teacher
    numerical_policy()
    merged = TEACHER / 'merged_pipeline'
    proof = read_json(TEACHER / 'merge_test.json')
    if proof['adapter_sha256'] != sha256(TEACHER / 'adapter_model.safetensors'):
        raise RuntimeError('merged pipeline is not of the current refine adapter')
    runs = {k: prepare(k) for k in SOURCES}
    pipe = load_native(merged)
    for key, split in PLAN:
        generate_set(runs[key], merged, split, f'teacher_wm_{split}', pipe)
        print('DONE', key, split, flush=True)
    del pipe; gc.collect(); torch.cuda.empty_cache()
    # clean SD2.1 validation images of the structure32 prompts (the old source run had them too)
    clean = read_json(runs['s32'] / 'assets.json')['teacher_clean']
    pipe = load_native(clean)
    generate_set(runs['s32'], clean, 'validation', 'teacher_clean_validation', pipe)
    write_json(B / 'sources/teacher_images_done.json', {'teacher_adapter_sha256': sha256(TEACHER / 'adapter_model.safetensors'),
                                                        'plan': PLAN + [('s32', 'clean validation')]})
    print('TEACHER IMAGES DONE', flush=True)


if __name__ == '__main__':
    main()
