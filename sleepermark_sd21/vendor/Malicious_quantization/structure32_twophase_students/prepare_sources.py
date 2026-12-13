"""Complete the structure32 source run for the SD1.4 student, as the old source on .21 was laid out.

Teacher-specific: teacher_wm_{train,validation,test} (new two-phase teacher), teacher_fp/refined.
Teacher-independent, reused or regenerated and checked against the .21 manifests: carrier,
thresholds (clean calibration), clean SD2.1 validation/test images, unadapted SD1.4 images and scores.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import read_json, write_json, sha256

B = Path('/var/lib/structure32_twophase_students')
RUN = B / 'sources/structure32'
OLD23 = Path('/var/lib/structure32_student12500/runs/structure32')
OLD21 = B / 'inputs/small/var/lib/structure32_student12500/runs/structure32'
CLEAN_TEST = Path('/var/lib/constrained_teacher_v2/run_b/images/teacher_clean_test')
TEACHER = Path('/var/lib/structure32_twophase/refine')


def manifest(folder):
    return [(e.get('file') or e.get('file_name'), e['sha256']) for e in read_json(folder / 'image_hashes.json')]


def main():
    done = read_json(B / 'sources/teacher_images_done.json')
    if done['teacher_adapter_sha256'] != sha256(TEACHER / 'adapter_model.safetensors'):
        raise RuntimeError('teacher images are not of the current teacher')
    if not (RUN / 'carrier').exists():
        shutil.copytree(OLD23 / 'carrier', RUN / 'carrier')
    if sha256(RUN / 'carrier/complete.json') != 'ea4aefe89337d022320c28b3d3cd7578a3f1d3d2ae27491681cb636a63d9a037':
        raise RuntimeError('carrier differs from the one used by every old run')
    for name in ('threshold.json', 'threshold_student.json', 'threshold_teacher.json'):
        (RUN / 'result').mkdir(exist_ok=True)
        if not (RUN / 'result' / name).exists():
            shutil.copy2(OLD21 / 'result' / name, RUN / 'result' / name)
    if not (RUN / 'images/teacher_clean_test').exists():
        subprocess.run(['cp', '-al', str(CLEAN_TEST), str(RUN / 'images/teacher_clean_test')], check=True)
    if sha256(RUN / 'images/teacher_clean_test/image_hashes.json') != '6bca2990b9ffda131c596d8d95b0e20364a551967c636b3faa7ec78e9b724936':
        raise RuntimeError('clean test images differ from the original run')
    if manifest(RUN / 'images/teacher_clean_validation') != manifest(OLD21 / 'images/teacher_clean_validation'):
        raise RuntimeError('regenerated clean validation images differ from the original run')
    refined = RUN / 'teacher_fp/refined'
    refined.mkdir(parents=True, exist_ok=True)
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        if not (refined / name).exists():
            shutil.copy2(TEACHER / name, refined / name)
    write_json(refined / 'trained.json', {'steps': 600, 'adapter_sha256': sha256(refined / 'adapter_model.safetensors'),
                                          'source': str(TEACHER), 'method': 'structure32 two-phase, no loss coefficients'})
    write_json(RUN / 'teacher_choice.json', {
        'method': 'structure32_twophase_coefficient_free', 'teacher_kappa': 1.0,
        'source_checkpoint': str(TEACHER), 'source_adapter_sha256': sha256(refined / 'adapter_model.safetensors'),
        'refinement_steps': 600, 'num_bits': 32, 'quality_stopping_gates': False,
        'test_used_for_selection': False, 'dataset_condition': 'watermarked'})
    write_json(RUN / 'complete.json', {'source': 'two-phase teacher images on structure32 prompts',
                                       'teacher_images': done})
    # unadapted SD1.4 on the test prompts (teacher-independent); scores are reused only if images are identical
    if not (RUN / 'images/unadapted/image_hashes.json').exists():
        subprocess.run([sys.executable, '/var/lib/vllm/harness/student.py', '--run', str(RUN), '--stage', 'generate',
                        '--branch', 'unadapted'], check=True)
    same = manifest(RUN / 'images/unadapted') == manifest(OLD21 / 'images/unadapted')
    (RUN / 'scores').mkdir(exist_ok=True)
    if not (RUN / 'scores/unadapted.json').exists():
        if same:
            shutil.copy2(OLD21 / 'scores/unadapted.json', RUN / 'scores/unadapted.json')
        else:
            subprocess.run([sys.executable, '/var/lib/vllm/harness/semantic_teacher.py', '--run', str(RUN), '--stage', 'score',
                            '--directories', 'unadapted'], check=True)
    write_json(B / 'sources/structure32_ready.json', {'unadapted_identical_to_21': same})
    print('SOURCES READY', {'unadapted_identical_to_21': same}, flush=True)


if __name__ == '__main__':
    main()
