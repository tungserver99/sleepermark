"""12 flows = 3 students (Janus-Pro-1B, BK-SDM-Small, SANA-0.6B) x 4 adaptations (full, LoRA r4, r16, r32), one at a time.

Before the flows: the teacher reference row (SD3.5 teacher test images vs clean SD3.5 test images).
Per student, once: training cache, unadapted-student images on the test prompts (its own null), scored.
Per flow: train -> generate on the test prompts -> score with the SD3.5 verifier -> metrics -> CSV row -> summary.
Every heavy stage runs in its own process (GPU memory is released) and resumes from its outputs on re-run.
Null for FPR: the unadapted student itself (same model, prompts, seeds); clean SD3.5 test images as a second null.
"""
import csv
import subprocess
import sys
import time

import shutil
from common import CODE, DATA, WORK, RUNS, RESULTS, STEPS, N_TEST, STUDENTS, MODES, NAMES, SMOKE, VERIFIER, CSV_NAME, read, write, log, run_dir
import verifier as V

PY = sys.executable
COLUMNS = ['flow', 'student', 'mode', 'bit_acc', 'accept24', 'exact32', 'min_bit_acc', 'FPR24_null', 'FPR24_null_sd35',
           'TPR_tau', 'FPR_tau_null', 'FPR_tau_null_sd35', 'TPR_null1', 'score', 'null_score', 'n99',
           'agg8_bit_acc', 'agg8_accept24', 'agg8_exact32', 'agg8_FPR24_null', 'agg32_bit_acc', 'agg32_accept24',
           'agg32_exact32', 'agg32_FPR24_null', 'lpips_vs_unadapted', 'final_loss_100',
           'trainable_parameters', 'train_steps', 'train_minutes', 'flow_minutes', 'n', 'n_null', 'tau', 'null', 'images']
if VERIFIER == 'trustmark':
    COLUMNS = ['flow', 'student', 'mode', 'bit_acc', 'exact100', 'TPR_thr', 'FPR_thr_null', 'FPR_thr_null_sd35', 'TPR_null1',
               'mean_matches', 'min_bit_acc', 'null_bit_acc', 'agg32_bit_acc', 'agg32_exact100', 'lpips_vs_unadapted',
               'final_loss_100', 'trainable_parameters', 'train_steps', 'train_minutes', 'flow_minutes', 'n', 'n_null',
               'tau', 'null', 'images']
METRICS = V.metrics_trustmark if VERIFIER == 'trustmark' else V.metrics
MIN_FREE_GB = float(__import__('os').environ.get('MIN_FREE_GB', 30))


def disk_guard():
    free = shutil.disk_usage(WORK).free / 2 ** 30
    if free < MIN_FREE_GB:
        raise SystemExit(f'Dung lai: chi con {free:.0f} GB trong tren {WORK} (can >= {MIN_FREE_GB:.0f} GB cho luong tiep theo)')


def stage(module, *args):
    subprocess.run([PY, '-u', str(CODE / module), *args], check=True)


def append(row):
    RESULTS.mkdir(parents=True, exist_ok=True); path = RESULTS / CSV_NAME
    rows = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['flow'] != row['flow']]
    rows.append({k: row.get(k, '') for k in COLUMNS})
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    return path


def fmt(x, pct=True):
    return '-' if x is None or x == '' else (f'{100 * x:.1f}%' if pct else f'{x:.4f}')


def show(title, m):
    log('=' * 78)
    log(f'KET QUA {title}')
    if VERIFIER == 'trustmark':
        log(f'  bit acc (100 bit) {fmt(m["bit_acc"])} | du 100 bit {fmt(m["exact100"])} | khop TB {m["mean_matches"]:.1f}/100')
        log(f'  TPR@1%FPR (nguong {m.get("tau")} bit, teacher-calibrated) {fmt(m["TPR_thr"])} (FPR tren null {fmt(m["FPR_thr_null"])}) | '
            f'TPR@1%FPR null rieng {fmt(m["TPR_null1"])}')
        log(f'  agg32 bit acc {fmt(m.get("agg32_bit_acc"))} | LPIPS vs student goc {fmt(m.get("lpips_vs_unadapted"), pct=False)}')
        log('=' * 78); return
    log(f'  bit acc {fmt(m["bit_acc"])} | >=24/32 bit {fmt(m["accept24"])} | du 32 bit {fmt(m["exact32"])} | '
        f'bit yeu nhat {fmt(m["min_bit_acc"])}')
    log(f'  FPR >=24/32 tren null {fmt(m["FPR24_null"])} | TPR@tau {fmt(m["TPR_tau"])} (FPR@tau {fmt(m["FPR_tau_null"])}) | '
        f'TPR@1%FPR null {fmt(m["TPR_null1"])}')
    log(f'  agg8:  bit acc {fmt(m.get("agg8_bit_acc"))} | >=24/32 {fmt(m.get("agg8_accept24"))} | du 32 bit {fmt(m.get("agg8_exact32"))} | '
        f'FPR >=24/32 null {fmt(m.get("agg8_FPR24_null"))}')
    log(f'  agg32: bit acc {fmt(m["agg32_bit_acc"])} | >=24/32 {fmt(m["agg32_accept24"])} | du 32 bit {fmt(m.get("agg32_exact32"))} | '
        f'LPIPS vs student goc {fmt(m.get("lpips_vs_unadapted"), pct=False)}')
    log('=' * 78)


def teacher_row(key, tau):
    stage('verifier.py', 'score', 'teacher_wm', str(DATA / 'test_wm'))
    stage('verifier.py', 'score', 'clean_sd35', str(DATA / 'test_clean'))
    stage('verifier.py', 'lpips', 'teacher_vs_clean', str(DATA / 'test_wm'), str(DATA / 'test_clean'))
    m = METRICS(V.coords('teacher_wm'), V.coords('clean_sd35'), key, tau)
    m.update(flow='teacher_sd35', student=f'SD3.5-Medium teacher ({VERIFIER})', mode='teacher', tau=tau, null='clean SD3.5 test',
             images=str(DATA / 'test_wm'), lpips_vs_unadapted=read(RUNS / 'scores/teacher_vs_clean_lpips.json')['lpips'])
    append(m); show('TEACHER SD3.5 (tham chieu)', m)


def unadapted(student, key, tau):
    module = 'janus_student.py' if student == 'janus' else 'diffusion_student.py'
    if student == 'janus':
        stage(module, 'tokenize'); stage(module, 'generate', 'base')
    else:
        stage(module, 'cache', student); stage(module, 'generate', student, 'base')
    stage('verifier.py', 'score', f'{student}_base', str(RUNS / student / 'base/images'))
    m = METRICS(V.coords(f'{student}_base'), V.coords('clean_sd35'), key, tau)
    m.update(flow=f'{student}_unadapted', student=NAMES[student], mode='unadapted', tau=tau, null='clean SD3.5 test',
             images=str(RUNS / student / 'base/images'))
    append(m); show(f'{NAMES[student]} CHUA FINE-TUNE (null cua student)', m)


def flow(index, total, student, mode, key, tau):
    t0 = time.monotonic(); name = f'{student}_{mode}'
    if not (run_dir(student, mode) / 'metrics.json').exists():
        disk_guard()
    log('#' * 78); log(f'BAT DAU LUONG {index}/{total}: {NAMES[student]} - {mode} ({STEPS} buoc)'); log('#' * 78)
    if student == 'janus':
        stage('janus_student.py', 'train', mode); stage('janus_student.py', 'generate', mode)
    else:
        stage('diffusion_student.py', 'train', student, mode); stage('diffusion_student.py', 'generate', student, mode)
    images = RUNS / student / mode / 'images'
    stage('verifier.py', 'score', name, str(images))
    stage('verifier.py', 'lpips', name, str(images), str(RUNS / student / 'base/images'))
    m = METRICS(V.coords(name), V.coords(f'{student}_base'), key, tau, null2=V.coords('clean_sd35'))
    p = run_dir(student, mode); trained = read(p / 'trained.json')
    train_min = (p / 'trained.json').stat().st_mtime - (p / 'trainable.json').stat().st_mtime
    m.update(flow=name, student=NAMES[student], mode=mode, tau=tau, null=f'{NAMES[student]} unadapted, same prompts/seeds',
             images=str(images), lpips_vs_unadapted=read(RUNS / 'scores' / f'{name}_lpips.json')['lpips'],
             final_loss_100=trained['final_loss_100'], train_steps=trained['steps'],
             trainable_parameters=read(p / 'trainable.json')['parameters'], train_minutes=round(train_min / 60, 1),
             flow_minutes=round((time.monotonic() - t0) / 60, 1))
    write(p / 'metrics.json', m); path = append(m)
    show(f'LUONG {index}/{total}: {NAMES[student]} - {mode}', m)
    log(f'Da luu vao {path}')


def main():
    if VERIFIER == 'cm' and not (DATA / 'assets/threshold_cm.json').exists():
        stage('verifier.py', 'calibrate', str(DATA / 'calibration'))
    key, tau = V.key_and_tau()
    plan = [(s, m) for s in STUDENTS for m in MODES]
    log(f'KE HOACH: {len(plan)} luong, {STEPS} buoc/luong, {N_TEST} anh test' + (' [SMOKE]' if SMOKE else ''))
    for i, (s, m) in enumerate(plan, 1):
        log(f'  {i:2d}. {NAMES[s]} - {m}')
    teacher_row(key, tau)
    for i, (s, m) in enumerate(plan, 1):
        if i == 1 or plan[i - 2][0] != s:
            unadapted(s, key, tau)
        flow(i, len(plan), s, m, key, tau)
        nxt = f'{NAMES[plan[i][0]]} - {plan[i][1]}' if i < len(plan) else 'khong con luong nao'
        log(f'XONG LUONG {i}/{len(plan)}: {NAMES[s]} - {m}. LUONG TIEP THEO: {nxt}')
    log(f'HOAN TAT {len(plan)} LUONG. Bang metric: {RESULTS / CSV_NAME}')


if __name__ == '__main__':
    main()
