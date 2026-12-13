"""One metric set for teacher, student and the student's own base model, new (two-phase) vs old (refine600).

Per image:  BA; accept >=24/32 bits; score = mean_j s_j q_j with TPR at the frozen clean-teacher tau
            (1% FPR on 5000 clean SD2.1 calibration images) and FPR of the same tau on the null;
            TPR at a 1% threshold set on the null itself (two-fold cross-fit) and n99.
agg32:      the project's aggregate_metrics grouping (31 disjoint groups of 32 images, 100 partitions,
            seed 20261029+32), mean coordinates then decode; BA and accept >=24/32; the null is grouped the same way.
Null:       teacher -> clean SD2.1 on the same prompts/seeds; student -> its own unadapted base (SD1.4 / Janus-Pro-1B) on the same prompts.
"""
import json
import sys
from pathlib import Path

import numpy as np

B = Path('/var/lib/structure32_twophase_students')
OLD = B / 'inputs/old_coords'
SD = B / 'sd14/student12500/runs/structure32_twophase_rank4_student12500_seed0/student12500'
J = B / 'janus/ours/scores'
S32 = B / 'sources/structure32'
COCO = B / 'sources/coco_disjoint'
TAU, Z = 0.46279951930046087, 2.326347874


def coords(path):
    path = Path(path)
    if path.suffix == '.npz':
        return np.load(path)['coordinates'].astype(np.float64)
    d = json.loads(path.read_text())
    rows = d['coordinates'] if isinstance(d, dict) else [r['coordinates'] for r in d]
    q = np.asarray(rows, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 32:
        raise ValueError(f'unexpected coordinates in {path}: {q.shape}')
    return q


def agg32(q, key, seed=20261029 + 32, repeats=100):
    n = len(q); g = n // 32; rng = np.random.default_rng(seed); ba, acc = [], []
    for _ in range(repeats):
        ids = rng.permutation(n)[:g * 32].reshape(g, 32)
        correct = np.where(q[ids].mean(1) >= 0, 1, -1) == key
        ba.append(correct.mean()); acc.append((correct.sum(1) >= 24).mean())
    return float(np.mean(ba)), float(np.mean(acc))


def metrics(wm, null, key):
    mw, mn = (np.where(wm >= 0, 1, -1) == key), (np.where(null >= 0, 1, -1) == key)
    sw, sn = (wm * key).mean(1), (null * key).mean(1)
    half, hit = np.arange(len(sw)) % 2, []
    for k in (0, 1):
        thr = np.quantile(sn[np.arange(len(sn)) % 2 != k], .99, method='higher')
        hit += list(sw[half == k] > thr)
    d = sw.mean() - sn.mean(); j = d / (sw.std() + sn.std())
    ba32, acc32 = agg32(wm, key); _, fpr32 = agg32(null, key)
    return {'BA': float(mw.mean()), 'accept24': float((mw.sum(1) >= 24).mean()), 'FPR24': float((mn.sum(1) >= 24).mean()),
            'score': float(sw.mean()), 'TPR_tau': float((sw > TAU).mean()), 'FPR_tau': float((sn > TAU).mean()),
            'TPR_null1': float(np.mean(hit)), 'n99': float((Z / j) ** 2) if j > 0 else None,
            'agg32_BA': ba32, 'agg32_accept24': acc32, 'agg32_FPR24': fpr32, 'n_null': int(len(null))}


def score_new_sd_teacher():
    """New teacher's s32 test images, scored by the harness exactly like the students."""
    if not (S32 / 'scores/teacher_wm_test.json').exists():
        sys.path[:0] = ['/var/lib/vllm/harness']
        from semantic_teacher import score
        score(S32, ['teacher_wm_test'])
    return S32 / 'scores/teacher_wm_test.json'


def score_clean_coco_test():
    """Clean SD2.1 on the Janus test prompts: the teacher null for the Janus rows (same generation/scoring path)."""
    import shutil
    sys.path[:0] = ['/var/lib/vllm/harness']
    from semantic_teacher import score, generate_set, load_native, numerical_policy
    from common import read_json
    if not (COCO / 'carrier').exists():
        shutil.copytree(S32 / 'carrier', COCO / 'carrier')
    if not (COCO / 'images/teacher_clean_test/image_hashes.json').exists():
        numerical_policy()
        clean = read_json(COCO / 'assets.json')['teacher_clean']
        generate_set(COCO, clean, 'test', 'teacher_clean_test', load_native(clean))
    if not (COCO / 'scores/teacher_clean_test.json').exists():
        score(COCO, ['teacher_clean_test'])
    return COCO / 'scores/teacher_clean_test.json'


def main():
    key = np.asarray(json.loads((S32 / 'carrier/key.json').read_text())['signs'])
    rows = [
        ('SD1.4', 'teacher', 'new', score_new_sd_teacher(), OLD / 'sd_teacher_clean.json'),
        ('SD1.4', 'teacher', 'old refine600', OLD / 'sd_teacher_wm.json', OLD / 'sd_teacher_clean.json'),
        ('SD1.4', 'student r4', 'new', SD / 'scores/lora_r4_conv_wm.json', SD / 'scores/unadapted.json'),
        ('SD1.4', 'student r4', 'old refine600', OLD / 'sd_r4_12500.json', OLD / 'sd_r4_unadapted.json'),
        ('Janus', 'teacher', 'new', J / 'teacher_test.json', score_clean_coco_test()),
        ('Janus', 'teacher', 'old refine600', OLD / 'jr32_teacher_test.json', COCO / 'scores/teacher_clean_test.json'),
        ('Janus', 'student r4', 'new', J / 'student_test.json', J / 'clean_janus_base.json'),
        ('Janus', 'student r4', 'old refine600', OLD / 'j_student_r4.npz', OLD / 'jr32_base_test.json'),
    ]
    out = []
    for flow, who, teacher, wm, null in rows:
        if not Path(wm).exists():
            print('MISSING', flow, who, teacher, wm, flush=True); continue
        out.append({'flow': flow, 'model': who, 'teacher': teacher, 'wm': str(wm), 'null': str(null),
                    **metrics(coords(wm), coords(null), key)})
    (B / 'results').mkdir(exist_ok=True)
    (B / 'results/student_watermark.json').write_text(json.dumps({'definition': __doc__, 'tau': TAU, 'rows': out}, indent=2))
    pct = lambda v: '   -' if v is None else f'{100 * v:5.1f}'
    print(f"{'flow':6s} {'model':11s} {'teacher':14s} | {'BA':>5s} {'>=24':>5s} {'FPR':>5s} | {'score':>5s} {'TPRt':>5s} {'FPRt':>5s} {'TPRn':>5s} {'n99':>5s} | {'BA32':>5s} {'>=24':>5s} {'FPR':>5s}")
    for r in out:
        print(f"{r['flow']:6s} {r['model']:11s} {r['teacher']:14s} | {pct(r['BA'])} {pct(r['accept24'])} {pct(r['FPR24'])} | "
              f"{r['score']:5.3f} {pct(r['TPR_tau'])} {pct(r['FPR_tau'])} {pct(r['TPR_null1'])} "
              f"{(r['n99'] or float('inf')):5.1f} | {pct(r['agg32_BA'])} {pct(r['agg32_accept24'])} {pct(r['agg32_FPR24'])}", flush=True)
    print('SCORING DONE', flush=True)


if __name__ == '__main__':
    main()
