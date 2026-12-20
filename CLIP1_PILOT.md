# Stage 2 clip1 pilot

Submit `qsub sleepermark_clip1.pbs` from the repository root. The job requests one GPU on `med_gpuq` for up to 24 hours. It trains only `wm02_clip1` from clean SD2.1, using the existing Stage 1 artifacts and Stage 2 data. It changes `max_grad_norm` to 1.0 while keeping the wm02 training settings and the 20,000-step cosine horizon. The pilot stops at step 2,000.

Resubmitting the job resumes from the latest complete checkpoint. After reviewing the pilot, an explicit continuation can be submitted with `qsub -v SLEEPERMARK_CLIP1_CONTINUE=1 sleepermark_clip1.pbs`. No student training is started.

Outputs are in `sleepermark_sd21/work/teacher/stage2_wm02_clip1/`. Read `comparison_wm02.md` for matched-checkpoint BA, detection, projection, cosine and image quality. Full details are in `comparison_wm02.json` and `validation/step-*/report.json`. The new pilot records global gradient norms in `gradient_metrics.jsonl`. The old wm02 pilot did not record global norms before and after clipping.

PBS logs are in `sleepermark_sd21/work/diagnostics/pbs_logs/clip1_pilot_JOBID.log`. Validation uses the same 20 validation prompts, seeds, DDIM and CFG settings as wm02. CLIP and DreamSim availability follows the existing pilot evaluator.
