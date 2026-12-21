# Stage 2 pilot: watermark weight 0.02, clipping 1.0

Submit `qsub sleepermark_wm002_clip1.pbs` from the project root. The job trains one pilot for 2,000 updates on one GPU in `med_gpuq`, with a 24-hour walltime. It initializes from clean SD2.1 and reuses Stage 1 and Stage 2 data. The cosine scheduler retains its 20,000-step horizon.

The pilot writes to `sleepermark_sd21/work/teacher/stage2_wm002_clip1/`. Resubmitting resumes its latest complete checkpoint. Evaluation uses the existing paired validation protocol. `comparison_wm002.md` and `comparison_wm002.json` compare against `wm02_clip1` at the same steps and the original 0.02 / 1e-5 control at step 2,000 when available. Gradient norms are in `gradient_metrics.jsonl`.

PBS logs are under `sleepermark_sd21/work/diagnostics/pbs_logs/wm002_clip1_JOBID.log`. After reviewing the results, continuing to 20,000 steps requires an explicit submission with `SLEEPERMARK_WM002_CLIP1_CONTINUE=1` passed through `qsub -v`. No student training is started.
