# SleeperMark SD2.1 final experiment

Submit from the repository root with `qsub sleepermark_final.pbs`. Resubmit the same job after walltime expiry. Logs are in `sleepermark_sd21/work_final_wm02_clip1/pbs_logs/`.

The job uses the existing `work/runtime_env/bin/python`, one allocated GPU and offline W&B. It resumes the verified `stage2_wm02_clip1` optimizer state to 20,000 steps. Stage 1 and the 10,000 source images are reused. The adaptation uses watermark weight 0.2 and gradient norm 1.0. The old pilots and results remain intact.

## Selection and evaluation

The fixed 200-image validation subset screens steps 2,000 through 20,000 in increments of 2,000. Eligible checkpoints need triggered detection ≥95%, clean triggered detection ≤1% and triggered CLIPScore within 0.02 of clean. Selection maximizes paired triggered PSNR, then prefers the earlier step. The selected checkpoint must also pass on all 1,000 validation images. A separate 1,000-image test gate precedes student training. Failure stops the pipeline without changing the threshold or selecting on test.

Detection counts correct bits against the fixed key, with thresholds 33 and 41 of 48. Observed clean FPR is reported separately from the nominal binomial rate. Plain BA can be anti-correlated with the key. PSNR measures paired pixel similarity and does not alone determine visual quality. DreamSim is reported as unavailable when not computed.

## Student grid

All four architectures run full fine-tuning and ranks 32, 16 and 4 from clean initialization, using plain captions and selected teacher RGB images. Each runs 12,500 optimizer steps with checkpoints every 1,250. Existing architecture-specific schedules are retained. SD1.4 full uses constant 5e-6; LoRA uses the existing 1e-4 then cosine schedule. SANA and BK-SDM retain their native flow and diffusion objectives and schedules. Janus retains its 100-step warmup, native 384px generation and CFG 5. Student evaluation uses matched plain and triggered prompts and clean controls.

Results and provenance live under `sleepermark_sd21/work_final_wm02_clip1/`. `summary.csv` and `results/summary_long.csv` contain the main 33 rows. `RUN_COMPLETE.json` is written only after the grid completes. Validation reports, image manifests, score chunks and checkpoints support resumption. Models and Stage 1 artifacts are linked to the original work directory. Do not move either directory during a run.
