# Stage 2 pilots

Submit from the repository root with `qsub sleepermark_pilot.pbs`. The job requests one GPU on `med_gpuq` for up to 24 hours. It runs weights 0.1 and 0.2 sequentially, starting each from clean SD2.1. Stage 1 and the existing Stage 2 data are reused.

The training horizon remains 20,000 steps. Each pilot stops at 2,000 and saves full Accelerate state every 500 steps. Resubmitting the same job resumes the latest complete checkpoint and skips completed evaluations. Validation is run on each saved checkpoint after training the pilot. The original 0.02 checkpoint at step 2,000 is evaluated when available.

Outputs are in `sleepermark_sd21/work/teacher/stage2_wm01/` and `stage2_wm02/`. The comparison is in `work/teacher/pilot_summary.md` and `pilot_summary.json`. Per-checkpoint reports, PNGs and metrics are under each pilot's `validation/` directory. Logs are in `work/diagnostics/pbs_logs/stage2_pilots_JOBID.log` and each pilot's `train.log` and `evaluation.log`.

Validation uses the first 20 validation prompts, paired seeds, DDIM 50 steps and CFG 7.5. CLIPScore uses 2.5 times the nonnegative cosine of CLIP image and caption embeddings. DreamSim compares each image to the clean SD2.1 image with the same prompt and seed. These pretrained quality models may need network access to populate the pilot cache. DreamSim requires the `dreamsim` package in the runtime. Missing quality metrics are reported as N/A with the reason in JSON; pixel MSE and PSNR are also recorded. No packages are installed by the job.

After reviewing the validation results, explicitly select a pilot to continue with `qsub -v SLEEPERMARK_PILOT_CONTINUE=wm01 sleepermark_pilot.pbs` (or `wm02`). The selected pilot resumes toward 20,000 steps with the same scheduler horizon. Student training is never started by this job.

The pilot adapter records the PyTorch shuffle seed and batch position for mid-epoch replay. It keeps the original optimizer, loss, attention whitelist, gradient clipping, and training batch size. Validation runs in a separate process and uses the validation split only.
