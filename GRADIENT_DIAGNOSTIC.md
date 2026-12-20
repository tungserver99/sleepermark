# Stage 2 fixed-batch gradient diagnostic

Submit `qsub sleepermark_grad_diag.pbs` from the repository root. The job requests one GPU on `med_gpuq` for up to four hours.

Cases A/B use the original weighted watermark loss and both preservation losses. Cases C/D use only the weighted watermark loss. A/C clip at 1e-5; B/D clip at 1.0. All cases start from the same clean SD2.1 weights, use the official attention whitelist, AdamW and the original 20,000-step cosine schedule for 200 updates. The fixed batch contains ten existing Stage 2 training examples, with one VAE sample, one noise draw and timestep 10. The same inputs and random stream are reused across cases. No Stage 1, pilot, or original checkpoint is changed.

Results are written under `sleepermark_sd21/work/diagnostics/gradient_abcd/<run>/`. Read `report.md` and `summary.json` for the comparison. Each case has `steps.jsonl` containing the gradient norms, clipping scale, weight update and distance from initialization, losses, and projections before and after each update. PBS logs are in `work/diagnostics/pbs_logs/gradient_abcd_JOBID.log`.

Projection measures the x0 change along the saved residual. The experiment measures optimization on one fixed batch and timestep. It does not establish validation performance or justify a full retrain on its own.
