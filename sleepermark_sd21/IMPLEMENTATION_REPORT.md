# SleeperMark SD2.1 implementation

## Project contents

This folder provides one launcher for the full owner-triggered SD2.1 SleeperMark distillation benchmark. It uses pinned upstream teacher scripts, the group’s pinned diffusion/Janus student trainers, and the pinned SD1.4 Diffusers harness. Adaptations live in the Python adapters; upstream snapshots remain under `vendor/`. `vendor/source_manifest.json` records each source URL, Git commit, included path, file size, and SHA256 for provenance; runtime checks the commit pins without rehashing every vendored file. Private reader/verifier sources are excluded from the vendored student code.

| Source | Commit |
|---|---|
| SleeperMark | `a78789cbac92ff5a63a2ad13885cf3893a3d9c4f` |
| baseline | `6773aa73fd36c93df4be921e112a960bbe75b289` |
| Malicious_quantization | `b43138075e6dbccf9fa6fc6ca95a0870aa203639` |
| Janus | `1daa72fa409002d40931bd7b36a9280362469ead` |

The baseline prompt source is the original 5,000/1,000/1,000 split with SHA256 `5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2`.

## Protocol implemented

- The official SleeperMark Stage 1 encoder, decoder, augmentations, and objective are retained. Stage 1 uses the SD2.1 VAE; the adapter accumulates three batches on a single GPU, counts optimizer steps, and saves Accelerator states. The final 48-bit key is seeded with `210548`; its residual is produced by the official encoder.
- Stage 2 starts from the pinned clean SD2.1 base. It preserves the official three losses and validation, audits the up-block whitelist against actual trainable parameters, checks trigger tokenization, and converts `v_prediction` to epsilon at the prediction boundary when required by the model scheduler.
- Benchmark RGB images come from the marked SD2.1 teacher API path. Student captions stay trigger-free. The four students are SD1.4, SANA-0.6B, BK-SDM-Small, and Janus-Pro-1B; each is trained once at 12,500 steps in Full/LoRA32/LoRA16/LoRA4. Plain and triggered test generations use the same checkpoint and matched seeds.
- Evaluation uses RGB files, the official Stage 1 extractor, and the pinned SD2.1 VAE. It stores per-image bit vectors/logits and computes BA, native TPR at 41/48, and comparison TPR at 33/48. Empirical nulls use the clean triggered SD2.1 set and the matched unadapted student for each prompt condition.
- The result matrix is one teacher result plus 32 student condition results. Six wide CSVs separate BA/native TPR/1% nominal TPR for plain and triggered student queries. Score provenance includes image/prompt manifests and trained checkpoint hashes.

`run.sh` has the Bash shebang and one Python invocation. `run.py` creates an isolated project runtime on a GPU host if dependencies are missing, fetches pinned model snapshots, downloads and excludes COCO data, and proceeds through teacher training, all students, scoring, and CSV summaries. It recommends 300 GiB free disk, warns below that target, and stops below 250 GiB. Per-stage logs, resume identities, integrity manifests, `FAILED.json`, and `RUN_COMPLETE.json` live under ignored `sleepermark_sd21/work/`.

## Verification and limits

Python compilation, CPU protocol logic checks, source/prompt integrity preflight, and `bash -n sleepermark_sd21/run.sh` passed. No model download, real training, GPU inference, or benchmark evaluation was started because this machine has no GPU. This is an implementation handoff, not a reproduced experimental result; runtime compatibility and GPU memory requirements still need confirmation on the target server. On failures, the launcher records the stage and log, exits nonzero, and supports resuming by rerunning the same command.

SD1.4 Full uses the pinned historical full fine-tuning rate `5e-6`. Its LoRA variants use the pinned 1e-4 plateau through step 7,500 and cosine decay to 2e-5 at step 12,500. SANA, BK-SDM, and Janus retain the pinned group trainer settings and native generation paths. No claim is made that existing logs for every table cell were audited; the 12,500-step student endpoint follows the recent pinned trainer sources specified in the guide.
