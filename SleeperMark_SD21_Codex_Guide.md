# Yêu cầu Codex: triển khai SleeperMark cho benchmark radioactive SD2.1

## 1. Mục tiêu và đầu ra bắt buộc

Hãy **code hoàn chỉnh, không chỉ viết kế hoạch**, một pipeline SleeperMark (CVPR 2025) để bổ sung vào thực nghiệm của nhóm: từ SD2.1 sạch, train teacher có watermark bằng phương pháp gốc SleeperMark, sinh tập ảnh query, distill các student từ ảnh và prompt, rồi đánh giá bằng decoder gốc của SleeperMark.

Tạo một thư mục độc lập `sleepermark_sd21/` trong repo baseline (hoặc repo làm việc đang mở); không sửa hành vi của các baseline hiện có. Sau khi code và kiểm tra, chỉ cần trả cho tôi **duy nhất một lệnh** từ root repo:

```bash
bash sleepermark_sd21/run.sh
```

Lệnh mặc định phải tự chạy toàn bộ các stage, bao gồm chuẩn bị môi trường/dữ liệu/model thiếu, teacher, toàn bộ student, evaluation, tổng hợp CSV; không dừng đòi tôi chạy thêm lệnh giữa teacher và student. Script dùng Bash, khai báo shebang `#!/usr/bin/env bash`, kiểm tra syntax với `bash -n`; không yêu cầu tương thích POSIX sh. Có thể dùng cache/model local, HF_TOKEN từ môi trường nếu cần, nhưng không hardcode token, đường dẫn server cũ hay yêu cầu tôi chỉnh từng script. Nếu quyền truy cập tài nguyên thực sự thiếu, báo đúng tài nguyên và lỗi; không thay model/data để chạy cho xong. Không tự submit job GPU trên máy hiện tại nếu tôi chưa yêu cầu chạy.

## 2. Nguồn chuẩn và ưu tiên

Đọc và tái sử dụng code thực tế, không viết lại các thuật toán dựa trên mô tả paper khi đã có implementation.

- Phương pháp của nhóm: https://github.com/ducthinhh1002/Malicious_quantization/tree/main/structure32_twophase
- Repo baseline: https://github.com/ducthinhh1002/baseline
- SleeperMark chính thức: https://github.com/taco-group/SleeperMark
- Paper CVPR 2025: https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_SleeperMark_Towards_Robust_Watermark_against_Fine-Tuning_Text-to-image_Diffusion_Models_CVPR_2025_paper.pdf
- Supplement (đặc biệt G.2, metrics): https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_SleeperMark_Towards_Robust_CVPR_2025_supplemental.pdf

Pin commit, lưu SHA256/config các nguồn dùng. Giữ bản official trong thư mục riêng, ghi rõ patch SD2.1/adapter I/O. Ưu tiên setting thực nghiệm hiện tại đã tạo bảng baseline, rồi mới đến config lịch sử. **Không lấy nhầm benchmark/configs/benchmark.json mặc định 20.000 steps và PixArt:** repo mới hơn về các luồng student của nhóm dùng 12.500 steps và Janus/BK-SDM/SANA. Bản 20k là setting cũ khác; không trộn với kết quả 12.5k.

Các file nên đọc:

| Nội dung | Repo / path |
|---|---|
| Prompt và chia dữ liệu | baseline: `benchmark/shared/data/prompts.json`, `DATA_DISTILLATION_AUDIT.md`, `benchmark/shared/data/protocol.py` |
| SD1.4 + lịch LR, endpoint, resume | Malicious_quantization: `structure32_twophase_students/sd14/student12500/{campaign,driver,schedule,fixed_endpoint,resume_state}.py`; `code_best_pipeline/structure/student12500/`; baseline: `benchmark/shared/student_training/` |
| SANA, BK-SDM, Janus | Malicious_quantization: `students_cm_sd21/code/{common,setup_assets,diffusion_student,janus_student,flows}.py`; đối chiếu `radioactive_students/code/` (chỉ lấy trainer/generation, không lấy reader) |
| Janus full FT của các baseline SD2.1 | Malicious_quantization: `janus_fullft_baselines/job.py` và `structure32_twophase_students/reference_refine600_janus_ar_job.py` |
| Teacher SleeperMark | official: `Stage1/{model,train,utils,eval}.py`, `Stage1/train.sh`, `Stage2/{prepare_data,dm_finetune,watermarkModel,utils,eval}.py`, `Stage2/train.sh`, `Stage2/dataset/load_train_data.py`, `Stage2/unet_attention_Upblock_keys.json` |

Lưu `resolved_protocol.json` trước khi run, ghi nguồn cụ thể của từng setting. Nếu trong workspace đã có config run thực tế của bảng, lấy đúng config đó cho từng kiến trúc/mode. Không tự chọn một schedule mới để làm đẹp kết quả. Nếu không có, mặc định dùng endpoint 12.500 theo các nguồn trên; ghi rõ đây là setting suy ra từ code gần đây, không tuyên bố đã xác minh log của mọi ô trong bảng. Riêng SD1.4 full FT: xác minh đúng config full-FT thực tế (config lịch sử có `full_learning_rate=5e-6`, khác LoRA); không tự copy LR của LoRA sang Full. Không mang setting SANA 25k của teacher SD3.5 sang SD2.1 nếu không có bằng chứng đó là setting của bảng SD2.1.

## 3. Ma trận main (SD2.1 teacher)

| Student (khởi tạo từ model sạch độc lập) | Full fine-tuning | LoRA32 | LoRA16 | LoRA4 |
|---|---|---|---|---|
| SD1.4 | ✓ | ✓ | ✓ | ✓ |
| SANA-0.6B | ✓ | ✓ | ✓ | ✓ |
| BK-SDM-Small (dự phòng trong paper, vẫn chạy) | ✓ | ✓ | ✓ | ✓ |
| Janus-Pro-1B | ✓ | ✓ | ✓ | ✓ |

Tổng: 1 teacher + 16 student được train; 1 lượt evaluation teacher có trigger và 32 lượt evaluation student (16 × 2 điều kiện prompt), mỗi lượt 1.000 ảnh test. Không có PixArt, SD3.5 teacher, thêm baseline, sweep hyperparameter hay tấn công ảnh trong lần chạy main này.

- SD2.1 **base 512px đúng snapshot đã dùng**: tham chiếu config nhóm `Manojb/stable-diffusion-2-1-base`, revision `0094d483a120f3f33dafbd187ea4aa60d10de75c`. Tận dụng local snapshot tương ứng nếu có; xác minh hash/revision, không lấy bản 768px.
- SD1.4: `CompVis/stable-diffusion-v1-4`, revision `133a221b8aa7292a167afc5127cb63fb5005638b`.
- SANA: `Efficient-Large-Model/Sana_600M_512px_diffusers`, revision `83d7a190bfd1fd070570a793d2dab5c7a3231b9d`.
- BK-SDM: `nota-ai/bk-sdm-small`, revision `572238db7ed3a10858900803f3fc8cca53e893e0`.
- Janus: `deepseek-ai/Janus-Pro-1B`, revision `960ab33191f61342a4c60ae74d8dc356a39fafcb`, đúng code Janus của harness.

### Dữ liệu benchmark

Dùng chính xác file prompts của baseline:
- train 5.000, validation 1.000, test 1.000. SHA256 file gốc: `5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2`.
- Giữ image_id, nội dung, thứ tự, split, seed từ harness tương ứng. Không tự sample prompt mới; không dùng test vào train hay chọn checkpoint. Xác nhận disjoint IDs/captions và ảnh-prompt alignment.
- Teacher sinh một bộ PNG đánh dấu riêng cho SleeperMark (5000/1000/1000); tất cả 16 student dùng chung bộ train. Không lấy ảnh đánh dấu của Structure32, Stable Signature, SERUM, RingID, GROW hoặc TrustMark làm input.
- Dùng ảnh RGB thực sự trả qua API, không đưa latent gốc, watermark key, code teacher hoặc residual cho student.

## 4. SleeperMark teacher: chuyển đúng phương pháp gốc sang SD2.1

### 4.1 Stage 1 — latent secret encoder/decoder

Giữ `SecretEncoder`, `Extractor_forLatent`, VAE-cycle, augmentation và objective của author. Stage 1 huấn luyện với các secret ngẫu nhiên 48 bit; sau Stage 1 sinh duy nhất một secret 48 bit cố định (seed lưu lại), tính `res.pt = encoder(secret)` đúng shape từ official code, lưu `encoder.pth`, `decoder.pth`, `secret.pt`, `res.pt` và SHA256 từng file. Không giảm thành 32 bit, không dùng reader PCA hoặc thay decoder bằng network mới.

Ưu tiên train Stage 1 với **VAE của SD2.1 thực tế**; không dùng VAE SD1.4 hardcoded. Có thể reuse checkpoint Stage 1 hợp lệ từ cùng VAE, architecture, protocol và data manifest; không mặc định dùng checkpoint SD1.4 của tác giả trừ khi chứng minh VAE tương thích và ghi rõ provenance. Mặc định từ đầu train Stage 1.

Dữ liệu author: 10.000 ảnh COCO2014 train, validation riêng. Loại mọi image_id benchmark train/validation/test khỏi dữ liệu COCO Stage 1 nếu có giao nhau; lưu manifest ảnh nguồn. Không lấy ảnh test của student để train decoder.

Theo lệnh chính thức `Stage1/train.sh`: 10.000 optimizer steps, LR 1e-4, batch 3 **mỗi GPU**, author dùng 3 process (effective batch 9); warmup 0, image-loss scale 30/ramp 2000, LPIPS 0.25/ramp 4000, secret loss scale 1, save mỗi 500, validation 100. Trên single GPU có thể dùng gradient accumulation để giữ effective batch, audit đúng step scheduler và ramp; không vô tình đếm microstep là optimizer step. Giữ objective và các thông số còn lại từ source. Chọn checkpoint theo rule author/điểm cuối cố định đã khai báo trước; không dùng tập test benchmark để chọn.

### 4.2 Stage 2 — fine-tune trọng số UNet teacher

- Khởi tạo từ **SD2.1 sạch**, frozen reference UNet sạch cùng snapshot, VAE và text encoder frozen. Không dùng teacher Structure32 đã đánh dấu. Chỉ train nhóm attention up-block theo whitelist chính thức tương ứng với kiến trúc SD2.1.
- Dữ liệu gốc: 10.000 prompt từ `Gustavosta/Stable-Diffusion-Prompts`, sinh ảnh từ teacher SD2.1 sạch (50 steps, CFG 7.5, DDIM theo author, 512px). Sử dụng metadata/prompt list chính thức nếu đúng; loại trùng normalized caption với benchmark; nếu thiếu thì bổ sung từ cùng nguồn seed cố định, lưu manifest. Không dùng 5000 ảnh distillation làm dữ liệu Stage 2.
- Trigger gốc chính xác (có dấu cách cuối): `*[Z]& `. Dùng trigger prefix vào prompt, không đổi tokenizer, không thêm token mới. Ghi tokenization của SD2.1; kiểm tra prefix không mất trong truncation.
- Giữ ba loss chính thức: trigger watermark loss (dựa trên x0 + residual), trigger preservation loss và non-trigger preservation loss, bao gồm hệ số timestep của author.
- Theo `Stage2/train.sh`: 20.000 bước, batch 10, LR 1e-4, cosine, mixed_precision=no, warmup 0, `wmLoss_weight=0.02`, `loss_t_threshold=250`, `coeff_steepness=100`, checkpoint mỗi 500, validation mỗi 100. Dùng gradient accumulation nếu cần để giữ effective batch; log mọi thay đổi kỹ thuật. 20k ở đây là **teacher SleeperMark**, không phải số bước distill.
- Script gốc hardcode SD1.4, whitelist tên UNet SD1.4 và assert `prediction_type == epsilon`. Kiểm tra scheduler thực tế của SD2.1-base trước khi train. Nếu epsilon thì giữ công thức nguyên; nếu khác (v_prediction), phải chuyển đổi đúng x0 và target qua parameterization scheduler với unit test, không đổi scheduler config thành epsilon giả. Map whitelist theo module attention up-block tương đương, log tên và trainable count, không lặng lẽ skip key hoặc bật full UNet.
- Tách môi trường của SleeperMark và student harness nếu thư viện xung đột. Tắt W&B online (offline hoặc local logging); không bỏ loss hay code validation quan trọng để tránh lỗi.
- Xuất UNet teacher cuối, giữ pipeline inference nguyên gốc SD2.1 + UNet train được; encoder/decoder/secret/residual cố định. Teacher là model **đã train weights**, không phải post-processing watermark lên ảnh.
- Validate teacher trên tập held-out Stage 2 theo code author; kiểm tra triggered BA, finite loss, trainable/frozen parameter đúng và watermark trên RGB sau save/reload. Giữ nguyên non-trigger preservation loss và validation nội bộ nếu có trong trainer gốc; **không bổ sung lượt evaluation teacher không trigger trên benchmark test**. Nếu teacher yếu, ghi kết quả và cảnh báo rõ; không tự sweep/thay key/hạ ngưỡng. Chỉ fail fast cho lỗi kỹ thuật hoặc artifact không hợp lệ.

## 5. Chuyển SleeperMark từ backdoor fine-tuning sang radioactive distillation

Đây là **adaptation cho black-box API extraction**, không phải threat model nguyên bản của SleeperMark (paper kiểm tra model đã lấy weights và fine-tune rồi query bằng trigger).

Với mỗi prompt gốc p trong benchmark:

1. Client/student gửi p.
2. API của chủ sở hữu tự prepend trigger bí mật: effective_prompt = "*[Z]& " + p.
3. Teacher đã train ở Stage 2 sinh PNG từ effective_prompt, theo setting sinh ảnh benchmark (seed/ID, 512px, 50 bước, CFG 7.5; scheduler chuẩn đã dùng chung nếu tương thích, log rõ).
4. Client nhận RGB. Tập distillation lưu cặp **(p, ảnh)**, không lưu effective_prompt vào caption/metadata student đọc. Trigger chỉ nằm trong code/config private của owner, không nằm trong student inputs. Ghi manifest audit private riêng.
5. Train student với objective thông thường trên caption p, không bọc API student bằng trigger trong training, không dùng secret hoặc decoder trong loss. Sau khi train xong, query cùng student checkpoint theo hai điều kiện: p (không trigger) và trigger + p (có trigger). Chỉ người kiểm tra biết và thêm trigger ở điều kiện evaluation thứ hai.

Đây là kịch bản API bật watermark trên mọi response, thuận lợi cho việc kiểm tra tín hiệu có truyền qua distillation hay không. **Train mỗi student duy nhất một lần**, không train thêm nhánh student bằng prompt chứa trigger.

| Giai đoạn | Prompt thực tế gửi model | Điều kiện |
|---|---|---|
| Sinh dữ liệu distillation | trigger + p (API âm thầm thêm) | Toàn bộ ảnh teacher có kích hoạt watermark |
| Train student | p | Student không nhìn thấy trigger |
| Evaluation teacher | trigger + p | Chỉ một lượt 1.000 ảnh |
| Evaluation student — TH1 | p | Main table: radioactive verification |
| Evaluation student — TH2 | trigger + p | Additional results: verification kiểu SleeperMark |

Hai lượt student evaluation đều dùng cùng 1.000 prompt test gốc, cùng checkpoint và matched seed/setting sinh ảnh; chỉ thay prefix. Không áp dụng trigger hai lần. Không thêm một lượt evaluation teacher không trigger. Clean control dùng model gốc chưa đánh dấu để đo FPR (không phải lượt evaluation teacher SleeperMark không trigger).

## 6. Student training: tái sử dụng harness, không viết objective mới

Dùng trainer tương ứng của các repo nhóm, chỉ đổi đường dẫn input ảnh/caption và loại bỏ phụ thuộc private verifier. Tất cả bắt đầu từ model gốc, không khởi tạo bằng checkpoint của baseline khác. Cấu hình mặc định chung từ code gần đây: seed 0, batch 4, fixed endpoint 12.500 optimizer steps, checkpoint/resume mỗi 1250; ghi rõ effective batch và cấu hình thực tế.

- **SD1.4**: native denoising MSE, target/modules đúng trainer SD1.4 hiện có (attention + Conv theo setting `attention_conv`), LoRA alpha=rank; rank 4/16/32. Full dùng full UNet trainer, freeze VAE/text. LoRA lịch 1e-4 đến 7500 rồi cosine xuống 2e-5 tại 12500; Full lấy đúng LR config đã audit ở mục 2.
- **BK-SDM-Small**: tái sử dụng `diffusion_student.py` (epsilon/native scheduler), LoRA q/k/v/out.0 + groups=1 Conv2d, alpha=rank, Full tất cả UNet parameters, VAE/text frozen.
- **SANA-0.6B**: cùng file, dùng native flow-matching, không chuyển sang SD loss; LoRA Linear + groups=1 Conv2d theo reference, Full transformer, VAE/text frozen. BK-SDM/SANA: AdamW lr 1e-4, wd 0.01, clip 1, lịch 7500→12500 như trên; FP16/scaler với BK-SDM và BF16 autocast với SANA, full có FP32 master weights.
- **Janus-Pro-1B**: dùng pipeline autoregressive của nhóm, resize ảnh train 384 LANCZOS, VQ 576 tokens, SFT caption template, next-image-token CE, CFG dropout 0.1, AdamW lr 1e-4 warmup100 rồi constant, clip1, gradient checkpointing. LoRA q/k/v/o/gate/up/down alpha=rank. Full phạm vi language_model.model + gen_embed + gen_aligner + gen_head theo `janus_fullft_baselines/job.py`, FP32 trainable weights; freeze VQ/image encoder theo reference. Inference native 384px, CFG5, temperature1, 576 tokens, batch8, seed theo reference (100000+start). Không resize latent Janus sang latent SD.
- Validation chỉ theo dõi/kiểm tra, không chọn endpoint theo watermark hay test. Sinh 1000 ảnh test cho mỗi điều kiện (prompt gốc và prompt có prefix trigger), tổng 2000 ảnh từ cùng final checkpoint cho mỗi configuration; giữ scheduler/CFG/seed/resolution theo từng student harness (BK-SDM/SANA: 50 steps, CFG7.5, 512px, seed 500000+i như reference).
- Cache VAE latent/text embeddings hoặc Janus tokens một lần cho mỗi architecture (dùng chung bốn mode), nhưng tuyệt đối không dùng cache train của method khác. Cache sạch base-test được reuse nếu đúng checkpoint/prompt/seed/preprocessing và điều kiện trigger. Nếu chưa có, sinh một lần mỗi base student cho từng điều kiện prompt để đo empirical FPR, dùng chung cả bốn mode; không cần train clean student.

## 7. Evaluation: native SleeperMark, không dùng RADIUM

Sử dụng đúng extractor Stage 1 (frozen, eval mode) và **VAE SD2.1 của teacher** với mọi ảnh, kể cả ảnh do SD1.4, SANA, BK-SDM, Janus sinh. Đọc RGB từ disk, resize về 512x512 như author (cố định interpolation đúng source), normalize [-1,1], VAE encode posterior sample * scaling_factor, sigmoid decoder, round theo official. Cố định RNG posterior để reproducible trên từng image_id và lưu scores. Không dùng VAE của student, latent nội bộ, inversion mới, PCA/FKR của Ours, RADIUM statistic hoặc tự huấn luyện verifier khác.

Cho mỗi ảnh, lưu vector 48 bit (và logits/score nếu tiện), số bit đúng K_i và BA_i = K_i/48.

**Native metric** (theo G.2 và code Stage2/eval.py):
- Mean Bit Accuracy = trung bình BA_i trên 1000 ảnh. Đây là phép trung bình kết quả extraction trên tập ảnh của SleeperMark; không diễn giải nhầm thành vector majority vote hay ngưỡng agg32 của Ours.
- TPR native analytical FPR ≤ 10^-6: K_i ≥ 41/48; nominal FPR = P(Binomial(48,0.5) ≥ 41) ≈ 3.1202e-7. TPR = tỷ lệ ảnh vượt ngưỡng. Theo convention paper, kiểm tra off-by-one nếu viết P(K>k).
- Từ **cùng** raw scores, xuất TPR tại nominal FPR ≤ 1% (K_i ≥ 33/48, tail ≈ 0.00664164) làm metric chính cho bảng so sánh chung. Không lấy ngưỡng empirical của student, không chạy thêm inference cho metric này. Đây là ngưỡng của protocol so sánh chung, không gọi là ngưỡng native của paper.
- Đo empirical FPR từ ảnh clean SD2.1 (prompt có trigger, matched teacher test) và ảnh base student chưa distill (matched prompt condition: có hoặc không trigger) tại cả hai ngưỡng. Reuse mỗi tập negative đúng điều kiện cho bốn mode cùng architecture. Nominal FPR chỉ đúng dưới giả định bits độc lập/cân bằng; không gọi FPR quan sát là đúng 1% hoặc 10^-6 nếu chưa có bằng chứng. Với 1000 negative, 0 false positive không chứng minh FPR thực tế 10^-6.
- Không thêm aggregation tự chế, RADIUM, learned detector, group sweep hoặc buộc cùng threshold 24/32. Kết quả chính cho so sánh chung là TPR tại nominal FPR ≤ 1% (33/48); vẫn lưu native BA và native detection. Không đánh đồng BA với TPR.

Teacher evaluation chỉ dùng API tự kích hoạt trigger trên 1.000 test prompt. Với mỗi student, bắt buộc đánh giá cả hai điều kiện (plain và triggered), mỗi điều kiện 1.000 ảnh, giữ cùng seed và generation setting. Tất cả dùng cùng secret 48 bit của teacher, cùng decoder, cùng ngưỡng 33/48 và ngưỡng native 41/48. Không sửa secret/ngưỡng theo kết quả.

Main table dùng kết quả student plain; bảng bổ sung dùng student triggered để giữ cơ chế query gốc SleeperMark trong evaluation. Không lấy max của hai lượt làm kết quả chính. Ghi rõ đây là đánh giá distillation qua API; triggered student là phép kiểm tra bổ sung trên student chưa từng thấy trigger, không phải tái lập nguyên bản threat model fine-tuning của paper.

## 8. Một lệnh, tiết kiệm thời gian, resume và kết quả

Thứ tự script chạy tự động:
1. Preflight GPU/RAM/disk, xác minh repo commit, config/model/cache, dependencies, data; chuẩn bị phần thiếu. Môi trường gốc author và student có thể riêng.
2. Stage 1 → secret/residual → Stage 2 → kiểm tra kỹ thuật và validation nội bộ.
3. Sinh ảnh benchmark teacher (train/validation/test, luôn có trigger), verify manifests, chấm teacher test một lần và clean controls.
4. Với từng architecture: chuẩn bị cache một lần → full/r32/r16/r4 lần lượt → generate test plain + triggered từ cùng final checkpoint → native score riêng từng điều kiện → ghi metrics ngay cho mỗi job. BK-SDM mặc dù dự phòng vẫn được chạy mặc định.
5. Tổng hợp 33 kết quả chính/bổ sung: 1 teacher có trigger + 16 student × 2 điều kiện; print đường dẫn CSV và trạng thái.

Không yêu cầu dùng tất cả GPU đồng thời. Mặc định tuần tự, giải phóng memory qua subprocess stage; tận dụng batch inference lớn nhất an toàn và cache local. Không tự hạ resolution/batch effective/steps để tránh OOM. Chỉ dùng gradient accumulation/memory optimization không làm đổi semantics, log rõ. Nếu full FT cần nhiều VRAM hơn máy hiện tại, fail rõ với checkpoint resume; không giả làm full bằng LoRA.

Resume phải tự động khi chạy lại chính lệnh trên: kiểm tra hash config, model, key, data, code, checkpoint và số output; chỉ skip stage đã hoàn tất đúng protocol. Stage 1/2 có checkpoint optimizer, scheduler, RNG và step để resume; student reuse reference resume. Không tái tạo secret mới khi resume. Lưu atomic manifest, marker DONE chỉ đặt sau khi kiểm tra đầy đủ số lượng. Log realtime, flush stdout, mỗi stage có file log, báo tiến độ theo train step và ảnh. Nếu một flow lỗi, ghi FAILED, không ghi 0% giả; không tuyên bố full run thành công khi còn flow thiếu; exit nonzero và hỗ trợ resume. Không cần dừng chờ tôi xác nhận sau teacher.

Output đề xuất dưới `sleepermark_sd21/work/` (đường dẫn có thể override qua env):
- `resolved_protocol.json`, `source_manifest.json`, stage logs, teacher artifacts, data manifests, per-student final checkpoints.
- `results/{teacher,sd14,sana,bksdm,janus}/...` gồm per-image scores, metric JSON và provenance, số train steps, trainables, checkpoint hash.
- `results/summary_long.csv`: 33 dòng (1 teacher + 32 evaluation student); cột teacher, student, mode, rank, prompt_condition (triggered hoặc plain), n_test, BA, native_tpr, nominal_native_fpr, tpr_at_nominal_1pct, empirical_fpr_native, empirical_fpr_1pct, n_null, steps, status. Lưu numeric raw và xuất percent có tên rõ.
- `results/main_table_native_ba.csv`, `results/main_table_native_tpr.csv`, `results/main_table_tpr_1pct.csv`: mỗi file một hàng SleeperMark với student plain; tạo ba file tương ứng có prefix `additional_table_` cho student triggered. Cả hai bộ bảng đều dùng cùng một kết quả teacher triggered, không sinh lại teacher. Đủ cột Teacher → SD1.4 full/r32/r16/r4 → SANA full/r32/r16/r4 → BK-SDM full/r32/r16/r4 → Janus full/r32/r16/r4; không trộn metric trong một hàng, ghi N/A nếu flow chưa xong. Tách output/manifest ảnh và score theo `plain/` và `triggered/` để resume độc lập; checkpoint student dùng chung.
- Không cần chạy FID/CLIP hoặc robustness/attack sweep trong yêu cầu main này; nếu benchmark có utility đã cache thì giữ nguyên để dùng sau.

## 9. Kiểm tra trước khi bàn giao

- Test CPU: split/hash, 16 job grid, trigger chỉ owner-side khi thu thập dữ liệu; prompt file train student không chứa trigger; hai lượt student evaluation dùng cùng checkpoint và matched test IDs/seed, chỉ khác prefix; secret/revision/shape, checksum, binomial thresholds, test fixture BA/TPR/FPR, summary đủ 33 dòng, 16 checkpoint student, teacher chỉ một lượt evaluation triggered, resume không skip partial.
- Nếu có GPU phù hợp và được phép: smoke nhỏ tách thư mục (không ghi đè full), Stage 1/2 vài optimizer steps, save/load teacher và score RGB; mỗi architecture kiểm tra cache, một update, full/LoRA parameter scope, final reload và inference. Nếu môi trường không có GPU, nói rõ chỉ kiểm tra CPU/static trong report; không claim reproduced results.
- Audit SD2.1 epsilon/v target, gradient scopes, no-trigger preservation, base student sạch, không leak key/decoder/latent teacher vào student. Không test bằng giả ảnh/giả score rồi coi là thực nghiệm thật.
- Ghi `IMPLEMENTATION_REPORT.md` ngắn trong repo gồm nguồn/commit, patch, settings thực tế, kiểm tra đã chạy, giới hạn còn lại. Không để TODO ở các stage main.
- **Phản hồi cuối cùng cho tôi chỉ một dòng:** `bash sleepermark_sd21/run.sh`. Mọi thông tin khác để trong report/log; tôi không muốn tự ghép các lệnh riêng cho 16 student.
