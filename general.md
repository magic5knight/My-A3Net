# A3Net Project Analysis

Phân tích này dựa trên source code hiện có trong workspace. Không chạy training/test, không cài package, và không thay đổi source code.

## 1. Executive Summary

Đây là project PyTorch sinh báo cáo X-quang cho IU X-Ray và MIMIC-CXR. Entry point `main.py` tạo tokenizer và DataLoader, dựng `BaseModel`, optimizer, scheduler, rồi gọi `Trainer.train()`.

Model dùng ResNet101 để trích xuất đặc trưng ảnh, keyword-conditioned cross-attention và cross-modal memory, sau đó dùng Transformer encoder-decoder để sinh báo cáo. Training tối ưu negative log-likelihood có mask trên token. Evaluation dùng BLEU-1..4, METEOR và ROUGE-L.

Các điểm cần chú ý trong source:

- Output ở chế độ sample không thống nhất giữa nhánh IU X-Ray và MIMIC-CXR, và không thống nhất với cách `Trainer`/`Tester` sử dụng output.
- `main.py`, `test.py` và constructor của `BaseModel` gọi CUDA trực tiếp, nên fallback CPU trong trainer/tester không đủ để đảm bảo chạy CPU-only.
- Trainer đánh giá test set mỗi epoch và ghi nhận điểm test tốt nhất.
- Một số optimizer arguments được khai báo nhưng không dùng khi tạo optimizer.

## 2. Project Structure

```text
A3Net-main/
├── main.py                         # Entry point training
├── test.py                         # Entry point checkpoint evaluation
├── models/
│   └── a3net.py                    # BaseModel, cross-attention, dataset branches
├── modules/
│   ├── datasets.py                 # IU X-Ray và MIMIC-CXR datasets
│   ├── dataloaders.py              # Image transforms, collate, DataLoader
│   ├── tokenizers.py               # Cleaning, vocabulary, encode/decode
│   ├── visual_extractor.py         # ResNet feature extractor
│   ├── base_cmn.py                 # Transformer, memory attention, BaseCMN
│   ├── att_model_cmn.py            # Feature preparation và sampling
│   ├── caption_model.py            # Beam search và token selection
│   ├── trainer_cmn.py              # Training, validation/test, checkpoints
│   ├── tester.py                   # Checkpoint evaluation và attention plots
│   ├── loss.py                     # Masked language-model loss
│   ├── metrics.py                  # BLEU, METEOR, ROUGE-L
│   ├── optimizers.py               # Optimizer và scheduler
│   └── utils.py                    # Tensor helpers và heatmap
├── pycocoevalcap/                  # Metric implementations và Java resources
├── data/a3net.md                   # Pretrained model download information
├── run_iu_xray.sh                  # IU X-Ray training arguments
├── run_mimic_cxr.sh                # MIMIC-CXR training arguments
├── test_iu_xray.sh                 # IU X-Ray test arguments
├── test_mimic_cxr.sh               # MIMIC-CXR test arguments
├── README.md
└── AGENTS.md
```

Annotation JSON, ảnh và checkpoint không được thấy trong danh sách source được khảo sát; đường dẫn dữ liệu được cấu hình trong arguments/scripts.

## 3. Code Architecture

| File | Class/Function | Trách nhiệm | Input | Output | Được gọi bởi |
|---|---|---|---|---|---|
| `main.py` | `main()` | Khởi tạo và bắt đầu training | CLI arguments | Training run | `python main.py` |
| `modules/tokenizers.py` | `Tokenizer` | Làm sạch báo cáo, vocabulary, encode/decode | Báo cáo | IDs hoặc văn bản | `main.py`, Dataset, Trainer |
| `modules/datasets.py` | `BaseDataset`, dataset con | Đọc annotation, ảnh, report IDs | Split/index | Sample tuple | `R2DataLoader` |
| `modules/dataloaders.py` | `R2DataLoader`, `collate_fn` | Transform ảnh, pad/stack batch | Samples | IDs, ảnh, targets, masks | `main.py`, `test.py` |
| `models/a3net.py` | `BaseModel`, `CrossAttention` | Kết hợp image/keyword features và gọi decoder | Ảnh, targets tùy mode | Log probabilities hoặc sequence | Entry points |
| `modules/visual_extractor.py` | `VisualExtractor` | ResNet image feature extraction | RGB tensor | Patch và pooled features | `BaseModel` |
| `modules/base_cmn.py` | `BaseCMN`, Transformer/attention | Encoder, memory querying, decoder | Features và IDs | Token log probabilities | `BaseModel` |
| `modules/att_model_cmn.py` | `AttModel` | Chuẩn bị features, sampling, beam search | Features | Generated sequences | `BaseCMN` |
| `modules/caption_model.py` | `CaptionModel` | Sampling/beam-search control | Log probabilities | Token sequence | `AttModel` |
| `modules/loss.py` | `compute_loss` | Masked token NLL | Predictions, IDs, masks | Scalar loss | `Trainer` |
| `modules/trainer_cmn.py` | `Trainer`, `BaseTrainer` | Training, evaluation, checkpointing | Model/loaders | Metrics/checkpoints | `main.py` |
| `modules/tester.py` | `Tester` | Checkpoint evaluation, CSV/attention output | Checkpoint/test loader | Scores, files | `test.py` |
| `modules/metrics.py` | `compute_scores` | Caption metrics | References/predictions | Metric dictionary | Trainer/Tester |
| `modules/optimizers.py` | `build_optimizer`, `build_lr_scheduler` | Adam và LR scheduler | Args/model | Optimizer/scheduler | `main.py` |

## 4. Module Dependency Map

```text
main.py
├── models/a3net.py
│   ├── modules/visual_extractor.py
│   └── modules/base_cmn.py
│       ├── modules/att_model_cmn.py
│       │   ├── modules/caption_model.py
│       │   └── modules/utils.py
│       └── Transformer, attention, memory
├── modules/tokenizers.py
├── modules/dataloaders.py
│   └── modules/datasets.py
├── modules/loss.py
├── modules/metrics.py
│   └── pycocoevalcap/bleu, meteor, rouge
├── modules/optimizers.py
└── modules/trainer_cmn.py

test.py
├── models/a3net.py
├── modules/tokenizers.py
├── modules/dataloaders.py
├── modules/metrics.py
└── modules/tester.py
    └── modules/utils.py             # Dùng trong Tester.plot()
```

## 5. Architecture Diagram

```text
IU X-Ray: hai ảnh [B,2,3,224,224]
  ảnh 0 → ResNet101 → [B,49,2048] → projection → [B,49,512]
                                      ↑ keyword-query cross-attention
                                      ↓ [B,K,512] → projection → [B,K,2048]
  ảnh 1 → ResNet101 → [B,49,2048]
  nối tokens → [B,K+49,2048]
  → feature projection + cross-modal memory
  → Transformer encoder → Transformer decoder
  → vocabulary logits / generated report

MIMIC-CXR: một ảnh [B,3,224,224]
  → ResNet101 → [B,49,2048]
       ├─ patch features gốc
       └─ projection → keyword cross-attention → [B,K,2048]
  nối tokens → [B,49+K,2048]
  → feature projection + cross-modal memory
  → Transformer encoder → Transformer decoder
  → vocabulary logits / generated report
```

`K` là số keyword trong danh sách tương ứng. Không có decoder RNN. `fc_feats` được tạo/ghép nhưng `BaseCMN._prepare_feature()` chỉ dùng `fc_feats[..., :1]`; decoder dựa trên attention features.

## 6. Data Flow

| Bước | File/function | Input → operation → output |
|---|---|---|
| Annotation | `BaseDataset.__init__` | Đọc JSON, lấy split, tokenize report, tạo IDs và mask |
| Text cleaning | `Tokenizer.clean_report_*` | Chuẩn hóa chữ thường/dấu câu, tách câu và token |
| Vocabulary | `Tokenizer.create_vocabulary` | Đếm token ở train, áp dụng threshold, thêm `<unk>` |
| Text encoding | `Tokenizer.__call__` | Token IDs, thêm 0 đầu/cuối; Dataset cắt theo `max_seq_length` |
| Ảnh | `datasets.py::__getitem__` | Mở RGB image, áp transform |
| Train transform | `dataloaders.py` | Resize 256, random crop 224, horizontal flip, tensor hóa, ImageNet normalization |
| Val/test transform | `dataloaders.py` | Resize 224×224, tensor hóa, ImageNet normalization |
| Dataset output | Hai dataset con | IU stack hai ảnh; MIMIC dùng một ảnh; trả ID, ảnh, IDs, mask, length |
| Batch | `collate_fn` | Stack ảnh; pad IDs/mask bằng 0 đến chiều dài lớn nhất trong batch |
| Visual features | `VisualExtractor.forward` | ResNet feature map → patch `[B,49,2048]`, average pooled `[B,2048]` với ảnh 224×224 |
| Keyword features | `BaseModel.forward_*` | Tokenize danh sách từ, chiếu keyword IDs, dùng chúng làm query cross-attention |
| Encoder prep | `BaseCMN._prepare_feature_forward` | Chiếu image features 2048→512, memory query/response, cộng residual, tạo mask |
| Train forward | `BaseCMN._forward` | Bỏ token cuối làm decoder input; causal mask; output log-softmax |
| Loss | `compute_loss` | So prediction với `reports_ids[:,1:]`; áp report mask |
| Generation | `AttModel._sample` | Mặc định beam search; dừng EOS hoặc max length |
| Evaluation | `compute_scores` | Decode report và tính BLEU, METEOR, ROUGE-L |

Collate tạo report mask nhưng không có image mask từ Dataset. Encoder mask được tạo toàn số 1. Decoder dùng causal mask. Train augmentation chỉ gồm random crop và horizontal flip.

`Tokenizer.__call__` có hai lệnh `print`, nên encode report/keyword tạo stdout output.

## 7. Tensor Shape Flow

Ký hiệu: `B` batch size; `K` số keyword; `N` số image tokens; `L` report length trong batch; `D=512`; `H=8` heads; `V` vocabulary dimension gồm padding index.

```text
IU images                       [B,2,3,224,224]
MIMIC images                    [B,3,224,224]
ResNet map                      [B,2048,7,7]
Patch tokens                    [B,49,2048]
Pooled feature                  [B,2048]
Image projection                [B,49,512]
Keyword IDs                     [K,4]       # Với danh sách một từ trong source
Text projection                 [K,512]
Expand batch                    [B,K,512]
CrossAttention output           [B,K,512]
Projection `out`                [B,K,2048]
IU concat                       [B,K+49,2048]
MIMIC concat                    [B,49+K,2048]
Feature projection              [B,N,512]
Memory matrix                   [2048,512]
Expanded memory                 [B,2048,512]
Memory response                 [B,N,512]
Transformer encoder             [B,N,512]
Dataset report IDs/mask         [B,L]
Decoder input                   [B,L-1]
Token embedding                 [B,L-1,512]
Decoder output                  [B,L-1,512]
Log-softmax                     [B,L-1,V]
Loss target/mask                [B,L-1]
Loss gather                     [B,L-1] → scalar
Generated token sequence        [B,max_seq_length]
```

`L` là dynamic, phụ thuộc report dài nhất trong batch sau khi cắt tối đa `max_seq_length`. Input ảnh 224×224 qua ResNet101 có map 7×7. Mỗi attention head có chiều `D/H=64` theo defaults. Memory attention dùng `topk=32`, memory length 2048 theo defaults.

Keyword IDs có chiều 4 theo logic hiện tại: `[0, word_id, punctuation_id, 0]` cho một keyword. `text_proj` là `Linear(4,512)`, tức projection trực tiếp vector ID 4 phần tử.

Tensor ảnh thường float32; IDs long; masks float32; features/log probabilities là floating point. Entry points hiện đặt model trên CUDA. Device chính xác phụ thuộc runtime và cấu hình, nhưng code hiện tại có các `.cuda()` trực tiếp.

Các shape-changing operations được tìm thấy gồm `reshape`, `view`, `permute`, `transpose`, `unsqueeze`, `squeeze`, `expand`, `cat`, `stack`, `gather`, pooling và linear projection. Comment trong source về 98 tokens hoặc 20 keyword features không phải kích thước tổng quát: code nối `K+49` tokens.

## 8. Training Pipeline

- **Splits:** `main.py` dùng `train`, `validate`, `test`. Cách chia split nằm trong annotation JSON nên không xác định được từ code.
- **Loader:** batch mặc định 16; workers 2; chỉ train shuffle. Không truyền `pin_memory`, `drop_last`, hoặc worker init đặc biệt.
- **Model:** ResNet101 pretrained mặc định. Không thấy đóng băng parameter bằng `requires_grad=False`.
- **Loss:** masked negative log-likelihood trên token log probabilities.
- **Optimizer:** mặc định Adam; visual extractor LR `5e-5`; phần còn lại `7e-4`; weight decay `5e-5`; AMSGrad bật. `adam_betas` và `adam_eps` không được truyền vào Adam.
- **Scheduler:** mặc định `StepLR`; `step()` một lần mỗi epoch sau validation/test; mặc định step size 50 và gamma 0.1. Shell scripts đặt giá trị khác.
- **Training loop:** train mode → chuyển batch tới device → forward → loss → zero grad → backward → optimizer step. Cuối epoch chạy generation trên validation và test, tính metric, rồi scheduler step.
- **Checkpoint:** `current_checkpoint.pth` lưu mỗi `save_period`; `model_best.pth` lưu khi metric validation được chọn cải thiện. Resume nạp epoch, model, optimizer, metric best; scheduler state không được lưu.
- **Early stop:** mặc định patience 50 epochs.
- **Device:** trainer có logic fallback CPU nhưng entry points và BaseModel gọi CUDA trước/sau đó, nên fallback này không đảm bảo CPU-only execution.

## 9. Evaluation Pipeline

Trong mỗi epoch, Trainer sinh output cho validation và test bằng sampling/beam search, decode token IDs, rồi tính BLEU-1..4, METEOR và ROUGE-L. Defaults gồm `beam_size=3`, `sample_method='beam_search'`, `block_trigrams=1`.

`test.py` dựng test loader, model và `Tester`; `Tester` tải checkpoint, đánh giá test set, ghi `res.csv` và `gts.csv` trong `save_dir`. `Tester.plot()` có thể sinh attention heatmaps nhưng `test.py` không gọi method này.

Không thấy threshold/top-k hậu xử lý cho xác suất từ vựng. Top-k được dùng trong memory attention. Không thấy CIDER được gọi trong `compute_scores`.

Metric flow:

```text
Generated report + reference report
        ↓
BLEU-1/2/3/4, METEOR, ROUGE-L
        ↓
Metric dictionary → val_* / test_* logs
```

## 10. Consistency Check

- **Code ↔ architecture:** source mô tả CNN + keyword cross-attention + cross-modal memory + Transformer encoder-decoder.
- **Architecture ↔ data flow:** keyword vectors truy vấn feature ảnh 0 ở IU hoặc feature ảnh MIMIC; output được chiếu về 2048 rồi nối với patches.
- **Data flow ↔ shapes:** số tokens là `K+49`, không cố định 98. `K` phụ thuộc danh sách keyword.
- **Training ↔ evaluation:** training tối ưu token-level NLL; evaluation dùng text-generation metrics. Đây là hai objective khác nhau.
- **Config ↔ code:** các arguments như dataset, paths, batch size, sequence length, model dimensions, layers, `topk`, memory dimensions, optimizer/scheduler và sampling options được sử dụng ở các điểm tương ứng. `logit_layers`, `adam_betas`, `adam_eps`, `noamopt_warmup`, `noamopt_factor` được khai báo nhưng không sử dụng trong logic hiện tại.
- `output_logsoftmax` được dùng trong sampling thường nhưng beam path không truyền giá trị này vào `get_logprobs_state`.
- README nói test scripts chạy “train a model”; thực tế `test.py` nạp checkpoint và đánh giá.
- Output sample không khớp giữa hai nhánh dataset và các caller, chi tiết ở Critical Findings.

## 11. Critical Findings

### HIGH — Sample output không thống nhất

```text
Severity: HIGH
File: models/a3net.py; modules/trainer_cmn.py; modules/tester.py
Class/Function: BaseModel.forward_iu_xray, BaseModel.forward_mimic_cxr,
                Trainer._train_epoch, Tester.test
Problem: IU sample trả (sequence, output_probs); MIMIC sample trả tensor đơn.
         Trainer luôn unpack hai giá trị; Tester dùng output như tensor.
Evidence: Hai nhánh `mode == 'sample'` có return khác nhau trong BaseModel;
         Trainer dùng `output, _ = model(...)`; Tester gọi `output.cpu()`.
Impact: Trainer MIMIC có thể lỗi unpack; Tester IU có thể lỗi vì tuple không có `.cpu()`.
Recommended investigation: Xác minh một contract output thống nhất qua train-time
                           validation/test và `test.py` cho cả hai dataset.
```

### HIGH — Test set được đánh giá mỗi epoch

```text
Severity: HIGH
File: modules/trainer_cmn.py
Class/Function: Trainer._train_epoch, BaseTrainer._record_best
Problem: Test set được đánh giá ở mỗi epoch và điểm test tốt nhất được ghi nhận.
Evidence: `_train_epoch` lặp `test_dataloader`; `_record_best` cập nhật test record.
Impact: Theo dõi kết quả test qua nhiều epoch có thể làm test không còn là đánh giá
        cuối độc lập và gây thiên lệch báo cáo.
Recommended investigation: Đối chiếu protocol nghiên cứu về việc sử dụng test metric.
```

### HIGH — CUDA được yêu cầu trực tiếp

```text
Severity: HIGH
File: main.py; test.py; models/a3net.py
Class/Function: main, BaseModel.__init__
Problem: Entry points chuyển model trực tiếp sang CUDA; keyword tensors cũng `.cuda()`.
Evidence: `BaseModel(...).to('cuda')`; `.cuda()` trong constructor.
Impact: CPU-only execution có thể thất bại trước khi trainer/tester fallback hoạt động.
Recommended investigation: Kiểm tra execution trên CPU-only và cấu hình n_gpu.
```

### MEDIUM — Optimizer arguments không được áp dụng

```text
Severity: MEDIUM
File: main.py; modules/optimizers.py
Class/Function: parse_agrs, build_optimizer
Problem: `adam_betas` và `adam_eps` được khai báo nhưng không truyền vào Adam.
Evidence: build_optimizer chỉ truyền parameter groups, weight_decay, amsgrad.
Impact: CLI values cho hai tham số này không làm thay đổi optimizer.
Recommended investigation: So sánh cấu hình thí nghiệm dự kiến với optimizer runtime.
```

### MEDIUM — Scheduler state không được lưu/resume

```text
Severity: MEDIUM
File: modules/trainer_cmn.py
Class/Function: _save_checkpoint, _resume_checkpoint
Problem: Checkpoint lưu optimizer nhưng không lưu scheduler state.
Evidence: Scheduler không có trong state dict checkpoint; resume không restore scheduler.
Impact: Resume có thể tiếp tục với learning-rate schedule khác.
Recommended investigation: Xác định yêu cầu tái lập scheduler khi resume.
```

### LOW — Tokenizer in dữ liệu khi encode

```text
Severity: LOW
File: modules/tokenizers.py
Class/Function: Tokenizer.__call__
Problem: Hai lệnh print in cleaned report và token list mỗi lần gọi.
Evidence: `print(samples)` và `print(text)` trong `__call__`.
Impact: Stdout/log có thể bị nhiễu.
Recommended investigation: Kiểm tra cách thu thập log trong các run.
```

## 12. Technical Debt

- `main.py` và `test.py` lặp lại phần lớn argument definitions.
- Comment về shapes cũ không khớp số keyword hoặc số image tokens thực tế.
- `Tester.plot()` giả định batch size 1 và beam size 1; defaults trong scripts dùng batch size 16 và beam size 3. Method này không được gọi trong `test.py`.
- `generate_heatmap` giả định attention length tạo thành lưới vuông, phù hợp với 49 image patches nhưng không trực tiếp phù hợp keyword tokens.
- `BaseModel` gán `forward` instance theo dataset và hai nhánh khác nhau về sample return contract.
- Keyword features là tensor attributes tạo trực tiếp trên CUDA, không phải registered buffers.

## 13. Questions / Unknowns

- **Unknown:** Nội dung thực tế, kích thước và tính hợp lệ của annotation JSON/ảnh.
- **Unknown:** Phiên bản PyTorch/torchvision; hành vi pretrained weights phụ thuộc phiên bản.
- **Unknown:** Checkpoint nào tương thích với arguments hiện tại.
- **Unknown:** Phương pháp chia split và khả năng trùng bệnh nhân/ảnh giữa các split.
- **Cannot determine from current code:** Split strategy; cần kiểm tra annotation JSON.
- **Cannot determine from current code:** Phân bố/kích thước ảnh gốc trước transform.
- **Cannot determine from current code:** METEOR runtime hoạt động ra sao; chưa chạy metric.
- Không chạy bất kỳ test nào trong quá trình phân tích.

## 14. Complete Project Map

```text
                          PROJECT
                             │
             ┌───────────────┴────────────────┐
             ↓                                ↓
            DATA                             MODEL
             │                                │
   JSON annotations + images          ResNet101 backbone
             │                                │
   Tokenizer + image transforms        Patch features
             │                                │
          Dataset                    Keyword cross-attention
             │                                │
         DataLoader                    Cross-modal memory
             └───────────────┬────────────────┘
                             ↓
                   Transformer encoder-decoder
                             ↓
                 Token log-probabilities (train)
                   /                       \
                  ↓                         ↓
        Masked token NLL            Beam/sample generation
                  ↓                         ↓
        Backprop + optimizer       BLEU / METEOR / ROUGE-L
                  ↓                         ↓
         Scheduler/checkpoint       Validation/test results
```

Data đi từ annotation/ảnh qua tokenizer, transform, Dataset và DataLoader. Model mã hóa ảnh và keyword-conditioned features, sau đó Transformer sinh token. Training dùng masked NLL, backpropagation, optimizer và scheduler. Checkpoint được chọn theo validation metric; evaluation sinh văn bản và tính caption metrics.

## 15. Recommended Next Step

Trước khi cải tiến, xác minh contract output của sampling qua cả hai dataset ở `Trainer` và `Tester`, cùng với hành vi chọn thiết bị CUDA/CPU. Sau đó đối chiếu annotation và checkpoint thực tế với cấu hình scripts để xác nhận split, đường dẫn và shapes runtime.

---

**PROJECT ANALYSIS COMPLETE — NO FILES MODIFIED.**
