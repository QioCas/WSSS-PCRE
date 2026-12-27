# WSSS-PCRE: Phân đoạn Ngữ nghĩa Giám sát Yếu (Baseline PCRE + SAM)

Dự án kế thừa mã nguồn chính thức của bài báo CVPR 2025: **"Weakly Supervised Semantic Segmentation via Progressive Confidence Region Expansion" (PCRE)** và mở rộng theo 3 phương pháp kết hợp **Segment Anything Model (SAM)** ở cả bước kiểm thử (*Test-time*) và huấn luyện (*Training-time*) trên bộ dữ liệu **PASCAL VOC 2012 + SBD**.

---

## 1. Cấu trúc Repository

```text
WSSS-PCRE/
├── dataset/                  # Dữ liệu PASCAL VOC 2012 (JPEGImages, SegmentationClassAug...)
├── datasets/                 # Code đọc dữ liệu; voc/train_aug.txt, voc/val.txt (cls_labels_onehot.npy do ALL.sh sinh)
├── engine/                   # Module mạng nơ-ron, optimizer và validation engine
├── experiments/
│   ├── paper_config_20261215/                           # ★ Lần chạy dùng trong báo cáo: script, cấu hình, kết quả
│   ├── pcre_sat_20261117_200400_39e382/baseline/        # Lần chạy cũ (v1.1): Baseline PCRE (20k iters)
│   ├── inference_voc_val_20261119/full_baseline_rerun/  # 1.449 mặt nạ Baseline CRF (74.22%)
│   ├── sam_cam_refinement_20261120/                     # PP1: SCSR (75.66% mIoU)
│   ├── sam_advanced_prompting_20261121/                 # PP2: NPSQ, bản cũ v1.1 (75.31% mIoU)
│   └── voc_sam_pcre/                                    # PP3: VOC SAM-PCRE (75.11% Raw / 75.67% CRF)
├── figures/                  # Biểu đồ & ảnh đối chiếu trực quan
├── model/                    # Kiến trúc ViT-B, PAR, CRME, CPE, Loss
├── pretrained/
│   ├── checkpoints/          # SAM ViT-B checkpoint & sam_voc_train_aug_cache.tar.gz
│   └── sam_voc_train_aug_cache/ # Cache mặt nạ SAM offline (10.582 ảnh train_aug cho PP3)
├── scripts/
│   ├── prepare_voc.py        # Sinh metadata VOC
│   ├── train_voc.py          # Huấn luyện Baseline PCRE
│   ├── train_voc_sam_pcre.py # Huấn luyện baseline và PP3: VOC SAM-PCRE
│   ├── cache_decoder_teacher.py        # Nhãn teacher + DenseCRF cho train_aug
│   ├── cache_representation_targets.py # Nhãn tin cậy 6 view và nhãn SAM tinh chỉnh
│   ├── upload_to_release.py            # Tạo GitHub Release và tải checkpoint lên
│   └── run_voc_sam_pcre_queue.py
├── tools/
│   ├── infer_seg_voc.py      # Suy luận đa tỉ lệ + DenseCRF trên VOC Val
│   ├── infer_cam.py          # Xuất & đánh giá CAM
│   ├── infer_voc_run.py
│   └── infer_voc_checkpoint_pair.py
├── utils/                    # Tiện ích xử lý ảnh, CAM, DenseCRF, đánh giá mIoU
├── ALL.sh                    # Kịch bản cài đặt môi trường, tải pretrained & dữ liệu
├── TRAIN.sh                  # Kiểm tra trạng thái và chạy huấn luyện
├── train.sh                  # Chạy Baseline PCRE (20.000 iters)
├── train_voc_sam_pcre.sh     # Chạy PP3: VOC SAM-PCRE (20.000 iters)
├── rerun_method2_delta_search.sh # Chạy PP2: NPSQ, bản cũ v1.1 + Delta Search
├── README.md
└── ABLATION_RESULTS.md       # Bảng tổng hợp số liệu và ablation
```

---

## 2. Kết quả trên PASCAL VOC 2012 val (1449 ảnh)

Các số dưới đây là số trong báo cáo. Mọi cấu hình dùng cùng script, query decoder 2 tầng, `tau_low = 0.4`, `lambda2 = 1.0` như bài báo PCRE, seed 0, 20 000 iterations.

| Phương pháp | Can thiệp lúc | mIoU trước CRF (%) | mIoU cuối (%) | So với baseline |
| :--- | :---: | :---: | :---: | :---: |
| Baseline PCRE + DenseCRF | – | 73.69 | 74.16 | 0.00 |
| PP1: SCSR | suy luận | – | 75.98 | +1.81 |
| **PP2: NPSQ** | suy luận | – | **76.03** | **+1.87** |
| PP3: SAM-PCRE (hướng A) | huấn luyện | 74.57 | 75.25 | +1.09 |

NPSQ là viết tắt của *Negative Prompting and Soft-Quality Scoring*: đặt điểm âm ở lớp kề rồi chấm điểm mềm cả ba mặt nạ SAM trong ROI. Tên cũ của phương pháp này là SAM Advanced Prompting (Soft-Quality MMD). Code của bản trong báo cáo: [`run_sweep.py`](experiments/paper_config_20261215/run_sweep.py).

PP3 thử hai hướng đưa SAM vào huấn luyện: **A** (Shrinkage, gán nhãn cho pixel bất định) và **B** (Barrier, chỉnh nhãn giám sát CRME). Chỉ hướng A có tác dụng, nên A là cấu hình PP3 cuối cùng:

| Trường hợp | Checkpoint | mIoU trước CRF (%) | mIoU cuối (%) | So với baseline | Số lớp tăng |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A** (Shrinkage) | `pp3_shrink_only` | **74.57** | **75.25** | **+1.09** | **16/21** |
| B (Barrier) | `pp3_barrier_only` | 73.33 | 73.82 | −0.34 | 7/21 |
| A+B | `pp3_full` | 74.42 | 75.13 | +0.97 | 12/21 |

- Bài báo PCRE báo cáo 75.5%. Baseline tái lập thấp hơn 1.34 điểm, chưa rõ nguyên nhân.
- Cả ba phương pháp chọn cấu hình trên chính tập val nên số có thể lạc quan hơn so với trên dữ liệu mới.
- Mỗi cấu hình mới chạy một seed.

Số đầy đủ theo lớp, lưới quét và log: [`experiments/paper_config_20261215/reported_results/`](experiments/paper_config_20261215/reported_results). Kết quả của lần chạy cũ (release v1.0, v1.1, cấu hình khác) ở [`ABLATION_RESULTS.md`](ABLATION_RESULTS.md).

---

## 3. Hướng dẫn Tái lập & Thực thi

### 3.1. Cài đặt môi trường & dữ liệu (`ALL.sh`)
```bash
conda create -n wsss python=3.12 -y
conda activate wsss
./ALL.sh
```

### 3.2. Tải checkpoint và đánh giá lại

```bash
./ALL.sh --download-checkpoints      # tải release v1.2-checkpoints, có kiểm tra SHA-256

D=experiments/paper_config_20261215
# Baseline hoặc PP3: đa tỉ lệ + lật ngang + DenseCRF -> $D/eval/<tên>/
python $D/eval_run.py baseline pretrained/checkpoints/voc_paper_baseline_iter_20000.pth \
       $D/reported_results/train_logs/baseline.train.log 2
# PP1, PP2 và quét lưới trên mặt nạ baseline vừa tạo
python $D/run_sweep.py --base_masks $D/eval/baseline/out/baseline/crf/masks --out_dir $D/sweep --save_best_masks
```

Đổi `baseline` thành `pp3_shrink_only` (PP3, hướng A), `pp3_barrier_only` (B) hoặc `pp3_full` (A+B), cả tên checkpoint và log, cho các cấu hình còn lại.

### 3.3. Chạy lại toàn bộ từ đầu

```bash
bash experiments/paper_config_20261215/run_queue.sh
```

Script huấn luyện baseline, tạo nhãn SAM từ baseline đó, huấn luyện ba cấu hình PP3 và đánh giá tất cả. Mỗi lượt huấn luyện mất khoảng 5 giờ 30 phút trên một RTX 5090 và cần 17 GB bộ nhớ GPU. Bước nào đã có kết quả thì được bỏ qua, nên có thể chạy lại lệnh này khi bị ngắt.

### 3.4. Các lệnh của lần chạy cũ (v1.1)
```bash
# Kiểm tra trạng thái tiến trình
./TRAIN.sh --status

# Baseline PCRE (20.000 iters)
bash train.sh

# PP1: SCSR
python experiments/sam_cam_refinement_20261120/run_sam_refinement.py

# PP2: NPSQ, bản cũ v1.1 (lọc cứng, thêm điểm âm ở vành đai nền) + Delta Search
bash rerun_method2_delta_search.sh

# PP3: VOC SAM-PCRE (20.000 iters, dùng cache SAM tại pretrained/sam_voc_train_aug_cache/labels)
bash train_voc_sam_pcre.sh
```
