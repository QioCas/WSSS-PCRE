# WSSS-PCRE: Phân đoạn Ngữ nghĩa Giám sát Yếu (Baseline PCRE + SAM)

Dự án kế thừa mã nguồn chính thức của bài báo CVPR 2025: **"Weakly Supervised Semantic Segmentation via Progressive Confidence Region Expansion" (PCRE)** và mở rộng theo 3 phương pháp kết hợp **Segment Anything Model (SAM)** ở cả bước kiểm thử (*Test-time*) và huấn luyện (*Training-time*) trên bộ dữ liệu **PASCAL VOC 2012 + SBD**.

---

## 1. Cấu trúc Repository

```text
WSSS-PCRE/
├── dataset/                  # Dữ liệu PASCAL VOC 2012 (JPEGImages, SegmentationClassAug...)
├── datasets/                 # Metadata train_aug.txt, val.txt, cls_labels_onehot.npy
├── engine/                   # Module mạng nơ-ron, optimizer và validation engine
├── experiments/
│   ├── pcre_sat_20261117_200400_39e382/baseline/        # Checkpoint Baseline PCRE (20k iters)
│   ├── inference_voc_val_20261119/full_baseline_rerun/  # 1.449 mặt nạ Baseline CRF (74.22%)
│   ├── sam_cam_refinement_20261120/                     # PP1: SCSR (75.66% mIoU)
│   ├── sam_advanced_prompting_20261121/                 # PP2: Unified NP + MMD (75.31% mIoU)
│   └── voc_sam_pcre/                                    # PP3: VOC SAM-PCRE (75.11% Raw / 75.67% CRF)
├── figures/                  # Biểu đồ & ảnh đối chiếu trực quan
├── model/                    # Kiến trúc ViT-B, PAR, CRME, CPE, Loss
├── pretrained/
│   ├── checkpoints/          # SAM ViT-B checkpoint & sam_voc_train_aug_cache.tar.gz
│   └── sam_voc_train_aug_cache/ # Cache mặt nạ SAM offline (10.582 ảnh train_aug cho PP3)
├── scripts/
│   ├── prepare_voc.py        # Sinh metadata VOC
│   ├── train_voc.py          # Huấn luyện Baseline PCRE
│   ├── train_voc_sam_pcre.py # Huấn luyện PP3: VOC SAM-PCRE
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
├── rerun_method2_delta_search.sh # Chạy PP2: Unified NP + MMD + Delta Search
├── README.md
└── ABLATION_RESULTS.md       # Bảng tổng hợp số liệu và ablation
```

---

## 2. Tổng hợp kết quả thực nghiệm (PASCAL VOC 2012 Val — 1.449 ảnh)

*(Xem chi tiết per-class và quét tham số $\delta$ tại [`ABLATION_RESULTS.md`](ABLATION_RESULTS.md).)*

| Phương pháp | Giai đoạn can thiệp | Cơ chế chính | Raw mIoU (%) | Final mIoU (%) | $\Delta$ vs Baseline CRF |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Baseline PCRE (CVPR 2025)** | Train + DenseCRF | ViT-B/16 + CPE + CRME + DenseCRF (20k iters, seed 0) | `73.79` | `74.22` *(CRF)* | `0.00` *(Chuẩn)* |
| **PP1: SCSR** | Test-time | Peak Point (EDT) + Box 8px + Lọc đồng thuận (`Score>0.85, IoU>0.65`) | — | **`75.66`** | **`+1.43 pp`** |
| **PP2: SAM Adv. Prompting (Unified NP + MMD)** | Test-time | Medial Axis + Negative Points (biên 8px, lớp kề 12px) + Box 8px + MMD ($\delta=0.2$) | — | **`75.31`** | **`+1.09 pp`** |
| **PP3: VOC SAM-PCRE** | Train-time | SAM Boundary Shrinkage + SAM CRME Boundary Barrier (không cần SAM lúc test) | **`75.11`** *(online: 74.28)* | **`75.67`** *(CRF)* | **`+1.45 pp`** |

---

## 3. Hướng dẫn Tái lập & Thực thi

### 3.1. Cài đặt môi trường & dữ liệu (`ALL.sh`)
```bash
conda create -n wsss python=3.12 -y
conda activate wsss
./ALL.sh
```

### 3.2. Kiểm tra trạng thái & chạy lại từng phương pháp
```bash
# Kiểm tra trạng thái tiến trình
./TRAIN.sh --status

# Baseline PCRE (20.000 iters)
bash train.sh

# PP1: SCSR
python experiments/sam_cam_refinement_20261120/run_sam_refinement.py

# PP2: SAM Adv. Prompting (Unified NP + MMD + Delta Search)
bash rerun_method2_delta_search.sh

# PP3: VOC SAM-PCRE (20.000 iters, dùng cache SAM tại pretrained/sam_voc_train_aug_cache/labels)
bash train_voc_sam_pcre.sh
```
