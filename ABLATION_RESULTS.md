# Tổng hợp Kết quả Thực nghiệm & Ablation — WSSS-PCRE

> **Đây là số của lần chạy cũ (release v1.0 và v1.1)**, dùng query decoder và siêu tham số khác với báo cáo. Số trong báo cáo nằm ở [`README.md`](README.md) mục 2 và `experiments/paper_config_20261215/reported_results/`.

Tài liệu này tổng hợp các thực nghiệm chính thức trong kho lưu trữ `~/WSSS-PCRE` trên tập **PASCAL VOC 2012 Val** (1.449 ảnh, 21 lớp), gồm **Baseline PCRE** và **3 phương pháp đề xuất (PP1, PP2, PP3)**.

---

## 1. Bảng tổng hợp kết quả trên PASCAL VOC 2012 Val (1.449 ảnh)

| Phương pháp | Giai đoạn can thiệp | Chi phí SAM lúc Test | Raw mIoU (%) | Final mIoU (%) | $\Delta$ vs Baseline CRF (pp) | Nguồn kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline PCRE (CVPR 2025)** | Train + DenseCRF | Không | `73.79` | `74.22` *(CRF)* | `0.00` *(Chuẩn)* | `experiments/inference_voc_val_20261119/full_baseline_rerun/summary.json` |
| **PP1: SCSR** | Test-time | Có | — | `75.66` | `+1.43` | `experiments/sam_cam_refinement_20261120/status.json` |
| **PP2: NPSQ (bản cũ v1.1, $\delta=0.2$)** | Test-time | Có | — | `75.31` | `+1.09` | `experiments/sam_advanced_prompting_20261121/evaluation_uniform/metrics.json` |
| **PP3: VOC SAM-PCRE** | Training-time | **Không (0s)** | **`75.11`** *(online: 74.28)* | **`75.67`** *(CRF)* | **`+1.45`** | `experiments/voc_sam_pcre/val_model_iter_20000_segs/results.log` |

---

## 2. Ablation PP2: Quét tham số $\delta$ cho NPSQ bản cũ v1.1 (`evaluation_uniform`)

> Bản cũ này lọc mặt nạ bằng hai ngưỡng cứng và đặt thêm điểm âm ở vành đai nền. NPSQ trong báo cáo chỉ đặt điểm âm ở lớp kề và chấm điểm mềm, xem `experiments/paper_config_20261215/run_sweep.py`.

Kịch bản `rerun_method2_delta_search.sh` chạy **NPSQ bản cũ v1.1** (một bộ tham số cho mọi lớp) trực tiếp trên mặt nạ **Baseline PCRE CRF (`74.224%`)** và quét tham số phạt rò rỉ $\delta$ trong hàm chấm điểm $\text{quality} = \text{IoU} - \delta \cdot \text{leakage}$:

| $\delta$ | Khởi tạo (`is_init`) | mIoU (%) | $\Delta$ vs Baseline CRF (pp) | Thành phần được tinh chỉnh |
| :---: | :---: | :---: | :---: | :---: |
| `0.00` | `False` | `75.3061` | `+1.0819` | `1,955 / 3,156` |
| `0.10` | `False` | `75.3107` | `+1.0864` | `1,955 / 3,156` |
| **`0.20`** | **`True` (Tốt nhất)** | **`75.3143`** | **`+1.0901`** | **`1,955 / 3,156`** |
| `0.30` | `False` | `75.3066` | `+1.0823` | `1,955 / 3,156` |
| `0.40` | `False` | `75.3013` | `+1.0770` | `1,955 / 3,156` |
| `0.50` | `False` | `75.2909` | `+1.0667` | `1,955 / 3,156` |

- **NPSQ bản cũ v1.1** đạt đỉnh tại $\delta = 0.20$ (`+1.09 pp`), cải thiện rõ các lớp khối rắn/lớn (`bus: 92.47%` `+3.80 pp`, `train: 63.57%` `+3.23 pp`, `car: 85.09%` `+2.72 pp`, `pottedplant: 69.56%` `+2.37 pp`).
- Do dùng chung Box Prompt 8px cho mọi lớp, lớp rỗng/thanh mảnh như `diningtable` (`45.36%` vs `48.98%`) và `bicycle` (`44.79%` vs `45.29%`) giảm nhẹ.
