## Checkpoint của lần chạy dùng trong báo cáo

Cấu hình theo bài báo PCRE: query decoder 2 tầng, `tau_low = 0.4`, `lambda2 = 1.0`, seed 0, 20 000 iterations. Đánh giá trên 1449 ảnh PASCAL VOC 2012 val (3 tỉ lệ, lật ngang, DenseCRF).

| File | Cấu hình | mIoU trước CRF (%) | mIoU sau CRF (%) |
|---|---|---|---|
| `voc_paper_baseline_iter_20000.pth` | Baseline PCRE | 73.69 | 74.16 |
| `voc_paper_pp3_full_iter_20000.pth` | PP3: Shrinkage + Barrier | 74.42 | 75.13 |
| `voc_paper_pp3_shrink_only_iter_20000.pth` | PP3 chỉ Shrinkage | 74.57 | 75.25 |
| `voc_paper_pp3_barrier_only_iter_20000.pth` | PP3 chỉ Barrier | 73.33 | 73.82 |
| `voc_paper_sam_labels.tar.gz` | Nhãn SAM cho 10 582 ảnh train_aug, dùng để huấn luyện PP3 | | |
| `voc_paper_baseline_crf_masks.tar.gz` | Mặt nạ baseline + DenseCRF cho 1449 ảnh val, đầu vào của PP1 và PP2 | | |

PP1 (75.98%) và PP2 (76.03%) chạy trên mặt nạ baseline, không có checkpoint riêng: xem `experiments/paper_config_20261215/run_sweep.py`.

Checkpoint ở release v1.0 và v1.1 thuộc lần chạy cũ với cấu hình khác, không cho ra các số trên.

Tải và kiểm tra: `./ALL.sh --download-checkpoints`, hoặc tải tay rồi chạy `sha256sum -c SHA256SUMS`.
