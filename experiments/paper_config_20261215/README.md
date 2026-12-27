# Lần chạy theo cấu hình bài báo PCRE (15–16/12/2026)

Đây là lần chạy tạo ra mọi con số trong báo cáo.

| File | Việc |
|---|---|
| `run_queue.sh` | Chạy toàn bộ: baseline, quét PP1/PP2, tạo nhãn SAM, ba cấu hình PP3, đánh giá |
| `eval_run.py` | Đánh giá một checkpoint: 3 tỉ lệ, lật ngang, DenseCRF |
| `run_sweep.py` | PP1 (SCSR, 42 cấu hình) và PP2 (NPSQ, 6859 cấu hình), chạy SAM một lần rồi chấm mọi cấu hình |
| `make_plans.py`, `plan_templates/` | Cấu hình tạo nhãn teacher và nhãn SAM |
| `SHA256SUMS`, `RELEASE_NOTES.md` | Checksum và nội dung của release `v1.2-checkpoints` |
| `reported_results/` | Kết quả đã báo cáo: số theo lớp và theo ảnh, lưới quét, log huấn luyện |

Các file trong `reported_results/` giữ nguyên như lúc chạy, nên bên trong còn đường dẫn của máy chủ. So với lúc chạy, `run_queue.sh`, `run_sweep.py` và `make_plans.py` chỉ khác ở chỗ đường dẫn không còn gắn cứng (và tên PP2 trong chú thích của `run_sweep.py` đổi thành NPSQ).

Biến môi trường, đều không bắt buộc: `PYTHON`, `SAM_CKPT` (mặc định `pretrained/checkpoints/sam_vit_b_01ec64.pth`), `SAM_DIR` (chỉ khi `segment_anything` chưa được cài bằng pip).
