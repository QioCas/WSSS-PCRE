#!/usr/bin/env python3
"""
Tự động tạo GitHub Release và tải lên các file Checkpoints hoàn thành lên repository.
Hỗ trợ upload từng file hoặc toàn bộ các checkpoint của các phương pháp hoàn tất.
"""

import os
import sys
import argparse
import getpass
from pathlib import Path
import requests
from tqdm import tqdm

DEFAULT_REPO = "QioCas/WSSS-PCRE"
DEFAULT_TAG = "v1.0-checkpoints"
DEFAULT_TITLE = "Pretrained Weights & Completed Experiment Checkpoints"
DEFAULT_DESCRIPTION = """### WSSS-PCRE Checkpoints & Offline SAM Caches
Trọng số tiền huấn luyện và các checkpoint kết quả hoàn chỉnh của các phương pháp nghiên cứu:
- **SAM VOC Train Aug Cache**: 10.582 offline SAM masks cho Pascal VOC.
- **COCO 2014 Baseline 80k**: Checkpoint chính thức 80.000 iters trên MS COCO 2014.
- **VOC SAM-PCRE 20k**: Checkpoint huấn luyện End-to-End với SAM supervision (Raw Seg: 74.28%, CAM1: 76.99%).
- **Pascal VOC 2012 Baseline 20k**: Checkpoint baseline ToCo/PCRE (CRF: 74.22%).
- **PEFT-CSL Final**: Phương pháp PEFT LoRA + Confidence-Stratified Learning (CRF: 74.36%).
- **CSL SoftMask Final**: Phương pháp phân tầng độ tin cậy SoftMask (CRF: 74.32%).
- **FBSD Final**: Phương pháp Frequency Boundary & Semantic Decoupling (CRF: 74.26%).
"""

COMPLETED_CHECKPOINTS = {
    "sam_voc_train_aug_cache.tar.gz": {
        "path": "pretrained/checkpoints/sam_voc_train_aug_cache.tar.gz",
        "desc": "10.582 offline SAM mask cache cho VOC train_aug (~31.8 MB)",
    },
    "coco2014_model_iter_80000.pth": {
        "path": "pretrained/checkpoints/coco2014_model_iter_80000.pth",
        "desc": "Official MS COCO 2014 Baseline 80k checkpoint (~1.4 GB)",
    },
    "voc_sam_pcre_model_iter_20000.pth": {
        "path": "experiments/voc_sam_pcre/2026-11/train_voc_sam_pcre_22-23-55-49/checkpoints/model_iter_20000.pth",
        "desc": "End-to-End VOC SAM-PCRE 20k checkpoint (Raw Seg: 74.28%, CAM1: 76.99%) (~602 MB)",
    },
    "voc_pcre_baseline_iter_20000.pth": {
        "path": "experiments/pcre_sat_20261117_200400_39e382/baseline/checkpoints/model_iter_00020000.pth",
        "desc": "PASCAL VOC 2012 Baseline 20k checkpoint (CRF: 74.22%) (~632 MB)",
    },
    "peft_csl_final_ema.pth": {
        "path": "experiments/peft_csl_training_20261121/checkpoints/model_peft_csl_final_ema.pth",
        "desc": "PEFT (LoRA) + CSL Training Checkpoint (CRF: 74.36%) (~659 MB)",
    },
    "csl_softmask_final_ema.pth": {
        "path": "experiments/csl_softmask_training_20261121/checkpoints/model_csl_final_ema.pth",
        "desc": "Confidence-Stratified Learning (CSL) SoftMask Checkpoint (CRF: 74.32%) (~632 MB)",
    },
    "fbsd_final_ema.pth": {
        "path": "experiments/fbsd_decoder_training_20261121/checkpoints/model_fbsd_final_ema.pth",
        "desc": "Frequency Boundary & Semantic Decoupling (FBSD) Checkpoint (CRF: 74.26%) (~632 MB)",
    },
}


class ProgressFileReader:
    """Wrapper cho file để tqdm hiển thị thanh tiến trình khi đọc và upload."""
    def __init__(self, file_path, pbar):
        self.f = open(file_path, 'rb')
        self.pbar = pbar

    def read(self, size=-1):
        data = self.f.read(size)
        if data:
            self.pbar.update(len(data))
        return data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.f.close()


def get_or_create_release(token, repo, tag, title, description):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }

    # Kiểm tra xem Release đã tồn tại chưa
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    r = requests.get(url, headers=headers)
    if r.status_code == 200:
        print(f"✓ Đã tìm thấy Release '{tag}' trên repository {repo}.")
        return r.json()
    elif r.status_code == 404:
        print(f"Release '{tag}' chưa tồn tại. Đang tạo Release mới...")
        create_url = f"https://api.github.com/repos/{repo}/releases"
        payload = {
            "tag_name": tag,
            "target_commitish": "main",
            "name": title,
            "body": description,
            "draft": False,
            "prerelease": False
        }
        r = requests.post(create_url, headers=headers, json=payload)
        if r.status_code == 201:
            print(f"✓ Tạo thành công Release '{tag}'!")
            return r.json()
        else:
            print(f"❌ Lỗi khi tạo Release: {r.status_code} - {r.text}")
            sys.exit(1)
    else:
        print(f"❌ Không thể truy vấn API GitHub: {r.status_code} - {r.text}")
        sys.exit(1)


def upload_asset(token, upload_url_template, file_path, asset_name, overwrite=False):
    file_path = Path(file_path)
    if not file_path.is_file():
        print(f"⚠️ Bỏ qua '{asset_name}': Không tìm thấy file tại '{file_path}'.")
        return False

    file_size = file_path.stat().st_size
    size_mb = file_size / (1024 * 1024)

    # Clean upload url template (remove {?name,label})
    base_upload_url = upload_url_template.split('{')[0]
    upload_url = f"{base_upload_url}?name={asset_name}"

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/octet-stream",
        "Content-Length": str(file_size),
        "X-GitHub-Api-Version": "2022-11-28"
    }

    print(f"\n🚀 Đang tải lên: {asset_name} ({size_mb:.2f} MB)...")
    with tqdm(total=file_size, unit='B', unit_scale=True, unit_divisor=1024, desc=asset_name) as pbar:
        with ProgressFileReader(file_path, pbar) as f_stream:
            r = requests.post(upload_url, headers=headers, data=f_stream)

    if r.status_code == 201:
        res = r.json()
        download_url = res.get("browser_download_url", "")
        print(f"✓ Upload thành công! URL tải trực tiếp:\n   {download_url}")
        return True
    elif r.status_code == 422:
        print(f"ℹ️ File '{asset_name}' đã tồn tại trên Release này (HTTP 422). Bỏ qua.")
        return True
    else:
        print(f"❌ Upload thất bại ({r.status_code}): {r.text}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Upload checkpoints to GitHub Releases")
    parser.add_argument("--token", type=str, default=None, help="GitHub Personal Access Token (PAT)")
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO, help=f"Target GitHub repo (mặc định: {DEFAULT_REPO})")
    parser.add_argument("--tag", type=str, default=DEFAULT_TAG, help=f"Tag release (mặc định: {DEFAULT_TAG})")
    parser.add_argument("--title", type=str, default=DEFAULT_TITLE, help="Tiêu đề Release")
    parser.add_argument("--all", action="store_true", help="Tải lên tất cả các checkpoint đã hoàn thành")
    parser.add_argument("--file", type=str, default=None, help="Đường dẫn file cụ thể cần tải lên")
    parser.add_argument("--name", type=str, default=None, help="Tên asset khi lưu trên GitHub (dùng kèm với --file)")
    parser.add_argument("--list", action="store_true", help="Liệt kê danh sách các checkpoint có sẵn trên máy")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parents[1]
    os.chdir(root_dir)

    if args.list:
        print("========================================================================")
        print("📋 DANH SÁCH CHECKPOINT CÁC PHƯƠNG PHÁP HOÀN TẤT TRÊN MÁY:")
        print("========================================================================")
        for name, meta in COMPLETED_CHECKPOINTS.items():
            p = root_dir / meta["path"]
            exists = "✓ Sẵn sàng" if p.is_file() else "❌ Chưa tìm thấy"
            size = f"{p.stat().st_size / (1024*1024):.1f} MB" if p.is_file() else "0 MB"
            print(f"• {name} [{exists} - {size}]")
            print(f"  Mô tả: {meta['desc']}")
            print(f"  Đường dẫn: {p}")
        print("========================================================================")
        return

    # Lấy token
    token = args.token or os.environ.get("GITHUB_TOKEN")
    if not token:
        try:
            token = getpass.getpass("Nhập GitHub Personal Access Token (PAT) (ẩn khi gõ): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nĐã hủy.")
            return

    if not token:
        print("❌ Cần có GitHub Token để upload Release. Thoát.")
        return

    # Tạo hoặc lấy Release
    release = get_or_create_release(token, args.repo, args.tag, args.title, DEFAULT_DESCRIPTION)
    upload_url = release.get("upload_url", "")
    existing_assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}

    if args.file:
        file_path = Path(args.file)
        asset_name = args.name or file_path.name
        if asset_name in existing_assets:
            print(f"✓ Asset '{asset_name}' đã có sẵn trên Release: {existing_assets[asset_name]}")
        else:
            upload_asset(token, upload_url, file_path, asset_name)
    elif args.all:
        print(f"\nBắt đầu upload toàn bộ {len(COMPLETED_CHECKPOINTS)} file checkpoint...")
        for asset_name, meta in COMPLETED_CHECKPOINTS.items():
            file_path = root_dir / meta["path"]
            if asset_name in existing_assets:
                print(f"✓ [ĐÃ CÓ] {asset_name} -> {existing_assets[asset_name]}")
                continue
            upload_asset(token, upload_url, file_path, asset_name)
    else:
        print("Vui lòng truyền --all để upload tất cả, hoặc --file <đường_dẫn> để upload một file cụ thể.")
        print("Dùng --help hoặc --list để xem hướng dẫn.")


if __name__ == "__main__":
    main()
