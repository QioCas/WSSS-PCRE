#!/usr/bin/env python3
"""Tạo GitHub Release và tải các file trong một thư mục lên đó.

  python scripts/upload_to_release.py --assets-dir DIR --notes experiments/paper_config_20261215/RELEASE_NOTES.md
  python scripts/upload_to_release.py --assets-dir DIR --check     # chỉ kiểm tra file, không cần token

DIR chứa các file cần tải lên và SHA256SUMS. Release được tạo ở dạng nháp và chỉ công bố khi đã đủ mọi file,
nên có thể chạy lại khi bị ngắt: file đã tải xong được bỏ qua.
Token lấy từ biến GITHUB_TOKEN, nếu không có thì script hỏi (ẩn khi gõ). Token cần quyền Contents: write trên repo.
"""
import argparse
import getpass
import hashlib
import os
import sys
from pathlib import Path

import requests
from tqdm import tqdm

API = "https://api.github.com"


class ProgressFile:
    """File đọc theo luồng có thanh tiến trình. __len__ để requests gửi Content-Length thay vì chunked."""

    def __init__(self, path):
        self.f, self.size = open(path, "rb"), path.stat().st_size
        self.bar = tqdm(total=self.size, unit="B", unit_scale=True, desc=path.name)

    def __len__(self):
        return self.size

    def read(self, n=-1):
        data = self.f.read(n)
        self.bar.update(len(data))
        return data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()
        self.bar.close()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def check(assets_dir):
    """Đối chiếu từng file với SHA256SUMS, trả về danh sách file cần tải lên."""
    sums = assets_dir / "SHA256SUMS"
    if not sums.is_file():
        sys.exit(f"Không thấy {sums}")
    files = []
    for line in sums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = assets_dir / name.lstrip("*")
        if not path.is_file():
            sys.exit(f"Thiếu file {path}")
        if sha256(path) != digest:
            sys.exit(f"Sai SHA-256: {path}")
        print(f"đúng SHA-256  {path.name}  ({path.stat().st_size / 2**20:.1f} MB)")
        files.append(path)
    return files + [sums]


def call(session, method, url, ok, **kw):
    r = session.request(method, url, **kw)
    if r.status_code not in ok:
        sys.exit(f"GitHub trả về {r.status_code} cho {method} {url}\n{r.text[:500]}")
    return r.json() if r.content else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--notes", type=Path, help="file Markdown làm nội dung release")
    p.add_argument("--repo", default="QioCas/WSSS-PCRE")
    p.add_argument("--tag", default="v1.2-checkpoints", help="tag phải có sẵn trên GitHub")
    p.add_argument("--title", default="v1.2: checkpoint của lần chạy trong báo cáo")
    p.add_argument("--check", action="store_true", help="chỉ kiểm tra file rồi dừng")
    a = p.parse_args()

    files = check(a.assets_dir)
    if a.check:
        return
    notes = a.notes.read_text() if a.notes else ""
    token = os.environ.get("GITHUB_TOKEN") or getpass.getpass("GitHub token (ẩn khi gõ): ").strip()
    if not token:
        sys.exit("Cần token để tạo release.")
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                      "X-GitHub-Api-Version": "2022-11-28"})

    repo = f"{API}/repos/{a.repo}"
    call(s, "GET", f"{repo}/git/ref/tags/{a.tag}", {200})  # dừng ở đây nếu tag chưa được push
    # Release nháp không tìm được theo tag nên phải duyệt danh sách
    release = next((r for r in call(s, "GET", f"{repo}/releases?per_page=100", {200}) if r["tag_name"] == a.tag), None)
    if release is None:
        release = call(s, "POST", f"{repo}/releases", {201},
                       json={"tag_name": a.tag, "name": a.title, "body": notes, "draft": True})
        print(f"Đã tạo release nháp {a.tag}")

    upload_url = release["upload_url"].split("{")[0]
    remote = {x["name"]: x for x in call(s, "GET", f"{repo}/releases/{release['id']}/assets?per_page=100", {200})}
    for path in files:
        old = remote.get(path.name)
        if old and old["state"] == "uploaded" and old["size"] == path.stat().st_size:
            print(f"đã có  {path.name}")
            continue
        if old and old["state"] == "uploaded":
            sys.exit(f"{path.name} trên release có dung lượng khác file ở máy. Hãy kiểm tra bằng tay.")
        if old:  # lần tải trước bị ngắt giữa chừng, GitHub giữ lại một file rỗng trùng tên
            call(s, "DELETE", old["url"], {204})
        with ProgressFile(path) as f:
            call(s, "POST", upload_url, {201}, params={"name": path.name}, data=f,
                 headers={"Content-Type": "application/octet-stream"})

    if release["draft"]:
        release = call(s, "PATCH", f"{repo}/releases/{release['id']}", {200},
                       json={"draft": False, "name": a.title, "body": notes or release["body"]})
    print(f"Xong: {release['html_url']}")


if __name__ == "__main__":
    main()
