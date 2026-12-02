"""Download the KITTI raw images needed for Monodepth2's eigen_zhou split.

Only the camera folders you ask for (default: image_02, the left colour camera) and the per-date
calibration files are downloaded. The drive zips on KITTI's S3 bucket support HTTP range requests,
so individual PNGs are pulled straight out of the remote zips; LiDAR, GPS/IMU and greyscale images
are never downloaded.

Usage:
    python download_kitti.py                                  # left camera, ~19 GB -> training_data/kitti
    python download_kitti.py --cams image_02 image_03         # both colour cameras, ~38 GB
    python download_kitti.py --max-drives 1 --max-files 10    # quick test

Safe to interrupt and rerun: finished files are skipped, and partial files are never left under their real name.

Output layout (matches the paths in the split files):
    <out>/splits/eigen_zhou/{train,val}_files.txt
    <out>/<date>/calib_cam_to_cam.txt
    <out>/<date>/<drive>_sync/image_02/data/0000000000.png
"""
import argparse
import concurrent.futures as cf
import io
import os
import struct
import time
import urllib.request
import zipfile
import zlib

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
SPLITS = "https://raw.githubusercontent.com/nianticlabs/monodepth2/master/splits/"
SPLIT_FILES = ("eigen_zhou/train_files.txt", "eigen_zhou/val_files.txt")


def fetch(url, start = None, end = None, retries = 5):
    """GET url (optionally bytes start..end inclusive), retrying transient network errors."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers = headers), timeout = 60) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


class HttpFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (just enough for zipfile to read the index)."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method = "HEAD")
        with urllib.request.urlopen(req, timeout = 60) as r:
            self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence = 0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos
    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        data = fetch(self.url, self.pos, min(self.pos + len(b), self.size) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download_member(url, info, dst):
    """Fetch one zip member with a single range request, decompress it and check its CRC."""
    # local header is 30 bytes + name + extra; its extra field can differ from the central directory's, so over-read a little
    raw = fetch(url, info.header_offset, info.header_offset + 30 + len(info.filename.encode()) + 1024 + info.compress_size)
    sig, *_, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", raw[:30])
    assert sig == 0x04034B50, f"bad local header for {info.filename}"
    start = 30 + name_len + extra_len
    data = raw[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    os.makedirs(os.path.dirname(dst), exist_ok = True)
    with open(dst + ".part", "wb") as f:
        f.write(data)
    os.replace(dst + ".part", dst)
    return len(data)


def download_drive(drive, args, pool):
    """drive like '2011_09_26_drive_0022_sync'."""
    url = f"{BASE}{drive[:-5]}/{drive}.zip"
    index = zipfile.ZipFile(io.BufferedReader(HttpFile(url), 1 << 20)).infolist()
    wanted = [i for i in index if not i.is_dir() and any(f"/{cam}/" in i.filename for cam in args.cams)]
    todo = [i for i in wanted if not os.path.exists(os.path.join(args.out, i.filename))][:args.max_files]
    t = time.time()
    nbytes = sum(pool.map(lambda i: download_member(url, i, os.path.join(args.out, i.filename)), todo))
    print(f"  {drive}: {len(todo)} new / {len(wanted)} files, {nbytes / 1e6:.0f} MB in {time.time() - t:.0f} s", flush = True)


def main():
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default = os.path.join("training_data", "kitti"))
    p.add_argument("--cams", nargs = "+", default = ["image_02"], help = "image_02 = left colour, image_03 = right colour")
    p.add_argument("--workers", type = int, default = 16)
    p.add_argument("--max-drives", type = int, default = None, help = "only for testing")
    p.add_argument("--max-files", type = int, default = None, help = "per drive, only for testing")
    args = p.parse_args()

    # split files (kept locally so the Dataset can read them)
    drives = set()
    for split in SPLIT_FILES:
        text = fetch(SPLITS + split).decode()
        dst = os.path.join(args.out, "splits", split)
        os.makedirs(os.path.dirname(dst), exist_ok = True)
        with open(dst, "w") as f:
            f.write(text)
        drives |= {line.split()[0].split("/")[1] for line in text.splitlines() if line.strip()}
    drives = sorted(drives)[:args.max_drives]

    # calibration: one small zip per recording date
    for date in sorted({d[:10] for d in drives}):
        if not os.path.exists(os.path.join(args.out, date, "calib_cam_to_cam.txt")):
            zipfile.ZipFile(io.BytesIO(fetch(f"{BASE}{date}_calib.zip"))).extractall(args.out)
    print(f"calibration ok, {len(drives)} drives, cameras {args.cams} -> {args.out}", flush = True)

    with cf.ThreadPoolExecutor(args.workers) as pool:
        for n, drive in enumerate(drives, 1):
            print(f"[{n}/{len(drives)}]", end = "", flush = True)
            download_drive(drive, args, pool)
    print("done")


if __name__ == "__main__":
    main()
