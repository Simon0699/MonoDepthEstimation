"""One-off conversion of the downloaded KITTI PNGs to small JPEGs for fast loading.

Every image is resized to a height of 224 (width scaled to keep the aspect ratio, ~742 px) and saved as JPEG.
The calibration files are rewritten so P_rect_* / S_rect_* describe the resized images, so Dataset.KittiTriple
works on the output folder unchanged (it then crops 736 of the ~742 columns and needs no further resize).

    python preprocess_kitti.py                                   # training_data/kitti -> training_data/kitti_jpg
    python preprocess_kitti.py --zip                             # also writes training_data/kitti_jpg.zip (for Colab / Drive)
    python preprocess_kitti.py --src <png root> --dst <jpg root> --height 224 --quality 95

At quality 95 each frame is ~110 KB, so the left camera (~19 GB of PNGs) becomes ~2.5 GB; --quality 90 roughly halves that.
Safe to interrupt and rerun: finished images are skipped.
"""
import argparse
import concurrent.futures as cf
import os
import shutil
import time
import zipfile

from PIL import Image


def convert(job):
    src, dst, height, quality = job
    with Image.open(src) as im:
        w, h = im.size
        new_w = round(w * height / h)
        im = im.convert("RGB").resize((new_w, height), Image.LANCZOS) # LANCZOS antialiases when downscaling
        os.makedirs(os.path.dirname(dst), exist_ok = True)
        im.save(dst + ".part", "JPEG", quality = quality)
    os.replace(dst + ".part", dst)


def rescale_calib(src_file, dst_file, height):
    """Rewrite calib_cam_to_cam.txt for images resized from S_rect_xx to (round(w * height / h), height).

    A resize by s maps pixel coordinates u -> (u + 0.5) * s - 0.5 (pixel centres at integer coords, same convention
    as PIL and Dataset.KittiTriple), so focal lengths scale by s and principal points by that affine map.
    """
    with open(src_file) as f:
        lines = f.read().splitlines()
    vals = {l.split(":", 1)[0]: l.split(":", 1)[1] for l in lines if ":" in l}
    out = []
    for line in lines:
        key = line.split(":", 1)[0]
        if key.startswith("P_rect_") or key.startswith("S_rect_"):
            w, h = (float(v) for v in vals["S_rect_" + key[-2:]].split())
            new_w = round(w * height / h)
            sx, sy = new_w / w, height / h
            if key.startswith("S_rect_"):
                line = f"{key}: {new_w:e} {height:e}"
            else:
                P = [float(v) for v in vals[key].split()]
                P[0:4] = [P[0] * sx, P[1] * sx, (P[2] + 0.5) * sx - 0.5, P[3] * sx] # row 0: fx, skew, cx, fx*tx
                P[4:8] = [P[4] * sy, P[5] * sy, (P[6] + 0.5) * sy - 0.5, P[7] * sy] # row 1: 0,  fy,   cy, fy*ty
                line = f"{key}: " + " ".join(f"{v:e}" for v in P)
        out.append(line)
    out.append(f"preprocess_note: P_rect_* and S_rect_* rescaled for JPEGs resized to height {height}; K_*/P_* of unrectified cameras untouched")
    os.makedirs(os.path.dirname(dst_file), exist_ok = True)
    with open(dst_file, "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default = os.path.join("training_data", "kitti"))
    p.add_argument("--dst", default = os.path.join("training_data", "kitti_jpg"))
    p.add_argument("--height", type = int, default = 224)
    p.add_argument("--quality", type = int, default = 95)
    p.add_argument("--workers", type = int, default = os.cpu_count())
    p.add_argument("--zip", action = "store_true", help = "also pack the output into <dst>.zip (stored, no recompression)")
    args = p.parse_args()

    # split files and calibration
    shutil.copytree(os.path.join(args.src, "splits"), os.path.join(args.dst, "splits"), dirs_exist_ok = True)
    dates = [d for d in sorted(os.listdir(args.src)) if os.path.exists(os.path.join(args.src, d, "calib_cam_to_cam.txt"))]
    for date in dates:
        rescale_calib(os.path.join(args.src, date, "calib_cam_to_cam.txt"), os.path.join(args.dst, date, "calib_cam_to_cam.txt"), args.height)

    # images: <date>/<drive>/image_0X/data/*.png -> same path with .jpg
    jobs, done = [], 0
    for date in dates:
        for drive in sorted(os.listdir(os.path.join(args.src, date))):
            for cam in ("image_00", "image_01", "image_02", "image_03"):
                d = os.path.join(args.src, date, drive, cam, "data")
                if not os.path.isdir(d):
                    continue
                for name in sorted(os.listdir(d)):
                    if not name.endswith(".png"):
                        continue
                    dst = os.path.join(args.dst, date, drive, cam, "data", name[:-4] + ".jpg")
                    if os.path.exists(dst):
                        done += 1
                    else:
                        jobs.append((os.path.join(d, name), dst, args.height, args.quality))
    print(f"{len(dates)} dates, {len(jobs) + done} images ({done} already converted), {args.workers} workers", flush = True)

    t = time.time()
    with cf.ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(convert, jobs, chunksize = 64), 1):
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {i / (time.time() - t):.0f} img/s", flush = True)

    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(args.dst) for f in fs)
    print(f"done: {args.dst} is {size / 1e9:.2f} GB")

    if args.zip:
        zip_path = args.dst.rstrip("/\\") + ".zip"
        root = os.path.dirname(os.path.abspath(args.dst))
        with zipfile.ZipFile(zip_path + ".part", "w", zipfile.ZIP_STORED) as z: # JPEGs are already compressed
            for r, _, fs in os.walk(args.dst):
                for f in fs:
                    full = os.path.join(r, f)
                    z.write(full, os.path.relpath(full, root))
        os.replace(zip_path + ".part", zip_path)
        print(f"zipped to {zip_path} ({os.path.getsize(zip_path) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
