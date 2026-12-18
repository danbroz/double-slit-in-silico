#!/usr/bin/env python3
"""
Turn the downloaded Imagenette archive into one small grayscale array that the fair-test
experiment uses as the observer's everyday visual diet.

    python -I prepare_natural_images.py ARCHIVE.tgz EXTRACT_DIR OUT.npy [--count 3000]

The archive is checked against the MD5 that torchvision lists for it, only the training
photos are unpacked (with tarfile's "data" filter, so nothing can escape EXTRACT_DIR),
and each chosen photo is converted to grayscale and centre-cropped to 160 x 160.
"""
import argparse
import hashlib
import random
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENETTE_160_MD5 = "e793b78cc4c9e9a4ccc0c1155377a412"   # from torchvision.datasets.Imagenette
SIDE = 160


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive")
    parser.add_argument("extract_dir")
    parser.add_argument("out")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--md5", default=IMAGENETTE_160_MD5)
    args = parser.parse_args()

    digest = hashlib.md5()
    with open(args.archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != args.md5:
        raise SystemExit(f"checksum mismatch: got {digest.hexdigest()}, expected {args.md5}")
    print(f"checksum OK ({args.md5})")

    extract_dir = Path(args.extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "r:gz") as tar:
        members = [m for m in tar.getmembers()
                   if m.isfile() and "/train/" in m.name and m.name.lower().endswith((".jpeg", ".jpg"))]
        tar.extractall(extract_dir, members=members, filter="data")
    files = sorted(extract_dir.rglob("*.JPEG")) + sorted(extract_dir.rglob("*.jpg"))
    print(f"unpacked {len(files):,} training photos")

    random.Random(0).shuffle(files)
    images = []
    for path in files:
        if len(images) == args.count:
            break
        try:
            with Image.open(path) as im:
                im = im.convert("L")
                w, h = im.size
                if min(w, h) < SIDE:                       # rare: enlarge so the crop fits
                    scale = SIDE / min(w, h)
                    im = im.resize((max(SIDE, round(w * scale)), max(SIDE, round(h * scale))))
                    w, h = im.size
                left, top = (w - SIDE) // 2, (h - SIDE) // 2
                images.append(np.asarray(im.crop((left, top, left + SIDE, top + SIDE)), dtype=np.uint8))
        except Exception as exc:                            # a damaged file is skipped, not fatal
            print(f"skipped {path.name}: {exc}")
    arr = np.stack(images)
    np.save(args.out, arr)
    print(f"saved {arr.shape} uint8 -> {args.out}  (mean gray level {arr.mean():.1f})")


if __name__ == "__main__":
    main()
