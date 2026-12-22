"""Fundus cropping, and a one-off cache of the dataset at low resolution.

    python -m retina_screen.preprocess

RFMiD images are up to 4288x2848 PNGs; decoding them every epoch would dominate
training time. This writes each image once as a square 512px JPEG.
"""

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .data import SPLITS, read_split


def crop_fundus(image: Image.Image, threshold: int = 12) -> Image.Image:
    """Crop the black border around the retina and pad to a square.

    Shared by the dataset cache and the API so both see the same framing.
    """
    image = image.convert("RGB")
    pixels = np.asarray(image)
    step = max(1, min(pixels.shape[:2]) // 512)
    mask = pixels[::step, ::step].max(axis=2) > threshold
    rows = np.flatnonzero(mask.mean(axis=1) > 0.02)
    cols = np.flatnonzero(mask.mean(axis=0) > 0.02)
    if rows.size and cols.size:
        image = image.crop(
            (cols[0] * step, rows[0] * step, (cols[-1] + 1) * step, (rows[-1] + 1) * step)
        )
    side = max(image.size)
    square = Image.new("RGB", (side, side))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square


def _cache_one(job: tuple[Path, Path], size: int) -> None:
    source, target = job
    if target.exists():
        return
    with Image.open(source) as image:
        crop_fundus(image).resize((size, size), Image.LANCZOS).save(target, quality=95)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=config.CACHE_ROOT)
    parser.add_argument("--size", type=int, default=config.CACHE_SIZE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    jobs = []
    for split, (_, images_rel) in SPLITS.items():
        out_dir = args.cache_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for image_id in read_split(split, args.data_root)["ID"]:
            jobs.append((args.data_root / images_rel / f"{image_id}.png", out_dir / f"{image_id}.jpg"))

    with Pool(args.workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(partial(_cache_one, size=args.size), jobs, chunksize=4), 1):
            if done % 200 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
