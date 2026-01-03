#!/usr/bin/env python3
"""
Fast ultrasound preprocessing: center-mask + denoise + multi-scale DoG blobness.
Outputs *_proc.png (denoised base) and *_blob.png (soft blobness heatmap).
"""

import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


# ------------------------- CLI ------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast ultrasound preprocessing: center-mask + denoise + multi-scale DoG blobness."
    )
    parser.add_argument("--input", type=Path, default=None,
                        help="Input directory containing .bmp/.png")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory")
    parser.add_argument("--size", type=int, default=512,
                        help="Final square size")
    parser.add_argument("--clahe_clip", type=float, default=1.4,
                        help="CLAHE clip limit; 0 disables CLAHE")
    parser.add_argument("--border_thr", type=float, default=10.0,
                        help="Rough border threshold (0..255)")
    parser.add_argument("--nlm_h", type=float, default=6.0,
                        help="Non-local means h (strength)")
    parser.add_argument("--pre_gauss_sigma", type=float, default=0.9,
                        help="Gaussian sigma before DoG")
    parser.add_argument("--dog_sigmas", type=str, default="4,6,8,10,12",
                        help="DoG sigmas (pixels), e.g. '4,6,8,10,12'")
    parser.add_argument("--dog_k", type=float, default=math.sqrt(2.0),
                        help="DoG scale factor k")
    parser.add_argument("--smooth_blob_sigma", type=float, default=1.2,
                        help="Final blob smoothing sigma")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel workers (0 = auto; 1 = no parallelism)")

    args = parser.parse_args()

    # Defaults for input/output like the Rust code (HOME/US_Pictures, HOME/US_Pictures_processed)
    home = Path(os.environ.get("HOME", "."))
    if args.input is None:
        args.input = home / "US_Pictures"
    if args.output is None:
        args.output = home / "US_Pictures_processed"

    # Parse dog sigmas
    args.dog_sigmas = [float(s.strip()) for s in args.dog_sigmas.split(",") if s.strip()]

    return args


# ------------------------- Utils ------------------------- #

def out_path(src: Path, out_dir: Path, suffix: str) -> Path:
    stem = src.stem
    return out_dir / f"{stem}{suffix}"


def minmax01_inplace(f: np.ndarray) -> None:
    """In-place min-max normalize to [0,1] with clipping."""
    mn, mx = float(np.min(f)), float(np.max(f))
    rng = (mx - mn) if mx > mn else 1.0
    # add_weighted_inplace: f = alpha*f + beta with alpha=1/rng, beta=-mn/rng
    f[:] = (f - mn) / rng
    # Clip to [0,1]
    np.clip(f, 0.0, 1.0, out=f)


def gaussian_blur_sep_inplace(srcdst: np.ndarray, sigma: float) -> None:
    """Separable Gaussian blur (like Rust sep_filter_2d path)."""
    if sigma <= 0:
        return
    ksize = int(round(sigma * 6.0 + 1.0))
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)
    kcol = cv2.getGaussianKernel(ksize, sigma, ktype=cv2.CV_32F)  # column
    krow = kcol.T  # row
    # sepFilter2D handles both passes in one call
    dst = cv2.sepFilter2D(srcdst, ddepth=-1, kernelX=krow, kernelY=kcol, delta=0, borderType=cv2.BORDER_DEFAULT)
    srcdst[:] = dst


def rough_crop(img_u8: np.ndarray, thr: float) -> np.ndarray:
    """Threshold > thr, pick largest contour bbox, crop to ROI."""
    _, bw = cv2.threshold(img_u8, thr, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_u8.copy()
    # Largest contour by bounding rect area
    best_idx, best_area = 0, 0.0
    for i, c in enumerate(contours):
        x, y, w, h = cv2.boundingRect(c)
        area = float(w * h)
        if area > best_area:
            best_area = area
            best_idx = i
    x, y, w, h = cv2.boundingRect(contours[best_idx])
    return img_u8[y:y + h, x:x + w].copy()


def to_float01_minmax(img_u8: np.ndarray) -> np.ndarray:
    f = img_u8.astype(np.float32) / 255.0
    minmax01_inplace(f)
    return f


def apply_center_mask(img01: np.ndarray) -> np.ndarray:
    """
    Threshold ~10/255, close, largest contour → mask, erode, multiply with img.
    Returns float32 in [0,1].
    """
    u8 = (img01 * 255.0).astype(np.uint8)
    _, bw = cv2.threshold(u8, 10.0, 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(img01, dtype=np.float32)

    # Largest contour by area
    best_idx, best_area = 0, 0.0
    for i, c in enumerate(contours):
        a = float(cv2.contourArea(c))
        if a > best_area:
            best_area = a
            best_idx = i

    mask = np.zeros_like(u8, dtype=np.uint8)
    cv2.drawContours(mask, contours, best_idx, color=255, thickness=cv2.FILLED)

    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_er = cv2.erode(mask, k2, iterations=1)

    mask_f = (mask_er.astype(np.float32) / 255.0)
    out = img01 * mask_f
    return out.astype(np.float32)


def dog_blobness(den01: np.ndarray, sigmas: List[float], k: float) -> np.ndarray:
    """
    acc = max_s max(0, G(s*k)-G(s))
    """
    acc = np.zeros_like(den01, dtype=np.float32)
    for s in sigmas:
        s1 = float(s)
        s2 = float(s) * float(k)

        g1 = den01.copy()
        gaussian_blur_sep_inplace(g1, s1)
        g2 = den01.copy()
        gaussian_blur_sep_inplace(g2, s2)

        diff = g2 - g1
        diff_pos = np.maximum(diff, 0.0)
        acc = np.maximum(acc, diff_pos)
    return acc


# ------------------------- Core processing ------------------------- #

def process_one(path: Path, outdir: Path, a: argparse.Namespace) -> Tuple[Path, Path]:
    # 1) Load grayscale
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise RuntimeError("Empty or unreadable image")

    # 2) Rough crop black borders
    img = rough_crop(img, a.border_thr)

    # 3) CLAHE (optional)
    if a.clahe_clip > 0.0:
        # Rust used tile size 8x8
        clahe = cv2.createCLAHE(clipLimit=a.clahe_clip, tileGridSize=(8, 8))
        img = clahe.apply(img)

    # 4) Normalize to [0,1] via min-max
    base = to_float01_minmax(img)

    # 5) Center mask
    base = apply_center_mask(base)

    # 6) Strong denoise: NLM + Gaussian
    base_u8 = (base * 255.0).astype(np.uint8)
    den_u8 = cv2.fastNlMeansDenoising(base_u8, h=float(a.nlm_h), templateWindowSize=7, searchWindowSize=21)
    den = den_u8.astype(np.float32) / 255.0
    gaussian_blur_sep_inplace(den, a.pre_gauss_sigma)

    # 7) Resize
    den_res = cv2.resize(den, (a.size, a.size), interpolation=cv2.INTER_AREA)

    # Save den as _proc
    out_u8 = np.clip(den_res * 255.0, 0, 255).astype(np.uint8)
    proc_path = out_path(path, outdir, "_proc.png")
    cv2.imwrite(str(proc_path), out_u8)

    # 8) DoG blobness
    blob = dog_blobness(den_res, a.dog_sigmas, a.dog_k)

    # 9) Final smoothing + min-max
    gaussian_blur_sep_inplace(blob, a.smooth_blob_sigma)
    minmax01_inplace(blob)

    blob_u8 = np.clip(blob * 255.0, 0, 255).astype(np.uint8)
    blob_path = out_path(path, outdir, "_blob.png")
    cv2.imwrite(str(blob_path), blob_u8)

    return proc_path, blob_path


# ------------------------- Main ------------------------- #

def main():
    args = parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Collect .bmp/.png files
    if args.input.is_dir():
        files = [p for p in args.input.iterdir()
                 if p.is_file() and p.suffix.lower() in [".bmp", ".png"]]
    else:
        # Match Rust fallback: if input isn't readable, fallback to "."
        files = [p for p in Path(".").iterdir()
                 if p.is_file() and p.suffix.lower() in [".bmp", ".png"]]

    print(f"Found {len(files)} files in {args.input}")

    if not files:
        return

    # Parallelism: OpenCV releases the GIL on many ops, so threads are fine.
    max_workers = None if args.workers == 0 else args.workers
    results = []
    errors = []

    if (max_workers or os.cpu_count()) and (max_workers != 1):
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut2path = {ex.submit(process_one, p, args.output, args): p for p in files}
            for fut in as_completed(fut2path):
                p = fut2path[fut]
                try:
                    proc_path, blob_path = fut.result()
                    print(f"✅ {p.name} → {proc_path.name}, {blob_path.name}")
                    results.append((p, proc_path, blob_path))
                except Exception as e:
                    print(f"{p}: {e!r}")
                    errors.append((p, e))
    else:
        # Serial
        for p in files:
            try:
                proc_path, blob_path = process_one(p, args.output, args)
                print(f"✅ {p.name} → {proc_path.name}, {blob_path.name}")
                results.append((p, proc_path, blob_path))
            except Exception as e:
                print(f"{p}: {e!r}")
                errors.append((p, e))

    if errors:
        print(f"\n{len(errors)} file(s) failed.")


if __name__ == "__main__":
    main()
