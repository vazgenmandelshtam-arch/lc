"""Preprocessing: sliding temporal-median background suppression + white Top-Hat band-pass.

Removes slowly changing POM texture (maltese-cross arms, domain walls,
polarizer stripes) so they do not produce false detections.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import median_filter

_IMAGE_EXTS = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}


def _to_gray_float32(frame: np.ndarray) -> np.ndarray:
    """Convert 2D or multi-channel image (uint8/uint16/float) to 2D float32."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3:
        # Handle channel-first (C, H, W) vs channel-last (H, W, C)
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.moveaxis(arr, 0, -1)
        c = arr.shape[2]
        if c == 1:
            return arr[..., 0].astype(np.float32)
        if c in (3, 4) and arr.dtype in (np.uint8, np.uint16, np.float32):
            code = cv2.COLOR_BGR2GRAY if c == 3 else cv2.COLOR_BGRA2GRAY
            return cv2.cvtColor(arr, code).astype(np.float32)
        return arr[..., :3].mean(axis=2, dtype=np.float32)
    raise ValueError(f"Unsupported frame shape: {arr.shape}")


def _load_tiff_stack(video_path: Path, max_frames: int | None = None) -> np.ndarray:
    """Read multi-page 8/12/16-bit/float TIFF stack (Windows Unicode-safe)."""
    frames: list[np.ndarray] = []
    with tifffile.TiffFile(str(video_path)) as tif:
        n_pages = len(tif.pages)
        if n_pages > 1:
            limit = n_pages if max_frames is None else min(n_pages, int(max_frames))
            for i in range(limit):
                frames.append(_to_gray_float32(tif.pages[i].asarray()))
        else:
            arr = tif.asarray()
            if arr.ndim >= 3 and not (arr.ndim == 3 and arr.shape[2] in (3, 4)):
                limit = arr.shape[0] if max_frames is None else min(arr.shape[0], int(max_frames))
                for i in range(limit):
                    frames.append(_to_gray_float32(arr[i]))
            else:
                frames.append(_to_gray_float32(arr))
    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")
    return np.stack(frames)


def _load_image_dir(dir_path: Path, max_frames: int | None = None) -> np.ndarray:
    """Read a directory of sorted image frames (Unicode/16-bit safe)."""
    files = sorted(
        p for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if max_frames is not None:
        files = files[: int(max_frames)]
    if not files:
        raise FileNotFoundError(f"No image frames found in {dir_path}")
    frames: list[np.ndarray] = []
    for p in files:
        if p.suffix.lower() in {".tif", ".tiff"}:
            img = tifffile.imread(str(p))
        else:
            buf = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to decode frame: {p}")
        frames.append(_to_gray_float32(img))
    return np.stack(frames)


def load_video_gray(video_path: Path, max_frames: int | None = None) -> np.ndarray:
    """Decode video / multi-page TIFF / frame directory into (T, H, W) float32."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Cannot find video: {video_path}")
    if video_path.is_dir():
        return _load_image_dir(video_path, max_frames=max_frames)
    if video_path.suffix.lower() in {".tif", ".tiff"}:
        return _load_tiff_stack(video_path, max_frames=max_frames)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(_to_gray_float32(frame))
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")
    return np.stack(frames)


def frame_background(frames: np.ndarray, t: int, window: int, frame_stride: int = 1) -> np.ndarray:
    """Temporal median background for one frame index t.

    frame_stride subsamples the frames inside each window for speed; the
    center frame itself is always included.
    """
    n = frames.shape[0]
    half = max(1, int(window)) // 2
    stride = max(1, int(frame_stride))
    lo, hi = max(0, t - half), min(n, t + half + 1)
    idx = np.unique(np.append(np.arange(lo, hi, stride), t))
    return np.median(frames[idx], axis=0)


def temporal_median_background(frames: np.ndarray, window: int, frame_stride: int = 1) -> np.ndarray:
    """Sliding-window temporal median background, (T,H,W) -> (T,H,W)."""
    bg = np.empty_like(frames)
    for t in range(frames.shape[0]):
        bg[t] = frame_background(frames, t, window, frame_stride)
    return bg


def white_tophat(img: np.ndarray, radius: int) -> np.ndarray:
    """Morphological white Top-Hat with an elliptical kernel (removes structures
    larger than the particle radius, keeps small bright blobs)."""
    size = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)


def remove_vertical_stripes(img: np.ndarray, period_px: int, smooth_factor: float = 3.0) -> np.ndarray:
    """Kill drifting vertical polarizer stripes.

    The stripe artifact is (almost) constant along y, so the column profile
    (median over y) contains it, while particles do not. The profile is
    high-passed with a 1-D median filter whose window spans several stripe
    periods, and the residual stripe wave is subtracted from every row.
    """
    profile = np.median(img, axis=0)
    win = max(3, int(round(smooth_factor * period_px)) // 2 * 2 + 1)  # odd
    slow = median_filter(profile, size=win, mode="reflect")
    return img - (profile - slow)[None, :]


def preprocess_frame(diff_signed: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """One background-subtracted (SIGNED) frame -> (prep, noise_std).

    Stripe removal runs on the signed residual BEFORE clipping and noise
    estimation: clipping first half-wave rectifies sinusoidal stripes and
    breaks column-median subtraction, while measuring noise before stripe
    removal would inflate noise_std with the stripe wave.
    """
    residual = diff_signed
    if cfg.get("stripe_remove", False):
        residual = remove_vertical_stripes(
            residual, int(cfg["stripe_period_px"]), float(cfg.get("stripe_smooth_factor", 3.0))
        )
    med = float(np.median(residual))
    noise_std = 1.4826 * float(np.median(np.abs(residual - med))) + 1e-9
    out = np.clip(residual, 0.0, None)
    th = white_tophat(out, int(cfg["tophat_radius"]))
    sigma = float(cfg.get("gaussian_sigma", 0.0))
    if sigma > 0:
        th = cv2.GaussianBlur(th, (0, 0), sigma)
    return th, noise_std


def preprocess_video(frames: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Full chain -> (prep (T,H,W), noise_std (T,) reference sigmas)."""
    bg = temporal_median_background(
        frames, cfg["bg_median_window"], cfg.get("bg_frame_stride", 1)
    )
    diff = frames - bg
    out = np.empty_like(diff)
    noise = np.empty(diff.shape[0], np.float64)
    for t in range(diff.shape[0]):
        out[t], noise[t] = preprocess_frame(diff[t], cfg)
    return out, noise
