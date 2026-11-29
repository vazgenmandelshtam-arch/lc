"""Particle detectors.

- SmallBlobDetector: scale-normalized Difference-of-Gaussians (DoG) response,
  SNR-gated local maxima, sub-pixel intensity-weighted centroids. Catches
  slightly defocused particles via the max_sigma scale level.
- ContourMorphDetector: morphological binarization + contour centroids,
  fallback for larger particles.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max


@dataclass
class Detection:
    points: np.ndarray   # (N, 2) float32, (x, y)
    scores: np.ndarray   # (N,) peak SNR in robust-noise sigma units
    sigmas: np.ndarray   # (N,) estimated blob scale, px

    def __len__(self) -> int:
        return len(self.points)


def empty_detection() -> Detection:
    return Detection(
        np.zeros((0, 2), np.float32),
        np.zeros((0,), np.float32),
        np.zeros((0,), np.float32),
    )


def robust_noise_sigma(img: np.ndarray) -> float:
    """MAD-based noise estimate, robust to bright blobs and texture."""
    med = float(np.median(img))
    mad = float(np.median(np.abs(img - med)))
    return 1.4826 * mad + 1e-9


def response_noise_sigma(peak: np.ndarray) -> float:
    """Noise scale of a band-pass response map, from its NEGATIVE tail.

    Bright-particle detection only ever produces positive responses, so the
    negative tail is pure noise. This stays valid for sparse top-hat images
    where a plain MAD about the median degenerates to ~0 (more than half of
    the pixels are exactly zero).
    """
    neg = peak[peak < 0]
    if neg.size >= 1000:
        med = float(np.median(neg))
        mad = float(np.median(np.abs(neg - med)))
        return 1.4826 * mad + 1e-9
    return robust_noise_sigma(peak)


def image_noise_sigma(img: np.ndarray) -> float:
    """Fallback noise scale for a non-negative (top-hat) image: positive
    pixels follow a half-normal, whose median is 0.6745 * sigma."""
    pos = img[img > 0]
    if pos.size >= 1000:
        return float(np.median(pos)) / 0.6745 + 1e-9
    return 1.0


def _subpixel_centroid(img: np.ndarray, x: float, y: float, win: int) -> tuple[float, float]:
    """Intensity-weighted centroid in a small window around an integer peak."""
    r = int(win) // 2
    xi, yi = int(round(x)), int(round(y))
    h, w = img.shape
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    patch = img[y0:y1, x0:x1]
    weights = np.clip(patch, 0.0, None).astype(np.float64)
    total = weights.sum()
    if total <= 0.0:
        return float(x), float(y)
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    cx = float((weights.sum(axis=0) * xs).sum() / total)
    cy = float((weights.sum(axis=1) * ys).sum() / total)
    return cx, cy


def _filter_hessian_ridges(
    img: np.ndarray,
    peaks: np.ndarray,
    best_idx: np.ndarray,
    sizes: np.ndarray,
    max_eig_ratio: float,
) -> np.ndarray:
    """Reject 1D ridge responses (meniscus ring, moving domain walls) via 2D Hessian.

    Uses SIFT-style principal-curvature ratio tr(H)^2 / det(H) <= (r + 1)^2 / r
    on the Gaussian-smoothed image at each peak's detected scale.
    """
    if len(peaks) == 0 or max_eig_ratio <= 0:
        return np.ones(len(peaks), dtype=bool)
    r_thr = ((max_eig_ratio + 1.0) ** 2) / max_eig_ratio
    hess_by_scale: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for si in np.unique(best_idx[peaks[:, 0], peaks[:, 1]]):
        sm = gaussian_filter(img, max(float(sizes[int(si)]), 1.0))
        gy, gx = np.gradient(sm)
        hess_by_scale[int(si)] = (
            np.gradient(gx, axis=1),
            np.gradient(gy, axis=0),
            np.gradient(gx, axis=0),
        )
    keep = np.ones(len(peaks), dtype=bool)
    for k, (py, px) in enumerate(peaks):
        gxx, gyy, gxy = hess_by_scale[int(best_idx[py, px])]
        hxx, hyy, hxy = float(gxx[py, px]), float(gyy[py, px]), float(gxy[py, px])
        tr = hxx + hyy
        det = hxx * hyy - hxy * hxy
        if det <= 0.0 or tr >= 0.0 or (tr * tr) / det > r_thr:
            keep[k] = False
    return keep


class SmallBlobDetector:
    """DoG scale-space + SNR gating + sub-pixel centroids (small tracer mode).

    The SNR threshold is physical: threshold = snr_min * noise_scale * gain,
    where noise_scale is the input-frame noise sigma (from preprocessing,
    measured on the signed residual) and gain is the filter-chain response to
    unit white noise, measured once per frame size by Monte Carlo.
    """

    RATIO = 1.25  # sigma ratio between the two Gaussians of the DoG

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.sizes = np.linspace(
            float(cfg["min_sigma"]), float(cfg["max_sigma"]), int(cfg["num_sigma"])
        )
        self._gain_cache: dict[tuple[int, int], float] = {}
        self._rng = np.random.default_rng(12345)

    def response_map(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scale-normalized DoG stack -> (peak response, per-pixel best scale idx)."""
        stack = np.zeros((len(self.sizes),) + img.shape, np.float32)
        for i, s in enumerate(self.sizes):
            g1 = gaussian_filter(img, s)
            g2 = gaussian_filter(img, s * self.RATIO)
            stack[i] = (g1 - g2) * (s * s)  # scale-normalized (LoG-like)
        best = np.argmax(stack, axis=0)
        peak = np.take_along_axis(stack, best[None, ...], axis=0)[0]
        return peak, best

    def noise_gain(self, shape: tuple[int, int]) -> float:
        """Peak-map response to unit-variance white noise (Monte Carlo,
        ~3e5 samples -> <0.1% error), cached per frame size."""
        key = (int(shape[0]), int(shape[1]))
        if key not in self._gain_cache:
            ref = self._rng.standard_normal(key).astype(np.float32)
            peak_ref, _ = self.response_map(ref)
            self._gain_cache[key] = float(np.std(peak_ref)) + 1e-9
        return self._gain_cache[key]

    def __call__(self, img: np.ndarray, noise_scale: float | None = None) -> Detection:
        peak, best_idx = self.response_map(img)
        gain = self.noise_gain(img.shape)
        if not noise_scale or noise_scale <= 0:
            noise_scale = image_noise_sigma(img)  # fallback for raw use
        noise = gain * float(noise_scale)
        if noise < 1e-6:
            return empty_detection()
        threshold = float(self.cfg["snr_min"]) * noise
        margin = int(2.0 * float(self.cfg["max_sigma"])) + 1
        peaks = peak_local_max(
            peak,
            min_distance=int(self.cfg["peak_min_distance"]),
            threshold_abs=threshold,
            exclude_border=margin,
        )
        if len(peaks) == 0:
            return empty_detection()
        max_eig_ratio = float(self.cfg.get("max_eig_ratio") or 0.0)
        if max_eig_ratio > 0.0:
            keep = _filter_hessian_ridges(img, peaks, best_idx, self.sizes, max_eig_ratio)
            peaks = peaks[keep]
            if len(peaks) == 0:
                return empty_detection()
        pts = np.zeros((len(peaks), 2), np.float32)
        scores = np.zeros((len(peaks),), np.float32)
        sigmas = np.zeros((len(peaks),), np.float32)
        win = int(self.cfg["centroid_window"])
        for k, (py, px) in enumerate(peaks):  # peak_local_max yields (row, col)
            cx, cy = _subpixel_centroid(img, float(px), float(py), win)
            pts[k] = (cx, cy)
            scores[k] = peak[py, px] / noise
            sigmas[k] = self.sizes[best_idx[py, px]]
        return Detection(pts, scores, sigmas)


class ContourMorphDetector:
    """Threshold + open/close + contour centroids (fallback for larger particles)."""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)

    def __call__(self, img: np.ndarray, noise_scale: float | None = None) -> Detection:
        c = self.cfg
        med = float(np.median(img))
        if not noise_scale or noise_scale <= 0:
            noise_scale = image_noise_sigma(img)  # fallback for raw use
        noise = float(noise_scale)
        if noise < 1e-6:
            return empty_detection()
        thr = med + float(c["snr_min"]) * noise
        mask = (img > thr).astype(np.uint8)
        size = 2 * int(c["open_radius"]) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts: list[tuple[float, float]] = []
        scores: list[float] = []
        min_circ = float(c.get("min_circularity") or 0.0)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < float(c["min_area_px"]) or area > float(c["max_area_px"]):
                continue
            if min_circ > 0.0:
                perim = float(cv2.arcLength(cnt, True))
                if perim <= 0.0 or (4.0 * np.pi * area) / (perim * perim) < min_circ:
                    continue
            m = cv2.moments(cnt)
            if m["m00"] <= 0:
                continue
            pts.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
            x_min = int(cnt[:, 0, 0].min())
            x_max = int(cnt[:, 0, 0].max())
            y_min = int(cnt[:, 0, 1].min())
            y_max = int(cnt[:, 0, 1].max())
            patch = img[y_min:y_max + 1, x_min:x_max + 1]
            scores.append(float(np.mean(patch) - med) / noise)
        if not pts:
            return empty_detection()
        return Detection(
            np.asarray(pts, np.float32),
            np.asarray(scores, np.float32),
            np.full(len(pts), np.nan, np.float32),
        )


def make_detector(cfg: dict):
    """Factory from the detector section of config.yaml."""
    mode = cfg.get("mode", "small_blob")
    if mode == "small_blob":
        return SmallBlobDetector(cfg["small_blob"])
    if mode == "contour_morph":
        return ContourMorphDetector(cfg["contour_morph"])
    raise ValueError(f"Unknown detector mode: {mode}")
