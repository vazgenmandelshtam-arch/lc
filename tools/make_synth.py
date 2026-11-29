"""Synthetic POM video generator.

Dynamic maltese-cross LC texture (rotation + brightness breathing + lobe
flicker), vertical polarizer stripes, gaussian noise, and 40-60 small
tracers on 3D vortex trajectories (radial convergence + tangential swirl +
axial Z oscillation that defocuses the particle). Writes the AVI video and
a ground-truth npz (positions, blur sigma, per-frame velocities).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src import load_config, resolve_path


class MalteseCross:
    """Static texture fields; per-frame rotation, breathing and flicker."""

    def __init__(self, w: int, h: int, cfg_tex: dict):
        self.cx, self.cy = map(float, cfg_tex["center"])
        self.radius = float(cfg_tex["radius"])
        self.core = float(cfg_tex["core_radius"])
        self.base = float(cfg_tex["base_gray"])
        self.amp = float(cfg_tex["tex_amplitude"])
        self.ring_amp = float(cfg_tex["ring_amplitude"])
        self.ring_sig = float(cfg_tex["ring_sigma_px"])
        self.breath_period = max(1.0, float(cfg_tex["breath_period_frames"]))
        self.breath_amp = float(cfg_tex["breath_amplitude"])
        self.flicker = float(cfg_tex["lobe_flicker_amplitude"])
        self.rot_speed = float(cfg_tex["rotation_deg_per_frame"])
        xs = np.arange(w, dtype=np.float64)
        ys = np.arange(h, dtype=np.float64)
        self.dx = xs[None, :] - self.cx
        self.dy = ys[:, None] - self.cy
        self.r = np.hypot(self.dx, self.dy)
        self.phi0 = np.arctan2(self.dy, self.dx)
        edge = np.clip(1.2 - self.r / (0.75 * max(w, h)), 0.0, 1.0)
        self.bg = self.base * (0.6 + 0.4 * edge)

    def frame(self, t: int) -> np.ndarray:
        rot = np.deg2rad(self.rot_speed) * t
        phi = self.phi0 - rot
        lobe = np.sin(2.0 * phi) ** 2
        radial = (np.exp(-(self.r / self.core) ** 2)
                  * np.clip((self.radius - self.r) / self.radius, 0.0, 1.0))
        breath = 1.0 + self.breath_amp * np.sin(2.0 * np.pi * t / self.breath_period)
        flick = 1.0 + self.flicker * np.sin(2.0 * (phi + rot) + 0.7 * t)
        tex = self.amp * lobe * radial * breath * flick
        ring = self.ring_amp * np.exp(-((self.r - self.radius) / self.ring_sig) ** 2)
        return self.bg + tex + ring


class Tracer:
    """One tracer on a 3D vortex trajectory, integrated frame by frame."""

    def __init__(self, cfg_v: dict, cfg_s: dict, rng, cx: float, cy: float):
        self.cx, self.cy = cx, cy
        d_lo, d_hi = map(float, cfg_s["particle_diameter_px"])
        self.d = rng.uniform(d_lo, d_hi)
        self.sigma_p = self.d / 2.355  # FWHM -> gaussian sigma
        a_lo, a_hi = map(float, cfg_s["amp_range"])
        self.amp0 = rng.uniform(a_lo, a_hi)
        vr_lo, vr_hi = map(float, cfg_v["radial_speed_px"])
        self.vr = -rng.uniform(vr_lo, vr_hi)  # start converging to the center
        self.r_min, self.r_max = map(float, cfg_v["r_bounds_px"])
        self.r = rng.uniform(self.r_min, self.r_max)
        self.th = rng.uniform(0.0, 2.0 * np.pi)
        self.k = float(cfg_v["tangential_speed_px"])
        za_lo, za_hi = map(float, cfg_v["z_amplitude_px"])
        self.z_amp = rng.uniform(za_lo, za_hi)
        zp_lo, zp_hi = map(float, cfg_v["z_period_frames"])
        self.z_omega = 2.0 * np.pi / rng.uniform(zp_lo, zp_hi)
        self.z0 = rng.uniform(0.0, 2.0 * np.pi)
        self.z_scale = float(cfg_v["z_blur_scale"])
        self.sigma_ref = float(cfg_v["sigma_ref"])
        self.b_sigma = float(cfg_s["brownian_sigma_px"])
        self.bx = 0.0
        self.by = 0.0
        self.x = cx + self.r * np.cos(self.th)
        self.y = cy + self.r * np.sin(self.th)
        self.z = 0.0

    def step(self, t: int, rng) -> None:
        self.th += self.k / max(self.r, 10.0)          # swirl, faster near axis
        self.r += self.vr                               # converge / rebound
        if self.r < self.r_min:
            self.r, self.vr = self.r_min, abs(self.vr)
        elif self.r > self.r_max:
            self.r, self.vr = self.r_max, -abs(self.vr)
        self.z = self.z_amp * np.sin(self.z_omega * t + self.z0)  # axial excursion
        self.bx += rng.normal(0.0, self.b_sigma)        # brownian walk
        self.by += rng.normal(0.0, self.b_sigma)
        self.x = self.cx + self.r * np.cos(self.th) + self.bx
        self.y = self.cy + self.r * np.sin(self.th) + self.by

    @property
    def sigma_def(self) -> float:
        return abs(self.z) / self.z_scale

    @property
    def sigma_tot(self) -> float:
        return float(np.sqrt(self.sigma_p ** 2 + self.sigma_def ** 2))

    @property
    def amp(self) -> float:
        return float(self.amp0 / (1.0 + (self.sigma_def / self.sigma_ref) ** 2))


def stamp(img: np.ndarray, x: float, y: float, sigma: float, amp: float) -> None:
    """Add a gaussian spot (particle) onto a float image."""
    rad = int(3.0 * sigma) + 1
    h, w = img.shape
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - rad), min(w, xi + rad + 1)
    y0, y1 = max(0, yi - rad), min(h, yi + rad + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xx = np.arange(x0, x1, dtype=np.float64) + 0.5 - x
    yy = np.arange(y0, y1, dtype=np.float64) + 0.5 - y
    img[y0:y1, x0:x1] += amp * np.exp(
        -(xx[None, :] ** 2 + yy[:, None] ** 2) / (2.0 * sigma ** 2)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--frames", type=int, default=None, help="override frame count")
    ap.add_argument("--out", default=None, help="override output video path")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sc = cfg["synth"]
    n = int(args.frames) if args.frames is not None else int(sc["frames"])
    fps = float(sc["fps"])
    w, h = map(int, sc["size"])
    rng = np.random.default_rng(int(sc["seed"]))

    tex = MalteseCross(w, h, sc["texture"])
    stripes_cfg = sc["stripes"]
    xs = np.arange(w, dtype=np.float64)
    stripe_amp = float(stripes_cfg["amplitude"])
    stripe_period = float(stripes_cfg["period_px"])
    stripe_drift = float(stripes_cfg["drift_px_per_frame"])

    cx_v, cy_v = map(float, sc["vortex"]["center"])
    tracers = [Tracer(sc["vortex"], sc, rng, cx_v, cy_v)
               for _ in range(int(sc["n_particles"]))]

    video_path = Path(args.out) if args.out else resolve_path(sc["output"])
    video_path.parent.mkdir(parents=True, exist_ok=True)
    gt_xy = np.full((n, len(tracers), 2), np.nan, np.float32)
    gt_sigma = np.full((n, len(tracers)), np.nan, np.float32)

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"),
                             fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {video_path}")

    noise_sigma = float(sc["noise_sigma"])
    for t in range(n):
        img = tex.frame(t).astype(np.float64)
        img += (stripe_amp * np.sin(
            2.0 * np.pi * xs / stripe_period + stripe_drift * t))[None, :]
        for i, tr in enumerate(tracers):
            tr.step(t, rng)
            gt_xy[t, i] = (tr.x, tr.y)
            gt_sigma[t, i] = tr.sigma_tot
            stamp(img, tr.x, tr.y, tr.sigma_tot, tr.amp)
        img += rng.normal(0.0, noise_sigma, size=(h, w))
        frame8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        writer.write(cv2.cvtColor(frame8, cv2.COLOR_GRAY2BGR))
    writer.release()

    gt_v = (gt_xy[1:] - gt_xy[:-1]).astype(np.float32)
    gt_path = resolve_path(cfg["paths"]["gt_file"])
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gt_path, xy=gt_xy, sigma=gt_sigma, v=gt_v, fps=fps)

    speeds = np.hypot(gt_v[..., 0], gt_v[..., 1])
    in_focus = gt_sigma <= np.sqrt((3.0 / 2.355) ** 2 + (1.0 / 22.0) ** 2)
    print(f"[make_synth] video: {video_path} ({n} frames, {fps:g} fps, {w}x{h})")
    print(f"[make_synth] particles: {len(tracers)}, "
          f"diameter {sc['particle_diameter_px']} px")
    print(f"[make_synth] GT: {gt_path} | mean speed "
          f"{speeds.mean():.2f} px/frame, max {speeds.max():.2f} px/frame, "
          f"in-focus fraction {in_focus.mean():.2f}")


if __name__ == "__main__":
    main()
