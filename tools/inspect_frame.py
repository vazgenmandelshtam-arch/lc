"""Debug utility: inspect the detection chain on one frame.

Saves the preprocessed frame image, prints the peak-response distribution
vs SNR thresholds, and overlays detections colored by SNR score.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from src import load_config, resolve_path
from src.detector import make_detector
from src.preprocess import frame_background, load_video_gray, preprocess_frame
from src.visualize import _cmap, DETECTION  # noqa: shared palette


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--frame", type=int, default=None, help="frame index (default: middle)")
    ap.add_argument("--debug-dir", default=None, help="override paths.debug_dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    video = Path(args.video) if args.video else resolve_path(cfg["paths"]["video"])
    frames = load_video_gray(video)
    t = args.frame if args.frame is not None else len(frames) // 2

    bg = frame_background(frames, t, cfg["preprocess"]["bg_median_window"],
                          cfg["preprocess"].get("bg_frame_stride", 1))
    diff = frames[t] - bg  # signed
    prep, noise_std = preprocess_frame(diff, cfg["preprocess"])
    print(f"[inspect] input noise sigma (signed residual): {noise_std:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    debug_dir = resolve_path(args.debug_dir) if args.debug_dir else resolve_path(cfg["paths"]["debug_dir"])
    debug_dir.mkdir(parents=True, exist_ok=True)

    # preprocessed frame, symmetric log scale
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    vmax = np.percentile(prep, 99.9)
    im = ax.imshow(prep, cmap="viridis", vmin=0, vmax=max(vmax, 1e-3))
    fig.colorbar(im, ax=ax, label="prep value")
    ax.set_title(f"preprocessed frame {t}")
    ax.set_axis_off()
    fig.savefig(debug_dir / "inspect_prep.png", dpi=150)
    plt.close(fig)

    det_cfg = copy.deepcopy(cfg["detector"])
    det = make_detector(det_cfg)
    peak, _ = det.response_map(prep)
    gain = det.noise_gain(prep.shape)
    noise = gain * noise_std
    print(f"[inspect] frame {t} | prep: median={np.median(prep):.3f} "
          f"p99={np.percentile(prep, 99):.2f} p99.9={np.percentile(prep, 99.9):.2f} max={prep.max():.2f}")
    print(f"[inspect] peak map: median={np.median(peak):.4f} "
          f"p50={np.percentile(peak, 50):.3f} p90={np.percentile(peak, 90):.3f} "
          f"p99={np.percentile(peak, 99):.3f} max={peak.max():.3f}")
    print(f"[inspect] filter gain (unit white noise): {gain:.4f} -> 1 sigma of peak map = {noise:.3f}")
    for snr in (3.0, 6.0, 10.0, 20.0, 50.0):
        thr = snr * noise
        n_above = int((peak > thr).sum())
        pct = 100.0 * n_above / peak.size
        print(f"[inspect] snr={snr:5.1f} -> thr={thr:9.3f} | pixels above: {n_above:7d} ({pct:5.2f}%)")

    det_res = det(prep, noise_std)
    scores = det_res.scores
    print(f"[inspect] detections: {len(det_res)} | score percentiles: "
          f"p50={np.percentile(scores, 50):.1f} p90={np.percentile(scores, 90):.1f} "
          f"max={scores.max():.1f}" if len(det_res) else "[inspect] no detections")

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.imshow(frames[t], cmap="gray")
    if len(det_res):
        sc = ax.scatter(det_res.points[:, 0], det_res.points[:, 1], c=det_res.scores,
                        cmap=_cmap("viridis"), s=12, vmin=0,
                        vmax=max(np.percentile(scores, 90), 1.0))
        fig.colorbar(sc, ax=ax, label="detection SNR")
    ax.set_title(f"detections colored by SNR - frame {t} (N={len(det_res)})")
    ax.set_axis_off()
    fig.savefig(debug_dir / "inspect_scores.png", dpi=150)
    plt.close(fig)
    print(f"[inspect] saved: {debug_dir / 'inspect_prep.png'}, {debug_dir / 'inspect_scores.png'}")


if __name__ == "__main__":
    main()
