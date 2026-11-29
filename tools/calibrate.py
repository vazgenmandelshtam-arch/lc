"""Fast parameter calibration for any new video.

Takes the first N frames, sweeps a 3x3 grid (SNR threshold x top-hat radius,
background median window fixed from config) and saves one collage
debug_out/calibration_grid.png of detections over the raw frame, so the
parameters can be picked in a single run.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from src import load_config, resolve_path
from src.detector import make_detector
from src.preprocess import load_video_gray, preprocess_frame, temporal_median_background
from src.visualize import calibration_grid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default=None, help="override paths.video")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--out", default=None, help="override output png path")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cc = cfg["calibrate"]
    pre = cfg["preprocess"]

    video = Path(args.video) if args.video else resolve_path(cfg["paths"]["video"])
    frames = load_video_gray(video, max_frames=int(cc["n_frames"]))
    bg = temporal_median_background(
        frames, pre["bg_median_window"], pre.get("bg_frame_stride", 1)
    )
    diff = frames - bg  # signed: noise reference must see both signs

    k = int(cc["frame_index"]) % len(frames)
    raw = frames[k]

    # one top-hat variant per column, reused across SNR rows
    # (stripe removal and smoothing shared, radius swept)
    prep_by_radius = {}
    noise_std = 0.0
    for radius in cc["tophat_radii"]:
        pre_r = copy.deepcopy(pre)
        pre_r["tophat_radius"] = int(radius)
        prep_by_radius[int(radius)], noise_std = preprocess_frame(diff[k], pre_r)

    results = []
    for snr in cc["snr_values"]:          # rows
        for radius in cc["tophat_radii"]:  # columns
            det_cfg = copy.deepcopy(cfg["detector"])
            det_cfg["small_blob"]["snr_min"] = float(snr)
            detector = make_detector(det_cfg)
            det = detector(prep_by_radius[int(radius)], noise_std)
            results.append({"snr": float(snr), "radius": int(radius),
                            "points": det.points})

    out = Path(args.out) if args.out else resolve_path(cfg["paths"]["debug_dir"]) / "calibration_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    calibration_grid(raw, results, out, video.name, k)

    print(f"[calibrate] video: {video} | frame {k} | noise sigma {noise_std:.2f} | -> {out}")
    for r in results:
        print(f"[calibrate]   SNR>={r['snr']:g} top-hat r={r['radius']:d} "
              f"-> N={len(r['points'])}")


if __name__ == "__main__":
    main()
