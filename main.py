"""Entry point: full pipeline run.

video -> preprocess -> detect -> track -> sliding windows -> grid maps
-> debug_out figures (+ GT metrics when ground truth is available).
All parameters come from configs/config.yaml.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src import load_config, resolve_path, visualize
from src.detector import make_detector
from src.grid_analysis import analyze_grid, make_grid_nodes, pick_rose_nodes
from src.preprocess import load_video_gray, preprocess_video
from src.tracker import make_windows, track_detections, window_velocity_samples


def evaluate_against_gt(detections, gt_xy: np.ndarray, match_radius: float) -> dict:
    """Frame-wise nearest matching (greedy by ascending distance)."""
    tp = fp = fn = 0
    sq: list[float] = []
    for t, det in enumerate(detections):
        gt = np.asarray(gt_xy[t])
        gt = gt[~np.isnan(gt[:, 0])]
        pts = np.asarray(det.points)
        used = np.zeros(len(gt), dtype=bool)
        matched = np.zeros(len(pts), dtype=bool)
        if len(gt) and len(pts):
            d = np.linalg.norm(pts[:, None, :] - gt[None, :, :], axis=2)
            order = np.argsort(d, axis=None)
            for flat in order:
                i, j = np.unravel_index(int(flat), d.shape)
                if matched[i] or used[j] or d[i, j] > match_radius:
                    continue
                matched[i] = True
                used[j] = True
                sq.append(float(d[i, j]) ** 2)
        tp += int(matched.sum())
        fp += int((~matched).sum())
        fn += int((~used).sum())
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "rmse_px": float(np.sqrt(np.mean(sq))) if sq else float("nan"),
        "tp": tp, "fp": fp, "fn": fn,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--video", default=None, help="override paths.video")
    ap.add_argument("--debug-dir", default=None, help="override paths.debug_dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    video = Path(args.video) if args.video else resolve_path(cfg["paths"]["video"])
    debug_dir = resolve_path(args.debug_dir) if args.debug_dir else resolve_path(cfg["paths"]["debug_dir"])
    debug_dir.mkdir(parents=True, exist_ok=True)
    fps = float(cfg["camera"]["fps"])

    print(f"[main] video: {video}")
    frames = load_video_gray(video)
    prep, noise_std = preprocess_video(frames, cfg["preprocess"])

    detector = make_detector(cfg["detector"])
    detections = [detector(prep[t], noise_std[t]) for t in range(prep.shape[0])]
    n_det = int(sum(len(d) for d in detections))
    print(f"[main] detections: {n_det} total ({n_det / max(len(detections), 1):.1f}/frame)")

    tracks = track_detections(detections, cfg["tracker"])
    print(f"[main] tracks: {len(tracks)} (>= {cfg['tracker']['min_track_length']} pts)")

    windows = make_windows(prep.shape[0], cfg["windows"]["length_frames"],
                           cfg["windows"]["stride_frames"])
    samples = window_velocity_samples(tracks, windows, fps)
    print(f"[main] velocity samples: {len(samples)} over {len(windows)} windows")

    xs, ys = make_grid_nodes(prep.shape[1:], cfg["grid"]["step"])
    result = analyze_grid(samples, xs, ys,
                          float(cfg["grid"]["sample_radius"]),
                          int(cfg["grid"]["min_samples"]))
    n_valid = int(np.sum(~np.isnan(result["stats"]["speed_med"])))
    print(f"[main] grid nodes valid: {n_valid}/{len(xs) * len(ys)}")

    rose_nodes = pick_rose_nodes(result, xs, ys)
    custom = cfg.get("visualize", {}).get("rose_nodes")
    if custom:
        rose_nodes = []
        for gx, gy in custom:
            ix = int(np.argmin(np.abs(xs - float(gx))))
            iy = int(np.argmin(np.abs(ys - float(gy))))
            smp = result["node_samples"].get((iy, ix))
            if smp is not None:
                rose_nodes.append({"iy": iy, "ix": ix, "gx": float(xs[ix]),
                                   "gy": float(ys[iy]), "samples": smp})

    um = float(cfg["camera"]["um_per_px"])
    visualize.tracks_overlay(frames, detections, tracks,
                             debug_dir / "tracks_overlay.png")
    visualize.flow_maps(result, xs, ys, rose_nodes,
                        debug_dir / "flow_maps.png",
                        um_per_px=um, fps=fps,
                        window=int(cfg["windows"]["length_frames"]),
                        step=int(cfg["grid"]["step"]))

    gt_key = cfg["paths"].get("gt_file")
    if gt_key:
        gt_path = resolve_path(gt_key)
        if gt_path.exists():
            gt = np.load(gt_path)
            metrics = evaluate_against_gt(
                detections, gt["xy"], float(cfg["gt_eval"]["match_radius_px"])
            )
            print(f"[main] GT: P={metrics['precision']:.3f} "
                  f"R={metrics['recall']:.3f} "
                  f"RMSE={metrics['rmse_px']:.2f} px "
                  f"(TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']})")
            mid = len(frames) // 2
            visualize.gt_compare(frames[mid], detections[mid].points,
                                 gt["xy"][mid], debug_dir / "gt_compare.png",
                                 mid, metrics)
        else:
            print(f"[main] GT not found, skipped: {gt_path}")

    np.savez_compressed(debug_dir / "grid_stats.npz", xs=xs, ys=ys,
                        **result["stats"])
    print(f"[main] outputs in {debug_dir}")


if __name__ == "__main__":
    main()
