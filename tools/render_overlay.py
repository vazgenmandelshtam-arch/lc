"""Render a diagnostic overlay video with detections, track IDs, 15-frame tails,
and per-frame FP/FN counters (when ground truth is available).

Saves to debug_out_ag/tracks_demo.mp4 by default without touching debug_out/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src import load_config, resolve_path
from src.detector import make_detector
from src.preprocess import load_video_gray, preprocess_video
from src.tracker import track_detections


def _match_frame(pts: np.ndarray, gt_pts: np.ndarray, match_radius: float):
    """Greedy nearest-distance matching -> (matched_det_mask, matched_gt_mask)."""
    gt_valid = gt_pts[~np.isnan(gt_pts[:, 0])]
    matched_det = np.zeros(len(pts), dtype=bool)
    matched_gt = np.zeros(len(gt_valid), dtype=bool)
    if len(pts) and len(gt_valid):
        d = np.linalg.norm(pts[:, None, :] - gt_valid[None, :, :], axis=2)
        for flat in np.argsort(d, axis=None):
            i, j = np.unravel_index(int(flat), d.shape)
            if matched_det[i] or matched_gt[j] or d[i, j] > match_radius:
                continue
            matched_det[i] = True
            matched_gt[j] = True
    return matched_det, matched_gt, gt_valid


def _index_tracks(tracks, detections) -> dict[tuple[int, int], int]:
    """Map (frame_idx, det_idx) -> track_id for fast per-frame ID lookup."""
    det_to_tid: dict[tuple[int, int], int] = {}
    for tr in tracks:
        for f, (x, y) in zip(tr.frames, tr.xy):
            pts = detections[f].points
            if len(pts) == 0:
                continue
            di = int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
            det_to_tid[(f, di)] = tr.id
    return det_to_tid


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a track ID (avoids red reserved for FP)."""
    hue = 18 + int((track_id * 43) % 145)
    hsv = np.uint8([[[hue, 220, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _open_writer(out_path: Path, fps: float, size_wh: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Try H.264 codecs first, then fall back to mp4v."""
    for codec in ("avc1", "H264", "X264", "mp4v"):
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size_wh
        )
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Cannot open VideoWriter for {out_path}")


def render_demo(
    cfg: dict,
    video_path: Path,
    out_path: Path,
    tail_len: int = 15,
    gt_path: Path | None = None,
) -> dict:
    """Run pipeline and render overlay video + return summary stats."""
    frames = load_video_gray(video_path)
    prep, noise_std = preprocess_video(frames, cfg["preprocess"])
    detector = make_detector(cfg["detector"])
    detections = [detector(prep[t], noise_std[t]) for t in range(prep.shape[0])]
    tracks = track_detections(detections, cfg["tracker"])
    det_to_tid = _index_tracks(tracks, detections)

    gt_xy = None
    if gt_path is not None and gt_path.exists():
        gt_xy = np.load(gt_path)["xy"]
    match_radius = float(cfg["gt_eval"]["match_radius_px"])

    n_frames, h, w = frames.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = float(cfg["camera"]["fps"])
    writer, codec_used = _open_writer(out_path, fps, (w, h))

    total_tp = total_fp = total_fn = 0
    # Track segment lookup per frame: precompute points up to frame t
    track_by_frame: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_frames)]
    for tr in tracks:
        f_arr = np.asarray(tr.frames)
        xy_arr = np.asarray(tr.xy)
        for t in range(int(f_arr[0]), min(n_frames, int(f_arr[-1]) + int(cfg["tracker"]["max_gap"]) + 1)):
            sel = (f_arr <= t) & (f_arr >= t - tail_len + 1)
            if sel.sum() >= 2:
                track_by_frame[t].append((tr.id, xy_arr[sel]))

    # Normalize display scaling safely for 8-bit or 16-bit stacks
    disp_max = float(np.percentile(frames, 99.8)) if frames.max() > 255.0 else 255.0
    disp_max = max(disp_max, 1.0)

    for t in range(n_frames):
        gray8 = np.clip(frames[t] * (255.0 / disp_max), 0.0, 255.0).astype(np.uint8)
        canvas = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

        # 1. Draw 15-frame trajectory tails
        for tid, seg in track_by_frame[t]:
            col = _track_color(tid)
            pts_i = np.round(seg).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts_i], False, col, 1, lineType=cv2.LINE_AA)

        # 2. Match against GT if available
        pts = np.asarray(detections[t].points)
        if gt_xy is not None:
            matched_det, matched_gt, gt_valid = _match_frame(pts, gt_xy[t], match_radius)
            tp = int(matched_det.sum())
            fp = int((~matched_det).sum())
            fn = int((~matched_gt).sum())
            total_tp += tp
            total_fp += fp
            total_fn += fn

            # Draw missed GT (FN) as yellow dashed/hollow markers
            for j in np.where(~matched_gt)[0]:
                gx, gy = int(round(gt_valid[j, 0])), int(round(gt_valid[j, 1]))
                cv2.circle(canvas, (gx, gy), 7, (0, 230, 255), 1, lineType=cv2.LINE_AA)
                cv2.drawMarker(canvas, (gx, gy), (0, 230, 255),
                               cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
        else:
            matched_det = np.ones(len(pts), dtype=bool)
            tp = len(pts)
            fp = fn = 0

        # 3. Draw detections & track IDs
        for i, (px, py) in enumerate(pts):
            ix, iy = int(round(float(px))), int(round(float(py)))
            tid = det_to_tid.get((t, i))
            if gt_xy is not None and not matched_det[i]:
                # False positive: red circle
                color = (40, 50, 240)
            elif tid is not None:
                color = _track_color(tid)
            else:
                # Unlinked true detection
                color = (0, 200, 255)
            cv2.circle(canvas, (ix, iy), 5, color, 1, lineType=cv2.LINE_AA)
            if tid is not None:
                cv2.putText(
                    canvas, str(tid), (ix + 6, iy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
                )

        # 4. HUD banner (frame, detections, FP/FN counters)
        cv2.rectangle(canvas, (6, 6), (w - 6, 48), (18, 18, 18), -1)
        cv2.rectangle(canvas, (6, 6), (w - 6, 48), (90, 90, 90), 1)
        hud1 = f"Frame {t:03d}/{n_frames - 1:03d} | Det: {len(pts):2d} | Tracks: {len(tracks)}"
        if gt_xy is not None:
            hud2 = (
                f"Frame TP:{tp:2d} FP:{fp:2d} FN:{fn:2d}  |  "
                f"Cumul TP:{total_tp} FP:{total_fp} FN:{total_fn}  "
                f"(Red=FP, YellowX=FN)"
            )
        else:
            hud2 = "GT not provided (circles=detections, numbers=track ID)"
        cv2.putText(canvas, hud1, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud2, (14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (170, 225, 255), 1, cv2.LINE_AA)

        writer.write(canvas)

    writer.release()
    return {
        "codec": codec_used,
        "frames": n_frames,
        "tracks": len(tracks),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--video", default=None, help="override paths.video")
    ap.add_argument("--out", default="debug_out_ag/tracks_demo.mp4", help="output mp4 path")
    ap.add_argument("--tail", type=int, default=15, help="track tail length in frames")
    args = ap.parse_args()

    cfg = load_config(args.config)
    video = Path(args.video) if args.video else resolve_path(cfg["paths"]["video"])
    out_path = resolve_path(args.out)
    gt_key = cfg["paths"].get("gt_file")
    gt_path = resolve_path(gt_key) if gt_key else None

    stats = render_demo(cfg, video, out_path, tail_len=int(args.tail), gt_path=gt_path)
    print(
        f"[render_overlay] saved {out_path} (codec={stats['codec']}, "
        f"frames={stats['frames']}, tracks={stats['tracks']}, "
        f"TP={stats['tp']} FP={stats['fp']} FN={stats['fn']})"
    )


if __name__ == "__main__":
    main()
