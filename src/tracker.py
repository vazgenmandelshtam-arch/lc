"""Frame-to-frame particle linking (Hungarian assignment with radius gating,
gap closing) and sliding time windows (~300 ms) for velocity sampling."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6  # sentinel cost for gated-out pairs


class Track:
    def __init__(self, track_id: int):
        self.id = track_id
        self.frames: list[int] = []
        self.xy: list[tuple[float, float]] = []

    def add(self, frame: int, x: float, y: float) -> None:
        self.frames.append(frame)
        self.xy.append((float(x), float(y)))

    def __len__(self) -> int:
        return len(self.frames)


def track_detections(detections, cfg: dict) -> list[Track]:
    """Link per-frame detections (sequence of Detection) into tracks.

    Per transition the assignment cost is the euclidean distance between a
    track's last position and each detection; pairs beyond search_radius are
    gated out. Tracks unmatched for more than max_gap frames are closed.
    """
    search_radius = float(cfg["search_radius"])
    max_gap = int(cfg["max_gap"])
    min_len = int(cfg["min_track_length"])

    active: list[dict] = []       # {"track": Track, "pos": (x, y), "miss": int}
    finished: list[Track] = []
    next_id = 0

    for t, det in enumerate(detections):
        pts = np.asarray(det.points, dtype=np.float64)
        n_d = len(pts)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if active and n_d:
            last = np.array([a["pos"] for a in active])                     # (K, 2)
            cost = np.linalg.norm(last[:, None, :] - pts[None, :, :], axis=2)
            cost[cost > search_radius] = _BIG
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < _BIG:
                    tr = active[r]["track"]
                    tr.add(t, pts[c, 0], pts[c, 1])
                    active[r]["pos"] = (pts[c, 0], pts[c, 1])
                    active[r]["miss"] = 0
                    matched_tracks.add(r)
                    matched_dets.add(c)

        survivors: list[dict] = []
        for k, a in enumerate(active):
            if k in matched_tracks:
                survivors.append(a)
            else:
                a["miss"] += 1
                if a["miss"] > max_gap:
                    finished.append(a["track"])
                else:
                    survivors.append(a)
        active = survivors

        for c in range(n_d):
            if c not in matched_dets:
                tr = Track(next_id)
                next_id += 1
                tr.add(t, pts[c, 0], pts[c, 1])
                active.append({"track": tr, "pos": (pts[c, 0], pts[c, 1]), "miss": 0})

    finished.extend(a["track"] for a in active)
    return [tr for tr in finished if len(tr) >= min_len]


def make_windows(n_frames: int, length: int, stride: int) -> list[tuple[int, int]]:
    """Sliding windows [start, stop). The tail of the video is always covered."""
    length, stride = max(2, int(length)), max(1, int(stride))
    if n_frames <= length:
        return [(0, n_frames)]
    starts = list(range(0, n_frames - length + 1, stride))
    if starts[-1] != n_frames - length:
        starts.append(n_frames - length)
    return [(s, s + length) for s in starts]


def window_velocity_samples(
    tracks: list[Track],
    windows: list[tuple[int, int]],
    fps: float,
    min_coverage: float = 0.75,
) -> np.ndarray:
    """One velocity sample per track per window -> (M, 4): x, y, vx, vy.

    Displacement is taken between the window's first and last frames (so
    position jitter averages out), divided by the elapsed time -> px/s. The
    sample is placed at the track's mid-point inside the window. Tracks must
    span the whole window (endpoints present, >= min_coverage of frames).
    """
    out: list[tuple[float, float, float, float]] = []
    for a, b in windows:
        span = b - a
        need = max(2, int(min_coverage * span))
        min_span = max(1, need - 1)
        for tr in tracks:
            frames = np.asarray(tr.frames)
            sel = (frames >= a) & (frames < b)
            if int(sel.sum()) < need:
                continue
            f = frames[sel]
            if int(f[-1] - f[0]) < min_span:
                continue
            dt = float(f[-1] - f[0]) / float(fps)
            if dt <= 0:
                continue
            xy = np.asarray(tr.xy)[sel]
            x0, y0 = xy[0]
            x1, y1 = xy[-1]
            out.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / dt, (y1 - y0) / dt))
    if not out:
        return np.zeros((0, 4), np.float64)
    return np.asarray(out, np.float64)
