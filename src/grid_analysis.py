"""Spatial gridding of track velocity samples + circular statistics per node.

For each grid node: median speed, speed SD, mean direction (circular mean),
direction concentration R and circular SD (bimodal counter-flows on different
Z depths show up as low R / high circular SD), plus full angular samples for
rose diagrams.
"""
from __future__ import annotations

import numpy as np

STAT_KEYS = ("speed_med", "speed_sd", "angle", "R", "dir_sd", "count")


def make_grid_nodes(shape_hw: tuple[int, int], step: int) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centered node coordinates: (xs, ys) in px."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    step = max(4, int(step))
    xs = np.arange(step // 2, w, step, dtype=np.float64)
    ys = np.arange(step // 2, h, step, dtype=np.float64)
    return xs, ys


def analyze_grid(
    samples: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    sample_radius: float,
    min_samples: int,
) -> dict:
    """samples (M, 4): x, y, vx, vy (px, px/s). -> {"stats", "node_samples"}."""
    stats = {k: np.full((len(ys), len(xs)), np.nan) for k in STAT_KEYS}
    node_samples: dict[tuple[int, int], np.ndarray] = {}
    if len(samples):
        pts = samples[:, :2]
        r2 = float(sample_radius) ** 2
        for iy, gy in enumerate(ys):
            for ix, gx in enumerate(xs):
                m = (pts[:, 0] - gx) ** 2 + (pts[:, 1] - gy) ** 2 <= r2
                n = int(m.sum())
                if n < int(min_samples):
                    continue
                vx = samples[m, 2]
                vy = samples[m, 3]
                speed = np.hypot(vx, vy)
                ang = np.arctan2(vy, vx)  # image frame: y points down
                c_mean = float(np.mean(np.cos(ang)))
                s_mean = float(np.mean(np.sin(ang)))
                r_len = float(np.hypot(c_mean, s_mean))
                stats["speed_med"][iy, ix] = float(np.median(speed))
                stats["speed_sd"][iy, ix] = float(np.std(speed))
                stats["angle"][iy, ix] = float(np.arctan2(s_mean, c_mean))
                stats["R"][iy, ix] = r_len
                # circular SD; ~0 = coherent direction, ~pi = fully mixed
                stats["dir_sd"][iy, ix] = float(np.sqrt(-2.0 * np.log(max(r_len, 1e-9))))
                stats["count"][iy, ix] = n
                node_samples[(iy, ix)] = samples[m]
    return {"stats": stats, "node_samples": node_samples}


def pick_rose_nodes(result: dict, xs: np.ndarray, ys: np.ndarray, n_nodes: int = 4) -> list[dict]:
    """Choose characteristic nodes for rose diagrams: strongest flow, most
    heterogeneous direction, densest sampling, frame-center node."""
    stats = result["stats"]
    valid = np.argwhere(~np.isnan(stats["speed_med"]))
    if len(valid) == 0:
        return []
    picks: list[tuple[int, int]] = []

    def take(iy: int, ix: int) -> None:
        if (iy, ix) not in picks:
            picks.append((int(iy), int(ix)))

    def best(key: str) -> None:
        vals = stats[key]
        iy, ix = np.unravel_index(int(np.nanargmax(vals)), vals.shape)
        take(iy, ix)

    best("speed_med")
    best("dir_sd")
    best("count")
    cy, cx = (len(ys) - 1) / 2.0, (len(xs) - 1) / 2.0
    d, iy_c, ix_c = min(
        ((iy - cy) ** 2 + (ix - cx) ** 2, iy, ix) for iy, ix in valid
    )
    take(iy_c, ix_c)
    return [
        {
            "iy": iy,
            "ix": ix,
            "gx": float(xs[ix]),
            "gy": float(ys[iy]),
            "samples": result["node_samples"][(iy, ix)],
        }
        for iy, ix in picks[:n_nodes]
    ]
