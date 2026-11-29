"""Static figure rendering: track overlays, flow-map panels, rose diagrams,
calibration collage, GT comparison. All output goes to debug_out/ (PNG).

Color roles (fixed, never cycled):
  magnitude  -> viridis (sequential, colorblind-safe)
  direction  -> twilight_shifted (perceptually uniform cyclic; no rainbow)
  tracks     -> blue, detections -> orange, ground truth -> green (accents)
Directions are stored in the image frame (y down) and flipped (y up) for
display, so arrows and roses match what the eye sees in the frame.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#1A1A1A"
MUTED = "#666666"
TRACK = "#1971C2"
DETECTION = "#E8590C"
GT = "#2F9E44"
BAD = "#DDDDDD"  # nodes without data

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": "#999999",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _cmap(name: str):
    try:
        cm = matplotlib.colormaps[name].copy()
    except AttributeError:  # older matplotlib
        cm = plt.get_cmap(name).copy()
    cm.set_bad(BAD)
    return cm


def _heat(fig, ax, data, xs, ys, cmap_name, vmin=None, vmax=None, cbar_label=""):
    """Masked pcolormesh in image orientation (y down), equal aspect."""
    masked = np.ma.masked_invalid(data)
    im = ax.pcolormesh(xs, ys, masked, cmap=_cmap(cmap_name),
                       shading="nearest", vmin=vmin, vmax=vmax)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label(cbar_label)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x, px")
    ax.set_ylabel("y, px")
    return cb


def _quiver(fig, ax, xs, ys, angle, speed=None, color=INK, unit=False):
    """Arrows at valid nodes; directions flipped to display frame (y up)."""
    valid = ~np.isnan(angle)
    if speed is None:
        speed = np.ones_like(angle)
    if not valid.any():
        return
    X = np.repeat(xs[None, :], len(ys), axis=0)
    Y = np.repeat(ys[:, None], len(xs), axis=1)
    u = np.cos(angle) * speed
    v = -np.sin(angle) * speed  # flip for display
    if unit:
        n = np.hypot(u, v)
        n[n == 0] = 1.0
        u, v = u / n, v / n
        ax.quiver(X[valid], Y[valid], u[valid], v[valid], color=color,
                  scale=25, scale_units="width", width=0.004,
                  angles="uv", pivot="mid")
    else:
        ax.quiver(X[valid], Y[valid], u[valid], v[valid], color=color,
                  width=0.004, angles="uv", pivot="mid")


def tracks_overlay(frames, detections, tracks, out_path, frame_idx=None):
    """Raw frame + all track polylines + detections of one frame."""
    mid = frame_idx if frame_idx is not None else len(frames) // 2
    n_det = len(detections[mid].points) if detections[mid] is not None else 0
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    ax.imshow(frames[mid], cmap="gray", interpolation="nearest")
    for tr in tracks:
        xy = np.asarray(tr.xy)
        if len(xy) >= 2:
            ax.plot(xy[:, 0], xy[:, 1], color=TRACK, lw=0.9, alpha=0.7)
    det = detections[mid].points if n_det else np.zeros((0, 2))
    if len(det):
        ax.scatter(det[:, 0], det[:, 1], s=16, facecolors="none",
                   edgecolors=DETECTION, linewidths=0.9)
    handles = [
        Line2D([], [], color=TRACK, lw=1.2, label=f"tracks: {len(tracks)}"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=DETECTION,
               label=f"detections, frame {mid}: {n_det}"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9, fontsize=8)
    ax.set_title(f"Particle tracks overlay - frame {mid}/{len(frames) - 1}")
    ax.set_axis_off()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def flow_maps(result, xs, ys, rose_nodes, out_path, um_per_px, fps, window, step):
    """2x2 maps (avg velocity, velocity SD, avg direction, direction SD)
    + a row of rose diagrams for the characteristic nodes."""
    stats = result["stats"]
    fig = plt.figure(figsize=(14, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 0.85])

    speed = stats["speed_med"] * um_per_px
    speed_sd = stats["speed_sd"] * um_per_px
    angle = stats["angle"]
    dir_sd = stats["dir_sd"]

    ax = fig.add_subplot(gs[0, 0:2])
    _heat(fig, ax, speed, xs, ys, "viridis", cbar_label="median speed, um/s")
    _quiver(fig, ax, xs, ys, angle, speed=np.nan_to_num(stats["speed_med"] * um_per_px))
    ax.set_title("Average velocity (median)")

    ax = fig.add_subplot(gs[0, 2:4])
    _heat(fig, ax, speed_sd, xs, ys, "viridis", cbar_label="speed SD, um/s")
    ax.set_title("Velocity SD")

    ax = fig.add_subplot(gs[1, 0:2])
    disp_angle = -angle  # flip image y -> display y up to match arrows/roses
    ang_turns = (((disp_angle + np.pi) / (2.0 * np.pi)) % 1.0) - 0.5  # [-0.5, 0.5)
    cb = _heat(fig, ax, ang_turns, xs, ys, "twilight_shifted",
               vmin=-0.5, vmax=0.5, cbar_label="direction")
    cb.set_ticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    cb.set_ticklabels(["-pi", "-pi/2", "0", "pi/2", "pi"])
    _quiver(fig, ax, xs, ys, angle, unit=True)
    ax.set_title("Average direction (circ. mean)")

    ax = fig.add_subplot(gs[1, 2:4])
    _heat(fig, ax, dir_sd, xs, ys, "viridis", vmin=0.0, vmax=np.pi,
          cbar_label="circ. SD, rad")
    ax.set_title("Direction SD (0 = coherent, pi = mixed)")

    # --- rose diagrams -----------------------------------------------------
    for k in range(4):
        axr = fig.add_subplot(gs[2, k], projection="polar")
        if k >= len(rose_nodes):
            axr.text(0.5, 0.5, "no node", ha="center", va="center",
                     transform=axr.transAxes, color=MUTED)
            axr.set_axis_off()
            continue
        node = rose_nodes[k]
        smp = node["samples"]
        vx, vy = smp[:, 2], smp[:, 3]
        disp_ang = np.mod(np.arctan2(-vy, vx), 2.0 * np.pi)  # flipped for display
        weights = np.hypot(vx, vy) * um_per_px
        counts, edges = np.histogram(disp_ang, bins=16, range=(0.0, 2.0 * np.pi),
                                     weights=weights)
        centers = 0.5 * (edges[:-1] + edges[1:])
        axr.bar(centers, counts, width=(2.0 * np.pi / 16.0) * 0.92,
                color=TRACK, alpha=0.85, edgecolor="white", linewidth=0.5)
        axr.set_theta_zero_location("E")
        axr.set_theta_direction(1)
        axr.set_rlabel_position(112)  # keep radial labels off the 0/90 bars
        axr.set_title(f"rose ({node['gx']:.0f}, {node['gy']:.0f}) px, n={len(smp)}",
                      fontsize=9, pad=10)
        axr.tick_params(labelsize=6)

    fig.suptitle(
        f"Flow maps - grid step {step} px, window {window} frames @ {fps:g} fps, "
        f"valid nodes {int(np.sum(~np.isnan(stats['speed_med'])))}/{stats['speed_med'].size} "
        f"(y flipped for display; gray = no data)",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def calibration_grid(raw_frame, results, out_path, video_name, frame_idx):
    """3x3 collage: detection variants over the raw frame. results rows=SNR, cols=top-hat."""
    n = len(results)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 10.5), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for ax, r in zip(axes.ravel(), results):
        ax.imshow(raw_frame, cmap="gray", interpolation="nearest")
        pts = r["points"]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=12, facecolors="none",
                       edgecolors=DETECTION, linewidths=0.8)
        ax.set_title(f"SNR>={r['snr']:g} | top-hat r={r['radius']} -> N={len(pts)}",
                     fontsize=9)
        ax.set_axis_off()
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    fig.suptitle(f"Calibration grid - {video_name}, frame {frame_idx}", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def gt_compare(frame, det_pts, gt_pts, out_path, frame_idx, metrics):
    """GT circles (green) vs detections (orange crosses) on one frame."""
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    ax.imshow(frame, cmap="gray", interpolation="nearest")
    gt_pts = np.asarray(gt_pts)
    valid = ~np.isnan(gt_pts[:, 0])
    ax.scatter(gt_pts[valid, 0], gt_pts[valid, 1], s=70, facecolors="none",
               edgecolors=GT, linewidths=1.0,
               label=f"GT particles: {int(valid.sum())}")
    det_pts = np.asarray(det_pts)
    if len(det_pts):
        ax.scatter(det_pts[:, 0], det_pts[:, 1], s=14, marker="x",
                   color=DETECTION, linewidths=1.0,
                   label=f"detections: {len(det_pts)}")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
    ax.set_title(
        f"GT vs detections - frame {frame_idx} | "
        f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} "
        f"RMSE={metrics['rmse_px']:.2f} px"
    )
    ax.set_axis_off()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
