"""
tracking.py — Time-aware multi-person active-walker isolation for COCO-17 or Halpe-26 poses.

Filters out stationary clinical staff standing at corridor edges (~13-15% of trials)
by associating detections via torso centroid in continuous time (seconds) and scoring
tracks by translational/depth motion energy + central walkway occupancy.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def track_active_walker_timed(
    timestamps_sec: np.ndarray,
    frame_dets: List[np.ndarray],
    frame_bboxes: Optional[List[np.ndarray]],
    view: str,
    frame_w: int = 1280,
    frame_h: int = 720,
    score_thr: float = 0.25,
    max_gap_sec: float = 0.65,
    y_is_top_down: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Isolate the single active walking participant from per-frame multi-person detections.

    Args:
      timestamps_sec: (K,) float64 array of physical timestamps (seconds)
      frame_dets:     list of K arrays, each (N_k, J, 3) = [x, y, score], J in {17, 26}
      frame_bboxes:   optional list of K arrays, each (N_k, 4) = [x1, y1, x2, y2]
      view:           "s" (side/sagittal) or "f" (front/coronal)
      score_thr:      keypoint confidence threshold for core torso validity
      y_is_top_down:  True if y=0 is image top (raw pixel coords); False if flipped y_up

    Returns:
      kpts_walker: (K, J, 3) float32 in the SAME coordinate convention as input
      bbox_walker: (K, 4) float32
      meta:        dict with tracking QC statistics
    """
    K = len(timestamps_sec)
    J = 26
    for arr in frame_dets:
        if arr is not None and arr.ndim == 3 and arr.shape[0] > 0:
            J = arr.shape[1]
            break

    if K == 0:
        return (
            np.zeros((0, J, 3), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            {"multi_ratio": 0.0, "valid_ratio": 0.0, "n_tracks": 0, "n_merged_walker_tracks": 0},
        )

    tracks: List[dict] = []
    multi_frames = 0

    for k in range(K):
        t_sec = float(timestamps_sec[k])
        arr = frame_dets[k]
        b_arr = frame_bboxes[k] if (frame_bboxes is not None and k < len(frame_bboxes)) else None
        if arr is None or arr.ndim != 3 or arr.shape[0] == 0:
            continue

        dets = []
        for n in range(arr.shape[0]):
            kp = arr[n]  # (J, 3)
            core = kp[[5, 6, 11, 12]]
            good = (core[:, 2] > score_thr) & (core[:, 0] > 1.0) & (core[:, 1] > 1.0)
            if int(np.sum(good)) < 2:
                continue
            cx = float(np.mean(core[good, 0]))
            cy = float(np.mean(core[good, 1]))

            upper = kp[[0, 5, 6]]
            lower = kp[[13, 14, 15, 16]]
            low_good = (lower[:, 2] > score_thr * 0.7) & (lower[:, 1] > 1.0)
            up_good = (upper[:, 2] > score_thr * 0.7) & (upper[:, 1] > 1.0)
            if y_is_top_down:
                top_y = float(np.min(upper[up_good, 1])) if np.any(up_good) else cy - 60.0
                bot_y = float(np.max(lower[low_good, 1])) if np.any(low_good) else cy + 100.0
                bh = max(bot_y - top_y, 30.0)
            else:
                top_y = float(np.max(upper[up_good, 1])) if np.any(up_good) else cy + 60.0
                bot_y = float(np.min(lower[low_good, 1])) if np.any(low_good) else cy - 100.0
                bh = max(top_y - bot_y, 30.0)

            bb = b_arr[n].astype(np.float32) if (b_arr is not None and n < len(b_arr)) else np.zeros(4, dtype=np.float32)
            dets.append((cx, cy, bh, kp.astype(np.float32), bb))

        if len(dets) >= 2:
            multi_frames += 1
        if not dets:
            continue

        active_ids = [idx for idx, tr in enumerate(tracks) if 0.0 < (t_sec - tr["last_t"]) <= max_gap_sec]
        used_tracks = set()
        used_dets = set()

        if active_ids:
            pairs = []
            for di, (cx, cy, bh, _, _) in enumerate(dets):
                for ti in active_ids:
                    tr = tracks[ti]
                    dt = max(t_sec - tr["last_t"], 1e-3)
                    dist = math.hypot(cx - tr["last_cx"], cy - tr["last_cy"])
                    # 110 px base + 360 px/s velocity budget (matches 110 + 12*dt_frames at 30fps)
                    if dist <= 110.0 + 360.0 * dt:
                        pairs.append((dist, di, ti))
            pairs.sort()
            for dist, di, ti in pairs:
                if di in used_dets or ti in used_tracks:
                    continue
                used_dets.add(di)
                used_tracks.add(ti)
                cx, cy, bh, kp, bb = dets[di]
                tr = tracks[ti]
                tr["k_idx"].append(k)
                tr["t_sec"].append(t_sec)
                tr["kpts"].append(kp)
                tr["bboxes"].append(bb)
                tr["cx"].append(cx)
                tr["cy"].append(cy)
                tr["bh"].append(bh)
                tr["last_t"] = t_sec
                tr["last_cx"] = cx
                tr["last_cy"] = cy

        for di, (cx, cy, bh, kp, bb) in enumerate(dets):
            if di not in used_dets:
                tracks.append({
                    "k_idx": [k], "t_sec": [t_sec], "kpts": [kp], "bboxes": [bb],
                    "cx": [cx], "cy": [cy], "bh": [bh],
                    "last_t": t_sec, "last_cx": cx, "last_cy": cy,
                })

    if not tracks:
        return (
            np.zeros((K, J, 3), dtype=np.float32),
            np.zeros((K, 4), dtype=np.float32),
            {"multi_ratio": round(multi_frames / max(1, K), 4), "valid_ratio": 0.0, "n_tracks": 0, "n_merged_walker_tracks": 0},
        )

    scored = []
    for idx, tr in enumerate(tracks):
        n_f = len(tr["k_idx"])
        dur = tr["t_sec"][-1] - tr["t_sec"][0] if n_f >= 2 else 0.0
        if n_f < 5 or dur < 0.4:
            continue
        cxs = np.array(tr["cx"], dtype=np.float64)
        bhs = np.array(tr["bh"], dtype=np.float64)
        ts = np.array(tr["t_sec"], dtype=np.float64)
        x_span = float(np.percentile(cxs, 95) - np.percentile(cxs, 5))
        h_span = float(np.percentile(bhs, 95) - np.percentile(bhs, 5))
        dt_arr = np.maximum(np.diff(ts), 0.03)
        vx_med = float(np.mean(np.abs(np.diff(cxs)) / dt_arr)) if n_f > 2 else 0.0  # px/sec

        if view == "s":
            in_walkway = float(np.mean((cxs >= 0.078 * frame_w) & (cxs <= 0.875 * frame_w)))
            motion_score = (x_span + 1.35 * vx_med) * (0.2 + 0.8 * in_walkway) * math.sqrt(dur)
        else:
            in_walkway = float(np.mean((cxs >= 0.172 * frame_w) & (cxs <= 0.828 * frame_w)))
            motion_score = (3.5 * h_span + x_span + 1.0 * vx_med) * (0.2 + 0.8 * in_walkway) * math.sqrt(dur)
        scored.append((motion_score, x_span, h_span, n_f, idx))

    if not scored:
        best_idx = max(range(len(tracks)), key=lambda i: len(tracks[i]["k_idx"]))
        chosen_ids = [best_idx]
    else:
        scored.sort(reverse=True)
        top_score = scored[0][0]
        chosen_ids = []
        occupied = np.zeros(K, dtype=bool)
        for sc, xsp, hsp, nf, idx in scored:
            is_moving = (xsp >= 120.0) if view == "s" else (hsp >= 25.0 or xsp >= 80.0)
            if not chosen_ids:
                chosen_ids.append(idx)
                occupied[tracks[idx]["k_idx"]] = True
            elif is_moving and sc >= 0.15 * top_score:
                ks = np.array(tracks[idx]["k_idx"])
                overlap = float(np.mean(occupied[ks]))
                if overlap < 0.15:
                    chosen_ids.append(idx)
                    occupied[ks] = True

    kpts = np.zeros((K, J, 3), dtype=np.float32)
    bboxes = np.zeros((K, 4), dtype=np.float32)
    filled = np.zeros(K, dtype=bool)
    for idx in chosen_ids:
        tr = tracks[idx]
        for k_i, kp, bb in zip(tr["k_idx"], tr["kpts"], tr["bboxes"]):
            if not filled[k_i]:
                kpts[k_i] = kp
                bboxes[k_i] = bb
                filled[k_i] = True

    # Smoothly interpolate short time gaps (<= 0.4s) per joint
    for j in range(J):
        valid_j = (kpts[:, j, 2] > score_thr) & (kpts[:, j, 0] > 1.0) & (kpts[:, j, 1] > 1.0)
        if int(np.sum(valid_j)) < 5:
            continue
        v_idx = np.where(valid_j)[0]
        for a, b in zip(v_idx[:-1], v_idx[1:]):
            dt_gap = float(timestamps_sec[b] - timestamps_sec[a])
            if (b - a) > 1 and dt_gap <= 0.45:
                t_gap = timestamps_sec[a + 1:b]
                for c in range(3):
                    kpts[a + 1:b, j, c] = np.interp(
                        t_gap,
                        [timestamps_sec[a], timestamps_sec[b]],
                        [kpts[a, j, c], kpts[b, j, c]],
                    )

    meta = {
        "multi_ratio": round(multi_frames / max(1, K), 4),
        "valid_ratio": round(float(np.mean(filled)), 4),
        "n_tracks": len(tracks),
        "n_merged_walker_tracks": len(chosen_ids),
    }
    return kpts, bboxes, meta
