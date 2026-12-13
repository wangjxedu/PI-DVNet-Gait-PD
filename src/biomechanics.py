"""
biomechanics.py — Uniform 10.0 Hz PCHIP resampling, 3.5 Hz zero-phase Butterworth filtering,
10-segment CoM-ZMP dynamics, dual-view gait kinematics, and Halpe-26 foot micro-kinematics.

Design principles:
  1. Exact timestamp harmonization: irregular sensor-refresh samples `(t_k, kpts_k)` are
     PCHIP-resampled onto a strict uniform 10.0 Hz grid (dt = 0.100 s), completely
     eliminating the ~9.5 fps held-frame vs true-30 fps batch confounder.
  2. Zero-phase 4th-order Butterworth low-pass filtering (fc = 3.5 Hz at fs = 10.0 Hz)
     precedes all velocity / acceleration / jerk / ZMP differentiations.
  3. Supports BOTH COCO-17 compatible mode (for apples-to-apples YOLOv8n vs RTMPose comparisons)
     and Halpe-26 enriched mode (true foot floor + toe clearance + foot pitch).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter

FS_UNIFORM = 10.0
FC_LOWPASS = 3.5
B_LP, A_LP = butter(4, FC_LOWPASS / (FS_UNIFORM / 2.0), btype="low")

# 10-segment Winter/Dempster anatomical mass fractions (symmetric L/R):
# [head, L_uarm, R_uarm, L_farm, R_farm, trunk, L_thigh, R_thigh, L_calf, R_calf]
SEG_WEIGHTS = np.array([0.080, 0.027, 0.027, 0.023, 0.023, 0.470, 0.111, 0.111, 0.064, 0.064], dtype=np.float64)


def lp_filter_10hz(y: np.ndarray) -> np.ndarray:
    if len(y) < 16:
        return y.copy()
    return filtfilt(B_LP, A_LP, y, padlen=min(15, len(y) - 1))


def safe_savgol(y: np.ndarray, win: int, poly: int = 2) -> np.ndarray:
    n = len(y)
    if n < 5:
        return y.copy()
    w = min(win, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return y.copy()
    return savgol_filter(y, w, poly)


def joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at vertex b formed by points a-b-c in degrees."""
    v1 = a - b
    v2 = c - b
    dot = np.sum(v1 * v2, axis=-1)
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos_t = np.clip(dot / (n1 * n2 + 1e-8), -1.0, 1.0)
    return np.degrees(np.arccos(cos_t))


def resample_kpts_to_uniform_grid(
    t_src: np.ndarray,
    kpts_src: np.ndarray,
    t_grid: np.ndarray,
    score_thr: float = 0.25,
    frame_h: int = 720,
    y_is_top_down: bool = True,
    apply_lowpass: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample irregular `(t_src, kpts_src)` onto strict uniform `t_grid` (e.g., 10.0 Hz)
    using shape-preserving PCHIP interpolation + optional 3.5 Hz Butterworth low-pass.

    Converts y into physical bottom-up coordinates (`y_up = frame_h - y_img`) when
    `y_is_top_down=True`.

    Returns:
      xy_grid:   (T, J, 2) float64 in bottom-up pixel coords [x, y_up]
      conf_grid: (T, J) float64 interpolated confidence scores
    """
    T = len(t_grid)
    J = kpts_src.shape[1]
    xy_grid = np.zeros((T, J, 2), dtype=np.float64)
    conf_grid = np.zeros((T, J), dtype=np.float64)

    for j in range(J):
        x_raw = kpts_src[:, j, 0].astype(np.float64)
        y_raw = kpts_src[:, j, 1].astype(np.float64)
        c_raw = kpts_src[:, j, 2].astype(np.float64)
        if y_is_top_down:
            y_up = float(frame_h) - y_raw
            valid = (c_raw > score_thr) & (x_raw > 1.0) & (y_raw > 1.0) & (y_raw < frame_h - 1.0)
        else:
            y_up = y_raw
            valid = (c_raw > score_thr) & (x_raw > 1.0) & (y_raw > 1.0)

        # Ensure strictly increasing timestamps for PchipInterpolator
        if int(np.sum(valid)) >= 6:
            tv = t_src[valid]
            xv = x_raw[valid]
            yv = y_up[valid]
            cv = c_raw[valid]
            # Deduplicate any identical timestamps just in case
            _, uniq_idx = np.unique(tv, return_index=True)
            tv, xv, yv, cv = tv[uniq_idx], xv[uniq_idx], yv[uniq_idx], cv[uniq_idx]
            if len(tv) >= 4:
                t_clamped = np.clip(t_grid, tv[0], tv[-1])
                xg = PchipInterpolator(tv, xv)(t_clamped)
                yg = PchipInterpolator(tv, yv)(t_clamped)
                cg = np.interp(t_grid, t_src, c_raw, left=0.0, right=0.0)
                if apply_lowpass:
                    xg = lp_filter_10hz(xg)
                    yg = lp_filter_10hz(yg)
                xy_grid[:, j, 0] = xg
                xy_grid[:, j, 1] = yg
                conf_grid[:, j] = cg

    return xy_grid, conf_grid


def compute_10seg_com_zmp(
    xy_10: np.ndarray,
    conf_10: np.ndarray,
    height_m: float = 1.65,
    score_thr: float = 0.25,
    use_halpe26_floor: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 10-segment CoM, dynamic 2D ZMP, body height (px), and validity mask at 10.0 Hz.

    Expects `xy_10` of shape (T, J, 2) with J >= 17 in bottom-up pixel coords (already low-passed).
    Returns:
      com_xy:  (T, 2)
      zmp_x:   (T,)
      h_body:  (T,)
      segs:    (T, 10, 2)
      valid:   (T,) bool
    """
    # Select canonical 13 body joints (identical indices in COCO-17 and Halpe-26)
    # [0:nose, 5:L_sh, 6:R_sh, 7:L_elb, 8:R_elb, 9:L_wri, 10:R_wri,
    #  11:L_hip, 12:R_hip, 13:L_knee, 14:R_knee, 15:L_ank, 16:R_ank]
    j13 = xy_10[:, [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], :]
    c13 = conf_10[:, [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]

    head = np.stack([(j13[:, 1, 0] + j13[:, 2, 0]) / 2.0, j13[:, 0, 1]], axis=1)
    l_uarm = 0.5 * (j13[:, 1] + j13[:, 3])
    r_uarm = 0.5 * (j13[:, 2] + j13[:, 4])
    l_farm = 0.5 * (j13[:, 3] + j13[:, 5])
    r_farm = 0.5 * (j13[:, 4] + j13[:, 6])
    trunk = 0.25 * (j13[:, 1] + j13[:, 2] + j13[:, 7] + j13[:, 8])
    l_thigh = 0.5 * (j13[:, 7] + j13[:, 9])
    r_thigh = 0.5 * (j13[:, 8] + j13[:, 10])
    l_calf = 0.5 * (j13[:, 9] + j13[:, 11])
    r_calf = 0.5 * (j13[:, 10] + j13[:, 12])

    segs = np.stack([head, l_uarm, r_uarm, l_farm, r_farm, trunk, l_thigh, r_thigh, l_calf, r_calf], axis=1)
    com_xy = np.tensordot(segs, SEG_WEIGHTS, axes=([1], [0]))

    if use_halpe26_floor and xy_10.shape[1] >= 26:
        # True foot-contact plane using heels (24,25) + big toes (20,21) + ankles (15,16)
        foot_ys = xy_10[:, [15, 16, 20, 21, 24, 25], 1]
        floor_y_t = np.min(foot_ys, axis=1)
        h_raw = j13[:, 0, 1] - np.minimum(j13[:, 11, 1], j13[:, 12, 1])
    else:
        floor_y_t = np.minimum(j13[:, 11, 1], j13[:, 12, 1])
        h_raw = j13[:, 0, 1] - floor_y_t

    h_body = lp_filter_10hz(np.clip(h_raw, 40.0, 700.0))

    dt = 1.0 / FS_UNIFORM
    vel = np.gradient(segs, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)

    px_per_m = h_body / max(height_m * 0.85, 0.8)
    g_px = 9.80665 * px_per_m

    z_seg = np.maximum(segs[:, :, 1] - floor_y_t[:, None], 0.0)
    x_seg = segs[:, :, 0]
    ax_seg = acc[:, :, 0]
    az_seg = acc[:, :, 1]

    fz = SEG_WEIGHTS[None, :] * (az_seg + g_px[:, None])
    denom = np.sum(fz, axis=1)
    denom = np.where(np.abs(denom) < 1e-3, np.sign(denom + 1e-6) * 1e-3, denom)
    num = np.sum(fz * x_seg - SEG_WEIGHTS[None, :] * ax_seg * z_seg, axis=1)
    zmp_x = num / denom

    zmp_diff = np.clip(com_xy[:, 0] - zmp_x, -1.5 * h_body, 1.5 * h_body)
    zmp_x = com_xy[:, 0] - zmp_diff

    valid = (np.mean(c13[:, [1, 2, 7, 8, 11, 12]] > score_thr, axis=1) >= 0.65) & (h_raw > 50.0)
    return com_xy, zmp_x, h_body, segs, valid


def segment_straight_passes_10hz(
    com_x_s: np.ndarray,
    h_body_s: np.ndarray,
    valid_s: np.ndarray,
) -> List[Tuple[int, int, int]]:
    """Detect steady straight-walking passes (start_idx, end_idx, direction_sign) at 10.0 Hz."""
    T = len(com_x_s)
    if T < 25:
        return []
    sx = safe_savgol(com_x_s, min(21, T if T % 2 == 1 else T - 1), 2)
    vx = np.gradient(sx, 1.0 / FS_UNIFORM) / np.maximum(h_body_s, 50.0)
    moving = (np.abs(vx) >= 0.15) & valid_s
    passes = []
    i = 0
    while i < T:
        if not moving[i]:
            i += 1
            continue
        sgn = 1 if vx[i] >= 0 else -1
        j = i + 1
        while j < T and moving[j] and (1 if vx[j] >= 0 else -1) == sgn:
            j += 1
        dur_f = j - i
        disp_bh = abs(sx[j - 1] - sx[i]) / max(float(np.median(h_body_s[i:j])), 50.0)
        if dur_f >= 15 and disp_bh >= 0.8:
            a = i + min(2, dur_f // 6)
            b = j - min(2, dur_f // 6)
            if b - a >= 12:
                passes.append((a, b, sgn))
        i = j
    return passes


def extract_pass_metrics_10hz(
    xy_s: np.ndarray,
    com_s: np.ndarray,
    zmp_s: np.ndarray,
    hb_s: np.ndarray,
    xy_f: np.ndarray,
    com_f: np.ndarray,
    zmp_f: np.ndarray,
    hb_f: np.ndarray,
    a: int,
    b: int,
    sgn: int,
    height_m: float = 1.65,
) -> Optional[Dict[str, float]]:
    """
    Extract core biomechanical & dynamic metrics on a single straight pass `[a:b]` at 10.0 Hz,
    including Halpe-26 foot metrics (MTC / toe clearance & foot pitch ROM) if J >= 26.
    """
    xs = xy_s[a:b].copy()
    cs, zs, hs = com_s[a:b].copy(), zmp_s[a:b].copy(), hb_s[a:b].copy()
    xf = xy_f[a:b].copy()
    cf, zf, hf = com_f[a:b].copy(), zmp_f[a:b].copy(), hb_f[a:b].copy()
    if float(np.median(hs)) < 50.0 or float(np.median(hf)) < 40.0:
        return None
    if sgn < 0:
        xs[:, :, 0] = 1280.0 - xs[:, :, 0]
        cs[:, 0] = 1280.0 - cs[:, 0]
        zs = 1280.0 - zs

    dt = 1.0 / FS_UNIFORM
    vx_s = np.gradient(cs[:, 0], dt) / hs
    ax_s = np.gradient(vx_s, dt)
    jx_s = np.gradient(ax_s, dt)

    # Ankle acceleration jitter (diagnostic of pose detector precision!)
    l_ank_x = xs[:, 15, 0] / hs
    r_ank_x = xs[:, 16, 0] / hs
    l_ank_y = xs[:, 15, 1] / hs
    r_ank_y = xs[:, 16, 1] / hs
    ank_acc_rms = float(0.5 * (
        np.sqrt(np.mean(np.gradient(np.gradient(l_ank_x, dt), dt) ** 2 + np.gradient(np.gradient(l_ank_y, dt), dt) ** 2))
        + np.sqrt(np.mean(np.gradient(np.gradient(r_ank_x, dt), dt) ** 2 + np.gradient(np.gradient(r_ank_y, dt), dt) ** 2))
    ))

    # Step length & cadence
    ank_dx = (xs[:, 15, 0] - xs[:, 16, 0]) / hs
    p_pos, _ = find_peaks(ank_dx, distance=3, prominence=0.05)
    p_neg, _ = find_peaks(-ank_dx, distance=3, prominence=0.05)
    evs = sorted([(p, abs(ank_dx[p])) for p in p_pos] + [(p, abs(ank_dx[p])) for p in p_neg])
    if len(evs) >= 2:
        st = np.diff([e[0] for e in evs]) / FS_UNIFORM
        vst = st[(st >= 0.25) & (st <= 1.5)]
        cadence_spm = float(60.0 / np.median(vst)) if len(vst) > 0 else np.nan
        step_len_bh = float(np.median([e[1] for e in evs]))
    else:
        cadence_spm = np.nan
        step_len_bh = np.nan

    # Arm swing
    hip_mid = 0.5 * (xs[:, 11] + xs[:, 12])
    lw_rel = (xs[:, 9, 0] - hip_mid[:, 0]) / hs
    rw_rel = (xs[:, 10, 0] - hip_mid[:, 0]) / hs
    arm_swing_bh = 0.5 * (
        float(np.percentile(lw_rel, 95) - np.percentile(lw_rel, 5))
        + float(np.percentile(rw_rel, 95) - np.percentile(rw_rel, 5))
    )

    # Trunk flexion
    sh_mid = 0.5 * (xs[:, 5] + xs[:, 6])
    trunk_vec = sh_mid - hip_mid
    trunk_flex_deg = float(np.median(np.degrees(np.arctan2(trunk_vec[:, 0], np.maximum(trunk_vec[:, 1], 1.0)))))

    # CoM-ZMP sagittal & coronal
    zmp_margin_s = (cs[:, 0] - zs) / hs
    zmp_margin_f = (cf[:, 0] - zf) / hf
    f_step_width = float(np.median(np.abs(xf[:, 15, 0] - xf[:, 16, 0]) / hf))

    out = {
        "pass_dur_sec": (b - a) / FS_UNIFORM,
        "walk_speed_bh": float(np.median(vx_s)),
        "walk_speed_mps": float(np.median(vx_s) * height_m * 0.85),
        "cadence_spm": cadence_spm,
        "step_len_bh": step_len_bh,
        "arm_swing_bh": arm_swing_bh,
        "trunk_flex_deg": trunk_flex_deg,
        "s_zmp_rms": float(np.sqrt(np.mean(zmp_margin_s ** 2))),
        "s_zmp_p95": float(np.percentile(np.abs(zmp_margin_s), 95)),
        "f_zmp_rms": float(np.sqrt(np.mean(zmp_margin_f ** 2))),
        "f_step_width_bh": f_step_width,
        "s_com_acc_rms": float(np.sqrt(np.mean(ax_s ** 2))),
        "s_com_jerk_rms": float(np.sqrt(np.mean(jx_s ** 2))),
        "s_ank_acc_rms": ank_acc_rms,
    }

    # Halpe-26 exclusive foot micro-kinematics (indices 20..25)
    if xs.shape[1] >= 26:
        floor_y = float(np.percentile(np.minimum(xs[:, 24, 1], xs[:, 25, 1]), 10))
        l_toe_clr = np.maximum(xs[:, 20, 1] - floor_y, 0.0) / hs
        r_toe_clr = np.maximum(xs[:, 21, 1] - floor_y, 0.0) / hs
        l_heel_clr = np.maximum(xs[:, 24, 1] - floor_y, 0.0) / hs
        r_heel_clr = np.maximum(xs[:, 25, 1] - floor_y, 0.0) / hs

        # Foot pitch angle (big_toe - heel relative to horizontal)
        l_fvec = xs[:, 20] - xs[:, 24]
        r_fvec = xs[:, 21] - xs[:, 25]
        l_pitch = np.degrees(np.arctan2(l_fvec[:, 1], np.maximum(np.abs(l_fvec[:, 0]), 2.0)))
        r_pitch = np.degrees(np.arctan2(r_fvec[:, 1], np.maximum(np.abs(r_fvec[:, 0]), 2.0)))
        # Foot length stability (CV of ||big_toe - heel|| / h_body)
        l_flen = np.linalg.norm(l_fvec, axis=1) / hs
        r_flen = np.linalg.norm(r_fvec, axis=1) / hs

        out.update({
            "toe_clearance_p95_bh": float(0.5 * (np.percentile(l_toe_clr, 95) + np.percentile(r_toe_clr, 95))),
            "heel_clearance_p95_bh": float(0.5 * (np.percentile(l_heel_clr, 95) + np.percentile(r_heel_clr, 95))),
            "foot_pitch_rom_deg": float(0.5 * (
                (np.percentile(l_pitch, 95) - np.percentile(l_pitch, 5))
                + (np.percentile(r_pitch, 95) - np.percentile(r_pitch, 5))
            )),
            "foot_len_bh": float(0.5 * (np.median(l_flen) + np.median(r_flen))),
            "foot_len_cv": float(0.5 * (
                np.std(l_flen) / (np.mean(l_flen) + 1e-6) + np.std(r_flen) / (np.mean(r_flen) + 1e-6)
            )),
        })

    return out
