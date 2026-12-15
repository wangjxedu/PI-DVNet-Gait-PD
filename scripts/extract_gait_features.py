#!/usr/bin/env python3
"""
Phase 3 Step 1: Full Dual-View Halpe-26 Synchronization & Biomechanical Feature Extraction
==========================================================================================
Processes all 3,298 matched 1-to-1 s/f pairs across the 6,606 extracted Halpe-26 .npz skeletons:
  1. Continuous-time pinhole projective-geometry auto-sync (`x_s(t+lag) ~ 1/h_f(t)`)
     with first-half vs second-half drift check.
  2. Exact physical timestamp PCHIP resampling onto strict uniform 10.0 Hz grid
     + 4th-order zero-phase Butterworth low-pass filter (fc = 3.5 Hz) -> eliminates
     the ~9.5 fps held-frame vs true-30 fps batch confounder completely.
  3. Extracts 6 clinical/biomechanical feature domains per straight-walking pass + turning intervals:
       (A) Spatiotemporal & Pace (speed, cadence, step length, step CV/asym)
       (B) Upper-Limb / Posture & Joint ROM (arm swing, Halpe-26 cervical/trunk flexion, knee/hip ROM)
       (C) Sagittal 10-Segment CoM-ZMP & Dynamic Derivatives (using Halpe-26 true foot floor)
       (D) Coronal Stability & Coupled 2D Dual-View CoM-ZMP (ellipse area, s-f dynamic coupling)
       (E) 180-deg Turning Dynamics (pause duration, min speed, turning CoM jerk)
       (F) Halpe-26 Exclusive Foot Micro-Kinematics & Hof Extrapolated CoM Margin of Stability (XCoM-MoS)
  4. Aggregates to pass-level and session-level (subject_id x medication_state) tables
     joined with frozen pd_v1_1 clinical metadata & 1:1 matched pair flags.

Outputs under: data/derived/video_gait_v2_rtmpose26/features/
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sync import projective_sync_timed
from src.biomechanics import (
    FS_UNIFORM,
    compute_10seg_com_zmp,
    joint_angle_deg,
    resample_kpts_to_uniform_grid,
    safe_savgol,
    segment_straight_passes_10hz,
)

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V1_DIR = DATA_ROOT / "derived" / "video_gait_v1"
V11_DIR = DATA_ROOT / "derived" / "pd_v1_1"
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
SKEL_DIR = V2_DIR / "skeletons"
OUT_DIR = V2_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None


def extract_rich_pass_features(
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
    height_m: float,
) -> Optional[Dict[str, float]]:
    """Extract all 6 biomechanical/dynamic domains on one straight pass [a:b] at 10.0 Hz."""
    xs = xy_s[a:b].copy()
    cs, zs, hs = com_s[a:b].copy(), zmp_s[a:b].copy(), hb_s[a:b].copy()
    xf = xy_f[a:b].copy()
    cf, zf, hf = com_f[a:b].copy(), zmp_f[a:b].copy(), hb_f[a:b].copy()
    L = b - a
    if L < 12 or float(np.median(hs)) < 50.0 or float(np.median(hf)) < 40.0:
        return None

    # Canonicalize walking direction in side view so forward is always +x
    if sgn < 0:
        xs[:, :, 0] = 1280.0 - xs[:, :, 0]
        cs[:, 0] = 1280.0 - cs[:, 0]
        zs = 1280.0 - zs

    dt = 1.0 / FS_UNIFORM
    h_scale_m = max(height_m * 0.85, 0.8)  # nose-to-ankle ~ 0.85 * standing height

    # --- Domain A: Spatiotemporal & Pace ---
    vx_s = np.gradient(cs[:, 0], dt) / hs          # BH/s
    ax_s = np.gradient(vx_s, dt)                   # BH/s^2
    jx_s = np.gradient(ax_s, dt)                   # BH/s^3

    walk_speed_bh = float(np.median(vx_s))
    walk_speed_mps = walk_speed_bh * h_scale_m
    speed_cv = float(np.std(vx_s) / (abs(np.mean(vx_s)) + 1e-6))

    ank_dx = (xs[:, 15, 0] - xs[:, 16, 0]) / hs
    p_pos, _ = find_peaks(ank_dx, distance=3, prominence=0.05)
    p_neg, _ = find_peaks(-ank_dx, distance=3, prominence=0.05)
    evs = sorted([(p, "L", abs(ank_dx[p])) for p in p_pos] + [(p, "R", abs(ank_dx[p])) for p in p_neg])
    if len(evs) >= 2:
        st = np.diff([e[0] for e in evs]) / FS_UNIFORM
        vst = st[(st >= 0.25) & (st <= 1.5)]
        cadence_spm = float(60.0 / np.median(vst)) if len(vst) > 0 else np.nan
        step_time_cv = float(np.std(vst) / (np.mean(vst) + 1e-6)) if len(vst) >= 2 else np.nan
        sl_l = [e[2] for e in evs if e[1] == "L"]
        sl_r = [e[2] for e in evs if e[1] == "R"]
        sl_all = np.array([e[2] for e in evs])
        step_len_bh = float(np.median(sl_all))
        step_len_m = step_len_bh * h_scale_m
        step_len_cv = float(np.std(sl_all) / (np.mean(sl_all) + 1e-6)) if len(sl_all) >= 2 else np.nan
        step_asym = float(abs(np.mean(sl_l) - np.mean(sl_r)) / (np.mean(sl_l) + np.mean(sl_r) + 1e-6)) if (sl_l and sl_r) else np.nan
    else:
        cadence_spm = step_time_cv = step_len_bh = step_len_m = step_len_cv = step_asym = np.nan

    # --- Domain B: Upper-Limb, Posture & Joint ROM ---
    sh_mid = 0.5 * (xs[:, 5] + xs[:, 6])
    hip_mid = 0.5 * (xs[:, 11] + xs[:, 12])
    trunk_vec = sh_mid - hip_mid
    trunk_flex = np.degrees(np.arctan2(trunk_vec[:, 0], np.maximum(trunk_vec[:, 1], 1.0)))
    # Use Halpe-26 head(17) - neck(18) for accurate cervical flexion (antecollis)
    neck_vec = xs[:, 17] - xs[:, 18]
    neck_flex = np.degrees(np.arctan2(neck_vec[:, 0], np.maximum(neck_vec[:, 1], 1.0))) - trunk_flex

    lw_rel = (xs[:, 9, 0] - hip_mid[:, 0]) / hs
    rw_rel = (xs[:, 10, 0] - hip_mid[:, 0]) / hs
    lw_amp = float(np.percentile(lw_rel, 95) - np.percentile(lw_rel, 5))
    rw_amp = float(np.percentile(rw_rel, 95) - np.percentile(rw_rel, 5))
    arm_swing_amp_bh = 0.5 * (lw_amp + rw_amp)
    arm_swing_min_bh = min(lw_amp, rw_amp)
    arm_swing_asym = float(abs(lw_amp - rw_amp) / (lw_amp + rw_amp + 1e-6))
    arm_swing_vel_bh = float(0.5 * (np.std(np.gradient(lw_rel, dt)) + np.std(np.gradient(rw_rel, dt))))

    l_knee = 180.0 - joint_angle_deg(xs[:, 11], xs[:, 13], xs[:, 15])
    r_knee = 180.0 - joint_angle_deg(xs[:, 12], xs[:, 14], xs[:, 16])
    knee_rom_deg = 0.5 * (
        float(np.percentile(l_knee, 95) - np.percentile(l_knee, 5))
        + float(np.percentile(r_knee, 95) - np.percentile(r_knee, 5))
    )
    knee_flex_mean_deg = 0.5 * (float(np.mean(l_knee)) + float(np.mean(r_knee)))

    l_hip = 180.0 - joint_angle_deg(xs[:, 5], xs[:, 11], xs[:, 13])
    r_hip = 180.0 - joint_angle_deg(xs[:, 6], xs[:, 12], xs[:, 14])
    hip_rom_deg = 0.5 * (
        float(np.percentile(l_hip, 95) - np.percentile(l_hip, 5))
        + float(np.percentile(r_hip, 95) - np.percentile(r_hip, 5))
    )

    ank_floor = float(np.percentile(np.minimum(xs[:, 15, 1], xs[:, 16, 1]), 10))
    ank_clr_l = np.maximum(xs[:, 15, 1] - ank_floor, 0.0) / hs
    ank_clr_r = np.maximum(xs[:, 16, 1] - ank_floor, 0.0) / hs
    ankle_clearance_bh = float(0.5 * (np.percentile(ank_clr_l, 95) + np.percentile(ank_clr_r, 95)))

    com_y_det = (cs[:, 1] - safe_savgol(cs[:, 1], min(15, L if L % 2 == 1 else L - 1), 1)) / hs
    com_vert_amp_bh = float(np.percentile(com_y_det, 95) - np.percentile(com_y_det, 5))

    # --- Domain C: Sagittal 10-Segment CoM-ZMP & Dynamic Derivatives ---
    zmp_margin_s = (cs[:, 0] - zs) / hs
    s_zmp_rms = float(np.sqrt(np.mean(zmp_margin_s ** 2)))
    s_zmp_mean = float(np.mean(zmp_margin_s))
    s_zmp_p95 = float(np.percentile(np.abs(zmp_margin_s), 95))
    s_zmp_std = float(np.std(zmp_margin_s))
    s_com_acc_rms = float(np.sqrt(np.mean(ax_s ** 2)))
    s_com_acc_p95 = float(np.percentile(np.abs(ax_s), 95))
    s_com_jerk_rms = float(np.sqrt(np.mean(jx_s ** 2)))
    s_com_vel_std = float(np.std(vx_s))

    # Distal ankle velocity & acceleration smoothness
    l_ank_vx = np.gradient(xs[:, 15, 0] / hs, dt)
    r_ank_vx = np.gradient(xs[:, 16, 0] / hs, dt)
    l_ank_ax = np.gradient(l_ank_vx, dt)
    r_ank_ax = np.gradient(r_ank_vx, dt)
    s_ank_vel_rms = float(0.5 * (np.sqrt(np.mean(l_ank_vx ** 2)) + np.sqrt(np.mean(r_ank_vx ** 2))))
    s_ank_acc_rms = float(0.5 * (np.sqrt(np.mean(l_ank_ax ** 2)) + np.sqrt(np.mean(r_ank_ax ** 2))))

    # --- Domain D: Coronal Stability & Coupled 2D Dual-View CoM-ZMP ---
    f_ank_w = np.abs(xf[:, 15, 0] - xf[:, 16, 0]) / hf
    f_step_width_mean = float(np.median(f_ank_w))
    f_step_width_cv = float(np.std(f_ank_w) / (np.mean(f_ank_w) + 1e-6))
    f_step_width_p95 = float(np.percentile(f_ank_w, 95))

    f_com_det = (cf[:, 0] - safe_savgol(cf[:, 0], min(15, L if L % 2 == 1 else L - 1), 1)) / hf
    f_com_sway_rms = float(np.sqrt(np.mean(f_com_det ** 2)))
    f_com_sway_amp = float(np.percentile(f_com_det, 95) - np.percentile(f_com_det, 5))

    zmp_margin_f = (cf[:, 0] - zf) / hf
    f_zmp_rms = float(np.sqrt(np.mean(zmp_margin_f ** 2)))
    f_zmp_p95 = float(np.percentile(np.abs(zmp_margin_f), 95))
    f_zmp_std = float(np.std(zmp_margin_f))

    f_sh_mid = 0.5 * (xf[:, 5] + xf[:, 6])
    f_hip_mid = 0.5 * (xf[:, 11] + xf[:, 12])
    f_tv = f_sh_mid - f_hip_mid
    f_trunk_tilt = np.degrees(np.arctan2(f_tv[:, 0], np.maximum(f_tv[:, 1], 1.0)))
    f_trunk_tilt_std = float(np.std(f_trunk_tilt))
    f_sh_obliq = np.degrees(np.arctan2(xf[:, 5, 1] - xf[:, 6, 1], np.maximum(np.abs(xf[:, 5, 0] - xf[:, 6, 0]), 5.0)))
    f_shoulder_obliq_std = float(np.std(f_sh_obliq))

    # Synchronized 2D Coupled CoM-ZMP
    zmp_2d = np.sqrt(zmp_margin_s ** 2 + zmp_margin_f ** 2)
    dual_zmp_2d_rms = float(np.sqrt(np.mean(zmp_2d ** 2)))
    dual_zmp_2d_p95 = float(np.percentile(zmp_2d, 95))
    dual_zmp_ellip_area = float(math.pi * s_zmp_std * f_zmp_std)
    if s_zmp_std > 1e-6 and f_zmp_std > 1e-6:
        dual_zmp_sf_corr = float(abs(np.corrcoef(zmp_margin_s, zmp_margin_f)[0, 1]))
    else:
        dual_zmp_sf_corr = np.nan

    # --- Domain F: Halpe-26 Exclusive Foot Micro-Kinematics & Hof XCoM-MoS ---
    foot_floor = float(np.percentile(np.minimum(xs[:, 24, 1], xs[:, 25, 1]), 10))
    l_toe_clr = np.maximum(xs[:, 20, 1] - foot_floor, 0.0) / hs
    r_toe_clr = np.maximum(xs[:, 21, 1] - foot_floor, 0.0) / hs
    l_heel_clr = np.maximum(xs[:, 24, 1] - foot_floor, 0.0) / hs
    r_heel_clr = np.maximum(xs[:, 25, 1] - foot_floor, 0.0) / hs

    toe_clearance_p95_bh = float(0.5 * (np.percentile(l_toe_clr, 95) + np.percentile(r_toe_clr, 95)))
    heel_clearance_p95_bh = float(0.5 * (np.percentile(l_heel_clr, 95) + np.percentile(r_heel_clr, 95)))
    # Swing-phase toe clearance (frames where foot velocity > median speed)
    l_sw = l_ank_vx > walk_speed_bh
    r_sw = r_ank_vx > walk_speed_bh
    l_mtc = float(np.percentile(l_toe_clr[l_sw], 25)) if np.sum(l_sw) >= 4 else float(np.percentile(l_toe_clr, 25))
    r_mtc = float(np.percentile(r_toe_clr[r_sw], 25)) if np.sum(r_sw) >= 4 else float(np.percentile(r_toe_clr, 25))
    toe_clearance_swing_p25_bh = 0.5 * (l_mtc + r_mtc)

    # Foot pitch angle (big_toe - heel relative to horizontal; + = toe up / dorsiflexion at heel strike)
    l_fvec = xs[:, 20] - xs[:, 24]
    r_fvec = xs[:, 21] - xs[:, 25]
    l_pitch = np.degrees(np.arctan2(l_fvec[:, 1], np.maximum(np.abs(l_fvec[:, 0]), 2.0)))
    r_pitch = np.degrees(np.arctan2(r_fvec[:, 1], np.maximum(np.abs(r_fvec[:, 0]), 2.0)))
    foot_pitch_rom_deg = 0.5 * (
        float(np.percentile(l_pitch, 95) - np.percentile(l_pitch, 5))
        + float(np.percentile(r_pitch, 95) - np.percentile(r_pitch, 5))
    )
    foot_pitch_strike_p95_deg = 0.5 * (float(np.percentile(l_pitch, 95)) + float(np.percentile(r_pitch, 95)))
    foot_pitch_pushoff_p05_deg = 0.5 * (float(np.percentile(l_pitch, 5)) + float(np.percentile(r_pitch, 5)))

    l_flen = np.linalg.norm(l_fvec, axis=1) / hs
    r_flen = np.linalg.norm(r_fvec, axis=1) / hs
    foot_len_bh = float(0.5 * (np.median(l_flen) + np.median(r_flen)))
    foot_len_cv = float(0.5 * (
        np.std(l_flen) / (np.mean(l_flen) + 1e-6) + np.std(r_flen) / (np.mean(r_flen) + 1e-6)
    ))

    # Hof Extrapolated CoM Margin of Stability (XCoM = CoM + v_CoM / omega_0)
    # Inverted pendulum leg length l_eff ~ 0.53 * height_m -> omega_0 = sqrt(g / l_eff)
    omega_0 = math.sqrt(9.80665 / max(0.53 * height_m, 0.5))
    # Sagittal AP: XCoM_ap vs leading foot boundary max(L_big_toe, R_big_toe)
    xcom_s = cs[:, 0] + np.gradient(cs[:, 0], dt) / omega_0
    bos_front_s = np.maximum(xs[:, 20, 0], xs[:, 21, 0])
    s_hof_mos_ap = (bos_front_s - xcom_s) / hs  # positive = stable inside BoS, negative = forward fall momentum
    s_hof_mos_ap_mean = float(np.mean(s_hof_mos_ap))
    s_hof_mos_ap_min = float(np.percentile(s_hof_mos_ap, 5))

    # Coronal ML: XCoM_ml vs outer foot boundaries [min(toes/heels), max(toes/heels)]
    xcom_f = cf[:, 0] + np.gradient(cf[:, 0], dt) / omega_0
    f_foot_xs = xf[:, [15, 16, 20, 21, 22, 23, 24, 25], 0]
    bos_left_f = np.min(f_foot_xs, axis=1)
    bos_right_f = np.max(f_foot_xs, axis=1)
    f_hof_mos_ml = np.minimum(xcom_f - bos_left_f, bos_right_f - xcom_f) / hf
    f_hof_mos_ml_mean = float(np.mean(f_hof_mos_ml))
    f_hof_mos_ml_min = float(np.percentile(f_hof_mos_ml, 5))

    return {
        "pass_dur_sec": round(L / FS_UNIFORM, 3),
        # Domain A
        "walk_speed_bh": walk_speed_bh,
        "walk_speed_mps": walk_speed_mps,
        "speed_cv": speed_cv,
        "cadence_spm": cadence_spm,
        "step_time_cv": step_time_cv,
        "step_len_bh": step_len_bh,
        "step_len_m": step_len_m,
        "step_len_cv": step_len_cv,
        "step_asym": step_asym,
        # Domain B
        "arm_swing_amp_bh": arm_swing_amp_bh,
        "arm_swing_min_bh": arm_swing_min_bh,
        "arm_swing_asym": arm_swing_asym,
        "arm_swing_vel_bh": arm_swing_vel_bh,
        "trunk_flex_mean_deg": float(np.mean(trunk_flex)),
        "trunk_flex_std_deg": float(np.std(trunk_flex)),
        "neck_flex_mean_deg": float(np.mean(neck_flex)),
        "knee_rom_deg": knee_rom_deg,
        "knee_flex_mean_deg": knee_flex_mean_deg,
        "hip_rom_deg": hip_rom_deg,
        "ankle_clearance_bh": ankle_clearance_bh,
        "com_vert_amp_bh": com_vert_amp_bh,
        # Domain C
        "s_zmp_rms": s_zmp_rms,
        "s_zmp_mean": s_zmp_mean,
        "s_zmp_p95": s_zmp_p95,
        "s_zmp_std": s_zmp_std,
        "s_com_acc_rms": s_com_acc_rms,
        "s_com_acc_p95": s_com_acc_p95,
        "s_com_jerk_rms": s_com_jerk_rms,
        "s_com_vel_std": s_com_vel_std,
        "s_ank_vel_rms": s_ank_vel_rms,
        "s_ank_acc_rms": s_ank_acc_rms,
        # Domain D
        "f_step_width_mean": f_step_width_mean,
        "f_step_width_cv": f_step_width_cv,
        "f_step_width_p95": f_step_width_p95,
        "f_com_sway_rms": f_com_sway_rms,
        "f_com_sway_amp": f_com_sway_amp,
        "f_zmp_rms": f_zmp_rms,
        "f_zmp_p95": f_zmp_p95,
        "f_zmp_std": f_zmp_std,
        "f_trunk_tilt_std": f_trunk_tilt_std,
        "f_shoulder_obliq_std": f_shoulder_obliq_std,
        "dual_zmp_2d_rms": dual_zmp_2d_rms,
        "dual_zmp_2d_p95": dual_zmp_2d_p95,
        "dual_zmp_ellip_area": dual_zmp_ellip_area,
        "dual_zmp_sf_corr": dual_zmp_sf_corr,
        # Domain F
        "toe_clearance_p95_bh": toe_clearance_p95_bh,
        "toe_clearance_swing_p25_bh": toe_clearance_swing_p25_bh,
        "heel_clearance_p95_bh": heel_clearance_p95_bh,
        "foot_pitch_rom_deg": foot_pitch_rom_deg,
        "foot_pitch_strike_p95_deg": foot_pitch_strike_p95_deg,
        "foot_pitch_pushoff_p05_deg": foot_pitch_pushoff_p05_deg,
        "foot_len_bh": foot_len_bh,
        "foot_len_cv": foot_len_cv,
        "s_hof_mos_ap_mean": s_hof_mos_ap_mean,
        "s_hof_mos_ap_min": s_hof_mos_ap_min,
        "f_hof_mos_ml_mean": f_hof_mos_ml_mean,
        "f_hof_mos_ml_min": f_hof_mos_ml_min,
    }


def extract_turn_metrics(passes: List[Tuple[int, int, int]], com_s: np.ndarray, hb_s: np.ndarray) -> Dict[str, float]:
    """Domain E: 180-degree turning intervals between consecutive opposite-direction passes."""
    if len(passes) < 2:
        return {"turn_pause_dur_sec": np.nan, "turn_com_jerk_rms": np.nan, "turn_n": 0}
    dt = 1.0 / FS_UNIFORM
    vx = np.gradient(com_s[:, 0], dt) / np.maximum(hb_s, 50.0)
    jx = np.gradient(np.gradient(vx, dt), dt)

    durs, jerks = [], []
    for (a1, b1, s1), (a2, b2, s2) in zip(passes[:-1], passes[1:]):
        if s1 != s2 and a2 > b1:
            dur = (a2 - b1) / FS_UNIFORM
            if 0.3 <= dur <= 12.0:
                durs.append(dur)
                if a2 - b1 >= 4:
                    jerks.append(float(np.sqrt(np.mean(jx[b1:a2] ** 2))))
    if not durs:
        return {"turn_pause_dur_sec": np.nan, "turn_com_jerk_rms": np.nan, "turn_n": 0}
    return {
        "turn_pause_dur_sec": float(np.median(durs)),
        "turn_com_jerk_rms": float(np.median(jerks)) if jerks else np.nan,
        "turn_n": len(durs),
    }


def process_one_pair(row: dict) -> Tuple[dict, List[dict]]:
    """Worker function for one s/f video pair."""
    sid = row["subject_id"]
    s_npz = SKEL_DIR / sid / f"{row['record_id_s']}.npz"
    f_npz = SKEL_DIR / sid / f"{row['record_id_f']}.npz"

    base_audit = {
        "pair_key": row["pair_key"],
        "subject_id": sid,
        "cohort": row["cohort"],
        "medication_state": row["medication_state"],
        "trial_key": row["trial_key"],
        "record_id_s": row["record_id_s"],
        "record_id_f": row["record_id_f"],
        "source_wave": row["source_wave"],
        "is_v1_subclip": row["is_v1_subclip"],
        "s_eff_fps": row["s_eff_fps"],
        "f_eff_fps": row["f_eff_fps"],
        "stream_regime": row["stream_regime"],
        "sync_ok": False,
        "r_sync": np.nan,
        "abs_r_sync": np.nan,
        "lag_sec": np.nan,
        "half_drift_sec": np.nan,
        "common_dur_sec": 0.0,
        "n_passes": 0,
        "turn_pause_dur_sec": np.nan,
        "turn_com_jerk_rms": np.nan,
        "turn_n": 0,
        "reason": "",
    }

    if not s_npz.exists() or not f_npz.exists():
        base_audit["reason"] = "missing_npz"
        return base_audit, []

    try:
        ds = np.load(s_npz, allow_pickle=False)
        df_ = np.load(f_npz, allow_pickle=False)
        t_s = ds["timestamps_sec"].astype(np.float64)
        k_s = ds["kpts_walker"].astype(np.float32)
        t_f = df_["timestamps_sec"].astype(np.float64)
        k_f = df_["kpts_walker"].astype(np.float32)
    except Exception as exc:
        base_audit["reason"] = f"load_err:{type(exc).__name__}"
        return base_audit, []

    sync = projective_sync_timed(t_s, k_s, t_f, k_f, score_thr=0.30, y_is_top_down=True)
    base_audit.update({
        "sync_ok": bool(sync.ok),
        "r_sync": sync.r_sync,
        "abs_r_sync": sync.abs_r_sync,
        "lag_sec": sync.lag_sec,
        "half_drift_sec": sync.half_drift_sec,
        "common_dur_sec": sync.common_duration_sec,
    })
    if not sync.ok:
        base_audit["reason"] = "sync_fail"
        return base_audit, []

    height_m = float(row["height_m"])
    tg_f = np.arange(sync.t_common_start, sync.t_common_end - 1e-6, 1.0 / FS_UNIFORM)
    if len(tg_f) < 25:
        base_audit["reason"] = "too_short_after_sync"
        return base_audit, []
    tg_s = tg_f + sync.lag_sec

    xy_s, c_s = resample_kpts_to_uniform_grid(t_s, k_s, tg_s, score_thr=0.30, y_is_top_down=True, apply_lowpass=True)
    xy_f, c_f = resample_kpts_to_uniform_grid(t_f, k_f, tg_f, score_thr=0.30, y_is_top_down=True, apply_lowpass=True)

    com_s, zmp_s, hb_s, _, val_s = compute_10seg_com_zmp(xy_s, c_s, height_m=height_m, score_thr=0.30, use_halpe26_floor=True)
    com_f, zmp_f, hb_f, _, val_f = compute_10seg_com_zmp(xy_f, c_f, height_m=height_m, score_thr=0.30, use_halpe26_floor=True)

    passes = segment_straight_passes_10hz(com_s[:, 0], hb_s, val_s)
    turns = extract_turn_metrics(passes, com_s, hb_s)
    base_audit.update(turns)

    pass_rows = []
    for p_idx, (a, b, sgn) in enumerate(passes):
        m = extract_rich_pass_features(xy_s, com_s, zmp_s, hb_s, xy_f, com_f, zmp_f, hb_f, a, b, sgn, height_m)
        if m is not None:
            pr = {
                "pair_key": row["pair_key"],
                "subject_id": sid,
                "cohort": row["cohort"],
                "medication_state": row["medication_state"],
                "trial_key": row["trial_key"],
                "source_wave": row["source_wave"],
                "stream_regime": row["stream_regime"],
                "pass_idx": p_idx,
                "pass_dir": sgn,
                "turn_pause_dur_sec": turns["turn_pause_dur_sec"],
                "turn_com_jerk_rms": turns["turn_com_jerk_rms"],
            }
            pr.update(m)
            pass_rows.append(pr)

    base_audit["n_passes"] = len(pass_rows)
    base_audit["reason"] = "ok" if pass_rows else "no_straight_pass"
    return base_audit, pass_rows


def build_pair_manifest() -> Tuple[pd.DataFrame, pd.DataFrame]:
    qc = pd.read_csv(V1_DIR / "gait_rgb_qc_v1.csv", keep_default_na=False, na_values=[""])
    raw = pd.read_csv(DATA_ROOT / "manifests" / "local_only" / "raw_copy_files.csv", keep_default_na=False, na_values=[""])
    aud = pd.read_csv(V2_DIR / "extraction_audit_v2_rtmpose26.csv", keep_default_na=False, na_values=[""])
    subj = pd.read_csv(V11_DIR / "cohorts" / "cohort_formal_clean_subjects.csv", keep_default_na=False, na_values=[""])
    matched = pd.read_csv(V11_DIR / "cohorts" / "cohort_pd_vs_hc_matched_1to1.csv", keep_default_na=False, na_values=[""])

    matched_ids = set(matched["subject_id"].tolist())
    subj["in_matched_1to1"] = subj["subject_id"].isin(matched_ids)
    # Height in meters (fallback 1.65 m if missing)
    h_num = pd.to_numeric(subj["height_cm"], errors="coerce")
    subj["height_m"] = np.where((h_num >= 120.0) & (h_num <= 210.0), h_num / 100.0, 1.65)
    h_map = dict(zip(subj["subject_id"], subj["height_m"]))

    m = qc.merge(raw[["record_id", "source_path"]], on="record_id", how="left")
    m = m.merge(aud[["record_id", "effective_fps", "stream_regime", "valid_ratio", "multi_ratio"]], on="record_id", how="left")
    m["session_folder"] = m["source_path"].map(lambda p: str(Path(p).parent.parent))
    m["trial_key"] = m["trial_key"].astype(str).str.zfill(3)

    def classify_wave(sf_str: str) -> str:
        u = sf_str.upper()
        if "20250523" in u:
            return "ALL_DATA_20250523"
        if "ALL_DATA" in u:
            return "ALL_DATA"
        if "\\ALL\\" in u:
            return "ALL"
        return "OTHER"

    m["source_wave"] = m["session_folder"].map(classify_wave)
    m["is_v1_subclip"] = m["session_folder"].str.lower().str.endswith("_v1")

    s = m[m["direction"] == "s"].drop_duplicates(["subject_id", "medication_state", "session_folder", "trial_key"])
    f = m[m["direction"] == "f"].drop_duplicates(["subject_id", "medication_state", "session_folder", "trial_key"])
    pairs = s.merge(
        f,
        on=["subject_id", "cohort", "medication_state", "session_folder", "trial_key", "source_wave", "is_v1_subclip"],
        suffixes=("_s", "_f"),
    )

    pairs["pair_key"] = [f"P{i:04d}_{r.subject_id}_{r.medication_state}_{r.trial_key}" for i, r in enumerate(pairs.itertuples())]
    pairs["height_m"] = pairs["subject_id"].map(lambda x: h_map.get(x, 1.65))
    pairs["s_eff_fps"] = pd.to_numeric(pairs["effective_fps_s"], errors="coerce")
    pairs["f_eff_fps"] = pd.to_numeric(pairs["effective_fps_f"], errors="coerce")
    # Pair regime: true_30fps if side stream is true_30fps, else held_10fps / other
    pairs["stream_regime"] = pairs["stream_regime_s"]
    return pairs, subj


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("PHASE 3 STEP 1: Full Dual-View Halpe-26 Sync & 10.0 Hz PCHIP Biomechanics")
    print("=" * 78)

    pairs_df, subj_df = build_pair_manifest()
    print(f"Built {len(pairs_df)} exact 1-to-1 s/f pairs across {pairs_df['subject_id'].nunique()} strict subjects.")

    rows = pairs_df[[
        "pair_key", "subject_id", "cohort", "medication_state", "trial_key",
        "record_id_s", "record_id_f", "source_wave", "is_v1_subclip",
        "s_eff_fps", "f_eff_fps", "stream_regime", "height_m",
    ]].to_dict("records")

    audits = []
    all_passes = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, (aud, plist) in enumerate(ex.map(process_one_pair, rows, chunksize=20), 1):
            audits.append(aud)
            all_passes.extend(plist)
            if i % 600 == 0 or i == len(rows):
                print(f"  Processed {i:4d}/{len(rows)} pairs | passes so far={len(all_passes)}", flush=True)

    df_audit = pd.DataFrame(audits)
    df_pass = pd.DataFrame(all_passes)
    df_audit.to_csv(OUT_DIR / "pair_sync_audit_v2.csv", index=False, encoding="utf-8-sig")
    df_pass.to_csv(OUT_DIR / "pass_features_v2.csv", index=False, encoding="utf-8-sig")

    # Aggregate to session-level (subject_id x cohort x medication_state)
    meta_cols = {
        "pair_key", "subject_id", "cohort", "medication_state", "trial_key",
        "source_wave", "stream_regime", "pass_idx", "pass_dir",
    }
    feat_cols = [c for c in df_pass.columns if c not in meta_cols]

    # Key variability features where pass-to-pass IQR captures gait inconsistency (stride/pace fluctuation)
    iqr_cols = [
        "walk_speed_bh", "step_len_bh", "arm_swing_amp_bh",
        "s_zmp_rms", "f_zmp_rms", "dual_zmp_2d_rms",
        "toe_clearance_p95_bh", "foot_pitch_rom_deg", "s_hof_mos_ap_mean", "f_hof_mos_ml_mean",
    ]

    sess_rows = []
    for (sid, coh, med), grp in df_pass.groupby(["subject_id", "cohort", "medication_state"]):
        rec = {
            "subject_id": sid,
            "cohort": coh,
            "medication_state": med,
            "n_synced_pairs": int(grp["pair_key"].nunique()),
            "n_passes": int(len(grp)),
            "dominant_wave": grp["source_wave"].mode().iloc[0],
            "dominant_regime": grp["stream_regime"].mode().iloc[0],
            "frac_true30fps": round(float((grp["stream_regime"] == "true_30fps").mean()), 3),
        }
        for c in feat_cols:
            vals = pd.to_numeric(grp[c], errors="coerce").dropna().values
            rec[c] = float(np.median(vals)) if len(vals) > 0 else np.nan
        for c in iqr_cols:
            vals = pd.to_numeric(grp[c], errors="coerce").dropna().values
            rec[f"{c}_pass_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) >= 3 else np.nan
        sess_rows.append(rec)

    df_sess = pd.DataFrame(sess_rows)
    # Join frozen pd_v1_1 clinical table
    clin_cols = [
        "subject_id", "sex", "age", "height_cm", "weight_kg", "hy_stage_parsed",
        "updrs_off", "updrs_on", "movement_off", "movement_on", "mrs", "in_matched_1to1",
    ]
    df_sess = df_sess.merge(subj_df[clin_cols], on="subject_id", how="left")
    # Session-specific UPDRS & Movement Part III score
    df_sess["updrs_session"] = np.where(
        df_sess["medication_state"] == "ON",
        pd.to_numeric(df_sess["updrs_on"], errors="coerce"),
        pd.to_numeric(df_sess["updrs_off"], errors="coerce"),
    )
    df_sess["movement_session"] = np.where(
        df_sess["medication_state"] == "ON",
        pd.to_numeric(df_sess["movement_on"], errors="coerce"),
        pd.to_numeric(df_sess["movement_off"], errors="coerce"),
    )
    df_sess.to_csv(OUT_DIR / "session_features_v2.csv", index=False, encoding="utf-8-sig")

    sync_ok_df = df_audit[df_audit["sync_ok"]]
    summary = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "total_pairs": int(len(df_audit)),
        "synced_pairs": int(len(sync_ok_df)),
        "sync_success_pct": round(len(sync_ok_df) / max(1, len(df_audit)) * 100.0, 2),
        "sync_abs_r_median": round(float(sync_ok_df["abs_r_sync"].median()), 5),
        "sync_lag_sec_median": round(float(sync_ok_df["lag_sec"].median()), 4),
        "sync_fail_reasons": df_audit["reason"].value_counts().to_dict(),
        "total_valid_passes": int(len(df_pass)),
        "total_sessions": int(len(df_sess)),
        "unique_subjects_with_features": int(df_sess["subject_id"].nunique()),
        "sessions_by_cohort_med": {f"{k[0]}_{k[1]}": int(v) for k, v in df_sess.groupby(["cohort", "medication_state"]).size().items()},
        "paired_pd_on_off_subjects": int(len(
            set(df_sess[(df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF")]["subject_id"])
            & set(df_sess[(df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "ON")]["subject_id"])
        )),
        "paired_pdz_on_off_subjects": int(len(
            set(df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "OFF")]["subject_id"])
            & set(df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "ON")]["subject_id"])
        )),
        "n_feature_columns": len(feat_cols) + len(iqr_cols),
    }
    with open(OUT_DIR / "extraction_features_summary_v2.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("PHASE 3 STEP 1 SUMMARY")
    print("=" * 78)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()
