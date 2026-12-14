#!/usr/bin/env python3
"""
Phase 3 Step 4: Build Synchronized 10.0 Hz Dual-View Physics Pass-Tensor Dataset
================================================================================
Extracts fixed-length (T=48, 4.8s at 10.0 Hz, zero-padded with binary mask) camera-invariant,
height-normalized dual-view sequence tensors for ALL ~18,478 synchronized straight passes across
all 462 strict subjects (HC, PD_OFF, PD_ON, PDZ_OFF, PDZ_ON):
  - X_side:  (N, 48, 46) float16 = 19 Halpe-26 joints (38 ch) + 8 sagittal physics channels
             [vx_com, vy_com, ax_com, jx_com, zmp_margin_s, ank_dx, arm_recip, hof_mos_ap]
  - X_front: (N, 48, 34) float16 = 15 Halpe-26 joints (30 ch) + 4 coronal physics channels
             [f_com_sway, f_com_vel_ml, zmp_margin_f, hof_mos_ml]
  - mask:    (N, 48) uint8       = 1 for valid frames, 0 for padding
  - meta:    pass_tensor_meta_v2.csv (subject_id, cohort, medication_state, pair_key, pass_idx, dur_f)

Output (~145 MB): data/derived/video_gait_v2_rtmpose26/tensors/dualview_pass_tensors_v2.npz
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sync import projective_sync_timed
from src.biomechanics import (
    FS_UNIFORM,
    compute_10seg_com_zmp,
    resample_kpts_to_uniform_grid,
    safe_savgol,
    segment_straight_passes_10hz,
)

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V11_DIR = DATA_ROOT / "derived" / "pd_v1_1"
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
SKEL_DIR = V2_DIR / "skeletons"
OUT_DIR = V2_DIR / "tensors"
OUT_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None

T_MAX = 48  # 4.8s at 10.0 Hz
SIDE_JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 24, 25]  # 19 joints
FRONT_JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21]  # 15 joints


def _extract_pair_tensors(row: dict) -> List[Tuple[dict, np.ndarray, np.ndarray, np.ndarray]]:
    sid = row["subject_id"]
    s_npz = SKEL_DIR / sid / f"{row['record_id_s']}.npz"
    f_npz = SKEL_DIR / sid / f"{row['record_id_f']}.npz"
    if not s_npz.exists() or not f_npz.exists():
        return []

    ds = np.load(s_npz, allow_pickle=False)
    df_ = np.load(f_npz, allow_pickle=False)
    t_s = ds["timestamps_sec"].astype(np.float64)
    k_s = ds["kpts_walker"].astype(np.float32)
    t_f = df_["timestamps_sec"].astype(np.float64)
    k_f = df_["kpts_walker"].astype(np.float32)

    sync = projective_sync_timed(t_s, k_s, t_f, k_f, score_thr=0.30, y_is_top_down=True)
    if not sync.ok:
        return []

    height_m = float(row["height_m"])
    tg_f = np.arange(sync.t_common_start, sync.t_common_end - 1e-6, 1.0 / FS_UNIFORM)
    if len(tg_f) < 25:
        return []
    tg_s = tg_f + sync.lag_sec

    xy_s, c_s = resample_kpts_to_uniform_grid(t_s, k_s, tg_s, score_thr=0.30, y_is_top_down=True, apply_lowpass=True)
    xy_f, c_f = resample_kpts_to_uniform_grid(t_f, k_f, tg_f, score_thr=0.30, y_is_top_down=True, apply_lowpass=True)

    com_s, zmp_s, hb_s, _, val_s = compute_10seg_com_zmp(xy_s, c_s, height_m=height_m, score_thr=0.30, use_halpe26_floor=True)
    com_f, zmp_f, hb_f, _, _ = compute_10seg_com_zmp(xy_f, c_f, height_m=height_m, score_thr=0.30, use_halpe26_floor=True)

    passes = segment_straight_passes_10hz(com_s[:, 0], hb_s, val_s)
    if not passes:
        return []

    dt = 1.0 / FS_UNIFORM
    omega_0 = math.sqrt(9.80665 / max(0.53 * height_m, 0.5))
    results = []

    for p_idx, (a, b, sgn) in enumerate(passes):
        L_raw = b - a
        if L_raw < 12 or float(np.median(hb_s[a:b])) < 50.0 or float(np.median(hb_f[a:b])) < 40.0:
            continue
        # Center-crop if pass longer than T_MAX (rare >4.8s)
        if L_raw > T_MAX:
            off = (L_raw - T_MAX) // 2
            a, b = a + off, a + off + T_MAX
        L = b - a

        xs = xy_s[a:b].copy()
        cs, zs, hs = com_s[a:b].copy(), zmp_s[a:b].copy(), hb_s[a:b].copy()
        xf = xy_f[a:b].copy()
        cf, zf, hf = com_f[a:b].copy(), zmp_f[a:b].copy(), hb_f[a:b].copy()

        if sgn < 0:
            xs[:, :, 0] = 1280.0 - xs[:, :, 0]
            cs[:, 0] = 1280.0 - cs[:, 0]
            zs = 1280.0 - zs

        # Side canonical normalized joint coords relative to (hip_x, floor_y) / h_body
        hip_s_x = 0.5 * (xs[:, 11, 0] + xs[:, 12, 0])
        floor_s_y = np.min(xs[:, [15, 16, 20, 21, 24, 25], 1], axis=1)
        rel_s_x = (xs[:, SIDE_JOINTS, 0] - hip_s_x[:, None]) / hs[:, None]
        rel_s_y = (xs[:, SIDE_JOINTS, 1] - floor_s_y[:, None]) / hs[:, None]
        j_s = np.concatenate([rel_s_x, rel_s_y], axis=1)  # (L, 38)

        # Side physics stream (8 channels)
        vx_s = np.gradient(cs[:, 0], dt) / hs
        vy_s = np.gradient(cs[:, 1], dt) / hs
        ax_s = np.gradient(vx_s, dt)
        jx_s = np.gradient(ax_s, dt)
        zmp_ms = (cs[:, 0] - zs) / hs
        ank_dx = (xs[:, 15, 0] - xs[:, 16, 0]) / hs
        arm_recip = ((xs[:, 9, 0] - hip_s_x) - (xs[:, 10, 0] - hip_s_x)) / hs
        xcom_s = cs[:, 0] + np.gradient(cs[:, 0], dt) / omega_0
        hof_ap = (np.maximum(xs[:, 20, 0], xs[:, 21, 0]) - xcom_s) / hs
        phys_s = np.stack([vx_s, vy_s, ax_s, jx_s, zmp_ms, ank_dx, arm_recip, hof_ap], axis=1)  # (L, 8)
        feat_s = np.clip(np.concatenate([j_s, phys_s], axis=1), -15.0, 15.0)  # (L, 46)

        # Front canonical normalized joint coords relative to (hip_x, floor_y) / h_body_f
        hip_f_x = 0.5 * (xf[:, 11, 0] + xf[:, 12, 0])
        floor_f_y = np.min(xf[:, [15, 16, 20, 21, 24, 25], 1], axis=1)
        rel_f_x = (xf[:, FRONT_JOINTS, 0] - hip_f_x[:, None]) / hf[:, None]
        rel_f_y = (xf[:, FRONT_JOINTS, 1] - floor_f_y[:, None]) / hf[:, None]
        j_f = np.concatenate([rel_f_x, rel_f_y], axis=1)  # (L, 30)

        # Front physics stream (4 channels)
        f_sway = (cf[:, 0] - safe_savgol(cf[:, 0], min(15, L if L % 2 == 1 else L - 1), 1)) / hf
        f_vel_ml = np.gradient(f_sway, dt)
        zmp_mf = (cf[:, 0] - zf) / hf
        xcom_f = cf[:, 0] + np.gradient(cf[:, 0], dt) / omega_0
        f_fx = xf[:, [15, 16, 20, 21, 22, 23, 24, 25], 0]
        hof_ml = np.minimum(xcom_f - np.min(f_fx, axis=1), np.max(f_fx, axis=1) - xcom_f) / hf
        phys_f = np.stack([f_sway, f_vel_ml, zmp_mf, hof_ml], axis=1)  # (L, 4)
        feat_f = np.clip(np.concatenate([j_f, phys_f], axis=1), -15.0, 15.0)  # (L, 34)

        pad_s = np.zeros((T_MAX, 46), dtype=np.float16)
        pad_f = np.zeros((T_MAX, 34), dtype=np.float16)
        msk = np.zeros(T_MAX, dtype=np.uint8)
        pad_s[:L] = np.nan_to_num(feat_s, nan=0.0).astype(np.float16)
        pad_f[:L] = np.nan_to_num(feat_f, nan=0.0).astype(np.float16)
        msk[:L] = 1

        meta = {
            "pair_key": row["pair_key"],
            "subject_id": sid,
            "cohort": row["cohort"],
            "medication_state": row["medication_state"],
            "trial_key": row["trial_key"],
            "pass_idx": p_idx,
            "pass_len": L,
            "source_wave": row["source_wave"],
            "stream_regime": row["stream_regime"],
        }
        results.append((meta, pad_s, pad_f, msk))
    return results


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("PHASE 3 STEP 4: Build Synchronized 10.0 Hz Dual-View Physics Pass Tensors")
    print("=" * 78)

    aud = pd.read_csv(V2_DIR / "features" / "pair_sync_audit_v2.csv", keep_default_na=False, na_values=[""])
    aud = aud[aud["sync_ok"].astype(str).str.lower() == "true"].copy()
    subj = pd.read_csv(V11_DIR / "cohorts" / "cohort_formal_clean_subjects.csv", keep_default_na=False, na_values=[""])
    h_num = pd.to_numeric(subj["height_cm"], errors="coerce")
    h_map = dict(zip(subj["subject_id"], np.where((h_num >= 120.0) & (h_num <= 210.0), h_num / 100.0, 1.65)))
    aud["height_m"] = aud["subject_id"].map(lambda x: h_map.get(x, 1.65))

    rows = aud[[
        "pair_key", "subject_id", "cohort", "medication_state", "trial_key",
        "record_id_s", "record_id_f", "source_wave", "stream_regime", "height_m",
    ]].to_dict("records")

    metas, xs_list, xf_list, m_list = [], [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, res_list in enumerate(ex.map(_extract_pair_tensors, rows, chunksize=20), 1):
            for meta, ps, pf, mk in res_list:
                metas.append(meta)
                xs_list.append(ps)
                xf_list.append(pf)
                m_list.append(mk)
            if i % 600 == 0 or i == len(rows):
                print(f"  Processed {i:4d}/{len(rows)} synced pairs -> {len(metas)} pass tensors", flush=True)

    X_side = np.stack(xs_list, axis=0)
    X_front = np.stack(xf_list, axis=0)
    mask = np.stack(m_list, axis=0)
    df_meta = pd.DataFrame(metas)

    npz_out = OUT_DIR / "dualview_pass_tensors_v2.npz"
    meta_out = OUT_DIR / "pass_tensor_meta_v2.csv"
    np.savez_compressed(str(npz_out), X_side=X_side, X_front=X_front, mask=mask)
    df_meta.to_csv(meta_out, index=False, encoding="utf-8-sig")

    mb = npz_out.stat().st_size / (1024 * 1024)
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s!")
    print(f"  X_side={X_side.shape} | X_front={X_front.shape} | mask={mask.shape} | disk={mb:.1f} MB")
    print(f"  Unique subjects={df_meta['subject_id'].nunique()} | Cohort x Med={df_meta.groupby(['cohort','medication_state']).size().to_dict()}")


if __name__ == "__main__":
    main()
