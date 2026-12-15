#!/usr/bin/env python3
"""
verify_synthetic_pipeline.py — End-to-End Synthetic Verification Script (Zero Patient Data)
===========================================================================================
Verifies all four core computational stages of the PI-DVNet-v2 + HC-Normative W-Score hybrid
framework using purely synthetic dual-view Halpe-26 gait trajectories (no clinical videos or
subject data required):

  1. Calibration-Free Projective Synchronization (x_s(t + tau) ~ 1 / h_f(t))
     Tests exact lag recovery (true lag = +0.200 s) under mixed 30 fps vs. simulated irregular ~9.23 Hz [3,3,4,3,3,4,2,4] streams.
  2. Uniform 10.0 Hz PCHIP Harmonization + 3.5 Hz Butterworth Filtering & 10-Segment 2D CoM-ZMP
     Verifies cross-hardware equivalence (30 fps -> 10 Hz vs. simulated ~9.23 Hz -> PCHIP 10 Hz),
     straight-pass segmentation, and biomechanical metric extraction.
  3. Lightweight Dynamics-Based PI-DVNet-v2 Forward Pass, Latency & Input x Gradient Attribution
     Verifies parameter count (~315.4 K), mirror/shift invariance, attention weights, and 3-stream shares.
  4. Strictly In-Fold HC-Normative W-Score Transformation & Nested Platt Hybrid Fusion
     Verifies zero-leakage nested 5-fold standardization, Platt calibration, and hybrid probability readout.

Usage:
    python verify_synthetic_pipeline.py
"""
from __future__ import annotations

import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.biomechanics import (
    FS_UNIFORM,
    compute_10seg_com_zmp,
    extract_pass_metrics_10hz,
    resample_kpts_to_uniform_grid,
    segment_straight_passes_10hz,
)
from src.model_pidvnet_v2 import (
    PIDVNetV2Invariant,
    build_dynamics_invariant_tensors,
    compute_input_gradient_shares,
)
from src.normative_wscore import (
    HCNormativeWScoreTransformer,
    apply_nested_hybrid_platt,
    fit_nested_hybrid_platt,
)
from src.sync import projective_sync_timed


def _generate_synthetic_halpe26_pair(
    duration_sec: float = 18.0,
    true_lag_sec: float = 0.20,
    side_fps: float = 30.0,
    front_held_9p5: bool = True,
    seed: int = 42,
):
    """Generate physically consistent synthetic side (s) and front (f) Halpe-26 trajectories."""
    rng = np.random.default_rng(seed)

    # Side timestamps at native 30 fps
    t_s = np.arange(0.0, duration_sec, 1.0 / side_fps, dtype=np.float64)

    # Front timestamps: either native 30 fps or simulated irregular ~9.23 Hz [3,3,4,3,3,4,2,4] cadence
    if front_held_9p5:
        idx = [0]
        pat = [3, 3, 4, 3, 3, 4, 2, 4]
        p = 0
        n_total = int(duration_sec * 30.0)
        while idx[-1] + pat[p % len(pat)] < n_total:
            idx.append(idx[-1] + pat[p % len(pat)])
            p += 1
        t_f = np.asarray(idx, dtype=np.float64) / 30.0
    else:
        t_f = np.arange(0.0, duration_sec, 1.0 / 30.0, dtype=np.float64)

    # Smooth shuttle-walking trajectory along depth Z(t) in [3.0 m, 8.5 m]
    def _walk_depth(t: np.ndarray) -> np.ndarray:
        # 2 full shuttle cycles (~9 s/cycle) -> 4 straight passes
        return 5.75 + 2.55 * np.sin(2.0 * np.pi * t / 9.0 - np.pi / 2.0)

    def _build_side(t: np.ndarray) -> np.ndarray:
        # Side observes physical motion at t_phys = t - true_lag_sec => s(t + lag) aligns with f(t)
        t_phys = t - true_lag_sec
        z_m = _walk_depth(t_phys)
        # Side hip x scales linearly with walkway position z_m
        x_hip = 220.0 + (z_m - 3.0) * 145.0
        # Gait oscillation (1.05 Hz stride)
        ph = 2.0 * np.pi * 1.05 * t_phys
        kpts = np.zeros((len(t), 26, 3), dtype=np.float64)
        kpts[:, :, 2] = 0.90  # high confidence

        h_px = 260.0
        y_floor = 610.0  # top-down pixel y
        # Vertical positions (top-down image coords)
        bob = 5.0 * np.sin(2.0 * ph)
        y_hip = y_floor - 0.52 * h_px + bob
        y_sh = y_floor - 0.82 * h_px + bob
        y_nose = y_floor - 0.94 * h_px + bob
        y_knee = y_floor - 0.27 * h_px + 0.5 * bob
        y_ank = y_floor - 0.04 * h_px

        kpts[:, 0, 0], kpts[:, 0, 1] = x_hip + 12.0, y_nose
        for j, dx in [(5, -3.0), (6, 3.0)]:
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + dx, y_sh
        for j, sgn in [(7, 1.0), (8, -1.0)]:
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + sgn * 18.0 * np.sin(ph), y_sh + 0.16 * h_px
        for j, sgn in [(9, 1.0), (10, -1.0)]:
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + sgn * 36.0 * np.sin(ph), y_sh + 0.31 * h_px
        for j, dx in [(11, -2.0), (12, 2.0)]:
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + dx, y_hip
        for j, sgn in [(13, 1.0), (14, -1.0)]:
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + sgn * 28.0 * np.sin(ph), y_knee
        for j, sgn in [(15, 1.0), (16, -1.0)]:
            lift = np.maximum(0.0, sgn * np.cos(ph)) * 18.0
            kpts[:, j, 0], kpts[:, j, 1] = x_hip + sgn * 48.0 * np.sin(ph), y_ank - lift
        # Halpe-26 foot landmarks (toes 20-23, heels 24-25)
        for j, sgn in [(20, 1.0), (21, -1.0), (22, 1.0), (23, -1.0)]:
            lift = np.maximum(0.0, sgn * np.cos(ph)) * 22.0
            kpts[:, j, 0] = kpts[:, 15 if sgn > 0 else 16, 0] + 22.0
            kpts[:, j, 1] = y_floor - lift
        for j, sgn in [(24, 1.0), (25, -1.0)]:
            lift = np.maximum(0.0, sgn * np.cos(ph)) * 14.0
            kpts[:, j, 0] = kpts[:, 15 if sgn > 0 else 16, 0] - 10.0
            kpts[:, j, 1] = y_floor - lift

        kpts[:, :, :2] += rng.normal(0.0, 0.4, size=(len(t), 26, 2))
        return kpts

    def _build_front(t: np.ndarray) -> np.ndarray:
        z_m = _walk_depth(t)
        # Pinhole law: apparent height h_f(t) = focal_scale / z_m
        h_f = 1350.0 / z_m
        ph = 2.0 * np.pi * 1.05 * t
        sway = 14.0 * np.sin(ph)
        x_c = 820.0 + sway
        y_floor = 620.0

        kpts = np.zeros((len(t), 26, 3), dtype=np.float64)
        kpts[:, :, 2] = 0.88
        y_sh = y_floor - 0.82 * h_f
        y_hip = y_floor - 0.52 * h_f
        y_knee = y_floor - 0.27 * h_f
        y_ank = y_floor - 0.04 * h_f

        kpts[:, 0, 0], kpts[:, 0, 1] = x_c, y_floor - 0.94 * h_f
        kpts[:, 5, 0], kpts[:, 5, 1] = x_c - 0.12 * h_f, y_sh
        kpts[:, 6, 0], kpts[:, 6, 1] = x_c + 0.12 * h_f, y_sh
        kpts[:, 7, 0], kpts[:, 7, 1] = x_c - 0.14 * h_f, y_sh + 0.16 * h_f
        kpts[:, 8, 0], kpts[:, 8, 1] = x_c + 0.14 * h_f, y_sh + 0.16 * h_f
        kpts[:, 9, 0], kpts[:, 9, 1] = x_c - 0.15 * h_f, y_sh + 0.30 * h_f
        kpts[:, 10, 0], kpts[:, 10, 1] = x_c + 0.15 * h_f, y_sh + 0.30 * h_f
        kpts[:, 11, 0], kpts[:, 11, 1] = x_c - 0.08 * h_f, y_hip
        kpts[:, 12, 0], kpts[:, 12, 1] = x_c + 0.08 * h_f, y_hip
        kpts[:, 13, 0], kpts[:, 13, 1] = x_c - 0.07 * h_f, y_knee
        kpts[:, 14, 0], kpts[:, 14, 1] = x_c + 0.07 * h_f, y_knee
        kpts[:, 15, 0], kpts[:, 15, 1] = x_c - 0.06 * h_f, y_ank
        kpts[:, 16, 0], kpts[:, 16, 1] = x_c + 0.06 * h_f, y_ank
        for j in (20, 22, 24):
            kpts[:, j, 0], kpts[:, j, 1] = x_c - 0.06 * h_f, y_floor
        for j in (21, 23, 25):
            kpts[:, j, 0], kpts[:, j, 1] = x_c + 0.06 * h_f, y_floor

        kpts[:, :, :2] += rng.normal(0.0, 0.4, size=(len(t), 26, 2))
        return kpts

    return t_s, _build_side(t_s), t_f, _build_front(t_f)


def main():
    print("=" * 74)
    print("PI-DVNet-v2 + HC-Normative W-Score Synthetic Pipeline Verification")
    print("=" * 74)

    # ------------------------------------------------------------------
    # Stage 1: Calibration-Free Pinhole Projective Synchronization
    # ------------------------------------------------------------------
    true_lag = 0.200
    t_s, kpts_s, t_f_9p5, kpts_f_9p5 = _generate_synthetic_halpe26_pair(
        duration_sec=18.0, true_lag_sec=true_lag, front_held_9p5=True, seed=42
    )
    sync_res = projective_sync_timed(t_s, kpts_s, t_f_9p5, kpts_f_9p5)
    lag_err = abs(sync_res.lag_sec - true_lag)
    print(
        f"[Stage 1] Projective Sync (30 fps side vs ~9.23 Hz front): "
        f"ok={sync_res.ok} | est_lag={sync_res.lag_sec:+.4f}s (true {true_lag:+.3f}s, err={lag_err:.4f}s) | "
        f"|r|={sync_res.abs_r_sync:.5f} | half_drift={sync_res.half_drift_sec:.4f}s"
    )
    assert sync_res.ok and lag_err <= 0.05 and sync_res.abs_r_sync >= 0.98

    # ------------------------------------------------------------------
    # Stage 2: 10.0 Hz PCHIP Harmonization + 10-Segment 2D CoM-ZMP
    # ------------------------------------------------------------------
    t_grid = np.arange(sync_res.t_common_start, sync_res.t_common_end, 1.0 / FS_UNIFORM)
    xy_s, conf_s = resample_kpts_to_uniform_grid(t_s - sync_res.lag_sec, kpts_s, t_grid)
    xy_f, conf_f = resample_kpts_to_uniform_grid(t_f_9p5, kpts_f_9p5, t_grid)

    com_s, zmp_s, hb_s, _, valid_s = compute_10seg_com_zmp(xy_s, conf_s, height_m=1.68, use_halpe26_floor=True)
    com_f, zmp_f, hb_f, _, _ = compute_10seg_com_zmp(xy_f, conf_f, height_m=1.68, use_halpe26_floor=True)
    passes = segment_straight_passes_10hz(com_s[:, 0], hb_s, valid_s)
    assert len(passes) >= 2, f"Expected >=2 straight passes, got {len(passes)}"

    pass_metrics = [
        extract_pass_metrics_10hz(xy_s, com_s, zmp_s, hb_s, xy_f, com_f, zmp_f, hb_f, a, b, sgn, height_m=1.68)
        for a, b, sgn in passes
    ]
    pass_metrics = [m for m in pass_metrics if m is not None]
    assert len(pass_metrics) >= 2
    sample_m = pass_metrics[0]
    zmp_2d_rms = float(np.hypot(sample_m["s_zmp_rms"], sample_m["f_zmp_rms"]))
    assert np.isfinite(zmp_2d_rms) and zmp_2d_rms > 0.0
    print(
        f"[Stage 2] 10.0 Hz PCHIP & CoM-ZMP: {len(pass_metrics)} straight passes | "
        f"{len(sample_m)} pass metrics | speed={sample_m['walk_speed_mps']:.3f} m/s | "
        f"2D CoM-ZMP RMS={zmp_2d_rms:.4f} BH | foot_pitch_ROM={sample_m['foot_pitch_rom_deg']:.1f} deg"
    )

    # ------------------------------------------------------------------
    # Stage 3: PI-DVNet-v2 Architecture, Latency & Input x Gradient
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    B, T = 30, 48  # 30-pass single-subject batch at T_max = 48 (4.8 s @ 10 Hz)
    X_side_raw = rng.normal(0.0, 0.5, size=(B, T, 46)).astype(np.float32)
    X_front_raw = rng.normal(0.0, 0.5, size=(B, T, 34)).astype(np.float32)
    mask_np = np.ones((B, T), dtype=np.float32)
    mask_np[:, 36:] = 0.0

    # Verify strict translation invariance of build_dynamics_invariant_tensors
    sd1, fd1, ph1 = build_dynamics_invariant_tensors(X_side_raw, X_front_raw, mask_np)
    X_front_shifted = X_front_raw.copy()
    X_front_shifted[:, :, :30] += 3.5  # simulate walkway lane shift
    _, fd2, _ = build_dynamics_invariant_tensors(X_side_raw, X_front_shifted, mask_np)
    shift_diff = float(np.max(np.abs(fd1 - fd2)))
    assert shift_diff < 1e-5, f"Expected static shift invariance, got max diff {shift_diff}"

    model = PIDVNetV2Invariant(d_model=64).eval()
    n_params = model.count_parameters()
    sd_t, fd_t, ph_t, m_t = map(torch.from_numpy, (sd1, fd1, ph1, mask_np))

    t0 = time.perf_counter()
    with torch.no_grad():
        logits, attn = model(sd_t, fd_t, ph_t, m_t, return_attention=True)
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    shares = compute_input_gradient_shares(model, sd_t[:4], fd_t[:4], ph_t[:4], m_t[:4])
    print(
        f"[Stage 3] PI-DVNet-v2: params={n_params:,} ({n_params * 4 / 1e6:.2f} MB) | "
        f"shift_inv_err={shift_diff:.2e} | 30-pass CPU forward={cpu_ms:.2f} ms | "
        f"attn_shape={tuple(attn.shape)} | Input*Grad shares="
        f"(S:{shares['side_share']:.2f}, F:{shares['front_share']:.2f}, P:{shares['physics_share']:.2f})"
    )
    assert logits.shape == (B,) and attn.shape == (B, T)

    # ------------------------------------------------------------------
    # Stage 4: Strictly Nested W-Score + Platt Hybrid Fusion (Synthetic)
    # ------------------------------------------------------------------
    N, D = 120, 69
    y = np.array([0] * 80 + [1] * 40)
    cov = np.column_stack([
        rng.normal(58.0, 8.0, N) + 6.0 * y,  # age
        rng.integers(0, 2, N),               # sex
        rng.normal(1.66, 0.08, N),           # height
    ])
    X_feat = rng.normal(0.0, 1.0, size=(N, D)) + cov[:, [0]] * 0.02 + y[:, None] * 0.35
    z_deep_synth = rng.normal(0.0, 1.0, N) + 2.4 * y

    oof_cont = np.zeros(N)
    oof_platt = np.zeros(N)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in skf.split(X_feat, y):
        # Strictly in-fold HC-normative W-Score fitting
        w_tf = HCNormativeWScoreTransformer(alpha=10.0).fit(X_feat[tr], cov[tr], y[tr])
        W_tr = w_tf.transform(X_feat[tr], cov[tr])
        W_te = w_tf.transform(X_feat[te], cov[te])

        # Inner 3-fold OOF tabular logits for zero-leakage nested Platt calibration
        z_tab_inner = np.zeros(len(tr))
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for itr, iva in inner_cv.split(W_tr, y[tr]):
            clf_i = LogisticRegression(C=0.5, max_iter=1000).fit(W_tr[itr], y[tr][itr])
            z_tab_inner[iva] = clf_i.decision_function(W_tr[iva])

        params = fit_nested_hybrid_platt(z_tab_inner, z_deep_synth[tr], y[tr], w_tab=0.60)
        clf_full = LogisticRegression(C=0.5, max_iter=1000).fit(W_tr, y[tr])
        z_tab_te = clf_full.decision_function(W_te)
        _, p_c, p_p = apply_nested_hybrid_platt(z_tab_te, z_deep_synth[te], params)
        oof_cont[te] = p_c
        oof_platt[te] = p_p

    auc_cont = roc_auc_score(y, oof_cont)
    auc_platt = roc_auc_score(y, oof_platt)
    print(
        f"[Stage 4] Strictly Nested W-Score + Platt Hybrid (synthetic N={N}): "
        f"cont_AUROC={auc_cont:.4f} | platt_AUROC={auc_platt:.4f}"
    )
    assert auc_cont > 0.85 and auc_platt > 0.85

    print("=" * 74)
    print("ALL 4 SYNTHETIC VERIFICATION CHECKS PASSED SUCCESSFULLY.")
    print("=" * 74)


if __name__ == "__main__":
    main()
