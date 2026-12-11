"""
sync.py — Calibration-free projective-geometry synchronization between side (s) and front (f) views.

Exploits pinhole projective geometry along the 1D gait walkway depth Z(t):
    x_s(t + lag) ~ 1 / body_height_f(t)
Works on arbitrary irregular timestamps `(t_s, t_f)` by PCHIP-interpolating both views
onto a fine 30.0 Hz temporary correlation grid (33.3 ms lag resolution), and validates
against mid-video frame drops via first-half vs second-half lag drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter


@dataclass
class SyncResult:
    ok: bool
    lag_sec: float          # positive => side leads front: s(t + lag_sec) aligns with f(t)
    lag_frames_30: int
    r_sync: float           # signed Pearson correlation
    abs_r_sync: float
    half_drift_sec: float   # |tau_H2 - tau_H1| in seconds
    t_common_start: float   # in front-camera time frame
    t_common_end: float     # in front-camera time frame
    common_duration_sec: float


def _safe_savgol(y: np.ndarray, win: int, poly: int = 2) -> np.ndarray:
    n = len(y)
    if n < 5:
        return y.copy()
    w = min(win, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return y.copy()
    return savgol_filter(y, w, poly)


def projective_sync_timed(
    t_s: np.ndarray,
    kpts_s: np.ndarray,
    t_f: np.ndarray,
    kpts_f: np.ndarray,
    score_thr: float = 0.25,
    y_is_top_down: bool = True,
    max_lag_sec: float = 1.5,
    grid_hz: float = 30.0,
) -> SyncResult:
    """
    Estimate exact temporal lag `lag_sec` such that `side(t + lag_sec)` aligns with `front(t)`.
    """
    fail = SyncResult(False, 0.0, 0, 0.0, 0.0, 999.0, 0.0, 0.0, 0.0)
    if len(t_s) < 20 or len(t_f) < 20:
        return fail

    # Side hip horizontal x_s(t)
    sx = 0.5 * (kpts_s[:, 11, 0] + kpts_s[:, 12, 0]).astype(np.float64)
    sv = (kpts_s[:, 11, 2] > score_thr) & (kpts_s[:, 12, 2] > score_thr) & (sx > 1.0)

    # Front shoulder-to-ankle pixel height h_f(t)
    f_sh = 0.5 * (kpts_f[:, 5, 1] + kpts_f[:, 6, 1]).astype(np.float64)
    f_ank = 0.5 * (kpts_f[:, 15, 1] + kpts_f[:, 16, 1]).astype(np.float64)
    fh = (f_ank - f_sh) if y_is_top_down else (f_sh - f_ank)
    fv = (
        (kpts_f[:, 5, 2] > score_thr) & (kpts_f[:, 6, 2] > score_thr)
        & (kpts_f[:, 15, 2] > score_thr) & (kpts_f[:, 16, 2] > score_thr)
        & (fh > 25.0)
    )

    if float(np.mean(sv)) < 0.4 or float(np.mean(fv)) < 0.4 or int(np.sum(sv)) < 15 or int(np.sum(fv)) < 15:
        return fail

    ts_v, sx_v = t_s[sv], sx[sv]
    tf_v, fh_v = t_f[fv], fh[fv]

    dt = 1.0 / grid_hz
    t_s_grid = np.arange(ts_v[0], ts_v[-1] + 1e-6, dt)
    t_f_grid = np.arange(tf_v[0], tf_v[-1] + 1e-6, dt)
    if len(t_s_grid) < 90 or len(t_f_grid) < 90:
        return fail

    sx_i = PchipInterpolator(ts_v, sx_v, extrapolate=False)(t_s_grid)
    fh_i = PchipInterpolator(tf_v, fh_v, extrapolate=False)(t_f_grid)
    # Fill any tiny numerical boundary NaNs via nearest edge
    sx_i = np.nan_to_num(sx_i, nan=float(np.nanmedian(sx_i)))
    fh_i = np.nan_to_num(fh_i, nan=float(np.nanmedian(fh_i)))
    fz_i = 1.0 / np.maximum(fh_i, 25.0)

    sx_n = _safe_savgol(sx_i, 31, 2)
    fz_n = _safe_savgol(fz_i, 31, 2)
    sx_n = (sx_n - sx_n.mean()) / (sx_n.std() + 1e-8)
    fz_n = (fz_n - fz_n.mean()) / (fz_n.std() + 1e-8)

    # Shift both grids to a common origin t0 = 0 in sample steps
    # Align index i_s on t_s_grid (time t_s_grid[i_s]) with i_f on t_f_grid (time t_f_grid[i_f])
    # Let lag_sec = t_s_time - t_f_time.
    # For each lag in [-max_lag_sec, +max_lag_sec] at step dt:
    max_steps = int(round(max_lag_sec * grid_hz))
    offset0 = int(round((t_f_grid[0] - t_s_grid[0]) * grid_hz))
    ls, lf = len(sx_n), len(fz_n)

    best_abs_r, best_r, best_k = -1.0, 0.0, 0
    for k in range(-max_steps, max_steps + 1):
        # We want s(t_f + k*dt) vs f(t_f) => s_idx = f_idx + offset0 + k
        shift = offset0 + k
        f0 = max(0, -shift)
        s0 = max(0, shift)
        n = min(lf - f0, ls - s0)
        if n < int(3.0 * grid_hz):
            continue
        a = sx_n[s0:s0 + n]
        b = fz_n[f0:f0 + n]
        r = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        if abs(r) > best_abs_r:
            best_abs_r, best_r, best_k = abs(r), r, k

    if best_abs_r < 0.0:
        return fail

    # First-half vs second-half drift check
    sgn = 1.0 if best_r >= 0 else -1.0
    shift_best = offset0 + best_k
    f0_all = max(0, -shift_best)
    s0_all = max(0, shift_best)
    n_ov = min(lf - f0_all, ls - s0_all)

    def half_k(frac0: float, frac1: float) -> int:
        fa = f0_all + int(n_ov * frac0)
        fb = f0_all + int(n_ov * frac1)
        br, bk = -2.0, best_k
        for k in range(best_k - 18, best_k + 19):
            sh = offset0 + k
            sa = fa + sh
            sb = fb + sh
            if sa < 0 or sb > ls or (fb - fa) < int(1.5 * grid_hz):
                continue
            a = sx_n[sa:sb]
            b = fz_n[fa:fb]
            r = sgn * float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            if r > br:
                br, bk = r, k
        return bk

    k_h1 = half_k(0.0, 0.5)
    k_h2 = half_k(0.5, 1.0)
    half_drift_sec = abs(k_h2 - k_h1) / grid_hz
    lag_sec = best_k / grid_hz

    # Common overlap in front-camera time frame: t_f in [t_f[0], t_f[-1]] AND t_f + lag_sec in [t_s[0], t_s[-1]]
    t_start = max(float(t_f[0]), float(t_s[0]) - lag_sec)
    t_end = min(float(t_f[-1]), float(t_s[-1]) - lag_sec)
    dur = max(0.0, t_end - t_start)

    ok = (best_abs_r >= 0.75) and (half_drift_sec <= 0.45) and (dur >= 3.0)
    return SyncResult(
        ok=ok,
        lag_sec=round(lag_sec, 4),
        lag_frames_30=int(best_k),
        r_sync=round(best_r, 5),
        abs_r_sync=round(best_abs_r, 5),
        half_drift_sec=round(half_drift_sec, 4),
        t_common_start=round(t_start, 4),
        t_common_end=round(t_end, 4),
        common_duration_sec=round(dur, 4),
    )
