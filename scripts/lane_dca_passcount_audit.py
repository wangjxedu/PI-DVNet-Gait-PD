#!/usr/bin/env python3
"""
Phase 4 Step 12: Independent Code-Audit Verification Suite (Zero-Leakage)
=========================================================================
Resolves all three empirical questions from independent audit:
  A. TRUE WITHIN-SUBJECT PAIRED PASS-LEVEL WALKWAY-LANE AUDIT (372 paired subjects: 282 HC + 90 PD OFF)
     + PURE SINGLE-LANE SCREENING (Pure Right-Walkway n=399, Pure Left-Walkway n=380):
       Evaluates PI-DVNet-v1 (raw), CrossAttn-BiGRU (raw), Dual-View Transformer (raw),
       Dual-View ST-GCN, PI-DVNet-v2 (dynamics-invariant), Pass-Level W-Score, and
       Strictly Nested Pass-Level Hybrid on each subject's LEFT passes (fx<650) vs RIGHT passes (fx>700).
  B. EQUAL-FOOTING STRICTLY NESTED INNER-3-FOLD PLATT CALIBRATION & 17-THRESHOLD DCA:
       Fits 2-parameter Platt scaling identically on strictly out-of-training inner 3-fold logits
       inside each outer fold for Proposed Hybrid, PI-DVNet-v2, Tabular W-Score, and Dual-View ST-GCN.
       Reports raw vs Platt AUROC, ECE, Brier, operating points, and 17-threshold (0.05..0.85) DCA.
  C. 100% STRICTLY NESTED SHORT-INPUT SENSITIVITY CURVE (CONTIGUOUS FIRST-K & RANDOM-K):
       Uses exclusively inner-3-fold standardization (zero global OOF leakage) to evaluate
       contiguous first-k passes, contiguous first-k right-lane passes, and 40-repeat random-k passes
       for k in {1, 2, 4, 6, 10, 15, All}, on both Full (n=407) and Complete 93-Pair Match (n=186).

Saves:
  data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/audit_lane_dca_shortclip_nested.json
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))

eval_mod = importlib.import_module("04_evaluate_jbhi_v2_rtmpose26")
v1_mod = importlib.import_module("07_train_jbhi_pidvnet_and_baselines")
v2_mod = importlib.import_module("07b_train_pidvnet_v2_invariant")
ext_mod = importlib.import_module("04_run_extra_baselines_and_ablations")
aud_mod = importlib.import_module("06_jbhi_reviewer_audit_suite")
nest_mod = importlib.import_module("strict_nested_cv_audit")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
INTER = V2_DIR / "paper1_jbhi_assets" / "intermediate"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def logit_safe(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_dca(y_true: np.ndarray, probs: np.ndarray, thrs: np.ndarray) -> List[float]:
    n = len(y_true)
    out = []
    for pt in thrs:
        pred = (probs >= pt).astype(int)
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        out.append(round(float(nb), 5))
    return out


def compute_pair_fx_map(aud_df: pd.DataFrame) -> Dict[str, float]:
    fx_map = {}
    for r in aud_df.itertuples():
        p = V2_DIR / "skeletons" / str(r.subject_id) / f"{r.record_id_f}.npz"
        if not p.exists():
            continue
        kf = np.load(p, allow_pickle=False)["kpts_walker"][:, 11:13, :]
        vf = (kf[:, 0, 2] > 0.3) & (kf[:, 1, 2] > 0.3)
        if vf.sum() >= 10:
            fx_map[str(r.pair_key)] = float(np.median(0.5 * (kf[vf, 0, 0] + kf[vf, 1, 0])))
    return fx_map


def agg_pass_by_lane(
    pass_logits: np.ndarray,
    pass_sids: np.ndarray,
    pass_lane: np.ndarray,
    target_sids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean pass logit per subject separately for left (lane==1) and right (lane==0) passes."""
    left_map, right_map = {}, {}
    for lg, s, ln in zip(pass_logits, pass_sids, pass_lane):
        if ln == 1:
            left_map.setdefault(s, []).append(float(lg))
        elif ln == 0:
            right_map.setdefault(s, []).append(float(lg))
    z_left = np.array([np.mean(left_map[s]) if s in left_map else np.nan for s in target_sids], dtype=np.float64)
    z_right = np.array([np.mean(right_map[s]) if s in right_map else np.nan for s in target_sids], dtype=np.float64)
    return z_left, z_right


def summarize_paired_lane(
    name: str,
    z_left: np.ndarray,
    z_right: np.ndarray,
    y_main: np.ndarray,
    use_sigmoid: bool = True,
) -> Dict:
    p_l = sigmoid(z_left) if use_sigmoid else z_left
    p_r = sigmoid(z_right) if use_sigmoid else z_right

    m_pd = (y_main == 1) & np.isfinite(p_l) & np.isfinite(p_r)
    m_hc = (y_main == 0) & np.isfinite(p_l) & np.isfinite(p_r)
    m_right_all = np.isfinite(z_right)
    m_left_all = np.isfinite(z_left)

    d_pd = p_l[m_pd] - p_r[m_pd]
    d_hc = p_l[m_hc] - p_r[m_hc]
    _, p_w_pd = wilcoxon(p_l[m_pd], p_r[m_pd])
    _, p_w_hc = wilcoxon(p_l[m_hc], p_r[m_hc])
    rho_pd, _ = spearmanr(z_left[m_pd], z_right[m_pd])
    rho_hc, _ = spearmanr(z_left[m_hc], z_right[m_hc])
    # Also paired difference on standardized logit scale (avoids sigmoid saturation artifact!)
    dz_pd = z_left[m_pd] - z_right[m_pd]
    dz_hc = z_left[m_hc] - z_right[m_hc]

    auc_right = float(roc_auc_score(y_main[m_right_all], z_right[m_right_all]))
    auc_left = float(roc_auc_score(y_main[m_left_all], z_left[m_left_all]))

    return {
        "model": name,
        "pure_right_n": int(m_right_all.sum()),
        "pure_right_auc": round(auc_right, 4),
        "pure_left_n": int(m_left_all.sum()),
        "pure_left_auc": round(auc_left, 4),
        "pd_paired_n": int(m_pd.sum()),
        "pd_mean_dP_L_minus_R": round(float(np.mean(d_pd)), 4),
        "pd_med_dP_L_minus_R": round(float(np.median(d_pd)), 4),
        "pd_mean_abs_dP": round(float(np.mean(np.abs(d_pd))), 4),
        "pd_wilcoxon_p": round(float(p_w_pd), 4),
        "pd_mean_dLogit": round(float(np.mean(dz_pd)), 4),
        "pd_spearman_LR": round(float(rho_pd), 4),
        "hc_paired_n": int(m_hc.sum()),
        "hc_mean_dP_L_minus_R": round(float(np.mean(d_hc)), 4),
        "hc_med_dP_L_minus_R": round(float(np.median(d_hc)), 4),
        "hc_mean_abs_dP": round(float(np.mean(np.abs(d_hc))), 4),
        "hc_wilcoxon_p": round(float(p_w_hc), 4),
        "hc_mean_dLogit": round(float(np.mean(dz_hc)), 4),
        "hc_spearman_LR": round(float(rho_hc), 4),
    }


def main():
    t0 = time.time()
    print(f"=== Phase 4 Step 12: Lane + Equal-Footing DCA + Nested Short-Clip Audit (Device={DEVICE}) ===", flush=True)

    # 1. Load metadata, session table, pass features, and tensors
    df_sess = pd.read_csv(V2_DIR / "features" / "session_features_v2.csv", keep_default_na=False, na_values=[""])
    df_pd_hc = df_sess[
        ((df_sess["cohort"] == "HC") & (df_sess["medication_state"] == "NA"))
        | ((df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF"))
    ].copy().sort_values("subject_id").reset_index(drop=True)

    sids_main = df_pd_hc["subject_id"].astype(str).values
    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    D_main = eval_mod.prep_demographics(df_pd_hc)
    full_cols = (
        eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_C_SAG_ZMP
        + eval_mod.DOMAIN_D_CORONAL_2DZMP + eval_mod.DOMAIN_E_TURNING + eval_mod.DOMAIN_F_FOOT_MOS
    )
    X_sess_main = df_pd_hc[full_cols].values.astype(np.float64)

    # Complete 93-pair mask from strict_nested_oof_preds.csv
    oof_prev = pd.read_csv(INTER / "strict_nested_oof_preds.csv").sort_values("subject_id").reset_index(drop=True)
    assert np.array_equal(oof_prev["subject_id"].astype(str).values, sids_main)
    matched93 = oof_prev["in_matched93"].values.astype(bool)

    # Exact video-level & pass-level lane labels (left: fx < 650, right: fx > 700, mid: -1)
    aud = pd.read_csv(V2_DIR / "features" / "pair_sync_audit_v2.csv", keep_default_na=False)
    aud = aud[aud["sync_ok"].astype(str).str.lower() == "true"].copy()
    aud_pri = aud[
        ((aud["cohort"] == "HC") & (aud["medication_state"] == "NA"))
        | ((aud["cohort"] == "PD") & (aud["medication_state"] == "OFF"))
    ].copy()
    fx_map = compute_pair_fx_map(aud_pri)

    # Load pass tensors & pass features (verified 1:1 aligned!)
    d_npz = np.load(v2_mod.TENSOR_NPZ, allow_pickle=False)
    X_s_raw_all = d_npz["X_side"].astype(np.float32)
    X_f_raw_all = d_npz["X_front"].astype(np.float32)
    mask_all = d_npz["mask"].astype(np.float32)
    s_dyn_all, f_dyn_all, phys_all = v2_mod.build_dynamics_invariant_tensors(
        d_npz["X_side"], d_npz["X_front"], d_npz["mask"]
    )
    df_meta = pd.read_csv(v2_mod.TENSOR_META, keep_default_na=False, na_values=[""])
    pf = pd.read_csv(V2_DIR / "features" / "pass_features_v2.csv", keep_default_na=False, low_memory=False)
    assert np.array_equal(df_meta["pair_key"].values, pf["pair_key"].values)

    m_pri = (
        ((df_meta["cohort"] == "HC") & (df_meta["medication_state"] == "NA"))
        | ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "OFF"))
    ).values

    pri_meta = df_meta.loc[m_pri].reset_index(drop=True)
    pri_pf = pf.loc[m_pri].reset_index(drop=True)
    pri_sids = pri_meta["subject_id"].astype(str).values
    pri_y = (pri_meta["cohort"] == "PD").astype(np.float32).values
    pri_fx = pri_meta["pair_key"].map(fx_map).values.astype(np.float64)
    pri_lane = np.where(pri_fx < 650.0, 1, np.where(pri_fx > 700.0, 0, -1))
    pri_dur = pri_meta["pass_len"].values.astype(np.float64) / 10.0  # pure walking pass duration at 10 Hz

    # Average elapsed clinic time per pass (including turnarounds) from pair_sync_audit
    valid_dur = aud_pri[aud_pri["n_passes"].astype(float) > 0]
    sec_per_pass_clinic = float(np.median(valid_dur["common_dur_sec"].astype(float) / valid_dur["n_passes"].astype(float)))
    print(f"Loaded {len(pri_sids)} primary passes (left={int((pri_lane==1).sum())}, right={int((pri_lane==0).sum())}, mid={int((pri_lane==-1).sum())}); clinic sec/pass={sec_per_pass_clinic:.2f}s", flush=True)

    Xs_pri, Xf_pri, mk_pri = X_s_raw_all[m_pri], X_f_raw_all[m_pri], mask_all[m_pri]
    sd_pri, fd_pri, ph_pri = s_dyn_all[m_pri], f_dyn_all[m_pri], phys_all[m_pri]

    # Pass-level tabular features (intersection of full_cols available in pass_features_v2.csv)
    pass_feat_cols = [c for c in full_cols if c in pri_pf.columns]
    X_pf_raw = pri_pf[pass_feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    # Strictly straight-pass-only columns for Audit C (excluding whole-video turning metrics)
    pass_noturn_cols = [c for c in pass_feat_cols if c not in eval_mod.DOMAIN_E_TURNING]
    X_pf_noturn_raw = pri_pf[pass_noturn_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    print(f"Pass-level tabular features available: {len(pass_feat_cols)} / {len(full_cols)} (straight-pass-only Audit C: {len(pass_noturn_cols)})", flush=True)

    # Pre-group pass indices per subject in exact chronological recording order (pair_key, pass_idx)
    pri_order_idx = np.lexsort((pri_meta["pass_idx"].values.astype(int), pri_meta["pair_key"].astype(str).values))
    subj_pass_idx = {s: [] for s in sids_main}
    subj_right_pass_idx = {s: [] for s in sids_main}
    subj_left_pass_idx = {s: [] for s in sids_main}
    for idx_p in pri_order_idx:
        s = pri_sids[idx_p]
        if s in subj_pass_idx:
            subj_pass_idx[s].append(idx_p)
            if pri_lane[idx_p] == 0:
                subj_right_pass_idx[s].append(idx_p)
            elif pri_lane[idx_p] == 1:
                subj_left_pass_idx[s].append(idx_p)

    # Build pass-level full medians, left-only medians, right-only medians for Branch A pass-level audit
    X_pass_all_med = np.full((len(sids_main), len(pass_feat_cols)), np.nan, dtype=np.float64)
    X_pass_noturn_all_med = np.full((len(sids_main), len(pass_noturn_cols)), np.nan, dtype=np.float64)
    X_pass_left_med = np.full((len(sids_main), len(pass_feat_cols)), np.nan, dtype=np.float64)
    X_pass_right_med = np.full((len(sids_main), len(pass_feat_cols)), np.nan, dtype=np.float64)
    has_left = np.zeros(len(sids_main), dtype=bool)
    has_right = np.zeros(len(sids_main), dtype=bool)
    for i, s in enumerate(sids_main):
        X_pass_all_med[i] = np.nanmedian(X_pf_raw[subj_pass_idx[s]], axis=0)
        X_pass_noturn_all_med[i] = np.nanmedian(X_pf_noturn_raw[subj_pass_idx[s]], axis=0)
        if len(subj_left_pass_idx[s]) > 0:
            X_pass_left_med[i] = np.nanmedian(X_pf_raw[subj_left_pass_idx[s]], axis=0)
            has_left[i] = True
        if len(subj_right_pass_idx[s]) > 0:
            X_pass_right_med[i] = np.nanmedian(X_pf_raw[subj_right_pass_idx[s]], axis=0)
            has_right[i] = True

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(sids_main)), y_main))

    # =========================================================================
    # MAIN OUTER 5-FOLD x INNER 3-FOLD STRICT NESTED LOOP
    # =========================================================================
    # Per-pass OOF logits for ALL deep models
    pass_oof_v2 = np.full(len(pri_sids), np.nan, dtype=np.float64)
    pass_oof_v1 = np.full(len(pri_sids), np.nan, dtype=np.float64)
    pass_oof_bigru = np.full(len(pri_sids), np.nan, dtype=np.float64)
    pass_oof_trans = np.full(len(pri_sids), np.nan, dtype=np.float64)
    pass_oof_stgcn = np.full(len(pri_sids), np.nan, dtype=np.float64)

    # Session-level & pass-level OOF logits + equal-footing nested Platt probabilities
    z_tab_sess_oof = np.zeros(len(sids_main), dtype=np.float64)
    z_tab_pass_oof = np.zeros(len(sids_main), dtype=np.float64)
    z_tab_pass_left_oof = np.full(len(sids_main), np.nan, dtype=np.float64)
    z_tab_pass_right_oof = np.full(len(sids_main), np.nan, dtype=np.float64)

    z_v2_oof = np.zeros(len(sids_main), dtype=np.float64)
    z_stgcn_oof = np.zeros(len(sids_main), dtype=np.float64)
    z_hyb_sess_oof = np.zeros(len(sids_main), dtype=np.float64)

    p_platt_hyb = np.zeros(len(sids_main), dtype=np.float64)
    p_platt_v2 = np.zeros(len(sids_main), dtype=np.float64)
    p_platt_tab = np.zeros(len(sids_main), dtype=np.float64)
    p_platt_stgcn = np.zeros(len(sids_main), dtype=np.float64)

    # Store per-fold nested standardization (pass-level Branch A + Branch B) & outer pass-level Branch A models
    fold_pass_tab_models = []
    fold_nested_pass_std = []
    fold_pass_noturn_models = []
    fold_nested_noturn_std = []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        ft0 = time.time()
        tr_subjs = sids_main[tr_idx]
        tr_y = y_main[tr_idx]
        te_subjs = sids_main[te_idx]
        p_tr_outer = np.isin(pri_sids, tr_subjs)
        p_te_outer = np.isin(pri_sids, te_subjs)

        # --- INNER 3-FOLD CV STRICTLY INSIDE OUTER tr_idx (for Hybrid std + Equal-Footing Platt!) ---
        in3 = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=1000 + fi).split(np.zeros(len(tr_idx)), tr_y))
        z_tab_s_in = np.zeros(len(tr_idx), dtype=np.float64)
        z_tab_p_in = np.zeros(len(tr_idx), dtype=np.float64)
        z_tab_nt_in = np.zeros(len(tr_idx), dtype=np.float64)
        z_v2_in = np.zeros(len(tr_idx), dtype=np.float64)
        z_stgcn_in = np.zeros(len(tr_idx), dtype=np.float64)

        for ii, (itr, iva) in enumerate(in3):
            g_itr = tr_idx[itr]
            g_iva = tr_idx[iva]
            # Inner session Branch A
            m_ts = nest_mod.fit_branch_a(X_sess_main[g_itr], D_main[g_itr], y_main[g_itr], seed=42 + fi * 10 + ii)
            z_tab_s_in[iva] = nest_mod.predict_branch_a_logit(m_ts, X_sess_main[g_iva], D_main[g_iva])
            # Inner pass-level Branch A (lane audit) + strictly no-turning pass-level Branch A (Audit C short-input)
            m_tp = nest_mod.fit_branch_a(X_pass_all_med[g_itr], D_main[g_itr], y_main[g_itr], seed=42 + fi * 10 + ii)
            z_tab_p_in[iva] = nest_mod.predict_branch_a_logit(m_tp, X_pass_all_med[g_iva], D_main[g_iva])
            m_tnt = nest_mod.fit_branch_a(X_pass_noturn_all_med[g_itr], D_main[g_itr], y_main[g_itr], seed=42 + fi * 10 + ii)
            z_tab_nt_in[iva] = nest_mod.predict_branch_a_logit(m_tnt, X_pass_noturn_all_med[g_iva], D_main[g_iva])
            # Inner PI-DVNet-v2
            itr_sids = sids_main[g_itr]
            iva_sids = sids_main[g_iva]
            p_itr = np.isin(pri_sids, itr_sids)
            p_iva = np.isin(pri_sids, iva_sids)
            m_v2_i, norms_v2_i, _ = nest_mod.train_pidvnet_gpu(
                sd_pri[p_itr], fd_pri[p_itr], ph_pri[p_itr], mk_pri[p_itr],
                pri_y[p_itr], pri_sids[p_itr], itr_sids, y_main[g_itr],
                seed=5000 + fi * 100 + ii * 17, epochs=28, inner_splits=5,
            )
            ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_v2_i
            plog_i = nest_mod.predict_gpu_pidvnet(
                m_v2_i,
                torch.from_numpy(v2_mod.apply_norm(sd_pri[p_iva], mk_pri[p_iva], ms_s, ss_s)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(fd_pri[p_iva], mk_pri[p_iva], ms_f, ss_f)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(ph_pri[p_iva], mk_pri[p_iva], ms_p, ss_p)).to(DEVICE),
                torch.from_numpy(mk_pri[p_iva]).to(DEVICE),
            )
            z_v2_in[iva] = v2_mod.agg_subject(plog_i, pri_sids[p_iva], iva_sids.tolist())
            # Inner ST-GCN (for equal-footing nested Platt calibration in DCA)
            m_sg_i, norms_sg_i = nest_mod.train_raw_baseline_gpu(
                ext_mod.DualViewSTGCN, Xs_pri[p_itr], Xf_pri[p_itr], mk_pri[p_itr],
                pri_y[p_itr], pri_sids[p_itr], itr_sids, y_main[g_itr],
                seed=6000 + fi * 100 + ii * 17, epochs=26,
            )
            plog_sg_i = nest_mod.predict_raw_baseline_gpu(m_sg_i, norms_sg_i, Xs_pri[p_iva], Xf_pri[p_iva], mk_pri[p_iva])
            z_stgcn_in[iva] = v2_mod.agg_subject(plog_sg_i, pri_sids[p_iva], iva_sids.tolist())

        # Fit strictly nested standardization & 2-parameter Platt scalers on inner-3-fold logits ONLY!
        zt_s_mu, zt_s_sd = float(np.mean(z_tab_s_in)), float(np.std(z_tab_s_in) + 1e-6)
        zt_p_mu, zt_p_sd = float(np.mean(z_tab_p_in)), float(np.std(z_tab_p_in) + 1e-6)
        zt_nt_mu, zt_nt_sd = float(np.mean(z_tab_nt_in)), float(np.std(z_tab_nt_in) + 1e-6)
        zd_mu, zd_sd = float(np.mean(z_v2_in)), float(np.std(z_v2_in) + 1e-6)
        fold_nested_pass_std.append((zt_p_mu, zt_p_sd, zd_mu, zd_sd))
        fold_nested_noturn_std.append((zt_nt_mu, zt_nt_sd, zd_mu, zd_sd))

        z_hyb_s_in = 0.60 * ((z_tab_s_in - zt_s_mu) / zt_s_sd) + 0.40 * ((z_v2_in - zd_mu) / zd_sd)
        platt_hyb = LogisticRegression(C=1e4, max_iter=1000).fit(z_hyb_s_in.reshape(-1, 1), tr_y)
        platt_v2 = LogisticRegression(C=1e4, max_iter=1000).fit(z_v2_in.reshape(-1, 1), tr_y)
        platt_tab = LogisticRegression(C=1e4, max_iter=1000).fit(z_tab_s_in.reshape(-1, 1), tr_y)
        platt_stgcn = LogisticRegression(C=1e4, max_iter=1000).fit(z_stgcn_in.reshape(-1, 1), tr_y)

        # --- OUTER FOLD MODELS (trained on full outer tr_idx, evaluated untouched on outer te_idx) ---
        # 1) Outer Branch A (session + pass-level)
        m_ts_out = nest_mod.fit_branch_a(X_sess_main[tr_idx], D_main[tr_idx], tr_y, seed=42 + fi)
        z_tab_sess_oof[te_idx] = nest_mod.predict_branch_a_logit(m_ts_out, X_sess_main[te_idx], D_main[te_idx])

        m_tp_out = nest_mod.fit_branch_a(X_pass_all_med[tr_idx], D_main[tr_idx], tr_y, seed=42 + fi)
        fold_pass_tab_models.append((m_tp_out, te_idx))
        m_tnt_out = nest_mod.fit_branch_a(X_pass_noturn_all_med[tr_idx], D_main[tr_idx], tr_y, seed=42 + fi)
        fold_pass_noturn_models.append((m_tnt_out, te_idx))
        z_tab_pass_oof[te_idx] = nest_mod.predict_branch_a_logit(m_tp_out, X_pass_all_med[te_idx], D_main[te_idx])
        te_hl = te_idx[has_left[te_idx]]
        te_hr = te_idx[has_right[te_idx]]
        z_tab_pass_left_oof[te_hl] = nest_mod.predict_branch_a_logit(m_tp_out, X_pass_left_med[te_hl], D_main[te_hl])
        z_tab_pass_right_oof[te_hr] = nest_mod.predict_branch_a_logit(m_tp_out, X_pass_right_med[te_hr], D_main[te_hr])

        # 2) Outer PI-DVNet-v2
        m_v2_out, norms_v2_out, _ = nest_mod.train_pidvnet_gpu(
            sd_pri[p_tr_outer], fd_pri[p_tr_outer], ph_pri[p_tr_outer], mk_pri[p_tr_outer],
            pri_y[p_tr_outer], pri_sids[p_tr_outer], tr_subjs, tr_y,
            seed=2026 + fi * 100, epochs=28, inner_splits=6,
        )
        ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_v2_out
        plog_v2_te = nest_mod.predict_gpu_pidvnet(
            m_v2_out,
            torch.from_numpy(v2_mod.apply_norm(sd_pri[p_te_outer], mk_pri[p_te_outer], ms_s, ss_s)).to(DEVICE),
            torch.from_numpy(v2_mod.apply_norm(fd_pri[p_te_outer], mk_pri[p_te_outer], ms_f, ss_f)).to(DEVICE),
            torch.from_numpy(v2_mod.apply_norm(ph_pri[p_te_outer], mk_pri[p_te_outer], ms_p, ss_p)).to(DEVICE),
            torch.from_numpy(mk_pri[p_te_outer]).to(DEVICE),
        )
        pass_oof_v2[p_te_outer] = plog_v2_te
        z_v2_oof[te_idx] = v2_mod.agg_subject(plog_v2_te, pri_sids[p_te_outer], te_subjs.tolist())

        # 3) Outer Raw Baselines for Pass-Level Lane Audit + ST-GCN DCA
        for cls_obj, target_arr, seed_base in [
            (v1_mod.PIDVNet, pass_oof_v1, 7100),
            (v1_mod.DualViewCrossAttnBiGRU, pass_oof_bigru, 7200),
            (ext_mod.DualViewTransformer, pass_oof_trans, 7300),
            (ext_mod.DualViewSTGCN, pass_oof_stgcn, 7400),
        ]:
            m_r, norms_r = nest_mod.train_raw_baseline_gpu(
                cls_obj, Xs_pri[p_tr_outer], Xf_pri[p_tr_outer], mk_pri[p_tr_outer],
                pri_y[p_tr_outer], pri_sids[p_tr_outer], tr_subjs, tr_y,
                seed=seed_base + fi * 100, epochs=26,
            )
            target_arr[p_te_outer] = nest_mod.predict_raw_baseline_gpu(
                m_r, norms_r, Xs_pri[p_te_outer], Xf_pri[p_te_outer], mk_pri[p_te_outer]
            )
        z_stgcn_oof[te_idx] = v2_mod.agg_subject(pass_oof_stgcn[p_te_outer], pri_sids[p_te_outer], te_subjs.tolist())

        # 4) Apply untouched nested Hybrid & Equal-Footing Platt calibrators to outer test fold!
        z_hyb_sess_oof[te_idx] = 0.60 * ((z_tab_sess_oof[te_idx] - zt_s_mu) / zt_s_sd) + 0.40 * ((z_v2_oof[te_idx] - zd_mu) / zd_sd)
        p_platt_hyb[te_idx] = platt_hyb.predict_proba(z_hyb_sess_oof[te_idx].reshape(-1, 1))[:, 1]
        p_platt_v2[te_idx] = platt_v2.predict_proba(z_v2_oof[te_idx].reshape(-1, 1))[:, 1]
        p_platt_tab[te_idx] = platt_tab.predict_proba(z_tab_sess_oof[te_idx].reshape(-1, 1))[:, 1]
        p_platt_stgcn[te_idx] = platt_stgcn.predict_proba(z_stgcn_oof[te_idx].reshape(-1, 1))[:, 1]

        print(f"  Outer Fold {fi} done in {time.time()-ft0:.1f}s | Hyb AUC={roc_auc_score(y_main[te_idx], z_hyb_sess_oof[te_idx]):.4f} | v2 AUC={roc_auc_score(y_main[te_idx], z_v2_oof[te_idx]):.4f}", flush=True)

    # =========================================================================
    # AUDIT A: WITHIN-SUBJECT PAIRED PASS-LEVEL WALKWAY-LANE INVARIANCE
    # =========================================================================
    print("\n================ AUDIT A: WITHIN-SUBJECT PAIRED WALKWAY-LANE INVARIANCE ================", flush=True)
    lane_rows = []
    for mname, parr in [
        ("PI-DVNet-v1 (Raw Coords)", pass_oof_v1),
        ("CrossAttn-BiGRU (Raw)", pass_oof_bigru),
        ("Dual-View Transformer (Raw)", pass_oof_trans),
        ("Dual-View ST-GCN (26pt)", pass_oof_stgcn),
        ("PI-DVNet-v2 (Invariant)", pass_oof_v2),
    ]:
        zl, zr = agg_pass_by_lane(parr, pri_sids, pri_lane, sids_main)
        lane_rows.append(summarize_paired_lane(mname, zl, zr, y_main, use_sigmoid=True))

    # Pass-Level Tabular W-Score
    lane_rows.append(summarize_paired_lane("Tabular W-Score (Pass-Level)", z_tab_pass_left_oof, z_tab_pass_right_oof, y_main, use_sigmoid=True))

    # Strictly Nested Pass-Level Hybrid on Left-only vs Right-only passes
    v2_zl, v2_zr = agg_pass_by_lane(pass_oof_v2, pri_sids, pri_lane, sids_main)
    hyb_zl = np.full(len(sids_main), np.nan, dtype=np.float64)
    hyb_zr = np.full(len(sids_main), np.nan, dtype=np.float64)
    for fi, (_, te_idx) in enumerate(folds):
        zt_p_mu, zt_p_sd, zd_mu, zd_sd = fold_nested_pass_std[fi]
        hyb_zl[te_idx] = 0.60 * ((z_tab_pass_left_oof[te_idx] - zt_p_mu) / zt_p_sd) + 0.40 * ((v2_zl[te_idx] - zd_mu) / zd_sd)
        hyb_zr[te_idx] = 0.60 * ((z_tab_pass_right_oof[te_idx] - zt_p_mu) / zt_p_sd) + 0.40 * ((v2_zr[te_idx] - zd_mu) / zd_sd)
    lane_rows.append(summarize_paired_lane("Proposed Hybrid (Nested Pass)", hyb_zl, hyb_zr, y_main, use_sigmoid=True))

    for r in lane_rows:
        print(
            f"  {r['model']:30s} | RightAUC({r['pure_right_n']})={r['pure_right_auc']:.4f} | LeftAUC({r['pure_left_n']})={r['pure_left_auc']:.4f} | "
            f"PD({r['pd_paired_n']}) dP={r['pd_mean_dP_L_minus_R']:+.4f} (|dP|={r['pd_mean_abs_dP']:.4f}, p={r['pd_wilcoxon_p']:.4f}, rho={r['pd_spearman_LR']:.3f}) | "
            f"HC({r['hc_paired_n']}) dP={r['hc_mean_dP_L_minus_R']:+.4f} (|dP|={r['hc_mean_abs_dP']:.4f}, p={r['hc_wilcoxon_p']:.4f})",
            flush=True,
        )

    # =========================================================================
    # AUDIT B: EQUAL-FOOTING STRICTLY NESTED PLATT CALIBRATION & DCA
    # =========================================================================
    print("\n================ AUDIT B: EQUAL-FOOTING STRICTLY NESTED PLATT & DCA ================", flush=True)
    thrs = np.round(np.arange(0.05, 0.86, 0.05), 2)
    prev = float(np.mean(y_main))
    dca_out = {
        "thresholds": thrs.tolist(),
        "treat_all": [round(float(prev - (1.0 - prev) * (pt / (1.0 - pt))), 5) for pt in thrs],
        "treat_none": [0.0 for _ in thrs],
        "models": {},
    }
    for mkey, z_raw, p_cal in [
        ("Proposed_Hybrid", z_hyb_sess_oof, p_platt_hyb),
        ("PI_DVNet_v2", z_v2_oof, p_platt_v2),
        ("Tabular_WScore", z_tab_sess_oof, p_platt_tab),
        ("DualView_STGCN", z_stgcn_oof, p_platt_stgcn),
    ]:
        p_raw = sigmoid(z_raw)
        nb_cal = compute_dca(y_main, p_cal, thrs)
        nb_raw = compute_dca(y_main, p_raw, thrs)
        op50 = nest_mod.op_metrics(y_main, (p_cal >= 0.50).astype(int))
        rec = {
            "raw_auc": round(float(roc_auc_score(y_main, z_raw)), 4),
            "nested_platt_auc": round(float(roc_auc_score(y_main, p_cal)), 4),
            "raw_ece": round(float(aud_mod.compute_ece(y_main, p_raw, 10)), 4),
            "nested_platt_ece": round(float(aud_mod.compute_ece(y_main, p_cal, 10)), 4),
            "raw_brier": round(float(brier_score_loss(y_main, p_raw)), 4),
            "nested_platt_brier": round(float(brier_score_loss(y_main, p_cal)), 4),
            "op_050": op50,
            "dca_nested_platt": nb_cal,
            "dca_raw": nb_raw,
            "mean_nb_nested_platt": round(float(np.mean(nb_cal)), 5),
            "nb_pt020_nested_platt": nb_cal[3],
        }
        dca_out["models"][mkey] = rec
        print(
            f"  {mkey:16s} | RawAUC={rec['raw_auc']:.4f} | PlattAUC={rec['nested_platt_auc']:.4f} | "
            f"ECE={rec['raw_ece']:.4f}->{rec['nested_platt_ece']:.4f} | Brier={rec['nested_platt_brier']:.4f} | "
            f"Acc@0.5={op50['acc']*100:.2f}% F1={op50['f1']*100:.2f}% | MeanNB={rec['mean_nb_nested_platt']:.5f} (pt0.20={rec['nb_pt020_nested_platt']:.5f})",
            flush=True,
        )

    nb_h = np.array(dca_out["models"]["Proposed_Hybrid"]["dca_nested_platt"])
    nb_v = np.array(dca_out["models"]["PI_DVNet_v2"]["dca_nested_platt"])
    dca_out["hybrid_vs_v2_nested_platt_summary"] = {
        "hybrid_wins": int(np.sum(nb_h > nb_v)),
        "ties": int(np.sum(nb_h == nb_v)),
        "v2_wins": int(np.sum(nb_v > nb_h)),
        "max_abs_diff": round(float(np.max(np.abs(nb_h - nb_v))), 5),
        "mean_diff_hyb_minus_v2": round(float(np.mean(nb_h - nb_v)), 5),
    }
    print(f"  Equal-footing Platt DCA: Hybrid vs PI-DVNet-v2 -> wins={dca_out['hybrid_vs_v2_nested_platt_summary']}", flush=True)

    # =========================================================================
    # AUDIT C: 100% STRICTLY NESTED SHORT-INPUT SENSITIVITY CURVE
    # =========================================================================
    print("\n================ AUDIT C: 100% STRICTLY NESTED SHORT-INPUT SENSITIVITY ================", flush=True)
    k_list = [1, 2, 4, 6, 10, 15, 999]

    def eval_pass_subset(selected_indices_per_subj: List[List[int]], valid_mask: np.ndarray | None = None) -> Dict:
        X_sub = np.full((len(sids_main), len(pass_noturn_cols)), np.nan, dtype=np.float64)
        zd_sub = np.full(len(sids_main), np.nan, dtype=np.float64)
        walk_secs = []
        n_used = []
        for i, idxs in enumerate(selected_indices_per_subj):
            if len(idxs) == 0:
                continue
            X_sub[i] = np.nanmedian(X_pf_noturn_raw[idxs], axis=0)
            zd_sub[i] = float(np.mean(pass_oof_v2[idxs]))
            walk_secs.append(float(np.sum(pri_dur[idxs])))
            n_used.append(len(idxs))

        zt_sub = np.full(len(sids_main), np.nan, dtype=np.float64)
        zh_sub = np.full(len(sids_main), np.nan, dtype=np.float64)
        for fi, (m_tnt_out, te_idx) in enumerate(fold_pass_noturn_models):
            zt_nt_mu, zt_nt_sd, zd_mu, zd_sd = fold_nested_noturn_std[fi]
            ok_te = te_idx[np.isfinite(zd_sub[te_idx])]
            zt_sub[ok_te] = nest_mod.predict_branch_a_logit(m_tnt_out, X_sub[ok_te], D_main[ok_te])
            zh_sub[ok_te] = 0.60 * ((zt_sub[ok_te] - zt_nt_mu) / zt_nt_sd) + 0.40 * ((zd_sub[ok_te] - zd_mu) / zd_sd)

        m_ok = np.isfinite(zh_sub) if valid_mask is None else (valid_mask & np.isfinite(zh_sub))
        m_mat = m_ok & matched93
        return {
            "n": int(m_ok.sum()),
            "hyb_full": float(roc_auc_score(y_main[m_ok], zh_sub[m_ok])),
            "hyb_mat93": float(roc_auc_score(y_main[m_mat], zh_sub[m_mat])),
            "v2_full": float(roc_auc_score(y_main[m_ok], zd_sub[m_ok])),
            "tab_full": float(roc_auc_score(y_main[m_ok], zt_sub[m_ok])),
            "med_walk_sec": float(np.median(walk_secs)),
            "med_clinic_sec": float(np.median(n_used) * sec_per_pass_clinic),
        }

    # C1. Contiguous first-k passes (all lanes, chronological order)
    contig_all = []
    for k in k_list:
        sel = [subj_pass_idx[s][:k] if k < 999 else subj_pass_idx[s] for s in sids_main]
        res = eval_pass_subset(sel)
        res["k_passes"] = "All" if k == 999 else k
        contig_all.append(res)
    full_ref_all = contig_all[-1]["hyb_full"]
    for r in contig_all:
        r["pct_of_full"] = round(r["hyb_full"] / full_ref_all * 100.0, 2)
        for kk in ["hyb_full", "hyb_mat93", "v2_full", "tab_full"]:
            r[kk] = round(r[kk], 4)
        r["med_walk_sec"] = round(r["med_walk_sec"], 1)
        r["med_clinic_sec"] = round(r["med_clinic_sec"], 1)

    print("  [C1: Contiguous First-k Passes (Strictly Nested, All Lanes, n=407)]", flush=True)
    for r in contig_all:
        print(f"    k={str(r['k_passes']):>3s} (~{r['med_clinic_sec']:5.1f}s clinic / {r['med_walk_sec']:4.1f}s walk) | Hyb Full={r['hyb_full']:.4f} ({r['pct_of_full']:5.1f}%) | M93={r['hyb_mat93']:.4f} | v2={r['v2_full']:.4f} | Tab={r['tab_full']:.4f}", flush=True)

    # C2. Contiguous first-k RIGHT-WALKWAY passes (single-lane clinic scenario, n=399)
    contig_right = []
    for k in k_list:
        sel = [subj_right_pass_idx[s][:k] if k < 999 else subj_right_pass_idx[s] for s in sids_main]
        res = eval_pass_subset(sel, valid_mask=has_right)
        res["k_passes"] = "All" if k == 999 else k
        contig_right.append(res)
    full_ref_r = contig_right[-1]["hyb_full"]
    for r in contig_right:
        r["pct_of_full"] = round(r["hyb_full"] / full_ref_r * 100.0, 2)
        for kk in ["hyb_full", "hyb_mat93", "v2_full", "tab_full"]:
            r[kk] = round(r[kk], 4)
        r["med_walk_sec"] = round(r["med_walk_sec"], 1)
        r["med_clinic_sec"] = round(r["med_clinic_sec"], 1)

    print("  [C2: Contiguous First-k RIGHT-Walkway Passes (Strictly Nested, Single Lane, n=399)]", flush=True)
    for r in contig_right:
        print(f"    k={str(r['k_passes']):>3s} (~{r['med_clinic_sec']:5.1f}s clinic / {r['med_walk_sec']:4.1f}s walk) | Hyb Full={r['hyb_full']:.4f} ({r['pct_of_full']:5.1f}%) | M93={r['hyb_mat93']:.4f} | v2={r['v2_full']:.4f} | Tab={r['tab_full']:.4f}", flush=True)

    # C3. Random-k passes (40 repeats, strictly nested!)
    rng = np.random.default_rng(2026)
    random_k = []
    for k in k_list:
        n_rep = 1 if k == 999 else 40
        hf, hm, vf, tf = [], [], [], []
        med_c, med_w = [], []
        for _ in range(n_rep):
            sel = []
            for s in sids_main:
                arr = subj_pass_idx[s]
                if k >= len(arr):
                    sel.append(arr)
                else:
                    ch = rng.choice(len(arr), size=k, replace=False)
                    sel.append([arr[c] for c in ch])
            res = eval_pass_subset(sel)
            hf.append(res["hyb_full"]); hm.append(res["hyb_mat93"])
            vf.append(res["v2_full"]); tf.append(res["tab_full"])
            med_c.append(res["med_clinic_sec"]); med_w.append(res["med_walk_sec"])
        random_k.append({
            "k_passes": "All" if k == 999 else k,
            "med_clinic_sec": round(float(np.mean(med_c)), 1),
            "med_walk_sec": round(float(np.mean(med_w)), 1),
            "hyb_full_mean": round(float(np.mean(hf)), 4),
            "hyb_full_sd": round(float(np.std(hf)), 4),
            "hyb_mat93_mean": round(float(np.mean(hm)), 4),
            "v2_full_mean": round(float(np.mean(vf)), 4),
            "tab_full_mean": round(float(np.mean(tf)), 4),
        })
    ref_rand = random_k[-1]["hyb_full_mean"]
    for r in random_k:
        r["pct_of_full"] = round(r["hyb_full_mean"] / ref_rand * 100.0, 2)
    print("  [C3: Random-k Passes (40 Repeats, Strictly Nested, All Lanes, n=407)]", flush=True)
    for r in random_k:
        print(f"    k={str(r['k_passes']):>3s} (~{r['med_clinic_sec']:5.1f}s clinic) | Hyb Full={r['hyb_full_mean']:.4f}+/-{r['hyb_full_sd']:.4f} ({r['pct_of_full']:5.1f}%) | M93={r['hyb_mat93_mean']:.4f} | v2={r['v2_full_mean']:.4f} | Tab={r['tab_full_mean']:.4f}", flush=True)

    out = {
        "wall_sec": round(time.time() - t0, 1),
        "clinic_sec_per_pass_median": round(sec_per_pass_clinic, 2),
        "lane_pass_counts": {
            "primary_total_passes": int(len(pri_sids)),
            "primary_left_passes": int((pri_lane == 1).sum()),
            "primary_right_passes": int((pri_lane == 0).sum()),
            "primary_mid_passes": int((pri_lane == -1).sum()),
            "hc_paired_both_lanes": int(((y_main == 0) & has_left & has_right).sum()),
            "pd_paired_both_lanes": int(((y_main == 1) & has_left & has_right).sum()),
        },
        "audit_A_within_subject_paired_lane": lane_rows,
        "audit_B_equal_footing_nested_platt_dca": dca_out,
        "audit_C_strict_nested_short_input": {
            "contiguous_first_k_all_lanes": contig_all,
            "contiguous_first_k_right_lane": contig_right,
            "random_k_40rep_all_lanes": random_k,
        },
    }
    out_path = INTER / "audit_lane_dca_shortclip_nested.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['wall_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
