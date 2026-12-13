#!/usr/bin/env python3
"""
Phase 4 Step 10: 100% Strict Nested Zero-Leakage Recompute & Independent Code-Audit Fix Suite
=============================================================================================
Addresses EVERY SINGLE methodological critique from independent code review:
  1. STRICT NESTED CV (Zero Secondary OOF Information Flow):
     Inside each outer fold k (outer test fold te_idx completely locked away):
       - Inner 3-fold CV strictly inside tr_idx produces 100% out-of-training inner-OOF
         z_tab_inner (Branch A W-Score Ensemble) AND z_deep_inner (Branch B PI-DVNet-v2).
       - Standardization (zt_mu, zt_sd, zd_mu, zd_sd), 2-parameter Platt calibration (a_k, b_k),
         and 90%-specificity rule-out threshold (tau_90_k) are fitted EXCLUSIVELY on
         (z_tab_inner, z_deep_inner, y[tr_idx]), then applied untouched to outer te_idx,
         held-out PD ON, and zero-shot NIP.
  2. STRICT COMPLETE 93-PAIR 1:1 MATCHED COHORT (n = 186: 93 HC vs 93 PD):
     Drops the 15 unpaired post-QC orphans from cohort_pd_vs_hc_matched_1to1.csv; recomputes
     demographics, all model AUROCs, operating points, and Top-15 W-Score Matched d & AUC.
  3. SYMMETRIC FOLD-MATCHED SINGLE-MODEL NIP vs HC EVALUATION:
     In each outer fold k, the EXACT SAME single outer-fold model k predicts BOTH HC in te_idx[k]
     and all 41 unseen NIP patients -> 5-fold mean +/- SD AUROC + symmetric subject-level
     paired bootstrap p-values across Hybrid, ST-GCN, Transformer, PI-DVNet-v2, W-Score, XGBoost.
  4. COVARIATE-ADJUSTED WALKWAY-LANE REGRESSION (beta_lane):
     OLS regression on PD OFF (n=104): model_prob ~ is_left_lane + walk_speed + H-Y + UPDRS-III + age,
     reporting both raw Delta-P and covariate-adjusted beta_lane [95% CI, p-value].
  5. STRICT NESTED OPERATING POINTS, ECE, BRIER, DCA, WEIGHT PLATEAU, ERA SUBGROUPS,
     ERROR ANALYSIS, AND EXPLORATORY PAIRED OFF/ON (n = 87).

Outputs:
  data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/strict_nested_recompute.json
  data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/strict_nested_oof_preds.csv
"""
from __future__ import annotations

import importlib
import json
import sys
import time
import warnings
import os
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy import stats
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))

eval_mod = importlib.import_module("04_evaluate_jbhi_v2_rtmpose26")
v2_mod = importlib.import_module("07b_train_pidvnet_v2_invariant")
ext_mod = importlib.import_module("04_run_extra_baselines_and_ablations")
aud_mod = importlib.import_module("06_jbhi_reviewer_audit_suite")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
INTER = V2_DIR / "paper1_jbhi_assets" / "intermediate"
INTER.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FRONT_SWAP_T = torch.tensor(v2_mod.FRONT_LR_SWAP, dtype=torch.long, device=DEVICE)


def logit_safe(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def gpu_augment_batch(sd: torch.Tensor, fd: torch.Tensor, ph: torch.Tensor, mk: torch.Tensor):
    """Exact vectorized GPU replica of InvariantPassDataset augmentation (zero CPU bottleneck)."""
    B = sd.shape[0]
    sd = sd.clone()
    fd = fd.clone()
    ph = ph.clone()
    # 1) Front horizontal mirror (p=0.5)
    flip = torch.rand(B, device=DEVICE) < 0.5
    if flip.any():
        # Front: 30 pos (15 joints x 2) + 30 vel (15 joints x 2)
        f_fl = fd[flip]  # (Bf, T, 60)
        pos = f_fl[:, :, :30].view(-1, f_fl.shape[1], 15, 2)[:, :, FRONT_SWAP_T, :].clone()
        vel = f_fl[:, :, 30:].view(-1, f_fl.shape[1], 15, 2)[:, :, FRONT_SWAP_T, :].clone()
        pos[:, :, :, 0] *= -1.0
        vel[:, :, :, 0] *= -1.0
        fd[flip] = torch.cat([pos.reshape(-1, f_fl.shape[1], 30), vel.reshape(-1, f_fl.shape[1], 30)], dim=-1)
        # Signed coronal physics channels: 8 (f_sway), 9 (f_vel_ml), 10 (zmp_f)
        ph[flip, :, 8] *= -1.0
        ph[flip, :, 9] *= -1.0
        ph[flip, :, 10] *= -1.0
    # 2) Mild Gaussian noise (std=0.04) & amplitude jitter (0.92..1.08)
    m3 = mk.unsqueeze(-1)
    scale = (0.92 + 0.16 * torch.rand(B, 1, 1, device=DEVICE))
    sd = (sd * scale + 0.04 * torch.randn_like(sd)) * m3
    fd = (fd * scale + 0.04 * torch.randn_like(fd)) * m3
    ph = (ph * scale + 0.03 * torch.randn_like(ph)) * m3
    return sd, fd, ph


@torch.no_grad()
def predict_gpu_pidvnet(model: nn.Module, sd: torch.Tensor, fd: torch.Tensor, ph: torch.Tensor, mk: torch.Tensor, bs: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, sd.shape[0], bs):
        o = model(sd[i:i+bs], fd[i:i+bs], ph[i:i+bs], mk[i:i+bs])
        outs.append(o.cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_pidvnet_gpu(
    sd_tr_np: np.ndarray, fd_tr_np: np.ndarray, ph_tr_np: np.ndarray, mk_tr_np: np.ndarray,
    y_tr_np: np.ndarray, sids_tr_p: np.ndarray, tr_subjs: np.ndarray, tr_y: np.ndarray,
    seed: int, epochs: int = 28, inner_splits: int = 6,
):
    """Train PIDVNetV2Invariant strictly on tr_subjs with nested 1/inner_splits val checkpointing (fast GPU)."""
    v2_mod.set_seed(seed)
    in_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + 17)
    in_tr_i, in_va_i = next(in_skf.split(np.zeros(len(tr_subjs)), tr_y))
    in_tr_set = set(tr_subjs[in_tr_i].tolist())
    in_va_list = tr_subjs[in_va_i].tolist()
    in_va_y = tr_y[in_va_i]

    p_tr = np.isin(sids_tr_p, list(in_tr_set))
    p_va = np.isin(sids_tr_p, in_va_list)

    ms_s, ss_s = v2_mod.compute_norm(sd_tr_np[p_tr], mk_tr_np[p_tr])
    ms_f, ss_f = v2_mod.compute_norm(fd_tr_np[p_tr], mk_tr_np[p_tr])
    ms_p, ss_p = v2_mod.compute_norm(ph_tr_np[p_tr], mk_tr_np[p_tr])

    sd_tr = torch.from_numpy(v2_mod.apply_norm(sd_tr_np[p_tr], mk_tr_np[p_tr], ms_s, ss_s)).to(DEVICE)
    fd_tr = torch.from_numpy(v2_mod.apply_norm(fd_tr_np[p_tr], mk_tr_np[p_tr], ms_f, ss_f)).to(DEVICE)
    ph_tr = torch.from_numpy(v2_mod.apply_norm(ph_tr_np[p_tr], mk_tr_np[p_tr], ms_p, ss_p)).to(DEVICE)
    mk_tr = torch.from_numpy(mk_tr_np[p_tr]).to(DEVICE)
    y_tr_t = torch.from_numpy(y_tr_np[p_tr]).to(DEVICE)

    sd_va = torch.from_numpy(v2_mod.apply_norm(sd_tr_np[p_va], mk_tr_np[p_va], ms_s, ss_s)).to(DEVICE)
    fd_va = torch.from_numpy(v2_mod.apply_norm(fd_tr_np[p_va], mk_tr_np[p_va], ms_f, ss_f)).to(DEVICE)
    ph_va = torch.from_numpy(v2_mod.apply_norm(ph_tr_np[p_va], mk_tr_np[p_va], ms_p, ss_p)).to(DEVICE)
    mk_va = torch.from_numpy(mk_tr_np[p_va]).to(DEVICE)
    va_sids_p = sids_tr_p[p_va]

    pos_w = torch.tensor([float(np.sum(y_tr_np[p_tr] == 0)) / max(float(np.sum(y_tr_np[p_tr] == 1)), 1.0)], device=DEVICE)
    model = v2_mod.PIDVNetV2Invariant(d_model=64).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    N_tr = sd_tr.shape[0]
    bs = 128
    best_va, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, device=DEVICE)
        for i in range(0, N_tr, bs):
            idx = perm[i:i+bs]
            b_sd, b_fd, b_ph = gpu_augment_batch(sd_tr[idx], fd_tr[idx], ph_tr[idx], mk_tr[idx])
            opt.zero_grad()
            out = model(b_sd, b_fd, b_ph, mk_tr[idx])
            loss = crit(out, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= 6:
            v_plog = predict_gpu_pidvnet(model, sd_va, fd_va, ph_va, mk_va)
            v_slog = v2_mod.agg_subject(v_plog, va_sids_p, in_va_list)
            v_auc = float(roc_auc_score(in_va_y, v_slog))
            if v_auc > best_va:
                best_va = v_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    norms = (ms_s, ss_s, ms_f, ss_f, ms_p, ss_p)
    return model, norms, best_va


def fit_branch_a(X_tr: np.ndarray, D_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42):
    tf = eval_mod.InFoldWScoreTransformer(use_wscore=True).fit(X_tr, D_tr, y_tr)
    Xtr_s = tf.transform(X_tr, D_tr, scale=True)
    lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=seed).fit(Xtr_s, y_tr)
    lgbm = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.04, num_leaves=7, max_depth=3,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        min_child_samples=12, reg_alpha=0.5, reg_lambda=2.0,
        class_weight="balanced", random_state=seed, verbose=-1, n_jobs=4,
    ).fit(Xtr_s, y_tr)
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=6,
        class_weight="balanced", random_state=seed, n_jobs=4,
    ).fit(Xtr_s, y_tr)
    return tf, lr, lgbm, rf


def predict_branch_a_logit(models, X: np.ndarray, D: np.ndarray) -> np.ndarray:
    tf, lr, lgbm, rf = models
    Xs = tf.transform(X, D, scale=True)
    p = (lr.predict_proba(Xs)[:, 1] + lgbm.predict_proba(Xs)[:, 1] + rf.predict_proba(Xs)[:, 1]) / 3.0
    return logit_safe(p)


def train_raw_baseline_gpu(
    model_cls, X_s_np: np.ndarray, X_f_np: np.ndarray, mk_np: np.ndarray,
    y_p: np.ndarray, sids_p: np.ndarray, tr_subjs: np.ndarray, tr_y: np.ndarray,
    seed: int, epochs: int = 26,
):
    """Train DualViewSTGCN or DualViewTransformer strictly on outer tr_subjs (GPU-preloaded)."""
    v2_mod.set_seed(seed)
    in_skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 11)
    in_tr_i, in_va_i = next(in_skf.split(np.zeros(len(tr_subjs)), tr_y))
    in_tr_set = set(tr_subjs[in_tr_i].tolist())
    in_va_list = tr_subjs[in_va_i].tolist()
    in_va_y = tr_y[in_va_i]

    p_tr = np.isin(sids_p, list(in_tr_set))
    p_va = np.isin(sids_p, in_va_list)

    ms_s, ss_s = v2_mod.compute_norm(X_s_np[p_tr], mk_np[p_tr])
    ms_f, ss_f = v2_mod.compute_norm(X_f_np[p_tr], mk_np[p_tr])

    xs_tr = torch.from_numpy(v2_mod.apply_norm(X_s_np[p_tr], mk_np[p_tr], ms_s, ss_s)).to(DEVICE)
    xf_tr = torch.from_numpy(v2_mod.apply_norm(X_f_np[p_tr], mk_np[p_tr], ms_f, ss_f)).to(DEVICE)
    mk_tr = torch.from_numpy(mk_np[p_tr]).to(DEVICE)
    y_tr_t = torch.from_numpy(y_p[p_tr]).to(DEVICE)

    xs_va = torch.from_numpy(v2_mod.apply_norm(X_s_np[p_va], mk_np[p_va], ms_s, ss_s)).to(DEVICE)
    xf_va = torch.from_numpy(v2_mod.apply_norm(X_f_np[p_va], mk_np[p_va], ms_f, ss_f)).to(DEVICE)
    mk_va = torch.from_numpy(mk_np[p_va]).to(DEVICE)
    va_sids_p = sids_p[p_va]

    pos_w = torch.tensor([float(np.sum(y_p[p_tr] == 0)) / max(float(np.sum(y_p[p_tr] == 1)), 1.0)], device=DEVICE)
    model = model_cls(d_model=64).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    N_tr = xs_tr.shape[0]
    bs = 128
    best_va, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, device=DEVICE)
        for i in range(0, N_tr, bs):
            idx = perm[i:i+bs]
            m3 = mk_tr[idx].unsqueeze(-1)
            b_s = (xs_tr[idx] + 0.03 * torch.randn_like(xs_tr[idx])) * m3
            b_f = (xf_tr[idx] + 0.03 * torch.randn_like(xf_tr[idx])) * m3
            opt.zero_grad()
            out = model(b_s, b_f, mk_tr[idx])
            loss = crit(out, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= 6:
            model.eval()
            with torch.no_grad():
                outs = [model(xs_va[j:j+512], xf_va[j:j+512], mk_va[j:j+512]).cpu().numpy() for j in range(0, xs_va.shape[0], 512)]
            v_plog = np.concatenate(outs, axis=0)
            v_slog = v2_mod.agg_subject(v_plog, va_sids_p, in_va_list)
            v_auc = float(roc_auc_score(in_va_y, v_slog))
            if v_auc > best_va:
                best_va = v_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, (ms_s, ss_s, ms_f, ss_f)


@torch.no_grad()
def predict_raw_baseline_gpu(model, norms, X_s_np, X_f_np, mk_np):
    ms_s, ss_s, ms_f, ss_f = norms
    xs = torch.from_numpy(v2_mod.apply_norm(X_s_np, mk_np, ms_s, ss_s)).to(DEVICE)
    xf = torch.from_numpy(v2_mod.apply_norm(X_f_np, mk_np, ms_f, ss_f)).to(DEVICE)
    mk = torch.from_numpy(mk_np).to(DEVICE)
    model.eval()
    outs = [model(xs[j:j+512], xf[j:j+512], mk[j:j+512]).cpu().numpy() for j in range(0, xs.shape[0], 512)]
    return np.concatenate(outs, axis=0)


def op_metrics(y_true: np.ndarray, y_pred_bin: np.ndarray) -> Dict:
    tp = int(np.sum((y_true == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred_bin == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred_bin == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred_bin == 0)))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    acc = (tp + tn) / max(len(y_true), 1)
    bacc = 0.5 * (sens + spec)
    f1 = 2 * ppv * sens / max(ppv + sens, 1e-12)
    return {
        "acc": round(acc, 4), "bacc": round(bacc, 4), "sens": round(sens, 4),
        "spec": round(spec, 4), "ppv": round(ppv, 4), "npv": round(npv, 4),
        "f1": round(f1, 4), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def compute_dca(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> List[float]:
    n = len(y_true)
    res = []
    for pt in thresholds:
        pred = (probs >= pt).astype(int)
        tp = np.sum((y_true == 1) & (pred == 1))
        fp = np.sum((y_true == 0) & (pred == 1))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        res.append(round(float(nb), 5))
    return res


def ols_lane_adjusted(probs: np.ndarray, is_left: np.ndarray, covs: np.ndarray) -> Dict:
    """OLS: probs ~ 1 + is_left + walk_speed + hy + updrs + age (complete/median-imputed covs)."""
    X = np.column_stack([np.ones(len(probs)), is_left, covs])
    n, k = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, probs, rcond=None)
    resid = probs - X @ beta
    s2 = float(np.sum(resid ** 2) / (n - k))
    cov_b = s2 * np.linalg.pinv(X.T @ X)
    se_lane = float(np.sqrt(max(cov_b[1, 1], 1e-12)))
    b_lane = float(beta[1])
    t_val = b_lane / se_lane
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - k))
    t_crit = float(stats.t.ppf(0.975, df=n - k))
    raw_dp = float(np.mean(probs[is_left == 1]) - np.mean(probs[is_left == 0]))
    return {
        "raw_delta_p": round(raw_dp, 4),
        "adj_beta_lane": round(b_lane, 4),
        "adj_ci_low": round(b_lane - t_crit * se_lane, 4),
        "adj_ci_high": round(b_lane + t_crit * se_lane, 4),
        "adj_p_val": round(p_val, 4),
    }


def symmetric_fold_nip_boot(
    hc_scores_by_fold: List[np.ndarray],
    nip_scores_by_fold_a: List[np.ndarray],
    nip_scores_by_fold_b: List[np.ndarray],
    hc_scores_by_fold_b: List[np.ndarray],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict:
    """
    Strictly symmetric fold-matched paired bootstrap for NIP vs HC:
    In each fold k, AUC_k(model) uses ONLY fold k's single model on (HC_te_k, all 41 NIP).
    Stat = mean_k AUC_k(A) - mean_k AUC_k(B), resampled at the subject level across HCs (within fold) and NIPs (shared 41).
    """
    rng = np.random.default_rng(seed)
    n_nip = len(nip_scores_by_fold_a[0])

    def fold_mean_auc(hc_list, nip_list, hc_idx_list, nip_idx):
        aucs = []
        for k in range(5):
            h = hc_list[k][hc_idx_list[k]]
            p = nip_list[k][nip_idx]
            y = np.concatenate([np.zeros(len(h)), np.ones(len(p))])
            aucs.append(roc_auc_score(y, np.concatenate([h, p])))
        return float(np.mean(aucs))

    id_hc = [np.arange(len(h)) for h in hc_scores_by_fold]
    id_nip = np.arange(n_nip)
    obs_a = fold_mean_auc(hc_scores_by_fold, nip_scores_by_fold_a, id_hc, id_nip)
    obs_b = fold_mean_auc(hc_scores_by_fold_b, nip_scores_by_fold_b, id_hc, id_nip)
    obs_diff = obs_a - obs_b

    diffs = []
    for _ in range(n_boot):
        b_hc = [rng.integers(0, len(h), len(h)) for h in hc_scores_by_fold]
        b_nip = rng.integers(0, n_nip, n_nip)
        da = fold_mean_auc(hc_scores_by_fold, nip_scores_by_fold_a, b_hc, b_nip)
        db = fold_mean_auc(hc_scores_by_fold_b, nip_scores_by_fold_b, b_hc, b_nip)
        diffs.append(da - db)
    diffs = np.array(diffs)
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    p_two = max(p_two, 1.0 / n_boot)
    return {
        "auc_a_5fold_sym": round(obs_a, 4),
        "auc_b_5fold_sym": round(obs_b, 4),
        "delta": round(obs_diff, 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_boot": round(min(p_two, 1.0), 4),
    }


def main():
    t0 = time.time()
    print(f"=== Phase 4 Step 10: 100% Strict Nested Zero-Leakage Recompute (Device={DEVICE}) ===", flush=True)

    df_sess = pd.read_csv(V2_DIR / "features" / "session_features_v2.csv", keep_default_na=False, na_values=[""])
    df_pd_hc = df_sess[
        ((df_sess["cohort"] == "HC") & (df_sess["medication_state"] == "NA"))
        | ((df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF"))
    ].copy().sort_values("subject_id").reset_index(drop=True)
    df_pd_on = df_sess[(df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "ON")].copy().sort_values("subject_id").reset_index(drop=True)
    df_nip_off = df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "OFF")].copy().sort_values("subject_id").reset_index(drop=True)

    sids_main = df_pd_hc["subject_id"].astype(str).values
    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    sids_on = df_pd_on["subject_id"].astype(str).tolist()
    sids_nip = df_nip_off["subject_id"].astype(str).tolist()

    # Exact 5-fold outer split
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(df_pd_hc)), y_main))
    subj_to_fold = {sids_main[idx]: fi for fi, (_, te_idx) in enumerate(folds) for idx in te_idx}

    # Exact complete 93-pair 1:1 matched mask (excluding 15 orphans!)
    m11 = pd.read_csv(DATA_ROOT / "derived" / "pd_v1_1" / "cohorts" / "cohort_pd_vs_hc_matched_1to1.csv")
    id_set = set(sids_main.tolist())
    m_in = m11[m11["subject_id"].isin(id_set)]
    pc = m_in.groupby("match_pair_id")["subject_id"].count()
    complete_pair_ids = set(pc[pc == 2].index)
    complete_93_sids = set(m_in[m_in["match_pair_id"].isin(complete_pair_ids)]["subject_id"].tolist())
    matched93_mask = np.isin(sids_main, list(complete_93_sids))
    print(f"Strict 1:1 Complete Pairs: {len(complete_pair_ids)} pairs ({matched93_mask.sum()} subjects: HC={(y_main[matched93_mask]==0).sum()}, PD={(y_main[matched93_mask]==1).sum()})", flush=True)

    # Load previous metadata (same_lane, same_batch, era, etc.)
    hp_prev = pd.read_csv(INTER / "hybrid_all_sessions_preds.csv")
    hp_pri = hp_prev[hp_prev["group"].isin(["HC", "Early_PD", "ModAdv_PD"])].sort_values("subject_id").reset_index(drop=True)
    assert np.array_equal(hp_pri["subject_id"].astype(str).values, sids_main)
    same_lane = hp_pri["same_lane"].values.astype(bool)
    same_batch = hp_pri["same_batch"].values.astype(bool)
    age_main = pd.to_numeric(df_pd_hc["age"], errors="coerce").values
    hy_main = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    updrs_main = pd.to_numeric(df_pd_hc["updrs_off"], errors="coerce").values if "updrs_off" in df_pd_hc.columns else pd.to_numeric(hp_pri["updrs"], errors="coerce").values
    cmgs_main = pd.to_numeric(hp_pri["gait310"], errors="coerce").values
    speed_main = pd.to_numeric(df_pd_hc["walk_speed_mps"], errors="coerce").values
    early_mask = (y_main == 0) | ((y_main == 1) & (hy_main <= 1.5))
    age50_mask = age_main >= 50

    # Complete-case age + height mask (n=388)
    h_raw = pd.to_numeric(df_pd_hc["height_cm"], errors="coerce").values
    cc_mask = np.isfinite(age_main) & np.isfinite(h_raw) & (h_raw >= 120) & (h_raw <= 210)

    # Load Branch A features & demographics (exact 70 features from 04_evaluate_jbhi_v2_rtmpose26)
    feat_cols = (
        eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_C_SAG_ZMP
        + eval_mod.DOMAIN_D_CORONAL_2DZMP + eval_mod.DOMAIN_E_TURNING + eval_mod.DOMAIN_F_FOOT_MOS
    )
    X_main = df_pd_hc[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    X_on = df_pd_on[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    X_nip = df_nip_off[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_main = eval_mod.prep_demographics(df_pd_hc)
    D_on = eval_mod.prep_demographics(df_pd_on)
    D_nip = eval_mod.prep_demographics(df_nip_off)

    # Load pass tensors
    print("Loading dual-view pass tensors onto GPU-ready arrays...", flush=True)
    d_npz = np.load(v2_mod.TENSOR_NPZ, allow_pickle=False)
    X_s_raw, X_f_raw, mask_all = d_npz["X_side"], d_npz["X_front"], d_npz["mask"]
    s_dyn_all, f_dyn_all, phys_all = v2_mod.build_dynamics_invariant_tensors(X_s_raw, X_f_raw, mask_all)
    df_meta = pd.read_csv(v2_mod.TENSOR_META, keep_default_na=False, na_values=[""])

    m_pri = (((df_meta["cohort"] == "HC") & (df_meta["medication_state"] == "NA")) | ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "OFF"))).values
    m_on = ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "ON")).values
    m_nip = ((df_meta["cohort"] == "PDZ") & (df_meta["medication_state"] == "OFF")).values

    pri_sids = df_meta.loc[m_pri, "subject_id"].astype(str).values
    pri_y = (df_meta.loc[m_pri, "cohort"] == "PD").astype(np.float32).values
    on_sids = df_meta.loc[m_on, "subject_id"].astype(str).values
    nip_sids = df_meta.loc[m_nip, "subject_id"].astype(str).values

    sd_pri, fd_pri, ph_pri, mk_pri = s_dyn_all[m_pri], f_dyn_all[m_pri], phys_all[m_pri], mask_all[m_pri]
    sd_on, fd_on, ph_on, mk_on = s_dyn_all[m_on], f_dyn_all[m_on], phys_all[m_on], mask_all[m_on]
    sd_nip, fd_nip, ph_nip, mk_nip = s_dyn_all[m_nip], f_dyn_all[m_nip], phys_all[m_nip], mask_all[m_nip]

    xs_pri, xf_pri = X_s_raw[m_pri], X_f_raw[m_pri]
    xs_nip, xf_nip = X_s_raw[m_nip], X_f_raw[m_nip]

    # Storage for 100% STRICT NESTED OOF & FOLD-BY-FOLD NIP predictions
    z_tab_oof = np.zeros(len(sids_main))
    z_v2_oof = np.zeros(len(sids_main))
    z_hyb_oof = np.zeros(len(sids_main))
    p_hyb_cal_oof = np.zeros(len(sids_main))
    pred_90spec_oof = np.zeros(len(sids_main), dtype=int)

    z_xgb_oof = np.zeros(len(sids_main))
    z_stgcn_oof = np.zeros(len(sids_main))
    z_trans_oof = np.zeros(len(sids_main))
    z_nofilm_oof = np.zeros(len(sids_main))
    z_noxattn_oof = np.zeros(len(sids_main))

    # Held-out PD ON predictions (strictly using that patient's held-out fold!)
    z_tab_on_ho = np.zeros(len(sids_on))
    z_v2_on_ho = np.zeros(len(sids_on))
    z_hyb_on_ho = np.zeros(len(sids_on))
    z_nofilm_on_ho = np.zeros(len(sids_on))
    z_noxattn_on_ho = np.zeros(len(sids_on))

    # Fold-by-fold NIP predictions (shape 5 x 41) for 100% SYMMETRIC fold-matched evaluation!
    nip_fold = {m: [] for m in ["Hybrid", "WScore", "PIDVNetV2", "STGCN", "Transformer", "XGBoost", "NoPhysicsFiLM", "NoCrossAttn"]}
    # Weight sweep strictly nested (w_tab in 0.0..1.0)
    w_grid = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    ws_oof = {w: np.zeros(len(sids_main)) for w in w_grid}
    ws_on = {w: np.zeros(len(sids_on)) for w in w_grid}
    ws_nip_folds = {w: [] for w in w_grid}

    inner_params_log = []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        ft0 = time.time()
        tr_subjs, tr_y = sids_main[tr_idx], y_main[tr_idx]
        te_list = sids_main[te_idx].tolist()

        # =====================================================================
        # STAGE 1: STRICT INNER 3-FOLD CV INSIDE tr_idx (ZERO te_idx TOUCHED!)
        # =====================================================================
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=500 + fi)
        z_tab_in = np.zeros(len(tr_idx))
        z_v2_in = np.zeros(len(tr_idx))

        for ji, (itr, iva) in enumerate(inner_skf.split(np.zeros(len(tr_idx)), tr_y)):
            g_itr = tr_idx[itr]
            g_iva = tr_idx[iva]
            # Inner Branch A
            ba_in = fit_branch_a(X_main[g_itr], D_main[g_itr], y_main[g_itr], seed=42 + fi * 10 + ji)
            z_tab_in[iva] = predict_branch_a_logit(ba_in, X_main[g_iva], D_main[g_iva])
            # Inner Branch B
            p_in_mask = np.isin(pri_sids, sids_main[g_itr])
            m_in, norms_in, _ = train_pidvnet_gpu(
                sd_pri[p_in_mask], fd_pri[p_in_mask], ph_pri[p_in_mask], mk_pri[p_in_mask],
                pri_y[p_in_mask], pri_sids[p_in_mask], sids_main[g_itr], y_main[g_itr],
                seed=3000 + fi * 100 + ji * 10, epochs=26, inner_splits=5,
            )
            p_iva_mask = np.isin(pri_sids, sids_main[g_iva])
            ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_in
            plog_iva = predict_gpu_pidvnet(
                m_in,
                torch.from_numpy(v2_mod.apply_norm(sd_pri[p_iva_mask], mk_pri[p_iva_mask], ms_s, ss_s)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(fd_pri[p_iva_mask], mk_pri[p_iva_mask], ms_f, ss_f)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(ph_pri[p_iva_mask], mk_pri[p_iva_mask], ms_p, ss_p)).to(DEVICE),
                torch.from_numpy(mk_pri[p_iva_mask]).to(DEVICE),
            )
            z_v2_in[iva] = v2_mod.agg_subject(plog_iva, pri_sids[p_iva_mask], sids_main[g_iva].tolist())

        # Estimate standardization, Platt (a_k, b_k), and 90%-Spec threshold EXCLUSIVELY from inner OOF!
        zt_mu, zt_sd = float(np.mean(z_tab_in)), float(np.std(z_tab_in) + 1e-8)
        zd_mu, zd_sd = float(np.mean(z_v2_in)), float(np.std(z_v2_in) + 1e-8)
        z_hyb_in = 0.60 * ((z_tab_in - zt_mu) / zt_sd) + 0.40 * ((z_v2_in - zd_mu) / zd_sd)

        platt_k = LogisticRegression(C=1e4, max_iter=1000).fit(z_hyb_in[:, None], tr_y)
        tau_90_k = float(np.quantile(z_hyb_in[tr_y == 0], 0.90))
        inner_params_log.append({
            "fold": fi, "zt_mu": round(zt_mu, 4), "zt_sd": round(zt_sd, 4),
            "zd_mu": round(zd_mu, 4), "zd_sd": round(zd_sd, 4),
            "platt_a": round(float(platt_k.coef_[0, 0]), 4), "platt_b": round(float(platt_k.intercept_[0]), 4),
            "tau_90_nested": round(tau_90_k, 4),
            "inner_hyb_auc": round(float(roc_auc_score(tr_y, z_hyb_in)), 4),
        })

        # =====================================================================
        # STAGE 2: FIT OUTER-FOLD MODELS ON tr_idx & PREDICT te_idx + ON + NIP
        # =====================================================================
        # Outer Branch A (W-Score Ensemble — exact hyperparameters from 04_evaluate_jbhi_v2_rtmpose26)
        ba_out = fit_branch_a(X_main[tr_idx], D_main[tr_idx], tr_y, seed=42)
        zt_te = predict_branch_a_logit(ba_out, X_main[te_idx], D_main[te_idx])
        zt_on_f = predict_branch_a_logit(ba_out, X_on, D_on)
        zt_nip_f = predict_branch_a_logit(ba_out, X_nip, D_nip)
        z_tab_oof[te_idx] = zt_te
        nip_fold["WScore"].append(sigmoid(zt_nip_f))

        # Outer XGBoost W-Score (exact hyperparameters from 04_run_extra_baselines_and_ablations)
        tf_x = ba_out[0]
        Xtr_x = tf_x.transform(X_main[tr_idx], D_main[tr_idx], scale=True)
        Xte_x = tf_x.transform(X_main[te_idx], D_main[te_idx], scale=True)
        Xnip_x = tf_x.transform(X_nip, D_nip, scale=True)
        spw = float(np.sum(tr_y == 0)) / max(float(np.sum(tr_y == 1)), 1.0)
        xgbm = xgb.XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=6, reg_alpha=0.5, reg_lambda=2.0,
            scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=4,
        ).fit(Xtr_x, tr_y)
        z_xgb_oof[te_idx] = logit_safe(xgbm.predict_proba(Xte_x)[:, 1])
        nip_fold["XGBoost"].append(xgbm.predict_proba(Xnip_x)[:, 1])

        # Outer Branch B (PI-DVNet-v2)
        p_tr_m = np.isin(pri_sids, tr_subjs)
        p_te_m = np.isin(pri_sids, te_list)
        m_out, norms_out, _ = train_pidvnet_gpu(
            sd_pri[p_tr_m], fd_pri[p_tr_m], ph_pri[p_tr_m], mk_pri[p_tr_m],
            pri_y[p_tr_m], pri_sids[p_tr_m], tr_subjs, tr_y,
            seed=2026 + fi * 100, epochs=28, inner_splits=6,
        )
        ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_out

        def pred_v2(sd_a, fd_a, ph_a, mk_a, sp_a, sl_a):
            pl = predict_gpu_pidvnet(
                m_out,
                torch.from_numpy(v2_mod.apply_norm(sd_a, mk_a, ms_s, ss_s)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(fd_a, mk_a, ms_f, ss_f)).to(DEVICE),
                torch.from_numpy(v2_mod.apply_norm(ph_a, mk_a, ms_p, ss_p)).to(DEVICE),
                torch.from_numpy(mk_a).to(DEVICE),
            )
            return v2_mod.agg_subject(pl, sp_a, sl_a)

        zd_te = pred_v2(sd_pri[p_te_m], fd_pri[p_te_m], ph_pri[p_te_m], mk_pri[p_te_m], pri_sids[p_te_m], te_list)
        zd_on_f = pred_v2(sd_on, fd_on, ph_on, mk_on, on_sids, sids_on)
        zd_nip_f = pred_v2(sd_nip, fd_nip, ph_nip, mk_nip, nip_sids, sids_nip)

        z_v2_oof[te_idx] = zd_te
        nip_fold["PIDVNetV2"].append(sigmoid(zd_nip_f))

        # Apply STRICT NESTED standardization, Platt calibration & 90%-Spec threshold untouched!
        zh_te = 0.60 * ((zt_te - zt_mu) / zt_sd) + 0.40 * ((zd_te - zd_mu) / zd_sd)
        zh_nip_f = 0.60 * ((zt_nip_f - zt_mu) / zt_sd) + 0.40 * ((zd_nip_f - zd_mu) / zd_sd)
        z_hyb_oof[te_idx] = zh_te
        p_hyb_cal_oof[te_idx] = platt_k.predict_proba(zh_te[:, None])[:, 1]
        pred_90spec_oof[te_idx] = (zh_te >= tau_90_k).astype(int)
        nip_fold["Hybrid"].append(sigmoid(zh_nip_f))

        # Strictly nested weight sweep
        for w in w_grid:
            ws_oof[w][te_idx] = w * ((zt_te - zt_mu) / zt_sd) + (1.0 - w) * ((zd_te - zd_mu) / zd_sd)
            ws_nip_folds[w].append(sigmoid(w * ((zt_nip_f - zt_mu) / zt_sd) + (1.0 - w) * ((zd_nip_f - zd_mu) / zd_sd)))
            for ri, sid in enumerate(sids_on):
                v_on = w * ((zt_on_f[ri] - zt_mu) / zt_sd) + (1.0 - w) * ((zd_on_f[ri] - zd_mu) / zd_sd)
                if sid in subj_to_fold:
                    if subj_to_fold[sid] == fi:
                        ws_on[w][ri] = v_on
                else:
                    ws_on[w][ri] += v_on / 5.0

        # Held-out PD ON for main models (strictly from the single fold holding out that patient!)
        for ri, sid in enumerate(sids_on):
            zh_on_v = 0.60 * ((zt_on_f[ri] - zt_mu) / zt_sd) + 0.40 * ((zd_on_f[ri] - zd_mu) / zd_sd)
            if sid in subj_to_fold:
                if subj_to_fold[sid] == fi:
                    z_tab_on_ho[ri] = zt_on_f[ri]
                    z_v2_on_ho[ri] = zd_on_f[ri]
                    z_hyb_on_ho[ri] = zh_on_v
            else:
                z_tab_on_ho[ri] += zt_on_f[ri] / 5.0
                z_v2_on_ho[ri] += zd_on_f[ri] / 5.0
                z_hyb_on_ho[ri] += zh_on_v / 5.0

        # Outer Dual-View ST-GCN & Dual-View Transformer (exact same 5 folds -> fold-matched symmetric NIP!)
        for bname, bcls in [("STGCN", ext_mod.DualViewSTGCN), ("Transformer", ext_mod.DualViewTransformer)]:
            bm, bnorms = train_raw_baseline_gpu(
                bcls, xs_pri[p_tr_m], xf_pri[p_tr_m], mk_pri[p_tr_m],
                pri_y[p_tr_m], pri_sids[p_tr_m], tr_subjs, tr_y,
                seed=4100 + fi * 100 + (0 if bname == "STGCN" else 50), epochs=26,
            )
            pl_te = predict_raw_baseline_gpu(bm, bnorms, xs_pri[p_te_m], xf_pri[p_te_m], mk_pri[p_te_m])
            pl_nip = predict_raw_baseline_gpu(bm, bnorms, xs_nip, xf_nip, mk_nip)
            sl_te = v2_mod.agg_subject(pl_te, pri_sids[p_te_m], te_list)
            sl_nip = v2_mod.agg_subject(pl_nip, nip_sids, sids_nip)
            if bname == "STGCN":
                z_stgcn_oof[te_idx] = sl_te
            else:
                z_trans_oof[te_idx] = sl_te
            nip_fold[bname].append(sigmoid(sl_nip))

        # Outer PI-DVNet-v2 Architectural Ablations (NoPhysics & NoCrossAttn) for Table 2B + Symmetric NIP + Lane Beta!
        for aname, acls, aseed in [
            ("NoPhysicsFiLM", ext_mod.PIDVNetV2_NoPhysics, 6100 + fi * 100),
            ("NoCrossAttn", ext_mod.PIDVNetV2_NoCrossAttn, 6200 + fi * 100),
        ]:
            v2_mod.set_seed(aseed)
            in_skf_a = StratifiedKFold(n_splits=6, shuffle=True, random_state=aseed + 17)
            ia_tr, ia_va = next(in_skf_a.split(np.zeros(len(tr_subjs)), tr_y))
            p_atr = np.isin(pri_sids[p_tr_m], tr_subjs[ia_tr].tolist())
            p_ava = np.isin(pri_sids[p_tr_m], tr_subjs[ia_va].tolist())
            sd_a0, fd_a0, ph_a0, mk_a0 = sd_pri[p_tr_m], fd_pri[p_tr_m], ph_pri[p_tr_m], mk_pri[p_tr_m]
            yp_a0, sp_a0 = pri_y[p_tr_m], pri_sids[p_tr_m]
            am_s, as_s = v2_mod.compute_norm(sd_a0[p_atr], mk_a0[p_atr])
            am_f, as_f = v2_mod.compute_norm(fd_a0[p_atr], mk_a0[p_atr])
            am_p, as_p = v2_mod.compute_norm(ph_a0[p_atr], mk_a0[p_atr])
            t_sd_tr = torch.from_numpy(v2_mod.apply_norm(sd_a0[p_atr], mk_a0[p_atr], am_s, as_s)).to(DEVICE)
            t_fd_tr = torch.from_numpy(v2_mod.apply_norm(fd_a0[p_atr], mk_a0[p_atr], am_f, as_f)).to(DEVICE)
            t_ph_tr = torch.from_numpy(v2_mod.apply_norm(ph_a0[p_atr], mk_a0[p_atr], am_p, as_p)).to(DEVICE)
            t_mk_tr = torch.from_numpy(mk_a0[p_atr]).to(DEVICE)
            t_y_tr = torch.from_numpy(yp_a0[p_atr]).to(DEVICE)
            t_sd_va = torch.from_numpy(v2_mod.apply_norm(sd_a0[p_ava], mk_a0[p_ava], am_s, as_s)).to(DEVICE)
            t_fd_va = torch.from_numpy(v2_mod.apply_norm(fd_a0[p_ava], mk_a0[p_ava], am_f, as_f)).to(DEVICE)
            t_ph_va = torch.from_numpy(v2_mod.apply_norm(ph_a0[p_ava], mk_a0[p_ava], am_p, as_p)).to(DEVICE)
            t_mk_va = torch.from_numpy(mk_a0[p_ava]).to(DEVICE)
            pw_a = torch.tensor([float(np.sum(yp_a0[p_atr] == 0)) / max(float(np.sum(yp_a0[p_atr] == 1)), 1.0)], device=DEVICE)
            amodel = acls(d_model=64).to(DEVICE)
            aopt = torch.optim.AdamW(amodel.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
            asched = torch.optim.lr_scheduler.CosineAnnealingLR(aopt, T_max=28, eta_min=5e-5)
            acrit = nn.BCEWithLogitsLoss(pos_weight=pw_a)
            best_a, best_ast = -1.0, None
            for ep in range(28):
                amodel.train()
                perm = torch.randperm(t_sd_tr.shape[0], device=DEVICE)
                for ii in range(0, t_sd_tr.shape[0], 128):
                    ix = perm[ii:ii+128]
                    b1, b2, b3 = gpu_augment_batch(t_sd_tr[ix], t_fd_tr[ix], t_ph_tr[ix], t_mk_tr[ix])
                    aopt.zero_grad()
                    aloss = acrit(amodel(b1, b2, b3, t_mk_tr[ix]), t_y_tr[ix])
                    aloss.backward()
                    torch.nn.utils.clip_grad_norm_(amodel.parameters(), 2.0)
                    aopt.step()
                asched.step()
                if ep >= 6:
                    vp = predict_gpu_pidvnet(amodel, t_sd_va, t_fd_va, t_ph_va, t_mk_va)
                    vs = v2_mod.agg_subject(vp, sp_a0[p_ava], tr_subjs[ia_va].tolist())
                    va_auc = float(roc_auc_score(tr_y[ia_va], vs))
                    if va_auc > best_a:
                        best_a = va_auc
                        best_ast = {k: v.cpu().clone() for k, v in amodel.state_dict().items()}
            amodel.load_state_dict(best_ast)
            def pred_ab(sd_q, fd_q, ph_q, mk_q, sp_q, sl_q):
                pl = predict_gpu_pidvnet(
                    amodel,
                    torch.from_numpy(v2_mod.apply_norm(sd_q, mk_q, am_s, as_s)).to(DEVICE),
                    torch.from_numpy(v2_mod.apply_norm(fd_q, mk_q, am_f, as_f)).to(DEVICE),
                    torch.from_numpy(v2_mod.apply_norm(ph_q, mk_q, am_p, as_p)).to(DEVICE),
                    torch.from_numpy(mk_q).to(DEVICE),
                )
                return v2_mod.agg_subject(pl, sp_q, sl_q)
            za_te = pred_ab(sd_pri[p_te_m], fd_pri[p_te_m], ph_pri[p_te_m], mk_pri[p_te_m], pri_sids[p_te_m], te_list)
            za_on = pred_ab(sd_on, fd_on, ph_on, mk_on, on_sids, sids_on)
            za_nip = pred_ab(sd_nip, fd_nip, ph_nip, mk_nip, nip_sids, sids_nip)
            if aname == "NoPhysicsFiLM":
                z_nofilm_oof[te_idx] = za_te
                for ri, sid in enumerate(sids_on):
                    if sid in subj_to_fold:
                        if subj_to_fold[sid] == fi:
                            z_nofilm_on_ho[ri] = za_on[ri]
                    else:
                        z_nofilm_on_ho[ri] += za_on[ri] / 5.0
            else:
                z_noxattn_oof[te_idx] = za_te
                for ri, sid in enumerate(sids_on):
                    if sid in subj_to_fold:
                        if subj_to_fold[sid] == fi:
                            z_noxattn_on_ho[ri] = za_on[ri]
                    else:
                        z_noxattn_on_ho[ri] += za_on[ri] / 5.0
            nip_fold[aname].append(sigmoid(za_nip))

        print(
            f"  Outer Fold {fi+1}/5 ({time.time()-ft0:.1f}s) | "
            f"Nested Hyb AUC={roc_auc_score(y_main[te_idx], zh_te):.4f} | "
            f"WScore={roc_auc_score(y_main[te_idx], zt_te):.4f} | "
            f"v2={roc_auc_score(y_main[te_idx], zd_te):.4f} | "
            f"Sym NIP={roc_auc_score(np.concatenate([np.zeros((y_main[te_idx]==0).sum()), np.ones(len(sids_nip))]), np.concatenate([sigmoid(zh_te[y_main[te_idx]==0]), nip_fold['Hybrid'][-1]])):.4f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 3: COMPUTE ALL STRICT NESTED METRICS, 93-PAIR, SYMMETRIC NIP, LANE BETA
    # =========================================================================
    p_hyb = sigmoid(z_hyb_oof)
    p_tab = sigmoid(z_tab_oof)
    p_v2 = sigmoid(z_v2_oof)
    p_xgb = sigmoid(z_xgb_oof)
    p_stgcn = sigmoid(z_stgcn_oof)
    p_trans = sigmoid(z_trans_oof)
    p_nofilm = sigmoid(z_nofilm_oof)
    p_noxattn = sigmoid(z_noxattn_oof)

    # Load saved deep OOF models for exact 93-pair Matched AUROC + lane audit
    deep_prev = pd.read_csv(V2_DIR / "eval" / "deep_models" / "deep_and_hybrid_oof_v2.csv").sort_values("subject_id").reset_index(drop=True)
    p_bigru = pd.to_numeric(deep_prev["prob_3_DualView_CrossAttn_BiGRU"], errors="coerce").values

    # Outer 5-fold mean +/- SD AUROC
    fold_aucs_hyb = [float(roc_auc_score(y_main[te], z_hyb_oof[te])) for _, te in folds]
    fold_aucs_tab = [float(roc_auc_score(y_main[te], z_tab_oof[te])) for _, te in folds]
    fold_aucs_v2 = [float(roc_auc_score(y_main[te], z_v2_oof[te])) for _, te in folds]

    # Symmetric fold-matched NIP vs HC AUROCs (each fold k uses fold k model on HC_te_k vs all 41 NIP!)
    hc_by_fold = {
        "Hybrid": [p_hyb[te][y_main[te] == 0] for _, te in folds],
        "WScore": [p_tab[te][y_main[te] == 0] for _, te in folds],
        "PIDVNetV2": [p_v2[te][y_main[te] == 0] for _, te in folds],
        "STGCN": [p_stgcn[te][y_main[te] == 0] for _, te in folds],
        "Transformer": [p_trans[te][y_main[te] == 0] for _, te in folds],
        "XGBoost": [p_xgb[te][y_main[te] == 0] for _, te in folds],
        "NoPhysicsFiLM": [p_nofilm[te][y_main[te] == 0] for _, te in folds],
        "NoCrossAttn": [p_noxattn[te][y_main[te] == 0] for _, te in folds],
    }

    sym_nip_summary = {}
    for mname in hc_by_fold:
        f_aucs = []
        for k in range(5):
            h = hc_by_fold[mname][k]
            n = nip_fold[mname][k]
            yk = np.concatenate([np.zeros(len(h)), np.ones(len(n))])
            f_aucs.append(float(roc_auc_score(yk, np.concatenate([h, n]))))
        # Also compute ensemble-averaged NIP vs pooled OOF HC for side-by-side transparency
        nip_ens = np.mean(np.vstack(nip_fold[mname]), axis=0)
        hc_all = np.concatenate(hc_by_fold[mname])
        y_ens = np.concatenate([np.zeros(len(hc_all)), np.ones(len(nip_ens))])
        ens_ci = aud_mod.boot_ci_metric(y_ens, np.concatenate([hc_all, nip_ens]), roc_auc_score)
        sym_nip_summary[mname] = {
            "sym_5fold_aucs": [round(x, 4) for x in f_aucs],
            "sym_5fold_mean": round(float(np.mean(f_aucs)), 4),
            "sym_5fold_sd": round(float(np.std(f_aucs, ddof=1)), 4),
            "ens_pooled_auroc_ci": ens_ci,
            "ens_pooled_auprc": round(float(average_precision_score(y_ens, np.concatenate([hc_all, nip_ens]))), 4),
        }

    # Symmetric paired bootstrap: Hybrid vs every competitor on NIP AND Full Cohort!
    paired_sym_nip = {}
    paired_full = {}
    model_oof_map = {
        "WScore": p_tab, "PIDVNetV2": p_v2, "STGCN": p_stgcn, "Transformer": p_trans,
        "XGBoost": p_xgb, "NoPhysicsFiLM": p_nofilm, "NoCrossAttn": p_noxattn,
    }
    for mname, mp in model_oof_map.items():
        paired_sym_nip[f"Hybrid_vs_{mname}"] = symmetric_fold_nip_boot(
            hc_by_fold["Hybrid"], nip_fold["Hybrid"], nip_fold[mname], hc_by_fold[mname]
        )
        paired_full[f"Hybrid_vs_{mname}"] = aud_mod.paired_boot_diff(y_main, p_hyb, mp)

    # Complete 93-pair 1:1 matched demographics & metrics
    m93_hc = df_pd_hc[matched93_mask & (y_main == 0)]
    m93_pd = df_pd_hc[matched93_mask & (y_main == 1)]
    age_hc93 = pd.to_numeric(m93_hc["age"], errors="coerce")
    age_pd93 = pd.to_numeric(m93_pd["age"], errors="coerce")
    _, p_age93 = mannwhitneyu(age_hc93.dropna(), age_pd93.dropna())
    sex_hc93 = m93_hc["sex"].astype(str).isin(["男", "M", "Male", "1"]).sum()
    sex_pd93 = m93_pd["sex"].astype(str).isin(["男", "M", "Male", "1"]).sum()
    hy_pd93 = pd.to_numeric(m93_pd["hy_stage_parsed"], errors="coerce")
    up_pd93 = pd.to_numeric(hp_pri.loc[matched93_mask & (y_main == 1), "updrs"], errors="coerce")
    cm_pd93 = pd.to_numeric(hp_pri.loc[matched93_mask & (y_main == 1), "gait310"], errors="coerce")

    matched93_demo = {
        "n_pairs": 93, "n_hc": 93, "n_pd": 93,
        "age_hc": f"{age_hc93.mean():.1f} ± {age_hc93.std():.1f}",
        "age_pd": f"{age_pd93.mean():.1f} ± {age_pd93.std():.1f}",
        "age_mw_p": round(float(p_age93), 4),
        "male_hc": f"{int(sex_hc93)} ({sex_hc93/93*100:.1f}%)",
        "male_pd": f"{int(sex_pd93)} ({sex_pd93/93*100:.1f}%)",
        "early_pd_n": int((hy_pd93 <= 1.5).sum()),
        "early_pd_pct": round(float((hy_pd93 <= 1.5).mean() * 100), 1),
        "hy_med_iqr": f"{hy_pd93.median():.1f} [{hy_pd93.quantile(0.25):.1f}, {hy_pd93.quantile(0.75):.1f}]",
        "updrs_med_iqr": f"{up_pd93.median():.1f} [{up_pd93.quantile(0.25):.1f}, {up_pd93.quantile(0.75):.1f}]",
        "cmgs_med_iqr": f"{cm_pd93.median():.1f} [{cm_pd93.quantile(0.25):.1f}, {cm_pd93.quantile(0.75):.1f}]",
        "height_hc": f"{pd.to_numeric(m93_hc['height_cm'], errors='coerce').mean():.1f} ± {pd.to_numeric(m93_hc['height_cm'], errors='coerce').std():.1f}",
        "height_pd": f"{pd.to_numeric(m93_pd['height_cm'], errors='coerce').mean():.1f} ± {pd.to_numeric(m93_pd['height_cm'], errors='coerce').std():.1f}",
        "weight_hc": f"{pd.to_numeric(m93_hc['weight_kg'], errors='coerce').mean():.1f} ± {pd.to_numeric(m93_hc['weight_kg'], errors='coerce').std():.1f}",
        "weight_pd": f"{pd.to_numeric(m93_pd['weight_kg'], errors='coerce').mean():.1f} ± {pd.to_numeric(m93_pd['weight_kg'], errors='coerce').std():.1f}",
    }

    # Covariate-adjusted walkway-lane regression on PD OFF (n=104): prob ~ is_left + walk_speed + hy + updrs + age
    pd_m = y_main == 1
    is_left_pd = (~same_lane[pd_m]).astype(float)
    cov_df = pd.DataFrame({
        "speed": speed_main[pd_m], "hy": hy_main[pd_m],
        "updrs": updrs_main[pd_m], "age": age_main[pd_m],
    })
    cov_imp = cov_df.fillna(cov_df.median()).values
    lane_audit = {}
    for lname, lprobs in [
        ("CrossAttn_BiGRU", p_bigru[pd_m]),
        ("DualView_Transformer", p_trans[pd_m]),
        ("DualView_STGCN", p_stgcn[pd_m]),
        ("PI_DVNet_v2", p_v2[pd_m]),
        ("NoPhysicsFiLM", p_nofilm[pd_m]),
        ("NoCrossAttn", p_noxattn[pd_m]),
        ("Tabular_WScore", p_tab[pd_m]),
        ("Proposed_Hybrid_Nested", p_hyb[pd_m]),
    ]:
        lane_audit[lname] = ols_lane_adjusted(lprobs, is_left_pd, cov_imp)

    # Strictly nested Platt Calibration, Operating Points, DCA, and Error Analysis
    ece_nested = round(float(aud_mod.compute_ece(y_main, p_hyb_cal_oof, 10)), 4)
    brier_nested = round(float(brier_score_loss(y_main, p_hyb_cal_oof)), 4)
    ece_raw = round(float(aud_mod.compute_ece(y_main, p_hyb, 10)), 4)
    brier_raw = round(float(brier_score_loss(y_main, p_hyb)), 4)

    op_full_050 = op_metrics(y_main, (p_hyb_cal_oof >= 0.50).astype(int))
    op_full_90spec = op_metrics(y_main, pred_90spec_oof)
    op_mat93_050 = op_metrics(y_main[matched93_mask], (p_hyb_cal_oof[matched93_mask] >= 0.50).astype(int))

    thrs = np.round(np.arange(0.05, 0.86, 0.05), 2)
    prev = float(np.mean(y_main))
    dca_nested = {
        "thresholds": thrs.tolist(),
        "net_benefit_hybrid_nested_cal": compute_dca(y_main, p_hyb_cal_oof, thrs),
        "net_benefit_wscore": compute_dca(y_main, p_tab, thrs),
        "net_benefit_stgcn": compute_dca(y_main, p_stgcn, thrs),
        "net_benefit_treat_all": [round(float(prev - (1.0 - prev) * (pt / (1.0 - pt))), 5) for pt in thrs],
        "net_benefit_treat_none": [0.0 for _ in thrs],
    }

    # Error analysis on strictly nested Platt >= 0.50
    pred_bin = (p_hyb_cal_oof >= 0.50).astype(int)
    fn_m = (y_main == 1) & (pred_bin == 0)
    fp_m = (y_main == 0) & (pred_bin == 1)
    tn_m = (y_main == 0) & (pred_bin == 0)
    err_nested = {
        "FN_n": int(fn_m.sum()),
        "FN_pct_early": round(float((hy_main[fn_m] <= 1.5).mean() * 100), 1) if fn_m.any() else 0.0,
        "FN_med_hy": round(float(np.nanmedian(hy_main[fn_m])), 2) if fn_m.any() else None,
        "FN_med_updrs": round(float(np.nanmedian(updrs_main[fn_m])), 1) if fn_m.any() else None,
        "FN_med_speed": round(float(np.nanmedian(speed_main[fn_m])), 3) if fn_m.any() else None,
        "FP_n": int(fp_m.sum()),
        "FP_med_age": round(float(np.nanmedian(age_main[fp_m])), 1) if fp_m.any() else None,
        "FP_med_speed": round(float(np.nanmedian(speed_main[fp_m])), 3) if fp_m.any() else None,
        "TN_med_speed": round(float(np.nanmedian(speed_main[tn_m])), 3),
    }

    # Paired ON/OFF (n=87) on strictly nested held-out scores
    on_map = {sid: idx for idx, sid in enumerate(sids_on)}
    paired_idx_off, paired_idx_on = [], []
    for i_off, sid in enumerate(sids_main):
        if y_main[i_off] == 1 and sid in on_map:
            paired_idx_off.append(i_off)
            paired_idx_on.append(on_map[sid])
    paired_idx_off, paired_idx_on = np.array(paired_idx_off), np.array(paired_idx_on)

    def paired_stat(off_v, on_v):
        diff = on_v - off_v
        _, pw = wilcoxon(off_v, on_v)
        return {
            "n": int(len(off_v)),
            "off_med": round(float(np.median(off_v)), 4),
            "on_med": round(float(np.median(on_v)), 4),
            "med_paired_delta": round(float(np.median(diff)), 4),
            "pct_improved_lower": round(float((on_v < off_v).mean() * 100), 1),
            "wilcoxon_p": round(float(pw), 4),
        }

    paired_onoff_nested = {
        "Hybrid_Nested_P": paired_stat(p_hyb[paired_idx_off], sigmoid(z_hyb_on_ho[paired_idx_on])),
        "WScore_P": paired_stat(p_tab[paired_idx_off], sigmoid(z_tab_on_ho[paired_idx_on])),
        "PIDVNetV2_P": paired_stat(p_v2[paired_idx_off], sigmoid(z_v2_on_ho[paired_idx_on])),
    }

    # Within-PD severity correlations on strictly nested Hybrid
    ok_hy = pd_m & np.isfinite(hy_main)
    ok_cm = pd_m & np.isfinite(cmgs_main)
    ok_up = pd_m & np.isfinite(updrs_main)
    sev_nested = {
        "Hybrid_PD_rho_HY": round(float(spearmanr(p_hyb[ok_hy], hy_main[ok_hy])[0]), 4),
        "Hybrid_PD_rho_CMGS": round(float(spearmanr(p_hyb[ok_cm], cmgs_main[ok_cm])[0]), 4),
        "Hybrid_PD_rho_UPDRS": round(float(spearmanr(p_hyb[ok_up], updrs_main[ok_up])[0]), 4),
        "WScore_PD_rho_HY": round(float(spearmanr(p_tab[ok_hy], hy_main[ok_hy])[0]), 4),
        "WScore_PD_rho_CMGS": round(float(spearmanr(p_tab[ok_cm], cmgs_main[ok_cm])[0]), 4),
        "WScore_PD_rho_UPDRS": round(float(spearmanr(p_tab[ok_up], updrs_main[ok_up])[0]), 4),
    }

    # Strictly nested weight sweep summary
    weight_sweep_nested = []
    for w in w_grid:
        pw = sigmoid(ws_oof[w])
        pon = sigmoid(ws_on[w])
        # Symmetric 5-fold mean NIP AUROC at weight w
        f_nip = []
        for k in range(5):
            _, te = folds[k]
            h = pw[te][y_main[te] == 0]
            n = ws_nip_folds[w][k]
            f_nip.append(float(roc_auc_score(np.concatenate([np.zeros(len(h)), np.ones(len(n))]), np.concatenate([h, n]))))
        _, p_oo = wilcoxon(pw[paired_idx_off], pon[paired_idx_on])
        weight_sweep_nested.append({
            "w_tab": w, "w_deep": round(1.0 - w, 2),
            "Full_AUC": round(float(roc_auc_score(y_main, pw)), 4),
            "Matched93_AUC": round(float(roc_auc_score(y_main[matched93_mask], pw[matched93_mask])), 4),
            "Early_AUC": round(float(roc_auc_score(y_main[early_mask], pw[early_mask])), 4),
            "Sym_NIP_5fold_AUC": round(float(np.mean(f_nip)), 4),
            "Lane_DeltaP": round(float(np.mean(pw[pd_m & (~same_lane)]) - np.mean(pw[pd_m & same_lane])), 4),
            "PD_rho_HY": round(float(spearmanr(pw[ok_hy], hy_main[ok_hy])[0]), 3),
            "PD_rho_CMGS": round(float(spearmanr(pw[ok_cm], cmgs_main[ok_cm])[0]), 3),
            "Paired_ONOFF_p": round(float(p_oo), 4),
        })

    # Recompute Top-15 W-Score Biomarker Matched d & AUC on exact 93 complete pairs!
    top15_df = pd.read_csv(V2_DIR / "eval" / "feature_wscore_effect_sizes_v2.csv").head(15)
    tf_all = eval_mod.InFoldWScoreTransformer(use_wscore=True).fit(X_main, D_main, y_main)
    W_all = tf_all.transform(X_main, D_main, scale=False)
    top15_m93 = []
    for r in top15_df.itertuples():
        ci = feat_cols.index(r.feature)
        wv = W_all[:, ci]
        m_hc = wv[matched93_mask & (y_main == 0)]
        m_pd = wv[matched93_mask & (y_main == 1)]
        sp = np.sqrt(0.5 * (np.var(m_hc, ddof=1) + np.var(m_pd, ddof=1))) + 1e-8
        d93 = float((np.mean(m_pd) - np.mean(m_hc)) / sp)
        auc93 = float(roc_auc_score(y_main[matched93_mask], wv[matched93_mask] if d93 > 0 else -wv[matched93_mask]))
        top15_m93.append({"feature": r.feature, "matched93_d": round(d93, 3), "matched93_auc": round(auc93, 4)})

    # Era 1 vs Era 2 chronological subgroup AUROCs on strictly nested Hybrid (shared HC pool, exact roster_rows.csv rule)
    hc_mask = y_main == 0
    roster = pd.read_csv(DATA_ROOT / "manifests" / "local_only" / "roster_rows.csv", keep_default_na=False)
    r_dt = roster[roster["date_iso"] != ""].drop_duplicates("subject_id")[["subject_id", "date_iso"]]
    df_era = df_pd_hc[["subject_id", "cohort"]].merge(r_dt, on="subject_id", how="left")
    is_early_era = (df_era["date_iso"].astype(str) <= "2024-06-30").values
    m_era1 = hc_mask | (pd_m & is_early_era)
    m_era2 = hc_mask | (pd_m & (~is_early_era))
    era_subgroups_nested = {
        "Era1_2023_2024H1_PD_vs_HC": {
            "n_pd": int((pd_m & is_early_era).sum()),
            "n_hc": int(hc_mask.sum()),
            "auroc_ci": aud_mod.boot_ci_metric(y_main[m_era1], p_hyb[m_era1], roc_auc_score),
        },
        "Era2_2024H2_2025H1_PD_vs_HC": {
            "n_pd": int((pd_m & (~is_early_era)).sum()),
            "n_hc": int(hc_mask.sum()),
            "auroc_ci": aud_mod.boot_ci_metric(y_main[m_era2], p_hyb[m_era2], roc_auc_score),
        },
    }

    # Exact 93-pair Matched AUROC for ALL Table 2 & Table 2B tabular & saved deep arms!
    tab_arms_m93 = {}
    # Demographics Only
    oof_demo = np.zeros(len(y_main))
    for tr_i, te_i in folds:
        med_d = np.nanmedian(D_main[tr_i], axis=0)
        dtr = np.where(np.isnan(D_main[tr_i]), med_d, D_main[tr_i])
        dte = np.where(np.isnan(D_main[te_i]), med_d, D_main[te_i])
        mu_d, sd_d = dtr.mean(axis=0), dtr.std(axis=0) + 1e-8
        lr_d = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42).fit((dtr - mu_d) / sd_d, y_main[tr_i])
        oof_demo[te_i] = lr_d.predict_proba((dte - mu_d) / sd_d)[:, 1]
    tab_arms_m93["Demographics_Only"] = {"Full": round(float(roc_auc_score(y_main, oof_demo)), 4), "Matched93": round(float(roc_auc_score(y_main[matched93_mask], oof_demo[matched93_mask])), 4)}

    # Saved Tabular W-Score base models (RF, LGBM, LR, Ensemble)
    oof_v2_df = pd.read_csv(V2_DIR / "eval" / "oof_predictions_v2_rtmpose26.csv").sort_values("subject_id").reset_index(drop=True)
    for col_n, tag_n in [("prob_RF", "Tab_RF_WScore"), ("prob_LGBM", "Tab_LGBM_WScore"), ("prob_LR", "Tab_LR_WScore"), ("prob_Ensemble", "Tab_Ensemble_WScore")]:
        pv = pd.to_numeric(oof_v2_df[col_n], errors="coerce").values
        tab_arms_m93[tag_n] = {"Full": round(float(roc_auc_score(y_main, pv)), 4), "Matched93": round(float(roc_auc_score(y_main[matched93_mask], pv[matched93_mask])), 4)}

    # Feature-domain ablations + Raw 70-dim (no W-Score)
    kin_no_zmp = [c for c in (eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_D_CORONAL_2DZMP + eval_mod.DOMAIN_E_TURNING + eval_mod.DOMAIN_F_FOOT_MOS) if c not in eval_mod.ZMP_ONLY_COLS]
    side_only = eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_C_SAG_ZMP + eval_mod.DOMAIN_E_TURNING + [c for c in eval_mod.DOMAIN_F_FOOT_MOS if not c.startswith("f_")]
    core_cols = eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_C_SAG_ZMP + eval_mod.DOMAIN_D_CORONAL_2DZMP
    for aname, acols, use_w in [
        ("Front_Only", eval_mod.DOMAIN_D_FRONT_ONLY, True),
        ("Foot_MoS_Only", eval_mod.DOMAIN_F_FOOT_MOS, True),
        ("CoM_ZMP_Only", eval_mod.ZMP_ONLY_COLS, True),
        ("Kinematics_NoZMP", kin_no_zmp, True),
        ("Side_Only", side_only, True),
        ("DualView_CoMZMP_Core", core_cols, True),
        ("Raw_70dim_NoWScore", feat_cols, False),
    ]:
        oo_a, _ = eval_mod.run_cv_suite(df_pd_hc, acols, folds, use_wscore=use_w)
        pv = oo_a["Ensemble"]
        tab_arms_m93[aname] = {"Full": round(float(roc_auc_score(y_main, pv)), 4), "Matched93": round(float(roc_auc_score(y_main[matched93_mask], pv[matched93_mask])), 4)}

    # Saved deep baselines in deep_and_hybrid_oof_v2.csv
    for col_n, tag_n in [
        ("prob_1_Front_TCN", "Deep_Front_TCN"),
        ("prob_2_Side_TCN", "Deep_Side_TCN"),
        ("prob_3_DualView_CrossAttn_BiGRU", "Deep_CrossAttn_BiGRU"),
        ("prob_4_DualView_Kin_TCN", "Deep_DualView_Kin_TCN"),
        ("prob_5_PI_DVNet_Proposed", "Deep_PIDVNet_v1"),
    ]:
        pv = pd.to_numeric(deep_prev[col_n], errors="coerce").values
        tab_arms_m93[tag_n] = {"Full": round(float(roc_auc_score(y_main, pv)), 4), "Matched93": round(float(roc_auc_score(y_main[matched93_mask], pv[matched93_mask])), 4)}

    # Summary of main Hybrid metrics (strict nested!)
    fpr_h, tpr_h, _ = roc_curve(y_main, p_hyb)
    sens90_pooled = float(tpr_h[np.where(fpr_h <= 0.10)[0][-1]])
    spec90_pooled = float(1.0 - fpr_h[np.where(tpr_h >= 0.90)[0][0]])

    # Subgroup equity on strictly nested p_hyb
    sex_m = df_pd_hc["sex"].astype(str).isin(["男", "M", "Male", "1"]).values
    f30 = pd.to_numeric(df_pd_hc["frac_true30fps"], errors="coerce").fillna(0.0).values
    subgroups_nested = {
        "Male": aud_mod.boot_ci_metric(y_main[sex_m], p_hyb[sex_m], roc_auc_score),
        "Female": aud_mod.boot_ci_metric(y_main[~sex_m], p_hyb[~sex_m], roc_auc_score),
        "Legacy_9p5fps_PD_vs_AllHC": aud_mod.boot_ci_metric(y_main[hc_mask | (f30 < 0.5)], p_hyb[hc_mask | (f30 < 0.5)], roc_auc_score),
        "Native_30fps_PD_vs_AllHC": aud_mod.boot_ci_metric(y_main[hc_mask | (f30 >= 0.5)], p_hyb[hc_mask | (f30 >= 0.5)], roc_auc_score),
        "RightLane_PD_vs_AllHC": aud_mod.boot_ci_metric(y_main[hc_mask | same_lane], p_hyb[hc_mask | same_lane], roc_auc_score),
    }

    # PD ON vs HC AUROC
    y_on_hc = np.concatenate([np.zeros(hc_mask.sum()), np.ones(len(sids_on))])
    p_on_hc = np.concatenate([p_hyb[hc_mask], sigmoid(z_hyb_on_ho)])

    results = {
        "wall_sec": round(time.time() - t0, 1),
        "inner_nested_fold_params": inner_params_log,
        "hybrid_strict_nested_headline": {
            "Full_AUROC_CI": aud_mod.boot_ci_metric(y_main, p_hyb, roc_auc_score),
            "Full_AUPRC_CI": aud_mod.boot_ci_metric(y_main, p_hyb, average_precision_score),
            "FiveFold_AUCs": [round(x, 4) for x in fold_aucs_hyb],
            "FiveFold_Mean": round(float(np.mean(fold_aucs_hyb)), 4),
            "FiveFold_SD": round(float(np.std(fold_aucs_hyb, ddof=1)), 4),
            "WScore_FiveFold_Mean_SD": f"{np.mean(fold_aucs_tab):.4f} ± {np.std(fold_aucs_tab, ddof=1):.4f}",
            "PIDVNetV2_FiveFold_Mean_SD": f"{np.mean(fold_aucs_v2):.4f} ± {np.std(fold_aucs_v2, ddof=1):.4f}",
            "Age50_AUROC": round(float(roc_auc_score(y_main[age50_mask], p_hyb[age50_mask])), 4),
            "Matched93_AUROC_CI": aud_mod.boot_ci_metric(y_main[matched93_mask], p_hyb[matched93_mask], roc_auc_score),
            "Matched93_AUPRC": round(float(average_precision_score(y_main[matched93_mask], p_hyb[matched93_mask])), 4),
            "CompleteCase_n388_AUROC": round(float(roc_auc_score(y_main[cc_mask], p_hyb[cc_mask])), 4),
            "SameBatch_n364_AUROC": round(float(roc_auc_score(y_main[same_batch], p_hyb[same_batch])), 4),
            "SameLane_n369_AUROC": round(float(roc_auc_score(y_main[same_lane], p_hyb[same_lane])), 4),
            "EarlyPD_AUROC": round(float(roc_auc_score(y_main[early_mask], p_hyb[early_mask])), 4),
            "PD_ON_vs_HC_AUROC": round(float(roc_auc_score(y_on_hc, p_on_hc)), 4),
            "SensAt90Spec_PooledROC": round(sens90_pooled, 4),
            "SpecAt90Sens_PooledROC": round(spec90_pooled, 4),
            "Raw_ECE": ece_raw, "Raw_Brier": brier_raw,
            "Nested_Platt_ECE": ece_nested, "Nested_Platt_Brier": brier_nested,
            "Op_Full_NestedPlatt_050": op_full_050,
            "Op_Full_Nested_90Spec": op_full_90spec,
            "Op_Matched93_NestedPlatt_050": op_mat93_050,
        },
        "all_models_full_and_matched93": {
            m: {
                "Full_AUROC": round(float(roc_auc_score(y_main, mp)), 4),
                "Age50_AUROC": round(float(roc_auc_score(y_main[age50_mask], mp[age50_mask])), 4),
                "Matched93_AUROC": round(float(roc_auc_score(y_main[matched93_mask], mp[matched93_mask])), 4),
                "SameBatch_AUROC": round(float(roc_auc_score(y_main[same_batch], mp[same_batch])), 4),
                "SameLane_AUROC": round(float(roc_auc_score(y_main[same_lane], mp[same_lane])), 4),
                "Early_AUROC": round(float(roc_auc_score(y_main[early_mask], mp[early_mask])), 4),
                "PD_rho_HY": round(float(spearmanr(mp[ok_hy], hy_main[ok_hy])[0]), 3),
                "PD_rho_CMGS": round(float(spearmanr(mp[ok_cm], cmgs_main[ok_cm])[0]), 3),
                "PD_rho_UPDRS": round(float(spearmanr(mp[ok_up], updrs_main[ok_up])[0]), 3),
            }
            for m, mp in [
                ("Hybrid", p_hyb), ("WScore", p_tab), ("PIDVNetV2", p_v2),
                ("STGCN", p_stgcn), ("Transformer", p_trans), ("XGBoost", p_xgb),
                ("NoPhysicsFiLM", p_nofilm), ("NoCrossAttn", p_noxattn),
            ]
        },
        "extra_table_arms_matched93": tab_arms_m93,
        "era_subgroups_nested": era_subgroups_nested,
        "matched93_demographics": matched93_demo,
        "symmetric_fold_matched_nip": sym_nip_summary,
        "paired_bootstrap_symmetric_nip": paired_sym_nip,
        "paired_bootstrap_full": paired_full,
        "covariate_adjusted_lane_audit": lane_audit,
        "severity_nested": sev_nested,
        "paired_onoff_nested_n87": paired_onoff_nested,
        "dca_nested": dca_nested,
        "error_analysis_nested_050": err_nested,
        "subgroups_nested": subgroups_nested,
        "weight_sweep_nested": weight_sweep_nested,
        "top15_matched93": top15_m93,
    }

    out_json = INTER / "strict_nested_recompute.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_csv = INTER / "strict_nested_oof_preds.csv"
    pd.DataFrame({
        "subject_id": sids_main, "y": y_main,
        "in_matched93": matched93_mask.astype(int),
        "same_lane": same_lane.astype(int), "same_batch": same_batch.astype(int),
        "z_tab": z_tab_oof, "z_v2": z_v2_oof, "z_hyb_nested": z_hyb_oof,
        "p_hyb_nested": p_hyb, "p_hyb_nested_platt": p_hyb_cal_oof,
        "pred_nested_90spec": pred_90spec_oof,
        "p_tab": p_tab, "p_v2": p_v2, "p_stgcn": p_stgcn, "p_trans": p_trans, "p_xgb": p_xgb,
    }).to_csv(out_csv, index=False)

    print("\n================ STRICT NESTED ZERO-LEAKAGE SUMMARY ================", flush=True)
    h = results["hybrid_strict_nested_headline"]
    print(f"Full AUROC: {h['Full_AUROC_CI']} | 5-fold: {h['FiveFold_Mean']} ± {h['FiveFold_SD']}", flush=True)
    print(f"93-Pair Matched AUROC: {h['Matched93_AUROC_CI']} (AUPRC {h['Matched93_AUPRC']})", flush=True)
    print(f"Nested Platt ECE: {h['Nested_Platt_ECE']} (raw {h['Raw_ECE']}) | Brier: {h['Nested_Platt_Brier']} (raw {h['Raw_Brier']})", flush=True)
    print(f"Op Full Platt>=0.50: {h['Op_Full_NestedPlatt_050']}", flush=True)
    print(f"Op Full Nested 90%Spec: {h['Op_Full_Nested_90Spec']}", flush=True)
    print(f"Op Matched93 Platt>=0.50: {h['Op_Matched93_NestedPlatt_050']}", flush=True)
    print("\n--- Symmetric Fold-Matched NIP vs HC (5-Fold Mean ± SD) ---", flush=True)
    for k, v in sym_nip_summary.items():
        print(f"  {k:12s}: sym 5-fold = {v['sym_5fold_mean']:.4f} ± {v['sym_5fold_sd']:.4f} | ens pooled = {v['ens_pooled_auroc_ci']['point']:.4f}", flush=True)
    print("\n--- Symmetric Paired Bootstrap NIP (Hybrid vs Rival) ---", flush=True)
    for k, v in paired_sym_nip.items():
        print(f"  {k:22s}: delta={v['delta']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}], p={v['p_boot']:.4f}", flush=True)
    print("\n--- Covariate-Adjusted Walkway-Lane Regression (speed+HY+UPDRS+age) ---", flush=True)
    for k, v in lane_audit.items():
        print(f"  {k:24s}: raw dP={v['raw_delta_p']:+.4f} | adj beta={v['adj_beta_lane']:+.4f} [{v['adj_ci_low']:+.4f}, {v['adj_ci_high']:+.4f}], p={v['adj_p_val']:.4f}", flush=True)
    print("\n--- Exploratory Paired OFF/ON (n=87, Nested Held-Out) ---", flush=True)
    for k, v in paired_onoff_nested.items():
        print(f"  {k:18s}: {v}", flush=True)
    print(f"\nSaved {out_json} in {results['wall_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
