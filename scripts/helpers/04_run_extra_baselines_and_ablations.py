#!/usr/bin/env python3
"""
Phase 4 Step 4: Extra JBHI Baselines (XGBoost, DualView ST-GCN, DualView Transformer)
& PI-DVNet-v2 Architectural Ablations (w/o Physics Stream & FiLM, w/o Cross-View Attention).
============================================================================================
Uses the EXACT SAME 5-fold subject-grouped zero-leakage split, nested inner-val checkpoint
selection, and full clinical audit suite (Full, Age>=50, 1:1 Matched, SameBatch, SameLane,
Early PD, PD_ON vs HC, Zero-Shot PDZ, Within-PD Severity rho, Lane Bias Delta-P).

Output: data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/extra_baselines_and_ablations.json
"""
from __future__ import annotations

import importlib
import json
import os
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))

v2_mod = importlib.import_module("07b_train_pidvnet_v2_invariant")
eval_mod = importlib.import_module("04_evaluate_jbhi_v2_rtmpose26")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
TENSOR_NPZ = V2_DIR / "tensors" / "dualview_pass_tensors_v2.npz"
TENSOR_META = V2_DIR / "tensors" / "pass_tensor_meta_v2.csv"
SESS_CSV = V2_DIR / "features" / "session_features_v2.csv"
INTER_DIR = V2_DIR / "paper1_jbhi_assets" / "intermediate"
INTER_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1) Dual-View ST-GCN (True Spatial-Temporal Graph Convolution on Halpe-26!)
# =============================================================================
# SIDE_JOINTS (19):
# 0:nose, 1:L_sh, 2:R_sh, 3:L_elb, 4:R_elb, 5:L_wri, 6:R_wri,
# 7:L_hip, 8:R_hip, 9:L_knee, 10:R_knee, 11:L_ank, 12:R_ank,
# 13:head, 14:neck, 15:L_toe, 16:R_toe, 17:L_heel, 18:R_heel
SIDE_EDGES = [
    (0, 13), (0, 14), (13, 14), (14, 1), (14, 2), (1, 2),
    (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
    (11, 15), (11, 17), (15, 17), (12, 16), (12, 18), (16, 18),
]
# FRONT_JOINTS (15):
# 0:nose, 1:L_sh, 2:R_sh, 3:L_elb, 4:R_elb, 5:L_wri, 6:R_wri,
# 7:L_hip, 8:R_hip, 9:L_knee, 10:R_knee, 11:L_ank, 12:R_ank, 13:L_toe, 14:R_toe
FRONT_EDGES = [
    (0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
    (11, 13), (12, 14),
]


def norm_adj(n_nodes: int, edges: List[Tuple[int, int]]) -> torch.Tensor:
    A = np.eye(n_nodes, dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    deg = np.sum(A, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-6)))
    return torch.from_numpy((d_inv_sqrt @ A @ d_inv_sqrt).astype(np.float32))


class STGCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, adj: torch.Tensor, dropout: float = 0.25):
        super().__init__()
        self.register_buffer("A", adj)
        self.gcn = nn.Conv2d(c_in, c_out, kernel_size=1)
        self.bn_g = nn.BatchNorm2d(c_out)
        self.tcn = nn.Conv2d(c_out, c_out, kernel_size=(3, 1), padding=(1, 0))
        self.bn_t = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        # x: (B, C, T, V)
        h = torch.einsum("bctv,vw->bctw", x, self.A)
        h = F.gelu(self.bn_g(self.gcn(h)))
        h = self.drop(self.bn_t(self.tcn(h)))
        return F.gelu(h + self.skip(x))


class DualViewSTGCN(nn.Module):
    """Dual-view Spatial-Temporal Graph Convolutional Network on raw 26-pt skeleton graphs (no physics stream)."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        adj_s = norm_adj(19, SIDE_EDGES)
        adj_f = norm_adj(15, FRONT_EDGES)
        self.s1 = STGCNBlock(2, 32, adj_s, dropout=0.25)
        self.s2 = STGCNBlock(32, d_model, adj_s, dropout=0.30)
        self.s3 = STGCNBlock(d_model, d_model, adj_s, dropout=0.30)
        self.f1 = STGCNBlock(2, 32, adj_f, dropout=0.25)
        self.f2 = STGCNBlock(32, d_model, adj_f, dropout=0.30)
        self.f3 = STGCNBlock(d_model, d_model, adj_f, dropout=0.30)
        self.pool_s = v2_mod.MaskedAttnPool(d_model)
        self.pool_f = v2_mod.MaskedAttnPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_model * 4, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, xs, xf, mask):
        # xs: (B, T, 38) -> (B, 2, T, 19); xf: (B, T, 30) -> (B, 2, T, 15)
        B, T, _ = xs.shape
        gs = torch.stack([xs[:, :, :19], xs[:, :, 19:38]], dim=1)  # (B, 2, T, 19)
        gf = torch.stack([xf[:, :, :15], xf[:, :, 15:30]], dim=1)  # (B, 2, T, 15)
        hs = self.s3(self.s2(self.s1(gs))).mean(dim=-1).transpose(1, 2)  # (B, T, D)
        hf = self.f3(self.f2(self.f1(gf))).mean(dim=-1).transpose(1, 2)  # (B, T, D)
        z = torch.cat([self.pool_s(hs, mask), self.pool_f(hf, mask)], dim=-1)
        return self.head(z).squeeze(-1)


# =============================================================================
# 2) Dual-View Temporal Transformer Baseline
# =============================================================================
class DualViewTransformer(nn.Module):
    """Standard 2-layer Dual-View Temporal Transformer Encoder baseline on 26-pt raw coords."""
    def __init__(self, d_model: int = 64, max_len: int = 48):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(68, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool = v2_mod.MaskedAttnPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, xs, xf, mask):
        x = torch.cat([xs[:, :, :38], xf[:, :, :30]], dim=-1)
        h = self.in_proj(x) + self.pos_emb[:, :x.shape[1], :]
        h = self.encoder(h, src_key_padding_mask=(mask < 0.5))
        return self.head(self.pool(h, mask)).squeeze(-1)


# =============================================================================
# 3) PI-DVNet-v2 Architectural Ablations (Same Dynamics-Invariant Input!)
# =============================================================================
class PIDVNetV2_NoPhysics(nn.Module):
    """Ablation: removes 12-ch CoM-ZMP/XCoM physics stream & FiLM gate; keeps dynamics-invariant Side+Front + Cross-Attn."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.enc_s = v2_mod.MultiScaleTCN(76, d_model=d_model, dropout=0.30)
        self.enc_f = v2_mod.MultiScaleTCN(60, d_model=d_model, dropout=0.30)
        self.xattn_sf = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.xattn_fs = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)
        self.pool_sf = v2_mod.MaskedAttnPool(d_model * 2)
        self.head = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(d_model * 4, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.30), nn.Linear(96, 1)
        )

    def forward(self, sd, fd, ph, mask):
        hs, hf = self.enc_s(sd), self.enc_f(fd)
        kp = (mask < 0.5)
        hs = self.norm_s(hs + self.xattn_sf(hs, hf, hf, key_padding_mask=kp)[0])
        hf = self.norm_f(hf + self.xattn_fs(hf, hs, hs, key_padding_mask=kp)[0])
        z = self.pool_sf(torch.cat([hs, hf], dim=-1), mask)
        return self.head(z).squeeze(-1)


class PIDVNetV2_NoCrossAttn(nn.Module):
    """Ablation: removes bidirectional Cross-View Attention; keeps Side+Front + 12-ch Physics FiLM gate."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.enc_s = v2_mod.MultiScaleTCN(76, d_model=d_model, dropout=0.30)
        self.enc_f = v2_mod.MultiScaleTCN(60, d_model=d_model, dropout=0.30)
        self.enc_p = v2_mod.MultiScaleTCN(12, d_model=d_model, dropout=0.25)
        self.phys_gate = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.Sigmoid())
        self.pool_sf = v2_mod.MaskedAttnPool(d_model * 2)
        self.pool_p = v2_mod.MaskedAttnPool(d_model)
        self.head = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(d_model * 6, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.30), nn.Linear(96, 1)
        )

    def forward(self, sd, fd, ph, mask):
        hs, hf, hp = self.enc_s(sd), self.enc_f(fd), self.enc_p(ph)
        hsf_mod = torch.cat([hs, hf], dim=-1) * (0.5 + self.phys_gate(hp))
        z = torch.cat([self.pool_sf(hsf_mod, mask), self.pool_p(hp, mask)], dim=-1)
        return self.head(z).squeeze(-1)


def run_xgb_baseline(df_pd_hc, df_pd_on, df_pdz_off, full_cols, folds, subj_to_fold) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_all = df_pd_hc[full_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_all = eval_mod.prep_demographics(df_pd_hc)
    y_all = (df_pd_hc["cohort"] == "PD").astype(int).values
    X_on = df_pd_on[full_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_on = eval_mod.prep_demographics(df_pd_on)
    X_pz = df_pdz_off[full_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_pz = eval_mod.prep_demographics(df_pdz_off)
    sids_on = df_pd_on["subject_id"].astype(str).values

    oof_p = np.zeros(len(df_pd_hc))
    on_p = np.zeros(len(df_pd_on))
    pz_p = np.zeros(len(df_pdz_off))

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tf = eval_mod.InFoldWScoreTransformer(use_wscore=True).fit(X_all[tr_idx], D_all[tr_idx], y_all[tr_idx])
        Xtr = tf.transform(X_all[tr_idx], D_all[tr_idx], scale=True)
        Xte = tf.transform(X_all[te_idx], D_all[te_idx], scale=True)
        spw = float(np.sum(y_all[tr_idx] == 0)) / max(float(np.sum(y_all[tr_idx] == 1)), 1.0)
        clf = xgb.XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=6, reg_alpha=0.5, reg_lambda=2.0,
            scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=4,
        )
        clf.fit(Xtr, y_all[tr_idx])
        oof_p[te_idx] = clf.predict_proba(Xte)[:, 1]

        p_on_f = clf.predict_proba(tf.transform(X_on, D_on, scale=True))[:, 1]
        for ri, sid in enumerate(sids_on):
            if sid in subj_to_fold:
                if subj_to_fold[sid] == fi:
                    on_p[ri] = p_on_f[ri]
            else:
                on_p[ri] += p_on_f[ri] / len(folds)
        pz_p += clf.predict_proba(tf.transform(X_pz, D_pz, scale=True))[:, 1] / len(folds)
    return oof_p, on_p, pz_p


def train_raw_baseline(name, model_fn, sids_main, y_main, sids_on, sids_pdz, pri_sids, pri_y, on_sids, pdz_sids,
                       xs_pri, xf_pri, mk_pri, xs_on, xf_on, mk_on, xs_pz, xf_pz, mk_pz, folds, subj_to_fold, epochs=26):
    t0 = time.perf_counter()
    oof_l = np.zeros(len(sids_main))
    on_l = np.zeros(len(sids_on))
    pz_l = np.zeros(len(sids_pdz))

    @torch.no_grad()
    def pred(m, xs, xf, mk):
        m.eval(); out = []
        for st in range(0, len(xs), 256):
            out.append(m(torch.from_numpy(xs[st:st+256]).to(DEVICE), torch.from_numpy(xf[st:st+256]).to(DEVICE), torch.from_numpy(mk[st:st+256].astype(np.float32)).to(DEVICE)).cpu().numpy())
        return np.concatenate(out, axis=0)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        v2_mod.set_seed(42 + fi * 100)
        tr_subjs, tr_y = sids_main[tr_idx], y_main[tr_idx]
        te_list = sids_main[te_idx].tolist()
        in_tr_i, in_va_i = next(StratifiedKFold(6, shuffle=True, random_state=100 + fi).split(np.zeros(len(tr_subjs)), tr_y))
        in_tr_set = set(tr_subjs[in_tr_i].tolist())
        in_va_list, in_va_y = tr_subjs[in_va_i].tolist(), tr_y[in_va_i]

        p_tr = np.isin(pri_sids, list(in_tr_set))
        p_va = np.isin(pri_sids, in_va_list)
        p_te = np.isin(pri_sids, te_list)

        ms_s, ss_s = v2_mod.compute_norm(xs_pri[p_tr].astype(np.float32), mk_pri[p_tr])
        ms_f, ss_f = v2_mod.compute_norm(xf_pri[p_tr].astype(np.float32), mk_pri[p_tr])
        tr_xs = v2_mod.apply_norm(xs_pri[p_tr].astype(np.float32), mk_pri[p_tr], ms_s, ss_s)
        tr_xf = v2_mod.apply_norm(xf_pri[p_tr].astype(np.float32), mk_pri[p_tr], ms_f, ss_f)
        va_xs = v2_mod.apply_norm(xs_pri[p_va].astype(np.float32), mk_pri[p_va], ms_s, ss_s)
        va_xf = v2_mod.apply_norm(xf_pri[p_va].astype(np.float32), mk_pri[p_va], ms_f, ss_f)

        ds = torch.utils.data.TensorDataset(torch.from_numpy(tr_xs), torch.from_numpy(tr_xf), torch.from_numpy(mk_pri[p_tr].astype(np.float32)), torch.from_numpy(pri_y[p_tr]))
        dl = DataLoader(ds, batch_size=128, shuffle=True)

        pos_w = torch.tensor([float(np.sum(pri_y[p_tr] == 0)) / max(float(np.sum(pri_y[p_tr] == 1)), 1.0)], device=DEVICE)
        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_va, best_st = -1.0, None
        for ep in range(epochs):
            model.train()
            for bxs, bxf, bm, by in dl:
                bxs, bxf, bm, by = bxs.to(DEVICE), bxf.to(DEVICE), bm.to(DEVICE), by.to(DEVICE)
                if np.random.rand() < 0.5:
                    bxs = bxs + torch.randn_like(bxs) * 0.04 * bm.unsqueeze(-1)
                    bxf = bxf + torch.randn_like(bxf) * 0.04 * bm.unsqueeze(-1)
                opt.zero_grad()
                loss = crit(model(bxs, bxf, bm), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= 6:
                va_auc = float(roc_auc_score(in_va_y, v2_mod.agg_subject(pred(model, va_xs, va_xf, mk_pri[p_va]), pri_sids[p_va], in_va_list)))
                if va_auc > best_va:
                    best_va, best_st = va_auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if best_st is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})

        te_xs = v2_mod.apply_norm(xs_pri[p_te].astype(np.float32), mk_pri[p_te], ms_s, ss_s)
        te_xf = v2_mod.apply_norm(xf_pri[p_te].astype(np.float32), mk_pri[p_te], ms_f, ss_f)
        oof_l[te_idx] = v2_mod.agg_subject(pred(model, te_xs, te_xf, mk_pri[p_te]), pri_sids[p_te], te_list)

        on_pl = pred(model, v2_mod.apply_norm(xs_on.astype(np.float32), mk_on, ms_s, ss_s), v2_mod.apply_norm(xf_on.astype(np.float32), mk_on, ms_f, ss_f), mk_on)
        on_sl = v2_mod.agg_subject(on_pl, on_sids, sids_on)
        for ri, sid in enumerate(sids_on):
            if sid in subj_to_fold:
                if subj_to_fold[sid] == fi:
                    on_l[ri] = on_sl[ri]
            else:
                on_l[ri] += on_sl[ri] / len(folds)

        pz_pl = pred(model, v2_mod.apply_norm(xs_pz.astype(np.float32), mk_pz, ms_s, ss_s), v2_mod.apply_norm(xf_pz.astype(np.float32), mk_pz, ms_f, ss_f), mk_pz)
        pz_l += v2_mod.agg_subject(pz_pl, pdz_sids, sids_pdz) / len(folds)

    print(f"  Finished {name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 1.0 / (1.0 + np.exp(-oof_l)), 1.0 / (1.0 + np.exp(-on_l)), 1.0 / (1.0 + np.exp(-pz_l))


def train_inv_ablation(name, model_fn, sids_main, y_main, sids_on, sids_pdz, pri_sids, pri_y, on_sids, pdz_sids,
                       sd_pri, fd_pri, ph_pri, mk_pri, sd_on, fd_on, ph_on, mk_on, sd_pz, fd_pz, ph_pz, mk_pz, folds, subj_to_fold, epochs=28):
    t0 = time.perf_counter()
    oof_l = np.zeros(len(sids_main))
    on_l = np.zeros(len(sids_on))
    pz_l = np.zeros(len(sids_pdz))

    for fi, (tr_idx, te_idx) in enumerate(folds):
        v2_mod.set_seed(2026 + fi * 100)
        tr_subjs, tr_y = sids_main[tr_idx], y_main[tr_idx]
        te_list = sids_main[te_idx].tolist()
        in_tr_i, in_va_i = next(StratifiedKFold(6, shuffle=True, random_state=300 + fi).split(np.zeros(len(tr_subjs)), tr_y))
        in_tr_set = set(tr_subjs[in_tr_i].tolist())
        in_va_list, in_va_y = tr_subjs[in_va_i].tolist(), tr_y[in_va_i]

        p_tr = np.isin(pri_sids, list(in_tr_set))
        p_va = np.isin(pri_sids, in_va_list)
        p_te = np.isin(pri_sids, te_list)

        ms_s, ss_s = v2_mod.compute_norm(sd_pri[p_tr], mk_pri[p_tr])
        ms_f, ss_f = v2_mod.compute_norm(fd_pri[p_tr], mk_pri[p_tr])
        ms_p, ss_p = v2_mod.compute_norm(ph_pri[p_tr], mk_pri[p_tr])

        ds_tr = v2_mod.InvariantPassDataset(
            v2_mod.apply_norm(sd_pri[p_tr], mk_pri[p_tr], ms_s, ss_s),
            v2_mod.apply_norm(fd_pri[p_tr], mk_pri[p_tr], ms_f, ss_f),
            v2_mod.apply_norm(ph_pri[p_tr], mk_pri[p_tr], ms_p, ss_p),
            mk_pri[p_tr], pri_y[p_tr], augment=True,
        )
        dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

        va_sd = v2_mod.apply_norm(sd_pri[p_va], mk_pri[p_va], ms_s, ss_s)
        va_fd = v2_mod.apply_norm(fd_pri[p_va], mk_pri[p_va], ms_f, ss_f)
        va_ph = v2_mod.apply_norm(ph_pri[p_va], mk_pri[p_va], ms_p, ss_p)

        pos_w = torch.tensor([float(np.sum(pri_y[p_tr] == 0)) / max(float(np.sum(pri_y[p_tr] == 1)), 1.0)], device=DEVICE)
        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_va, best_st = -1.0, None
        for ep in range(epochs):
            model.train()
            for bsd, bfd, bph, bm, by in dl_tr:
                opt.zero_grad()
                loss = crit(model(bsd.to(DEVICE), bfd.to(DEVICE), bph.to(DEVICE), bm.to(DEVICE)), by.to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= 6:
                v_auc = float(roc_auc_score(in_va_y, v2_mod.agg_subject(v2_mod.predict_passes(model, va_sd, va_fd, va_ph, mk_pri[p_va]), pri_sids[p_va], in_va_list)))
                if v_auc > best_va:
                    best_va, best_st = v_auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if best_st is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})

        te_pl = v2_mod.predict_passes(model, v2_mod.apply_norm(sd_pri[p_te], mk_pri[p_te], ms_s, ss_s), v2_mod.apply_norm(fd_pri[p_te], mk_pri[p_te], ms_f, ss_f), v2_mod.apply_norm(ph_pri[p_te], mk_pri[p_te], ms_p, ss_p), mk_pri[p_te])
        oof_l[te_idx] = v2_mod.agg_subject(te_pl, pri_sids[p_te], te_list)

        on_pl = v2_mod.predict_passes(model, v2_mod.apply_norm(sd_on, mk_on, ms_s, ss_s), v2_mod.apply_norm(fd_on, mk_on, ms_f, ss_f), v2_mod.apply_norm(ph_on, mk_on, ms_p, ss_p), mk_on)
        on_sl = v2_mod.agg_subject(on_pl, on_sids, sids_on)
        for ri, sid in enumerate(sids_on):
            if sid in subj_to_fold:
                if subj_to_fold[sid] == fi:
                    on_l[ri] = on_sl[ri]
            else:
                on_l[ri] += on_sl[ri] / len(folds)

        pz_pl = v2_mod.predict_passes(model, v2_mod.apply_norm(sd_pz, mk_pz, ms_s, ss_s), v2_mod.apply_norm(fd_pz, mk_pz, ms_f, ss_f), v2_mod.apply_norm(ph_pz, mk_pz, ms_p, ss_p), mk_pz)
        pz_l += v2_mod.agg_subject(pz_pl, pdz_sids, sids_pdz) / len(folds)

    print(f"  Finished {name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 1.0 / (1.0 + np.exp(-oof_l)), 1.0 / (1.0 + np.exp(-on_l)), 1.0 / (1.0 + np.exp(-pz_l))


def main():
    print("=" * 100)
    print("PHASE 4 STEP 4: Extra JBHI Baselines (XGB, ST-GCN, Transformer) & PI-DVNet-v2 Ablations")
    print("=" * 100)

    df_sess = pd.read_csv(SESS_CSV, keep_default_na=False, na_values=[""])
    df_pd_hc = df_sess[((df_sess["cohort"] == "HC") & (df_sess["medication_state"] == "NA")) | ((df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF"))].sort_values("subject_id").reset_index(drop=True)
    df_pd_on = df_sess[(df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "ON")].sort_values("subject_id").reset_index(drop=True)
    df_pdz_off = df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "OFF")].sort_values("subject_id").reset_index(drop=True)

    aud = pd.read_csv(V2_DIR / "features" / "pair_sync_audit_v2.csv", keep_default_na=False)
    aud = aud[aud["sync_ok"].astype(str).str.lower() == "true"].drop_duplicates("subject_id")
    fx_map = {}
    for r in aud.itertuples():
        kf = np.load(V2_DIR / "skeletons" / r.subject_id / f"{r.record_id_f}.npz", allow_pickle=False)["kpts_walker"].astype(np.float32)
        vf = (kf[:, 11, 2] > 0.3) & (kf[:, 12, 2] > 0.3)
        if vf.sum() >= 10:
            fx_map[r.subject_id] = float(np.median(0.5 * (kf[vf, 11, 0] + kf[vf, 12, 0])))
    df_pd_hc["fx_hip"] = df_pd_hc["subject_id"].map(fx_map)

    sids_main = df_pd_hc["subject_id"].astype(str).values
    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    sids_on = df_pd_on["subject_id"].astype(str).tolist()
    sids_pdz = df_pdz_off["subject_id"].astype(str).tolist()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(df_pd_hc)), y_main))
    subj_to_fold = {sids_main[idx]: fi for fi, (_, te_idx) in enumerate(folds) for idx in te_idx}

    hc_m, pd_m = (y_main == 0), (y_main == 1)
    age = pd.to_numeric(df_pd_hc["age"], errors="coerce").values
    hy = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    up = pd.to_numeric(df_pd_hc["updrs_off"], errors="coerce").values
    mv = pd.to_numeric(df_pd_hc["movement_off"], errors="coerce").values
    matched = df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"
    same_bch = (df_pd_hc["dominant_wave"].values == "ALL_DATA")
    same_lane = (df_pd_hc["fx_hip"].values >= 700.0)

    def summarize(p_main, p_on, p_pdz):
        fpr, tpr, _ = roc_curve(y_main, p_main)
        idx90 = np.where(fpr <= 0.10)[0]
        sens90 = float(tpr[idx90[-1]]) if len(idx90) > 0 else 0.0
        return {
            "Full_AUC": round(float(roc_auc_score(y_main, p_main)), 4),
            "Age50_AUC": round(float(roc_auc_score(y_main[age >= 50], p_main[age >= 50])), 4),
            "Matched_AUC": round(float(roc_auc_score(y_main[matched], p_main[matched])), 4),
            "SameBatch_AUC": round(float(roc_auc_score(y_main[same_bch], p_main[same_bch])), 4),
            "SameLane_AUC": round(float(roc_auc_score(y_main[same_lane], p_main[same_lane])), 4),
            "Early_HY1p5_AUC": round(float(roc_auc_score(y_main[hc_m | (pd_m & (hy <= 1.5))], p_main[hc_m | (pd_m & (hy <= 1.5))])), 4),
            "PD_ON_vs_HC_AUC": round(float(roc_auc_score(np.concatenate([np.zeros(hc_m.sum()), np.ones(len(p_on))]), np.concatenate([p_main[hc_m], p_on]))), 4),
            "ZeroShot_PDZ_AUC": round(float(roc_auc_score(np.concatenate([np.zeros(hc_m.sum()), np.ones(len(p_pdz))]), np.concatenate([p_main[hc_m], p_pdz]))), 4),
            "BAcc": round(float(balanced_accuracy_score(y_main, (p_main >= 0.5).astype(int))), 4),
            "Sens90": round(sens90, 4),
            "Lane_Bias_DeltaP": round(float(np.mean(p_main[pd_m & (~same_lane)]) - np.mean(p_main[pd_m & same_lane])), 4),
            "PD_rho_HY": round(float(spearmanr(p_main[pd_m], hy[pd_m])[0]), 4),
            "PD_rho_Gait310": round(float(spearmanr(p_main[pd_m], mv[pd_m])[0]), 4),
            "PD_rho_UPDRS": round(float(spearmanr(p_main[pd_m], up[pd_m])[0]), 4),
        }

    results = {}

    # 1) XGBoost W-Score baseline
    full_cols = (
        eval_mod.DOMAIN_A_PACE + eval_mod.DOMAIN_B_POSTURE_ARM + eval_mod.DOMAIN_C_SAG_ZMP
        + eval_mod.DOMAIN_D_CORONAL_2DZMP + eval_mod.DOMAIN_E_TURNING + eval_mod.DOMAIN_F_FOOT_MOS
    )
    px_m, px_on, px_pz = run_xgb_baseline(df_pd_hc, df_pd_on, df_pdz_off, full_cols, folds, subj_to_fold)
    results["Tabular_XGBoost_WScore"] = summarize(px_m, px_on, px_pz)
    print(f"  XGBoost W-Score          : {results['Tabular_XGBoost_WScore']}", flush=True)

    # Load pass tensors
    d_npz = np.load(TENSOR_NPZ, allow_pickle=False)
    xs_all, xf_all, mask_all = d_npz["X_side"], d_npz["X_front"], d_npz["mask"]
    sd_all, fd_all, ph_all = v2_mod.build_dynamics_invariant_tensors(xs_all, xf_all, mask_all)
    df_meta = pd.read_csv(TENSOR_META, keep_default_na=False, na_values=[""])

    m_pri = (((df_meta["cohort"] == "HC") & (df_meta["medication_state"] == "NA")) | ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "OFF"))).values
    m_on = ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "ON")).values
    m_pdz = ((df_meta["cohort"] == "PDZ") & (df_meta["medication_state"] == "OFF")).values

    pri_sids = df_meta.loc[m_pri, "subject_id"].astype(str).values
    pri_y = (df_meta.loc[m_pri, "cohort"] == "PD").astype(np.float32).values
    on_sids = df_meta.loc[m_on, "subject_id"].astype(str).values
    pdz_sids = df_meta.loc[m_pdz, "subject_id"].astype(str).values

    # 2) DualView ST-GCN & 3) DualView Transformer (raw 26-pt skeleton baselines)
    for name, fn in [
        ("Deep_DualView_STGCN", lambda: DualViewSTGCN(d_model=64)),
        ("Deep_DualView_Transformer", lambda: DualViewTransformer(d_model=64)),
    ]:
        pm, pon, ppz = train_raw_baseline(
            name, fn, sids_main, y_main, sids_on, sids_pdz, pri_sids, pri_y, on_sids, pdz_sids,
            xs_all[m_pri, :, :38], xf_all[m_pri, :, :30], mask_all[m_pri],
            xs_all[m_on, :, :38], xf_all[m_on, :, :30], mask_all[m_on],
            xs_all[m_pdz, :, :38], xf_all[m_pdz, :, :30], mask_all[m_pdz],
            folds, subj_to_fold, epochs=26,
        )
        results[name] = summarize(pm, pon, ppz)
        print(f"  {name:25s}: {results[name]}", flush=True)

    # 4) PI-DVNet-v2 Architectural Ablations (w/o Physics Stream & FiLM; w/o Cross-View Attention)
    for name, fn in [
        ("Ablation_PIDVNetV2_wo_PhysicsFiLM", lambda: PIDVNetV2_NoPhysics(d_model=64)),
        ("Ablation_PIDVNetV2_wo_CrossAttn", lambda: PIDVNetV2_NoCrossAttn(d_model=64)),
    ]:
        pm, pon, ppz = train_inv_ablation(
            name, fn, sids_main, y_main, sids_on, sids_pdz, pri_sids, pri_y, on_sids, pdz_sids,
            sd_all[m_pri], fd_all[m_pri], ph_all[m_pri], mask_all[m_pri],
            sd_all[m_on], fd_all[m_on], ph_all[m_on], mask_all[m_on],
            sd_all[m_pdz], fd_all[m_pdz], ph_all[m_pdz], mask_all[m_pdz],
            folds, subj_to_fold, epochs=28,
        )
        results[name] = summarize(pm, pon, ppz)
        print(f"  {name:25s}: {results[name]}", flush=True)

    out_path = INTER_DIR / "extra_baselines_and_ablations.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved extra baselines & ablations to: {out_path}")


if __name__ == "__main__":
    main()
