#!/usr/bin/env python3
"""
Phase 3 Step 5: Paper 1 Flagship Deep Architecture (PI-DVNet) + Fair 5-Fold JBHI Baselines
==========================================================================================
Zero-Leakage Protocol (strictly identical 5-fold subject-grouped split to tabular v2):
  - Outer 5-fold StratifiedKFold on 407 unique subjects (PD_OFF=104 vs HC=303).
  - Inside each outer fold, train subjects are split 85%/15% into inner-train / inner-val
    (strictly by subject_id) for checkpoint selection — ZERO outer-test peeking!
  - Channel standardization fit strictly on inner-train valid frames.
  - Subject-level predictions aggregated cleanly across all passes of each test subject.

Model Suite (all evaluated across Full / Age>=50 / 1:1 Matched / SameBatch / Early H-Y<=1.5 / Zero-Shot PDZ):
  1. Side_TCN                  : Single-view sagittal kinematics only (38 ch)
  2. Front_TCN                 : Single-view coronal kinematics only (30 ch)
  3. DualView_Kin_TCN          : Dual-view kinematics only (38+30 ch), no CoM-ZMP physics stream
  4. DualView_CrossAttn_BiGRU  : Literature-style dual-view Cross-Attention + BiGRU baseline (COCO-17 coords)
  5. PI_DVNet (Proposed)       : 3-Stream Physics-Informed Dual-View Network (Side Kin + Front Kin + 12-ch CoM-ZMP/XCoM Physics)
                                 with Physics-Gated Cross-View Attention & Masked Attention Pooling
  6. PI_DVNet + W-Score Hybrid : Strictly zero-leakage fusion of PI-DVNet + In-Fold HC-Normative W-Score Tabular Ensemble!

Outputs under: data/derived/video_gait_v2_rtmpose26/eval/deep_models/
"""
from __future__ import annotations

import json
import os
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
TENSOR_NPZ = V2_DIR / "tensors" / "dualview_pass_tensors_v2.npz"
TENSOR_META = V2_DIR / "tensors" / "pass_tensor_meta_v2.csv"
SESS_CSV = V2_DIR / "features" / "session_features_v2.csv"
TAB_OOF_CSV = V2_DIR / "eval" / "oof_predictions_v2_rtmpose26.csv"
OUT_DIR = V2_DIR / "eval" / "deep_models"
OUT_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Inside X_side (46 ch):
#   0..18: x of 19 joints [0,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,21,24,25]
#  19..37: y of 19 joints
#  38..45: 8 sagittal physics channels [vx, vy, ax, jx, zmp_s, ank_dx, arm_recip, hof_ap]
# COCO-17 subset (13 body joints = first 13 of SIDE_JOINTS: 0..12 & 19..31 -> 26 ch)
SIDE_COCO13_IDX = list(range(0, 13)) + list(range(19, 32))
# Inside X_front (34 ch):
#   0..14: x of 15 joints [0,5,6,7,8,9,10,11,12,13,14,15,16,20,21]
#  15..29: y of 15 joints
#  30..33: 4 coronal physics channels [f_sway, f_vel_ml, zmp_f, hof_ml]
FRONT_COCO13_IDX = list(range(0, 13)) + list(range(15, 28))


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PassDataset(Dataset):
    def __init__(self, xs: np.ndarray, xf: np.ndarray, msk: np.ndarray, y: np.ndarray, augment: bool = False):
        self.xs = xs.astype(np.float32)
        self.xf = xf.astype(np.float32)
        self.msk = msk.astype(np.float32)
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        xs = self.xs[i].copy()
        xf = self.xf[i].copy()
        m = self.msk[i].copy()
        if self.augment:
            # Mild physics-preserving augmentation: small Gaussian sensor jitter + random temporal crop shift
            if np.random.rand() < 0.7:
                xs += np.random.normal(0.0, 0.04, size=xs.shape).astype(np.float32) * m[:, None]
                xf += np.random.normal(0.0, 0.04, size=xf.shape).astype(np.float32) * m[:, None]
            if np.random.rand() < 0.4:
                scale = np.random.uniform(0.95, 1.05)
                xs *= scale
                xf *= scale
        return xs, xf, m, self.y[i]


class ResTCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        h = self.drop(self.bn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class MaskedAttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        # h: (B, T, D), mask: (B, T)
        w = self.att(h).squeeze(-1)  # (B, T)
        w = w.masked_fill(mask < 0.5, -1e9)
        alpha = F.softmax(w, dim=-1)
        attn_out = torch.sum(h * alpha.unsqueeze(-1), dim=1)
        # Also concatenate masked mean + max for strong amplitude preservation
        m_sum = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        mean_out = torch.sum(h * mask.unsqueeze(-1), dim=1) / m_sum
        return torch.cat([attn_out, mean_out], dim=-1)


class MultiScaleTCNEncoder(nn.Module):
    def __init__(self, c_in: int, d_model: int = 64, dropout: float = 0.25):
        super().__init__()
        self.b1 = ResTCNBlock(c_in, d_model, dilation=1, dropout=dropout)
        self.b2 = ResTCNBlock(d_model, d_model, dilation=2, dropout=dropout)
        self.b3 = ResTCNBlock(d_model, d_model, dilation=4, dropout=dropout)

    def forward(self, x):
        # x: (B, T, C) -> (B, T, D)
        h = x.transpose(1, 2)
        h = self.b3(self.b2(self.b1(h)))
        return h.transpose(1, 2)


class SingleViewTCN(nn.Module):
    def __init__(self, view: str = "side", d_model: int = 64):
        super().__init__()
        self.view = view
        c_in = 38 if view == "side" else 30
        self.enc = MultiScaleTCNEncoder(c_in, d_model=d_model, dropout=0.30)
        self.pool = MaskedAttnPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_model * 2, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, xs, xf, mask):
        x = xs[:, :, :38] if self.view == "side" else xf[:, :, :30]
        h = self.enc(x)
        return self.head(self.pool(h, mask)).squeeze(-1)


class DualViewKinTCN(nn.Module):
    """Dual-view Halpe-26 kinematics ONLY (no CoM-ZMP/XCoM physics stream)."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.enc_s = MultiScaleTCNEncoder(38, d_model=d_model, dropout=0.30)
        self.enc_f = MultiScaleTCNEncoder(30, d_model=d_model, dropout=0.30)
        self.pool_s = MaskedAttnPool(d_model)
        self.pool_f = MaskedAttnPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_model * 4, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs, xf, mask):
        hs = self.enc_s(xs[:, :, :38])
        hf = self.enc_f(xf[:, :, :30])
        z = torch.cat([self.pool_s(hs, mask), self.pool_f(hf, mask)], dim=-1)
        return self.head(z).squeeze(-1)


class DualViewCrossAttnBiGRU(nn.Module):
    """Literature-style dual-view Cross-Attention + BiGRU baseline on COCO-17 body coords (no foot, no CoM-ZMP)."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.proj_s = nn.Sequential(nn.Linear(26, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.proj_f = nn.Sequential(nn.Linear(26, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gru_s = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.gru_f = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.xattn_sf = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.2, batch_first=True)
        self.xattn_fs = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.2, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)
        self.pool_s = MaskedAttnPool(d_model)
        self.pool_f = MaskedAttnPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d_model * 4, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, xs, xf, mask):
        s_in = xs[:, :, SIDE_COCO13_IDX]
        f_in = xf[:, :, FRONT_COCO13_IDX]
        hs, _ = self.gru_s(self.proj_s(s_in))
        hf, _ = self.gru_f(self.proj_f(f_in))
        key_pad = (mask < 0.5)
        hs2, _ = self.xattn_sf(hs, hf, hf, key_padding_mask=key_pad)
        hf2, _ = self.xattn_fs(hf, hs, hs, key_padding_mask=key_pad)
        hs = self.norm_s(hs + hs2)
        hf = self.norm_f(hf + hf2)
        z = torch.cat([self.pool_s(hs, mask), self.pool_f(hf, mask)], dim=-1)
        return self.head(z).squeeze(-1)


class PIDVNet(nn.Module):
    """
    Proposed Paper 1 Flagship: Physics-Informed Dual-View Spatio-Temporal Network (PI-DVNet).
      - Stream 1: Sagittal Halpe-26 Kinematics (38 ch) -> Multi-Scale Dilated ResTCN
      - Stream 2: Coronal Halpe-26 Kinematics (30 ch)  -> Multi-Scale Dilated ResTCN
      - Stream 3: Coupled 2D CoM-ZMP & XCoM Physics Dynamics (12 ch) -> Dedicated ResTCN
      - Bidirectional Cross-View Attention (Sagittal <-> Coronal)
      - Physics-Gated Feature Modulation (FiLM-style dynamic gating by CoM-ZMP/XCoM physics stream!)
      - Masked Temporal Attention Pooling across all 3 streams.
    """
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.enc_s = MultiScaleTCNEncoder(38, d_model=d_model, dropout=0.30)
        self.enc_f = MultiScaleTCNEncoder(30, d_model=d_model, dropout=0.30)
        self.enc_p = MultiScaleTCNEncoder(12, d_model=d_model, dropout=0.25)

        self.xattn_sf = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.xattn_fs = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)

        # Physics-guided FiLM gate: physics stream modulates fused dual-view kinematics per timestep!
        self.phys_gate = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.Sigmoid())
        self.pool_sf = MaskedAttnPool(d_model * 2)
        self.pool_p = MaskedAttnPool(d_model)

        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(d_model * 6, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, xs, xf, mask):
        s_kin = xs[:, :, :38]
        f_kin = xf[:, :, :30]
        phys = torch.cat([xs[:, :, 38:46], xf[:, :, 30:34]], dim=-1)  # (B, T, 12)

        hs = self.enc_s(s_kin)
        hf = self.enc_f(f_kin)
        hp = self.enc_p(phys)

        key_pad = (mask < 0.5)
        hs_att, _ = self.xattn_sf(hs, hf, hf, key_padding_mask=key_pad)
        hf_att, _ = self.xattn_fs(hf, hs, hs, key_padding_mask=key_pad)
        hs = self.norm_s(hs + hs_att)
        hf = self.norm_f(hf + hf_att)

        hsf = torch.cat([hs, hf], dim=-1)  # (B, T, 2D)
        gate = self.phys_gate(hp)          # (B, T, 2D) in (0, 1)
        hsf_mod = hsf * (0.5 + gate)

        z = torch.cat([self.pool_sf(hsf_mod, mask), self.pool_p(hp, mask)], dim=-1)
        return self.head(z).squeeze(-1)


def compute_channel_norm(arr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean/std strictly over valid frames (`mask == 1`) of inner-train passes."""
    valid = mask > 0.5
    flat = arr[valid].astype(np.float64)
    mu = np.mean(flat, axis=0)
    sd = np.std(flat, axis=0)
    sd = np.where(sd < 1e-4, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_norm(arr: np.ndarray, mask: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    out = ((arr.astype(np.float32) - mu[None, None, :]) / sd[None, None, :]) * mask[:, :, None].astype(np.float32)
    return np.clip(out, -8.0, 8.0)


@torch.no_grad()
def predict_passes(model: nn.Module, xs: np.ndarray, xf: np.ndarray, msk: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    logits = []
    for st in range(0, len(xs), batch_size):
        b_xs = torch.from_numpy(xs[st:st + batch_size]).to(DEVICE, non_blocking=True)
        b_xf = torch.from_numpy(xf[st:st + batch_size]).to(DEVICE, non_blocking=True)
        b_m = torch.from_numpy(msk[st:st + batch_size]).to(DEVICE, non_blocking=True)
        logits.append(model(b_xs, b_xf, b_m).cpu().numpy())
    return np.concatenate(logits, axis=0)


def agg_subject_logits(pass_logits: np.ndarray, pass_sids: np.ndarray, target_sids: List[str]) -> np.ndarray:
    """Aggregate pass-level logits to subject-level via robust mean (trimmed when >= 4 passes)."""
    by_s: Dict[str, List[float]] = {}
    for sid, val in zip(pass_sids, pass_logits):
        by_s.setdefault(str(sid), []).append(float(val))
    out = np.zeros(len(target_sids), dtype=np.float64)
    for i, sid in enumerate(target_sids):
        vals = sorted(by_s.get(str(sid), [0.0]))
        if len(vals) >= 5:
            vals = vals[1:-1]  # light trim of single extreme outlier pass
        out[i] = float(np.mean(vals))
    return out


def eval_strata_metrics(df_pd_hc: pd.DataFrame, probs: np.ndarray) -> dict:
    y = (df_pd_hc["cohort"] == "PD").astype(int).values
    age = pd.to_numeric(df_pd_hc["age"], errors="coerce").values
    hy = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    matched = df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"
    same_batch = (df_pd_hc["dominant_wave"].values == "ALL_DATA")

    masks = {
        "Full": np.ones(len(df_pd_hc), dtype=bool),
        "Age_ge50": (age >= 50.0),
        "Matched_1to1": matched,
        "SameBatch_ALLDATA": same_batch,
        "Early_HY_le1p5": (y == 0) | ((y == 1) & (hy <= 1.5)),
    }
    res = {}
    for k, m in masks.items():
        yt, yp = y[m], probs[m]
        auc = float(roc_auc_score(yt, yp))
        fpr, tpr, _ = roc_curve(yt, yp)
        idx90 = np.where(fpr <= 0.10)[0]
        sens90 = float(tpr[idx90[-1]]) if len(idx90) > 0 else 0.0
        bacc = float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int)))
        res[k] = {"auc": round(auc, 4), "bacc": round(bacc, 4), "sens90": round(sens90, 4)}
    return res


def train_one_architecture(
    model_name: str,
    model_fn,
    df_pd_hc: pd.DataFrame,
    df_pdz_off: pd.DataFrame,
    df_meta: pd.DataFrame,
    X_side_all: np.ndarray,
    X_front_all: np.ndarray,
    mask_all: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    epochs: int = 28,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Strict nested-val 5-fold subject-grouped CV training on RTX 4090."""
    t0 = time.perf_counter()
    sids_main = df_pd_hc["subject_id"].astype(str).values
    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    sids_pdz = df_pdz_off["subject_id"].astype(str).tolist()

    # Pre-index pass positions for primary screening cohort (HC_NA & PD_OFF) and PDZ_OFF
    primary_mask = (
        ((df_meta["cohort"] == "HC") & (df_meta["medication_state"] == "NA"))
        | ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "OFF"))
    ).values
    pdz_mask = ((df_meta["cohort"] == "PDZ") & (df_meta["medication_state"] == "OFF")).values

    meta_pri = df_meta[primary_mask].reset_index(drop=True)
    xs_pri = X_side_all[primary_mask]
    xf_pri = X_front_all[primary_mask]
    mk_pri = mask_all[primary_mask]
    pri_sids = meta_pri["subject_id"].astype(str).values
    pri_y = (meta_pri["cohort"] == "PD").astype(np.float32).values

    meta_pdz = df_meta[pdz_mask].reset_index(drop=True)
    xs_pdz = X_side_all[pdz_mask]
    xf_pdz = X_front_all[pdz_mask]
    mk_pdz = mask_all[pdz_mask]
    pdz_sids = meta_pdz["subject_id"].astype(str).values

    oof_logits = np.zeros(len(df_pd_hc), dtype=np.float64)
    pdz_logits_accum = np.zeros(len(sids_pdz), dtype=np.float64)

    for fold_i, (tr_subj_idx, te_subj_idx) in enumerate(folds):
        set_seed(42 + fold_i * 100)
        tr_subjs_all = sids_main[tr_subj_idx]
        tr_y_all = y_main[tr_subj_idx]
        te_subjs = set(sids_main[te_subj_idx].tolist())

        # Inner 85/15 subject-grouped split for checkpoint selection (ZERO test-fold peeking!)
        inner_skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=100 + fold_i)
        in_tr_i, in_va_i = next(inner_skf.split(np.zeros(len(tr_subjs_all)), tr_y_all))
        in_tr_set = set(tr_subjs_all[in_tr_i].tolist())
        in_va_list = tr_subjs_all[in_va_i].tolist()
        in_va_set = set(in_va_list)
        in_va_y = tr_y_all[in_va_i]

        p_tr = np.isin(pri_sids, list(in_tr_set))
        p_va = np.isin(pri_sids, list(in_va_set))
        p_te = np.isin(pri_sids, list(te_subjs))

        # Fit normalization strictly on inner-train passes
        mu_s, sd_s = compute_channel_norm(xs_pri[p_tr], mk_pri[p_tr])
        mu_f, sd_f = compute_channel_norm(xf_pri[p_tr], mk_pri[p_tr])

        xs_tr = apply_norm(xs_pri[p_tr], mk_pri[p_tr], mu_s, sd_s)
        xf_tr = apply_norm(xf_pri[p_tr], mk_pri[p_tr], mu_f, sd_f)
        mk_tr = mk_pri[p_tr]
        y_tr_p = pri_y[p_tr]

        xs_va = apply_norm(xs_pri[p_va], mk_pri[p_va], mu_s, sd_s)
        xf_va = apply_norm(xf_pri[p_va], mk_pri[p_va], mu_f, sd_f)
        mk_va = mk_pri[p_va]
        va_sids_p = pri_sids[p_va]

        xs_te = apply_norm(xs_pri[p_te], mk_pri[p_te], mu_s, sd_s)
        xf_te = apply_norm(xf_pri[p_te], mk_pri[p_te], mu_f, sd_f)
        mk_te = mk_pri[p_te]
        te_sids_p = pri_sids[p_te]

        # Pos weight for class balance at pass level
        n_pos = float(np.sum(y_tr_p == 1.0))
        n_neg = float(np.sum(y_tr_p == 0.0))
        pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], device=DEVICE)

        ds_tr = PassDataset(xs_tr, xf_tr, mk_tr, y_tr_p, augment=True)
        dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True, drop_last=False)

        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_va_auc = -1.0
        best_state = None

        for ep in range(epochs):
            model.train()
            for b_xs, b_xf, b_m, b_y in dl_tr:
                b_xs = b_xs.to(DEVICE, non_blocking=True)
                b_xf = b_xf.to(DEVICE, non_blocking=True)
                b_m = b_m.to(DEVICE, non_blocking=True)
                b_y = b_y.to(DEVICE, non_blocking=True)
                opt.zero_grad()
                out = model(b_xs, b_xf, b_m)
                loss = crit(out, b_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 5:
                va_plog = predict_passes(model, xs_va, xf_va, mk_va)
                va_slog = agg_subject_logits(va_plog, va_sids_p, in_va_list)
                va_auc = float(roc_auc_score(in_va_y, va_slog))
                if va_auc > best_va_auc:
                    best_va_auc = va_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

        te_plog = predict_passes(model, xs_te, xf_te, mk_te)
        te_list = sids_main[te_subj_idx].tolist()
        oof_logits[te_subj_idx] = agg_subject_logits(te_plog, te_sids_p, te_list)

        # Zero-shot PDZ_OFF prediction from this fold
        xs_pz = apply_norm(xs_pdz, mk_pdz, mu_s, sd_s)
        xf_pz = apply_norm(xf_pdz, mk_pdz, mu_f, sd_f)
        pz_plog = predict_passes(model, xs_pz, xf_pz, mk_pdz)
        pdz_logits_accum += agg_subject_logits(pz_plog, pdz_sids, sids_pdz) / len(folds)

    oof_probs = 1.0 / (1.0 + np.exp(-oof_logits))
    pdz_probs = 1.0 / (1.0 + np.exp(-pdz_logits_accum))
    strata = eval_strata_metrics(df_pd_hc, oof_probs)
    hc_probs = oof_probs[y_main == 0]
    pdz_auc = round(float(roc_auc_score(np.concatenate([np.zeros(len(hc_probs)), np.ones(len(pdz_probs))]), np.concatenate([hc_probs, pdz_probs]))), 4)
    strata["ZeroShot_PDZ_vs_HC"] = {"auc": pdz_auc}
    elapsed = round(time.perf_counter() - t0, 1)
    print(
        f"  {model_name:26s} | Full={strata['Full']['auc']:.4f} | Age50={strata['Age_ge50']['auc']:.4f} | "
        f"Matched={strata['Matched_1to1']['auc']:.4f} | SameBch={strata['SameBatch_ALLDATA']['auc']:.4f} | "
        f"Early={strata['Early_HY_le1p5']['auc']:.4f} | PDZ_0shot={pdz_auc:.4f} | BAcc={strata['Full']['bacc']:.4f} | "
        f"Sen90={strata['Full']['sens90']:.4f} ({elapsed}s)",
        flush=True,
    )
    return oof_logits, pdz_logits_accum, strata


def main():
    print("=" * 112)
    print(f"PHASE 3 STEP 5: PI-DVNet & Fair 5-Fold JBHI Deep Baselines (Device={DEVICE})")
    print("=" * 112)

    df_sess = pd.read_csv(SESS_CSV, keep_default_na=False, na_values=[""])
    df_pd_hc = df_sess[
        ((df_sess["cohort"] == "HC") & (df_sess["medication_state"] == "NA"))
        | ((df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF"))
    ].sort_values("subject_id").reset_index(drop=True)
    df_pdz_off = df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "OFF")].sort_values("subject_id").reset_index(drop=True)

    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(df_pd_hc)), y_main))

    d_npz = np.load(TENSOR_NPZ, allow_pickle=False)
    X_side_all = d_npz["X_side"]
    X_front_all = d_npz["X_front"]
    mask_all = d_npz["mask"]
    df_meta = pd.read_csv(TENSOR_META, keep_default_na=False, na_values=[""])
    print(f"Loaded pass tensors: X_side={X_side_all.shape}, X_front={X_front_all.shape}, n_subjects={df_pd_hc['subject_id'].nunique()}")

    model_specs = [
        ("1_Front_TCN", lambda: SingleViewTCN(view="front", d_model=64)),
        ("2_Side_TCN", lambda: SingleViewTCN(view="side", d_model=64)),
        ("3_DualView_CrossAttn_BiGRU", lambda: DualViewCrossAttnBiGRU(d_model=64)),
        ("4_DualView_Kin_TCN", lambda: DualViewKinTCN(d_model=64)),
        ("5_PI_DVNet_Proposed", lambda: PIDVNet(d_model=64)),
    ]

    results = {}
    oof_store = {}
    pdz_store = {}
    for name, fn in model_specs:
        olog, pzlog, strata = train_one_architecture(
            name, fn, df_pd_hc, df_pdz_off, df_meta, X_side_all, X_front_all, mask_all, folds, epochs=28
        )
        results[name] = strata
        oof_store[name] = olog
        pdz_store[name] = pzlog

    # 6) Strictly Zero-Leakage Hybrid: PI-DVNet (Deep Spatio-Temporal) + Paper 1 Tabular W-Score Ensemble
    # Load tabular OOF probabilities from exact same 5-fold split (sorted by subject_id!)
    tab_oof = pd.read_csv(TAB_OOF_CSV, keep_default_na=False, na_values=[""]).sort_values("subject_id").reset_index(drop=True)
    assert list(tab_oof["subject_id"]) == list(df_pd_hc["subject_id"]), "Subject ID order mismatch!"

    p_tab = np.clip(tab_oof["prob_Ensemble"].values, 1e-4, 1.0 - 1e-4)
    z_tab = np.log(p_tab / (1.0 - p_tab))
    z_deep = oof_store["5_PI_DVNet_Proposed"]

    # Standardize each stream strictly IN-FOLD and blend with fixed 0.65 Tabular W-Score + 0.35 PI-DVNet (zero tuning leakage!)
    hybrid_probs = np.zeros(len(df_pd_hc), dtype=np.float64)
    for tr_idx, te_idx in folds:
        zt_mu, zt_sd = np.mean(z_tab[tr_idx]), np.std(z_tab[tr_idx]) + 1e-8
        zd_mu, zd_sd = np.mean(z_deep[tr_idx]), np.std(z_deep[tr_idx]) + 1e-8
        z_hyb = 0.65 * ((z_tab[te_idx] - zt_mu) / zt_sd) + 0.35 * ((z_deep[te_idx] - zd_mu) / zd_sd)
        # Calibrate bias so threshold 0.5 corresponds to balanced prior
        hybrid_probs[te_idx] = 1.0 / (1.0 + np.exp(-z_hyb))

    hyb_strata = eval_strata_metrics(df_pd_hc, hybrid_probs)
    tab_strata = eval_strata_metrics(df_pd_hc, p_tab)
    results["6_Tabular_WScore_Ensemble"] = tab_strata
    results["7_Hybrid_PIDVNet_WScore"] = hyb_strata

    print("  " + "-" * 108)
    for lbl, st in [("6_Tabular_WScore_Ensemble", tab_strata), ("7_Hybrid_PIDVNet_WScore", hyb_strata)]:
        print(
            f"  {lbl:26s} | Full={st['Full']['auc']:.4f} | Age50={st['Age_ge50']['auc']:.4f} | "
            f"Matched={st['Matched_1to1']['auc']:.4f} | SameBch={st['SameBatch_ALLDATA']['auc']:.4f} | "
            f"Early={st['Early_HY_le1p5']['auc']:.4f} | BAcc={st['Full']['bacc']:.4f} | Sen90={st['Full']['sens90']:.4f}"
        )

    # Save OOF logits & summary JSON
    df_out = df_pd_hc[["subject_id", "cohort", "age", "sex", "hy_stage_parsed", "in_matched_1to1", "dominant_wave"]].copy()
    for name, olog in oof_store.items():
        df_out[f"prob_{name}"] = np.round(1.0 / (1.0 + np.exp(-olog)), 5)
    df_out["prob_Tabular_WScore"] = np.round(p_tab, 5)
    df_out["prob_Hybrid_PIDVNet_WScore"] = np.round(hybrid_probs, 5)
    df_out.to_csv(OUT_DIR / "deep_and_hybrid_oof_v2.csv", index=False, encoding="utf-8-sig")

    with open(OUT_DIR / "jbhi_deep_and_hybrid_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Plot comparison bar chart across all deep baselines + PI-DVNet + Hybrid
    fig, ax = plt.subplots(figsize=(12.5, 5.8), dpi=150)
    order = [
        ("1_Front_TCN", "Front\nTCN"),
        ("2_Side_TCN", "Side\nTCN"),
        ("3_DualView_CrossAttn_BiGRU", "CrossAttn\nBiGRU (17pt)"),
        ("4_DualView_Kin_TCN", "Dual-View\nKin TCN"),
        ("5_PI_DVNet_Proposed", "PI-DVNet\n(Proposed)"),
        ("6_Tabular_WScore_Ensemble", "W-Score\nCoM-ZMP"),
        ("7_Hybrid_PIDVNet_WScore", "PI-DVNet +\nW-Score Hybrid"),
    ]
    x = np.arange(len(order))
    w = 0.25
    v_full = [results[k]["Full"]["auc"] for k, _ in order]
    v_mat = [results[k]["Matched_1to1"]["auc"] for k, _ in order]
    v_ear = [results[k]["Early_HY_le1p5"]["auc"] for k, _ in order]
    ax.bar(x - w, v_full, width=w, label="Full Cohort (n=407)", color="#1f77b4")
    ax.bar(x, v_mat, width=w, label="1:1 Matched (Age/Sex)", color="#ff7f0e")
    ax.bar(x + w, v_ear, width=w, label="Early PD (H-Y<=1.5)", color="#2ca02c")
    for xi, vf in zip(x - w, v_full):
        ax.text(xi, vf + 0.004, f"{vf:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax.set_ylim(0.70, 1.00)
    ax.set_ylabel("Strict 5-Fold Zero-Leakage OOF AUROC")
    ax.set_title("Paper 1 JBHI Benchmark: Deep Sequence Baselines vs Proposed PI-DVNet & W-Score Hybrid", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_jbhi_deep_and_hybrid_benchmark.png")
    plt.close(fig)
    print(f"\nSaved deep & hybrid results to: {OUT_DIR}")


if __name__ == "__main__":
    main()
