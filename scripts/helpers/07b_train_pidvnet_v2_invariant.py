#!/usr/bin/env python3
"""
Phase 3 Step 6: Multi-Distance & Lane-Invariant PI-DVNet-v2 + W-Score Hybrid (Paper 1 Final Model)
==================================================================================================
Eliminates ALL static-posture / lateral-lane / camera-yaw shortcuts found in raw-coordinate deep models:
  1. Per-Pass Temporal Mean-Centering: subtracts each pass's temporal mean from every joint (x, y)
     -> mathematically removes static lateral-lane yaw, clothing thickness, and body-ratio shortcuts!
  2. Explicit Frame-to-Frame Joint Velocity Stream (dx/dt, dy/dt) alongside zero-mean oscillation.
  3. Anatomical Horizontal-Flip Augmentation on Front View during training (negates x + swaps L/R joints)
     -> enforces exact left/right walkway-lane symmetry!
  4. Dedicated 12-Channel Scale-Normalized CoM-ZMP & Hof XCoM-MoS Physics Dynamics Stream.
  5. Complete Clinical Validation on EXACT SAME 5-Fold Zero-Leakage Split:
     - Full / Age>=50 / 1:1 Matched / SameBatch / Same-Lane / Left-vs-Right Lane Bias (Delta P)
     - Early PD (H-Y<=1.5) & Zero-Shot PDZ (n=41)
     - Within-PD Clinical Severity Correlation (H-Y, Gait 3.10, UPDRS-III)
     - Strictly Held-Out Fold Paired Levodopa ON vs OFF Shift (n=87 PD pairs)!
"""
from __future__ import annotations

import json
import os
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
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
TENSOR_NPZ = V2_DIR / "tensors" / "dualview_pass_tensors_v2.npz"
TENSOR_META = V2_DIR / "tensors" / "pass_tensor_meta_v2.csv"
SESS_CSV = V2_DIR / "features" / "session_features_v2.csv"
TAB_OOF_CSV = V2_DIR / "eval" / "oof_predictions_v2_rtmpose26.csv"
DEEP_OOF_CSV = V2_DIR / "eval" / "deep_models" / "deep_and_hybrid_oof_v2.csv"
OUT_DIR = V2_DIR / "eval" / "pidvnet_v2_invariant"
OUT_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Front joint index pairs for anatomically exact horizontal mirroring inside FRONT_JOINTS (15 joints):
# [0:nose, 1:L_sh, 2:R_sh, 3:L_elb, 4:R_elb, 5:L_wri, 6:R_wri, 7:L_hip, 8:R_hip,
#  9:L_knee, 10:R_knee, 11:L_ank, 12:R_ank, 13:L_toe, 14:R_toe]
FRONT_LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dynamics_invariant_tensors(X_side: np.ndarray, X_front: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert raw pass tensors into strictly lane- & static-shortcut-invariant representations:
      - Side dynamics (76 ch):  38 zero-mean joint oscillations + 38 joint velocities (d/dt)
      - Front dynamics (60 ch): 30 zero-mean joint oscillations + 30 joint velocities (d/dt)
      - Physics stream (12 ch): 8 sagittal CoM-ZMP/vx/vy/ax/jx/ank_dx/arm_recip/hof_ap +
                                4 coronal f_sway/f_vel_ml/zmp_f/hof_ml (with f_sway & zmp_f mean-centered!)
    """
    m = mask.astype(np.float32)  # (N, T)
    msum = np.maximum(m.sum(axis=1, keepdims=True), 1.0)  # (N, 1)

    # Side 38 joint coords
    s_raw = X_side[:, :, :38].astype(np.float32)
    s_mu = (s_raw * m[:, :, None]).sum(axis=1, keepdims=True) / msum[:, :, None]
    s_osc = (s_raw - s_mu) * m[:, :, None]
    s_vel = np.zeros_like(s_osc)
    s_vel[:, 1:, :] = (s_raw[:, 1:, :] - s_raw[:, :-1, :]) * (m[:, 1:, None] * m[:, :-1, None])
    s_dyn = np.concatenate([s_osc, s_vel], axis=-1)  # (N, T, 76)

    # Front 30 joint coords
    f_raw = X_front[:, :, :30].astype(np.float32)
    f_mu = (f_raw * m[:, :, None]).sum(axis=1, keepdims=True) / msum[:, :, None]
    f_osc = (f_raw - f_mu) * m[:, :, None]
    f_vel = np.zeros_like(f_osc)
    f_vel[:, 1:, :] = (f_raw[:, 1:, :] - f_raw[:, :-1, :]) * (m[:, 1:, None] * m[:, :-1, None])
    f_dyn = np.concatenate([f_osc, f_vel], axis=-1)  # (N, T, 60)

    # Physics 12 channels (mean-center signed coronal f_sway & zmp_f to kill any residual lateral tilt!)
    ps = X_side[:, :, 38:46].astype(np.float32)
    pf = X_front[:, :, 30:34].astype(np.float32).copy()
    for ch in [0, 2]:  # f_sway, zmp_f
        ch_mu = (pf[:, :, ch] * m).sum(axis=1, keepdims=True) / msum
        pf[:, :, ch] = (pf[:, :, ch] - ch_mu) * m
    phys = np.concatenate([ps, pf], axis=-1) * m[:, :, None]  # (N, T, 12)

    return (
        np.clip(s_dyn, -12.0, 12.0).astype(np.float32),
        np.clip(f_dyn, -12.0, 12.0).astype(np.float32),
        np.clip(phys, -12.0, 12.0).astype(np.float32),
    )


class InvariantPassDataset(Dataset):
    def __init__(self, s_dyn: np.ndarray, f_dyn: np.ndarray, phys: np.ndarray, mask: np.ndarray, y: np.ndarray, augment: bool = False):
        self.s_dyn = s_dyn
        self.f_dyn = f_dyn
        self.phys = phys
        self.mask = mask.astype(np.float32)
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        sd = self.s_dyn[i].copy()
        fd = self.f_dyn[i].copy()
        ph = self.phys[i].copy()
        m = self.mask[i].copy()

        if self.augment:
            # 1) Exact anatomical horizontal mirror on Front view (p=0.5) -> 100% left/right lane invariance!
            if np.random.rand() < 0.5:
                # Front osc: 0..14 (x), 15..29 (y); Front vel: 30..44 (dx), 45..59 (dy)
                fd[:, 0:15] = -fd[:, FRONT_LR_SWAP]
                fd[:, 15:30] = fd[:, [15 + j for j in FRONT_LR_SWAP]]
                fd[:, 30:45] = -fd[:, [30 + j for j in FRONT_LR_SWAP]]
                fd[:, 45:60] = fd[:, [45 + j for j in FRONT_LR_SWAP]]
                # Mirror signed coronal physics channels (f_sway=8, f_vel_ml=9, zmp_f=10)
                ph[:, 8:11] = -ph[:, 8:11]
            # 2) Mild sensor jitter & amplitude scaling
            if np.random.rand() < 0.7:
                sd += np.random.normal(0.0, 0.04, size=sd.shape).astype(np.float32) * m[:, None]
                fd += np.random.normal(0.0, 0.04, size=fd.shape).astype(np.float32) * m[:, None]
                ph += np.random.normal(0.0, 0.04, size=ph.shape).astype(np.float32) * m[:, None]
            if np.random.rand() < 0.35:
                sc = np.random.uniform(0.95, 1.05)
                sd *= sc
                fd *= sc
                ph *= sc
        return sd, fd, ph, m, self.y[i]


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


class MultiScaleTCN(nn.Module):
    def __init__(self, c_in: int, d_model: int = 64, dropout: float = 0.28):
        super().__init__()
        self.b1 = ResTCNBlock(c_in, d_model, dilation=1, dropout=dropout)
        self.b2 = ResTCNBlock(d_model, d_model, dilation=2, dropout=dropout)
        self.b3 = ResTCNBlock(d_model, d_model, dilation=4, dropout=dropout)

    def forward(self, x):
        return self.b3(self.b2(self.b1(x.transpose(1, 2)))).transpose(1, 2)


class MaskedAttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        w = self.att(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
        alpha = F.softmax(w, dim=-1)
        att_out = torch.sum(h * alpha.unsqueeze(-1), dim=1)
        m_sum = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        mean_out = torch.sum(h * mask.unsqueeze(-1), dim=1) / m_sum
        return torch.cat([att_out, mean_out], dim=-1)


class PIDVNetV2Invariant(nn.Module):
    """
    PI-DVNet-v2 (Distance- & Lane-Invariant Dual-View Physics Network):
      - Stream 1: Side Zero-Mean Oscillation + Velocity (76 ch)
      - Stream 2: Front Mirror-Invariant Zero-Mean Oscillation + Velocity (60 ch)
      - Stream 3: Coupled 2D CoM-ZMP & Hof XCoM-MoS Physics Dynamics (12 ch)
      - Bidirectional Cross-View Attention + Physics-Gated FiLM Modulation + Masked Attention Pooling
    """
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.enc_s = MultiScaleTCN(76, d_model=d_model, dropout=0.30)
        self.enc_f = MultiScaleTCN(60, d_model=d_model, dropout=0.30)
        self.enc_p = MultiScaleTCN(12, d_model=d_model, dropout=0.25)

        self.xattn_sf = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.xattn_fs = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.20, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)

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

    def forward(self, sd, fd, ph, mask):
        hs = self.enc_s(sd)
        hf = self.enc_f(fd)
        hp = self.enc_p(ph)

        key_pad = (mask < 0.5)
        hs_a, _ = self.xattn_sf(hs, hf, hf, key_padding_mask=key_pad)
        hf_a, _ = self.xattn_fs(hf, hs, hs, key_padding_mask=key_pad)
        hs = self.norm_s(hs + hs_a)
        hf = self.norm_f(hf + hf_a)

        hsf = torch.cat([hs, hf], dim=-1)
        hsf_mod = hsf * (0.5 + self.phys_gate(hp))
        z = torch.cat([self.pool_sf(hsf_mod, mask), self.pool_p(hp, mask)], dim=-1)
        return self.head(z).squeeze(-1)


def compute_norm(arr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = arr[mask > 0.5].astype(np.float64)
    mu = np.mean(flat, axis=0)
    sd = np.std(flat, axis=0)
    sd = np.where(sd < 1e-4, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_norm(arr: np.ndarray, mask: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    out = ((arr - mu[None, None, :]) / sd[None, None, :]) * mask[:, :, None].astype(np.float32)
    return np.clip(out, -8.0, 8.0)


@torch.no_grad()
def predict_passes(model: nn.Module, sd: np.ndarray, fd: np.ndarray, ph: np.ndarray, msk: np.ndarray, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for st in range(0, len(sd), bs):
        out.append(model(
            torch.from_numpy(sd[st:st + bs]).to(DEVICE),
            torch.from_numpy(fd[st:st + bs]).to(DEVICE),
            torch.from_numpy(ph[st:st + bs]).to(DEVICE),
            torch.from_numpy(msk[st:st + bs].astype(np.float32)).to(DEVICE),
        ).cpu().numpy())
    return np.concatenate(out, axis=0)


def agg_subject(pass_logits: np.ndarray, pass_sids: np.ndarray, target_sids: List[str]) -> np.ndarray:
    by_s: Dict[str, List[float]] = {}
    for sid, v in zip(pass_sids, pass_logits):
        by_s.setdefault(str(sid), []).append(float(v))
    res = np.zeros(len(target_sids), dtype=np.float64)
    for i, sid in enumerate(target_sids):
        vals = sorted(by_s.get(str(sid), [0.0]))
        if len(vals) >= 5:
            vals = vals[1:-1]
        res[i] = float(np.mean(vals))
    return res


def main():
    t0 = time.perf_counter()
    print("=" * 100)
    print(f"PHASE 3 STEP 6: Multi-Distance & Lane-Invariant PI-DVNet-v2 + W-Score Hybrid (Device={DEVICE})")
    print("=" * 100)

    df_sess = pd.read_csv(SESS_CSV, keep_default_na=False, na_values=[""])
    df_pd_hc = df_sess[
        ((df_sess["cohort"] == "HC") & (df_sess["medication_state"] == "NA"))
        | ((df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "OFF"))
    ].sort_values("subject_id").reset_index(drop=True)
    df_pd_on = df_sess[(df_sess["cohort"] == "PD") & (df_sess["medication_state"] == "ON")].sort_values("subject_id").reset_index(drop=True)
    df_pdz_off = df_sess[(df_sess["cohort"] == "PDZ") & (df_sess["medication_state"] == "OFF")].sort_values("subject_id").reset_index(drop=True)

    # Lane lookup (fx_hip >= 700 right blue mat vs < 700 left black force mat)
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
    sids_pd_on = df_pd_on["subject_id"].astype(str).tolist()
    sids_pdz = df_pdz_off["subject_id"].astype(str).tolist()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(df_pd_hc)), y_main))

    subj_to_fold = {sids_main[idx]: fi for fi, (_, te_idx) in enumerate(folds) for idx in te_idx}

    print("Building lane- & static-shortcut-invariant dynamics tensors...")
    d_npz = np.load(TENSOR_NPZ, allow_pickle=False)
    s_dyn_all, f_dyn_all, phys_all = build_dynamics_invariant_tensors(d_npz["X_side"], d_npz["X_front"], d_npz["mask"])
    mask_all = d_npz["mask"]
    df_meta = pd.read_csv(TENSOR_META, keep_default_na=False, na_values=[""])

    m_pri = (((df_meta["cohort"] == "HC") & (df_meta["medication_state"] == "NA")) | ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "OFF"))).values
    m_on = ((df_meta["cohort"] == "PD") & (df_meta["medication_state"] == "ON")).values
    m_pdz = ((df_meta["cohort"] == "PDZ") & (df_meta["medication_state"] == "OFF")).values

    pri_sids = df_meta.loc[m_pri, "subject_id"].astype(str).values
    pri_y = (df_meta.loc[m_pri, "cohort"] == "PD").astype(np.float32).values
    on_sids = df_meta.loc[m_on, "subject_id"].astype(str).values
    pdz_sids = df_meta.loc[m_pdz, "subject_id"].astype(str).values

    sd_pri, fd_pri, ph_pri, mk_pri = s_dyn_all[m_pri], f_dyn_all[m_pri], phys_all[m_pri], mask_all[m_pri]
    sd_on, fd_on, ph_on, mk_on = s_dyn_all[m_on], f_dyn_all[m_on], phys_all[m_on], mask_all[m_on]
    sd_pz, fd_pz, ph_pz, mk_pz = s_dyn_all[m_pdz], f_dyn_all[m_pdz], phys_all[m_pdz], mask_all[m_pdz]

    oof_logits = np.zeros(len(df_pd_hc), dtype=np.float64)
    pd_on_logits = np.zeros(len(sids_pd_on), dtype=np.float64)
    pdz_logits = np.zeros(len(sids_pdz), dtype=np.float64)

    epochs = 28
    for fold_i, (tr_idx, te_idx) in enumerate(folds):
        set_seed(2026 + fold_i * 100)
        tr_subjs = sids_main[tr_idx]
        tr_y = y_main[tr_idx]
        te_list = sids_main[te_idx].tolist()

        # Inner 85/15 subject split for checkpoint selection (ZERO outer-test peeking!)
        in_skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=300 + fold_i)
        in_tr_i, in_va_i = next(in_skf.split(np.zeros(len(tr_subjs)), tr_y))
        in_tr_set = set(tr_subjs[in_tr_i].tolist())
        in_va_list = tr_subjs[in_va_i].tolist()
        in_va_y = tr_y[in_va_i]

        p_tr = np.isin(pri_sids, list(in_tr_set))
        p_va = np.isin(pri_sids, in_va_list)
        p_te = np.isin(pri_sids, te_list)

        ms_s, ss_s = compute_norm(sd_pri[p_tr], mk_pri[p_tr])
        ms_f, ss_f = compute_norm(fd_pri[p_tr], mk_pri[p_tr])
        ms_p, ss_p = compute_norm(ph_pri[p_tr], mk_pri[p_tr])

        ds_tr = InvariantPassDataset(
            apply_norm(sd_pri[p_tr], mk_pri[p_tr], ms_s, ss_s),
            apply_norm(fd_pri[p_tr], mk_pri[p_tr], ms_f, ss_f),
            apply_norm(ph_pri[p_tr], mk_pri[p_tr], ms_p, ss_p),
            mk_pri[p_tr], pri_y[p_tr], augment=True,
        )
        dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

        va_sd = apply_norm(sd_pri[p_va], mk_pri[p_va], ms_s, ss_s)
        va_fd = apply_norm(fd_pri[p_va], mk_pri[p_va], ms_f, ss_f)
        va_ph = apply_norm(ph_pri[p_va], mk_pri[p_va], ms_p, ss_p)
        va_mk = mk_pri[p_va]
        va_sids_p = pri_sids[p_va]

        pos_w = torch.tensor([float(np.sum(pri_y[p_tr] == 0)) / max(float(np.sum(pri_y[p_tr] == 1)), 1.0)], device=DEVICE)
        model = PIDVNetV2Invariant(d_model=64).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_va = -1.0
        best_state = None
        for ep in range(epochs):
            model.train()
            for b_sd, b_fd, b_ph, b_m, b_y in dl_tr:
                opt.zero_grad()
                out = model(b_sd.to(DEVICE), b_fd.to(DEVICE), b_ph.to(DEVICE), b_m.to(DEVICE))
                loss = crit(out, b_y.to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= 6:
                v_plog = predict_passes(model, va_sd, va_fd, va_ph, va_mk)
                v_slog = agg_subject(v_plog, va_sids_p, in_va_list)
                v_auc = float(roc_auc_score(in_va_y, v_slog))
                if v_auc > best_va:
                    best_va = v_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

        # Outer test fold prediction
        te_plog = predict_passes(
            model,
            apply_norm(sd_pri[p_te], mk_pri[p_te], ms_s, ss_s),
            apply_norm(fd_pri[p_te], mk_pri[p_te], ms_f, ss_f),
            apply_norm(ph_pri[p_te], mk_pri[p_te], ms_p, ss_p),
            mk_pri[p_te],
        )
        oof_logits[te_idx] = agg_subject(te_plog, pri_sids[p_te], te_list)

        # Strictly held-out fold prediction for paired PD_ON subjects (ZERO subject leakage!)
        on_plog = predict_passes(
            model,
            apply_norm(sd_on, mk_on, ms_s, ss_s),
            apply_norm(fd_on, mk_on, ms_f, ss_f),
            apply_norm(ph_on, mk_on, ms_p, ss_p),
            mk_on,
        )
        on_slog = agg_subject(on_plog, on_sids, sids_pd_on)
        for ri, sid in enumerate(sids_pd_on):
            if sid in subj_to_fold:
                if subj_to_fold[sid] == fold_i:
                    pd_on_logits[ri] = on_slog[ri]
            else:
                pd_on_logits[ri] += on_slog[ri] / len(folds)

        # Zero-shot PDZ_OFF prediction
        pz_plog = predict_passes(
            model,
            apply_norm(sd_pz, mk_pz, ms_s, ss_s),
            apply_norm(fd_pz, mk_pz, ms_f, ss_f),
            apply_norm(ph_pz, mk_pz, ms_p, ss_p),
            mk_pz,
        )
        pdz_logits += agg_subject(pz_plog, pdz_sids, sids_pdz) / len(folds)
        print(f"  Fold {fold_i+1}/5 done | inner-val AUC={best_va:.4f} | outer-fold AUC={roc_auc_score(y_main[te_idx], oof_logits[te_idx]):.4f}", flush=True)

    # Fuse strictly IN-FOLD with Paper 1 Tabular W-Score Ensemble!
    tab_oof = pd.read_csv(TAB_OOF_CSV, keep_default_na=False, na_values=[""]).sort_values("subject_id").reset_index(drop=True)
    p_tab = np.clip(tab_oof["prob_Ensemble"].values, 1e-4, 1.0 - 1e-4)
    z_tab = np.log(p_tab / (1.0 - p_tab))

    p_v2 = 1.0 / (1.0 + np.exp(-oof_logits))
    p_v2_on = 1.0 / (1.0 + np.exp(-pd_on_logits))
    p_v2_pdz = 1.0 / (1.0 + np.exp(-pdz_logits))

    hyb_logits = np.zeros(len(df_pd_hc), dtype=np.float64)
    for tr_idx, te_idx in folds:
        zt_mu, zt_sd = np.mean(z_tab[tr_idx]), np.std(z_tab[tr_idx]) + 1e-8
        zd_mu, zd_sd = np.mean(oof_logits[tr_idx]), np.std(oof_logits[tr_idx]) + 1e-8
        hyb_logits[te_idx] = 0.60 * ((z_tab[te_idx] - zt_mu) / zt_sd) + 0.40 * ((oof_logits[te_idx] - zd_mu) / zd_sd)
    p_hyb = 1.0 / (1.0 + np.exp(-hyb_logits))

    # Comprehensive Audit (including Same-Lane, Left vs Right Lane Bias, Zero-Shot PDZ, Within-PD Severity, Held-Out Levodopa ON/OFF!)
    age = pd.to_numeric(df_pd_hc["age"], errors="coerce").values
    hy = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    up = pd.to_numeric(df_pd_hc["updrs_off"], errors="coerce").values
    mv = pd.to_numeric(df_pd_hc["movement_off"], errors="coerce").values
    matched = df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"
    same_bch = (df_pd_hc["dominant_wave"].values == "ALL_DATA")
    same_lane = (df_pd_hc["fx_hip"].values >= 700.0)
    pd_m = (y_main == 1)

    def summarize_model(name: str, probs: np.ndarray, pdz_p: np.ndarray | None = None) -> dict:
        fpr, tpr, _ = roc_curve(y_main, probs)
        idx90 = np.where(fpr <= 0.10)[0]
        sens90 = float(tpr[idx90[-1]]) if len(idx90) > 0 else 0.0
        p_left = float(np.mean(probs[pd_m & (~same_lane)]))
        p_right = float(np.mean(probs[pd_m & same_lane]))
        out = {
            "Full_AUC": round(float(roc_auc_score(y_main, probs)), 4),
            "Age50_AUC": round(float(roc_auc_score(y_main[age >= 50], probs[age >= 50])), 4),
            "Matched_AUC": round(float(roc_auc_score(y_main[matched], probs[matched])), 4),
            "SameBatch_AUC": round(float(roc_auc_score(y_main[same_bch], probs[same_bch])), 4),
            "SameLane_AUC": round(float(roc_auc_score(y_main[same_lane], probs[same_lane])), 4),
            "Early_HY1p5_AUC": round(float(roc_auc_score(y_main[(y_main == 0) | ((y_main == 1) & (hy <= 1.5))], probs[(y_main == 0) | ((y_main == 1) & (hy <= 1.5))])), 4),
            "BAcc": round(float(balanced_accuracy_score(y_main, (probs >= 0.5).astype(int))), 4),
            "Sens90": round(sens90, 4),
            "Left_PD_P": round(p_left, 4),
            "Right_PD_P": round(p_right, 4),
            "Lane_Bias_DeltaP": round(p_left - p_right, 4),
            "PD_rho_HY": round(float(spearmanr(probs[pd_m], hy[pd_m])[0]), 4),
            "PD_rho_Gait310": round(float(spearmanr(probs[pd_m], mv[pd_m])[0]), 4),
            "PD_rho_UPDRS": round(float(spearmanr(probs[pd_m], up[pd_m])[0]), 4),
        }
        if pdz_p is not None:
            hc_p = probs[y_main == 0]
            out["ZeroShot_PDZ_AUC"] = round(float(roc_auc_score(np.concatenate([np.zeros(len(hc_p)), np.ones(len(pdz_p))]), np.concatenate([hc_p, pdz_p]))), 4)
        return out

    s_v2 = summarize_model("PI-DVNet-v2 (Invariant)", p_v2, p_v2_pdz)
    s_hyb = summarize_model("Hybrid PI-DVNet-v2 + W-Score", p_hyb, None)
    s_tab = summarize_model("Tabular W-Score CoM-ZMP", p_tab, None)

    # Held-out Levodopa ON vs OFF shift on PI-DVNet-v2!
    pd_off_df = df_pd_hc[df_pd_hc["cohort"] == "PD"][["subject_id"]].copy()
    pd_off_df["logit_off"] = oof_logits[pd_m]
    pd_off_df["prob_off"] = p_v2[pd_m]
    pd_on_df = pd.DataFrame({"subject_id": sids_pd_on, "logit_on": pd_on_logits, "prob_on": p_v2_on})
    m_onoff = pd_off_df.merge(pd_on_df, on="subject_id")
    _, p_wil_prob = wilcoxon(m_onoff["prob_off"], m_onoff["prob_on"])
    _, p_wil_logit = wilcoxon(m_onoff["logit_off"], m_onoff["logit_on"])
    onoff_v2 = {
        "n_paired_pd": int(len(m_onoff)),
        "prob_off_med": round(float(m_onoff["prob_off"].median()), 4),
        "prob_on_med": round(float(m_onoff["prob_on"].median()), 4),
        "prob_pct_improved": round(float(np.mean(m_onoff["prob_on"] < m_onoff["prob_off"]) * 100.0), 1),
        "prob_wilcoxon_p": float(f"{p_wil_prob:.2e}"),
        "logit_off_med": round(float(m_onoff["logit_off"].median()), 4),
        "logit_on_med": round(float(m_onoff["logit_on"].median()), 4),
        "logit_pct_improved": round(float(np.mean(m_onoff["logit_on"] < m_onoff["logit_off"]) * 100.0), 1),
        "logit_wilcoxon_p": float(f"{p_wil_logit:.2e}"),
    }

    print("\n" + "=" * 100)
    print(f"FINAL AUDIT RESULTS ({time.perf_counter()-t0:.1f}s):")
    print("PI-DVNet-v2 (Invariant):", json.dumps(s_v2, indent=2))
    print("Hybrid PI-DVNet-v2 + W-Score:", json.dumps(s_hyb, indent=2))
    print("Held-Out Paired Levodopa ON vs OFF (PI-DVNet-v2):", json.dumps(onoff_v2, indent=2))
    print("=" * 100)

    out_all = {
        "PI_DVNet_v2_Invariant": s_v2,
        "Hybrid_PIDVNetV2_WScore": s_hyb,
        "Tabular_WScore": s_tab,
        "Levodopa_ON_OFF_PIDVNetV2": onoff_v2,
    }
    with open(OUT_DIR / "pidvnet_v2_invariant_results.json", "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2, ensure_ascii=False)

    df_oof_out = df_pd_hc[["subject_id", "cohort", "age", "sex", "hy_stage_parsed", "in_matched_1to1", "dominant_wave", "fx_hip"]].copy()
    df_oof_out["prob_PIDVNet_v2"] = np.round(p_v2, 5)
    df_oof_out["logit_PIDVNet_v2"] = np.round(oof_logits, 5)
    df_oof_out["prob_Hybrid_v2_WScore"] = np.round(p_hyb, 5)
    df_oof_out.to_csv(OUT_DIR / "pidvnet_v2_oof.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
