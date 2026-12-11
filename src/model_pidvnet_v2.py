"""
model_pidvnet_v2.py — Lightweight dynamics-invariant dual-view physics-informed network (PI-DVNet-v2).

Architecture (~315.4 K parameters, 1.26 MB FP32):
  - Stream 1: Side-view zero-mean joint oscillations + velocities (76 channels)
  - Stream 2: Front-view mirror-invariant zero-mean joint oscillations + velocities (60 channels)
  - Stream 3: Coupled 12-channel 2D CoM-ZMP & Hof XCoM-MoS physics stream
  - Encoders: Three 3-block dilated Multi-Scale ResTCNs (d = 1, 2, 4; d_model = 64)
  - Cross-view fusion: Bidirectional 4-head Cross-View Multi-Head Attention + LayerNorm
  - Physics conditioning: Physics-Gated FiLM modulation h_mod = [h_s'; h_f'] * (0.5 + sigmoid(W_g h_p + b_g))
  - Readout: Masked temporal attention + masked mean pooling -> MLP classifier head
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Front joint index swap map for anatomically exact horizontal mirroring across 15 front joints:
# [0:nose, 1:L_sh, 2:R_sh, 3:L_elb, 4:R_elb, 5:L_wri, 6:R_wri, 7:L_hip, 8:R_hip,
#  9:L_knee, 10:R_knee, 11:L_ank, 12:R_ank, 13:L_toe, 14:R_toe]
FRONT_LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]


def build_dynamics_invariant_tensors(
    X_side: np.ndarray,
    X_front: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert padded raw pass tensors into static-position-invariant dynamic streams:
      - Side dynamics (76 ch):  38 masked zero-mean joint oscillations + 38 frame-to-frame velocities
      - Front dynamics (60 ch): 30 masked zero-mean joint oscillations + 30 frame-to-frame velocities
      - Physics stream (12 ch): 8 sagittal + 4 coronal coupled CoM-ZMP/Hof-MoS channels
    """
    m = mask.astype(np.float32)  # (N, T)
    msum = np.maximum(m.sum(axis=1, keepdims=True), 1.0)

    s_raw = X_side[:, :, :38].astype(np.float32)
    s_mu = (s_raw * m[:, :, None]).sum(axis=1, keepdims=True) / msum[:, :, None]
    s_osc = (s_raw - s_mu) * m[:, :, None]
    s_vel = np.zeros_like(s_osc)
    s_vel[:, 1:, :] = (s_raw[:, 1:, :] - s_raw[:, :-1, :]) * (m[:, 1:, None] * m[:, :-1, None])
    s_dyn = np.concatenate([s_osc, s_vel], axis=-1)

    f_raw = X_front[:, :, :30].astype(np.float32)
    f_mu = (f_raw * m[:, :, None]).sum(axis=1, keepdims=True) / msum[:, :, None]
    f_osc = (f_raw - f_mu) * m[:, :, None]
    f_vel = np.zeros_like(f_osc)
    f_vel[:, 1:, :] = (f_raw[:, 1:, :] - f_raw[:, :-1, :]) * (m[:, 1:, None] * m[:, :-1, None])
    f_dyn = np.concatenate([f_osc, f_vel], axis=-1)

    ps = X_side[:, :, 38:46].astype(np.float32)
    pf = X_front[:, :, 30:34].astype(np.float32).copy()
    for ch in (0, 2):  # mean-center signed coronal sway and coronal ZMP excursion
        ch_mu = (pf[:, :, ch] * m).sum(axis=1, keepdims=True) / msum
        pf[:, :, ch] = (pf[:, :, ch] - ch_mu) * m
    phys = np.concatenate([ps, pf], axis=-1) * m[:, :, None]

    return (
        np.clip(s_dyn, -12.0, 12.0).astype(np.float32),
        np.clip(f_dyn, -12.0, 12.0).astype(np.float32),
        np.clip(phys, -12.0, 12.0).astype(np.float32),
    )


class InvariantPassDataset(Dataset):
    """Dataset wrapper with anatomically exact front-view horizontal-mirror augmentation."""

    def __init__(
        self,
        s_dyn: np.ndarray,
        f_dyn: np.ndarray,
        phys: np.ndarray,
        mask: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
    ):
        self.s_dyn = s_dyn
        self.f_dyn = f_dyn
        self.phys = phys
        self.mask = mask.astype(np.float32)
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        sd = self.s_dyn[i].copy()
        fd = self.f_dyn[i].copy()
        ph = self.phys[i].copy()
        m = self.mask[i].copy()

        if self.augment:
            if np.random.rand() < 0.5:
                fd[:, 0:15] = -fd[:, FRONT_LR_SWAP]
                fd[:, 15:30] = fd[:, [15 + j for j in FRONT_LR_SWAP]]
                fd[:, 30:45] = -fd[:, [30 + j for j in FRONT_LR_SWAP]]
                fd[:, 45:60] = fd[:, [45 + j for j in FRONT_LR_SWAP]]
                ph[:, 8:11] = -ph[:, 8:11]
            if np.random.rand() < 0.7:
                sd += np.random.normal(0.0, 0.04, size=sd.shape).astype(np.float32) * m[:, None]
                fd += np.random.normal(0.0, 0.04, size=fd.shape).astype(np.float32) * m[:, None]
                ph += np.random.normal(0.0, 0.04, size=ph.shape).astype(np.float32) * m[:, None]
            if np.random.rand() < 0.35:
                sc = float(np.random.uniform(0.95, 1.05))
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        h = self.drop(self.bn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class MultiScaleTCN(nn.Module):
    def __init__(self, c_in: int, d_model: int = 64, dropout: float = 0.28):
        super().__init__()
        self.b1 = ResTCNBlock(c_in, d_model, dilation=1, dropout=dropout)
        self.b2 = ResTCNBlock(d_model, d_model, dilation=2, dropout=dropout)
        self.b3 = ResTCNBlock(d_model, d_model, dilation=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b3(self.b2(self.b1(x.transpose(1, 2)))).transpose(1, 2)


class MaskedAttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor, return_weights: bool = False):
        w = self.att(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
        alpha = F.softmax(w, dim=-1)
        att_out = torch.sum(h * alpha.unsqueeze(-1), dim=1)
        m_sum = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        mean_out = torch.sum(h * mask.unsqueeze(-1), dim=1) / m_sum
        pooled = torch.cat([att_out, mean_out], dim=-1)
        if return_weights:
            return pooled, alpha
        return pooled


class PIDVNetV2Invariant(nn.Module):
    """Dynamics-invariant dual-view physics-informed temporal network (PI-DVNet-v2)."""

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

    def forward(
        self,
        sd: torch.Tensor,
        fd: torch.Tensor,
        ph: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ):
        hs = self.enc_s(sd)
        hf = self.enc_f(fd)
        hp = self.enc_p(ph)

        key_pad = mask < 0.5
        hs_a, _ = self.xattn_sf(hs, hf, hf, key_padding_mask=key_pad)
        hf_a, _ = self.xattn_fs(hf, hs, hs, key_padding_mask=key_pad)
        hs = self.norm_s(hs + hs_a)
        hf = self.norm_f(hf + hf_a)

        hsf = torch.cat([hs, hf], dim=-1)
        hsf_mod = hsf * (0.5 + self.phys_gate(hp))
        if return_attention:
            pooled_sf, alpha = self.pool_sf(hsf_mod, mask, return_weights=True)
            z = torch.cat([pooled_sf, self.pool_p(hp, mask)], dim=-1)
            return self.head(z).squeeze(-1), alpha
        z = torch.cat([self.pool_sf(hsf_mod, mask), self.pool_p(hp, mask)], dim=-1)
        return self.head(z).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def compute_input_gradient_shares(
    model: PIDVNetV2Invariant,
    sd: torch.Tensor,
    fd: torch.Tensor,
    ph: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    """Compute normalized three-stream Input x Gradient attribution shares."""
    model.eval()
    sd_g = sd.detach().clone().requires_grad_(True)
    fd_g = fd.detach().clone().requires_grad_(True)
    ph_g = ph.detach().clone().requires_grad_(True)
    logits = model(sd_g, fd_g, ph_g, mask)
    logits.sum().backward()
    s_attr = float((sd_g.grad * sd_g).abs().sum().item())
    f_attr = float((fd_g.grad * fd_g).abs().sum().item())
    p_attr = float((ph_g.grad * ph_g).abs().sum().item())
    tot = max(s_attr + f_attr + p_attr, 1e-12)
    return {
        "side_share": s_attr / tot,
        "front_share": f_attr / tot,
        "physics_share": p_attr / tot,
    }
