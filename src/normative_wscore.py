"""
normative_wscore.py — Strictly in-fold healthy-control normative W-Score modeling
and strictly nested 2-parameter Platt-calibrated hybrid fusion utilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class NestedHybridParams:
    mu_tab: float
    sd_tab: float
    mu_deep: float
    sd_deep: float
    w_tab: float
    platt_a: float
    platt_b: float
    thr_90spec: float


class HCNormativeWScoreTransformer:
    """
    Fits L2-regularized Ridge regression (alpha = 10.0) solely on fold-training healthy controls (HC)
    to regress out age, sex, and height, returning clipped W-Scores in [-6, 6].
    """

    def __init__(self, alpha: float = 10.0, clip_val: float = 6.0):
        self.alpha = alpha
        self.clip_val = clip_val
        self.medians_: np.ndarray | None = None
        self.cov_medians_: np.ndarray | None = None
        self.cov_scaler_: StandardScaler | None = None
        self.models_: list[Ridge] = []
        self.res_stds_: np.ndarray | None = None

    def fit(self, X: np.ndarray, cov: np.ndarray, y: np.ndarray) -> "HCNormativeWScoreTransformer":
        X = np.asarray(X, dtype=np.float64)
        cov = np.asarray(cov, dtype=np.float64)
        hc_mask = np.asarray(y) == 0

        self.medians_ = np.nanmedian(X, axis=0)
        self.cov_medians_ = np.nanmedian(cov, axis=0)
        X_imp = np.where(np.isnan(X), self.medians_[None, :], X)
        cov_imp = np.where(np.isnan(cov), self.cov_medians_[None, :], cov)
        self.cov_scaler_ = StandardScaler()
        cov_scaled = self.cov_scaler_.fit_transform(cov_imp)

        X_hc = X_imp[hc_mask]
        cov_hc = cov_scaled[hc_mask]
        self.models_ = []
        stds = []
        for j in range(X.shape[1]):
            reg = Ridge(alpha=self.alpha)
            reg.fit(cov_hc, X_hc[:, j])
            res = X_hc[:, j] - reg.predict(cov_hc)
            sd = float(np.std(res, ddof=1)) if len(res) > 1 else 1.0
            stds.append(sd if sd > 1e-6 else 1.0)
            self.models_.append(reg)
        self.res_stds_ = np.asarray(stds, dtype=np.float64)
        return self

    def transform(self, X: np.ndarray, cov: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None and self.cov_medians_ is not None and self.cov_scaler_ is not None and self.res_stds_ is not None
        X = np.asarray(X, dtype=np.float64)
        cov = np.asarray(cov, dtype=np.float64)
        X_imp = np.where(np.isnan(X), self.medians_[None, :], X)
        cov_imp = np.where(np.isnan(cov), self.cov_medians_[None, :], cov)
        cov_scaled = self.cov_scaler_.transform(cov_imp)

        W = np.zeros_like(X_imp, dtype=np.float64)
        for j, reg in enumerate(self.models_):
            pred = reg.predict(cov_scaled)
            W[:, j] = np.clip((X_imp[:, j] - pred) / self.res_stds_[j], -self.clip_val, self.clip_val)
        return W


def fit_nested_hybrid_platt(
    z_tab_inner_oof: np.ndarray,
    z_deep_inner_oof: np.ndarray,
    y_train: np.ndarray,
    w_tab: float = 0.60,
) -> NestedHybridParams:
    """Fit standardization, 2-parameter Platt scaling, and 90%-specificity threshold strictly on inner-OOF logits."""
    mu_t, sd_t = float(np.mean(z_tab_inner_oof)), max(float(np.std(z_tab_inner_oof)), 1e-6)
    mu_d, sd_d = float(np.mean(z_deep_inner_oof)), max(float(np.std(z_deep_inner_oof)), 1e-6)

    zt = (z_tab_inner_oof - mu_t) / sd_t
    zd = (z_deep_inner_oof - mu_d) / sd_d
    z_hyb = w_tab * zt + (1.0 - w_tab) * zd

    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(z_hyb.reshape(-1, 1), y_train.astype(int))
    a = float(platt.coef_[0, 0])
    b = float(platt.intercept_[0])
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a * z_hyb + b, -30.0, 30.0)))
    thr_90 = float(np.quantile(p_cal[y_train == 0], 0.90))
    return NestedHybridParams(mu_t, sd_t, mu_d, sd_d, w_tab, a, b, thr_90)


def apply_nested_hybrid_platt(
    z_tab: np.ndarray,
    z_deep: np.ndarray,
    params: NestedHybridParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply frozen inner-fold parameters to held-out outer folds -> (z_hyb, p_cont, p_platt)."""
    zt = (z_tab - params.mu_tab) / params.sd_tab
    zd = (z_deep - params.mu_deep) / params.sd_deep
    z_hyb = params.w_tab * zt + (1.0 - params.w_tab) * zd
    p_cont = 1.0 / (1.0 + np.exp(-np.clip(z_hyb, -30.0, 30.0)))
    p_platt = 1.0 / (1.0 + np.exp(-np.clip(params.platt_a * z_hyb + params.platt_b, -30.0, 30.0)))
    return z_hyb, p_cont, p_platt
