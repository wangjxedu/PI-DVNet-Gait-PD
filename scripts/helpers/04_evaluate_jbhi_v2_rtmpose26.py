#!/usr/bin/env python3
"""
Phase 3 Step 2: JBHI Anti-Leakage Benchmark Suite on Full Halpe-26 Dual-View Features
=====================================================================================
Evaluates `data/derived/video_gait_v2_rtmpose26/features/session_features_v2.csv`:
  1. Batch-invariance audit (PD_OFF held_10fps vs true_30fps: Mann-Whitney + Cohen's d + batch AUROC)
  2. Strict 5-fold subject-grouped Stratified CV (`PD_OFF vs HC`) with IN-FOLD-ONLY:
     - Median imputation
     - HC Normative W-Score regression (`x ~ age + sex + height_cm` fit on train-fold HC ONLY)
     - StandardScaler
     - 6 clinical strata (Full / Age>=50 / 1:1 Matched / SameBatch ALL_DATA / Early H-Y<=1.5 / H-Y>=2)
     - 8-arm systematic ablation (Front / Side / Kinematics / CoM-ZMP / Foot-MoS / Core / Full)
  3. Head-to-head exact-subject & exact-fold comparison vs legacy YOLOv8n (10 Hz water-free baseline)
     with paired 2,000-iteration bootstrap delta-AUC 95% CI & p-value!
  4. Clinical severity regression (MDS-UPDRS-III movement score & Hoehn-Yahr)
  5. Within-subject Levodopa ON vs OFF paired responsiveness (PD & PDZ) + W-Score probability shift
  6. Zero-shot PDZ_OFF generalization + PD_OFF vs PDZ_OFF clinical phenotype differentiation
  7. Publication-ready 2x3 overview figure (`jbhi_v2_rtmpose26_overview.png`).
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
FEAT_CSV = V2_DIR / "features" / "session_features_v2.csv"
V8_10HZ_CSV = DATA_ROOT / "derived" / "video_gait_v1" / "proto_v8n_10hz" / "session_features_v8n_10hz.csv"
OUT_DIR = V2_DIR / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None

# Feature Domain Definitions (strictly zero demographics!)
DOMAIN_A_PACE = [
    "walk_speed_bh", "walk_speed_mps", "speed_cv",
    "cadence_spm", "step_time_cv",
    "step_len_bh", "step_len_m", "step_len_cv", "step_asym",
    "walk_speed_bh_pass_iqr", "step_len_bh_pass_iqr",
]
DOMAIN_B_POSTURE_ARM = [
    "arm_swing_amp_bh", "arm_swing_min_bh", "arm_swing_asym", "arm_swing_vel_bh",
    "arm_swing_amp_bh_pass_iqr",
    "trunk_flex_mean_deg", "trunk_flex_std_deg", "neck_flex_mean_deg",
    "knee_rom_deg", "knee_flex_mean_deg", "hip_rom_deg",
    "ankle_clearance_bh", "com_vert_amp_bh",
]
DOMAIN_C_SAG_ZMP = [
    "s_zmp_rms", "s_zmp_mean", "s_zmp_p95", "s_zmp_std", "s_zmp_rms_pass_iqr",
    "s_com_acc_rms", "s_com_acc_p95", "s_com_jerk_rms", "s_com_vel_std",
    "s_ank_vel_rms", "s_ank_acc_rms",
]
DOMAIN_D_CORONAL_2DZMP = [
    "f_step_width_mean", "f_step_width_cv", "f_step_width_p95",
    "f_com_sway_rms", "f_com_sway_amp",
    "f_zmp_rms", "f_zmp_p95", "f_zmp_std", "f_zmp_rms_pass_iqr",
    "f_trunk_tilt_std", "f_shoulder_obliq_std",
    "dual_zmp_2d_rms", "dual_zmp_2d_p95", "dual_zmp_ellip_area", "dual_zmp_sf_corr",
    "dual_zmp_2d_rms_pass_iqr",
]
DOMAIN_D_FRONT_ONLY = [
    "f_step_width_mean", "f_step_width_cv", "f_step_width_p95",
    "f_com_sway_rms", "f_com_sway_amp",
    "f_zmp_rms", "f_zmp_p95", "f_zmp_std", "f_zmp_rms_pass_iqr",
    "f_trunk_tilt_std", "f_shoulder_obliq_std",
]
DOMAIN_E_TURNING = [
    "turn_pause_dur_sec", "turn_com_jerk_rms",
]
DOMAIN_F_FOOT_MOS = [
    "toe_clearance_p95_bh", "toe_clearance_swing_p25_bh", "heel_clearance_p95_bh",
    "foot_pitch_rom_deg", "foot_pitch_strike_p95_deg", "foot_pitch_pushoff_p05_deg",
    "foot_len_bh", "foot_len_cv",
    "s_hof_mos_ap_mean", "s_hof_mos_ap_min",
    "f_hof_mos_ml_mean", "f_hof_mos_ml_min",
    "toe_clearance_p95_bh_pass_iqr", "foot_pitch_rom_deg_pass_iqr",
    "s_hof_mos_ap_mean_pass_iqr", "f_hof_mos_ml_mean_pass_iqr",
]

ZMP_ONLY_COLS = [
    "s_zmp_rms", "s_zmp_mean", "s_zmp_p95", "s_zmp_std", "s_zmp_rms_pass_iqr",
    "s_com_acc_rms", "s_com_acc_p95", "s_com_jerk_rms", "s_com_vel_std",
    "f_zmp_rms", "f_zmp_p95", "f_zmp_std", "f_zmp_rms_pass_iqr",
    "dual_zmp_2d_rms", "dual_zmp_2d_p95", "dual_zmp_ellip_area", "dual_zmp_sf_corr",
    "dual_zmp_2d_rms_pass_iqr",
]

# Single-source-of-truth ablation feature subsets (strictly controlled: 33d kinematics + 18d ZMP_ONLY_COLS = 51d core)
CORE_DUAL_ZMP_COLS = DOMAIN_A_PACE + DOMAIN_B_POSTURE_ARM + DOMAIN_C_SAG_ZMP + DOMAIN_D_CORONAL_2DZMP
KINEMATICS_NO_ZMP_COLS = [c for c in CORE_DUAL_ZMP_COLS if c not in ZMP_ONLY_COLS]
SIDE_ONLY_COLS = (
    DOMAIN_A_PACE + DOMAIN_B_POSTURE_ARM + DOMAIN_C_SAG_ZMP + DOMAIN_E_TURNING
    + [c for c in DOMAIN_F_FOOT_MOS if not c.startswith("f_")]
)
FULL_COLS = (
    DOMAIN_A_PACE + DOMAIN_B_POSTURE_ARM + DOMAIN_C_SAG_ZMP
    + DOMAIN_D_CORONAL_2DZMP + DOMAIN_E_TURNING + DOMAIN_F_FOOT_MOS
)


def prep_demographics(df: pd.DataFrame) -> np.ndarray:
    """Return (N, 3) array [age, sex_male, height_cm] with safe fallback medians."""
    age = pd.to_numeric(df["age"], errors="coerce").values.astype(np.float64)
    sex_m = (df["sex"].astype(str).str.strip().isin(["男", "M", "Male", "1"])).astype(np.float64).values
    h = pd.to_numeric(df["height_cm"], errors="coerce").values.astype(np.float64)
    h = np.where((h >= 120.0) & (h <= 210.0), h, np.nan)
    return np.column_stack([age, sex_m, h])


class InFoldWScoreTransformer:
    """
    Leakage-free HC normative W-Score transformer:
      1) Median-imputes missing features & demographics using TRAIN fold only.
      2) Fits linear normative model `x ~ age + sex + height_cm` on TRAIN-FOLD HC ONLY.
      3) Transforms any split into W-Scores: `W = (x - E_HC[x|demo]) / SD_HC_resid`.
    """

    def __init__(self, use_wscore: bool = True):
        self.use_wscore = use_wscore
        self.imp_x = SimpleImputer(strategy="median")
        self.imp_d = SimpleImputer(strategy="median")
        self.scaler_d = StandardScaler()
        self.scaler_out = StandardScaler()
        self.regs: List[Ridge] = []
        self.resid_sds: np.ndarray = np.array([])

    def fit(self, X_tr: np.ndarray, D_tr: np.ndarray, y_tr: np.ndarray):
        Xi = self.imp_x.fit_transform(X_tr)
        Di = self.scaler_d.fit_transform(self.imp_d.fit_transform(D_tr))
        if not self.use_wscore:
            self.scaler_out.fit(Xi)
            return self
        hc_mask = (y_tr == 0)
        X_hc = Xi[hc_mask]
        D_hc = Di[hc_mask]
        self.regs = []
        sds = []
        W_tr = np.zeros_like(Xi)
        for j in range(Xi.shape[1]):
            reg = Ridge(alpha=10.0)
            reg.fit(D_hc, X_hc[:, j])
            res_hc = X_hc[:, j] - reg.predict(D_hc)
            sd = float(np.std(res_hc, ddof=1))
            if sd < 1e-6:
                sd = 1.0
            self.regs.append(reg)
            sds.append(sd)
            W_tr[:, j] = np.clip((Xi[:, j] - reg.predict(Di)) / sd, -6.0, 6.0)
        self.resid_sds = np.array(sds)
        self.scaler_out.fit(W_tr)
        return self

    def transform(self, X: np.ndarray, D: np.ndarray, scale: bool = True) -> np.ndarray:
        Xi = self.imp_x.transform(X)
        if not self.use_wscore:
            return self.scaler_out.transform(Xi) if scale else Xi
        Di = self.scaler_d.transform(self.imp_d.transform(D))
        W = np.zeros_like(Xi)
        for j, reg in enumerate(self.regs):
            W[:, j] = np.clip((Xi[:, j] - reg.predict(Di)) / self.resid_sds[j], -6.0, 6.0)
        return self.scaler_out.transform(W) if scale else W


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    if len(np.unique(y_true)) < 2:
        return {"n": int(len(y_true)), "auc": np.nan, "bacc": np.nan, "f1": np.nan, "sens_at_90spec": np.nan}
    auc = float(roc_auc_score(y_true, y_prob))
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    # Youden-J optimal threshold on OOF for reporting balanced acc (or fixed 0.50!)
    pred_05 = (y_prob >= 0.50).astype(int)
    bacc = float(balanced_accuracy_score(y_true, pred_05))
    f1 = float(f1_score(y_true, pred_05))
    # Sensitivity at >= 90% specificity (FPR <= 0.10)
    idx90 = np.where(fpr <= 0.10)[0]
    sens90 = float(tpr[idx90[-1]]) if len(idx90) > 0 else 0.0
    return {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "auc": round(auc, 4),
        "bacc": round(bacc, 4),
        "f1": round(f1, 4),
        "sens_at_90spec": round(sens90, 4),
    }


def paired_bootstrap_auc_diff(y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, p_new[idx]) - roc_auc_score(yb, p_old[idx]))
    diffs = np.array(diffs)
    obs = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_old))
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "auc_new": round(float(roc_auc_score(y, p_new)), 4),
        "auc_old": round(float(roc_auc_score(y, p_old)), 4),
        "delta_auc": round(obs, 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_boot_two_sided": round(min(1.0, p_two), 4),
    }


def run_cv_suite(
    df_pd_hc: pd.DataFrame,
    feat_cols: List[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    use_wscore: bool = True,
    extra_eval_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """Run strict 5-fold CV for LR, LGBM, RF, and Ensemble; optionally predict on extra sets (e.g. ON, PDZ)."""
    X_all = df_pd_hc[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_all = prep_demographics(df_pd_hc)
    y_all = (df_pd_hc["cohort"] == "PD").astype(int).values

    oof = {m: np.zeros(len(df_pd_hc), dtype=np.float64) for m in ["LR", "LGBM", "RF", "Ensemble"]}
    oof_logit = np.zeros(len(df_pd_hc), dtype=np.float64)
    # Track subject -> fold mapping so paired PD_ON is strictly predicted by the SAME held-out fold (zero subject leakage!)
    subj_to_fold: Dict[str, int] = {}
    for f_i, (_, te_idx) in enumerate(folds):
        for idx in te_idx:
            subj_to_fold[str(df_pd_hc.iloc[idx]["subject_id"])] = f_i

    extra_preds: Dict[str, Dict[str, np.ndarray]] = {}
    if extra_eval_dfs:
        for name, edf in extra_eval_dfs.items():
            extra_preds[name] = {m: np.zeros(len(edf), dtype=np.float64) for m in ["LR", "LGBM", "RF", "Ensemble", "LR_logit"]}

    for f_i, (tr_idx, te_idx) in enumerate(folds):
        tf = InFoldWScoreTransformer(use_wscore=use_wscore)
        tf.fit(X_all[tr_idx], D_all[tr_idx], y_all[tr_idx])
        X_tr = tf.transform(X_all[tr_idx], D_all[tr_idx], scale=True)
        X_te = tf.transform(X_all[te_idx], D_all[te_idx], scale=True)
        y_tr = y_all[tr_idx]

        # 1) Regularized Logistic Regression
        clf_lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42)
        clf_lr.fit(X_tr, y_tr)
        p_lr = clf_lr.predict_proba(X_te)[:, 1]
        z_lr = clf_lr.decision_function(X_te)

        # 2) Regularized LightGBM (shallow trees, strong L2)
        clf_lgb = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.04, num_leaves=7, max_depth=3,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=12, reg_alpha=0.5, reg_lambda=2.0,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=4,
        )
        clf_lgb.fit(X_tr, y_tr)
        p_lgb = clf_lgb.predict_proba(X_te)[:, 1]

        # 3) Regularized Random Forest
        clf_rf = RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=6,
            class_weight="balanced", random_state=42, n_jobs=4,
        )
        clf_rf.fit(X_tr, y_tr)
        p_rf = clf_rf.predict_proba(X_te)[:, 1]

        oof["LR"][te_idx] = p_lr
        oof["LGBM"][te_idx] = p_lgb
        oof["RF"][te_idx] = p_rf
        oof["Ensemble"][te_idx] = (p_lr + p_lgb + p_rf) / 3.0
        oof_logit[te_idx] = z_lr

        if extra_eval_dfs:
            for name, edf in extra_eval_dfs.items():
                Xe = edf[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
                De = prep_demographics(edf)
                Xe_t = tf.transform(Xe, De, scale=True)
                elr = clf_lr.predict_proba(Xe_t)[:, 1]
                ezlr = clf_lr.decision_function(Xe_t)
                elgb = clf_lgb.predict_proba(Xe_t)[:, 1]
                erf = clf_rf.predict_proba(Xe_t)[:, 1]
                eens = (elr + elgb + erf) / 3.0

                sids = edf["subject_id"].astype(str).values
                for row_i, sid in enumerate(sids):
                    if sid in subj_to_fold:
                        # Strictly predict paired subject ONLY from the 1 fold where that subject was held out!
                        if subj_to_fold[sid] == f_i:
                            extra_preds[name]["LR"][row_i] = elr[row_i]
                            extra_preds[name]["LGBM"][row_i] = elgb[row_i]
                            extra_preds[name]["RF"][row_i] = erf[row_i]
                            extra_preds[name]["Ensemble"][row_i] = eens[row_i]
                            extra_preds[name]["LR_logit"][row_i] = ezlr[row_i]
                    else:
                        # Unseen subject (e.g., PDZ or ON-only PD): average across all 5 folds
                        extra_preds[name]["LR"][row_i] += elr[row_i] / len(folds)
                        extra_preds[name]["LGBM"][row_i] += elgb[row_i] / len(folds)
                        extra_preds[name]["RF"][row_i] += erf[row_i] / len(folds)
                        extra_preds[name]["Ensemble"][row_i] += eens[row_i] / len(folds)
                        extra_preds[name]["LR_logit"][row_i] += ezlr[row_i] / len(folds)

    oof["LR_logit"] = oof_logit
    return oof, extra_preds


def eval_strata(df_pd_hc: pd.DataFrame, probs: np.ndarray) -> dict:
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
        "ModAdv_HY_ge2": (y == 0) | ((y == 1) & (hy >= 2.0)),
    }
    return {k: compute_metrics(y[m], probs[m]) for k, m in masks.items()}


def run_batch_invariance_audit(df_pd_off: pd.DataFrame, feat_cols: List[str]) -> dict:
    """Audit PD_OFF held_10fps vs PD_OFF true_30fps for any residual frame-rate confounding."""
    g10 = df_pd_off[df_pd_off["dominant_regime"] == "held_10fps"]
    g30 = df_pd_off[df_pd_off["dominant_regime"] == "true_30fps"]
    key_feats = [
        "walk_speed_bh", "step_len_bh", "arm_swing_amp_bh",
        "s_zmp_rms", "f_zmp_rms", "dual_zmp_2d_rms",
        "s_com_acc_rms", "s_com_jerk_rms", "s_ank_acc_rms",
        "toe_clearance_p95_bh", "foot_pitch_rom_deg", "s_hof_mos_ap_mean",
    ]
    rows = []
    for f in key_feats:
        v10 = pd.to_numeric(g10[f], errors="coerce").dropna().values
        v30 = pd.to_numeric(g30[f], errors="coerce").dropna().values
        if len(v10) >= 5 and len(v30) >= 5:
            _, p = mannwhitneyu(v10, v30, alternative="two-sided")
            sd = np.sqrt(0.5 * (np.var(v10, ddof=1) + np.var(v30, ddof=1))) + 1e-8
            d = float((np.mean(v30) - np.mean(v10)) / sd)
            rows.append({
                "feature": f,
                "med_10fps": round(float(np.median(v10)), 4),
                "med_30fps": round(float(np.median(v30)), 4),
                "ratio_30_over_10": round(float(np.median(v30) / (np.median(v10) + 1e-8)), 3),
                "cohens_d": round(d, 3),
                "p_mwu": round(float(p), 4),
            })

    # Also test a 5-fold classifier trying to predict 30fps vs 10fps inside PD_OFF!
    sub = df_pd_off[df_pd_off["dominant_regime"].isin(["held_10fps", "true_30fps"])].reset_index(drop=True)
    yb = (sub["dominant_regime"] == "true_30fps").astype(int).values
    Xb = sub[feat_cols].apply(pd.to_numeric, errors="coerce").values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pb_lr = np.zeros(len(sub))
    for tr, te in skf.split(Xb, yb):
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(Xb[tr]))
        Xte = sc.transform(imp.transform(Xb[te]))
        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500)
        clf.fit(Xtr, yb[tr])
        pb_lr[te] = clf.predict_proba(Xte)[:, 1]
    batch_auc = round(float(roc_auc_score(yb, pb_lr)), 4)

    return {
        "n_pd_off_10fps": int(len(g10)),
        "n_pd_off_30fps": int(len(g30)),
        "adversarial_batch_lr_auc": batch_auc,
        "feature_equivalence": rows,
    }


def main():
    print("=" * 78)
    print("PHASE 3 STEP 2: JBHI Zero-Leakage Benchmark Suite (Halpe-26 v2)")
    print("=" * 78)

    df = pd.read_csv(FEAT_CSV, keep_default_na=False, na_values=[""])
    print(f"Loaded {len(df)} sessions across {df['subject_id'].nunique()} subjects.")

    df_pd_hc = df[
        ((df["cohort"] == "HC") & (df["medication_state"] == "NA"))
        | ((df["cohort"] == "PD") & (df["medication_state"] == "OFF"))
    ].sort_values("subject_id").reset_index(drop=True)

    df_pd_on = df[(df["cohort"] == "PD") & (df["medication_state"] == "ON")].sort_values("subject_id").reset_index(drop=True)
    df_pdz_off = df[(df["cohort"] == "PDZ") & (df["medication_state"] == "OFF")].sort_values("subject_id").reset_index(drop=True)
    df_pdz_on = df[(df["cohort"] == "PDZ") & (df["medication_state"] == "ON")].sort_values("subject_id").reset_index(drop=True)

    y_main = (df_pd_hc["cohort"] == "PD").astype(int).values
    print(f"Primary Screening Cohort: PD_OFF={int(np.sum(y_main==1))} vs HC={int(np.sum(y_main==0))} (total={len(df_pd_hc)})")

    # Deterministic 5-fold subject-level stratified split (1 row = 1 unique subject!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(df_pd_hc)), y_main))

    core_cols = CORE_DUAL_ZMP_COLS
    full_cols = FULL_COLS
    kin_only_cols = KINEMATICS_NO_ZMP_COLS
    side_only_cols = SIDE_ONLY_COLS

    # 1) Batch-invariance audit on PD_OFF
    batch_audit = run_batch_invariance_audit(df_pd_hc[df_pd_hc["cohort"] == "PD"], full_cols)
    print("\n[1] Batch-Invariance Audit (PD_OFF held_10fps vs true_30fps):")
    print(f"    n_10fps={batch_audit['n_pd_off_10fps']} vs n_30fps={batch_audit['n_pd_off_30fps']} | Adversarial Batch LR AUC={batch_audit['adversarial_batch_lr_auc']}")
    for r in batch_audit["feature_equivalence"]:
        print(f"    {r['feature']:24s}: 10fps={r['med_10fps']:7.4f} | 30fps={r['med_30fps']:7.4f} | ratio={r['ratio_30_over_10']:5.3f} | d={r['cohens_d']:+6.3f} | p={r['p_mwu']:.4f}")

    # 2) Demographics-Only Negative Control (no W-score)
    demo_df = df_pd_hc.copy()
    D_mat = prep_demographics(demo_df)
    demo_df["demo_age"] = D_mat[:, 0]
    demo_df["demo_sex"] = D_mat[:, 1]
    demo_df["demo_height"] = D_mat[:, 2]
    oof_demo, _ = run_cv_suite(demo_df, ["demo_age", "demo_sex", "demo_height"], folds, use_wscore=False)

    # 3) 8-Arm Systematic Ablation (with In-Fold HC W-Score!)
    arms = {
        "1_Demographics_Only": (["demo_age", "demo_sex", "demo_height"], False, demo_df),
        "2_Front_View_Only": (DOMAIN_D_FRONT_ONLY, True, df_pd_hc),
        "3_Side_View_Only": (side_only_cols, True, df_pd_hc),
        "4_Kinematics_Only": (kin_only_cols, True, df_pd_hc),
        "5_CoM_ZMP_Dynamics_Only": (ZMP_ONLY_COLS, True, df_pd_hc),
        "6_Halpe26_Foot_MoS_Only": (DOMAIN_F_FOOT_MOS, True, df_pd_hc),
        "7_Paper1_Core_Dual_ZMP": (core_cols, True, df_pd_hc),
        "8_Full_Halpe26_Dual_ZMP_Foot": (full_cols, True, df_pd_hc),
        "8b_Full_Halpe26_Raw_NoWScore": (full_cols, False, df_pd_hc),
    }

    ablation_results = {}
    oof_full = None
    oof_kin33 = None
    oof_core51 = None
    extra_full = None
    extra_sets = {"PD_ON": df_pd_on, "PDZ_OFF": df_pdz_off, "PDZ_ON": df_pdz_on}

    print("\n[2] 5-Fold Zero-Leakage Screening & Ablation Table (OOF AUC across Strata):")
    print(f"    {'Arm':30s} | {'Model':8s} | {'Full':6s} | {'Age>=50':7s} | {'Matched':7s} | {'SameBch':7s} | {'Early':6s} | {'BAcc':6s} | {'Sen@90':6s}")
    print("    " + "-" * 104)

    for arm_name, (cols, use_w, df_in) in arms.items():
        extras = extra_sets if arm_name == "8_Full_Halpe26_Dual_ZMP_Foot" else None
        oofs, ex_p = run_cv_suite(df_in, cols, folds, use_wscore=use_w, extra_eval_dfs=extras)
        ablation_results[arm_name] = {}
        for mname in ["LR", "LGBM", "RF", "Ensemble"]:
            st = eval_strata(df_pd_hc, oofs[mname])
            ablation_results[arm_name][mname] = st
            if mname in ("LR", "Ensemble") or arm_name in ("7_Paper1_Core_Dual_ZMP", "8_Full_Halpe26_Dual_ZMP_Foot"):
                print(
                    f"    {arm_name:30s} | {mname:8s} | "
                    f"{st['Full']['auc']:.4f} | {st['Age_ge50']['auc']:7.4f} | {st['Matched_1to1']['auc']:7.4f} | "
                    f"{st['SameBatch_ALLDATA']['auc']:7.4f} | {st['Early_HY_le1p5']['auc']:.4f} | "
                    f"{st['Full']['bacc']:.4f} | {st['Full']['sens_at_90spec']:.4f}"
                )
        if arm_name == "4_Kinematics_Only":
            oof_kin33 = oofs["Ensemble"]
        if arm_name == "7_Paper1_Core_Dual_ZMP":
            oof_core51 = oofs["Ensemble"]
        if arm_name == "8_Full_Halpe26_Dual_ZMP_Foot":
            oof_full = oofs
            extra_full = ex_p

    # Exact reproducible stratified paired bootstrap (pos then neg, n_boot=2000, seed=42; matches 06_jbhi_reviewer_audit_suite.paired_boot_diff)
    rng_ab = np.random.default_rng(42)
    pos_ab, neg_ab = np.where(y_main == 1)[0], np.where(y_main == 0)[0]
    diffs_ab = np.empty(2000, dtype=np.float64)
    for b_i in range(2000):
        idx_b = np.concatenate([rng_ab.choice(pos_ab, len(pos_ab), replace=True), rng_ab.choice(neg_ab, len(neg_ab), replace=True)])
        diffs_ab[b_i] = roc_auc_score(y_main[idx_b], oof_core51[idx_b]) - roc_auc_score(y_main[idx_b], oof_kin33[idx_b])
    ablation_dynamics_boot = {
        "core51_auc": round(float(roc_auc_score(y_main, oof_core51)), 4),
        "kin33_auc": round(float(roc_auc_score(y_main, oof_kin33)), 4),
        "delta": round(float(roc_auc_score(y_main, oof_core51) - roc_auc_score(y_main, oof_kin33)), 4),
        "ci_low": round(float(np.percentile(diffs_ab, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs_ab, 97.5)), 4),
        "p_boot": round(float(min(2.0 * min(np.mean(diffs_ab <= 0.0), np.mean(diffs_ab >= 0.0)), 1.0)), 4),
        "n_boot": 2000,
        "seed": 42,
    }
    print(f"\n[2b] Controlled Dynamics Ablation Bootstrap (Core 51d vs Kinematics 33d): {ablation_dynamics_boot}")

    # Save OOF predictions for Full Halpe-26 model
    oof_save = df_pd_hc[["subject_id", "cohort", "medication_state", "age", "sex", "hy_stage_parsed", "updrs_off", "movement_off", "in_matched_1to1", "dominant_wave", "dominant_regime"]].copy()
    for mname in ["LR", "LGBM", "RF", "Ensemble"]:
        oof_save[f"prob_{mname}"] = np.round(oof_full[mname], 5)
    oof_save.to_csv(OUT_DIR / "oof_predictions_v2_rtmpose26.csv", index=False, encoding="utf-8-sig")

    # 4) Exact Head-to-Head Comparison vs Legacy YOLOv8n (10 Hz water-free baseline)
    v8_comparison = {}
    if V8_10HZ_CSV.exists():
        df_v8 = pd.read_csv(V8_10HZ_CSV, keep_default_na=False, na_values=[""])
        df_v8_sub = df_v8[
            ((df_v8["cohort"] == "HC") & (df_v8["medication_state"] == "NA"))
            | ((df_v8["cohort"] == "PD") & (df_v8["medication_state"] == "OFF"))
        ].copy()
        common_ids = sorted(set(df_pd_hc["subject_id"]) & set(df_v8_sub["subject_id"]))
        c_v2 = df_pd_hc[df_pd_hc["subject_id"].isin(common_ids)].sort_values("subject_id").reset_index(drop=True)
        c_v8 = df_v8_sub[df_v8_sub["subject_id"].isin(common_ids)].sort_values("subject_id").reset_index(drop=True)
        # Ensure exact same sex/age/height columns on c_v8 from c_v2
        for col in ["sex", "age", "height_cm"]:
            c_v8[col] = c_v2[col].values
        yc = (c_v2["cohort"] == "PD").astype(int).values
        folds_c = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(yc)), yc))

        # Identify numeric gait feature columns in legacy v8n 10Hz table
        v8_ignore = {
            "subject_id", "cohort", "medication_state", "sex", "age", "height_cm", "weight_kg",
            "hy_stage", "updrs_off", "updrs_on", "updrs_session", "n_pairs", "n_passes", "wave",
        }
        v8_cols = [col for col in c_v8.columns if col not in v8_ignore and pd.to_numeric(c_v8[col], errors="coerce").notna().mean() > 0.5]

        oof_c_v8, _ = run_cv_suite(c_v8, v8_cols, folds_c, use_wscore=True)
        oof_c_v2_core, _ = run_cv_suite(c_v2, core_cols, folds_c, use_wscore=True)
        oof_c_v2_full, _ = run_cv_suite(c_v2, full_cols, folds_c, use_wscore=True)

        print(f"\n[3] Exact Head-to-Head vs Legacy YOLOv8n (same n={len(yc)} subjects, exact same 5 folds):")
        sb_mask = (c_v2["dominant_wave"].values == "ALL_DATA")
        mat_mask = (c_v2["in_matched_1to1"].astype(str).str.lower().values == "true")
        for mname in ["LR", "LGBM", "Ensemble"]:
            b_core = paired_bootstrap_auc_diff(yc, oof_c_v2_core[mname], oof_c_v8[mname])
            b_full = paired_bootstrap_auc_diff(yc, oof_c_v2_full[mname], oof_c_v8[mname])
            b_sb = paired_bootstrap_auc_diff(yc[sb_mask], oof_c_v2_core[mname][sb_mask], oof_c_v8[mname][sb_mask])
            b_mat = paired_bootstrap_auc_diff(yc[mat_mask], oof_c_v2_core[mname][mat_mask], oof_c_v8[mname][mat_mask])
            v8_comparison[f"{mname}_Core_vs_v8n"] = b_core
            v8_comparison[f"{mname}_Full_vs_v8n"] = b_full
            v8_comparison[f"{mname}_SameBatch_Core_vs_v8n"] = b_sb
            v8_comparison[f"{mname}_Matched_Core_vs_v8n"] = b_mat
            print(
                f"    {mname:8s} | Full: v8n={b_core['auc_old']:.4f} vs RTM_Core={b_core['auc_new']:.4f} (d={b_core['delta_auc']:+.4f}) | "
                f"SameBatch: v8n={b_sb['auc_old']:.4f} vs RTM_Core={b_sb['auc_new']:.4f} (d={b_sb['delta_auc']:+.4f}, p={b_sb['p_boot_two_sided']:.4f}) | "
                f"Matched: v8n={b_mat['auc_old']:.4f} vs RTM_Core={b_mat['auc_new']:.4f} (d={b_mat['delta_auc']:+.4f})"
            )

    # 5) Clinical Severity Regression (MDS-UPDRS-III movement_off, Total updrs_off, Hoehn-Yahr)
    severity_res = {}
    X_all = df_pd_hc[full_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    D_all = prep_demographics(df_pd_hc)
    print("\n[4] Clinical Severity Association & OOF Regression:")
    for target_col, label in [("movement_off", "MDS-UPDRS-III_Motor"), ("updrs_off", "UPDRS_Total"), ("hy_stage_parsed", "Hoehn_Yahr")]:
        t_vals = pd.to_numeric(df_pd_hc[target_col], errors="coerce").values
        # OOF Ridge prediction of target on W-Scores (trained on valid target rows in train fold)
        oof_pred = np.full(len(df_pd_hc), np.nan)
        for tr_idx, te_idx in folds:
            tf = InFoldWScoreTransformer(use_wscore=True)
            tf.fit(X_all[tr_idx], D_all[tr_idx], y_main[tr_idx])
            X_tr = tf.transform(X_all[tr_idx], D_all[tr_idx], scale=True)
            X_te = tf.transform(X_all[te_idx], D_all[te_idx], scale=True)
            tr_ok = np.isfinite(t_vals[tr_idx])
            if int(np.sum(tr_ok)) >= 20:
                reg = Ridge(alpha=50.0)
                reg.fit(X_tr[tr_ok], t_vals[tr_idx][tr_ok])
                oof_pred[te_idx] = reg.predict(X_te)

        # Evaluate overall (PD+HC with valid score) & within PD_OFF only
        m_all = np.isfinite(t_vals) & np.isfinite(oof_pred)
        m_pd = m_all & (y_main == 1) & (t_vals > 0)
        # Also correlate OOF PD probability (Ensemble) with clinical severity within PD_OFF!
        p_ens = oof_full["Ensemble"]
        res_t = {}
        if int(np.sum(m_all)) >= 20:
            rho_a, pa = spearmanr(t_vals[m_all], oof_pred[m_all])
            res_t["all_n"] = int(np.sum(m_all))
            res_t["all_oof_spearman_r"] = round(float(rho_a), 4)
            res_t["all_oof_p"] = float(f"{pa:.2e}")
            res_t["all_mae"] = round(float(np.mean(np.abs(t_vals[m_all] - oof_pred[m_all]))), 3)
        if int(np.sum(m_pd)) >= 15:
            rho_p, pp = spearmanr(t_vals[m_pd], oof_pred[m_pd])
            rho_prob, pprob = spearmanr(t_vals[m_pd], p_ens[m_pd])
            res_t["pd_only_n"] = int(np.sum(m_pd))
            res_t["pd_only_oof_ridge_spearman_r"] = round(float(rho_p), 4)
            res_t["pd_only_oof_ridge_p"] = round(float(pp), 4)
            res_t["pd_only_mae"] = round(float(np.mean(np.abs(t_vals[m_pd] - oof_pred[m_pd]))), 3)
            res_t["pd_only_prob_spearman_r"] = round(float(rho_prob), 4)
            res_t["pd_only_prob_p"] = round(float(pprob), 4)
        severity_res[label] = res_t
        print(f"    {label:20s}: {res_t}")

    # 6) Within-Subject Levodopa ON vs OFF Responsiveness (PD & PDZ) — strictly held-out fold!
    def paired_on_off_analysis(df_off: pd.DataFrame, df_on: pd.DataFrame, p_off: np.ndarray, p_on: np.ndarray, z_off: np.ndarray, z_on: np.ndarray, tag: str) -> dict:
        off_c = df_off.copy()
        on_c = df_on.copy()
        off_c["gait_pd_prob"] = p_off
        on_c["gait_pd_prob"] = p_on
        off_c["gait_pd_logit"] = z_off
        on_c["gait_pd_logit"] = z_on
        m = off_c.merge(on_c, on="subject_id", suffixes=("_off", "_on"))
        metrics = [
            ("gait_pd_prob", "down"),
            ("gait_pd_logit", "down"),
            ("walk_speed_mps", "up"),
            ("step_len_bh", "up"),
            ("arm_swing_amp_bh", "up"),
            ("s_zmp_rms", "up"),
            ("dual_zmp_2d_rms", "up"),
            ("toe_clearance_p95_bh", "up"),
            ("foot_pitch_rom_deg", "up"),
            ("turn_pause_dur_sec", "down"),
            ("trunk_flex_mean_deg", "down"),
        ]
        rows = []
        for col, exp_dir in metrics:
            a = pd.to_numeric(m[f"{col}_off"], errors="coerce").values
            b = pd.to_numeric(m[f"{col}_on"], errors="coerce").values
            ok = np.isfinite(a) & np.isfinite(b)
            if int(np.sum(ok)) < 10:
                continue
            diff = b[ok] - a[ok]
            _, p = wilcoxon(a[ok], b[ok])
            pct_imp = float(np.mean(diff > 0) * 100.0) if exp_dir == "up" else float(np.mean(diff < 0) * 100.0)
            rows.append({
                "metric": col,
                "n_pairs": int(np.sum(ok)),
                "med_off": round(float(np.median(a[ok])), 4),
                "med_on": round(float(np.median(b[ok])), 4),
                "med_delta": round(float(np.median(diff)), 4),
                "pct_improved": round(pct_imp, 1),
                "wilcoxon_p": float(f"{p:.2e}"),
            })
        print(f"\n[5] Paired Levodopa ON vs OFF ({tag}, n={len(m)} pairs, strictly held-out fold):")
        for r in rows:
            print(f"    {r['metric']:22s}: OFF={r['med_off']:7.4f} -> ON={r['med_on']:7.4f} (d={r['med_delta']:+7.4f}, imp={r['pct_improved']:5.1f}%, p={r['wilcoxon_p']:.2e})")
        return {"n_paired_subjects": int(len(m)), "metrics": rows}

    pd_off_only = df_pd_hc[df_pd_hc["cohort"] == "PD"].copy()
    p_pd_off_ens = oof_full["Ensemble"][df_pd_hc["cohort"].values == "PD"]
    z_pd_off_lr = oof_full["LR_logit"][df_pd_hc["cohort"].values == "PD"]
    onoff_pd = paired_on_off_analysis(pd_off_only, df_pd_on, p_pd_off_ens, extra_full["PD_ON"]["Ensemble"], z_pd_off_lr, extra_full["PD_ON"]["LR_logit"], "PD")
    onoff_pdz = paired_on_off_analysis(df_pdz_off, df_pdz_on, extra_full["PDZ_OFF"]["Ensemble"], extra_full["PDZ_ON"]["Ensemble"], extra_full["PDZ_OFF"]["LR_logit"], extra_full["PDZ_ON"]["LR_logit"], "PDZ")

    # 7) Zero-Shot PDZ_OFF vs HC & Differential Signature PD_OFF vs PDZ_OFF
    hc_probs = oof_full["Ensemble"][y_main == 0]
    pdz_probs = extra_full["PDZ_OFF"]["Ensemble"]
    y_pdz_hc = np.concatenate([np.zeros(len(hc_probs)), np.ones(len(pdz_probs))])
    p_pdz_hc = np.concatenate([hc_probs, pdz_probs])
    pdz_zs = compute_metrics(y_pdz_hc, p_pdz_hc)

    # Differential comparison PD_OFF vs PDZ_OFF
    diff_rows = []
    for col in ["walk_speed_mps", "step_len_bh", "arm_swing_amp_bh", "f_step_width_mean", "turn_pause_dur_sec", "toe_clearance_p95_bh", "foot_pitch_rom_deg", "dual_zmp_2d_rms", "f_hof_mos_ml_mean"]:
        v_pd = pd.to_numeric(pd_off_only[col], errors="coerce").dropna().values
        v_pdz = pd.to_numeric(df_pdz_off[col], errors="coerce").dropna().values
        if len(v_pd) >= 10 and len(v_pdz) >= 10:
            _, p = mannwhitneyu(v_pd, v_pdz)
            diff_rows.append({
                "metric": col,
                "med_PD_OFF": round(float(np.median(v_pd)), 4),
                "med_PDZ_OFF": round(float(np.median(v_pdz)), 4),
                "p_mwu": round(float(p), 4),
            })
    print(f"\n[6] Zero-Shot PDZ_OFF (n={len(df_pdz_off)}) vs HC (n={len(hc_probs)}): AUC={pdz_zs['auc']:.4f} | BAcc={pdz_zs['bacc']:.4f}")
    print("    PD_OFF vs PDZ_OFF Clinical Differentiation:")
    for r in diff_rows:
        print(f"    {r['metric']:22s}: PD={r['med_PD_OFF']:7.4f} vs PDZ={r['med_PDZ_OFF']:7.4f} (p={r['p_mwu']:.4f})")

    # 8) Top Discriminative Features Effect Size (Cohen's d on HC-normative W-Scores!)
    tf_full = InFoldWScoreTransformer(use_wscore=True).fit(X_all, D_all, y_main)
    W_all = tf_full.transform(X_all, D_all, scale=False)
    feat_effects = []
    for j, col in enumerate(full_cols):
        w_hc = W_all[y_main == 0, j]
        w_pd = W_all[y_main == 1, j]
        _, p = mannwhitneyu(w_hc, w_pd)
        d = float((np.mean(w_pd) - np.mean(w_hc)) / (np.sqrt(0.5 * (np.var(w_pd, ddof=1) + np.var(w_hc, ddof=1))) + 1e-8))
        auc_1 = float(roc_auc_score(y_main, W_all[:, j] * (1 if d >= 0 else -1)))
        feat_effects.append({"feature": col, "w_cohens_d": round(d, 3), "abs_d": round(abs(d), 3), "single_auc": round(auc_1, 4), "p_mwu": float(f"{p:.2e}")})
    feat_effects.sort(key=lambda x: x["abs_d"], reverse=True)
    pd.DataFrame(feat_effects).to_csv(OUT_DIR / "feature_wscore_effect_sizes_v2.csv", index=False, encoding="utf-8-sig")

    print("\n[7] Top 15 Age/Sex/Height-Adjusted W-Score Biomarkers (PD_OFF vs HC):")
    for r in feat_effects[:15]:
        print(f"    {r['feature']:28s} | W-Score d={r['w_cohens_d']:+6.3f} | Single-Feat AUC={r['single_auc']:.4f} | p={r['p_mwu']:.2e}")

    # Save master JSON
    master = {
        "cohort_counts": {
            "HC_NA": int(np.sum(y_main == 0)),
            "PD_OFF": int(np.sum(y_main == 1)),
            "PD_ON": int(len(df_pd_on)),
            "PDZ_OFF": int(len(df_pdz_off)),
            "PDZ_ON": int(len(df_pdz_on)),
        },
        "batch_invariance_audit": batch_audit,
        "ablation_results": ablation_results,
        "head_to_head_vs_yolov8n": v8_comparison,
        "severity_regression": severity_res,
        "levodopa_on_off_pd": onoff_pd,
        "levodopa_on_off_pdz": onoff_pdz,
        "zeroshot_pdz_vs_hc": pdz_zs,
        "pd_vs_pdz_differential": diff_rows,
        "top20_wscore_biomarkers": feat_effects[:20],
        "ablation_dynamics_paired_bootstrap": ablation_dynamics_boot,
    }
    with open(OUT_DIR / "jbhi_v2_rtmpose26_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    # 9) Publication-Ready 2x3 Overview Figure
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=150)

    # Panel A: ROC curves across strata (Ensemble)
    ax = axes[0, 0]
    for label, mask, col in [
        ("Full Cohort", np.ones(len(y_main), bool), "#1f77b4"),
        ("Age >= 50y", pd.to_numeric(df_pd_hc["age"], errors="coerce").values >= 50.0, "#2ca02c"),
        ("1:1 Matched", df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true", "#ff7f0e"),
        ("Early PD (H-Y<=1.5)", (y_main == 0) | ((y_main == 1) & (pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values <= 1.5)), "#9467bd"),
    ]:
        fpr, tpr, _ = roc_curve(y_main[mask], oof_full["Ensemble"][mask])
        auc_v = roc_auc_score(y_main[mask], oof_full["Ensemble"][mask])
        ax.plot(fpr, tpr, lw=2.0, color=col, label=f"{label} (AUC={auc_v:.3f})")
    fpr_d, tpr_d, _ = roc_curve(y_main[df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"], oof_demo["LR"][df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"])
    auc_d = roc_auc_score(y_main[df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"], oof_demo["LR"][df_pd_hc["in_matched_1to1"].astype(str).str.lower().values == "true"])
    ax.plot(fpr_d, tpr_d, lw=1.4, ls="--", color="#888888", label=f"Demo-Only Matched ({auc_d:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("A. Multi-Stratum Zero-Leakage ROC (Halpe-26)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Systematic Domain Ablation (Ensemble Full & Matched)
    ax = axes[0, 1]
    arm_order = [
        ("2_Front_View_Only", "Front\nOnly"),
        ("3_Side_View_Only", "Side\nOnly"),
        ("4_Kinematics_Only", "Kinematics\nOnly"),
        ("5_CoM_ZMP_Dynamics_Only", "CoM-ZMP\nOnly"),
        ("6_Halpe26_Foot_MoS_Only", "Foot+MoS\nOnly"),
        ("7_Paper1_Core_Dual_ZMP", "Dual+ZMP\nCore"),
        ("8_Full_Halpe26_Dual_ZMP_Foot", "Full\nHalpe-26"),
    ]
    xs_b = np.arange(len(arm_order))
    full_aucs = [ablation_results[k]["Ensemble"]["Full"]["auc"] for k, _ in arm_order]
    mat_aucs = [ablation_results[k]["Ensemble"]["Matched_1to1"]["auc"] for k, _ in arm_order]
    ax.bar(xs_b - 0.19, full_aucs, width=0.36, label="Full Cohort", color="#1f77b4")
    ax.bar(xs_b + 0.19, mat_aucs, width=0.36, label="1:1 Matched", color="#ff7f0e")
    for xi, v in zip(xs_b - 0.19, full_aucs):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs_b)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=8)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("5-Fold OOF AUROC")
    ax.set_title("B. Modular View & Biomechanical Ablation", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Top 12 HC-Normative W-Score Biomarkers
    ax = axes[0, 2]
    top12 = feat_effects[:12][::-1]
    colors_c = ["#d62728" if r["w_cohens_d"] > 0 else "#1f77b4" for r in top12]
    ax.barh([r["feature"] for r in top12], [r["w_cohens_d"] for r in top12], color=colors_c)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Age/Sex/Height-Adjusted W-Score Cohen's d (PD - HC)")
    ax.set_title("C. Top 12 Clinical W-Score Biomarkers", fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Batch Invariance (PD_OFF 10fps vs 30fps ratios)
    ax = axes[1, 0]
    b_rows = batch_audit["feature_equivalence"]
    ax.barh([r["feature"] for r in b_rows], [r["cohens_d"] for r in b_rows], color="#2ca02c", alpha=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.3, 0.3, color="#dddddd", alpha=0.4, label="|d| < 0.3 equivalence band")
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("Cohen's d (30 fps Wave - 10 fps Wave inside PD_OFF)")
    ax.set_title(f"D. 10 Hz PCHIP Batch Deconfounding (Adv AUC={batch_audit['adversarial_batch_lr_auc']:.3f})", fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    # Panel E: Paired Levodopa ON vs OFF Shift (Continuous W-Score PD Gait Logit, strictly held-out fold!)
    ax = axes[1, 1]
    pd_pair = pd_off_only.assign(z_off=z_pd_off_lr).merge(
        df_pd_on.assign(z_on=extra_full["PD_ON"]["LR_logit"]), on="subject_id", suffixes=("_off", "_on")
    )
    for _, r in pd_pair.iterrows():
        c_line = "#2ca02c" if r["z_on"] < r["z_off"] else "#d62728"
        ax.plot([0, 1], [r["z_off"], r["z_on"]], color=c_line, alpha=0.35, lw=1.0)
    ax.boxplot([pd_pair["z_off"], pd_pair["z_on"]], positions=[0, 1], widths=0.25, showfliers=False)
    z_row = [x for x in onoff_pd["metrics"] if x["metric"] == "gait_pd_logit"][0]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PD OFF-Med", "PD ON-Med"])
    ax.set_ylabel("Continuous PD Gait Severity Logit (Held-Out Fold)")
    ax.set_title(f"E. Levodopa Shift (n={len(pd_pair)}, imp={z_row['pct_improved']:.0f}%, p={z_row['wilcoxon_p']:.1e})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Clinical Group Spectrum (HC vs Early PD vs Mod-Adv PD vs PDZ_OFF)
    ax = axes[1, 2]
    hy_arr = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    g_hc = oof_full["Ensemble"][y_main == 0]
    g_early = oof_full["Ensemble"][(y_main == 1) & (hy_arr <= 1.5)]
    g_mod = oof_full["Ensemble"][(y_main == 1) & (hy_arr >= 2.0)]
    g_pdz = extra_full["PDZ_OFF"]["Ensemble"]
    bp = ax.boxplot([g_hc, g_early, g_mod, g_pdz], labels=[f"HC\n(n={len(g_hc)})", f"Early PD\n(n={len(g_early)})", f"H-Y>=2 PD\n(n={len(g_mod)})", f"PDZ (0-shot)\n(n={len(g_pdz)})"], patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], ["#a6cee3", "#fdbf6f", "#fb9a99", "#cab2d6"]):
        patch.set_facecolor(c)
    ax.set_ylabel("Predicted PD Gait Probability")
    ax.set_title(f"F. Disease Spectrum & Zero-Shot PDZ (AUC={pdz_zs['auc']:.3f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 3 JBHI Evaluation: Full Dual-View RTMPose-x (Halpe-26) 10 Hz PCHIP CoM-ZMP & Foot Biomechanics", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "jbhi_v2_rtmpose26_overview.png")
    plt.close(fig)

    print(f"\nAll evaluation artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
