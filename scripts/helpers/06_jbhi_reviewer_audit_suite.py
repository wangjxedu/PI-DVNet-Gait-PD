#!/usr/bin/env python3
"""
IEEE JBHI 5-Round Adversarial Reviewer Audit Suite (Rounds 1, 2 & 3)
====================================================================
Computes every reviewer-grade statistical, clinical, and systems verification metric
directly from frozen v2 outputs (zero retraining, zero leakage):
  - Round 1 (Biostatistician):
      * 2,000-resample stratified bootstrap 95% CIs for AUROC & AUPRC
      * Paired bootstrap significance tests (Proposed Hybrid vs W-Score, PI-DVNet-v2, CrossAttn-BiGRU)
      * Calibration audit (Brier score, 10-bin ECE) & Spec@90%Sens
      * Full fusion-weight sensitivity curve w in [0.0 .. 1.0] across Full, Matched, Early,
        Zero-Shot PDZ, Lane Delta-P, Severity rho, and Paired Levodopa ON/OFF p-value
  - Round 2 (Neurologist):
      * Exact PDZ clinical score availability audit (fixes Table 1 zero-coded missing UPDRS/Gait3.10)
      * Complete Paired Levodopa ON/OFF comparison (W-Score vs PI-DVNet-v2 vs Proposed Hybrid)
      * Benjamini-Hochberg FDR q-values across all 70 biomarkers + 1:1 Matched Cohen's d & AUC
      * Sex-stratified (Male vs Female) & Hardware-regime-stratified (9.5 fps vs 30 fps) AUROC/AUPRC
  - Round 3 (CV / Systems Engineer):
      * Sync failure-mode breakdown across all 3,298 pairs (by cause and by cohort/severity)
      * Parameter counts & exact GPU/CPU inference latency (ms/pass & ms/subject) across deep models

Outputs: data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/reviewer_audit_suite.json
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
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "helpers"))

v2_mod = importlib.import_module("07b_train_pidvnet_v2_invariant")
ext_mod = importlib.import_module("04_run_extra_baselines_and_ablations")
eval_mod = importlib.import_module("04_evaluate_jbhi_v2_rtmpose26")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
INTER = V2_DIR / "paper1_jbhi_assets" / "intermediate"
INTER.mkdir(parents=True, exist_ok=True) if os.environ.get("GAIT_DATA_ROOT") else None


def boot_ci_metric(y: np.ndarray, p: np.ndarray, fn, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    val = float(fn(y, p))
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        vals[b] = fn(y[idx], p[idx])
    return {
        "point": round(val, 4),
        "ci_low": round(float(np.percentile(vals, 2.5)), 4),
        "ci_high": round(float(np.percentile(vals, 97.5)), 4),
    }


def paired_boot_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, fn=roc_auc_score, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diff0 = float(fn(y, p_a) - fn(y, p_b))
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        diffs[b] = fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "delta": round(diff0, 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_boot": round(min(p_two, 1.0), 4) if p_two >= 0.0005 else float(f"{max(p_two, 1.0/n_boot):.4f}"),
    }


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def spec_at_sens(y: np.ndarray, p: np.ndarray, target_sens: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.where(tpr >= target_sens)[0]
    return float(1.0 - fpr[idx[0]]) if len(idx) > 0 else 0.0


def sens_at_spec(y: np.ndarray, p: np.ndarray, target_spec: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.where(fpr <= (1.0 - target_spec))[0]
    return float(tpr[idx[-1]]) if len(idx) > 0 else 0.0


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def main():
    print("=" * 96)
    print("IEEE JBHI 5-ROUND ADVERSARIAL REVIEWER AUDIT SUITE (ROUNDS 1, 2 & 3)")
    print("=" * 96)

    preds = pd.read_csv(INTER / "hybrid_all_sessions_preds.csv", keep_default_na=False)
    sess = pd.read_csv(V2_DIR / "features" / "session_features_v2.csv", keep_default_na=False, na_values=[""])
    deep_oof = pd.read_csv(V2_DIR / "eval" / "deep_models" / "deep_and_hybrid_oof_v2.csv", keep_default_na=False)
    aud = pd.read_csv(V2_DIR / "features" / "pair_sync_audit_v2.csv", keep_default_na=False)
    feat_eff = pd.read_csv(V2_DIR / "eval" / "feature_wscore_effect_sizes_v2.csv")

    # Merge sex, dominant_regime, dominant_wave onto preds
    meta_map = sess[["subject_id", "cohort", "medication_state", "sex", "dominant_regime", "dominant_wave", "height_cm", "weight_kg"]].copy()
    preds_m = preds.merge(meta_map, on=["subject_id", "cohort", "medication_state"], how="left")

    pri = preds_m[preds_m["group"].isin(["HC", "Early_PD", "ModAdv_PD"])].sort_values("subject_id").reset_index(drop=True)
    pd_on = preds_m[preds_m["group"] == "PD_ON"].sort_values("subject_id").reset_index(drop=True)
    pdz_off = preds_m[preds_m["group"] == "PDZ_OFF"].sort_values("subject_id").reset_index(drop=True)

    # Compute exact fx_hip per subject (left black lane < 700 px vs right blue lane >= 700 px)
    aud_ok = aud[aud["sync_ok"].astype(str).str.lower() == "true"].drop_duplicates("subject_id")
    fx_map = {}
    for r in aud_ok.itertuples():
        kf = np.load(V2_DIR / "skeletons" / r.subject_id / f"{r.record_id_f}.npz", allow_pickle=False)["kpts_walker"].astype(np.float32)
        vf = (kf[:, 11, 2] > 0.3) & (kf[:, 12, 2] > 0.3)
        if vf.sum() >= 10:
            fx_map[r.subject_id] = float(np.median(0.5 * (kf[vf, 11, 0] + kf[vf, 12, 0])))
    pri["fx_hip"] = pri["subject_id"].map(fx_map)

    y = (pri["cohort"] == "PD").astype(int).values
    hc_m, pd_m = (y == 0), (y == 1)
    age = pd.to_numeric(pri["age"], errors="coerce").values
    hy = pd.to_numeric(pri["hy"], errors="coerce").values
    up = pd.to_numeric(pri["updrs"], errors="coerce").values
    mv = pd.to_numeric(pri["gait310"], errors="coerce").values
    matched = pri["in_matched"].astype(str).str.lower().values == "true"
    same_lane = pd.to_numeric(pri["fx_hip"], errors="coerce").values >= 700.0
    same_bch = (pri["dominant_wave"].astype(str).values == "ALL_DATA")
    is_male = pri["sex"].astype(str).str.strip().isin(["男", "M", "Male"]).values
    is_30fps = (pri["dominant_regime"].astype(str).values == "true_30fps")

    p_tab = pd.to_numeric(pri["p_tab"], errors="coerce").values
    p_v2 = pd.to_numeric(pri["p_v2"], errors="coerce").values
    p_hyb = pd.to_numeric(pri["p_hyb"], errors="coerce").values

    # Also align CrossAttn-BiGRU from deep_oof (check column names)
    deep_oof_s = deep_oof.sort_values("subject_id").reset_index(drop=True)
    assert list(deep_oof_s["subject_id"]) == list(pri["subject_id"]), "Subject ID order mismatch with deep_oof!"

    # =========================================================================
    # ROUND 1: 95% Bootstrap CIs, AUPRC, Calibration, Paired Significance & Weight Sweep
    # =========================================================================
    r1 = {}
    strata = {
        "Full": np.ones(len(y), dtype=bool),
        "Age_ge50": age >= 50,
        "Matched_1to1": matched,
        "SameBatch": same_bch,
        "SameLane": same_lane,
        "Early_PD": hc_m | (pd_m & (hy <= 1.5)),
    }

    r1["bootstrap_ci_models"] = {}
    for mname, pm, pon_c, ppz_c in [
        ("Tabular_WScore", p_tab, pd.to_numeric(pd_on["p_tab"]).values, pd.to_numeric(pdz_off["p_tab"]).values),
        ("PI_DVNet_v2", p_v2, pd.to_numeric(pd_on["p_v2"]).values, pd.to_numeric(pdz_off["p_v2"]).values),
        ("Proposed_Hybrid", p_hyb, pd.to_numeric(pd_on["p_hyb"]).values, pd.to_numeric(pdz_off["p_hyb"]).values),
    ]:
        entry = {}
        for sk, sm in strata.items():
            entry[sk] = {
                "auroc": boot_ci_metric(y[sm], pm[sm], roc_auc_score),
                "auprc": boot_ci_metric(y[sm], pm[sm], average_precision_score),
            }
        y_on = np.concatenate([np.zeros(hc_m.sum(), dtype=int), np.ones(len(pon_c), dtype=int)])
        p_on_all = np.concatenate([pm[hc_m], pon_c])
        y_pz = np.concatenate([np.zeros(hc_m.sum(), dtype=int), np.ones(len(ppz_c), dtype=int)])
        p_pz_all = np.concatenate([pm[hc_m], ppz_c])
        entry["PD_ON_vs_HC"] = {
            "auroc": boot_ci_metric(y_on, p_on_all, roc_auc_score),
            "auprc": boot_ci_metric(y_on, p_on_all, average_precision_score),
        }
        entry["ZeroShot_PDZ"] = {
            "auroc": boot_ci_metric(y_pz, p_pz_all, roc_auc_score),
            "auprc": boot_ci_metric(y_pz, p_pz_all, average_precision_score),
        }
        entry["calibration_full"] = {
            "brier": round(float(brier_score_loss(y, pm)), 4),
            "ece_10bin": round(compute_ece(y, pm, 10), 4),
            "sens_at_90spec": round(sens_at_spec(y, pm, 0.90), 4),
            "spec_at_90sens": round(spec_at_sens(y, pm, 0.90), 4),
        }
        entry["calibration_matched"] = {
            "brier": round(float(brier_score_loss(y[matched], pm[matched])), 4),
            "ece_10bin": round(compute_ece(y[matched], pm[matched], 10), 4),
            "sens_at_90spec": round(sens_at_spec(y[matched], pm[matched], 0.90), 4),
            "spec_at_90sens": round(spec_at_sens(y[matched], pm[matched], 0.90), 4),
        }
        r1["bootstrap_ci_models"][mname] = entry

    # Paired bootstrap statistical comparisons (Hybrid vs W-Score, Hybrid vs PI-DVNet-v2, Hybrid vs CrossAttn-BiGRU)
    y_pz = np.concatenate([np.zeros(hc_m.sum(), dtype=int), np.ones(len(pdz_off), dtype=int)])
    r1["paired_significance_tests"] = {
        "Hybrid_vs_WScore_Full": paired_boot_diff(y, p_hyb, p_tab),
        "Hybrid_vs_WScore_Matched": paired_boot_diff(y[matched], p_hyb[matched], p_tab[matched]),
        "Hybrid_vs_WScore_Early": paired_boot_diff(y[strata["Early_PD"]], p_hyb[strata["Early_PD"]], p_tab[strata["Early_PD"]]),
        "Hybrid_vs_WScore_ZeroShot_PDZ": paired_boot_diff(y_pz, np.concatenate([p_hyb[hc_m], pd.to_numeric(pdz_off["p_hyb"]).values]), np.concatenate([p_tab[hc_m], pd.to_numeric(pdz_off["p_tab"]).values])),
        "Hybrid_vs_PIDVNetV2_Full": paired_boot_diff(y, p_hyb, p_v2),
        "Hybrid_vs_PIDVNetV2_ZeroShot_PDZ": paired_boot_diff(y_pz, np.concatenate([p_hyb[hc_m], pd.to_numeric(pdz_off["p_hyb"]).values]), np.concatenate([p_v2[hc_m], pd.to_numeric(pdz_off["p_v2"]).values])),
    }
    if "p_3_DualView_CrossAttn_BiGRU" in deep_oof_s.columns:
        p_bigru = pd.to_numeric(deep_oof_s["p_3_DualView_CrossAttn_BiGRU"], errors="coerce").values
        r1["paired_significance_tests"]["Hybrid_vs_CrossAttnBiGRU_Full"] = paired_boot_diff(y, p_hyb, p_bigru)
        r1["paired_significance_tests"]["Hybrid_vs_CrossAttnBiGRU_SameLane"] = paired_boot_diff(y[same_lane], p_hyb[same_lane], p_bigru[same_lane])

    # Fusion-weight sensitivity sweep w in [0.0, 0.1, ..., 1.0] (strictly in-fold standardized logits!)
    def logit_safe(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    zt_m, zd_m = logit_safe(p_tab), logit_safe(p_v2)
    zt_on, zd_on = logit_safe(pd.to_numeric(pd_on["p_tab"]).values), logit_safe(pd.to_numeric(pd_on["p_v2"]).values)
    zt_pz, zd_pz = logit_safe(pd.to_numeric(pdz_off["p_tab"]).values), logit_safe(pd.to_numeric(pdz_off["p_v2"]).values)

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(pri)), y))
    sids_pri = pri["subject_id"].astype(str).values
    sids_on = pd_on["subject_id"].astype(str).values
    subj_to_fold = {sids_pri[idx]: fi for fi, (_, te_idx) in enumerate(folds) for idx in te_idx}

    weight_sweep = []
    for w_tab in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        hz_m = np.zeros(len(pri))
        hz_on = np.zeros(len(pd_on))
        hz_pz = np.zeros(len(pdz_off))
        for fi, (tr_idx, te_idx) in enumerate(folds):
            tm, ts = np.mean(zt_m[tr_idx]), np.std(zt_m[tr_idx]) + 1e-8
            dm, ds = np.mean(zd_m[tr_idx]), np.std(zd_m[tr_idx]) + 1e-8
            hz_m[te_idx] = w_tab * ((zt_m[te_idx] - tm) / ts) + (1.0 - w_tab) * ((zd_m[te_idx] - dm) / ds)
            for ri, sid in enumerate(sids_on):
                val = w_tab * ((zt_on[ri] - tm) / ts) + (1.0 - w_tab) * ((zd_on[ri] - dm) / ds)
                if sid in subj_to_fold:
                    if subj_to_fold[sid] == fi:
                        hz_on[ri] = val
                else:
                    hz_on[ri] += val / len(folds)
            hz_pz += (w_tab * ((zt_pz - tm) / ts) + (1.0 - w_tab) * ((zd_pz - dm) / ds)) / len(folds)
        pm = 1.0 / (1.0 + np.exp(-hz_m))
        pon = 1.0 / (1.0 + np.exp(-hz_on))
        ppz = 1.0 / (1.0 + np.exp(-hz_pz))

        # Paired OFF vs ON Wilcoxon
        d_off = pd.DataFrame({"subject_id": sids_pri[pd_m], "p_off": pm[pd_m]})
        d_on = pd.DataFrame({"subject_id": sids_on, "p_on": pon})
        mp = d_off.merge(d_on, on="subject_id")
        _, p_wil = wilcoxon(mp["p_off"], mp["p_on"])

        weight_sweep.append({
            "w_tab": w_tab,
            "w_deep": round(1.0 - w_tab, 1),
            "Full_AUC": round(float(roc_auc_score(y, pm)), 4),
            "Matched_AUC": round(float(roc_auc_score(y[matched], pm[matched])), 4),
            "Early_AUC": round(float(roc_auc_score(y[strata["Early_PD"]], pm[strata["Early_PD"]])), 4),
            "ZeroShot_PDZ_AUC": round(float(roc_auc_score(y_pz, np.concatenate([pm[hc_m], ppz]))), 4),
            "Lane_DeltaP": round(float(np.mean(pm[pd_m & (~same_lane)]) - np.mean(pm[pd_m & same_lane])), 4),
            "PD_rho_HY": round(float(spearmanr(pm[pd_m], hy[pd_m])[0]), 3),
            "PD_rho_Gait310": round(float(spearmanr(pm[pd_m], mv[pd_m])[0]), 3),
            "Paired_ONOFF_pct": round(float(np.mean(mp["p_on"] < mp["p_off"]) * 100.0), 1),
            "Paired_ONOFF_p": float(f"{p_wil:.4f}"),
        })
    r1["fusion_weight_sweep"] = weight_sweep

    # =========================================================================
    # ROUND 2: PDZ Table 1 Fix, Paired Levodopa Comparison, Table 4 FDR & Matched d, Subgroups
    # =========================================================================
    r2 = {}
    # 2a) PDZ clinical score availability
    pdz_sess = sess[(sess["cohort"] == "PDZ") & (sess["medication_state"] == "OFF")]
    hy_pz = pd.to_numeric(pdz_sess["hy_stage_parsed"], errors="coerce").dropna()
    up_pz = pd.to_numeric(pdz_sess["updrs_off"], errors="coerce")
    up_pz_rec = up_pz[up_pz > 0]
    mv_pz = pd.to_numeric(pdz_sess["movement_off"], errors="coerce")
    mv_pz_rec = mv_pz[mv_pz > 0]
    r2["pdz_clinical_audit"] = {
        "n_total": int(len(pdz_sess)),
        "hy_n_recorded": int(len(hy_pz)),
        "hy_med_iqr": f"{np.median(hy_pz):.1f} [{np.percentile(hy_pz,25):.1f}, {np.percentile(hy_pz,75):.1f}]",
        "updrs_n_recorded_gt0": int(len(up_pz_rec)),
        "updrs_med_iqr_recorded": f"{np.median(up_pz_rec):.1f} [{np.percentile(up_pz_rec,25):.1f}, {np.percentile(up_pz_rec,75):.1f}]",
        "gait310_n_recorded_gt0": int(len(mv_pz_rec)),
    }

    # 2b) Complete Paired Levodopa ON/OFF comparison across W-Score, PI-DVNet-v2, and Hybrid
    lev_comp = {}
    for col, lbl in [("p_tab", "Tabular_WScore"), ("p_v2", "PI_DVNet_v2"), ("p_hyb", "Proposed_Hybrid")]:
        d_off = pd.DataFrame({"subject_id": sids_pri[pd_m], "off": pd.to_numeric(pri.loc[pd_m, col]).values})
        d_on = pd.DataFrame({"subject_id": sids_on, "on": pd.to_numeric(pd_on[col]).values})
        mp = d_off.merge(d_on, on="subject_id")
        delta = mp["on"].values - mp["off"].values
        _, p_wil = wilcoxon(mp["off"], mp["on"])
        lev_comp[lbl] = {
            "n_pairs": int(len(mp)),
            "med_off": round(float(np.median(mp["off"])), 3),
            "med_on": round(float(np.median(mp["on"])), 3),
            "med_delta": round(float(np.median(delta)), 3),
            "pct_improved": round(float(np.mean(delta < 0) * 100.0), 1),
            "wilcoxon_p": float(f"{p_wil:.2e}"),
        }
    r2["paired_levodopa_models"] = lev_comp

    # 2c) BH-FDR across all 70 biomarkers + 1:1 Matched Cohen's d & AUC for Top 15
    qvals = bh_fdr(feat_eff["p_mwu"].values.astype(np.float64))
    feat_eff["q_fdr"] = qvals
    df_pri_sess = sess[((sess["cohort"] == "HC") & (sess["medication_state"] == "NA")) | ((sess["cohort"] == "PD") & (sess["medication_state"] == "OFF"))].copy()
    df_mat = df_pri_sess[df_pri_sess["in_matched_1to1"].astype(str).str.lower() == "true"].copy()
    ym = (df_mat["cohort"] == "PD").astype(int).values
    top15_audit = []
    for _, row in feat_eff.head(15).iterrows():
        f = row["feature"]
        vals = pd.to_numeric(df_mat[f], errors="coerce").values
        ok = np.isfinite(vals)
        v_pd = vals[ok & (ym == 1)]
        v_hc = vals[ok & (ym == 0)]
        sd_pool = np.sqrt(0.5 * (np.var(v_pd, ddof=1) + np.var(v_hc, ddof=1)) + 1e-12)
        d_mat = float((np.mean(v_pd) - np.mean(v_hc)) / sd_pool)
        auc_mat = float(roc_auc_score(ym[ok], vals[ok] if d_mat > 0 else -vals[ok]))
        top15_audit.append({
            "feature": f,
            "w_cohens_d": round(float(row["w_cohens_d"]), 3),
            "single_auc": round(float(row["single_auc"]), 4),
            "p_mwu": float(f"{row['p_mwu']:.2e}"),
            "q_fdr": float(f"{row['q_fdr']:.2e}"),
            "matched_raw_d": round(d_mat, 3),
            "matched_auc": round(auc_mat, 4),
        })
    r2["top15_fdr_and_matched"] = top15_audit
    r2["n_features_fdr_lt_001"] = int(np.sum(qvals < 0.01))
    r2["n_features_fdr_lt_005"] = int(np.sum(qvals < 0.05))

    # 2d) Sex-stratified & Hardware-regime-stratified performance of Proposed Hybrid
    subgroups = {}
    for sname, mask in [
        ("Male", is_male),
        ("Female", ~is_male),
        ("Held_9p5fps_PD_vs_HC", hc_m | (pd_m & (~is_30fps))),
        ("True_30fps_PD_vs_HC", hc_m | (pd_m & is_30fps)),
        ("Left_Black_Lane_PD_vs_HC", hc_m | (pd_m & (~same_lane))),
        ("Right_Blue_Lane_PD_vs_HC", hc_m | (pd_m & same_lane)),
    ]:
        subgroups[sname] = {
            "n_total": int(mask.sum()),
            "n_pd": int((mask & pd_m).sum()),
            "n_hc": int((mask & hc_m).sum()),
            "auroc": boot_ci_metric(y[mask], p_hyb[mask], roc_auc_score),
            "auprc": boot_ci_metric(y[mask], p_hyb[mask], average_precision_score),
            "sens_at_90spec": round(sens_at_spec(y[mask], p_hyb[mask], 0.90), 4),
        }
    r2["subgroup_equity_and_hardware"] = subgroups

    # =========================================================================
    # ROUND 3: Sync Failure-Mode Audit + Model Complexity & Inference Latency Benchmark
    # =========================================================================
    r3 = {}
    aud["sync_ok_b"] = aud["sync_ok"].astype(str).str.lower() == "true"
    aud["abs_r_num"] = pd.to_numeric(aud["abs_r_sync"], errors="coerce")
    aud["drift_num"] = pd.to_numeric(aud["half_drift_sec"], errors="coerce")
    aud["dur_num"] = pd.to_numeric(aud["common_dur_sec"], errors="coerce")

    failed = aud[~aud["sync_ok_b"]].copy()
    reasons = []
    for _, row in failed.iterrows():
        if pd.isna(row["abs_r_num"]) or row["abs_r_num"] == 0.0:
            reasons.append("insufficient_tracking_or_short_clip")
        elif row["dur_num"] < 3.0:
            reasons.append("short_overlap_lt_3s")
        elif row["abs_r_num"] < 0.75:
            reasons.append("low_projective_corr_lt_075")
        elif row["drift_num"] > 0.45:
            reasons.append("clock_drift_gt_045s")
        else:
            reasons.append("other")
    failed["reason"] = reasons

    cohort_rates = {}
    for (coh, med), g in aud.groupby(["cohort", "medication_state"]):
        cohort_rates[f"{coh}_{med}"] = {
            "n_pairs": int(len(g)),
            "n_synced": int(g["sync_ok_b"].sum()),
            "sync_rate_pct": round(float(g["sync_ok_b"].mean() * 100.0), 2),
        }
    # Check whether sync failure rate correlates with PD clinical severity (H-Y)
    pd_aud = aud[(aud["cohort"] == "PD") & (aud["medication_state"] == "OFF")].merge(
        sess[(sess["cohort"] == "PD") & (sess["medication_state"] == "OFF")][["subject_id", "hy_stage_parsed", "updrs_off"]],
        on="subject_id", how="left",
    )
    hy_ok = pd.to_numeric(pd_aud[pd_aud["sync_ok_b"]]["hy_stage_parsed"], errors="coerce").dropna()
    hy_fail = pd.to_numeric(pd_aud[~pd_aud["sync_ok_b"]]["hy_stage_parsed"], errors="coerce").dropna()
    r3["sync_failure_audit"] = {
        "total_pairs": int(len(aud)),
        "synced_pairs": int(aud["sync_ok_b"].sum()),
        "failed_pairs": int(len(failed)),
        "sync_rate_pct": round(float(aud["sync_ok_b"].mean() * 100.0), 2),
        "failure_reasons": {k: int(v) for k, v in failed["reason"].value_counts().items()},
        "cohort_sync_rates": cohort_rates,
        "pd_off_synced_med_hy": round(float(np.median(hy_ok)), 2),
        "pd_off_failed_med_hy": round(float(np.median(hy_fail)), 2) if len(hy_fail) else None,
        "pd_off_hy_diff_p": round(float(mannwhitneyu(hy_ok, hy_fail)[1]), 4) if len(hy_fail) >= 3 else None,
    }

    # 3b) Model parameter counts & exact GPU/CPU inference latency
    bench_models = {
        "PI_DVNet_v2": (v2_mod.PIDVNetV2Invariant(d_model=64), "inv"),
        "DualView_STGCN": (ext_mod.DualViewSTGCN(d_model=64), "raw"),
        "DualView_Transformer": (ext_mod.DualViewTransformer(d_model=64), "raw"),
        "PIDVNetV2_wo_PhysicsFiLM": (ext_mod.PIDVNetV2_NoPhysics(d_model=64), "inv"),
        "PIDVNetV2_wo_CrossAttn": (ext_mod.PIDVNetV2_NoCrossAttn(d_model=64), "inv"),
    }
    B_SUBJ = 30  # typical 30 straight passes per subject
    T = 48
    latency = {}
    for mname, (mdl, mode) in bench_models.items():
        n_params = int(sum(p.numel() for p in mdl.parameters()))
        res_m = {"params": n_params, "params_k": round(n_params / 1000.0, 1)}
        for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
            dev = torch.device(dev_name)
            mdl = mdl.to(dev).eval()
            mk = torch.ones(B_SUBJ, T, device=dev)
            if mode == "inv":
                inp = (torch.randn(B_SUBJ, T, 76, device=dev), torch.randn(B_SUBJ, T, 60, device=dev), torch.randn(B_SUBJ, T, 12, device=dev), mk)
            else:
                inp = (torch.randn(B_SUBJ, T, 38, device=dev), torch.randn(B_SUBJ, T, 30, device=dev), mk)
            with torch.no_grad():
                for _ in range(5):
                    _ = mdl(*inp)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_rep = 50 if dev_name == "cuda" else 15
                for _ in range(n_rep):
                    _ = mdl(*inp)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                ms_subj = (time.perf_counter() - t0) / n_rep * 1000.0
            res_m[f"{dev_name}_ms_per_30pass_subject"] = round(ms_subj, 2)
            res_m[f"{dev_name}_ms_per_pass"] = round(ms_subj / B_SUBJ, 3)
        latency[mname] = res_m
    r3["model_complexity_and_latency"] = latency

    out = {"round1_stats": r1, "round2_clinical": r2, "round3_systems": r3}
    out_path = INTER / "reviewer_audit_suite.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Crisp console printout
    print("\n--- ROUND 1 SUMMARY ---")
    hm = r1["bootstrap_ci_models"]["Proposed_Hybrid"]
    print(f"Hybrid Full AUROC  : {hm['Full']['auroc']} | AUPRC: {hm['Full']['auprc']}")
    print(f"Hybrid Match AUROC : {hm['Matched_1to1']['auroc']} | AUPRC: {hm['Matched_1to1']['auprc']}")
    print(f"Hybrid PDZ AUROC   : {hm['ZeroShot_PDZ']['auroc']} | AUPRC: {hm['ZeroShot_PDZ']['auprc']}")
    print(f"Calibration Full   : WScore={r1['bootstrap_ci_models']['Tabular_WScore']['calibration_full']} | V2={r1['bootstrap_ci_models']['PI_DVNet_v2']['calibration_full']} | Hyb={hm['calibration_full']}")
    print("Paired Significance:", json.dumps(r1["paired_significance_tests"], indent=2))
    print("Weight Sweep (w_tab):")
    for ws in weight_sweep:
        print(f"  w={ws['w_tab']:.1f}: Full={ws['Full_AUC']:.4f} Match={ws['Matched_AUC']:.4f} Early={ws['Early_AUC']:.4f} PDZ={ws['ZeroShot_PDZ_AUC']:.4f} Lane={ws['Lane_DeltaP']:+.3f} HY={ws['PD_rho_HY']:.3f} G310={ws['PD_rho_Gait310']:.3f} ONOFF_p={ws['Paired_ONOFF_p']:.4f}")

    print("\n--- ROUND 2 SUMMARY ---")
    print("PDZ clinical audit:", r2["pdz_clinical_audit"])
    print("Paired Levodopa models:", json.dumps(r2["paired_levodopa_models"], indent=2))
    print(f"Features FDR < 0.01: {r2['n_features_fdr_lt_001']}/70 | < 0.05: {r2['n_features_fdr_lt_005']}/70")
    print("Subgroups (Hybrid):")
    for sk, sv in r2["subgroup_equity_and_hardware"].items():
        print(f"  {sk:26s} (PD={sv['n_pd']:3d}, HC={sv['n_hc']:3d}): AUROC={sv['auroc']['point']:.4f} [{sv['auroc']['ci_low']:.4f}, {sv['auroc']['ci_high']:.4f}] | AUPRC={sv['auprc']['point']:.4f}")

    print("\n--- ROUND 3 SUMMARY ---")
    print("Sync failure audit:", json.dumps(r3["sync_failure_audit"], indent=2))
    print("Model latency:", json.dumps(r3["model_complexity_and_latency"], indent=2))
    print(f"\nSaved complete audit JSON to: {out_path}")


if __name__ == "__main__":
    main()
