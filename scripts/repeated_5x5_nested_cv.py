#!/usr/bin/env python3
"""
Phase 4 Step 11: Repeated 5x5 Strict Nested Zero-Leakage CV (Partition-Invariance Check)
========================================================================================
Verifies that our core conclusions (Full AUROC, 93-pair 1:1 Matched AUROC, Nested Platt ECE,
Fold-Matched Single-Model NIP vs. HC, Covariate-Adjusted Walkway-Lane beta_lane, Severity rho,
and Paired OFF/ON shift) are invariant to the random 5-fold subject partition seed.

Seeds evaluated: [42, 100, 2024, 2025, 2026] (5x5 = 25 outer folds; 75 inner-nested models).
Seed 42 metrics are loaded verbatim from frozen `strict_nested_recompute.json`; the 4 new
independent random partitions [100, 2024, 2025, 2026] are trained from scratch using the
EXACT SAME functions & hyperparameters from `10_strict_nested_recompute.py`.

Output:
  data/derived/video_gait_v2_rtmpose26/paper1_jbhi_assets/intermediate/repeated_5x5_nested_cv.json
"""
from __future__ import annotations

import importlib
import json
import sys
import time
import warnings
import os
from pathlib import Path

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
v2_mod = importlib.import_module("07b_train_pidvnet_v2_invariant")
aud_mod = importlib.import_module("06_jbhi_reviewer_audit_suite")
nest_mod = importlib.import_module("strict_nested_cv_audit")

DATA_ROOT = Path(os.environ.get("GAIT_DATA_ROOT", "./data"))
V2_DIR = DATA_ROOT / "derived" / "video_gait_v2_rtmpose26"
INTER = V2_DIR / "paper1_jbhi_assets" / "intermediate"
DEVICE = nest_mod.DEVICE


def main():
    t0 = time.time()
    print(f"=== Phase 4 Step 11: Repeated 5x5 Strict Nested CV (Device={DEVICE}) ===", flush=True)

    # 1. Load frozen Seed=42 summary from Step 10
    s42 = json.loads((INTER / "strict_nested_recompute.json").read_text(encoding="utf-8"))
    hl42 = s42["hybrid_strict_nested_headline"]
    sn42 = s42["symmetric_fold_matched_nip"]
    la42 = s42["covariate_adjusted_lane_audit"]
    am42 = s42["all_models_full_and_matched93"]

    per_seed = {
        "42": {
            "seed": 42,
            "Hybrid_Full_AUC": hl42["Full_AUROC_CI"]["point"],
            "Hybrid_5Fold_AUCs": hl42["FiveFold_AUCs"],
            "Hybrid_Matched93_AUC": hl42["Matched93_AUROC_CI"]["point"],
            "Hybrid_Early_AUC": hl42["EarlyPD_AUROC"],
            "Hybrid_Nested_Platt_ECE": hl42["Nested_Platt_ECE"],
            "Hybrid_Nested_Platt_Brier": hl42["Nested_Platt_Brier"],
            "Hybrid_Acc_050": hl42["Op_Full_NestedPlatt_050"]["acc"],
            "Hybrid_F1_050": hl42["Op_Full_NestedPlatt_050"]["f1"],
            "Hybrid_Sym_NIP_5fold": sn42["Hybrid"]["sym_5fold_mean"],
            "Hybrid_Raw_Lane_dP": la42["Proposed_Hybrid_Nested"]["raw_delta_p"],
            "Hybrid_Adj_Beta_Lane": la42["Proposed_Hybrid_Nested"]["adj_beta_lane"],
            "Hybrid_Adj_Beta_Lane_p": la42["Proposed_Hybrid_Nested"]["adj_p_val"],
            "Hybrid_PD_rho_HY": s42["severity_nested"]["Hybrid_PD_rho_HY"],
            "Hybrid_PD_rho_CMGS": s42["severity_nested"]["Hybrid_PD_rho_CMGS"],
            "Hybrid_Paired_ONOFF_p": s42["paired_onoff_nested_n87"]["Hybrid_Nested_P"]["wilcoxon_p"],
            "WScore_Full_AUC": am42["WScore"]["Full_AUROC"],
            "WScore_Matched93_AUC": am42["WScore"]["Matched93_AUROC"],
            "WScore_Sym_NIP_5fold": sn42["WScore"]["sym_5fold_mean"],
            "WScore_Adj_Beta_Lane": la42["Tabular_WScore"]["adj_beta_lane"],
            "PIDVNetV2_Full_AUC": am42["PIDVNetV2"]["Full_AUROC"],
            "PIDVNetV2_Matched93_AUC": am42["PIDVNetV2"]["Matched93_AUROC"],
            "PIDVNetV2_Sym_NIP_5fold": sn42["PIDVNetV2"]["sym_5fold_mean"],
            "PIDVNetV2_Adj_Beta_Lane": la42["PI_DVNet_v2"]["adj_beta_lane"],
        }
    }
    print(f"Loaded Seed 42: Hyb Full={per_seed['42']['Hybrid_Full_AUC']:.4f} | M93={per_seed['42']['Hybrid_Matched93_AUC']:.4f} | SymNIP={per_seed['42']['Hybrid_Sym_NIP_5fold']:.4f} | adj_beta={per_seed['42']['Hybrid_Adj_Beta_Lane']:+.4f}", flush=True)

    # 2. Load data & tensors once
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

    # Exact complete 93-pair mask
    m11 = pd.read_csv(DATA_ROOT / "derived" / "pd_v1_1" / "cohorts" / "cohort_pd_vs_hc_matched_1to1.csv")
    m_in = m11[m11["subject_id"].isin(set(sids_main.tolist()))]
    pc = m_in.groupby("match_pair_id")["subject_id"].count()
    c93_sids = set(m_in[m_in["match_pair_id"].isin(set(pc[pc == 2].index))]["subject_id"].tolist())
    matched93_mask = np.isin(sids_main, list(c93_sids))

    hp_prev = pd.read_csv(INTER / "hybrid_all_sessions_preds.csv")
    hp_pri = hp_prev[hp_prev["group"].isin(["HC", "Early_PD", "ModAdv_PD"])].sort_values("subject_id").reset_index(drop=True)
    same_lane = hp_pri["same_lane"].values.astype(bool)
    age_main = pd.to_numeric(df_pd_hc["age"], errors="coerce").values
    hy_main = pd.to_numeric(df_pd_hc["hy_stage_parsed"], errors="coerce").values
    updrs_main = pd.to_numeric(df_pd_hc["updrs_off"], errors="coerce").values if "updrs_off" in df_pd_hc.columns else pd.to_numeric(hp_pri["updrs"], errors="coerce").values
    cmgs_main = pd.to_numeric(hp_pri["gait310"], errors="coerce").values
    speed_main = pd.to_numeric(df_pd_hc["walk_speed_mps"], errors="coerce").values
    early_mask = (y_main == 0) | ((y_main == 1) & (hy_main <= 1.5))
    pd_m = y_main == 1
    is_left_pd = (~same_lane[pd_m]).astype(float)
    cov_df = pd.DataFrame({"speed": speed_main[pd_m], "hy": hy_main[pd_m], "updrs": updrs_main[pd_m], "age": age_main[pd_m]})
    cov_imp = cov_df.fillna(cov_df.median()).values
    ok_hy = pd_m & np.isfinite(hy_main)
    ok_cm = pd_m & np.isfinite(cmgs_main)

    on_map = {sid: idx for idx, sid in enumerate(sids_on)}
    paired_idx_off, paired_idx_on = [], []
    for i_off, sid in enumerate(sids_main):
        if y_main[i_off] == 1 and sid in on_map:
            paired_idx_off.append(i_off)
            paired_idx_on.append(on_map[sid])
    paired_idx_off, paired_idx_on = np.array(paired_idx_off), np.array(paired_idx_on)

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

    d_npz = np.load(v2_mod.TENSOR_NPZ, allow_pickle=False)
    s_dyn_all, f_dyn_all, phys_all = v2_mod.build_dynamics_invariant_tensors(d_npz["X_side"], d_npz["X_front"], d_npz["mask"])
    mask_all = d_npz["mask"]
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

    # 3. Run 4 additional independent random 5-fold subject partitions!
    new_seeds = [100, 2024, 2025, 2026]
    for si, split_seed in enumerate(new_seeds):
        st0 = time.time()
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed).split(np.zeros(len(sids_main)), y_main))
        subj_to_fold = {sids_main[idx]: fi for fi, (_, te_idx) in enumerate(folds) for idx in te_idx}

        z_tab_oof = np.zeros(len(sids_main))
        z_v2_oof = np.zeros(len(sids_main))
        z_hyb_oof = np.zeros(len(sids_main))
        p_hyb_cal = np.zeros(len(sids_main))
        z_hyb_on = np.zeros(len(sids_on))
        nip_hyb_f, nip_tab_f, nip_v2_f = [], [], []

        for fi, (tr_idx, te_idx) in enumerate(folds):
            tr_subjs, tr_y = sids_main[tr_idx], y_main[tr_idx]
            te_list = sids_main[te_idx].tolist()

            # Inner 3-fold CV strictly inside tr_idx (zero te_idx contact!)
            inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=split_seed * 10 + fi)
            z_tab_in = np.zeros(len(tr_idx))
            z_v2_in = np.zeros(len(tr_idx))
            for ji, (itr, iva) in enumerate(inner_skf.split(np.zeros(len(tr_idx)), tr_y)):
                g_itr, g_iva = tr_idx[itr], tr_idx[iva]
                ba_in = nest_mod.fit_branch_a(X_main[g_itr], D_main[g_itr], y_main[g_itr], seed=split_seed + fi * 10 + ji)
                z_tab_in[iva] = nest_mod.predict_branch_a_logit(ba_in, X_main[g_iva], D_main[g_iva])

                p_in_m = np.isin(pri_sids, sids_main[g_itr])
                m_in, norms_in, _ = nest_mod.train_pidvnet_gpu(
                    sd_pri[p_in_m], fd_pri[p_in_m], ph_pri[p_in_m], mk_pri[p_in_m],
                    pri_y[p_in_m], pri_sids[p_in_m], sids_main[g_itr], y_main[g_itr],
                    seed=split_seed * 10 + fi * 100 + ji * 10, epochs=26, inner_splits=5,
                )
                p_iva_m = np.isin(pri_sids, sids_main[g_iva])
                ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_in
                plog_iva = nest_mod.predict_gpu_pidvnet(
                    m_in,
                    torch.from_numpy(v2_mod.apply_norm(sd_pri[p_iva_m], mk_pri[p_iva_m], ms_s, ss_s)).to(DEVICE),
                    torch.from_numpy(v2_mod.apply_norm(fd_pri[p_iva_m], mk_pri[p_iva_m], ms_f, ss_f)).to(DEVICE),
                    torch.from_numpy(v2_mod.apply_norm(ph_pri[p_iva_m], mk_pri[p_iva_m], ms_p, ss_p)).to(DEVICE),
                    torch.from_numpy(mk_pri[p_iva_m]).to(DEVICE),
                )
                z_v2_in[iva] = v2_mod.agg_subject(plog_iva, pri_sids[p_iva_m], sids_main[g_iva].tolist())

            zt_mu, zt_sd = float(np.mean(z_tab_in)), float(np.std(z_tab_in) + 1e-8)
            zd_mu, zd_sd = float(np.mean(z_v2_in)), float(np.std(z_v2_in) + 1e-8)
            z_hyb_in = 0.60 * ((z_tab_in - zt_mu) / zt_sd) + 0.40 * ((z_v2_in - zd_mu) / zd_sd)
            platt_k = LogisticRegression(C=1e4, max_iter=1000).fit(z_hyb_in[:, None], tr_y)

            # Outer Branch A
            ba_out = nest_mod.fit_branch_a(X_main[tr_idx], D_main[tr_idx], tr_y, seed=split_seed)
            zt_te = nest_mod.predict_branch_a_logit(ba_out, X_main[te_idx], D_main[te_idx])
            zt_on_f = nest_mod.predict_branch_a_logit(ba_out, X_on, D_on)
            zt_nip_f = nest_mod.predict_branch_a_logit(ba_out, X_nip, D_nip)
            z_tab_oof[te_idx] = zt_te
            nip_tab_f.append(nest_mod.sigmoid(zt_nip_f))

            # Outer Branch B
            p_tr_m = np.isin(pri_sids, tr_subjs)
            p_te_m = np.isin(pri_sids, te_list)
            m_out, norms_out, _ = nest_mod.train_pidvnet_gpu(
                sd_pri[p_tr_m], fd_pri[p_tr_m], ph_pri[p_tr_m], mk_pri[p_tr_m],
                pri_y[p_tr_m], pri_sids[p_tr_m], tr_subjs, tr_y,
                seed=split_seed * 10 + 700 + fi * 100, epochs=28, inner_splits=6,
            )
            ms_s, ss_s, ms_f, ss_f, ms_p, ss_p = norms_out

            def pred_v2(sd_a, fd_a, ph_a, mk_a, sp_a, sl_a):
                pl = nest_mod.predict_gpu_pidvnet(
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
            nip_v2_f.append(nest_mod.sigmoid(zd_nip_f))

            zh_te = 0.60 * ((zt_te - zt_mu) / zt_sd) + 0.40 * ((zd_te - zd_mu) / zd_sd)
            zh_nip_f = 0.60 * ((zt_nip_f - zt_mu) / zt_sd) + 0.40 * ((zd_nip_f - zd_mu) / zd_sd)
            z_hyb_oof[te_idx] = zh_te
            p_hyb_cal[te_idx] = platt_k.predict_proba(zh_te[:, None])[:, 1]
            nip_hyb_f.append(nest_mod.sigmoid(zh_nip_f))

            for ri, sid in enumerate(sids_on):
                v_on = 0.60 * ((zt_on_f[ri] - zt_mu) / zt_sd) + 0.40 * ((zd_on_f[ri] - zd_mu) / zd_sd)
                if sid in subj_to_fold:
                    if subj_to_fold[sid] == fi:
                        z_hyb_on[ri] = v_on
                else:
                    z_hyb_on[ri] += v_on / 5.0

        p_hyb = nest_mod.sigmoid(z_hyb_oof)
        p_tab = nest_mod.sigmoid(z_tab_oof)
        p_v2 = nest_mod.sigmoid(z_v2_oof)

        fold_aucs = [round(float(roc_auc_score(y_main[te], z_hyb_oof[te])), 4) for _, te in folds]
        sym_nip_h = float(np.mean([roc_auc_score(np.concatenate([np.zeros((y_main[te]==0).sum()), np.ones(len(sids_nip))]), np.concatenate([p_hyb[te][y_main[te]==0], nip_hyb_f[k]])) for k, (_, te) in enumerate(folds)]))
        sym_nip_t = float(np.mean([roc_auc_score(np.concatenate([np.zeros((y_main[te]==0).sum()), np.ones(len(sids_nip))]), np.concatenate([p_tab[te][y_main[te]==0], nip_tab_f[k]])) for k, (_, te) in enumerate(folds)]))
        sym_nip_v = float(np.mean([roc_auc_score(np.concatenate([np.zeros((y_main[te]==0).sum()), np.ones(len(sids_nip))]), np.concatenate([p_v2[te][y_main[te]==0], nip_v2_f[k]])) for k, (_, te) in enumerate(folds)]))

        lane_h = nest_mod.ols_lane_adjusted(p_hyb[pd_m], is_left_pd, cov_imp)
        lane_t = nest_mod.ols_lane_adjusted(p_tab[pd_m], is_left_pd, cov_imp)
        lane_v = nest_mod.ols_lane_adjusted(p_v2[pd_m], is_left_pd, cov_imp)
        op_h = nest_mod.op_metrics(y_main, (p_hyb_cal >= 0.50).astype(int))
        _, p_onoff = wilcoxon(p_hyb[paired_idx_off], nest_mod.sigmoid(z_hyb_on[paired_idx_on]))

        rec = {
            "seed": split_seed,
            "Hybrid_Full_AUC": round(float(roc_auc_score(y_main, p_hyb)), 4),
            "Hybrid_5Fold_AUCs": fold_aucs,
            "Hybrid_Matched93_AUC": round(float(roc_auc_score(y_main[matched93_mask], p_hyb[matched93_mask])), 4),
            "Hybrid_Early_AUC": round(float(roc_auc_score(y_main[early_mask], p_hyb[early_mask])), 4),
            "Hybrid_Nested_Platt_ECE": round(float(aud_mod.compute_ece(y_main, p_hyb_cal, 10)), 4),
            "Hybrid_Nested_Platt_Brier": round(float(brier_score_loss(y_main, p_hyb_cal)), 4),
            "Hybrid_Acc_050": op_h["acc"],
            "Hybrid_F1_050": op_h["f1"],
            "Hybrid_Sym_NIP_5fold": round(sym_nip_h, 4),
            "Hybrid_Raw_Lane_dP": lane_h["raw_delta_p"],
            "Hybrid_Adj_Beta_Lane": lane_h["adj_beta_lane"],
            "Hybrid_Adj_Beta_Lane_p": lane_h["adj_p_val"],
            "Hybrid_PD_rho_HY": round(float(spearmanr(p_hyb[ok_hy], hy_main[ok_hy])[0]), 4),
            "Hybrid_PD_rho_CMGS": round(float(spearmanr(p_hyb[ok_cm], cmgs_main[ok_cm])[0]), 4),
            "Hybrid_Paired_ONOFF_p": round(float(p_onoff), 4),
            "WScore_Full_AUC": round(float(roc_auc_score(y_main, p_tab)), 4),
            "WScore_Matched93_AUC": round(float(roc_auc_score(y_main[matched93_mask], p_tab[matched93_mask])), 4),
            "WScore_Sym_NIP_5fold": round(sym_nip_t, 4),
            "WScore_Adj_Beta_Lane": lane_t["adj_beta_lane"],
            "PIDVNetV2_Full_AUC": round(float(roc_auc_score(y_main, p_v2)), 4),
            "PIDVNetV2_Matched93_AUC": round(float(roc_auc_score(y_main[matched93_mask], p_v2[matched93_mask])), 4),
            "PIDVNetV2_Sym_NIP_5fold": round(sym_nip_v, 4),
            "PIDVNetV2_Adj_Beta_Lane": lane_v["adj_beta_lane"],
        }
        per_seed[str(split_seed)] = rec
        print(
            f"  Seed {split_seed:4d} ({time.time()-st0:.1f}s) | Hyb Full={rec['Hybrid_Full_AUC']:.4f} | M93={rec['Hybrid_Matched93_AUC']:.4f} | "
            f"ECE={rec['Hybrid_Nested_Platt_ECE']:.4f} | SymNIP={rec['Hybrid_Sym_NIP_5fold']:.4f} (W={rec['WScore_Sym_NIP_5fold']:.4f}, v2={rec['PIDVNetV2_Sym_NIP_5fold']:.4f}) | "
            f"adj_beta={rec['Hybrid_Adj_Beta_Lane']:+.4f} (v2={rec['PIDVNetV2_Adj_Beta_Lane']:+.4f}) | ONOFF_p={rec['Hybrid_Paired_ONOFF_p']:.4f}",
            flush=True,
        )

    # Aggregate 5-seed summary + 25-fold summary
    keys = [
        "Hybrid_Full_AUC", "Hybrid_Matched93_AUC", "Hybrid_Early_AUC",
        "Hybrid_Nested_Platt_ECE", "Hybrid_Nested_Platt_Brier", "Hybrid_Acc_050", "Hybrid_F1_050",
        "Hybrid_Sym_NIP_5fold", "Hybrid_Raw_Lane_dP", "Hybrid_Adj_Beta_Lane",
        "Hybrid_PD_rho_HY", "Hybrid_PD_rho_CMGS", "Hybrid_Paired_ONOFF_p",
        "WScore_Full_AUC", "WScore_Matched93_AUC", "WScore_Sym_NIP_5fold", "WScore_Adj_Beta_Lane",
        "PIDVNetV2_Full_AUC", "PIDVNetV2_Matched93_AUC", "PIDVNetV2_Sym_NIP_5fold", "PIDVNetV2_Adj_Beta_Lane",
    ]
    agg = {}
    for k in keys:
        vals = [per_seed[str(s)][k] for s in [42, 100, 2024, 2025, 2026]]
        agg[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "sd": round(float(np.std(vals, ddof=1)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "values": vals,
        }
    all_25_folds = [x for s in [42, 100, 2024, 2025, 2026] for x in per_seed[str(s)]["Hybrid_5Fold_AUCs"]]
    agg["Hybrid_All_25_Outer_Folds"] = {
        "mean": round(float(np.mean(all_25_folds)), 4),
        "sd": round(float(np.std(all_25_folds, ddof=1)), 4),
        "min": round(float(np.min(all_25_folds)), 4),
        "max": round(float(np.max(all_25_folds)), 4),
    }

    out = {"wall_sec": round(time.time() - t0, 1), "seeds": [42, 100, 2024, 2025, 2026], "per_seed": per_seed, "summary_5x5": agg}
    out_p = INTER / "repeated_5x5_nested_cv.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ 5x5 REPEATED STRICT NESTED CV SUMMARY ================", flush=True)
    for k in [
        "Hybrid_Full_AUC", "Hybrid_Matched93_AUC", "Hybrid_Early_AUC", "Hybrid_Nested_Platt_ECE",
        "Hybrid_Sym_NIP_5fold", "WScore_Sym_NIP_5fold", "PIDVNetV2_Sym_NIP_5fold",
        "Hybrid_Adj_Beta_Lane", "PIDVNetV2_Adj_Beta_Lane", "Hybrid_PD_rho_CMGS", "Hybrid_Paired_ONOFF_p",
    ]:
        a = agg[k]
        print(f"  {k:26s}: {a['mean']:.4f} ± {a['sd']:.4f}  [range {a['min']:.4f} .. {a['max']:.4f}]", flush=True)
    print(f"  All 25 outer folds AUROC  : {agg['Hybrid_All_25_Outer_Folds']['mean']:.4f} ± {agg['Hybrid_All_25_Outer_Folds']['sd']:.4f}", flush=True)
    print(f"Saved {out_p} in {out['wall_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
