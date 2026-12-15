# Calibration-Free Dual-View Video Gait Analysis (`PI-DVNet-v2` + Normative W-Scores)

Official modular Python implementation for:

> **Calibration-free dual-view video gait analysis for Parkinson's disease screening and motor severity assessment**  
> Jinxuan Wang\*, Hua Huo, Ganqin Du, Wei Si, Chen Zhang  
> *School of Artificial Intelligence, Luoyang Institute of Science and Technology; School of Information Engineering & First Affiliated Hospital, Henan University of Science and Technology.*

---

## Overview

This repository provides the complete, privacy-preserving algorithmic pipeline for markerless orthogonal dual-view (sagittal + coronal) RGB gait analysis in Parkinson's disease (PD) and non-idiopathic parkinsonism (NIP):

1. **Unique-Refresh Video IO (`src/video_io.py`)**: Recovers physical sensor-refresh timestamps from mixed-hardware clinical recordings (e.g., legacy held-frame ~9.5 refreshes/s streams embedded inside 30 fps containers vs. native 30 fps cameras).
2. **Batched Halpe-26 Whole-Body & Foot Pose (`src/pose_rtmpose26.py`) + Active-Walker Tracking (`src/tracking.py`)**: ONNX Runtime CUDA batched `YOLOv8m + RTMPose-x` (Halpe-26 including 6 bilateral foot landmarks) with continuous-time multi-person clinician rejection.
3. **Calibration-Free Pinhole Projective Synchronization (`src/sync.py`)**: Aligns unsynchronized side and front cameras without genlock or checkerboards by maximizing depth-coupled correlation $x_s(t+\tau) \propto 1/h_f(t)$ with half-video drift QC.
4. **Uniform 10.0 Hz PCHIP Harmonization & 10-Segment 2D CoM-ZMP Biomechanics (`src/biomechanics.py`)**: Shape-preserving PCHIP resampling onto a strict 10.0 Hz grid ($\Delta t=0.100\text{ s}$), 3.5 Hz zero-phase Butterworth filtering, 10-segment Winter/Dempster 2D kinematic-inertial CoM-ZMP proxies, Hof XCoM Margin of Stability, Halpe-26 foot micro-kinematics, and 180° turning pauses.
5. **HC-Normative W-Score & Dynamics-Based `PI-DVNet-v2` Hybrid (`src/normative_wscore.py`, `src/model_pidvnet_v2.py`)**: Strictly in-fold age/sex/height-adjusted Ridge W-Scores (with standardized covariates) fused with a lightweight 315.4 K-parameter three-stream temporal network (zero-mean dynamics, front-view horizontal-mirror augmentation, dilated ResTCNs, bidirectional 4-head cross-view attention, and physics-gated FiLM) under inner-3-fold nested standardization and 2-parameter Platt calibration.

---

## Quickstart (Zero-Patient-Data Synthetic Verification)

Verify all four computational stages end-to-end on synthetic dual-view Halpe-26 trajectories without any clinical data:

```bash
pip install -r requirements.txt
python verify_synthetic_pipeline.py
```

The smoke test verifies:
- Calibration-free pinhole synchronization (`true lag = +0.200 s`, mixed 30 fps vs. simulated irregular ~9.23 Hz `[3,3,4,3,3,4,2,4]` stream)
- Uniform 10.0 Hz PCHIP resampling, straight-pass segmentation, and 10-segment 2D CoM-ZMP feature extraction
- `PI-DVNet-v2` parameter count (`~315.4 K`), zero-mean input-stream translation invariance (`build_dynamics_invariant_tensors`), CPU inference latency, temporal attention, and three-stream Input × Gradient attribution
- Strictly in-fold HC-normative Ridge W-Score fitting and nested 2-parameter Platt hybrid fusion

---

## Repository Structure

```text
.
├── verify_synthetic_pipeline.py     # End-to-end synthetic verification (zero patient data)
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
├── src/
│   ├── video_io.py                  # Unique-refresh timestamp recovery
│   ├── pose_rtmpose26.py            # Batched YOLOv8m + RTMPose-x (Halpe-26) wrapper
│   ├── tracking.py                  # Continuous-time active-walker isolation
│   ├── sync.py                      # Calibration-free projective synchronization
│   ├── biomechanics.py              # 10.0 Hz PCHIP + 10-segment 2D CoM-ZMP + Halpe-26 metrics
│   ├── normative_wscore.py          # Strictly in-fold Ridge W-Score & nested Platt fusion
│   └── model_pidvnet_v2.py          # Dynamics-based PI-DVNet-v2 & Input x Gradient
└── scripts/
    ├── README.md                    # Data-root configuration & reproduction guide
    ├── helpers/                     # Shared baseline, ablation, and reviewer-audit helper modules
    ├── extract_gait_features.py     # Dual-view 69-feature extraction
    ├── build_dualview_pass_tensors.py # Synchronized 10.0 Hz pass-tensor builder (dualview_pass_tensors_v2.npz)
    ├── train_pidvnet_v2.py          # 5-fold subject-grouped PI-DVNet-v2 training
    ├── strict_nested_cv_audit.py    # Inner-3-fold nested standardization, Platt & NIP audit
    ├── repeated_5x5_nested_cv.py    # 5x5 repeated partition-invariance nested CV
    └── lane_dca_passcount_audit.py  # Single-lane, paired lane shift, equal-footing DCA & pass-count audits
```

> **Note on controlled clinical data dependencies:** Scripts under `scripts/` expect institutional intermediate artifacts generated from raw IRB-governed videos (`$GAIT_DATA_ROOT/derived/video_gait_v2_rtmpose26/{skeletons/, features/pair_sync_audit_v2.csv, features/pass_features_v2.csv, features/session_features_v2.csv, tensors/dualview_pass_tensors_v2.npz}` and clinical metadata under `$GAIT_DATA_ROOT/derived/pd_v1_1/`). See `scripts/README.md` for pipeline order and `verify_synthetic_pipeline.py` for zero-patient-data end-to-end verification.

---

## Data Availability & Ethics Governance

This study was approved by the Medical Ethics Committee of the First Affiliated Hospital of Henan University of Science and Technology (**Project No. 2023-03-K0029; Ref. No. 2023-469; approved June 8, 2023**) and conducted in accordance with the Declaration of Helsinki with written informed consent.

To protect patient privacy, **no raw clinical videos, subject-level skeleton trajectories, or clinical registry tables are included in this repository**. Qualified academic researchers may submit controlled-access requests to the corresponding author (`wangjx@lit.edu.cn`; `wangjxedu@163.com`), subject to institutional data-custodian and Ethics Committee approval (Project No. 2023-03-K0029) and a formal data-use agreement.

---

## License

Released under the [MIT License](LICENSE).
