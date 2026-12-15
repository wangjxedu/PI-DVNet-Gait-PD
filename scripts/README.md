# Experimental & Audit Scripts

These scripts reproduce the feature extraction, synchronized 10.0 Hz pass-tensor construction (`build_dualview_pass_tensors.py`), `PI-DVNet-v2` training, strict inner-3-fold nested Platt calibration, repeated `5 × 5` nested cross-validation, walkway-specific behavior, equal-footing Decision Curve Analysis (DCA), and straight-pass-only short-input sensitivity audits reported in the manuscript.

## Pipeline Order & Controlled-Data Dependencies

To protect patient privacy under Medical Ethics approval (Project No. `2023-03-K0029`; Ref. No. `2023-469`), raw clinical videos, extracted per-video Halpe-26 skeletons (`skeletons/<subject_id>/<record_id>.npz`), and institutional clinical registry CSVs (`derived/pd_v1_1/`) are **not** distributed in this repository. With authorized institutional data mounted under `$GAIT_DATA_ROOT`, the full pipeline runs in order:

1. `extract_gait_features.py` → generates `features/{pair_sync_audit_v2.csv, pass_features_v2.csv, session_features_v2.csv}`
2. `build_dualview_pass_tensors.py` → generates `tensors/{dualview_pass_tensors_v2.npz, pass_tensor_meta_v2.csv}`
3. `train_pidvnet_v2.py` → trains standalone `PI-DVNet-v2`
4. `strict_nested_cv_audit.py` → runs 5-fold outer × 3-fold inner nested hybrid fusion, Platt calibration, and fold-matched NIP audit
5. `repeated_5x5_nested_cv.py` & `lane_dca_passcount_audit.py` → run partition-invariance, single-lane, equal-footing DCA, and straight-pass-only sensitivity audits

## Configuration

All scripts read the institutional data directory from the environment variable `GAIT_DATA_ROOT` (default: `./data`):

```bash
export GAIT_DATA_ROOT=/path/to/your/derived_data
export GAIT_MODEL_DIR=/path/to/rtmpose26_onnx_models
```

For quick environment verification without institutional data, run `python verify_synthetic_pipeline.py` from the repository root.
