# Experimental & Audit Scripts

These scripts reproduce the feature extraction, `PI-DVNet-v2` training, strict inner-3-fold nested Platt calibration, repeated `5 × 5` nested cross-validation, single-lane invariance, equal-footing Decision Curve Analysis (DCA), and pass-count sensitivity audits reported in the manuscript.

## Configuration

All scripts read the institutional data directory from the environment variable `GAIT_DATA_ROOT` (default: `./data`):

```bash
export GAIT_DATA_ROOT=/path/to/your/derived_data
export GAIT_MODEL_DIR=/path/to/rtmpose26_onnx_models
```

For quick environment verification without institutional data, run `python verify_synthetic_pipeline.py` from the repository root.
