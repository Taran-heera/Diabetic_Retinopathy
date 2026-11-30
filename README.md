# Diabetic Retinopathy Screening

This repository contains a research prototype for quality-aware, uncertainty-aware and explainable diabetic retinopathy screening. It is not an autonomous medical diagnosis device.

## Dataset status

The verified dataset now contains **38,788 nominal labelled fundus images**:

- 35,126 EyePACS resized training images
- 2,930 local training images
- 366 local validation images
- 366 local test images

The 25,000-image target has been exceeded. The EyePACS download is a resized Kaggle mirror and its dataset license/provenance must be reviewed before publication. The two EyePACS image folders are alternative variants; they are not added together.

The safe expansion path is:

1. Keep APTOS local and held out for external evaluation.
2. Add EyePACS using the official Kaggle CLI after accepting its rules.
3. Add DDR from its official source.
4. Add IDRiD for lesion annotations.
5. Add BRSET/Messidor-2 only after official access approval.

Do not count augmented images as new original images, and do not claim 25,000 images until a manifest verifies them.

## What's new in v2 (RetinaGuard)

- **RetinaGrade-B3 model** (`dr_pipeline/`): EfficientNet-B3 + CBAM attention + GeM pooling with a
  5-class head **and** an ordinal (CORAL) head giving a continuous 0-4 severity index.
- **Train/serve parity**: one preprocessing module (field-of-view crop -> 384 px -> CLAHE) used by
  the trainer and the API.
- **Patient-level splits** (left/right eyes never straddle sets): 32,599 train / 2,989 val /
  2,834 calibration / 366 untouched APTOS test (38,788 verified images, 0 corrupt).
- **Calibration**: temperature scaling, a referable-DR operating threshold at >= 90% sensitivity,
  and **split-conformal prediction sets** (90% coverage) - the UI shows "plausible grades".
- **Multi-doctor workflow**: blind-first reads, 1 or 2 required independent reads (driven by
  triage + conformal set size), automatic consensus, senior adjudication on disagreement,
  AI-vs-human and inter-reader quadratic kappa, append-only audit log.
- **Explainable evidence**: Grad-CAM on the CBAM-refined feature map with compare slider,
  opacity layer, contour view, attention peak and quadrant breakdown.
- **Pathway simulation**: stochastic DES (Poisson arrivals, lognormal service, recapture loop,
  priority queue, dual reads) with an automatic AI-vs-no-AI counterfactual; MATLAB
  `simulation/main_simulation.m` implements the same contract and is called natively via the
  MATLAB Engine API when installed. `build_screening_simulink.m` generates a SimEvents model.
  See [simulation/README.md](simulation/README.md) for MATLAB setup, tests, the
  MATLAB-vs-Python cross-check and the staffing sweep (`run('simulation/run_all.m')`).

## Run locally

```powershell
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.app.main:app --reload --port 8000
cd frontend; npm install; npm run dev       # http://localhost:5173
```

The API automatically uses `models/retinagrade_b3.pt` once training has produced it, and falls
back to the legacy ensemble before that.

## Training on the RTX 4050 (pause / resume)

Uses the CUDA PyTorch build in the system Python (`py -3.12`).

```powershell
.\train_models.ps1 -Background      # start, or resume from the exact batch it stopped at
.\scripts\pause_training.ps1        # graceful pause: checkpoint + exit (or Ctrl+C in a console run)
.\scripts\training_status.ps1       # progress, ETA, per-epoch validation metrics
```

The Training monitor page in the UI shows live progress and has Pause / Resume buttons (local
machine only). Checkpoints are written atomically every 300 optimizer steps, so a power loss
costs at most a few minutes. When the last epoch finishes, calibration runs automatically and
writes `models/retinagrade_b3.pt` and `models/retinagrade_b3_card.json`.

Performance notes for this laptop: plug in the charger (on battery the GPU is capped at ~16 W),
keep `--workers` at 4 (each Windows loader worker maps ~1.9 GB of CUDA DLLs), and do not enable
`channels_last` or `cudnn.benchmark` (both measured ~5x slower for EfficientNet here).

## Dataset download

Revoke any Kaggle token exposed in chat and create a replacement. Configure the Kaggle CLI using its normal user profile; never paste the replacement token into source code.

```powershell
python -m pip install kaggle
python scripts\download_datasets.py --dataset eyepacs
```

The downloader requires explicit dataset selection and does not bypass gated access. After download, use the dataset validation/manifest tooling before training.

## Model results

The latest local three-model ensemble was trained on 2,930 images. Its measured validation results are stored in `ensemble_results/metrics.json`; the current accuracy is not a clinical validation claim. RetinaGrade-B3 is trained on the combined 38k pool; see the model card for held-out results. Expanding the dataset alone does not guarantee higher accuracy: label harmonization, patient-level splits, class balance, calibration and external testing are required.

## Known research gaps

- 25,000+ image manifest and multi-dataset training pool
- Trained quality model
- Genuine model-native Grad-CAM
- IDRiD/FGADR lesion segmentation
- Temperature scaling and conformal coverage validation
- Full patient/database workflow
- Simulink/SimEvents model
