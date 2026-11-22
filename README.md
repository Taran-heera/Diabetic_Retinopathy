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

## Run locally

```powershell
python -m pip install -r backend\requirements.txt
python scripts\check_gpu.py
python -m uvicorn backend.app.main:app --reload --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Simulation

The Simulation workspace is wired to `POST /api/v1/simulation/run` and runs a
deterministic Python implementation of the same queue contract as
`simulation/main_simulation.m`. Each run accepts a reproducible random seed and
reports throughput, completion time, specialist wait, resource utilization and
the estimated bottleneck.

MATLAB and Simulink are optional integrations. This repository includes
`simulation/build_screening_simulink.m`, which creates the orchestration shell
when run inside MATLAB/Simulink. A licensed MATLAB installation and the
Simulink/SimEvents toolboxes are required to execute a native model; the web
application reports when they are unavailable and uses the Python fallback.

## Dataset download

Revoke any Kaggle token exposed in chat and create a replacement. Configure the Kaggle CLI using its normal user profile; never paste the replacement token into source code.

```powershell
python -m pip install kaggle
python scripts\download_datasets.py --dataset eyepacs
```

The downloader requires explicit dataset selection and does not bypass gated access. After download, use the dataset validation/manifest tooling before training.

## Model results

The latest local three-model ensemble was trained on 2,930 images. Its measured validation results are stored in `ensemble_results/metrics.json`; the current accuracy is not a clinical validation claim. The new 35,126-image EyePACS pool has not yet been retrained or evaluated. Expanding the dataset alone does not guarantee higher accuracy: label harmonization, patient-level splits, class balance, calibration and external testing are required.

## Known research gaps

- 25,000+ image manifest and multi-dataset training pool
- Trained quality model
- Genuine model-native Grad-CAM
- IDRiD/FGADR lesion segmentation
- Temperature scaling and conformal coverage validation
- Full patient/database workflow
- Simulink/SimEvents model
