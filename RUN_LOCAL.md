# Running the DR Screening App Locally (Windows)

The app has two parts:

| Part     | Tech              | URL                            |
|----------|-------------------|--------------------------------|
| Backend  | FastAPI + PyTorch | http://127.0.0.1:8000 (docs at `/docs`) |
| Frontend | React + Vite      | http://localhost:5173          |

## Quick start (one command)

From the project folder, do one of the following:

- **Double-click `run.bat`**, or
- in PowerShell, run:

  ```powershell
  .\run.ps1
  ```

The script:

1. Creates `.venv` and installs `backend\requirements.txt` if needed. The first run downloads PyTorch, so it can take several minutes.
2. Uses your installed Node.js. If none is found, it downloads a portable Node.js LTS into `.tools\`, with no admin rights needed.
3. Runs `npm install` in `frontend\` if `node_modules` is missing.
4. Opens two windows, **DR backend** and **DR frontend**, waits for the model to load, then opens the app in your browser.

Options:

```powershell
.\run.ps1 -BackendOnly     # API only
.\run.ps1 -NoBrowser       # don't open the browser
.\run.ps1 -BackendPort 8010 -FrontendPort 5180
```

**To stop the app**, close the two server windows, or press `Ctrl+C` in each one.

If PowerShell says "running scripts is disabled", use `run.bat` instead, or run:
`powershell -ExecutionPolicy Bypass -File .\run.ps1`

## Prerequisites

- Windows 10/11
- Python 3.10+ (tested with 3.12)
- Internet access on the first run, to install packages
- Model weights in the project folder. The backend uses the first match below:
  1. `models\retinagrade_b3.pt`
  2. `ensemble_results\{efficientnet_b3,densenet121,convnext_tiny}.pt`
  3. `drNet_resnet18.pt`

## Manual steps (if you prefer)

**Terminal 1: backend**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

**Terminal 2: frontend**

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Check that it works

- http://127.0.0.1:8000/health should return `"status":"ok"` and the name of the loaded model.
- In the app, upload any image from `test_images\test_images\`. You should get a grade, a triage outcome and a Grad-CAM heatmap. **Download report** should produce a PDF.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` in the backend window | Run `.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt` |
| `/health` shows `"error"` / analyze returns 503 | No model weights were found. See Prerequisites. |
| "Port … is already in use" | The app is already running, or another program is using the port. Close it or pass `-BackendPort` / `-FrontendPort`. |
| Frontend loads but API calls fail | Make sure the backend window is running. If you changed ports, add the frontend URL to the `ALLOWED_ORIGINS` env var. |
| `npm` not found when running manually | Install Node.js LTS from https://nodejs.org, or just use `run.ps1`. |
