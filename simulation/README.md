# MATLAB / Simulink: screening-pathway simulation

These files model a DR screening clinic: patients arrive, photos are taken (retaken if
ungradable), the AI triages, and doctors read the flagged cases. The model answers questions
like *how many graders do we need?* and *how much doctor time does the AI save?*

The same model also exists in Python (`backend/app/simulation.py`). The web app uses the
Python version, or calls this MATLAB version when MATLAB is installed.

## Files

| File | What it does |
|---|---|
| `main_simulation.m` | The simulator. Needs base MATLAB only; also runs in GNU Octave 7+. |
| `default_parameters.m` | Default clinic settings (arrivals, cameras, graders, timings, rates). |
| `load_model_rates.m` | Reads the trained model's card and works out the real referral, urgent and dual-read rates. |
| `build_screening_simulink.m` | Builds a SimEvents diagram of the pathway, including the photo-retake loop, second reads and audit sampling. Without SimEvents it builds a plain Simulink model instead. |
| `sim_kpis.m` | Helper used by the fallback Simulink model. |
| `cross_validate.m` | Checks that MATLAB and Python give the same results, comparing averages over 200 seeds. |
| `sweep_staffing.m` | Grader wait vs. patient load for 1–3 graders, with and without AI. Writes a CSV and a chart to `results/`. |
| `tests/test_main_simulation.m` | 10 unit tests. |
| `run_all.m` | Runs all of the above in order. |
| `reference/python_reference.json` | Python results the cross-check compares against. |

## Setup (one time)

1. Install **MATLAB R2020b or newer** with **Simulink** and **SimEvents**. A university
   campus licence usually includes all three. Base MATLAB alone is enough for everything
   except the diagram.
2. Optional, so the web app can call MATLAB directly. In a terminal in the project folder:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install "matlabengine==<your MATLAB version>.*"
   # e.g. R2024b -> matlabengine==24.2.*
   ```
   Restart the backend. The Simulation page should now say "MATLAB Engine detected".
   To reuse a MATLAB window that is already open, run `matlab.engine.shareEngine` inside it.

## Run

In MATLAB, with the project folder as the current folder:

```matlab
run('simulation/run_all.m')
```

It prints, in order:
1. unit test results
2. the MATLAB-vs-Python cross-check (should end with `PASS`)
3. the rates taken from the trained model
4. the staffing sweep table and chart (`simulation/results/`)
5. builds and runs `simulation/dr_screening_pathway.slx`

Individual pieces:

```matlab
addpath simulation
r = main_simulation(struct('patientsPerHour', 20, 'specialists', 2))
r = main_simulation(struct(), load_model_rates())          % with the trained model's rates
build_screening_simulink(struct(), 'UseModelRates', true)  % open the diagram
sweep_staffing('Graders', 1:4, 'Seeds', 100)
```

If you retrain the model or change the Python simulator, regenerate the reference first:

```powershell
.\.venv\Scripts\python.exe scripts\sim_reference.py
```

## Rates taken from RetinaGrade-B3 (validation set)

| Rate | Value | Meaning |
|---|---|---|
| Referral | 36.1% | Share of patients the AI sends to a doctor at the calibrated threshold |
| Urgent | 5.4% | Share predicted Severe NPDR or Proliferative DR |
| Dual read | 31% | Share of AI outputs with more than one plausible grade |

The referral rate is higher than the 22% default. This is because the safety threshold is
tuned for about 90% sensitivity, which trades extra referrals for fewer missed cases. The
simulation shows what that costs in doctor time.

## Status and limits

- **Tested in GNU Octave 11.3** (1 Dec 2026): all 10 unit checks pass, and all 40
  MATLAB-vs-Python comparisons agree (5 scenarios × 8 KPIs over 200 seeds; every
  difference is within normal random variation, |z| ≤ 2.3). `sweep_staffing.m` also runs in
  Octave and produced `results/staffing_sweep.png`. Re-run everything without MATLAB:
  ```powershell
  .\scripts\run_octave_sim.ps1
  ```
- **Needs real MATLAB:** the Simulink/SimEvents diagram (Octave has no Simulink) and the
  `matlab.unittest` suite (`run_octave_checks.m` runs the same 10 checks in Octave).
- SimEvents block parameter names change between releases. The builder skips any name the
  installed version doesn't know and prints `Skipped ...` instead of failing; check for
  these lines.
- In the Simulink diagram, second reads are queued one after the other. In
  `main_simulation` both reads are queued at once. Use `main_simulation` for the headline
  numbers and the diagram for visualising the flow.
- Timings (photo 2 min, doctor read 4 min) are placeholders until measured in a real clinic.
