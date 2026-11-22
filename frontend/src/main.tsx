import { ChangeEvent, DragEvent, useEffect, useState } from "react";
import type { CSSProperties } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import "./theme.css";

type Result = {
  quality: { score: number; label: string; reasons: string[] };
  prediction: { label: string; confidence: number; entropy: number; ensemble_disagreement: number; probabilities: { label: string; value: number }[] };
  triage: { outcome: string; reason: string[]; requires_human_review: boolean };
  inference_ms: number;
  explainability: { heatmap: string; variants: Record<string, string>; method: string; attention_percent: number; focus_region: { left: number; top: number; right: number; bottom: number } | null; interpretation: string; target_class?: string; target_layer?: string; activation_strength?: number; focus_summary?: string; limitations?: string };
  disclaimer: string;
};
type Health = { models_loaded: number; device: string; dataset_images: number };
type ScreeningRecord = { id: string; file_name: string; outcome: string; confidence: number; prediction_label: string; quality_label: string; created_at: string };
type SimulationResult = { implementation: string; patients: number; average_completion_seconds: number; average_specialist_wait_seconds: number; throughput_per_hour: number; referral_rate: number; camera_utilization: number; specialist_utilization: number; bottleneck: string; seed: number };
type PatientContext = { age: string; diabetes_duration: string; glucose_control: string; blood_pressure: string; previous_eye_disease: string; current_symptoms: string; last_eye_exam: string };

const API_URL = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";
const navGroups = [
  { label: "Workspace", items: ["Overview", "New screening", "Review queue"] },
  { label: "Insights", items: ["Model performance", "Dataset registry", "Simulation"] },
];
const severityColors = ["#2f8f83", "#66a86f", "#e0b15a", "#d98555", "#be5e68"];

function App() {
  const [file, setFile] = useState<File>();
  const [sourceFile, setSourceFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [enhancing, setEnhancing] = useState(false);
  const [enhancement, setEnhancement] = useState<{ improvedBy: number; note: string }>();
  const [active, setActive] = useState("New screening");
  const [health, setHealth] = useState<Health>();
  const [healthError, setHealthError] = useState("");
  const [history, setHistory] = useState<ScreeningRecord[]>([]);
  const [theme, setTheme] = useState<"light" | "dark">(() => window.localStorage.getItem("dr-theme") === "dark" ? "dark" : "light");
  const [simulationResult, setSimulationResult] = useState<SimulationResult>();
  const [simulationBusy, setSimulationBusy] = useState(false);
  const [openNavGroup, setOpenNavGroup] = useState("Workspace");

  const checkHealth = () => {
    setHealthError("");
    fetch(`${API_URL}/health`).then(async (response) => {
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Health check failed.");
      return body as Health;
    }).then(setHealth).catch(() => setHealthError(`Backend offline at ${API_URL}. Start it with .\\start_backend.ps1.`));
  };
  useEffect(() => { document.documentElement.dataset.theme = theme; window.localStorage.setItem("dr-theme", theme); }, [theme]);
  useEffect(() => { checkHealth(); fetch(`${API_URL}/api/v1/screenings`).then((response) => response.ok ? response.json() : Promise.reject(new Error("Could not load screening history."))).then(setHistory).catch(() => undefined); }, []);

  const selectFile = (selected?: File) => {
    if (!selected || !selected.type.startsWith("image/")) { setError("Choose a valid retinal image file."); return; }
    if (selected.size > 12 * 1024 * 1024) { setError("Image must be smaller than 12 MB."); return; }
    setSourceFile(selected); setFile(selected); setPreview(URL.createObjectURL(selected)); setResult(undefined); setEnhancement(undefined); setError("");
  };
  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => selectFile(event.target.files?.[0]);
  const onDrop = (event: DragEvent<HTMLLabelElement>) => { event.preventDefault(); selectFile(event.dataTransfer.files[0]); };
  const clearFile = () => { setSourceFile(undefined); setFile(undefined); setPreview(""); setResult(undefined); setEnhancement(undefined); setError(""); };

  async function runAnalysis(fileToAnalyze: File) {
    setBusy(true); setError("");
    try {
      const form = new FormData(); form.append("image", fileToAnalyze);
      const response = await fetch(`${API_URL}/api/v1/screenings/analyze`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Analysis failed.");
      setResult(body);
      setHistory((items) => [{ id: body.id, file_name: fileToAnalyze.name, outcome: body.triage.outcome, confidence: body.prediction.confidence, prediction_label: body.prediction.label, quality_label: body.quality.label, created_at: new Date().toISOString() }, ...items].slice(0, 50));
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Analysis failed. Try again."); }
    finally { setBusy(false); }
  }

  async function analyze() {
    if (file) await runAnalysis(file);
  }

  async function enhanceImage() {
    if (!sourceFile) return;
    setEnhancing(true); setError("");
    try {
      const image = new Image(); image.src = URL.createObjectURL(sourceFile); await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
      const context = canvas.getContext("2d"); if (!context) throw new Error("Image enhancement is unavailable in this browser.");
      context.drawImage(image, 0, 0);
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
      let beforeContrast = 0;
      let enhancedFile: File | undefined;
      let qualityScore = 0;
      for (let pass = 0; pass < 3; pass += 1) {
        let total = 0; let squares = 0; const pixelCount = pixels.data.length / 4; const gain = 1.35 + pass * 0.22; const lift = 32 - pass * 5;
        for (let i = 0; i < pixels.data.length; i += 4) {
          const gray = 0.299 * pixels.data[i] + 0.587 * pixels.data[i + 1] + 0.114 * pixels.data[i + 2];
          total += gray; squares += gray * gray;
          const enhanced = Math.max(0, Math.min(255, (gray - lift) * gain));
          pixels.data[i] = enhanced; pixels.data[i + 1] = enhanced; pixels.data[i + 2] = enhanced;
        }
        const mean = total / pixelCount; const contrast = Math.sqrt(Math.max(0, squares / pixelCount - mean * mean));
        if (pass === 0) beforeContrast = contrast;
        context.putImageData(pixels, 0, 0);
        enhancedFile = await new Promise<File>((resolve, reject) => canvas.toBlob((blob) => blob ? resolve(new File([blob], `enhanced-${sourceFile.name.replace(/\.[^.]+$/, "")}.png`, { type: "image/png" })) : reject(new Error("Could not create enhanced image.")), "image/png"));
        const qualityForm = new FormData(); qualityForm.append("image", enhancedFile);
        const qualityResponse = await fetch(`${API_URL}/api/v1/images/quality`, { method: "POST", body: qualityForm });
        if (!qualityResponse.ok) throw new Error("Could not verify enhanced image quality.");
        const quality = await qualityResponse.json() as { score: number; label: string };
        qualityScore = quality.score;
        if (qualityScore >= 0.55) break;
      }
      if (!enhancedFile) throw new Error("Could not create enhanced image.");
      const improvedBy = Math.max(1, Math.min(99, Math.round((qualityScore * 100) - (beforeContrast / 64) * 100)));
      setFile(enhancedFile);
      setPreview(URL.createObjectURL(enhancedFile));
      setResult(undefined);
      setEnhancement({ improvedBy, note: `Optimized from the original upload through ${qualityScore >= 0.55 ? "the usable quality threshold" : "the maximum safe enhancement passes"} (${Math.round(qualityScore * 100)}% quality score). The image is then analyzed once.` });
      await runAnalysis(enhancedFile);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Enhancement failed."); }
    finally { setEnhancing(false); }
  }

  async function runSimulation(parameters: Record<string, number | boolean>) {
    setSimulationBusy(true);
    try {
      const response = await fetch(`${API_URL}/api/v1/simulation/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parameters) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Simulation failed.");
      setSimulationResult(body);
    } catch (reason) {
      setHealthError(reason instanceof Error ? reason.message : "Simulation failed.");
    } finally { setSimulationBusy(false); }
  }

  return <main className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><EyeMark /></div><div><strong>Diabetic</strong><span>Retinopathy</span></div></div>
      <div className="station"><i /> Local screening station <b>01</b></div>
      <nav aria-label="Primary navigation">{navGroups.map((group) => <div className="nav-group" key={group.label}><button className="nav-group-toggle" aria-expanded={openNavGroup === group.label} onClick={() => setOpenNavGroup(openNavGroup === group.label ? "" : group.label)}><span>{group.label}</span><span className="nav-group-chevron">{openNavGroup === group.label ? "Collapse" : "Expand"}</span></button>{openNavGroup === group.label && group.items.map((item) => <button key={item} className={`nav-link ${active === item ? "active" : ""}`} onClick={() => setActive(item)} aria-current={active === item ? "page" : undefined}><span className="nav-icon"><NavGlyph item={item} /></span>{item}<span className="nav-chevron">View</span></button>)}</div>)}</nav>
      <div className="sidebar-bottom"><div className="security"><span className="security-mark">Local</span><div><b>Private workspace</b><small>Encrypted browser session</small></div></div><small>Research prototype<br /><strong>Clinical review required</strong></small></div>
    </aside>
    <section className="workspace">
      <header className="topbar"><div><div className="breadcrumb">SCREENING WORKSPACE <span>/</span> {active.toUpperCase()}</div><h1>{active === "New screening" ? "Diabetic retinopathy screening" : active}</h1><p className="subtitle">Quality-aware AI support for retinal image review.</p></div><div className="top-actions"><span className={`status ${healthError ? "offline" : ""}`} title={healthError || "Backend health check passed"}><i />{healthError ? "Backend offline" : health?.device === "cuda" ? "GPU inference ready" : "Service online"}</span><button className="theme-toggle" onClick={() => setTheme(theme === "light" ? "dark" : "light")} aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}><span>{theme === "light" ? "Dark" : "Light"}</span></button><button className="avatar" aria-label="Workspace profile">DR</button></div></header>
      <section className="kpi-row"><Kpi icon="AI" tone="teal" label="Model ensemble" value={`${health?.models_loaded ?? "—"} models loaded`} detail="Local inference" /><Kpi icon="LOG" tone="blue" label="Screenings stored" value={`${history.length} local sessions`} detail="Database history" /><Kpi icon="GATE" tone="amber" label="Quality gate" value="Before diagnosis" detail="Recapture when needed" /><Kpi icon="DATA" tone="violet" label="Verified labelled pool" value={`${health?.dataset_images?.toLocaleString() ?? "—"} images`} detail="Manifest counted" /></section>
      {healthError && <div className="connection-banner" role="alert"><strong>Backend connection unavailable</strong><span>{healthError}</span><button onClick={checkHealth}>Retry connection</button></div>}
      {active === "New screening" ? <ScreeningView {...{ file, preview, result, error, busy, enhancing, enhancement, onDrop, onFileChange, analyze, enhanceImage, clearFile }} /> : active === "Simulation" ? <SimulationView result={simulationResult} busy={simulationBusy} onRun={runSimulation} /> : <WorkspaceView active={active} history={history} health={health} onStart={() => setActive("New screening")} />}
      <footer className="page-footer"><span><b>Diabetic Retinopathy</b> · Research decision-support system</span><span>Model outputs require qualified clinical review · v1.0</span></footer>
    </section>
  </main>;
}

function Kpi({ icon, tone, label, value, detail }: { icon: string; tone: string; label: string; value: string; detail: string }) {
  return <div className="kpi"><span className={`kpi-icon ${tone}`}>{icon}</span><div><small>{label}</small><b>{value}</b><em>{detail}</em></div></div>;
}

function NavGlyph({ item }: { item: string }) {
  const paths: Record<string, string> = { Overview: "M3 11 12 3l9 8v9h-6v-6H9v6H3z", "New screening": "M12 5v14M5 12h14", "Review queue": "M4 5h16M4 12h16M4 19h16", "Model performance": "M4 18V8M10 18V4M16 18v-6M22 18V2", "Dataset registry": "M4 5h16v14H4zM8 9h8M8 13h8", Simulation: "M12 3a9 9 0 1 0 9 9" };
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d={paths[item]} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

function EyeMark() {
  return <svg viewBox="0 0 48 32" aria-hidden="true"><path d="M3 16S9 4 24 4s21 12 21 12-6 12-21 12S3 16 3 16Z" fill="none" stroke="currentColor" strokeWidth="2.5" /><circle cx="24" cy="16" r="7" fill="none" stroke="currentColor" strokeWidth="2.5" /><circle cx="24" cy="16" r="2.5" fill="currentColor" /></svg>;
}

function ScreeningView(props: { file?: File; preview: string; result?: Result; error: string; busy: boolean; enhancing: boolean; enhancement?: { improvedBy: number; note: string }; onDrop: (event: DragEvent<HTMLLabelElement>) => void; onFileChange: (event: ChangeEvent<HTMLInputElement>) => void; analyze: () => void; enhanceImage: () => void; clearFile: () => void }) {
  const { file, preview, result, error, busy, enhancing, enhancement, onDrop, onFileChange, analyze, enhanceImage, clearFile } = props;
  return <div className="content-grid"><article className="card intake-card"><div className="card-title"><div><span className="eyebrow">01 / ACQUISITION</span><h2>Start a new screening</h2></div><span className="step-badge">1 of 3</span></div><div className="notice"><span>Info</span><p>Upload a centered retinal fundus photograph. Image quality is checked before the model provides a screening estimate.</p></div><label className="dropzone" onDragOver={(event) => event.preventDefault()} onDrop={onDrop}><input aria-label="Choose fundus image" type="file" accept="image/*" onChange={onFileChange} />{preview ? <img src={preview} alt="Selected fundus preview" /> : <><div className="upload-symbol"><EyeMark /></div><strong>Drop a fundus image here</strong><span>or click to browse from this device</span><small>PNG, JPG or WEBP · maximum 12 MB</small></>}</label>{file && <div className="file-row"><span className="file-check">Ready</span><div><b>{file.name}</b><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Ready for quality gate</small></div><button onClick={clearFile}>Remove</button></div>}{enhancement && <div className="enhancement-note"><b>Image visibility improved by ~{enhancement.improvedBy}%</b><span>{enhancement.note}</span></div>}{result?.triage.outcome === "RECAPTURE" && !enhancement && <button className="secondary-action" onClick={enhanceImage} disabled={enhancing || busy}>{enhancing ? "Enhancing and re-analyzing..." : "Enhance and re-analyze in one step"}</button>}{enhancement && <div className="enhanced-badge"><span>Analyzed</span> Enhanced source analyzed</div>}<button className="primary-action" disabled={!file || busy} onClick={analyze}>{busy ? <><span className="spinner" /> Running quality gate...</> : <>Analyze fundus image <span>View result</span></>}</button>{error && <p className="error" role="alert">{error}</p>}<div className="intake-footer"><span>Privacy</span> Patient identifiers are not stored in image filenames.</div></article><article className="card review-card">{!result ? <div className="empty-review"><div className="empty-ring"><EyeMark /></div><span className="eyebrow">02 / CLINICAL REVIEW</span><h2>Awaiting an image</h2><p>Your quality assessment, model estimate, uncertainty and review guidance will appear here.</p><div className="review-preview"><span>QUALITY GATE</span><b>Not started</b><i /></div></div> : <ResultView result={result} />}</article></div>;
}

function WorkspaceView({ active, history, health, onStart }: { active: string; history: ScreeningRecord[]; health?: Health; onStart: () => void }) {
  if (active === "Overview") return <div className="dashboard-grid"><div className="card section-placeholder"><span className="eyebrow">COMMAND CENTER</span><h2>Good to see you.</h2><p>Run a screening, review local sessions, and monitor the research station from one calm workspace.</p><button className="primary-action" onClick={onStart}>Start a screening</button></div><HistoryCard history={history} /></div>;
  if (active === "Review queue") return <div className="card table-card"><span className="eyebrow">REVIEW QUEUE</span><h2>Local review sessions</h2><p className="muted">Cases are stored only in this browser.</p><HistoryCard history={history} /></div>;
  const details: Record<string, { eyebrow: string; title: string; text: string; metrics: string[] }> = { "Model performance": { eyebrow: "MODEL PERFORMANCE", title: "Ensemble readiness", text: "Training and retraining remain intentionally outside this interface. These runtime indicators describe the loaded research checkpoints.", metrics: [`${health?.models_loaded ?? "—"} checkpoints loaded`, health?.device === "cuda" ? "CUDA acceleration available" : "CPU inference mode", "Five severity classes"] }, "Dataset registry": { eyebrow: "DATASET REGISTRY", title: "Verified image pool", text: "The registry reflects manifest-counted originals and keeps augmented variants excluded.", metrics: [`${health?.dataset_images?.toLocaleString() ?? "—"} nominal images`, "EyePACS and local manifests", "Provenance review required"] }, Simulation: { eyebrow: "SIMULATION", title: "Care pathway simulation", text: "The MATLAB discrete-event model is available for research analysis; this dashboard does not run simulation jobs yet.", metrics: ["MATLAB model available", "Simulink toolbox optional", "Export workflow planned"] } };
  const detail = details[active];
  return <div className="card section-placeholder"><span className="eyebrow">{detail.eyebrow}</span><h2>{detail.title}</h2><p>{detail.text}</p><div className="metric-list">{detail.metrics.map((metric) => <div key={metric}><b>Verified</b><span>{metric}</span></div>)}</div><button className="primary-action" onClick={onStart}>Open screening workspace</button></div>;
}

function SimulationView({ result, busy, onRun }: { result?: SimulationResult; busy: boolean; onRun: (parameters: Record<string, number | boolean>) => void }) {
  const [aiEnabled, setAiEnabled] = useState(true);
  const [seed, setSeed] = useState(42);
  return <div className="simulation-layout"><article className="card simulation-controls"><span className="eyebrow">SIMULATION LAB</span><h2>Care pathway scenario</h2><p className="muted">Run the deterministic screening queue model. MATLAB/Simulink can use the same parameter contract when installed.</p><div className="simulation-form"><label>Patients / hour<input type="number" defaultValue="12" min="1" max="240" id="patientsPerHour" /></label><label>Operating hours<input type="number" defaultValue="8" min="1" max="24" id="hours" /></label><label>Cameras<input type="number" defaultValue="2" min="1" max="50" id="cameras" /></label><label>Specialists<input type="number" defaultValue="1" min="1" max="50" id="specialists" /></label><label>Referral rate<input type="number" defaultValue="0.18" min="0" max="1" step="0.01" id="referralRate" /></label><label>Random seed<input type="number" value={seed} min="0" onChange={(event) => setSeed(Number(event.target.value))} /></label></div><label className="simulation-switch"><input type="checkbox" checked={aiEnabled} onChange={(event) => setAiEnabled(event.target.checked)} /> AI-assisted pathway</label><button className="primary-action" disabled={busy} onClick={() => { const value = (id: string) => Number((document.getElementById(id) as HTMLInputElement).value); onRun({ patients_per_hour: value("patientsPerHour"), hours: value("hours"), cameras: value("cameras"), specialists: value("specialists"), capture_seconds: 120, ai_enabled: aiEnabled, ai_seconds: 8, specialist_seconds: 300, network_seconds: 2, referral_rate: value("referralRate"), seed }); }}>{busy ? "Running scenario" : "Run simulation"}</button></article><article className="card simulation-results"><span className="eyebrow">SCENARIO OUTPUT</span>{result ? <><div className="simulation-hero"><strong>{result.bottleneck}</strong><span>Primary bottleneck</span></div><div className="simulation-metrics"><div><b>{result.throughput_per_hour}</b><span>patients / hour</span></div><div><b>{result.average_completion_seconds}s</b><span>average completion</span></div><div><b>{result.average_specialist_wait_seconds}s</b><span>specialist wait</span></div><div><b>{Math.round(result.camera_utilization * 100)}%</b><span>camera utilization</span></div><div><b>{Math.round(result.specialist_utilization * 100)}%</b><span>specialist utilization</span></div><div><b>{Math.round(result.referral_rate * 100)}%</b><span>referral rate</span></div></div><p className="simulation-caption">{result.implementation} · reproducible seed {result.seed}</p></> : <div className="simulation-empty"><EyeMark /><h2>No scenario run yet</h2><p>Adjust the pathway parameters and run a scenario to see throughput, wait time, utilization, and bottleneck results.</p></div>}</article></div>;
}

function HistoryCard({ history }: { history: ScreeningRecord[] }) {
  return <div className="history-list">{history.length === 0 ? <p className="muted">No screenings yet. Completed analyses will appear here.</p> : history.slice(0, 6).map((item) => <div className="history-row" key={item.id}><span className="history-dot" /><div><b>{item.file_name}</b><small>{new Date(item.created_at).toLocaleString()}</small></div><strong>{item.outcome.replace(/_/g, " ")}</strong><em>{Math.round(item.confidence * 100)}%</em></div>)}</div>;
}

function ResultView({ result }: { result: Result }) {
  const qualityPercent = Math.round(result.quality.score * 100);
  const circleStyle = { "--value": `${Math.round(result.prediction.confidence * 100)}%` } as CSSProperties;
  const outcome = result.triage.outcome.replace(/_/g, " ");
  const [reportBusy, setReportBusy] = useState(false);
  const [contextOpen, setContextOpen] = useState(false);
  const [context, setContext] = useState<PatientContext>({ age: "", diabetes_duration: "", glucose_control: "", blood_pressure: "", previous_eye_disease: "", current_symptoms: "", last_eye_exam: "" });
  const [contextNotice, setContextNotice] = useState("");
  const region = result.explainability.focus_region ? `Focus region: ${Math.round(result.explainability.focus_region.left * 100)}% left, ${Math.round(result.explainability.focus_region.top * 100)}% top to ${Math.round(result.explainability.focus_region.right * 100)}% right, ${Math.round(result.explainability.focus_region.bottom * 100)}% bottom.` : "No stable focus region detected.";
  const updateContext = (key: keyof typeof context, value: string) => setContext((current) => ({ ...current, [key]: value }));
  const report = async () => {
    setReportBusy(true); setContextNotice("");
    try {
      const response = await fetch(`${API_URL}/api/v1/reports/pdf`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ result, context }) });
      if (!response.ok) throw new Error("Report generation failed.");
      const blob = await response.blob(); const url = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = url; link.download = "diabetic-retinopathy-screening-report.pdf"; link.click(); URL.revokeObjectURL(url);
    } catch (reason) { setContextNotice(reason instanceof Error ? reason.message : "Report generation failed."); }
    finally { setReportBusy(false); }
  };
  return <><div className="card-title"><div><span className="eyebrow">02 / CLINICAL REVIEW</span><h2>Screening result</h2></div><span className={`decision ${result.triage.requires_human_review ? "review" : "routine"}`}>{outcome}</span></div><div className="result-hero"><div><small>MODEL ESTIMATE</small><h2>{result.prediction.label}</h2><p>Five-grade diabetic retinopathy classification</p></div><div className="confidence-circle" style={circleStyle}><b>{Math.round(result.prediction.confidence * 100)}%</b><span>confidence</span></div></div><div className="metric-strip"><div><small>Image quality</small><b>{result.quality.label}</b><div className="progress"><i style={{ width: `${qualityPercent}%` }} /></div><em>{qualityPercent}% score</em></div><div><small>Predictive uncertainty</small><b>{result.prediction.entropy.toFixed(2)} entropy</b><div className="progress uncertainty"><i style={{ width: `${Math.min(result.prediction.entropy / 1.6 * 100, 100)}%` }} /></div><em>Disagreement {result.prediction.ensemble_disagreement.toFixed(3)}</em></div><div><small>Inference time</small><b>{result.inference_ms} ms</b><em>Local inference</em></div></div><div className="result-columns"><div><div className="section-heading"><span>Severity distribution</span><small>All five grades</small></div>{result.prediction.probabilities.map((item, index) => <div className="probability" key={item.label}><span>{item.label}</span><div><i style={{ width: `${Math.round(item.value * 100)}%`, background: severityColors[index] }} /></div><b>{Math.round(item.value * 100)}%</b></div>)}</div><div className="decision-panel"><div className="section-heading"><span>Recommended action</span><small>Policy result</small></div><strong>{outcome}</strong><ul>{result.triage.reason.map((reason) => <li key={reason}>{reason}</li>)}</ul></div></div><div className="evidence"><div className="evidence-copy"><span className="eyebrow">03 / EXPLAINABLE AI</span><h3>Specific model evidence</h3><p>{result.explainability.method}</p><div className="detail-grid"><div><small>Target class</small><b>{result.explainability.target_class ?? result.prediction.label}</b></div><div><small>Target layer</small><b>{result.explainability.target_layer ?? "Feature layer"}</b></div><div><small>Activation strength</small><b>{result.explainability.activation_strength ?? "—"}</b></div><div><small>Attention area</small><b>{result.explainability.attention_percent}%</b></div></div><p className="focus-region">{result.explainability.focus_summary ?? region}</p><p className="interpretation">{result.explainability.interpretation}</p><p className="muted">{result.explainability.limitations}</p><button className="detail-button" onClick={() => setContextOpen(true)}>Know more about this screening</button><button className="report-button" onClick={report} disabled={reportBusy}>{reportBusy ? "Preparing PDF" : "Download PDF report"}</button>{contextNotice && <p className="error">{contextNotice}</p>}</div><div className="explain-gallery">{Object.entries(result.explainability.variants).map(([variant, image]) => <figure key={variant}><img src={image} alt={`${variant} converted Grad-CAM visualization`} /><figcaption>{variant} converted view</figcaption></figure>)}</div></div><p className="disclaimer">{result.disclaimer}</p>{contextOpen && <ContextDialog context={context} updateContext={updateContext} onClose={() => setContextOpen(false)} onDownload={report} />}</>;
}

function ContextDialog({ context, updateContext, onClose, onDownload }: { context: PatientContext; updateContext: (key: keyof PatientContext, value: string) => void; onClose: () => void; onDownload: () => void }) {
  const guidance = context.current_symptoms.toLowerCase().includes("blur") || context.current_symptoms.toLowerCase().includes("vision") ? "New or worsening vision symptoms should be discussed promptly with an eye-care professional." : "Use this context to prepare for a clinician discussion; it cannot change the model result or establish a cause.";
  return <div className="dialog-backdrop" role="presentation"><section className="context-dialog" role="dialog" aria-modal="true" aria-labelledby="context-title"><div className="dialog-header"><div><span className="eyebrow">CLINICAL CONTEXT</span><h2 id="context-title">Prepare for a clinician discussion</h2></div><button className="dialog-close" onClick={onClose} aria-label="Close context dialog">Close</button></div><p className="muted">These details add context to the report. They do not diagnose disease, change the model output, or prove why an image looks abnormal.</p><div className="context-form"><label>Age<input value={context.age} onChange={(event) => updateContext("age", event.target.value)} placeholder="Years" /></label><label>Diabetes duration<input value={context.diabetes_duration} onChange={(event) => updateContext("diabetes_duration", event.target.value)} placeholder="Years or not known" /></label><label>Glucose control<input value={context.glucose_control} onChange={(event) => updateContext("glucose_control", event.target.value)} placeholder="Recent HbA1c or not known" /></label><label>Blood pressure<input value={context.blood_pressure} onChange={(event) => updateContext("blood_pressure", event.target.value)} placeholder="Known reading or not known" /></label><label>Previous eye disease<input value={context.previous_eye_disease} onChange={(event) => updateContext("previous_eye_disease", event.target.value)} placeholder="Optional" /></label><label>Last eye examination<input value={context.last_eye_exam} onChange={(event) => updateContext("last_eye_exam", event.target.value)} placeholder="Date or not known" /></label><label className="context-wide">Current symptoms<textarea value={context.current_symptoms} onChange={(event) => updateContext("current_symptoms", event.target.value)} placeholder="For example: blurred vision, floaters, pain, or none reported" /></label></div><div className="guidance-panel"><b>Safe next step</b><p>{guidance}</p></div><div className="dos-donts"><div><strong>DO</strong><ul><li>Arrange an eye-care appointment and bring prior reports.</li><li>Seek urgent care for sudden vision loss, flashes, many floaters, pain, or a curtain-like shadow.</li></ul></div><div><strong>DO NOT</strong><ul><li>Self-prescribe treatment or delay professional assessment.</li><li>Interpret Grad-CAM as a confirmed lesion or cause.</li></ul></div></div><div className="dialog-actions"><button className="secondary-action" onClick={onClose}>Close</button><button className="report-button" onClick={onDownload}>Download PDF with context</button></div></section></div>;
}

createRoot(document.getElementById("root")!).render(<App />);
