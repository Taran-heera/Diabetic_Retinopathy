import { ChangeEvent, DragEvent, useEffect, useMemo, useState } from "react";
import { api, canAdjudicate, CaseDetail, CaseSummary, GRADES, isTrainee, pct, Quality, ScreeningResult, Stats, statusMeta, timeAgo, TrainingStatus } from "./api";
import { useApp } from "./context";
import { AiResult, EvidenceViewer, ExplainCopy, QualityCard } from "./evidence";
import { BarChart, Card, CountUp, Empty, GradeChip, Icon, OutcomeBadge, Progress, Segmented, Stat, StatusBadge } from "./ui";
import { Fundoscope } from "./fx";

const download = (blob: Blob, name: string) => { const url = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000); };

/* ================================================================== OVERVIEW */
export function Overview() {
  const { reviewer, navigate } = useApp();
  const [stats, setStats] = useState<Stats>();
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [training, setTraining] = useState<TrainingStatus>();
  useEffect(() => {
    api.stats().then(setStats).catch(() => undefined);
    api.cases().then(setCases).catch(() => undefined);
    api.training().then(setTraining).catch(() => undefined);
  }, []);
  const s = stats?.by_status ?? {};
  const pending = (s.awaiting_review ?? 0) + (s.awaiting_second_read ?? 0);
  const flagged = (stats?.by_outcome.URGENT_REFERRAL ?? 0) + (stats?.by_outcome.SPECIALIST_REVIEW ?? 0);
  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const ag = stats?.agreement;

  return <div className="stack" style={{ gap: 20 }}>
    <section className="card welcome">
      <div>
        <span className="eyebrow"><Icon name="sparkle" />Screening command centre</span>
        <h1>{greeting}, {reviewer.name}.</h1>
        <p>{pending ? `${pending} case${pending === 1 ? "" : "s"} waiting for a clinician read` : "No cases are waiting for a read"}{s.adjudication ? ` and ${s.adjudication} disagreement${s.adjudication === 1 ? "" : "s"} need adjudication.` : "."} Every AI estimate is calibrated, quality-gated and confirmed by people before it is final.</p>
        <div className="row" style={{ marginTop: 18 }}>
          <button className="btn primary lg" onClick={() => navigate({ view: "screen" })}><Icon name="scan" />New screening</button>
          <button className="btn lg" onClick={() => navigate({ view: "queue" })}><Icon name="queue" />Open review queue</button>
        </div>
      </div>
      <Fundoscope />
    </section>

    <div className="grid cols-4">
      <Stat icon="layers" label="Screenings" value={<CountUp value={stats?.total ?? 0} />} hint={`${stats?.reviews ?? 0} clinician reads recorded`} />
      <Stat icon="clock" label="Awaiting read" value={<CountUp value={pending} />} hint="Blind first read or second read" />
      <Stat icon="gavel" label="Adjudication" value={<CountUp value={s.adjudication ?? 0} />} hint="Readers disagreed" />
      <Stat icon="alert" label="Flagged by AI" value={<CountUp value={flagged} />} hint={stats?.total ? `${pct(flagged / stats.total)} of screenings` : "Specialist or urgent"} />
    </div>

    <div className="grid cols-3">
      <Card className="span-2" title="Screening activity" subtitle="Screenings per day, last 14 days">
        {stats?.per_day.length ? <BarChart label="Screenings per day" data={stats.per_day.map((d) => ({ label: d.day.slice(5), value: d.n }))} /> : <Empty icon="chart" title="No activity yet">Analyse an image to start the timeline.</Empty>}
      </Card>
      <Card title="Human ↔ AI agreement" subtitle="Quadratic-weighted kappa across all reads">
        {ag && ag.reads ? <div className="stack">
          <AgreementRow label="AI vs clinicians" value={ag.ai_vs_human_kappa} hint={`${ag.reads} reads`} />
          <AgreementRow label="Clinician vs clinician" value={ag.inter_reader_kappa} hint={`${ag.inter_reader_pairs} read pairs`} />
          <dl className="kv"><dt>Exact grade match</dt><dd>{pct(ag.ai_exact_agreement)}</dd><dt>Referral decision match</dt><dd>{pct(ag.ai_referable_agreement)}</dd></dl>
        </div> : <Empty icon="users" title="No reads yet">Agreement appears after clinicians grade cases.</Empty>}
      </Card>
    </div>

    <div className="grid cols-3">
      <Card className="span-2" title="Recent screenings" action={<button className="btn ghost" onClick={() => navigate({ view: "queue" })}>View all<Icon name="arrowRight" /></button>}>
        <CaseTable cases={cases.slice(0, 6)} />
      </Card>
      <Card title="Model training" subtitle="RetinaGrade-B3 · RTX 4050" action={<button className="btn ghost" onClick={() => navigate({ view: "training" })}>Details<Icon name="arrowRight" /></button>}>
        {training && training.phase !== "not_started" ? <div className="stack">
          <div className="row between"><span className="phase"><PhaseDot phase={training.phase} />{training.phase.replace(/_/g, " ")}</span><b className="tabular">{pct(training.progress, 1)}</b></div>
          <Progress value={training.progress ?? 0} />
          <dl className="kv"><dt>Epoch</dt><dd>{training.epoch} / {training.epochs}</dd><dt>Best validation QWK</dt><dd>{training.best_qwk && training.best_qwk > 0 ? training.best_qwk.toFixed(3) : "—"}</dd><dt>Throughput</dt><dd>{training.images_per_second ?? "—"} img/s</dd></dl>
        </div> : <Empty icon="cpu" title="Not started">Run <span className="mono">.\train_models.ps1</span></Empty>}
      </Card>
    </div>
  </div>;
}

function AgreementRow({ label, value, hint }: { label: string; value: number | null; hint: string }) {
  const tone = value == null ? "neutral" : value >= 0.8 ? "good" : value >= 0.6 ? "warning" : "critical";
  const word = value == null ? "insufficient data" : value >= 0.8 ? "almost perfect" : value >= 0.6 ? "substantial" : value >= 0.4 ? "moderate" : "weak";
  return <div><div className="row between"><span className="text-2" style={{ fontSize: 14 }}>{label}</span><b className="tabular" style={{ fontSize: 20 }}>{value == null ? "—" : value.toFixed(2)}</b></div>
    <div className="row between" style={{ marginTop: 4 }}><span className={`badge ${tone}`}>{word}</span><span className="muted" style={{ fontSize: 12.5 }}>{hint}</span></div></div>;
}

export function PhaseDot({ phase }: { phase: string }) {
  const color = phase === "training" || phase === "validating" || phase === "calibrating" ? "var(--good)" : phase === "complete" ? "var(--accent)" : phase === "paused" ? "var(--warning)" : "var(--critical)";
  return <i style={{ width: 9, height: 9, borderRadius: "50%", background: color, boxShadow: `0 0 0 4px color-mix(in srgb, ${color} 22%, transparent)` }} />;
}

/* ================================================================== CASE TABLE */
export function CaseTable({ cases, showReads }: { cases: CaseSummary[]; showReads?: boolean }) {
  const { navigate } = useApp();
  if (!cases.length) return <Empty icon="queue" title="No cases here">Completed screenings will appear in this list.</Empty>;
  return <div className="table-wrap"><table className="table">
    <thead><tr><th>Case</th><th>AI grade</th><th>Pathway</th><th>Status</th>{showReads && <th className="num">Reads</th>}<th>Final</th><th>When</th></tr></thead>
    <tbody>{cases.map((c) => <tr key={c.id} className="clickable" tabIndex={0} onClick={() => navigate({ view: "case", id: c.id })} onKeyDown={(e) => e.key === "Enter" && navigate({ view: "case", id: c.id })}>
      <td><div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>{c.priority >= 3 && <span title="Priority" style={{ color: "var(--critical-ink)", display: "inline-flex", width: 16 }}><Icon name="bolt" title="Priority case" /></span>}
        <div style={{ minWidth: 0 }}><b style={{ display: "block", fontSize: 14 }}>{c.patient_ref || c.file_name}</b><span className="muted mono" style={{ fontSize: 12 }}>{c.id.slice(0, 8)}{c.eye && ` · ${c.eye}`}</span></div></div></td>
      <td><GradeChip grade={c.ai_grade} /></td>
      <td><OutcomeBadge outcome={c.outcome} /></td>
      <td><StatusBadge status={c.status} /></td>
      {showReads && <td className="num">{c.reads} / {Math.max(1, c.required_reads)}</td>}
      <td><GradeChip grade={c.final_grade} /></td>
      <td className="muted" style={{ whiteSpace: "nowrap" }}>{timeAgo(c.created_at)}</td>
    </tr>)}</tbody>
  </table></div>;
}

/* ================================================================== NEW SCREENING */
const STEPS = ["Quality", "Grade", "Explain", "Route"];

export function Screening() {
  const { reviewer, navigate, toast, refreshCounts } = useApp();
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [drag, setDrag] = useState(false);
  const [patient, setPatient] = useState("");
  const [eye, setEye] = useState<"OD" | "OS" | "">("");
  const [attempts, setAttempts] = useState(0);
  const [precheck, setPrecheck] = useState<Quality>();
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState(-1);
  const [result, setResult] = useState<ScreeningResult>();
  const [error, setError] = useState("");
  const [contextOpen, setContextOpen] = useState(false);

  useEffect(() => {
    if (!busy) return;
    setStep(0); const t = setInterval(() => setStep((s) => Math.min(STEPS.length - 1, s + 1)), 650);
    return () => clearInterval(t);
  }, [busy]);

  const choose = (selected?: File) => {
    if (!selected) return;
    if (!selected.type.startsWith("image/")) { setError("Choose a fundus photograph (PNG, JPG or WEBP)."); return; }
    if (selected.size > 12 * 1024 * 1024) { setError("Image must be smaller than 12 MB."); return; }
    setFile(selected); setPreview(URL.createObjectURL(selected)); setResult(undefined); setError(""); setPrecheck(undefined);
    api.quality(selected).then(setPrecheck).catch(() => undefined); // instant pre-flight quality check
  };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); };
  const reset = () => { setFile(undefined); setPreview(""); setResult(undefined); setPrecheck(undefined); setError(""); setStep(-1); };

  async function analyse() {
    if (!file) return;
    setBusy(true); setError("");
    try {
      const r = await api.analyze(file, { patient_ref: patient, eye, attempts }, reviewer);
      setResult(r); setStep(STEPS.length);
      refreshCounts();
      toast(r.triage.outcome === "RECAPTURE" ? "Quality gate failed - recapture recommended." : `Screening saved · ${r.workflow.required_reads} clinician read${r.workflow.required_reads === 1 ? "" : "s"} required.`, r.triage.outcome === "URGENT_REFERRAL" ? "critical" : "good");
    } catch (e) { setError(e instanceof Error ? e.message : "Analysis failed."); setStep(-1); }
    finally { setBusy(false); }
  }

  const retake = () => { setAttempts((a) => a + 1); reset(); };

  return <div className="screen-grid">
    <div className="stack intake" style={{ gap: 18 }}>
      <Card title="Capture" subtitle="Colour fundus photograph, macula-centred">
        <label className={`dropzone ${drag ? "drag" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
          <input type="file" accept="image/*" aria-label="Choose fundus image" onChange={(e: ChangeEvent<HTMLInputElement>) => choose(e.target.files?.[0])} disabled={busy} />
          {preview ? <img src={preview} alt="Selected fundus" /> : <div className="drop-copy"><div className="drop-orb"><Icon name="upload" /></div><strong>Drop a fundus image</strong><span>or click to browse · PNG, JPG, WEBP up to 12 MB</span></div>}
          {busy && <div className="scan" />}
        </label>
        {file && <div className="row between" style={{ marginTop: 12, fontSize: 13.5 }}>
          <span className="text-2" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "70%" }}><Icon name="file" /> {file.name} · {file.size < 1048576 ? `${Math.max(1, Math.round(file.size / 1024))} KB` : `${(file.size / 1048576).toFixed(1)} MB`}</span>
          <button className="btn ghost" onClick={reset} disabled={busy}><Icon name="x" />Remove</button></div>}
        {precheck && !result && <div className={`notice ${precheck.label === "Good" || precheck.label === "Usable" ? "info" : "warning"}`} style={{ marginTop: 12 }}>
          <Icon name={precheck.label === "Good" || precheck.label === "Usable" ? "check" : "camera"} />
          <span><b>Pre-flight quality: {precheck.label} ({Math.round(precheck.score * 100)})</b><br />{precheck.reasons[0]}</span></div>}
      </Card>
      <Card title="Patient & eye" subtitle="Use a pseudonymous reference - never a name">
        <div className="stack">
          <label className="field">Patient reference<input className="input" value={patient} onChange={(e) => setPatient(e.target.value)} placeholder="e.g. CLINIC-0042" maxLength={64} /></label>
          <div className="field">Eye<Segmented label="Eye" value={eye} onChange={setEye} options={[{ value: "OD", label: "Right (OD)" }, { value: "OS", label: "Left (OS)" }, { value: "", label: "Not recorded" }]} /></div>
          {attempts > 0 && <span className="badge serious"><Icon name="camera" />Recapture attempt {attempts}</span>}
          <div className="steps" aria-label="Analysis progress">{STEPS.map((s, i) => <span key={s} className={step > i ? "done" : step === i ? "on" : ""}>{s}</span>)}</div>
          <button className="btn primary lg block" disabled={!file || busy} onClick={analyse}>{busy ? <><span className="spinner" />Analysing…</> : <><Icon name="sparkle" />Analyse image</>}</button>
          {error && <div className="notice critical" role="alert"><Icon name="alert" /><span>{error}</span></div>}
        </div>
      </Card>
    </div>

    <div className="stack" style={{ gap: 18 }}>
      {!result ? <Card><Empty icon="eye" title={busy ? "Analysing the retina…" : "Awaiting an image"}>
        Quality is checked first. Then the calibrated model grades the image, shows its evidence, gives a conformal set of plausible grades and routes the case to the right number of clinician reads.
      </Empty></Card> : <>
        {result.triage.outcome === "RECAPTURE" && <div className="notice warning" role="alert"><Icon name="camera" /><div><b>Recapture recommended before grading.</b><ul className="reason-list" style={{ marginTop: 6 }}>{result.triage.reason.map((r) => <li key={r}><Icon name="arrowRight" />{r}</li>)}</ul>
          <button className="btn" style={{ marginTop: 10 }} onClick={retake}><Icon name="camera" />Retake image</button></div></div>}
        <Card title="AI estimate" subtitle={`${result.model.name} ${result.model.version ? `· v${result.model.version}` : ""}`} action={<div className="row">
          <button className="btn" onClick={() => setContextOpen(true)}><Icon name="file" />Report</button>
          {result.workflow.required_reads > 0 && <button className="btn primary" onClick={() => navigate({ view: "case", id: result.id })}><Icon name="users" />Read case</button>}</div>}>
          <AiResult prediction={result.prediction} triage={result.triage} quality={result.quality} inferenceMs={result.inference_ms} />
          {result.workflow.required_reads > 0 && <div className="notice info" style={{ marginTop: 16 }}><Icon name="users" /><span><b>{result.workflow.required_reads === 2 ? "Two independent clinician reads required." : "One clinician read required."}</b> {result.workflow.required_reads === 2 ? "Uncertain or referable cases are double-read; disagreement escalates to adjudication." : "Confident routine cases need one confirming read."}</span></div>}
        </Card>
        <div className="grid cols-2">
          <Card title="Model evidence" subtitle="Grad-CAM on the attention-refined feature map"><EvidenceViewer explain={result.explainability} /></Card>
          <div className="stack" style={{ gap: 18 }}><QualityCard quality={result.quality} /><Card title="Reading the evidence"><ExplainCopy explain={result.explainability} /></Card></div>
        </div>
        <p className="muted" style={{ fontSize: 13 }}>{result.disclaimer}</p>
      </>}
    </div>
    {contextOpen && result && <ReportDialog result={result} onClose={() => setContextOpen(false)} />}
  </div>;
}

/* ================================================================== REPORT DIALOG */
export function ReportDialog({ result, reviews = [], onClose }: { result: ScreeningResult; reviews?: CaseDetail["reviews"]; onClose: () => void }) {
  const { toast } = useApp();
  const [ctx, setCtx] = useState({ age: "", diabetes_duration: "", hba1c: "", blood_pressure: "", visual_symptoms: "", previous_treatment: "" });
  const [busy, setBusy] = useState(false);
  const labels: Record<keyof typeof ctx, string> = { age: "Age", diabetes_duration: "Diabetes duration", hba1c: "Recent HbA1c", blood_pressure: "Blood pressure", visual_symptoms: "Visual symptoms", previous_treatment: "Previous eye treatment" };
  const run = async () => {
    setBusy(true);
    try { download(await api.report(result, ctx, reviews), `dr-report-${result.id.slice(0, 8)}.pdf`); toast("PDF report downloaded.", "good"); onClose(); }
    catch (e) { toast(e instanceof Error ? e.message : "Report failed.", "critical"); }
    finally { setBusy(false); }
  };
  useEffect(() => { const k = (e: KeyboardEvent) => e.key === "Escape" && onClose(); window.addEventListener("keydown", k); return () => window.removeEventListener("keydown", k); }, [onClose]);
  return <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}><div className="dialog" role="dialog" aria-modal="true" aria-labelledby="report-title">
    <div className="row between" style={{ marginBottom: 6 }}><h2 id="report-title">Screening report</h2><button className="icon-btn" onClick={onClose} aria-label="Close"><Icon name="x" /></button></div>
    <p className="muted" style={{ marginBottom: 16 }}>Optional clinical context is printed on the report. It does not change the AI result.</p>
    <div className="grid cols-2" style={{ gap: 12 }}>{(Object.keys(ctx) as (keyof typeof ctx)[]).map((k) =>
      <label key={k} className="field">{labels[k]}<input className="input" value={ctx[k]} onChange={(e) => setCtx({ ...ctx, [k]: e.target.value })} placeholder="Optional" /></label>)}</div>
    <div className="row" style={{ justifyContent: "flex-end", marginTop: 20 }}><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" onClick={run} disabled={busy}>{busy ? <span className="spinner" /> : <Icon name="download" />}Download PDF</button></div>
  </div></div>;
}

/* ================================================================== QUEUE */
export function Queue() {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [filter, setFilter] = useState("open");
  const [loading, setLoading] = useState(true);
  useEffect(() => { api.cases().then(setCases).finally(() => setLoading(false)); }, []);
  const counts = useMemo(() => cases.reduce<Record<string, number>>((acc, c) => { acc[c.status] = (acc[c.status] ?? 0) + 1; return acc; }, {}), [cases]);
  const open = (counts.awaiting_review ?? 0) + (counts.awaiting_second_read ?? 0);
  const shown = cases.filter((c) => filter === "all" ? true : filter === "open" ? c.status === "awaiting_review" || c.status === "awaiting_second_read" : c.status === filter);
  return <Card title="Review worklist" subtitle="Sorted by clinical priority, then newest" action={
    <Segmented label="Filter cases" value={filter} onChange={setFilter} options={[
      { value: "open", label: "To read", count: open }, { value: "adjudication", label: "Adjudication", count: counts.adjudication ?? 0 },
      { value: "finalised", label: "Finalised", count: counts.finalised ?? 0 }, { value: "recapture", label: "Recapture", count: counts.recapture ?? 0 }, { value: "all", label: "All", count: cases.length }]} />}>
    {loading ? <Empty icon="refresh" title="Loading cases…" /> : <CaseTable cases={shown} showReads />}
  </Card>;
}

/* ================================================================== CASE REVIEW */
export function CaseView({ id }: { id: string }) {
  const { reviewer, toast, navigate, refreshCounts, setReviewerOpen } = useApp();
  const [data, setData] = useState<CaseDetail>();
  const [error, setError] = useState("");
  const [revealed, setRevealed] = useState(false);
  const [grade, setGrade] = useState<number | null>(null);
  const [gradable, setGradable] = useState(true);
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const [reportOpen, setReportOpen] = useState(false);
  const load = () => api.case(id).then((d) => { setData(d); }).catch((e) => setError(e.message));
  useEffect(() => { load(); setRevealed(false); setGrade(null); setNotes(""); }, [id]);

  if (error) return <Card><Empty icon="alert" title="Case unavailable">{error}</Empty></Card>;
  if (!data) return <Card><Empty icon="refresh" title="Loading case…" /></Card>;
  const r = data.result;
  const reads = data.reviews.filter((x) => !x.is_adjudication);
  const mine = data.reviews.find((x) => x.reviewer_id === reviewer.id && !x.is_adjudication);
  const adjudicating = data.status === "adjudication";
  const canRead = !mine && (data.status === "awaiting_review" || data.status === "awaiting_second_read");
  const showAi = revealed || Boolean(mine) || data.status === "finalised" || adjudicating;
  const blockedAdjudication = adjudicating && !canAdjudicate(reviewer.role);
  const trainee = isTrainee(reviewer.role);

  const submit = async () => {
    if (grade == null && gradable) return;
    setBusy(true);
    try {
      const d = await api.review(id, { grade: grade ?? 0, image_gradable: gradable, notes, adjudication: adjudicating }, reviewer);
      setData(d); setRevealed(true); refreshCounts();
      toast(d.explanation ?? "Read saved.", d.status === "adjudication" ? "critical" : "good");
    } catch (e) { toast(e instanceof Error ? e.message : "Could not save read.", "critical"); }
    finally { setBusy(false); }
  };

  return <div className="stack" style={{ gap: 18 }}>
    <div className="row between">
      <button className="btn ghost" onClick={() => navigate({ view: "queue" })}><Icon name="arrowLeft" />Worklist</button>
      <div className="row"><StatusBadge status={data.status} /><OutcomeBadge outcome={data.outcome} /><button className="btn" onClick={() => setReportOpen(true)}><Icon name="file" />Report</button></div>
    </div>
    <div className="grid cols-2" style={{ alignItems: "start" }}>
      <Card title={data.patient_ref || data.file_name} subtitle={`Case ${data.id.slice(0, 8)}${data.eye ? ` · ${data.eye === "OD" ? "right eye" : "left eye"}` : ""} · ${timeAgo(data.created_at)}`}>
        {showAi ? <EvidenceViewer explain={r.explainability} /> : <div className="viewer"><img src={r.explainability.base_image ?? r.explainability.heatmap} alt="Fundus image for grading" /></div>}
        <div style={{ marginTop: 16 }}><QualityCard quality={r.quality} /></div>
      </Card>

      <div className="stack" style={{ gap: 18 }}>
        {(canRead || adjudicating) && <Card title={adjudicating ? "Adjudication read" : reads.length ? "Independent second read" : "Your read"}
          subtitle={adjudicating ? "Readers disagreed. Your grade becomes the final grade." : "Grade the image before looking at the AI to avoid automation bias."}
          action={<button className="reviewer-chip" onClick={() => setReviewerOpen(true)}><span className="avatar">{initials(reviewer.name)}</span><span className="who"><b>{reviewer.name}</b><small>{reviewer.role}</small></span></button>}>
          {blockedAdjudication ? <div className="stack">
            <div className="notice warning" role="status"><Icon name="info" /><span><b>Adjudication needs a senior reader.</b> Only an Ophthalmologist, Retina specialist or Senior grader can set the final grade. You are signed in as {reviewer.role}.</span></div>
            <button className="btn" onClick={() => setReviewerOpen(true)}><Icon name="user" />Switch reader</button>
          </div> : <div className="stack">
            {trainee && !adjudicating && <div className="notice info" role="status"><Icon name="info" /><span>Trainee read: this case stays open until a qualified grader also reads it.</span></div>}
            <div className="grade-picker" role="group" aria-label="Your DR grade">{GRADES.map((g, i) =>
              <button key={g} aria-pressed={grade === i} onClick={() => setGrade(i)} disabled={!gradable}><i style={{ background: `var(--g${i})` }} /><b>R{i}</b>{g}</button>)}</div>
            <label className="row" style={{ fontSize: 14, color: "var(--text-2)" }}><input type="checkbox" checked={!gradable} onChange={(e) => setGradable(!e.target.checked)} style={{ accentColor: "var(--accent)", width: 16, height: 16 }} />Image is ungradable (request recapture)</label>
            <label className="field">Clinical notes<textarea className="textarea" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Lesions seen, macular involvement, follow-up advice…" maxLength={2000} /></label>
            <button className="btn primary lg" onClick={submit} disabled={busy || (gradable && grade == null)}>{busy ? <span className="spinner" /> : <Icon name="check" />}{adjudicating ? "Finalise with this grade" : "Submit read"}</button>
          </div>}
        </Card>}

        {data.status !== "awaiting_review" && <ConsensusCard data={data} />}

        <div className="blind">
          {!showAi && <div className="blind-veil"><Icon name="eyeOff" /><h3>AI result hidden for blind reading</h3><p>Record your own grade first. The AI estimate, heatmap and conformal set are revealed after you submit.</p>
            <button className="btn" onClick={() => setRevealed(true)}><Icon name="eye" />Reveal anyway</button></div>}
          <Card title="AI estimate" subtitle={`${r.model.name}${r.model.version ? ` · v${r.model.version}` : ""}`}>
            <AiResult prediction={r.prediction} triage={r.triage} quality={r.quality} compact />
          </Card>
        </div>

        <Card title="Audit trail" subtitle="Every action on this case, in order">
          <ul className="timeline">{data.audit.map((a, i) => <li key={i}><span className="node"><Icon name={a.event.startsWith("review") ? "user" : a.event.includes("final") ? "check" : "sparkle"} /></span>
            <div><b style={{ fontSize: 14 }}>{eventLabel(a.event)}</b> <span className="text-2">by {a.actor}</span><small>{new Date(a.created_at.replace(" ", "T") + "Z").toLocaleString()} {a.detail?.grade != null && `· grade R${a.detail.grade}`}</small></div></li>)}</ul>
        </Card>
      </div>
    </div>
    {reportOpen && <ReportDialog result={r} reviews={data.reviews} onClose={() => setReportOpen(false)} />}
  </div>;
}

function ConsensusCard({ data }: { data: CaseDetail }) {
  const reads = data.reviews;
  return <Card title="Consensus" subtitle={`${reads.filter((r) => !r.is_adjudication).length} of ${Math.max(1, data.required_reads)} independent reads`}
    action={data.final_grade != null ? <span className="badge good"><Icon name="check" />Final: R{data.final_grade}</span> : <StatusBadge status={data.status} />}>
    <div className="table-wrap"><table className="table"><thead><tr><th>Reader</th><th>Grade</th><th>vs AI</th><th>Notes</th></tr></thead>
      <tbody>
        <tr><td><span className="badge violet"><Icon name="sparkle" />AI</span></td><td><GradeChip grade={data.ai_grade} /></td><td className="muted">—</td><td className="muted">{pct(data.confidence)} confidence</td></tr>
        {reads.map((r) => <tr key={r.id}><td><b style={{ fontSize: 14 }}>{r.reviewer_name}</b><div className="muted" style={{ fontSize: 12.5 }}>{r.is_adjudication ? "Adjudicator" : r.role}</div></td>
          <td>{r.image_gradable ? <GradeChip grade={r.grade} /> : <span className="badge serious">Ungradable</span>}</td>
          <td>{r.agrees_with_ai ? <span className="badge good"><Icon name="check" />agrees</span> : <span className="badge warning">Δ {Math.abs(r.grade - (data.ai_grade ?? 0))}</span>}</td>
          <td className="text-2" style={{ maxWidth: 220 }}>{r.notes || "—"}</td></tr>)}
      </tbody></table></div>
    {data.status === "adjudication" && <div className="notice critical" style={{ marginTop: 12 }}><Icon name="gavel" /><span><b>Readers disagree</b> on referability or by more than one grade. A senior grader must adjudicate.</span></div>}
  </Card>;
}

const eventLabel = (e: string) => ({ "screening.created": "AI screening created", "review.submitted": "Clinician read submitted", "review.adjudicated": "Adjudication read", "case.finalised": "Case finalised by consensus" } as Record<string, string>)[e] ?? e;
export const initials = (name: string) => name.replace(/^Dr\.?\s*/i, "").split(/\s+/).map((p) => p[0]).join("").slice(0, 2).toUpperCase() || "?";
export { statusMeta };
