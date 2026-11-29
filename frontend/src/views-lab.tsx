import { useEffect, useRef, useState } from "react";
import { api, duration, fmtNum, GRADE_SHORT, GRADES, pct, TrainingStatus } from "./api";
import { useApp } from "./context";
import { BarChart, Card, ConfusionMatrix, Empty, Icon, LineChart, Progress, Ring, Stat, StackedBars } from "./ui";
import { PhaseDot } from "./views-clinical";

/* ================================================================== TRAINING */
export function Training() {
  const { reviewer, toast } = useApp();
  const [s, setS] = useState<TrainingStatus>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const timer = useRef<number>();
  const load = () => api.training().then((v) => { setS(v); setError(""); }).catch((e) => setError(e.message));
  useEffect(() => { load(); timer.current = window.setInterval(load, 5000); return () => window.clearInterval(timer.current); }, []);

  if (error && !s) return <Card><Empty icon="alert" title="Training status unavailable">{error}</Empty></Card>;
  if (!s) return <Card><Empty icon="refresh" title="Loading…" /></Card>;
  if (s.phase === "not_started") return <Card><Empty icon="cpu" title="Training has not started">Run <span className="mono">.\train_models.ps1 -Background</span> on the RTX 4050 machine.</Empty></Card>;

  const running = ["training", "validating", "calibrating"].includes(s.phase);
  const history = s.history ?? [];
  const last = history[history.length - 1];
  const act = async (fn: () => Promise<{ message: string }>) => {
    setBusy(true);
    try { toast((await fn()).message, "good"); setTimeout(load, 1500); } catch (e) { toast(e instanceof Error ? e.message : "Action failed", "critical"); }
    finally { setBusy(false); }
  };

  return <div className="stack" style={{ gap: 18 }}>
    <Card>
      <div className="train-hero">
        <Ring value={s.progress ?? 0} label="complete" size={150} />
        <div className="stack" style={{ gap: 14 }}>
          <div className="row between">
            <div><span className="eyebrow"><Icon name="cpu" />{s.gpu ?? "GPU"}</span><h2>{s.architecture ?? s.run}</h2></div>
            <div className="row">
              <span className="pill live"><PhaseDot phase={s.phase} /><span style={{ textTransform: "capitalize" }}>{s.phase.replace(/_/g, " ")}</span></span>
              {running ? <button className="btn" disabled={busy || s.phase === "calibrating"} onClick={() => act(() => api.pauseTraining(reviewer))}><Icon name="pause" />Pause</button>
                : s.phase !== "complete" && <button className="btn primary" disabled={busy} onClick={() => act(() => api.resumeTraining(reviewer))}><Icon name="play" />{s.checkpoint_available ? "Resume" : "Start"}</button>}
            </div>
          </div>
          <div>
            <div className="row between" style={{ fontSize: 13.5, marginBottom: 6 }}><span className="text-2">Epoch {s.epoch} of {s.epochs}</span><span className="tabular text-2">{pct(s.epoch_progress, 0)} of epoch</span></div>
            <Progress value={s.epoch_progress ?? 0} />
          </div>
          {s.phase === "interrupted" && <div className="notice warning"><Icon name="alert" /><span><b>The trainer stopped without a clean pause</b> (power loss, sleep or crash). Resume continues from the last periodic checkpoint.</span></div>}
          {s.phase === "paused" && <div className="notice info"><Icon name="pause" /><span><b>Paused safely.</b> Resume continues from the exact batch where training stopped.</span></div>}
        </div>
      </div>
    </Card>

    <div className="grid cols-4">
      <Stat icon="bolt" label="Throughput" value={s.images_per_second ?? "—"} unit="img/s" hint={`GPU memory ${s.gpu_mem_gib ?? "—"} GiB`} />
      <Stat icon="clock" label="Time remaining" value={running ? duration(s.eta_seconds) : "—"} hint={`Trained ${duration(s.train_seconds)} over ${s.sessions ?? 1} session${(s.sessions ?? 1) === 1 ? "" : "s"}`} />
      <Stat icon="target" label="Best validation QWK" value={s.best_qwk && s.best_qwk > 0 ? s.best_qwk.toFixed(3) : "—"} hint="Quadratic-weighted kappa" />
      <Stat icon="layers" label="Step" value={(s.global_step ?? 0).toLocaleString()} unit={`/ ${(s.total_steps ?? 0).toLocaleString()}`} hint={s.loss ? `loss ${s.loss.total.toFixed(3)} · lr ${s.lr?.toExponential(1)}` : undefined} />
    </div>

    <div className="grid cols-2">
      <Card title="Validation curve" subtitle="EMA weights, evaluated after every epoch">
        {history.length ? <LineChart label="Validation metrics by epoch" labels={history.map((h) => `E${h.epoch}`)} yMin={0} yMax={1} format={(v) => v.toFixed(2)}
          series={[{ name: "QWK", color: "var(--s1)", values: history.map((h) => h.qwk) }, { name: "Ref. AUC", color: "var(--s2)", values: history.map((h) => h.referable_auc) }, { name: "Macro F1", color: "var(--s3)", values: history.map((h) => h.f1_macro) }]} />
          : <Empty icon="chart" title="First epoch in progress">The curve appears after the first validation pass.</Empty>}
      </Card>
      <Card title="Recall per grade" subtitle={last ? `Epoch ${last.epoch} validation` : "Latest epoch"}>
        {last ? <BarChart label="Recall per grade" data={last.per_class_recall.map((v, i) => ({ label: GRADE_SHORT[i], value: Math.round(v * 100) }))} colors={[0, 1, 2, 3, 4].map((i) => `var(--g${i})`)} format={(v) => `${v}%`} />
          : <Empty icon="chart" title="Waiting for validation" />}
      </Card>
    </div>

    {last && <div className="grid cols-2">
      <Card title="Confusion matrix" subtitle={`Validation, n = ${last.n.toLocaleString()}`}><ConfusionMatrix matrix={last.confusion_matrix} labels={GRADE_SHORT} /></Card>
      <Card title="Training data" subtitle="Patient-level split · natural class distribution with sqrt-inverse class weights">
        {s.dataset && <BarChart label="Training images per grade" data={GRADE_SHORT.map((g, i) => ({ label: g, value: s.dataset!.train_grade_counts[String(i)] ?? 0 }))} colors={[0, 1, 2, 3, 4].map((i) => `var(--g${i})`)} format={(v) => v.toLocaleString()} />}
        <dl className="kv" style={{ marginTop: 12 }}><dt>Train / validation</dt><dd>{s.dataset?.train.toLocaleString()} / {s.dataset?.val.toLocaleString()}</dd>
          <dt>Referable sensitivity / specificity</dt><dd>{pct(last.referable_sensitivity)} / {pct(last.referable_specificity)}</dd></dl>
      </Card>
    </div>}

    <Card title="Run it from a terminal" subtitle="Pausing is always safe - progress is checkpointed atomically every 300 steps">
      <div className="grid cols-3" style={{ fontSize: 14 }}>
        {[["Start or resume", ".\\train_models.ps1 -Background"], ["Pause (checkpoint + exit)", ".\\scripts\\pause_training.ps1"], ["Progress in the console", ".\\scripts\\training_status.ps1"]].map(([t, c]) =>
          <div key={t} className="card flat"><b>{t}</b><div className="mono" style={{ marginTop: 6, color: "var(--accent)" }}>{c}</div></div>)}
      </div>
    </Card>
  </div>;
}

/* ================================================================== MODEL CARD */
export function ModelView() {
  const [card, setCard] = useState<Record<string, any>>();
  useEffect(() => { api.modelCard().then(setCard).catch(() => setCard({ available: false, message: "Backend offline." })); }, []);
  if (!card) return <Card><Empty icon="refresh" title="Loading model card…" /></Card>;
  if (!card.available) {
    const legacy = card.legacy_metrics?.ensemble;
    return <div className="stack" style={{ gap: 18 }}>
      <div className="notice warning"><Icon name="info" /><span><b>{card.message}</b> The calibrated RetinaGrade-B3 card (calibration, conformal coverage, held-out test metrics) appears here automatically when training completes.</span></div>
      {legacy && <LegacyCard metrics={card.legacy_metrics} model={card.model} />}
    </div>;
  }
  const test = card.evaluation?.test ?? {}, val = card.evaluation?.val ?? {}, cal = card.calibration ?? {};
  return <div className="stack" style={{ gap: 18 }}>
    <div className="grid cols-4">
      <Stat icon="target" label="Test QWK" value={fmtNum(test.qwk, 3)} hint={`APTOS held-out · n = ${test.n ?? "—"}`} />
      <Stat icon="eye" label="Referable sensitivity" value={pct(test.referable_sensitivity_at_op, 1)} hint={`Specificity ${pct(test.referable_specificity_at_op, 1)} at operating point`} />
      <Stat icon="sparkle" label="Conformal coverage" value={pct(test.conformal_coverage, 1)} hint={`Target ${pct(1 - (cal.conformal_alpha ?? 0.1))} · avg set ${fmtNum(test.conformal_avg_set_size, 2)} grades`} />
      <Stat icon="shield" label="Calibration error" value={fmtNum(test.ece, 3)} hint={`ECE · was ${fmtNum(test.ece_uncalibrated, 3)} before temperature scaling`} />
    </div>
    <div className="grid cols-2">
      <Card title="Held-out performance" subtitle="Validation (EyePACS + APTOS) vs untouched APTOS test split">
        <div className="table-wrap"><table className="table"><thead><tr><th>Metric</th><th className="num">Validation</th><th className="num">Test</th></tr></thead><tbody>
          {[["Quadratic kappa", "qwk", 3], ["Accuracy", "accuracy", -1], ["Macro F1", "f1_macro", 3], ["Referable AUC", "referable_auc", 3], ["Sensitivity @ op", "referable_sensitivity_at_op", -1], ["Specificity @ op", "referable_specificity_at_op", -1], ["Conformal coverage", "conformal_coverage", -1], ["Avg set size", "conformal_avg_set_size", 2], ["ECE (calibrated)", "ece", 3]].map(([l, k, d]) =>
            <tr key={k as string}><td>{l}</td>{[val, test].map((m, i) => <td key={i} className="num">{d === -1 ? pct(m[k as string], 1) : fmtNum(m[k as string], d as number)}</td>)}</tr>)}
        </tbody></table></div>
      </Card>
      <Card title="Test confusion matrix" subtitle="Rows true grade, columns predicted">{test.confusion_matrix ? <ConfusionMatrix matrix={test.confusion_matrix} labels={GRADE_SHORT} /> : <Empty title="Not available" />}</Card>
    </div>
    <div className="grid cols-2">
      <Card title="Intended use" subtitle={`${card.model} · v${card.version}`}>
        <p className="text-2" style={{ fontSize: 14.5 }}>{card.intended_use}</p>
        <dl className="kv" style={{ marginTop: 14 }}><dt>Architecture</dt><dd style={{ fontWeight: 500 }}>{card.architecture}</dd><dt>Temperature</dt><dd>{fmtNum(cal.temperature, 3)}</dd>
          <dt>Referable threshold</dt><dd>{pct(cal.referable_threshold, 1)} (≥ 90% sensitivity)</dd><dt>Conformal q̂</dt><dd>{fmtNum(cal.conformal_qhat, 3)}</dd><dt>TTA</dt><dd>{cal.tta}</dd></dl>
      </Card>
      <Card title="Known limitations"><ul className="reason-list">{(card.limitations ?? []).map((l: string) => <li key={l}><Icon name="alert" />{l}</li>)}</ul></Card>
    </div>
  </div>;
}

const MEMBER_NAMES: Record<string, string> = { efficientnet_b3: "EfficientNet-B3", densenet121: "DenseNet-121", convnext_tiny: "ConvNeXt-Tiny" };

/** Model card for the legacy (uncalibrated) ensemble that serves until RetinaGrade-B3 finishes training. */
function LegacyCard({ metrics, model }: { metrics: Record<string, any>; model?: string }) {
  const e = metrics.ensemble ?? {};
  const members = Object.entries(metrics.models ?? {}) as [string, Record<string, any>][];
  const weights: Record<string, number> = metrics.ensemble_weights ?? {};
  const recall: number[] = e.per_class_recall ?? [];
  return <>
    <div className="grid cols-4">
      <Stat icon="target" label="Ensemble QWK" value={fmtNum(e.qwk, 3)} hint="Quadratic-weighted kappa · validation" />
      <Stat icon="chart" label="Balanced accuracy" value={pct(e.balanced_accuracy, 1)} hint={`Raw accuracy ${pct(e.accuracy, 1)}`} />
      <Stat icon="layers" label="Members" value={members.length} hint={`${metrics.records?.toLocaleString() ?? "—"} validation images · ${metrics.gpu ?? metrics.device ?? ""}`} />
      <Stat icon="shield" label="Calibration" value="None" hint="No temperature scaling or conformal guarantee" />
    </div>
    <div className="grid cols-2">
      <Card title="Ensemble members" subtitle={`${model ?? "Legacy ensemble"} · weighted soft vote`}>
        <div className="table-wrap"><table className="table"><thead><tr><th>Model</th><th className="num">Weight</th><th className="num">Accuracy</th><th className="num">Balanced</th><th className="num">QWK</th></tr></thead><tbody>
          {members.map(([k, m]) => <tr key={k}><td><b>{MEMBER_NAMES[k] ?? k}</b></td><td className="num">{pct(weights[k])}</td><td className="num">{pct(m.accuracy, 1)}</td><td className="num">{pct(m.balanced_accuracy, 1)}</td><td className="num">{fmtNum(m.qwk, 3)}</td></tr>)}
          <tr><td><b>Ensemble</b></td><td className="num">100%</td><td className="num"><b>{pct(e.accuracy, 1)}</b></td><td className="num"><b>{pct(e.balanced_accuracy, 1)}</b></td><td className="num"><b>{fmtNum(e.qwk, 3)}</b></td></tr>
        </tbody></table></div>
        {metrics.baseline?.accuracy != null && <p className="text-2" style={{ fontSize: 13, marginTop: 12 }}>Reference baseline accuracy is {pct(metrics.baseline.accuracy, 1)}. With imbalanced grades, raw accuracy rewards predicting “No DR”, so kappa and balanced accuracy are the metrics to compare.</p>}
      </Card>
      <Card title="Recall per grade" subtitle="Share of each true grade the ensemble recovered">
        {recall.length ? <BarChart label="Ensemble recall per grade" data={recall.map((v, i) => ({ label: GRADE_SHORT[i], value: v }))} format={(v) => pct(v)} colors={recall.map((_, i) => `var(--g${i})`)} /> : <Empty title="Not recorded" />}
        {recall.length > 0 && <p className="text-2" style={{ fontSize: 13, marginTop: 8 }}>Weakest: {GRADES[recall.indexOf(Math.min(...recall))]} at {pct(Math.min(...recall))}. This is why every case is routed for human reads.</p>}
      </Card>
    </div>
  </>;
}

/* ================================================================== DATASET */
export function DatasetView() {
  const [d, setD] = useState<Record<string, any>>();
  useEffect(() => { api.dataset().then(setD).catch(() => setD({})); }, []);
  if (!d) return <Card><Empty icon="refresh" title="Loading…" /></Card>;
  if (!d.usable) return <Card><Empty icon="database" title="No dataset manifest">Run <span className="mono">py -3.12 -m dr_pipeline.build_cache</span></Empty></Card>;
  const splits = ["train", "val", "calib", "test"];
  const splitNames: Record<string, string> = { train: "Train", val: "Validation", calib: "Calibration", test: "Held-out test" };
  return <div className="stack" style={{ gap: 18 }}>
    <div className="grid cols-4">
      <Stat icon="database" label="Verified images" value={d.usable.toLocaleString()} hint={`${d.corrupt_or_unreadable} unreadable removed`} />
      <Stat icon="layers" label="EyePACS" value={(d.by_source.eyepacs ?? 0).toLocaleString()} hint="Kaggle resized mirror" />
      <Stat icon="layers" label="APTOS 2019" value={((d.by_source.aptos ?? 0) + (d.by_source.aptos_test ?? 0)).toLocaleString()} hint={`${d.by_source.aptos_test ?? 0} reserved as test`} />
      <Stat icon="shield" label="Leakage control" value="Patient" hint="Left/right eyes never split across sets" />
    </div>
    <Card title="Grade distribution by split" subtitle="Splits are assigned by a hash of the patient ID - deterministic and reproducible">
      <StackedBars label="Images per grade in each split" segments={GRADES.map((g, i) => ({ name: g, color: `var(--g${i})` }))}
        rows={splits.map((s) => ({ label: splitNames[s], values: [0, 1, 2, 3, 4].map((g) => d.by_split_grade?.[s]?.[String(g)] ?? 0) }))} />
    </Card>
    <Card title="Table view">
      <div className="table-wrap"><table className="table"><thead><tr><th>Split</th>{GRADES.map((g) => <th key={g} className="num">{g}</th>)}<th className="num">Total</th></tr></thead>
        <tbody>{splits.map((s) => { const row = [0, 1, 2, 3, 4].map((g) => d.by_split_grade?.[s]?.[String(g)] ?? 0); return <tr key={s}><td>{splitNames[s]}</td>{row.map((v, i) => <td key={i} className="num">{v.toLocaleString()}</td>)}<td className="num"><b>{row.reduce((a, b) => a + b, 0).toLocaleString()}</b></td></tr>; })}</tbody></table></div>
      <div className="notice info" style={{ marginTop: 14 }}><Icon name="info" /><span>Preprocessing (field-of-view crop → 384 px → CLAHE) is shared code between training and the API, so the deployed model sees exactly what it was trained on. EyePACS licence and provenance must be reviewed before publication.</span></div>
    </Card>
  </div>;
}

/* ================================================================== SIMULATION */
const SIM_FIELDS: { key: string; label: string; min: number; max: number; step: number; def: number; fmt?: (v: number) => string }[] = [
  { key: "patients_per_hour", label: "Patients per hour", min: 2, max: 80, step: 1, def: 18 },
  { key: "hours", label: "Clinic hours", min: 1, max: 12, step: 1, def: 8 },
  { key: "cameras", label: "Fundus cameras", min: 1, max: 8, step: 1, def: 2 },
  { key: "specialists", label: "Graders", min: 1, max: 8, step: 1, def: 2 },
  { key: "specialist_seconds", label: "Grading time (s)", min: 60, max: 900, step: 30, def: 240 },
  { key: "referral_rate", label: "Flag rate", min: 0, max: 0.6, step: 0.01, def: 0.22, fmt: (v) => pct(v) },
  { key: "urgent_rate", label: "Urgent rate", min: 0, max: 0.2, step: 0.01, def: 0.05, fmt: (v) => pct(v) },
  { key: "dual_read_rate", label: "Dual-read share", min: 0, max: 1, step: 0.05, def: 0.35, fmt: (v) => pct(v) },
  { key: "recapture_rate", label: "Recapture rate", min: 0, max: 0.4, step: 0.01, def: 0.08, fmt: (v) => pct(v) },
];

export function SimulationView() {
  const { toast } = useApp();
  const [params, setParams] = useState<Record<string, number>>(Object.fromEntries(SIM_FIELDS.map((f) => [f.key, f.def])));
  const [seed, setSeed] = useState(42);
  const [ai, setAi] = useState(true);
  const [r, setR] = useState<Record<string, any>>();
  const [status, setStatus] = useState<{ message: string; engine_available: boolean }>();
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.simulationStatus().then(setStatus).catch(() => undefined); }, []);
  const run = async () => {
    setBusy(true);
    try { setR(await api.simulate({ ...params, seed, ai_enabled: ai })); } catch (e) { toast(e instanceof Error ? e.message : "Simulation failed", "critical"); }
    finally { setBusy(false); }
  };
  useEffect(() => { run(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const cmp = r?.comparison;
  return <div className="grid sim-layout">
    <Card title="Scenario" subtitle="Stochastic discrete-event model of the screening pathway">
      <div className="stack" style={{ gap: 14 }}>
        {SIM_FIELDS.map((f) => <label key={f.key} className="field"><span className="row between">{f.label}<b className="tabular" style={{ color: "var(--text)" }}>{f.fmt ? f.fmt(params[f.key]) : params[f.key]}</b></span>
          <input type="range" min={f.min} max={f.max} step={f.step} value={params[f.key]} onChange={(e) => setParams({ ...params, [f.key]: Number(e.target.value) })} style={{ accentColor: "var(--accent)" }} /></label>)}
        <div className="row between"><label className="row" style={{ fontSize: 14 }}><input type="checkbox" checked={ai} onChange={(e) => setAi(e.target.checked)} style={{ accentColor: "var(--accent)", width: 16, height: 16 }} />AI-assisted triage</label>
          <label className="field" style={{ gridTemplateColumns: "auto 90px", alignItems: "center" }}>Seed<input className="input" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label></div>
        <button className="btn primary lg" onClick={run} disabled={busy}>{busy ? <span className="spinner" /> : <Icon name="play" />}Run scenario</button>
        {status && <div className={`notice ${status.engine_available ? "info" : "warning"}`}><Icon name={status.engine_available ? "check" : "info"} /><span>{status.message}</span></div>}
      </div>
    </Card>
    <div className="stack" style={{ gap: 18 }}>
      {r && <>
        <div className="grid cols-4">
          <Stat icon="users" label="Patients" value={r.patients} hint={`${r.throughput_per_hour}/h · ${r.recaptures} recaptures`} />
          <Stat icon="clock" label="Mean turnaround" value={Math.round(r.average_completion_seconds / 60)} unit="min" hint={`P90 ${Math.round(r.p90_completion_seconds / 60)} min`} />
          <Stat icon="alert" label="Urgent wait" value={Math.round(r.urgent_wait_seconds / 60)} unit="min" hint="Priority queue to graders" />
          <Stat icon="target" label="Bottleneck" value={r.bottleneck} hint={`Cameras ${pct(r.camera_utilization)} · graders ${pct(r.specialist_utilization)}`} />
        </div>
        {cmp && <Card title="AI vs no-AI counterfactual" subtitle="Same patients, same random seed - only the pathway changes">
          <div className="grid cols-3">
            <CompareTile label="Grader reads" a={cmp.with_ai.human_reads} b={cmp.without_ai.human_reads} fmt={(v) => v.toLocaleString()} />
            <CompareTile label="Mean turnaround" a={cmp.with_ai.average_completion_seconds / 60} b={cmp.without_ai.average_completion_seconds / 60} fmt={(v) => `${v.toFixed(0)} min`} />
            <CompareTile label="Overrun past close" a={cmp.with_ai.overrun_minutes} b={cmp.without_ai.overrun_minutes} fmt={(v) => `${v.toFixed(0)} min`} />
          </div>
          <div className="notice info" style={{ marginTop: 14 }}><Icon name="sparkle" /><span><b>{cmp.grader_hours_saved >= 0 ? `${cmp.grader_hours_saved} grader-hours saved` : `${-cmp.grader_hours_saved} extra grader-hours`}</b> per session; turnaround change {cmp.turnaround_change_pct > 0 ? "+" : ""}{cmp.turnaround_change_pct}%.</span></div>
        </Card>}
        <Card title="Hour-by-hour flow" subtitle={r.implementation}>
          <LineChart label="Patients per hour" labels={r.timeline.map((t: any) => `${t.hour}h`)} format={(v) => v.toFixed(0)} yMin={0}
            series={[{ name: "Arrivals", color: "var(--s1)", values: r.timeline.map((t: any) => t.arrivals) }, { name: "Completed", color: "var(--s3)", values: r.timeline.map((t: any) => t.completed) }, { name: "In system", color: "var(--s2)", values: r.timeline.map((t: any) => t.in_system) }]} />
        </Card>
      </>}
      {!r && <Card><Empty icon="flow" title="Running scenario…" /></Card>}
    </div>
  </div>;
}

function CompareTile({ label, a, b, fmt }: { label: string; a: number; b: number; fmt: (v: number) => string }) {
  const max = Math.max(a, b, 1e-9);
  return <div className="card flat"><b style={{ fontSize: 14 }}>{label}</b>
    {[["With AI", a, "var(--s1)"], ["Without AI", b, "var(--s2)"]].map(([n, v, c]) => <div key={n as string} style={{ marginTop: 10 }}>
      <div className="row between" style={{ fontSize: 13 }}><span className="text-2">{n}</span><b className="tabular">{fmt(v as number)}</b></div>
      <div className="progress thin" style={{ marginTop: 4 }}><i style={{ width: `${((v as number) / max) * 100}%`, background: c as string }} /></div></div>)}
  </div>;
}

/* ================================================================== AUDIT */
export function AuditView() {
  const [rows, setRows] = useState<Awaited<ReturnType<typeof api.audit>>>([]);
  const { navigate } = useApp();
  useEffect(() => { api.audit().then(setRows).catch(() => undefined); }, []);
  return <Card title="Audit log" subtitle="Append-only record of every AI result, clinician read, adjudication and training action">
    {rows.length ? <div className="table-wrap"><table className="table"><thead><tr><th>When</th><th>Event</th><th>Actor</th><th>Case</th><th>Detail</th></tr></thead>
      <tbody>{rows.map((a) => <tr key={a.id} className={a.screening_id ? "clickable" : ""} onClick={() => a.screening_id && navigate({ view: "case", id: a.screening_id })}>
        <td className="muted" style={{ whiteSpace: "nowrap" }}>{new Date(a.created_at.replace(" ", "T") + "Z").toLocaleString()}</td>
        <td><span className="badge neutral">{a.event}</span></td><td>{a.actor}</td><td className="mono">{a.screening_id?.slice(0, 8) ?? "—"}</td>
        <td className="text-2" style={{ fontSize: 13 }}>{Object.entries(a.detail).map(([k, v]) => `${k}: ${String(v)}`).join(" · ")}</td></tr>)}</tbody></table></div>
      : <Empty icon="shield" title="No events yet" />}
  </Card>;
}
