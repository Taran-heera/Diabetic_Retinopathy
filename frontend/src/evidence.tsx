import { useRef, useState } from "react";
import { Dme, Explainability, GRADES, Prediction, Quality, Triage, fmtNum, pct } from "./api";
import { Card, Icon, OutcomeBadge, Ring, Segmented } from "./ui";

/* ------------------------------------------------------------------ evidence viewer
   Novel interactions: drag-to-compare divider, live overlay opacity,
   contour mode, attention-peak beacon and quadrant evidence map. */
/* Fundus field of view as a disc in normalised image coordinates (x, y, r as fractions of width, height, height).
   Mirrors backend _fundus_peak so peaks stored before that fix still land on the retina. */
type Disc = { cx: number; cy: number; r: number };
function estimateDisc(img: HTMLImageElement): Disc | null {
  try {
    const W = 128, H = Math.max(1, Math.round(128 * img.naturalHeight / img.naturalWidth));
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d", { willReadFrequently: true }); if (!g) return null;
    g.drawImage(img, 0, 0, W, H);
    const d = g.getImageData(0, 0, W, H).data;
    let n = 0, sx = 0, sy = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const k = (y * W + x) * 4; if (Math.max(d[k], d[k + 1], d[k + 2]) > 20) { n++; sx += x; sy += y; } }
    if (n < 50) return null;
    const r = Math.min(Math.sqrt(n / Math.PI), Math.min(W, H) / 2);
    return { cx: sx / n / W, cy: sy / n / H, r: r / H };
  } catch { return null; }
}
function snapToDisc(p: { x: number; y: number }, disc: Disc | null, ratio: number) {
  const d = disc ?? { cx: 0.5, cy: 0.5, r: Math.min(ratio, 1) / 2 };
  const px = p.x * ratio, py = p.y, cx = d.cx * ratio, cy = d.cy, max = d.r * 0.9;
  const dist = Math.hypot(px - cx, py - cy);
  if (dist <= max) return p;
  const k = max / dist;
  return { x: (cx + (px - cx) * k) / ratio, y: cy + (py - cy) * k };
}

export function EvidenceViewer({ explain }: { explain: Explainability }) {
  const hasLayers = Boolean(explain.base_image && explain.overlay);
  const [mode, setMode] = useState<"compare" | "overlay" | "contour">(hasLayers ? "compare" : "overlay");
  const [split, setSplit] = useState(0.5);
  const [opacity, setOpacity] = useState(0.75);
  const [peak, setPeak] = useState(true);
  const [lensOn, setLensOn] = useState(true);
  const [lens, setLens] = useState<{ x: number; y: number } | null>(null);
  const [ratio, setRatio] = useState(1);
  const [disc, setDisc] = useState<Disc | null>(null);
  // The stage is sized to the image's own aspect ratio, so the peak, divider and lens use image coordinates
  // rather than the letterboxed square frame.
  const stage = useRef<HTMLDivElement>(null);
  const base = explain.base_image ?? explain.heatmap;
  const contour = explain.variants?.contour;
  const q = explain.quadrants;
  const rel = (e: React.PointerEvent) => { const r = stage.current?.getBoundingClientRect(); return r ? { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height } : null; };
  const onMove = (e: React.PointerEvent) => {
    const p = rel(e);
    if (!p) return;
    if (mode === "compare" && e.buttons === 1) { setSplit(Math.min(1, Math.max(0, p.x))); setLens(null); return; }
    const inside = p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1;
    setLens(lensOn && inside && e.pointerType === "mouse" ? p : null);
  };
  const layers = mode === "contour" && contour ? [{ src: contour, o: 1 }]
    : [{ src: base, o: 1 }, ...(hasLayers && mode === "overlay" ? [{ src: explain.overlay!, o: opacity }] : [])];
  const pk = explain.peak ? snapToDisc(explain.peak, disc, ratio) : null;
  const ZOOM = 2.6, LENS = 150;
  const sw = stage.current?.clientWidth ?? 0, sh = stage.current?.clientHeight ?? 0;

  return <div>
    <div className="row between" style={{ marginBottom: 12 }}>
      <Segmented label="Evidence view" value={mode} onChange={setMode} options={[
        ...(hasLayers ? [{ value: "compare" as const, label: "Compare" }] : []),
        { value: "overlay", label: "Heatmap" },
        ...(contour ? [{ value: "contour" as const, label: "Contour" }] : []),
      ]} />
      <div className="row" style={{ gap: 4 }}>
        <button className="btn ghost" onClick={() => setLensOn(!lensOn)} aria-pressed={lensOn} title="Magnifier lens on hover"><Icon name="search" />Lens {lensOn ? "on" : "off"}</button>
        <button className="btn ghost" onClick={() => setPeak(!peak)} aria-pressed={peak}><Icon name="target" />{peak ? "Hide" : "Show"} peak</button>
      </div>
    </div>
    <div className="viewer" onPointerMove={onMove} onPointerLeave={() => setLens(null)}
      onPointerDown={(e) => { if (mode === "compare") { (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId); const p = rel(e); if (p) setSplit(Math.min(1, Math.max(0, p.x))); } }}
      onKeyDown={(e) => { if (mode !== "compare") return; if (e.key === "ArrowLeft") setSplit((s) => Math.max(0, s - 0.05)); if (e.key === "ArrowRight") setSplit((s) => Math.min(1, s + 0.05)); }}
      tabIndex={mode === "compare" ? 0 : -1} role={mode === "compare" ? "slider" : undefined} aria-label={mode === "compare" ? "Compare original and heatmap" : "Grad-CAM evidence"}
      aria-valuenow={mode === "compare" ? Math.round(split * 100) : undefined}
      style={{ cursor: mode === "compare" ? "ew-resize" : lensOn ? "none" : undefined }}>
      <div ref={stage} className="viewer-stage" style={ratio >= 1 ? { width: "100%", aspectRatio: String(ratio) } : { height: "100%", aspectRatio: String(ratio) }}>
        {mode === "contour" && contour ? <img src={contour} alt="Fundus with high-attention contours" /> : <>
          <img src={base} alt="Preprocessed fundus image" onLoad={(e) => { const i = e.currentTarget; if (i.naturalHeight) { setRatio(i.naturalWidth / i.naturalHeight); setDisc(estimateDisc(i)); } }} />
          {hasLayers && <img src={explain.overlay} alt="" style={{ opacity: mode === "overlay" ? opacity : 1, clipPath: mode === "compare" ? `inset(0 0 0 ${split * 100}%)` : undefined }} />}
        </>}
        {mode === "compare" && <div className="divider" style={{ left: `${split * 100}%` }} />}
        {peak && pk && <span className="peak" style={{ left: `${pk.x * 100}%`, top: `${pk.y * 100}%` }} title="Peak attention" />}
        {lens && mode !== "compare" && sw > 0 && <div className="lens" style={{ left: `${lens.x * 100}%`, top: `${lens.y * 100}%`, width: LENS, height: LENS }}>
          {layers.map((l, i) => <div key={i} style={{ backgroundImage: `url(${l.src})`, opacity: l.o, backgroundSize: `${sw * ZOOM}px ${sh * ZOOM}px`, backgroundPosition: `${LENS / 2 - lens.x * sw * ZOOM}px ${LENS / 2 - lens.y * sh * ZOOM}px` }} />)}
          <span>{ZOOM}× · {Math.round(lens.x * 100)}, {Math.round(lens.y * 100)}</span>
        </div>}
      </div>
      {mode === "compare" && <><span className="tag" style={{ left: 10 }}>Original</span><span className="tag" style={{ right: 10 }}>Evidence</span></>}
    </div>
    <div className="viewer-tools">
      {mode === "overlay" && hasLayers && <label className="range">Layer opacity<input type="range" min="0" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>}
      {mode === "compare" && <span className="muted" style={{ fontSize: 13 }}>Drag the divider (or use ← →) to compare.</span>}
      {mode !== "compare" && lensOn && <span className="muted" style={{ fontSize: 13 }}>Hover the image to magnify {ZOOM}×.</span>}
      {q && <div className="row" style={{ marginLeft: "auto", gap: 12 }}>
        <div className="quad" role="img" aria-label="Share of attention per image quadrant">
          {(["upper_left", "upper_right", "lower_left", "lower_right"] as const).map((k) =>
            <div key={k} title={`${k.replace("_", " ")}: ${Math.round(q[k] * 100)}% of attention`} style={{ background: `color-mix(in srgb, #f98e09 ${Math.round(18 + q[k] * 160)}%, #1d1135)` }}>{Math.round(q[k] * 100)}</div>)}
        </div>
        <div style={{ fontSize: 13 }} className="text-2"><b style={{ display: "block", color: "var(--text)" }}>Evidence by quadrant</b>% of attention mass<br />Central window {pct(explain.central_share)}</div>
      </div>}
    </div>
  </div>;
}

/* ------------------------------------------------------------------ ordinal band */
export function GradeBand({ prediction }: { prediction: Prediction }) {
  const set = new Set(prediction.prediction_set_grades);
  const sev = prediction.severity_index;
  return <div className="band">
    {sev != null && <div className="band-marker" style={{ left: `${(Math.min(4, Math.max(0, sev)) + 0.5) * 20}%` }}>severity {sev.toFixed(2)}</div>}
    <div className="band-track">{GRADES.map((g, i) =>
      <div key={g} className={`${set.has(i) ? "in-set" : ""} ${i === prediction.grade ? "top" : ""}`} style={set.has(i) ? { background: `var(--g${i})` } : undefined} title={`${g}: ${pct(prediction.probabilities[i]?.value, 1)}`}>R{i}</div>)}</div>
    <div className="band-labels">{GRADES.map((g) => <span key={g}>{g}</span>)}</div>
  </div>;
}

/* ------------------------------------------------------------------ AI result */
export function AiResult({ prediction, triage, quality, inferenceMs, compact }: { prediction: Prediction; triage: Triage; quality: Quality; inferenceMs?: number; compact?: boolean }) {
  const ordered = prediction.probabilities;
  return <div className="stack" style={{ gap: 16 }}>
    <div className="result-hero">
      <div>
        <div className="row" style={{ marginBottom: 8 }}><OutcomeBadge outcome={triage.outcome} />
          {prediction.calibrated ? <span className="badge accent"><Icon name="shield" />Calibrated</span> : <span className="badge outline">Uncalibrated (legacy)</span>}</div>
        <h2>{prediction.label}</h2>
        <p className="sub">AI grade estimate · referable DR {(prediction.referable_dr ?? prediction.referable) ? <b style={{ color: "var(--critical-ink)" }}>likely</b> : <b style={{ color: "var(--good-ink)" }}>unlikely</b>} ({pct(prediction.referable_probability)} vs {pct(prediction.referable_threshold)} threshold)</p>
      </div>
      <Ring value={prediction.confidence} label="confidence" size={compact ? 104 : 128} />
    </div>

    <div className="card flat">
      <div className="row between" style={{ marginBottom: 4 }}>
        <h3>Plausible grades</h3>
        <span className="badge violet"><Icon name="sparkle" />{Math.round(prediction.set_coverage * 100)}% {prediction.set_guaranteed ? "conformal set" : "probability set"}</span>
      </div>
      <p className="muted" style={{ fontSize: 13.5 }}>
        {prediction.prediction_set.length === 1 ? `The model narrows this image to a single grade.` : `The true grade is one of ${prediction.prediction_set.join(", ")} with ${Math.round(prediction.set_coverage * 100)}% coverage — the case needs a second human read.`}
      </p>
      <GradeBand prediction={prediction} />
    </div>

    {prediction.dme && <DmeCard dme={prediction.dme} />}

    <div className="grid cols-2">
      <div className="card flat">
        <h3 style={{ marginBottom: 10 }}>Grade probabilities</h3>
        {ordered.map((p, i) => <div key={p.label} className={`prob-row ${i === prediction.grade ? "top" : ""}`}>
          <span>{p.label}</span><div className="bar"><i style={{ width: `${p.value * 100}%`, background: `var(--g${i})` }} /></div><b>{pct(p.value, 1)}</b>
        </div>)}
      </div>
      <div className="card flat">
        <h3 style={{ marginBottom: 10 }}>Why this pathway</h3>
        <ul className="reason-list">{triage.reason.map((r) => <li key={r}><Icon name="arrowRight" />{r}</li>)}</ul>
        <dl className="kv" style={{ marginTop: 14 }}>
          <dt>Uncertainty (entropy)</dt><dd>{fmtNum(prediction.normalized_entropy ?? prediction.entropy, 2)}</dd>
          <dt>View disagreement</dt><dd>{fmtNum(prediction.ensemble_disagreement, 4)}</dd>
          <dt>Image quality</dt><dd>{quality.label} · {Math.round(quality.score * 100)}</dd>
          {inferenceMs != null && <><dt>Inference</dt><dd>{inferenceMs} ms</dd></>}
        </dl>
      </div>
    </div>
  </div>;
}

export function DmeCard({ dme }: { dme: Dme }) {
  const p = Math.min(Math.max(dme.probability, 0), 1);
  return <div className={`card flat dme-card ${dme.flag ? "flagged" : ""}`}>
    <div className="row between" style={{ marginBottom: 4 }}>
      <h3>Macular oedema (DME)</h3>
      {dme.flag ? <span className="badge critical"><Icon name="alert" />Possible DME · refer for OCT</span>
        : <span className="badge good"><Icon name="check" />Not detected</span>}
    </div>
    <p className="muted" style={{ fontSize: 13.5 }}>
      {dme.flag ? "Signs consistent with macular oedema. Refer for OCT to confirm, whatever the DR grade."
        : "No photographic signs of macular oedema above the screening threshold."}
    </p>
    <div className="dme-meter" role="meter" aria-label="Macular oedema probability" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)}>
      <div className="track"><i style={{ width: `${p * 100}%` }} /><span className="tick" style={{ left: `${dme.threshold * 100}%` }} title={`Threshold ${pct(dme.threshold)}`} /></div>
      <b>{pct(p)}</b>
    </div>
    <div className="dme-scale"><span>0%</span><span style={{ left: `${dme.threshold * 100}%` }}>threshold {pct(dme.threshold)}</span><span>100%</span></div>
    <p className="muted" style={{ fontSize: 12.5, marginTop: 8 }}>{dme.note}</p>
  </div>;
}

export function QualityCard({ quality }: { quality: Quality }) {
  const tone = quality.label === "Good" ? "good" : quality.label === "Usable" ? "accent" : quality.label === "Recapture" ? "serious" : "critical";
  const names: Record<string, string> = { field_of_view: "Field of view", sharpness: "Sharpness", exposure: "Exposure", uniformity: "Illumination", contrast: "Contrast" };
  return <Card title="Quality gate" subtitle="Checked before any grading" action={<span className={`badge ${tone}`}><Icon name={tone === "good" || tone === "accent" ? "check" : "camera"} />{quality.label} · {Math.round(quality.score * 100)}</span>}>
    <div className="quality-bars">{Object.entries(quality.components ?? {}).map(([k, v]) =>
      <div key={k}><span>{names[k] ?? k}</span><div className="progress thin"><i style={{ width: `${v * 100}%`, background: v < 0.45 ? "var(--serious)" : undefined }} /></div><b>{Math.round(v * 100)}</b></div>)}</div>
    <ul className="reason-list" style={{ marginTop: 14 }}>{quality.reasons.map((r) => <li key={r}><Icon name={quality.reasons[0]?.startsWith("No quality") ? "check" : "alert"} />{r}</li>)}</ul>
  </Card>;
}

export function ExplainCopy({ explain }: { explain: Explainability }) {
  return <div className="stack" style={{ gap: 10, fontSize: 14 }}>
    <p className="text-2">{explain.focus_summary}</p>
    <p className="text-2">{explain.interpretation}</p>
    <div className="notice info"><Icon name="info" /><span>{explain.limitations}</span></div>
    <dl className="kv"><dt>Method</dt><dd style={{ fontWeight: 500 }}>{explain.method}</dd><dt>High-attention area</dt><dd>{explain.attention_percent}% of retina</dd></dl>
  </div>;
}
