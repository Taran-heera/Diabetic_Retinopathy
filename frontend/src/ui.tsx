import { ReactNode, useEffect, useRef, useState } from "react";
import { GRADES, outcomeMeta, statusMeta } from "./api";

/* ------------------------------------------------------------------ icons */
const paths: Record<string, string> = {
  home: "M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
  scan: "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M7 12h10",
  queue: "M4 6h16M4 12h10M4 18h7M17 15l2 2 4-4",
  chart: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  cpu: "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2zM9 9h6v6H9z",
  database: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6",
  flow: "M5 4h4v4H5zM15 4h4v4h-4zM10 16h4v4h-4zM7 8v3h10V8M12 11v5",
  shield: "M12 3 4 6v6c0 5 3.4 8.3 8 9 4.6-.7 8-4 8-9V6z M9 12l2 2 4-4",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4",
  sun: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
  moon: "M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z",
  menu: "M4 6h16M4 12h16M4 18h16",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3",
  check: "M5 12l5 5 9-10",
  alert: "M12 3 2 20h20zM12 10v4M12 17h.01",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  eyeOff: "M3 3l18 18M10.6 5.1A10.5 10.5 0 0 1 12 5c6.4 0 10 7 10 7a17 17 0 0 1-3.2 4.1M6.6 6.6C3.8 8.4 2 12 2 12s3.6 7 10 7a9.7 9.7 0 0 0 5.4-1.6M9.9 9.9a3 3 0 0 0 4.2 4.2",
  camera: "M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1zM12 10a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7z",
  info: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 11v6M12 7.5h.01",
  file: "M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8zM14 3v5h5M9 13h6M9 17h6",
  play: "M7 4v16l13-8z",
  pause: "M7 4h4v16H7zM13 4h4v16h-4z",
  users: "M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM2 21a7 7 0 0 1 14 0M16 3.1a4 4 0 0 1 0 7.8M18 14a6 6 0 0 1 4 7",
  gavel: "M14 4l6 6M11 7l6 6M8 10l-5 5 3 3 5-5M12.5 5.5l6 6M3 21h10",
  sparkle: "M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z",
  arrowRight: "M5 12h14M13 6l6 6-6 6",
  arrowLeft: "M19 12H5M11 6l-6 6 6 6",
  refresh: "M20 11A8 8 0 0 0 6 6.3L4 8M4 4v4h4M4 13a8 8 0 0 0 14 4.7l2-1.7M20 20v-4h-4",
  layers: "M12 3 2 8l10 5 10-5zM2 13l10 5 10-5M2 17l10 5 10-5",
  clock: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7v5l3 2",
  bolt: "M13 2 4 14h7l-1 8 9-12h-7z",
  x: "M6 6l12 12M18 6 6 18",
  target: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10zM12 11a1 1 0 1 0 0 2 1 1 0 0 0 0-2z",
  download: "M12 4v12M7 11l5 5 5-5M4 20h16",
  user: "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM4 21a8 8 0 0 1 16 0",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01",
};
export function Icon({ name, title }: { name: keyof typeof paths | string; title?: string }) {
  // Default 1.2em size; contextual CSS rules (e.g. `.btn svg`) override these presentation attributes.
  return <svg width="1.2em" height="1.2em" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" style={{ flex: "none", verticalAlign: "-0.2em" }} aria-hidden={title ? undefined : true} role={title ? "img" : undefined}>
    {title && <title>{title}</title>}<path d={paths[name] ?? paths.info} />
  </svg>;
}

export function RetinaMark() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
    <path d="M1.5 12S5.5 4.5 12 4.5 22.5 12 22.5 12 18.5 19.5 12 19.5 1.5 12 1.5 12z" />
    <circle cx="12" cy="12" r="4.2" /><circle cx="12" cy="12" r="1.6" fill="currentColor" />
  </svg>;
}

/* Animated decorative retina for hero panels */
export function EyeArt() {
  return <svg className="eye-art" viewBox="0 0 200 200" aria-hidden="true">
    <defs>
      <radialGradient id="fundus" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stopColor="#f6a04d" /><stop offset="60%" stopColor="#c4552b" /><stop offset="100%" stopColor="#4a1608" />
      </radialGradient>
      <radialGradient id="disc" cx="50%" cy="50%" r="50%"><stop offset="0%" stopColor="#fff7d1" /><stop offset="100%" stopColor="#f7c561" /></radialGradient>
    </defs>
    <g className="spin"><circle cx="100" cy="100" r="96" fill="none" stroke="var(--accent)" strokeOpacity=".35" strokeDasharray="2 8" strokeWidth="2" /></g>
    <g className="breath">
      <circle cx="100" cy="100" r="78" fill="url(#fundus)" />
      <circle cx="132" cy="92" r="13" fill="url(#disc)" />
      <circle cx="88" cy="104" r="8" fill="#5a1a08" opacity=".55" />
      {["M132 92 C110 70 80 60 40 62", "M132 92 C112 116 80 140 46 142", "M132 92 C118 60 100 40 82 30", "M132 92 C120 128 104 156 92 170", "M132 92 C96 88 70 96 26 104"].map((d) =>
        <path key={d} d={d} fill="none" stroke="#7a1c0a" strokeWidth="2.4" strokeLinecap="round" opacity=".75" />)}
    </g>
    <circle cx="100" cy="100" r="80" fill="none" stroke="var(--accent)" strokeWidth="2" opacity=".7" />
  </svg>;
}

/* ------------------------------------------------------------------ primitives */
export function Card({ children, className = "", title, subtitle, action }: { children: ReactNode; className?: string; title?: ReactNode; subtitle?: ReactNode; action?: ReactNode }) {
  return <section className={`card ${className}`}>
    {(title || action) && <div className="card-head"><div>{title && <h2>{title}</h2>}{subtitle && <p>{subtitle}</p>}</div>{action}</div>}
    {children}
  </section>;
}

export function Stat({ icon, label, value, unit, hint }: { icon: string; label: string; value: ReactNode; unit?: string; hint?: ReactNode }) {
  return <div className="card stat"><span className="label"><Icon name={icon} />{label}</span><span className="value">{value}{unit && <small>{unit}</small>}</span>{hint && <span className="hint">{hint}</span>}</div>;
}

export function OutcomeBadge({ outcome }: { outcome: string }) {
  const meta = outcomeMeta[outcome] ?? { label: outcome.replace(/_/g, " ").toLowerCase(), tone: "neutral", icon: "info" };
  return <span className={`badge ${meta.tone}`}><Icon name={meta.icon} />{meta.label}</span>;
}

export function StatusBadge({ status }: { status: string }) {
  const meta = statusMeta[status] ?? { label: status, tone: "neutral" as const };
  const icon = meta.tone === "good" ? "check" : meta.tone === "critical" ? "gavel" : meta.tone === "serious" ? "camera" : "clock";
  return <span className={`badge ${meta.tone}`}><Icon name={icon} />{meta.label}</span>;
}

export function GradeChip({ grade }: { grade: number | null | undefined }) {
  if (grade == null) return <span className="muted">—</span>;
  return <span className="grade-chip"><i style={{ background: `var(--g${grade})` }} />{GRADES[grade]}</span>;
}

export function Ring({ value, label, size = 128 }: { value: number; label: string; size?: number }) {
  const r = 52, c = 2 * Math.PI * r;
  return <div className="ring" style={{ "--size": `${size}px` } as React.CSSProperties} role="img" aria-label={`${label} ${Math.round(value * 100)}%`}>
    <svg viewBox="0 0 120 120"><circle className="track" cx="60" cy="60" r={r} strokeWidth="10" fill="none" />
      <circle className="value" cx="60" cy="60" r={r} strokeWidth="10" fill="none" strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - Math.max(0, Math.min(1, value)))} /></svg>
    <div className="center"><b>{Math.round(value * 100)}%</b><span>{label}</span></div>
  </div>;
}

export function Progress({ value, thin }: { value: number; thin?: boolean }) {
  return <div className={`progress ${thin ? "thin" : ""}`} role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} /></div>;
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: ReactNode; count?: number }[]; onChange: (v: T) => void; label: string }) {
  return <div className="segmented" role="group" aria-label={label}>{options.map((o) =>
    <button key={o.value} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>{o.label}{o.count != null && <span className="count">{o.count}</span>}</button>)}</div>;
}

export function Empty({ icon = "sparkle", title, children, action }: { icon?: string; title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="empty"><Icon name={icon} /><h3>{title}</h3>{children && <p>{children}</p>}{action}</div>;
}

export function useCountUp(target: number, ms = 900) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setValue(target); return; }
    const start = performance.now(); let frame = 0;
    const tick = (now: number) => { const t = Math.min(1, (now - start) / ms); setValue(target * (1 - Math.pow(1 - t, 3))); if (t < 1) frame = requestAnimationFrame(tick); };
    frame = requestAnimationFrame(tick); return () => cancelAnimationFrame(frame);
  }, [target, ms]);
  return value;
}

export function CountUp({ value, digits = 0, suffix = "" }: { value: number; digits?: number; suffix?: string }) {
  const v = useCountUp(value);
  return <>{v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}{suffix}</>;
}

/* ------------------------------------------------------------------ charts
   Thin marks, rounded data-ends, 2px surface gaps, recessive grid,
   legend for >= 2 series plus direct end-labels, hover tooltip on every mark. */
type Series = { name: string; color: string; values: (number | null)[] };

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null); const [w, setW] = useState(600);
  useEffect(() => { if (!ref.current) return; const ro = new ResizeObserver(([e]) => setW(e.contentRect.width)); ro.observe(ref.current); return () => ro.disconnect(); }, []);
  return [ref, w];
}

export function LineChart({ series, labels, height = 220, yMin, yMax, format = (v) => v.toFixed(2), label }: { series: Series[]; labels: string[]; height?: number; yMin?: number; yMax?: number; format?: (v: number) => string; label: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 44, r: 92, t: 12, b: 28 };
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const lo = yMin ?? Math.min(0, ...all), hi = yMax ?? Math.max(1e-9, ...all);
  const w = Math.max(200, width), h = height;
  const x = (i: number) => pad.l + (labels.length <= 1 ? (w - pad.l - pad.r) / 2 : (i / (labels.length - 1)) * (w - pad.l - pad.r));
  const y = (v: number) => pad.t + (1 - (v - lo) / (hi - lo || 1)) * (h - pad.t - pad.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => lo + t * (hi - lo));
  // End-of-line labels: sort by y and push apart so they never overlap (min 14px gap).
  const endY = new Map<string, number>();
  series.map((s) => { const i = s.values.map((v) => v != null).lastIndexOf(true); return { name: s.name, y: i < 0 ? null : y(s.values[i] as number) + 4 }; })
    .filter((e): e is { name: string; y: number } => e.y != null).sort((a, b) => a.y - b.y)
    .forEach((e, i, arr) => { e.y = i === 0 ? e.y : Math.max(e.y, arr[i - 1].y + 14); endY.set(e.name, e.y); });
  const overflow = Math.max(0, ...[...endY.values()].map((v) => v - (h - pad.b + 4)));
  if (overflow > 0) endY.forEach((v, k) => endY.set(k, v - overflow));
  return <div ref={ref} style={{ position: "relative" }}>
    {series.length > 1 && <div className="legend" style={{ marginBottom: 8 }}>{series.map((s) => <span key={s.name}><i className="line" style={{ background: s.color }} />{s.name}</span>)}</div>}
    <svg className="chart" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label}
      onMouseLeave={() => setHover(null)}
      onMouseMove={(e) => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(); const px = ((e.clientX - r.left) / r.width) * w;
        let best = 0; labels.forEach((_, i) => { if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i; }); setHover(best); }}>
      {ticks.map((t) => <g key={t}><line className="gridline" x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} /><text x={pad.l - 8} y={y(t) + 4} textAnchor="end">{format(t)}</text></g>)}
      {labels.map((l, i) => (labels.length <= 12 || i % Math.ceil(labels.length / 12) === 0) && <text key={i} x={x(i)} y={h - 8} textAnchor="middle">{l}</text>)}
      {hover != null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={h - pad.b} stroke="var(--border-strong)" strokeDasharray="3 3" />}
      {series.map((s) => {
        const pts = s.values.map((v, i) => (v == null ? null : [x(i), y(v)] as const)).filter(Boolean) as (readonly [number, number])[];
        const last = [...s.values].reverse().find((v) => v != null);
        return <g key={s.name}>
          <polyline fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" points={pts.map((p) => p.join(",")).join(" ")} />
          {pts.length <= 30 && pts.map(([px, py], i) => <circle key={i} cx={px} cy={py} r="4" fill={s.color} stroke="var(--surface)" strokeWidth="2" />)}
          {last != null && pts.length > 0 && <text className="lbl" x={pts[pts.length - 1][0] + 10} y={endY.get(s.name) ?? pts[pts.length - 1][1] + 4}>{s.name} {format(last)}</text>}
        </g>;
      })}
    </svg>
    {hover != null && <div className="chart-tip" style={{ left: `${(x(hover) / w) * 100}%`, top: 10 }}>
      <b>{labels[hover]}</b>{series.map((s) => <div key={s.name}><i style={{ background: s.color }} />{s.name}: {s.values[hover] == null ? "—" : format(s.values[hover] as number)}</div>)}
    </div>}
  </div>;
}

export function BarChart({ data, height = 200, color = "var(--s1)", format = (v) => String(v), label, colors }: { data: { label: string; value: number }[]; height?: number; color?: string; colors?: string[]; format?: (v: number) => string; label: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 8, r: 8, t: 22, b: 26 };
  const w = Math.max(200, width), h = height;
  const max = Math.max(1, ...data.map((d) => d.value));
  const slot = (w - pad.l - pad.r) / Math.max(1, data.length);
  const bw = Math.min(46, slot - 2);
  return <div ref={ref} style={{ position: "relative" }}>
    <svg className="chart" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label} onMouseLeave={() => setHover(null)}>
      <line className="axis-line" x1={pad.l} x2={w - pad.r} y1={h - pad.b} y2={h - pad.b} />
      {data.map((d, i) => {
        const bh = (d.value / max) * (h - pad.t - pad.b); const x = pad.l + i * slot + (slot - bw) / 2; const y = h - pad.b - bh;
        const r = Math.min(4, bh / 2, bw / 2);
        return <g key={d.label} onMouseEnter={() => setHover(i)}>
          <rect x={pad.l + i * slot} y={pad.t} width={slot} height={h - pad.t - pad.b} fill="transparent" />
          {bh > 0 && <path d={`M${x},${h - pad.b} V${y + r} Q${x},${y} ${x + r},${y} H${x + bw - r} Q${x + bw},${y} ${x + bw},${y + r} V${h - pad.b} Z`} fill={colors?.[i] ?? color} opacity={hover == null || hover === i ? 1 : 0.55} />}
          {(data.length <= 8 || hover === i) && <text className="lbl" x={x + bw / 2} y={y - 6} textAnchor="middle">{format(d.value)}</text>}
          {(data.length <= 14 || i % Math.ceil(data.length / 14) === 0) && <text x={x + bw / 2} y={h - 8} textAnchor="middle">{d.label}</text>}
        </g>;
      })}
    </svg>
    {hover != null && <div className="chart-tip" style={{ left: `${((pad.l + hover * slot + slot / 2) / w) * 100}%`, top: 16 }}><b>{data[hover].label}</b><div>{format(data[hover].value)}</div></div>}
  </div>;
}

/* horizontal stacked bars: rows x segments (2px surface gaps between segments) */
export function StackedBars({ rows, segments, label }: { rows: { label: string; values: number[] }[]; segments: { name: string; color: string }[]; label: string }) {
  const [hover, setHover] = useState<string | null>(null);
  return <div role="img" aria-label={label}>
    <div className="legend" style={{ marginBottom: 12 }}>{segments.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</div>
    <div className="stack" style={{ gap: 10 }}>
      {rows.map((row) => { const total = row.values.reduce((a, b) => a + b, 0) || 1; return <div key={row.label} style={{ display: "grid", gridTemplateColumns: "120px 1fr 70px", gap: 12, alignItems: "center", fontSize: 14 }}>
        <span className="text-2">{row.label}</span>
        <div style={{ display: "flex", gap: 2, height: 18 }}>{row.values.map((v, i) => v > 0 && <div key={i} title={`${segments[i].name}: ${v.toLocaleString()} (${((v / total) * 100).toFixed(1)}%)`}
          onMouseEnter={() => setHover(`${row.label}|${i}`)} onMouseLeave={() => setHover(null)}
          style={{ flex: v, background: segments[i].color, borderRadius: i === 0 ? "4px 0 0 4px" : i === row.values.length - 1 ? "0 4px 4px 0" : 0, opacity: hover && hover !== `${row.label}|${i}` ? 0.55 : 1, minWidth: 3 }} />)}</div>
        <b className="tabular" style={{ textAlign: "right" }}>{total.toLocaleString()}</b>
      </div>; })}
    </div>
  </div>;
}

export function ConfusionMatrix({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0) || 1);
  return <div>
    <div className="matrix" style={{ gridTemplateColumns: `90px repeat(${labels.length}, 1fr)` }} role="table" aria-label="Confusion matrix: rows true grade, columns predicted grade">
      <div className="h">true ↓ / pred →</div>{labels.map((l) => <div className="h" key={l}>{l}</div>)}
      {matrix.map((row, i) => [<div className="h" key={`h${i}`}>{labels[i]}</div>, ...row.map((v, j) => {
        const share = v / rowSums[i];
        return <div key={`${i}-${j}`} title={`True ${labels[i]} → predicted ${labels[j]}: ${v} (${(share * 100).toFixed(1)}% of row)`}
          style={{ background: `color-mix(in srgb, var(--s1) ${Math.round(share * 85)}%, var(--surface-2))`, color: share > 0.45 ? "#fff" : "var(--text)", outline: i === j ? "2px solid var(--border-strong)" : undefined }}>{v}</div>;
      })])}
    </div>
    <p className="muted" style={{ fontSize: 12.5, marginTop: 8 }}>Cell shade = share of the true-grade row. Diagonal = correct.</p>
  </div>;
}
