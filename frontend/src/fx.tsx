/* Pointer-driven effects: the fundoscope hero and the card proximity glow.
   Everything here is decorative: it is aria-hidden, idles when the tab is hidden, switches off for
   touch pointers, and freezes under prefers-reduced-motion. */
import { useEffect, useRef, useState } from "react";
import { api, duration, timeAgo, type CaseSummary, type Stats, type TrainingStatus } from "./api";
import { useApp } from "./context";

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const finePointer = () => matchMedia("(pointer: fine)").matches;

/** Card borders light up as the pointer approaches, even before it enters the card. */
export function useProximityGlow(selector = ".card", reach = 160) {
  useEffect(() => {
    if (!finePointer() || reducedMotion()) return;
    let raf = 0, x = -1e4, y = -1e4;
    const lit = new Set<HTMLElement>();
    const frame = () => {
      raf = 0;
      const next = new Set<HTMLElement>();
      document.querySelectorAll<HTMLElement>(selector).forEach((el) => {
        const r = el.getBoundingClientRect();
        if (r.bottom < 0 || r.top > innerHeight) return;
        const dx = Math.max(r.left - x, 0, x - r.right), dy = Math.max(r.top - y, 0, y - r.bottom);
        const d = Math.hypot(dx, dy);
        if (d > reach) return;
        el.style.setProperty("--gx", `${x - r.left}px`);
        el.style.setProperty("--gy", `${y - r.top}px`);
        el.style.setProperty("--ga", (1 - d / reach).toFixed(3));
        // Tilt-enabled tiles lean toward the pointer while it is inside them (max 5 degrees).
        if (el.classList.contains("stat")) {
          const inside = d === 0;
          el.style.setProperty("--rx", inside ? `${(-((y - r.top) / r.height - 0.5) * 10).toFixed(2)}deg` : "0deg");
          el.style.setProperty("--ry", inside ? `${(((x - r.left) / r.width - 0.5) * 10).toFixed(2)}deg` : "0deg");
        }
        next.add(el);
      });
      lit.forEach((el) => { if (!next.has(el)) { el.style.setProperty("--ga", "0"); el.style.setProperty("--rx", "0deg"); el.style.setProperty("--ry", "0deg"); } });
      lit.clear(); next.forEach((el) => lit.add(el));
    };
    const move = (e: PointerEvent) => { x = e.clientX; y = e.clientY; if (!raf) raf = requestAnimationFrame(frame); };
    const leave = () => { x = y = -1e4; if (!raf) raf = requestAnimationFrame(frame); };
    addEventListener("pointermove", move, { passive: true });
    addEventListener("scroll", () => { if (!raf) raf = requestAnimationFrame(frame); }, { passive: true });
    document.addEventListener("pointerleave", leave);
    return () => { removeEventListener("pointermove", move); document.removeEventListener("pointerleave", leave); cancelAnimationFrame(raf); };
  }, [selector, reach]);
}

// ---------------------------------------------------------------- fundoscope

const C = 120, R = 84;              // centre and fundus radius in SVG units (viewBox 240)
const DISC = { x: 158, y: 112 };    // optic disc
const MAC = { x: 104, y: 118 };     // macula

// Major vessels leave the disc: temporal arcades curve around the macula, nasal branches run right.
const VEINS = [
  "M158 112 C140 88 118 78 92 80 C74 82 58 90 46 100",
  "M158 112 C142 140 118 152 92 152 C76 152 60 146 48 136",
  "M158 112 C164 90 170 72 180 56",
  "M158 112 C166 132 172 150 182 166",
  "M158 112 C176 108 192 110 202 116",
];
const ARTERIES = [
  "M158 112 C138 94 116 86 96 88 C80 90 66 96 54 106",
  "M158 112 C140 132 118 144 96 145 C80 146 66 140 54 130",
  "M158 112 C168 94 178 80 190 70",
  "M158 112 C168 128 178 142 190 154",
  "M120 82 C112 70 104 62 92 56", "M112 150 C106 162 98 170 86 176",
  "M92 80 C88 92 86 100 88 108", "M92 152 C88 142 86 134 88 128",
];
// Lesions are only visible inside the scope beam.
type Lesion = { x: number; y: number; kind: "ma" | "hem" | "ex" | "cws" };
const LESIONS: Lesion[] = [
  { x: 92, y: 104, kind: "ma" }, { x: 116, y: 132, kind: "ma" }, { x: 80, y: 126, kind: "ma" }, { x: 128, y: 100, kind: "ma" },
  { x: 70, y: 110, kind: "hem" }, { x: 122, y: 150, kind: "hem" },
  { x: 108, y: 96, kind: "ex" }, { x: 112, y: 100, kind: "ex" }, { x: 104, y: 99, kind: "ex" }, { x: 86, y: 138, kind: "ex" },
  { x: 136, y: 76, kind: "cws" },
];
const LESION_NAME = { ma: "microaneurysm", hem: "haemorrhage", ex: "hard exudate", cws: "cotton-wool spot" };
const BEAM = 34;

export function Fundoscope() {
  const wrap = useRef<HTMLDivElement>(null);
  const [s, setS] = useState({ lx: MAC.x, ly: MAC.y, prox: 0, inside: false, spin: 0, tx: 0, ty: 0 });
  const [flash, setFlash] = useState(0);
  const target = useRef({ x: MAC.x, y: MAC.y, prox: 0, inside: false, tx: 0, ty: 0, active: false });

  useEffect(() => {
    const still = reducedMotion();
    const onMove = (e: PointerEvent) => {
      const el = wrap.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      const k = 240 / r.width;
      const sx = (e.clientX - r.left) * k, sy = (e.clientY - r.top) * k;
      const d = Math.hypot(sx - C, sy - C);
      const t = target.current;
      t.prox = Math.max(0, Math.min(1, 1 - (d - R) / 260));
      t.inside = d < R;
      t.active = t.prox > 0;
      // Beam follows the pointer, clamped inside the fundus.
      const a = Math.atan2(sy - C, sx - C), lim = Math.min(d, R - 10);
      t.x = C + Math.cos(a) * lim; t.y = C + Math.sin(a) * lim;
      t.tx = Math.max(-1, Math.min(1, (sx - C) / 240)) * t.prox;
      t.ty = Math.max(-1, Math.min(1, (sy - C) / 240)) * t.prox;
    };
    const onLeave = () => { target.current.active = false; target.current.prox = 0; target.current.inside = false; };
    addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("pointerleave", onLeave);
    if (still) return () => { removeEventListener("pointermove", onMove); document.removeEventListener("pointerleave", onLeave); };

    let raf = 0, spin = 0, cur = { x: MAC.x, y: MAC.y, prox: 0, tx: 0, ty: 0 };
    const t0 = performance.now();
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      if (document.hidden) return;
      const t = target.current, time = (now - t0) / 1000;
      // Idle: the beam drifts slowly across the posterior pole.
      const gx = t.active ? t.x : C - 8 + Math.sin(time * 0.45) * 38;
      const gy = t.active ? t.y : C + Math.sin(time * 0.31 + 1) * 26;
      const e = 0.14;
      cur = { x: cur.x + (gx - cur.x) * e, y: cur.y + (gy - cur.y) * e, prox: cur.prox + (t.prox - cur.prox) * 0.08,
        tx: cur.tx + (t.tx - cur.tx) * 0.1, ty: cur.ty + (t.ty - cur.ty) * 0.1 };
      spin = (spin + 0.08 + cur.prox * 0.9) % 360;
      setS({ lx: cur.x, ly: cur.y, prox: cur.prox, inside: t.inside, spin, tx: cur.tx, ty: cur.ty });
    };
    raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); removeEventListener("pointermove", onMove); document.removeEventListener("pointerleave", onLeave); };
  }, []);

  const inBeam = LESIONS.filter((l) => Math.hypot(l.x - s.lx, l.y - s.ly) < BEAM);
  const bearing = (Math.atan2(s.ly - C, s.lx - C) * 180) / Math.PI;
  const ticks = Array.from({ length: 72 }, (_, i) => i * 5);
  const angDist = (a: number) => Math.abs(((a - bearing + 540) % 360) - 180);
  const nx = ((s.lx - (C - R)) / (2 * R)).toFixed(2), ny = ((s.ly - (C - R)) / (2 * R)).toFixed(2);

  return (
    <div className="scope" ref={wrap} aria-hidden="true" onClick={() => setFlash((f) => f + 1)}
      style={{ transform: `perspective(700px) rotateY(${s.tx * 14}deg) rotateX(${-s.ty * 14}deg)` }}>
      <svg viewBox="0 0 240 240">
        <defs>
          <radialGradient id="sc-fundus" cx="46%" cy="50%" r="56%">
            <stop offset="0%" stopColor="#f19a4c" /><stop offset="55%" stopColor="#c9562a" /><stop offset="100%" stopColor="#5b1a09" />
          </radialGradient>
          <radialGradient id="sc-disc"><stop offset="0%" stopColor="#fffbe6" /><stop offset="55%" stopColor="#ffd98a" /><stop offset="100%" stopColor="#f2a65a" stopOpacity="0" /></radialGradient>
          <radialGradient id="sc-mac"><stop offset="0%" stopColor="#3d0f05" stopOpacity=".75" /><stop offset="100%" stopColor="#3d0f05" stopOpacity="0" /></radialGradient>
          <radialGradient id="sc-beam">
            <stop offset="0%" stopColor="#fff" stopOpacity="1" /><stop offset="62%" stopColor="#fff" stopOpacity=".9" /><stop offset="100%" stopColor="#fff" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="sc-cws"><stop offset="0%" stopColor="#fffaf0" stopOpacity=".95" /><stop offset="100%" stopColor="#fffaf0" stopOpacity="0" /></radialGradient>
          <clipPath id="sc-clip"><circle cx={C} cy={C} r={R} /></clipPath>
          <mask id="sc-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="240" height="240">
            <circle cx={s.lx} cy={s.ly} r={BEAM + 6} fill="url(#sc-beam)" />
          </mask>
        </defs>

        {/* bearing ticks: the ones facing the beam light up */}
        <g>
          {ticks.map((a) => {
            const near = Math.max(0, 1 - angDist(a) / 40) * (0.25 + s.prox * 0.75);
            const r1 = 104, r2 = a % 30 === 0 ? 112 : 108, rad = (a * Math.PI) / 180;
            return <line key={a} x1={C + Math.cos(rad) * r1} y1={C + Math.sin(rad) * r1} x2={C + Math.cos(rad) * (r2 + near * 4)} y2={C + Math.sin(rad) * (r2 + near * 4)}
              stroke="var(--accent)" strokeWidth={a % 30 === 0 ? 1.6 : 1} strokeOpacity={0.18 + near * 0.82} strokeLinecap="round" />;
          })}
        </g>
        <g style={{ transform: `rotate(${s.spin}deg)`, transformOrigin: "120px 120px" }}>
          <circle cx={C} cy={C} r={96} fill="none" stroke="var(--accent)" strokeOpacity={0.3 + s.prox * 0.4} strokeDasharray="2 7" strokeWidth="1.6" />
          <path d={`M ${C} ${C - 96} A 96 96 0 0 1 ${C + 96} ${C}`} fill="none" stroke="var(--accent)" strokeWidth="2.2" strokeLinecap="round" opacity={s.prox * 0.9} />
        </g>

        <g clipPath="url(#sc-clip)">
          {/* dim fundus, as seen without the scope light */}
          <g>
            <circle cx={C} cy={C} r={R} fill="url(#sc-fundus)" />
            <circle cx={MAC.x} cy={MAC.y} r={20} fill="url(#sc-mac)" />
            {VEINS.map((d) => <path key={d} d={d} fill="none" stroke="#6e1606" strokeWidth="3" strokeLinecap="round" />)}
            {ARTERIES.map((d) => <path key={d} d={d} fill="none" stroke="#a52a12" strokeWidth="1.8" strokeLinecap="round" />)}
            <circle cx={DISC.x} cy={DISC.y} r={15} fill="url(#sc-disc)" />
            <circle cx={C} cy={C} r={R} fill="#120403" opacity=".52" />
          </g>
          {/* lit fundus inside the beam: full brightness plus capillaries and lesions */}
          <g mask="url(#sc-mask)">
            <circle cx={C} cy={C} r={R} fill="url(#sc-fundus)" />
            <circle cx={s.lx} cy={s.ly} r={BEAM} fill="#fff4e0" opacity=".08" />
            <circle cx={MAC.x} cy={MAC.y} r={20} fill="url(#sc-mac)" />
            <circle cx={MAC.x} cy={MAC.y} r={1.6} fill="#ffe7c2" opacity=".9" />
            {VEINS.map((d) => <path key={d} d={d} fill="none" stroke="#7a1a07" strokeWidth="3" strokeLinecap="round" />)}
            {ARTERIES.map((d) => <g key={d}><path d={d} fill="none" stroke="#b8341a" strokeWidth="1.9" strokeLinecap="round" /><path d={d} fill="none" stroke="#ffb49a" strokeWidth=".5" strokeLinecap="round" opacity=".7" /></g>)}
            {Array.from({ length: 26 }, (_, i) => {
              const a = (i / 26) * Math.PI * 2, r0 = 14 + (i % 4) * 6;
              return <path key={i} d={`M${MAC.x + Math.cos(a) * 48} ${MAC.y + Math.sin(a) * 40} Q${MAC.x + Math.cos(a + .3) * (r0 + 10)} ${MAC.y + Math.sin(a + .3) * (r0 + 8)} ${MAC.x + Math.cos(a) * r0} ${MAC.y + Math.sin(a) * r0}`}
                fill="none" stroke="#9b2a12" strokeWidth=".55" opacity=".55" />;
            })}
            {LESIONS.map((l, i) => l.kind === "ma" ? <circle key={i} cx={l.x} cy={l.y} r={1.6} fill="#5e0b04" />
              : l.kind === "hem" ? <ellipse key={i} cx={l.x} cy={l.y} rx={4.2} ry={3.2} fill="#5a0a04" opacity=".85" />
              : l.kind === "ex" ? <circle key={i} cx={l.x} cy={l.y} r={1.9} fill="#ffe16b" stroke="#fff3b0" strokeWidth=".4" />
              : <circle key={i} cx={l.x} cy={l.y} r={7} fill="url(#sc-cws)" />)}
            <circle cx={DISC.x} cy={DISC.y} r={15} fill="url(#sc-disc)" />
            <circle cx={DISC.x - 2} cy={DISC.y} r={5} fill="#fffef6" opacity=".85" />
          </g>
          {/* findings ring markers */}
          {inBeam.map((l, i) => <circle key={i} cx={l.x} cy={l.y} r={l.kind === "cws" ? 9 : l.kind === "hem" ? 7 : 5} fill="none" stroke="var(--accent)" strokeWidth=".9" strokeDasharray="2 2" opacity={0.5 + s.prox * 0.5} />)}
          {/* camera flash */}
          {flash > 0 && <circle key={flash} className="scope-flash" cx={C} cy={C} r={R} fill="#fff" />}
        </g>

        {/* reticle */}
        <g opacity={0.35 + s.prox * 0.65}>
          <circle cx={s.lx} cy={s.ly} r={BEAM} fill="none" stroke="#fff" strokeOpacity=".55" strokeWidth=".8" />
          <path d={`M${s.lx - BEAM - 5} ${s.ly}h8M${s.lx + BEAM - 3} ${s.ly}h8M${s.lx} ${s.ly - BEAM - 5}v8M${s.lx} ${s.ly + BEAM - 3}v8`} stroke="#fff" strokeOpacity=".8" strokeWidth="1" />
          <circle cx={s.lx} cy={s.ly} r={1.4} fill="#fff" />
        </g>
        <circle cx={C} cy={C} r={R + 1} fill="none" stroke="var(--accent)" strokeWidth="2" opacity={0.55 + s.prox * 0.45} />
      </svg>
      <div className="scope-hud" style={{ opacity: 0.55 + s.prox * 0.45 }}>
        <span>x {nx} · y {ny}</span>
        <span>{inBeam.length ? `${inBeam.length} finding${inBeam.length > 1 ? "s" : ""} · ${[...new Set(inBeam.map((l) => LESION_NAME[l.kind]))].join(", ")}` : s.inside ? "no findings in view" : "move to examine"}</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- ambient live widgets

/** Polls a loader while the tab is visible. */
function usePoll<T>(load: () => Promise<T>, ms: number) {
  const [data, setData] = useState<T>();
  const ref = useRef(load);
  ref.current = load;
  useEffect(() => {
    let alive = true;
    const run = () => { if (!document.hidden) ref.current().then((d) => alive && setData(d)).catch(() => undefined); };
    run();
    const t = setInterval(run, ms);
    return () => { alive = false; clearInterval(t); };
  }, [ms]);
  return data;
}

const OPEN = new Set(["awaiting_review", "awaiting_second_read", "adjudication"]);
type Fact = { key: string; tone: "accent" | "warning" | "critical" | "good" | "violet"; label: string; value: string; go?: () => void };

/** Floating top-bar pill that cycles live station facts. Hover pauses it; click opens the related page. */
export function StationPulse() {
  const { navigate, health } = useApp();
  const stats = usePoll<Stats>(() => api.stats(), 20000);
  const training = usePoll<TrainingStatus>(() => api.training(), 15000);
  const cases = usePoll<CaseSummary[]>(() => api.cases(), 30000);
  const [i, setI] = useState(0);
  const [paused, setPaused] = useState(false);

  const facts: Fact[] = [];
  const st = stats?.by_status ?? {};
  const open = (st.awaiting_review ?? 0) + (st.awaiting_second_read ?? 0);
  if (stats) facts.push({ key: "queue", tone: open ? "warning" : "good", label: "Worklist", value: open ? `${open} case${open === 1 ? "" : "s"} awaiting a read` : "All cases read", go: () => navigate({ view: "queue" }) });
  if (st.adjudication) facts.push({ key: "adj", tone: "critical", label: "Adjudication", value: `${st.adjudication} disagreement${st.adjudication === 1 ? "" : "s"} need a senior read`, go: () => navigate({ view: "queue" }) });
  if (training && ["training", "validating", "calibrating"].includes(training.phase))
    facts.push({ key: "train", tone: "violet", label: "Training", value: `Epoch ${training.epoch ?? "—"}/${training.epochs ?? "—"} · ${Math.round((training.progress ?? 0) * 100)}% · ${duration(training.eta_seconds)} left`, go: () => navigate({ view: "training" }) });
  else if (training?.phase === "complete") facts.push({ key: "train", tone: "good", label: "Training", value: "RetinaGrade-B3 training complete", go: () => navigate({ view: "model" }) });
  if (cases?.[0]) facts.push({ key: "last", tone: "accent", label: "Latest", value: `${cases[0].prediction_label || "Ungraded"} · ${timeAgo(cases[0].created_at)}`, go: () => navigate({ view: "case", id: cases[0].id }) });
  if (health) facts.push({ key: "model", tone: "accent", label: "Model", value: `${health.model} · ${health.device.toUpperCase()}`, go: () => navigate({ view: "model" }) });

  useEffect(() => {
    if (paused || facts.length < 2 || reducedMotion()) return;
    const t = setInterval(() => setI((n) => n + 1), 4500);
    return () => clearInterval(t);
  }, [paused, facts.length]);

  if (!facts.length) return null;
  const f = facts[i % facts.length];
  return (
    <button className={`pulse-pill tone-${f.tone}`} onClick={f.go} onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)}
      title="Live station status: hover to pause, click to open">
      <svg className="pulse-wave" viewBox="0 0 120 24" aria-hidden="true">
        <path d="M0 12 H18 L22 6 L26 18 L30 3 L34 21 L38 12 H60 L64 6 L68 18 L72 3 L76 21 L80 12 H120 H138 L142 6 L146 18 L150 3 L154 21 L158 12 H180 L184 6 L188 18 L192 3 L196 21 L200 12 H240" />
      </svg>
      <span className="pulse-label">{f.label}</span>
      <span className="pulse-value" key={f.key + f.value}>{f.value}</span>
      {facts.length > 1 && <span className="pulse-dots" aria-hidden="true">{facts.map((x, n) => <i key={x.key} className={n === i % facts.length ? "on" : ""} />)}</span>}
    </button>
  );
}

const PRIO_COLOR = ["var(--accent)", "var(--warning)", "var(--serious)", "var(--critical)"];

/** Sidebar constellation: each open case is a dot orbiting the queue count; inner rings hold higher priority. */
export function CaseOrbit() {
  const { navigate } = useApp();
  const cases = usePoll<CaseSummary[]>(() => api.cases(), 20000);
  const open = (cases ?? []).filter((c) => OPEN.has(c.status));
  const urgent = open.filter((c) => c.priority >= 3).length;
  const rings = [{ r: 42, p: [3], dur: 18 }, { r: 56, p: [2], dur: 28 }, { r: 70, p: [0, 1], dur: 40 }];
  return (
    <div className="orbit-wrap">
      <button className="orbit" onClick={() => navigate({ view: "queue" })} aria-label={`${open.length} cases awaiting review, ${urgent} urgent. Open worklist.`}>
        <svg viewBox="0 0 160 160">
          <defs>
            <radialGradient id="orb-core"><stop offset="0%" stopColor="var(--accent)" stopOpacity=".28" /><stop offset="100%" stopColor="var(--accent)" stopOpacity="0" /></radialGradient>
          </defs>
          <circle cx="80" cy="80" r="30" fill="url(#orb-core)" className="orbit-core" />
          {rings.map((ring, ri) => {
            const dots = open.filter((c) => ring.p.includes(c.priority)).slice(0, 14);
            return <g key={ri} className="orbit-ring" style={{ animationDuration: `${ring.dur}s`, animationDirection: ri % 2 ? "reverse" : "normal" }}>
              <circle cx="80" cy="80" r={ring.r} fill="none" className="orbit-track" strokeDasharray={ri === 2 ? "1 5" : "2 6"} />
              {dots.map((c, k) => {
                const a = (k / Math.max(dots.length, 1)) * Math.PI * 2 + ri;
                const color = PRIO_COLOR[Math.min(3, c.priority)];
                return <g key={c.id} className={`orbit-dot ${c.priority >= 3 ? "hot" : ""}`} transform={`translate(${80 + Math.cos(a) * ring.r} ${80 + Math.sin(a) * ring.r})`}
                  onClick={(e) => { e.stopPropagation(); navigate({ view: "case", id: c.id }); }}>
                  <title>{`${c.patient_ref || c.file_name} · ${c.prediction_label || "ungraded"} · ${timeAgo(c.created_at)}`}</title>
                  <circle r="9" fill="transparent" />
                  {c.priority >= 3 && <circle r="6" fill={color} className="orbit-halo" />}
                  <circle r={c.priority >= 2 ? 3.6 : 2.8} fill={color} />
                </g>;
              })}
            </g>;
          })}
          <text x="80" y="84" textAnchor="middle" className="orbit-num">{cases ? open.length : "—"}</text>
          <text x="80" y="99" textAnchor="middle" className="orbit-sub">{open.length === 0 && cases ? "all read" : "awaiting"}</text>
        </svg>
      </button>
      <div className="orbit-legend">
        {urgent > 0 ? <span title="Hover a dot for details, click to open the case"><i style={{ background: "var(--critical)" }} />{urgent} urgent</span> : <span><i style={{ background: "var(--good)" }} />No urgent cases</span>}
      </div>
    </div>
  );
}
