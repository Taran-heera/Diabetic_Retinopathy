import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import { api, API_URL, Health, Reviewer } from "./api";
import { Ctx, hashToRoute, Route, routeToHash, Toast } from "./context";
import { Icon, RetinaMark } from "./ui";
import { CaseView, initials, Overview, Queue, Screening } from "./views-clinical";
import { AuditView, DatasetView, ModelView, SimulationView, Training } from "./views-lab";
import { CaseOrbit, StationPulse, useProximityGlow } from "./fx";

const NAV = [
  { group: "Clinical", items: [
    { view: "overview", label: "Overview", icon: "home", title: "Screening overview", sub: "Workload, agreement and model status at a glance." },
    { view: "screen", label: "New screening", icon: "scan", title: "New screening", sub: "Quality gate → calibrated grade → evidence → routed to the right number of reads.", key: "N" },
    { view: "queue", label: "Review worklist", icon: "queue", title: "Review worklist", sub: "Blind independent reads, consensus and adjudication across clinicians.", key: "W" },
  ] },
  { group: "Model & research", items: [
    { view: "training", label: "Training monitor", icon: "cpu", title: "Training monitor", sub: "Live, pause-safe training of RetinaGrade-B3 on 38k fundus images." },
    { view: "model", label: "Model card", icon: "shield", title: "Model card", sub: "Calibration, conformal coverage and held-out performance — the evidence behind each estimate." },
    { view: "dataset", label: "Dataset registry", icon: "database", title: "Dataset registry", sub: "Verified, patient-level split image pool." },
    { view: "simulation", label: "Pathway simulation", icon: "flow", title: "Pathway simulation", sub: "What-if capacity planning for an AI-assisted screening clinic (Python DES, MATLAB-compatible)." },
    { view: "audit", label: "Audit log", icon: "list", title: "Audit log", sub: "Who did what, when — for every case." },
  ] },
];
const ALL = NAV.flatMap((g) => g.items);
const ROLES = ["Ophthalmologist", "Retina specialist", "Optometrist", "Senior grader", "Trainee grader"];
const ROLE_HINT: Record<string, string> = {
  "Ophthalmologist": "Can read and adjudicate disagreements.",
  "Retina specialist": "Can read and adjudicate disagreements.",
  "Senior grader": "Can read and adjudicate disagreements.",
  "Optometrist": "Can read cases. Cannot adjudicate disagreements.",
  "Trainee grader": "Reads only. A case stays open until a qualified grader also reads it, and trainees cannot adjudicate.",
};

function loadReviewer(): Reviewer {
  try { const r = JSON.parse(localStorage.getItem("rg-reviewer") ?? ""); if (r?.id && r?.name) return r; } catch { /* first run */ }
  return { id: `r-${Math.random().toString(36).slice(2, 8)}`, name: "Dr. Reader", role: "Ophthalmologist" };
}

function App() {
  useProximityGlow();
  const [route, setRoute] = useState<Route>(() => hashToRoute(location.hash));
  const [theme, setTheme] = useState<"light" | "dark">(() => (localStorage.getItem("rg-theme") as "light" | "dark") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const [reviewer, setReviewer] = useState<Reviewer>(loadReviewer);
  const [reviewerOpen, setReviewerOpen] = useState(() => !localStorage.getItem("rg-reviewer"));
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [navOpen, setNavOpen] = useState(false);
  const [health, setHealth] = useState<Health>();
  const [offline, setOffline] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [counts, setCounts] = useState<{ open: number; adjudication: number }>({ open: 0, adjudication: 0 });

  useEffect(() => { const on = () => { setRoute(hashToRoute(location.hash)); setNavOpen(false); window.scrollTo({ top: 0 }); }; addEventListener("hashchange", on); return () => removeEventListener("hashchange", on); }, []);
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem("rg-theme", theme); }, [theme]);
  const navigate = useCallback((r: Route) => { location.hash = routeToHash(r); }, []);
  const toast = useCallback((text: string, tone: Toast["tone"] = "info") => { const id = Date.now() + Math.random(); setToasts((t) => [...t, { id, text, tone }]); setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4800); }, []);
  const refreshCounts = useCallback(() => api.stats().then((s) => setCounts({ open: (s.by_status.awaiting_review ?? 0) + (s.by_status.awaiting_second_read ?? 0), adjudication: s.by_status.adjudication ?? 0 })).catch(() => undefined), []);
  const checkHealth = useCallback(() => api.health().then((h) => { setHealth(h); setOffline(false); }).catch(() => setOffline(true)), []);
  useEffect(() => { checkHealth(); refreshCounts(); const t = setInterval(checkHealth, 30000); return () => clearInterval(t); }, [checkHealth, refreshCounts]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPaletteOpen((o) => !o); return; }
      const typing = /INPUT|TEXTAREA|SELECT/.test((e.target as HTMLElement).tagName);
      if (typing || e.ctrlKey || e.metaKey || e.altKey || paletteOpen || reviewerOpen) return;
      const hit = ALL.find((i) => i.key?.toLowerCase() === e.key.toLowerCase());
      if (hit) navigate({ view: hit.view });
    };
    addEventListener("keydown", onKey); return () => removeEventListener("keydown", onKey);
  }, [navigate, paletteOpen, reviewerOpen]);

  const saveReviewer = (r: Reviewer) => { setReviewer(r); localStorage.setItem("rg-reviewer", JSON.stringify(r)); setReviewerOpen(false); toast(`Signed in as ${r.name}`, "good"); };
  const current = ALL.find((i) => i.view === route.view) ?? (route.view === "case" ? { title: "Case review", sub: "Independent read, AI evidence, consensus and audit trail.", view: "case" } : ALL[0]);
  const ctx = useMemo(() => ({ reviewer, setReviewerOpen, navigate, toast, health, refreshCounts }), [reviewer, navigate, toast, health, refreshCounts]);

  const page = route.view === "screen" ? <Screening /> : route.view === "queue" ? <Queue /> : route.view === "case" && route.id ? <CaseView id={route.id} />
    : route.view === "training" ? <Training /> : route.view === "model" ? <ModelView /> : route.view === "dataset" ? <DatasetView />
    : route.view === "simulation" ? <SimulationView /> : route.view === "audit" ? <AuditView /> : <Overview />;
  const activeNav = route.view === "case" ? "queue" : route.view;

  return <Ctx.Provider value={ctx}>
    <div className="aurora" aria-hidden="true"><span /><span /><span /></div>
    <div className="shell">
      <aside className={`sidebar ${navOpen ? "open" : ""}`} aria-label="Main navigation">
        <div className="brand"><div className="brand-mark"><RetinaMark /></div><div><strong>RetinaGuard</strong><small>DR screening intelligence</small></div></div>
        <nav>{NAV.map((g) => <div key={g.group}><div className="nav-label">{g.group}</div>{g.items.map((i) =>
          <button key={i.view} className="nav-item" aria-current={activeNav === i.view ? "page" : undefined} onClick={() => navigate({ view: i.view })}>
            <Icon name={i.icon} />{i.label}
            {i.view === "queue" && counts.open + counts.adjudication > 0 && <span className={`nav-count ${counts.adjudication ? "alert" : ""}`} title={`${counts.open} to read, ${counts.adjudication} adjudication`}>{counts.open + counts.adjudication}</span>}
          </button>)}</div>)}</nav>
        <CaseOrbit />
        <div className="sidebar-foot">
          <div className="engine-card"><b>{health?.model ?? "Model offline"}</b><span className="muted">{health ? `${health.calibrated ? "Calibrated" : "Uncalibrated"} · ${health.device.toUpperCase()}${health.gpu ? ` · ${health.gpu.replace("NVIDIA GeForce ", "")}` : ""}` : "Start the backend"}</span></div>
          <p className="muted" style={{ fontSize: 12.5, padding: "0 6px" }}>Decision support only. Every result requires clinician confirmation.</p>
        </div>
      </aside>
      {navOpen && <div className="backdrop" style={{ zIndex: 35, padding: 0 }} onClick={() => setNavOpen(false)} />}

      <div className="main">
        <header className="topbar">
          <button className="icon-btn menu-btn" onClick={() => setNavOpen(true)} aria-label="Open navigation"><Icon name="menu" /></button>
          <button className="search-trigger" onClick={() => setPaletteOpen(true)} aria-label="Open command palette"><Icon name="search" /><span className="label">Jump to anything…</span><span className="kbd">Ctrl K</span></button>
          <div className="topbar-spacer"><StationPulse /></div>
          <span className={`pill ${offline ? "offline" : "live"}`} title={offline ? `Cannot reach ${API_URL}` : "Backend reachable"}><span className="dot" /><span className="pill-text">{offline ? "Backend offline" : health?.device === "cuda" ? "GPU inference" : "Online"}</span></span>
          <button className="icon-btn" onClick={() => setTheme(theme === "light" ? "dark" : "light")} aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}><Icon name={theme === "light" ? "moon" : "sun"} /></button>
          <button className="reviewer-chip" onClick={() => setReviewerOpen(true)} aria-label="Switch reviewer"><span className="avatar">{initials(reviewer.name)}</span><span className="who"><b>{reviewer.name}</b><small>{reviewer.role}</small></span></button>
        </header>

        <main className="page" key={route.view + (route.id ?? "")}>
          <div className="page-head"><div><span className="eyebrow">RetinaGuard</span><h1>{current.title}</h1><p>{current.sub}</p></div></div>
          {offline && <div className="notice critical" style={{ marginBottom: 18 }} role="alert"><Icon name="alert" /><span><b>Backend unreachable at {API_URL}.</b> Start it with <span className="mono">.\start_backend.ps1</span>.</span>
            <button className="btn" style={{ marginLeft: "auto" }} onClick={checkHealth}><Icon name="refresh" />Retry</button></div>}
          {page}
        </main>
        <footer className="footer"><span><b>RetinaGuard</b> · Sri Ramakrishna Engineering College · Kartheepan S, Shrijith A, Taran Pal Singh Heera</span><span>Research decision-support system · not a medical device</span></footer>
      </div>
    </div>

    {paletteOpen && <Palette onClose={() => setPaletteOpen(false)} onPick={(view) => { setPaletteOpen(false); if (view === "theme") setTheme(theme === "light" ? "dark" : "light"); else if (view === "reviewer") setReviewerOpen(true); else navigate({ view }); }} />}
    {reviewerOpen && <ReviewerDialog reviewer={reviewer} onSave={saveReviewer} onClose={() => setReviewerOpen(false)} />}
    <div className="toast-stack" aria-live="polite">{toasts.map((t) => <div key={t.id} className={`toast ${t.tone}`}><Icon name={t.tone === "good" ? "check" : t.tone === "critical" ? "alert" : "info"} /><span>{t.text}</span></div>)}</div>
  </Ctx.Provider>;
}

function Palette({ onClose, onPick }: { onClose: () => void; onPick: (view: string) => void }) {
  const [q, setQ] = useState(""); const [i, setI] = useState(0); const input = useRef<HTMLInputElement>(null);
  const items = [...ALL.map((x) => ({ view: x.view, label: x.label, icon: x.icon, hint: x.key ? `Press ${x.key}` : "Go to" })),
    { view: "theme", label: "Toggle light / dark theme", icon: "moon", hint: "Action" }, { view: "reviewer", label: "Switch reviewer", icon: "users", hint: "Action" }]
    .filter((x) => x.label.toLowerCase().includes(q.toLowerCase()));
  useEffect(() => { input.current?.focus(); }, []);
  useEffect(() => setI(0), [q]);
  return <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}><div className="dialog palette" role="dialog" aria-modal="true" aria-label="Command palette">
    <input ref={input} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Type a page or action…" aria-label="Search commands"
      onKeyDown={(e) => { if (e.key === "Escape") onClose(); if (e.key === "ArrowDown") { e.preventDefault(); setI((v) => Math.min(items.length - 1, v + 1)); } if (e.key === "ArrowUp") { e.preventDefault(); setI((v) => Math.max(0, v - 1)); } if (e.key === "Enter" && items[i]) onPick(items[i].view); }} />
    <ul role="listbox">{items.map((x, n) => <li key={x.view}><button data-active={n === i} onMouseEnter={() => setI(n)} onClick={() => onPick(x.view)}><Icon name={x.icon} />{x.label}<small>{x.hint}</small></button></li>)}
      {!items.length && <li className="muted" style={{ padding: 14 }}>No matches</li>}</ul>
  </div></div>;
}

function ReviewerDialog({ reviewer, onSave, onClose }: { reviewer: Reviewer; onSave: (r: Reviewer) => void; onClose: () => void }) {
  const [name, setName] = useState(reviewer.name === "Dr. Reader" ? "" : reviewer.name);
  const [role, setRole] = useState(reviewer.role);
  const [known, setKnown] = useState<Reviewer[]>([]);
  useEffect(() => { api.reviewers().then(setKnown).catch(() => undefined); }, []);
  const save = (r?: Reviewer) => onSave(r ?? { id: name.trim() === reviewer.name ? reviewer.id : `r-${name.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-")}`, name: name.trim(), role });
  return <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}><div className="dialog" role="dialog" aria-modal="true" aria-labelledby="who-title">
    <div className="row between"><h2 id="who-title">Who is reading?</h2><button className="icon-btn" onClick={onClose} aria-label="Close"><Icon name="x" /></button></div>
    <p className="muted" style={{ margin: "6px 0 16px" }}>Reads, adjudications and audit entries are attributed to this identity. Each clinician on a shared workstation should switch before reading.</p>
    {known.length > 0 && <div className="stack" style={{ marginBottom: 16, gap: 8 }}><span className="field">Recent reviewers</span><div className="row">{known.map((k) =>
      <button key={k.id} className="reviewer-chip" onClick={() => save(k)}><span className="avatar">{initials(k.name)}</span><span><b>{k.name}</b><small>{k.role}</small></span></button>)}</div></div>}
    <div className="grid cols-2" style={{ gap: 12 }}>
      <label className="field">Full name<input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="Dr. A. Kumar" autoFocus onKeyDown={(e) => e.key === "Enter" && name.trim() && save()} /></label>
      <label className="field">Role<select className="select" value={role} onChange={(e) => setRole(e.target.value)}>{ROLES.map((r) => <option key={r}>{r}</option>)}</select></label>
    </div>
    <p className="muted" style={{ margin: "10px 0 0", fontSize: 13 }}>{ROLE_HINT[role] ?? ""}</p>
    <div className="row" style={{ justifyContent: "flex-end", marginTop: 20 }}><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={!name.trim()} onClick={() => save()}><Icon name="check" />Continue</button></div>
  </div></div>;
}

createRoot(document.getElementById("root")!).render(<App />);
