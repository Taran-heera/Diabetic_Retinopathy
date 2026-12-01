export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export const GRADES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"] as const;
export const GRADE_SHORT = ["R0", "R1", "R2", "R3", "R4"];

export type Probability = { label: string; code: string; value: number };
export type Dme = { probability: number; threshold: number; flag: boolean; label: string; note: string };
export type Prediction = {
  grade: number; label: string; code: string; confidence: number; entropy: number; normalized_entropy: number;
  ensemble_disagreement: number; probabilities: Probability[]; severity_index: number | null;
  referable_probability: number; referable_threshold: number; referable: boolean;
  referable_dr?: boolean; dme?: Dme | null;
  prediction_set: string[]; prediction_set_grades: number[]; set_coverage: number; set_guaranteed: boolean;
  calibrated: boolean; models: string[];
};
export type Quality = { score: number; label: string; reasons: string[]; components: Record<string, number> };
export type Triage = { outcome: string; reason: string[]; requires_human_review: boolean };
export type Explainability = {
  heatmap: string; variants?: Record<string, string>; base_image?: string; overlay?: string; method: string;
  target_class: string; target_layer: string; attention_percent: number; activation_strength: number;
  focus_region: { left: number; top: number; right: number; bottom: number } | null;
  quadrants?: Record<string, number>; central_share?: number; peak?: { x: number; y: number };
  focus_summary: string; interpretation: string; limitations: string;
};
export type ScreeningResult = {
  id: string; quality: Quality; prediction: Prediction; triage: Triage; inference_ms: number; explainability: Explainability;
  model: { name: string; kind: string; version: string; calibrated: boolean };
  workflow: { required_reads: number; priority: number; status: string };
  patient_ref: string; eye: string; disclaimer: string;
};
export type CaseSummary = {
  id: string; file_name: string; outcome: string; confidence: number; prediction_label: string; quality_label: string;
  created_at: string; status: string; required_reads: number; ai_grade: number | null; final_grade: number | null;
  priority: number; patient_ref: string; eye: string; model_name: string; reads: number;
};
export type Review = {
  id: number; reviewer_id: string; reviewer_name: string; role: string; grade: number; referable: number;
  agrees_with_ai: number; image_gradable: number; is_adjudication: number; notes: string; created_at: string;
};
export type CaseDetail = CaseSummary & {
  result: ScreeningResult; reviews: Review[]; explanation?: string;
  audit: { event: string; actor: string; detail: Record<string, unknown>; created_at: string }[];
};
export type Health = {
  status: string; model: string; model_kind: string | null; model_version: string | null; calibrated: boolean;
  models_loaded: number; device: string; gpu: string | null; dataset_images: number; error: string | null;
};
export type Agreement = {
  reads: number; ai_vs_human_kappa: number | null; ai_exact_agreement: number | null; ai_referable_agreement: number | null;
  inter_reader_kappa: number | null; inter_reader_pairs: number;
  per_reviewer: { name: string; role: string; reads: number; exact_agreement: number; referable_agreement: number; kappa_vs_ai: number | null }[];
};
export type Stats = {
  total: number; reviews: number; by_status: Record<string, number>; by_outcome: Record<string, number>;
  by_grade: Record<string, number>; per_day: { day: string; n: number; flagged: number }[]; agreement: Agreement;
};
export type EpochMetrics = {
  epoch: number; step: number; n: number; accuracy: number; qwk: number; qwk_ordinal: number; f1_macro: number;
  referable_auc: number | null; referable_sensitivity: number; referable_specificity: number;
  per_class_recall: number[]; confusion_matrix: number[][]; train_loss?: number;
};
export type TrainingStatus = {
  phase: string; run: string; epoch?: number; epochs?: number; global_step?: number; total_steps?: number; progress?: number;
  epoch_progress?: number; images_per_second?: number; eta_seconds?: number | null; best_qwk?: number; history?: EpochMetrics[];
  sessions?: number; train_seconds?: number; lr?: number; gpu_mem_gib?: number; loss?: { total: number; ce: number; ordinal: number };
  architecture?: string; gpu?: string; heartbeat_age_seconds?: number; checkpoint_available?: boolean;
  dataset?: { train: number; val: number; train_grade_counts: Record<string, number>; class_weights: number[] };
};
export type Reviewer = { id: string; name: string; role: string };

export class ApiError extends Error {}

async function request<T>(path: string, init: RequestInit = {}, reviewer?: Reviewer): Promise<T> {
  const headers = new Headers(init.headers);
  if (reviewer) headers.set("x-reviewer-name", reviewer.name);
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(`Cannot reach the screening service at ${API_URL}.`);
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try { const body = await response.json(); detail = body.detail ?? detail; } catch { /* not json */ }
    throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  const type = response.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? response.json() : response.blob()) as Promise<T>;
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  health: () => request<Health>("/health"),
  stats: () => request<Stats>("/api/v1/stats"),
  cases: (status?: string) => request<CaseSummary[]>(`/api/v1/screenings?limit=200${status ? `&status=${status}` : ""}`),
  case: (id: string) => request<CaseDetail>(`/api/v1/screenings/${id}`),
  analyze: (file: File, meta: { patient_ref: string; eye: string; attempts: number }, reviewer?: Reviewer) => {
    const form = new FormData();
    form.append("image", file); form.append("patient_ref", meta.patient_ref); form.append("eye", meta.eye);
    form.append("recapture_attempts", String(meta.attempts));
    return request<ScreeningResult>("/api/v1/screenings/analyze", { method: "POST", body: form }, reviewer);
  },
  quality: (file: File) => { const form = new FormData(); form.append("image", file); return request<Quality>("/api/v1/images/quality", { method: "POST", body: form }); },
  review: (id: string, body: { grade: number; image_gradable: boolean; notes: string; adjudication: boolean }, reviewer: Reviewer) =>
    request<CaseDetail>(`/api/v1/screenings/${id}/reviews`, json({ ...body, reviewer_id: reviewer.id, reviewer_name: reviewer.name, role: reviewer.role }), reviewer),
  report: (result: unknown, context: Record<string, string>, reviews: Review[] = []) =>
    request<Blob>("/api/v1/reports/pdf", json({ result, context, reviews })),
  training: () => request<TrainingStatus>("/api/v1/training/status"),
  pauseTraining: (reviewer?: Reviewer) => request<{ message: string }>("/api/v1/training/pause", { method: "POST" }, reviewer),
  resumeTraining: (reviewer?: Reviewer) => request<{ message: string }>("/api/v1/training/resume", { method: "POST" }, reviewer),
  reviewers: () => request<Reviewer[]>("/api/v1/reviewers"),
  modelCard: () => request<Record<string, any>>("/api/v1/model/card"),
  dataset: () => request<Record<string, any>>("/api/v1/dataset"),
  audit: () => request<{ id: number; event: string; actor: string; screening_id: string | null; detail: Record<string, unknown>; created_at: string }[]>("/api/v1/audit?limit=200"),
  simulationStatus: () => request<{ active_implementation: string; matlab_available: boolean; engine_available: boolean; message: string }>("/api/v1/simulation/status"),
  simulate: (params: Record<string, number | boolean>) => request<Record<string, any>>("/api/v1/simulation/run", json(params)),
};

export const outcomeMeta: Record<string, { label: string; tone: "good" | "warning" | "serious" | "critical" | "neutral"; icon: string }> = {
  ROUTINE_RESCREEN: { label: "Routine rescreen", tone: "good", icon: "check" },
  SPECIALIST_REVIEW: { label: "Specialist review", tone: "warning", icon: "eye" },
  URGENT_REFERRAL: { label: "Urgent referral", tone: "critical", icon: "alert" },
  RECAPTURE: { label: "Recapture image", tone: "serious", icon: "camera" },
};

export const statusMeta: Record<string, { label: string; tone: "good" | "warning" | "serious" | "critical" | "neutral" }> = {
  awaiting_review: { label: "Awaiting read", tone: "warning" },
  awaiting_second_read: { label: "Second read", tone: "warning" },
  adjudication: { label: "Adjudication", tone: "critical" },
  finalised: { label: "Finalised", tone: "good" },
  recapture: { label: "Recapture", tone: "serious" },
};

export const pct = (v: number | null | undefined, digits = 0) => (v == null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(digits)}%`);
export const fmtNum = (v: number | null | undefined, digits = 2) => (v == null || Number.isNaN(v) ? "—" : v.toFixed(digits));
export const timeAgo = (iso: string) => {
  const t = new Date(iso.includes("T") || iso.endsWith("Z") ? iso : iso.replace(" ", "T") + "Z").getTime();
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return "just now"; if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`; return `${Math.floor(s / 86400)} d ago`;
};
export const duration = (seconds: number | null | undefined) => {
  if (seconds == null) return "—";
  const h = Math.floor(seconds / 3600), m = Math.round((seconds % 3600) / 60);
  return h ? `${h} h ${m} min` : `${m} min`;
};

// Mirrors backend/app/consensus.py. Roles are self-declared, so these are workflow guards, not access control.
export const ADJUDICATOR_ROLES = ["Ophthalmologist", "Retina specialist", "Senior grader"];
export const canAdjudicate = (role: string) => ADJUDICATOR_ROLES.some((r) => r.toLowerCase() === role.trim().toLowerCase());
export const isTrainee = (role: string) => role.trim().toLowerCase() === "trainee grader";
