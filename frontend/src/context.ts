import { createContext, useContext } from "react";
import type { Health, Reviewer } from "./api";

export type Route = { view: string; id?: string };
export type Toast = { id: number; tone: "good" | "critical" | "info"; text: string };

export type AppCtx = {
  reviewer: Reviewer;
  setReviewerOpen: (open: boolean) => void;
  navigate: (route: Route) => void;
  toast: (text: string, tone?: Toast["tone"]) => void;
  health?: Health;
  refreshCounts: () => void;
};

export const Ctx = createContext<AppCtx | null>(null);
export const useApp = () => {
  const value = useContext(Ctx);
  if (!value) throw new Error("App context missing");
  return value;
};

export const routeToHash = (r: Route) => `#/${r.view}${r.id ? `/${r.id}` : ""}`;
export const hashToRoute = (hash: string): Route => {
  const [view = "overview", id] = hash.replace(/^#\/?/, "").split("/");
  return { view: view || "overview", id };
};
