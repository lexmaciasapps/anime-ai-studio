/** Top bar: service lights (ComfyUI / Strata), GPU queue monitor, logs button. */

import { Activity, Cpu, Radio, ScrollText } from "lucide-react";

import { useJobs } from "../context/JobsContext";
import { jobKindLabel, cn } from "../lib/utils";
import type { ServiceReport } from "../types/studio";

function ServiceLight({
  name,
  report,
}: {
  name: string;
  report: ServiceReport | undefined;
}) {
  const reachable = report?.reachable === true;
  const known = report !== undefined;
  const title = report
    ? `${name}: ${report.url}${report.reachable ? ` (HTTP ${report.status_code ?? "ok"})` : ` — ${report.error ?? "unreachable"}`}`
    : `${name}: unknown`;
  return (
    <span
      title={title}
      className="inline-flex items-center gap-1.5 rounded border border-studio-border bg-studio-raised px-2 py-1 text-[11px] text-studio-muted"
    >
      <span
        className={cn(
          "h-2 w-2 rounded-full",
          !known && "bg-studio-border-strong",
          known && !reachable && "bg-rose-500",
          reachable && "bg-emerald-400",
        )}
      />
      {name}
    </span>
  );
}

export function TopBar() {
  const { health, openDrawer, jobs } = useJobs();
  const services = health?.services ?? {};
  const current = health?.current_job ?? null;
  const queued = health?.queued_jobs ?? 0;
  const busy = current !== null && current.status !== "completed";
  const runningCount = jobs.filter(
    (job) => job.status === "running" || job.status === "queued",
  ).length;

  return (
    <header className="sticky top-0 z-30 flex items-center gap-3 border-b border-studio-border bg-studio-bg/95 px-5 py-2.5 backdrop-blur">
      <span className="inline-flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-studio-muted">
        <Radio className="h-3.5 w-3.5" />
        Services
      </span>
      <ServiceLight name="ComfyUI" report={services.comfyui} />
      <ServiceLight name="Strata" report={services.strata} />

      <span className="mx-1 h-4 w-px bg-studio-border" />

      <span
        title={
          current
            ? `${jobKindLabel(current.kind)} — ${current.status}`
            : "No job running"
        }
        className={cn(
          "inline-flex items-center gap-1.5 rounded border px-2 py-1 text-[11px]",
          busy
            ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
            : "border-studio-border bg-studio-raised text-studio-muted",
        )}
      >
        <Cpu className={cn("h-3.5 w-3.5", busy && "animate-pulse")} />
        {current ? (
          <>
            GPU: {jobKindLabel(current.kind)}{" "}
            <span className="font-mono">({current.status})</span>
          </>
        ) : (
          "GPU idle"
        )}
        {(queued > 0 || runningCount > 1) && (
          <span className="font-mono">+{Math.max(queued, runningCount - 1)} queued</span>
        )}
      </span>

      <div className="flex-1" />

      <span
        title="Server status"
        className="inline-flex items-center gap-1.5 text-[11px] text-studio-muted"
      >
        <Activity
          className={cn(
            "h-3.5 w-3.5",
            health ? "text-emerald-400" : "text-rose-400",
          )}
        />
        {health ? "backend online" : "backend offline"}
      </span>

      <button
        type="button"
        onClick={() => openDrawer()}
        title="GPU job logs"
        className="relative inline-flex items-center gap-1.5 rounded border border-studio-border bg-studio-raised px-2.5 py-1.5 text-[11px] text-studio-text hover:border-studio-border-strong hover:text-studio-bright"
      >
        <ScrollText className="h-3.5 w-3.5" />
        Logs
        {(current || runningCount > 0) && (
          <span className="absolute -right-1 -top-1 h-2.5 w-2.5 animate-pulse rounded-full bg-amber-400" />
        )}
      </button>
    </header>
  );
}
