/** Right-side drawer: recent GPU jobs + live SSE log stream of the selection. */

import { useEffect, useMemo, useRef } from "react";
import { X } from "lucide-react";

import { useJobs } from "../context/JobsContext";
import { cn, fmtAgo, jobKindLabel, jobParamsSummary } from "../lib/utils";
import { JobPill } from "./ui";

export function LogDrawer() {
  const {
    drawerOpen,
    closeDrawer,
    jobs,
    selectedJobId,
    selectJob,
    logs,
  } = useJobs();

  const job = useMemo(
    () => jobs.find((item) => item.job_id === selectedJobId) ?? null,
    [jobs, selectedJobId],
  );
  const lines = selectedJobId ? (logs[selectedJobId] ?? job?.logs ?? []) : [];

  const logRef = useRef<HTMLPreElement>(null);
  useEffect(() => {
    const element = logRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [lines.length, drawerOpen]);

  if (!drawerOpen) return null;

  return (
    <aside className="fixed inset-y-0 right-0 z-40 flex w-[26rem] max-w-full flex-col border-l border-studio-border bg-studio-surface shadow-2xl">
      <header className="flex items-center justify-between border-b border-studio-border px-4 py-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-studio-bright">
          GPU job logs
        </h2>
        <button
          type="button"
          onClick={closeDrawer}
          title="Close"
          className="rounded p-1 text-studio-muted hover:bg-studio-raised hover:text-studio-bright"
        >
          <X className="h-4 w-4" />
        </button>
      </header>

      <div className="max-h-44 overflow-y-auto border-b border-studio-border">
        {jobs.length === 0 && (
          <p className="px-4 py-3 text-xs text-studio-muted">No jobs yet.</p>
        )}
        {jobs.slice(0, 30).map((item) => (
          <button
            key={item.job_id}
            type="button"
            onClick={() => selectJob(item.job_id)}
            className={cn(
              "flex w-full items-center gap-2 px-4 py-2 text-left text-xs hover:bg-studio-raised",
              item.job_id === selectedJobId && "bg-studio-raised",
            )}
          >
            <JobPill status={item.status} />
            <span className="min-w-0 flex-1 truncate text-studio-text">
              {jobKindLabel(item.kind)}
              {item.project_id && (
                <span className="ml-1.5 font-mono text-[10px] text-studio-muted">
                  {item.project_id}
                </span>
              )}
              {Object.keys(item.params ?? {}).length > 0 && (
                <span className="ml-1.5 text-[10px] text-studio-muted">
                  {jobParamsSummary(item.params)}
                </span>
              )}
            </span>
            <span className="shrink-0 font-mono text-[10px] text-studio-muted">
              {fmtAgo(item.created_at)}
            </span>
          </button>
        ))}
      </div>

      <div className="flex min-h-0 flex-1 flex-col">
        {job ? (
          <>
            <div className="flex items-center gap-2 border-b border-studio-border px-4 py-2 text-[11px] text-studio-muted">
              <span className="font-mono text-studio-text">{job.job_id.slice(0, 8)}</span>
              <JobPill status={job.status} />
              <span>
                {jobKindLabel(job.kind)}
                {job.project_id && <> · {job.project_id}</>}
              </span>
            </div>
            <pre
              ref={logRef}
              className="min-h-0 flex-1 overflow-y-auto whitespace-pre-wrap px-4 py-3 font-mono text-[11px] leading-relaxed text-studio-text"
            >
              {lines.length > 0 ? lines.join("\n") : "(no logs yet)"}
            </pre>
            {job.status === "failed" && job.error && (
              <p className="border-t border-rose-500/30 bg-rose-500/10 px-4 py-2 font-mono text-[11px] text-rose-300">
                {job.error}
              </p>
            )}
            {job.status === "completed" && job.result !== null && job.result !== undefined && (
              <details className="border-t border-studio-border px-4 py-2">
                <summary className="cursor-pointer text-[11px] text-studio-muted">
                  Result
                </summary>
                <pre className="mt-1 max-h-40 overflow-y-auto font-mono text-[10px] text-studio-muted">
                  {JSON.stringify(job.result, null, 2)}
                </pre>
              </details>
            )}
          </>
        ) : (
          <p className="px-4 py-6 text-center text-xs text-studio-muted">
            Select a job to follow its logs.
          </p>
        )}
      </div>
    </aside>
  );
}
