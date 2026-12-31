/**
 * Per-project shell: loads the manifest + lint + inventory once, auto-refreshes
 * after every finished GPU job (``doneTick``) and exposes the shared edit
 * contract (``patchProject`` / ``patchScene``) to the tab views via outlet
 * context.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useParams } from "react-router-dom";

import {
  getProject,
  patchProject as patchProjectApi,
  patchScene as patchSceneApi,
} from "../api/client";
import { ErrorNote, Spinner } from "../components/ui";
import { useJobs } from "../context/JobsContext";
import { cn, msg, pad2 } from "../lib/utils";
import type {
  LintIssue,
  PatchProjectResponse,
  PatchSceneResponse,
  ProjectDetail,
} from "../types/studio";

export interface ProjectContextValue {
  projectId: string;
  detail: ProjectDetail;
  /** Re-fetch the whole detail (manifest + lint + inventory). */
  refresh: () => void;
  patchProject: (
    updates: Record<string, unknown>,
  ) => Promise<PatchProjectResponse | null>;
  patchScene: (
    sceneId: number,
    updates: Record<string, unknown>,
  ) => Promise<PatchSceneResponse | null>;
  error: string | null;
  clearError: () => void;
}

const TABS = [
  { path: "cast", label: "Casting & Scenarios" },
  { path: "scenes", label: "Scenes" },
  { path: "av", label: "Music & Look" },
  { path: "output", label: "Output & Publish" },
];

export default function ProjectShell() {
  const { projectId = "" } = useParams();
  const { doneTick } = useJobs();
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    getProject(projectId)
      .then((data) => {
        setDetail(data);
        setError(null);
      })
      .catch((err) => setError(msg(err)));
  }, [projectId]);

  useEffect(() => {
    load();
  }, [load]);

  // Auto-refresh after ANY job finishes (the log drawer lives outside views).
  const detailRef = useRef<ProjectDetail | null>(null);
  detailRef.current = detail;
  useEffect(() => {
    if (doneTick > 0 && detailRef.current) load();
  }, [doneTick, load]);

  const patchProject = useCallback(
    async (updates: Record<string, unknown>) => {
      try {
        const response = await patchProjectApi(projectId, updates);
        setDetail((prev) =>
          prev
            ? { ...prev, manifest: response.manifest, lint: response.lint }
            : prev,
        );
        setError(null);
        return response;
      } catch (err) {
        setError(msg(err));
        return null;
      }
    },
    [projectId],
  );

  const patchScene = useCallback(
    async (sceneId: number, updates: Record<string, unknown>) => {
      try {
        const response = await patchSceneApi(projectId, sceneId, updates);
        setDetail((prev) => {
          if (!prev) return prev;
          const scenes = prev.manifest.scenes.map((scene) =>
            scene.scene_id === sceneId ? response.scene : scene,
          );
          const lint = [
            ...prev.lint.filter((issue) => issue.scene_id !== sceneId),
            ...response.lint,
          ];
          return { ...prev, manifest: { ...prev.manifest, scenes }, lint };
        });
        setError(null);
        return response;
      } catch (err) {
        setError(msg(err));
        return null;
      }
    },
    [projectId],
  );

  if (!detail) {
    if (error) {
      return (
        <div className="space-y-3">
          <ErrorNote message={error} />
          <button
            type="button"
            onClick={load}
            className="rounded border border-studio-border bg-studio-raised px-3 py-1.5 text-xs text-studio-text hover:border-studio-border-strong"
          >
            Retry
          </button>
        </div>
      );
    }
    return <Spinner label="Loading project…" />;
  }

  const manifest = detail.manifest;
  const errorCount = detail.lint.filter(
    (issue) => issue.severity === "error",
  ).length;
  const warningCount = detail.lint.length - errorCount;

  // Group lint issues by scene so the banner can list affected scenes and jump
  // straight to them; project-level issues (scene_id === null) are counted too.
  const issuesByScene = new Map<number, LintIssue[]>();
  let projectIssueCount = 0;
  for (const issue of detail.lint) {
    if (issue.scene_id === null) {
      projectIssueCount += 1;
      continue;
    }
    const list = issuesByScene.get(issue.scene_id) ?? [];
    list.push(issue);
    issuesByScene.set(issue.scene_id, list);
  }
  const affectedSceneIds = [...issuesByScene.keys()].sort((a, b) => a - b);

  const value: ProjectContextValue = {
    projectId,
    detail,
    refresh: load,
    patchProject,
    patchScene,
    error,
    clearError: () => setError(null),
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-bold text-studio-bright">{manifest.title}</h1>
          <p className="font-mono text-[11px] text-studio-muted">
            {projectId} · {manifest.language} · {manifest.aspect_ratio} ·{" "}
            {manifest.scenes.length} scenes · {manifest.dialogue_engine} ·{" "}
            {manifest.style_mode}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          {errorCount > 0 ? (
            <span className="rounded border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 text-rose-300">
              {errorCount} lint error{errorCount === 1 ? "" : "s"}
            </span>
          ) : (
            <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
              lint clean
            </span>
          )}
          {manifest.v2v_mode && (
            <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-cyan-300">
              v2v
            </span>
          )}
          {manifest.tiktok_frame && (
            <span className="rounded border border-studio-border bg-studio-raised px-1.5 py-0.5 text-studio-muted">
              tiktok frame
            </span>
          )}
        </div>
      </div>

      <nav className="flex gap-1 border-b border-studio-border">
        {TABS.map((tab) => (
          <NavLink
            key={tab.path}
            to={tab.path}
            className={({ isActive }) =>
              cn(
                "-mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors",
                isActive
                  ? "border-indigo-500 text-indigo-300"
                  : "border-transparent text-studio-muted hover:text-studio-text",
              )
            }
          >
            {tab.label}
          </NavLink>
        ))}
      </nav>

      {error && <ErrorNote message={error} />}

      {detail.lint.length > 0 && (
        <div
          className={cn(
            "rounded-lg border px-4 py-3",
            errorCount > 0
              ? "border-rose-500/40 bg-rose-500/10"
              : "border-amber-500/40 bg-amber-500/10",
          )}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p
              className={cn(
                "text-xs font-medium",
                errorCount > 0 ? "text-rose-300" : "text-amber-300",
              )}
            >
              {errorCount > 0
                ? `${errorCount} lint error${errorCount === 1 ? "" : "s"}`
                : "Lint"}
              {warningCount > 0 &&
                ` · ${warningCount} warning${warningCount === 1 ? "" : "s"}`}
              {affectedSceneIds.length > 0 &&
                ` · affecting ${affectedSceneIds.length} scene${
                  affectedSceneIds.length === 1 ? "" : "s"
                }`}
            </p>
            <NavLink
              to="scenes"
              className="rounded border border-studio-border-strong bg-studio-raised px-2.5 py-1 text-[11px] font-medium text-studio-text hover:text-studio-bright"
            >
              Open Scenes →
            </NavLink>
          </div>
          {affectedSceneIds.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {affectedSceneIds.map((id) => {
                const issues = issuesByScene.get(id) ?? [];
                const hasError = issues.some(
                  (issue) => issue.severity === "error",
                );
                return (
                  <NavLink
                    key={id}
                    to="scenes"
                    title={`Scene ${id}: ${issues.length} issue${
                      issues.length === 1 ? "" : "s"
                    }`}
                    className={cn(
                      "rounded border px-2 py-0.5 font-mono text-[10px]",
                      hasError
                        ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                        : "border-amber-500/40 bg-amber-500/10 text-amber-300",
                    )}
                  >
                    {hasError ? "✕" : "⚠"} scene {pad2(id)}
                  </NavLink>
                );
              })}
            </div>
          )}
          {projectIssueCount > 0 && (
            <p className="mt-2 text-[11px] text-studio-muted">
              {projectIssueCount} project-level issue
              {projectIssueCount === 1 ? "" : "s"} (not tied to a single scene).
            </p>
          )}
        </div>
      )}

      <Outlet context={value satisfies ProjectContextValue} />
    </div>
  );
}
