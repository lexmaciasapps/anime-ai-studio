/** Fixed left sidebar: brand + navigation (dashboard + per-project tabs). */

import { NavLink, useMatch } from "react-router-dom";
import {
  Clapperboard,
  Film,
  LayoutGrid,
  Music4,
  Send,
  Users,
} from "lucide-react";

import { cn } from "../lib/utils";

const LINK_CLASS = ({ isActive }: { isActive: boolean }) =>
  cn(
    "flex items-center gap-2.5 rounded px-3 py-2 text-xs font-medium transition-colors",
    isActive
      ? "bg-indigo-600/20 text-indigo-300"
      : "text-studio-muted hover:bg-studio-raised hover:text-studio-text",
  );

export function Sidebar() {
  const match = useMatch("/p/:projectId/*");
  const projectId = match?.params.projectId;

  return (
    <nav className="fixed inset-y-0 left-0 z-30 hidden w-60 flex-col border-r border-studio-border bg-studio-surface lg:flex">
      <div className="border-b border-studio-border px-4 py-4">
        <p className="flex items-center gap-2 text-sm font-bold tracking-wide text-studio-bright">
          <Clapperboard className="h-4 w-4 text-indigo-400" />
          ANIME AI STUDIO
        </p>
        <p className="mt-1 text-[10px] uppercase tracking-wider text-studio-muted">
          Local agentic pipeline
        </p>
      </div>

      <div className="flex-1 space-y-1 overflow-y-auto px-2 py-3">
        <NavLink to="/" end className={LINK_CLASS}>
          <LayoutGrid className="h-4 w-4" />
          Dashboard
        </NavLink>

        {projectId && (
          <>
            <p className="px-3 pb-1 pt-4 font-mono text-[10px] uppercase tracking-wider text-studio-muted">
              {projectId}
            </p>
            <NavLink to={`/p/${projectId}/cast`} className={LINK_CLASS}>
              <Users className="h-4 w-4" />
              Casting &amp; Scenarios
            </NavLink>
            <NavLink to={`/p/${projectId}/scenes`} className={LINK_CLASS}>
              <Film className="h-4 w-4" />
              Scenes
            </NavLink>
            <NavLink to={`/p/${projectId}/av`} className={LINK_CLASS}>
              <Music4 className="h-4 w-4" />
              Music &amp; Look
            </NavLink>
            <NavLink to={`/p/${projectId}/output`} className={LINK_CLASS}>
              <Send className="h-4 w-4" />
              Output &amp; Publish
            </NavLink>
          </>
        )}
      </div>

      <div className="border-t border-studio-border px-4 py-3 text-[10px] leading-relaxed text-studio-muted">
        <p className="font-mono">is_aigc: true</p>
        <p>AI-generated content — always labeled.</p>
      </div>
    </nav>
  );
}
