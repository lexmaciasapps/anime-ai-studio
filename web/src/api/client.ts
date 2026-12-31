/**
 * Typed fetch client for the Studio backend (``src/studio/api.py``).
 *
 * Every GPU stage returns ``202 + JobRecord``; synchronous endpoints
 * (edits, validate, pick, uploads) return their dicts directly. Errors are
 * normalized to ``ApiError`` carrying the FastAPI ``detail`` string.
 */

import type {
  Capabilities,
  HealthResponse,
  JobRecord,
  PatchProjectResponse,
  PatchSceneResponse,
  PickResponse,
  ProjectDetail,
  ProjectRow,
  ProjectRowError,
  ValidateResponse,
} from "../types/studio";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (body?.detail !== undefined) {
        detail =
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail);
      }
    } catch {
      /* non-JSON error body: keep the status line */
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

function jsonInit(method: string, body?: unknown): RequestInit {
  if (body === undefined) return { method };
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

const enc = encodeURIComponent;

/** Project file URL (Range-capable file server). ``bust`` appends ``?t=``. */
export function fileUrl(
  projectId: string,
  relPath: string,
  bust: number | null = null,
): string {
  const base = `/api/projects/${enc(projectId)}/files/${relPath
    .split("/")
    .map(enc)
    .join("/")}`;
  return bust === null ? base : `${base}?t=${bust}`;
}

// ---------------------------------------------------------------------------
// Request bodies (mirror the Pydantic models in src/studio/api.py)
// ---------------------------------------------------------------------------

export interface CreateProjectBody {
  idea: string;
  lang: string;
  duration: number;
  slug?: string | null;
  style: string;
  aspect: string;
  subtitle_lang?: string | null;
  grade_preset: string;
  subtitle_style: string;
  show_hook: boolean;
  letterbox: boolean;
  tiktok_frame: boolean;
  color_atmosphere: string;
  style_bible: string;
  dialogue_engine: string;
  refs_dir?: string | null;
}

export interface FromVideoBody {
  source: string;
  idea?: string;
  slug?: string | null;
  start?: string | null;
  end?: string | null;
  lang?: string;
  subtitle_lang?: string | null;
  aspect?: string;
  style?: string;
  strict_v2v?: boolean;
  use_gemini?: boolean | null;
  plan_json?: string | null;
  grade_preset?: string;
  subtitle_style?: string;
  show_hook?: boolean;
  letterbox?: boolean;
  tiktok_frame?: boolean;
  color_atmosphere?: string;
  style_bible?: string;
}

export interface CastBody {
  character?: string | null;
  note?: string | null;
  body_sheets?: boolean;
  force?: boolean;
  no_unload?: boolean;
}

export interface RenderBody {
  stage?: string;
  scene?: number | null;
  force?: boolean;
  hq?: boolean;
  upscale?: boolean | null;
  video_backend?: string;
  candidates?: number;
  auto_qa?: boolean;
  auto_clip_qa?: boolean;
  supervise?: boolean;
  no_refs?: boolean;
  web_refs?: boolean;
  depth_mode?: string;
  no_unload?: boolean;
}

export interface SceneOptionalBody {
  scene?: number | null;
  force?: boolean;
  no_unload?: boolean;
}

export interface MusicBody {
  tags?: string | null;
  lyrics?: string | null;
  force?: boolean;
  no_unload?: boolean;
}

export interface ContinuumBody {
  model?: string;
  seed?: number | null;
  no_unload?: boolean;
}

export interface PrevisBody {
  apply_prompts?: boolean;
  force?: boolean;
}

export interface AssembleBody {
  music?: string | null;
  grade_preset?: string | null;
  letterbox?: boolean | null;
  tiktok_frame?: boolean | null;
  no_music?: boolean;
  cinema_grade?: boolean;
  fast_nvenc?: boolean;
}

export interface BuildBody {
  stage_all?: boolean;
  no_unload?: boolean;
  fast_nvenc?: boolean;
  hq?: boolean;
  upscale?: boolean | null;
  vace?: boolean;
  backend?: string;
  candidates?: number;
  upscale_clips?: boolean;
  dialogue_engine?: string | null;
  foley_source?: string;
  music?: string | null;
  no_music?: boolean;
  stop_after_images?: boolean;
  cinema_grade?: boolean;
  auto_qa?: boolean;
  auto_clip_qa?: boolean;
  supervise?: boolean;
  previs?: boolean;
  depth_mode?: string;
}

export interface UploadTikTokBody {
  video?: string | null;
}

export interface UploadYouTubeBody {
  video?: string | null;
  privacy?: string;
  category_id?: string;
  publish_at?: string | null;
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/api/health");
}

export function getCapabilities(checkServices = false): Promise<Capabilities> {
  return request<Capabilities>(
    `/api/capabilities?check_services=${checkServices ? "true" : "false"}`,
  );
}

// ---------------------------------------------------------------------------
// Projects
// ---------------------------------------------------------------------------

export function listProjects(): Promise<{
  projects_dir: string;
  projects: Array<ProjectRow | ProjectRowError>;
}> {
  return request("/api/projects");
}

export function createProject(body: CreateProjectBody): Promise<JobRecord> {
  return request("/api/projects", jsonInit("POST", body));
}

export function createProjectFromVideo(
  body: FromVideoBody,
): Promise<JobRecord> {
  return request("/api/projects/from-video", jsonInit("POST", body));
}

export function getProject(projectId: string): Promise<ProjectDetail> {
  return request(`/api/projects/${enc(projectId)}`);
}

export function patchProject(
  projectId: string,
  updates: Record<string, unknown>,
): Promise<PatchProjectResponse> {
  return request(`/api/projects/${enc(projectId)}`, jsonInit("PATCH", updates));
}

export function patchScene(
  projectId: string,
  sceneId: number,
  updates: Record<string, unknown>,
): Promise<PatchSceneResponse> {
  return request(
    `/api/projects/${enc(projectId)}/scenes/${sceneId}`,
    jsonInit("PATCH", updates),
  );
}

export function validateProject(projectId: string): Promise<ValidateResponse> {
  return request(`/api/projects/${enc(projectId)}/validate`, jsonInit("POST"));
}

export function reviseProject(
  projectId: string,
  feedback: string,
  sceneIds?: number[] | null,
): Promise<JobRecord> {
  return request(
    `/api/projects/${enc(projectId)}/revise`,
    jsonInit("POST", { feedback, scene_ids: sceneIds ?? null }),
  );
}

export async function probeFile(
  projectId: string,
  relPath: string,
): Promise<boolean> {
  const response = await fetch(fileUrl(projectId, relPath), {
    method: "HEAD",
  });
  return response.ok;
}

// ---------------------------------------------------------------------------
// Assets: uploads + one-click copies
// ---------------------------------------------------------------------------

export type RefKind = "base" | "real" | "body" | "env";

export function uploadRef(
  projectId: string,
  file: File,
  kind: RefKind,
  slug?: string | null,
): Promise<{ path: string; kind: string; bytes: number }> {
  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);
  if (slug) form.append("slug", slug);
  return request(
    `/api/projects/${enc(projectId)}/refs/upload?kind=${enc(kind)}`,
    { method: "POST", body: form },
  );
}

export function copyBodySheet(
  projectId: string,
  sourceSlug: string,
  targetSlug: string,
): Promise<{ path: string }> {
  return request(
    `/api/projects/${enc(projectId)}/refs/copy-body-sheet`,
    jsonInit("POST", { source_slug: sourceSlug, target_slug: targetSlug }),
  );
}

export function uploadMusic(
  projectId: string,
  file: File,
): Promise<{ path: string; bytes: number }> {
  const form = new FormData();
  form.append("file", file);
  return request(`/api/projects/${enc(projectId)}/music/upload`, {
    method: "POST",
    body: form,
  });
}

// ---------------------------------------------------------------------------
// Pipeline jobs (every one returns 202 + JobRecord)
// ---------------------------------------------------------------------------

const job = (projectId: string, name: string, body?: unknown) =>
  request<JobRecord>(
    `/api/projects/${enc(projectId)}/jobs/${name}`,
    jsonInit("POST", body ?? {}),
  );

export const jobRefs = (projectId: string) => job(projectId, "refs");
export const jobCast = (projectId: string, body: CastBody) =>
  job(projectId, "cast", body);
export const jobRender = (projectId: string, body: RenderBody) =>
  job(projectId, "render", body);
export const jobUpscale = (projectId: string, body: SceneOptionalBody) =>
  job(projectId, "upscale", body);
export const jobTts = (projectId: string, body: SceneOptionalBody) =>
  job(projectId, "tts", body);
export const jobFoley = (projectId: string, body: SceneOptionalBody) =>
  job(projectId, "foley", body);
export const jobMusic = (projectId: string, body: MusicBody) =>
  job(projectId, "music", body);
export const jobSubtitles = (projectId: string, style?: string | null) =>
  job(projectId, "subtitles", { style: style ?? null });
export const jobAssemble = (projectId: string, body: AssembleBody) =>
  job(projectId, "assemble", body);
export const jobBuild = (projectId: string, body: BuildBody) =>
  job(projectId, "build", body);
export const jobContinuum = (projectId: string, body: ContinuumBody) =>
  job(projectId, "continuum", body);
export const jobPrevis = (projectId: string, body: PrevisBody) =>
  job(projectId, "previs", body);
export const jobUploadTikTok = (projectId: string, body: UploadTikTokBody) =>
  job(projectId, "upload-tiktok", body);
export const jobUploadYouTube = (projectId: string, body: UploadYouTubeBody) =>
  job(projectId, "upload-youtube", body);

export function pickCandidate(
  projectId: string,
  sceneId: number,
  candidate: number,
): Promise<PickResponse> {
  return request(
    `/api/projects/${enc(projectId)}/scenes/${sceneId}/pick`,
    jsonInit("POST", { candidate }),
  );
}

// ---------------------------------------------------------------------------
// Job tracking: listing + SSE subscription
// ---------------------------------------------------------------------------

export function listJobs(
  projectId?: string | null,
  limit = 50,
): Promise<{ jobs: JobRecord[] }> {
  const query = projectId
    ? `?project_id=${enc(projectId)}&limit=${limit}`
    : `?limit=${limit}`;
  return request(`/api/jobs${query}`);
}

export function getJob(jobId: string): Promise<JobRecord> {
  return request(`/api/jobs/${enc(jobId)}`);
}

export interface JobStreamHandlers {
  onLog?: (line: string, replay: boolean) => void;
  onStatus?: (status: string) => void;
  onDone?: (status: string, error: string | null) => void;
}

/**
 * Subscribe to a job's SSE stream (``log``/``status``/``done`` named events).
 * Returns the unsubscribe function; the stream is closed automatically once
 * ``done`` arrives (the server closes it right after, and EventSource would
 * otherwise reconnect and replay everything).
 */
export function subscribeJob(
  jobId: string,
  handlers: JobStreamHandlers,
): () => void {
  const source = new EventSource(`/api/jobs/${enc(jobId)}/events`);
  const close = () => source.close();

  source.addEventListener("log", (event) => {
    try {
      const data = JSON.parse((event as MessageEvent<string>).data) as {
        message?: string;
        replay?: boolean;
      };
      handlers.onLog?.(String(data.message ?? ""), Boolean(data.replay));
    } catch {
      /* malformed frame: ignore */
    }
  });
  source.addEventListener("status", (event) => {
    try {
      const data = JSON.parse((event as MessageEvent<string>).data) as {
        status?: string;
      };
      handlers.onStatus?.(String(data.status ?? ""));
    } catch {
      /* malformed frame: ignore */
    }
  });
  source.addEventListener("done", (event) => {
    let status = "";
    let error: string | null = null;
    try {
      const data = JSON.parse((event as MessageEvent<string>).data) as {
        status?: string;
        error?: string | null;
      };
      status = String(data.status ?? "");
      error = data.error ? String(data.error) : null;
    } catch {
      /* malformed frame: still fire done */
    }
    close();
    handlers.onDone?.(status, error);
  });
  source.onerror = () => {
    /* EventSource reconnects on its own; the server keeps the stream open
       until the job ends, so a transient drop just resumes the replay. */
  };
  return close;
}