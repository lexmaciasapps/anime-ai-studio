/**
 * TypeScript contracts aligned 1:1 with the backend:
 * - ``src/studio/schemas.py``  (ProjectManifest / Scene / specs)
 * - ``src/studio/jobs.py``     (JobRecord.to_dict)
 * - ``src/studio/linter.py``   (LintIssue)
 * - ``src/studio/api.py``      (detail / listing / inventory shapes)
 * - ``src/studio/capabilities.py`` (catalog + service report)
 */

export type AssetStatus = "pending" | "rendered" | "approved" | "needs_redo";

export type CameraMovement =
  | "static"
  | "push_in"
  | "pull_out"
  | "pan_left"
  | "pan_right"
  | "tilt_up"
  | "orbit"
  | "handheld_shake";

export type ScreenDirection =
  | "left_to_right"
  | "right_to_left"
  | "toward_camera"
  | "away_from_camera"
  | "top_down"
  | "static";

export type ShotType =
  | "face_portrait"
  | "medium"
  | "wide"
  | "back_view"
  | "silhouette"
  | "macro_detail"
  | "environment";

export type ClipRoute = "auto" | "ref2va" | "fl2va";
export type CropAnchor = "left" | "center" | "right";
export type DialogueEngine = "tts" | "h3_native";
export type StyleMode = "story" | "trailer";
export type AspectRatio = "9:16" | "16:9";
export type ReelLanguage = "en" | "es" | "ja";

export interface CharacterStateSpec {
  base: string;
  prompt: string;
}

export interface LocationPhaseSpec {
  base: string;
  prompt: string;
}

export interface Scene {
  scene_id: number;
  duration_sec: number;
  narration_text: string;
  subtitle_text: string | null;
  image_prompt: string;
  negative_prompt: string;
  motion_prompt: string;
  camera_movement: CameraMovement;
  sfx_cue: string;
  h3_script: string;
  character_refs: string[];
  seed: number | null;
  image_status: AssetStatus;
  clip_status: AssetStatus;
  audio_status: AssetStatus;
  foley_status: AssetStatus;
  image_path: string | null;
  clip_path: string | null;
  upscaled_clip_path: string | null;
  audio_path: string | null;
  foley_path: string | null;
  voice_instruct: string | null;
  source_clip_path: string | null;
  source_frame_path: string | null;
  end_image_path: string | null;
  visual_hint: string | null;
  previs_depth_path: string | null;
  previs_blocking_path: string | null;
  shot_type: ShotType | null;
  has_clear_face: boolean | null;
  crop_anchor: CropAnchor;
  end_image_prompt: string;
  black_lead_sec: number;
  fade_in_sec: number;
  location_id: string | null;
  screen_direction: ScreenDirection | null;
  damage_state: Record<string, string> | string;
  continue_from_scene: number | null;
  trim_start_sec: number;
  trim_end_sec: number;
  audio_bleed_sec: number;
  impact_timestamps_sec: number[];
  music_volume: number | null;
  clip_route: ClipRoute;
  chain_last_frame: boolean;
}

export interface ProjectManifest {
  project_id: string;
  title: string;
  anime_series: string;
  language: ReelLanguage;
  subtitle_language: "en" | "es" | null;
  target_duration_sec: number;
  aspect_ratio: AspectRatio;
  style_mode: StyleMode;
  dialogue_engine: DialogueEngine;
  fps: 24 | 30;
  hook_text_overlay: string;
  caption: string;
  hashtags: string[];
  music_mood: string;
  music_lyrics: string;
  music_path: string | null;
  music_start_sec: number;
  cta_comment_question: string;
  characters: string[];
  character_profiles: Record<string, string>;
  character_series: Record<string, string>;
  character_states: Record<string, CharacterStateSpec>;
  voice_instruct: string;
  combat_rules: string;
  source_video_path: string | null;
  source_section_start: string | null;
  source_section_end: string | null;
  v2v_mode: boolean;
  grade_preset: string;
  subtitle_style: string;
  show_hook: boolean;
  letterbox: boolean;
  tiktok_frame: boolean;
  color_atmosphere: string;
  style_bible: string | null;
  locations: Record<string, string>;
  location_phases: Record<string, LocationPhaseSpec>;
  final_video_path: string | null;
  is_aigc: boolean;
  scenes: Scene[];
}

export interface LintIssue {
  scene_id: number | null;
  severity: "error" | "warning";
  code: string;
  message: string;
}

export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface JobRecord {
  job_id: string;
  kind: string;
  project_id: string;
  params: Record<string, unknown>;
  status: JobStatus;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  logs: string[];
  result: unknown;
  error: string | null;
}

export interface ServiceReport {
  url: string;
  reachable: boolean;
  status_code?: number;
  root?: string;
  error?: string;
}

export interface HealthResponse {
  status: string;
  services: { comfyui?: ServiceReport; strata?: ServiceReport };
  current_job: JobRecord | null;
  queued_jobs: number;
}

export interface RefGroups {
  base: string[];
  real: string[];
  body: string[];
  env: string[];
}

export interface ClipsInventory {
  clips: string[];
  candidates: string[];
  candidate_meta: string[];
  gallery: string | null;
}

export interface ProjectInventory {
  "00_refs": RefGroups;
  "00_music": string[];
  "01_images": string[];
  "02_clips": ClipsInventory;
  "03_audio": string[];
  "04_subtitles": string[];
  "05_output": string[];
}

export interface ProjectDetail {
  project_id: string;
  manifest: ProjectManifest;
  lint: LintIssue[];
  inventory: ProjectInventory;
  thumbnail_url: string | null;
}

export type StatusCounts = Record<string, number>;

export interface ProjectRow {
  project_id: string;
  title: string;
  language: ReelLanguage;
  aspect_ratio: AspectRatio;
  dialogue_engine: DialogueEngine;
  scene_count: number;
  image_status: StatusCounts;
  clip_status: StatusCounts;
  audio_status: StatusCounts;
  foley_status: StatusCounts;
  has_final_video: boolean;
  style_mode: StyleMode;
  grade_preset: string;
  tiktok_frame: boolean;
  thumbnail_url: string | null;
}

export interface ProjectRowError {
  project_id: string;
  error: string;
}

export interface CapabilitiesOption {
  key: string;
  scope: string;
  type: string;
  default: unknown;
  what_it_does: string;
  when_to_use: string;
  when_not_to_use: string;
  requires_workflow: string | null;
  value?: unknown;
  values?: unknown[];
  range?: string;
}

export interface Capabilities {
  dialogue_engines: CapabilitiesOption[];
  video_backends: CapabilitiesOption[];
  scene_routes: CapabilitiesOption[];
  visual_presets: CapabilitiesOption[];
  framing_and_subtitles: CapabilitiesOption[];
  casting_and_continuity: CapabilitiesOption[];
  quality_and_selection: CapabilitiesOption[];
  audio_and_pacing: CapabilitiesOption[];
  grade_looks: Record<string, string>;
  workflows: Record<string, Record<string, unknown>>;
  commands: Record<string, unknown>;
  services?: Record<string, ServiceReport>;
}

export interface ValidateResponse {
  project_id: string;
  valid: boolean;
  scene_count: number;
  errors: LintIssue[];
  warnings: LintIssue[];
}

export interface PatchProjectResponse {
  project_id: string;
  updated: string[];
  manifest: ProjectManifest;
  lint: LintIssue[];
}

export interface PatchSceneResponse {
  project_id: string;
  scene: Scene;
  auto_marked_needs_redo: string[];
  lint: LintIssue[];
}

export interface PickResponse {
  scene: Scene | null;
  lint: LintIssue[];
  [key: string]: unknown;
}