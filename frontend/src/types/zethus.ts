// Shared Universal Type Contract for Project Zethus
// Reference: S:\Zethus\ZETHUS_DESIGN_SYSTEM.md

export interface GenerationParams {
  prompt: string;
  negative_prompt?: string;
  model_id: string;
  profile: "Profile4_LowRAM_LowVRAM" | "Profile1_HighRAM_HighVRAM";
  steps: number;
  cfg_scale: number;
  width: number;
  height: number;
  frames: number;
  fps: number;
  seed: number;
  teacache_enabled: boolean;
  teacache_threshold: number; // default 0.10
  loras?: Array<{ name: string; weight: number }>;
  control_images?: Array<{ id: string; url: string; strength: number; enabled: boolean }>;
}

export interface TelemetryPacket {
  job_id: string;
  status: "idle" | "loading" | "enhancing" | "denoising" | "decoding_vae" | "complete" | "error";
  step: number;
  total_steps: number;
  step_time_s: number;
  denoise_elapsed_s: number;
  eta_s: number;
  tflops_sustained: number;
  teacache_skipped: boolean;
  vram_dedicated_mb: number;
  vram_shared_mb: number;
  cu_occupancy_pct: number;
  gpu_temp_c: number;
}

/**
 * One discovered checkpoint, mirroring GET /api/v1/models
 * (backend/app/main.py `_discover_models`): every .safetensors/.gguf under
 * ckpts/ minus auxiliary assets (VAE, wav2vec, upscalers, ...).
 */
export interface ModelInfo {
  /** Checkpoint id (file stem) — the value sent as GenerationParams.model_id. */
  model_id: string;
  file: string;
  /** Path relative to ckpts/ with forward slashes ("wan_2_2/model.safetensors"). */
  relative_path: string;
  /** Raw family key: first path segment under ckpts/ ("wan_2_2", "ltx_video", ...). */
  family: string;
  /** Quantization tag: NVFP4-HQ | int8_convrot | Q6_K | Q8_0 | Q4_K_M | bf16. */
  quant: string;
  size_gb: number;
  /** Render target: a still image model or a video model (null when the engine does not know it). */
  kind?: "image" | "video" | null;
  /** Engine family key when the engine has a pipeline definition for the checkpoint. */
  engine_family?: string | null;
  /** True when a loader exists, so Generate can really run it (absent on older gateways). */
  runnable?: boolean;
  /**
   * "checkpoint": the main weights of a pipeline the engine renders with. "raw": any other file in the
   * weight store (text encoder, vocoder, segmenter, adapter, the second expert of a pair, a model with
   * no pipeline yet). Absent on older gateways, which list checkpoints only.
   */
  role?: ModelRole;
  /** Inspector capabilities: "ready" runs now, "pending" is supported but not wired, "none" hides the control. */
  features?: Partial<Record<ModelFeature, FeatureState>>;
  /** Frame grid and rate of a video checkpoint the engine can run (null for stills and unknown files). */
  clip?: ClipSpec | null;
}

/**
 * The clip lengths a video checkpoint renders: every valid frame count is
 * `frame_offset + frame_step * k` (Wan 2.2: 4k + 1 at 16 fps, LTX: 8k + 1,
 * MiniMax H3: 17k + 5 at 24 fps), and none is shorter than `min_frames`.
 */
export interface ClipSpec {
  fps: number;
  frame_step: number;
  frame_offset: number;
  min_frames: number;
}

/** What a file in the weight store is to the engine (see `ModelInfo.role`). */
/**
 * What a catalogue file is for: a checkpoint to render with, a raw weight file (encoder, VAE, adapter...),
 * or a LoRA an adapter can be stacked from (Z-031). The gateway sends "lora" only for a file it can stack;
 * a scene-embedding adapter is a raw file, not a LoRA.
 */
export type ModelRole = "checkpoint" | "raw" | "lora";

/**
 * Optional features a checkpoint can carry: Prompt+ and RGBA are inspector chips; `inpaint` is whether the mask
 * editor's Apply can repaint the painted area on it (the Studio asks before it offers the action).
 */
export type ModelFeature = "prompt_enhancer" | "rgba" | "inpaint";
export type FeatureState = "ready" | "pending" | "none";

/** Envelope of GET /api/v1/models. */
export interface ModelsResponse {
  models: ModelInfo[];
  ckpts_dir: string;
}

export interface PresetInfo {
  id: string;
  title: string;
  subtitle: string;
  badge: string;
  model_id: string;
  default_params: Partial<GenerationParams>;
}
