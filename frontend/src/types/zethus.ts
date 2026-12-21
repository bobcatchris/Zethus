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
  /**
   * The render phase. `encoding` / `audio_decode` / `exporting` / `finalising` are the native core's own
   * phases (text encode, the audio vocoder, the mux, the receipt) — see `lib/telemetryPhase.ts`, which maps
   * the engine's words onto these.
   */
  status:
    | "idle"
    | "loading"
    | "enhancing"
    | "encoding"
    | "denoising"
    | "decoding_vae"
    | "audio_decode"
    | "exporting"
    | "finalising"
    | "complete"
    | "error";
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
  /**
   * The runtime's own dedicated view (Z-089): what the engine believes it holds. `vram_dedicated_mb` carries the
   * same reading on the worker's packets; both names are accepted.
   */
  vram_dedicated_runtime_mb?: number;
  /**
   * The OS (WDDM) commit of the process. It stays charged after an unload - the segments are reusable by the
   * process but only process exit returns them - which is why it is shown beside the runtime view, never instead
   * of it (Z-122).
   */
  vram_dedicated_os_mb?: number;
  /** The effective figure the guard and the lease judge: `max(runtime, os)`. */
  vram_dedicated_used_mb?: number;
  /** How fresh the OS figure is: "live" | "last_sample" | "unavailable" (Z-104). */
  vram_dedicated_os_source?: string;
  /**
   * The attention backend this event was stamped with (`attention`, Z-132): the mode the studio chose, which is
   * "auto" until it chooses one.
   */
  attention?: string;
  /**
   * The backend the job's family really resolved to (`attention_resolved` on `job_started`, Z-132). On MiniMax
   * H3 an "auto" choice resolves to veda, so this is the field a receipt can honestly name.
   */
  attention_resolved?: string;
  /**
   * The pass this packet counts (`phase` on every `step_progress`): the pipeline's own name for it. On a
   * two-stage job `step` and `total_steps` restart here, so the Studio needs the name to say which pass the
   * counter belongs to (Z-341 / Z-342).
   */
  phase?: string;
  /** The 1-based pass index (`pass_no`): what tells a restarted counter from a repeat packet (Z-341). */
  pass_no?: number;
}

/**
 * The core's own verdict on one adapter for one engine family (Z-216).
 *
 * The gateway asks the core's `inspect-adapter` - the same C++ path a job's door runs
 * (`native/core/src/cli.cpp:431`) - and publishes the answer beside the adapter it describes. `fit` is that
 * answer and nothing else: a refusal carries the core's own sentence, and a family with no entry here was never
 * asked, which is not the same thing as fitting.
 */
export interface CoreVerdict {
  fit: boolean;
  /** The core's own words for a refusal; empty when it fits. */
  reason: string;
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
  /** Quantization tag: NVFP4-HQ | W4A8 | int8_convrot | Q6_K | Q8_0 | Q4_K_M | bf16. */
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
  /**
   * Where this checkpoint's jobs run, and why (Z-121, from the gateway's route decision). Absent on a gateway
   * that publishes no routing yet - the row then shows no route badge rather than a guess.
   */
  route?: ModelRoute;
  /**
   * Component readiness of the checkpoint's family (Z-113): how many parts the pipeline declares, how many are
   * on disk, and whether the manifest's digests agree. Absent on gateways that publish no provenance yet.
   */
  components?: ModelComponents;
  /**
   * The core's per-family verdict for this adapter (Z-216), keyed by engine family. A key that is present is
   * the core's answer; a family with no key was never asked - no core connected, a stale binary, or a family
   * whose route is not a promoted native one - and the drawer must not turn that silence into a promise.
   */
  core_verdicts?: Record<string, CoreVerdict>;
}

/** How a checkpoint's jobs run, in the gateway's own words. */
export interface ModelRoute {
  /** "native": the core renders it; "hybrid": the core renders it under a historical label; "legacy": not runnable (the dispatch fails the job with the reason). */
  mode: "native" | "hybrid" | "legacy";
  /** Why that route was chosen - shown verbatim in the row's tooltip. */
  reason: string;
  /** The qualification the manifest granted ("parity_verified", ...), when it names one. */
  qualification?: string;
  /** True when an environment override decided the route, not the manifest. */
  forced?: boolean;
  /**
   * True when the route's core holds the clip's first frame itself (the gateway's `routing.first_frame_stage`): the
   * picture goes to the core as pixels, the core's own video encoder turns it into latents and renders the clip, so a
   * first frame does not get the job refused. Published only when true; a last frame gets it refused unless
   * `last_frame` says the core takes that too.
   */
  first_frame?: boolean;
  /**
   * True when the route's core guides the clip with its last frame itself (the gateway's `routing.last_frame_stage`):
   * the core's own video encoder turns the end picture into latents, appends them to the clip as a guide and renders
   * it, so a last frame does not get the job refused. A stage of its own, claimed and judged apart from `first_frame`;
   * published only when true.
   */
  last_frame?: boolean;
  /**
   * True when the route takes a camera move (the entry's `accepts.camera_motion`, M1-048): the gateway puts the move into the words of the prompt
   * before the text is read, and never tells the core of it, so a move does not fail the job here. Published only
   * when true; every other core route refuses a move other than "static", and so does a forced native route (it skips the gateway's step).
   */
  camera_motion?: boolean;
  /**
   * True when the route takes a job's reference pictures (the entry's `accepts.image_refs`, or a dit2d kind, where they are the Krea
   * conditioning pictures the core encodes itself), so they do not get the job refused. The reference picker reads it and stays quiet
   * where it is set; published only when true.
   */
  image_refs?: boolean;
}

/**
 * What the checkpoint's pipeline is made of (Z-113). Every field is optional: the shape is the gateway's, and a
 * reader must survive a partial one instead of pretending a number it did not receive.
 */
export interface ModelComponents {
  /** Components the family's manifest declares. */
  declared?: number;
  /** Components found on disk. */
  present?: number;
  /** Components that are real files on the local drive (the rest are links to another drive). */
  local?: number;
  /** Component names the catalogue could not find. */
  missing?: string[];
  /** "verified" when the manifest's digests match the files, otherwise the gateway's own word. */
  manifest?: string;
  /** Component name -> where it runs ("native", "python_compatibility"), when the gateway publishes it. */
  routes?: Record<string, string>;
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
 * editor's Apply can repaint the painted area on it (the Studio asks before it offers the action); `krea_pose_pv`
 * is Krea Pose Control's PV mode (a DWPose skeleton drawn from a photo), carried by the three Krea checkpoints only.
 */
export type ModelFeature = "prompt_enhancer" | "rgba" | "inpaint" | "krea_pose_pv";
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
