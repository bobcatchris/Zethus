// Gateway dispatch helpers — the single place where generation calls are
// assembled from the studio settings (steps, guidance, inference cache,
// negative prompt) and the selected checkpoint, then POSTed to
// /api/v1/generate. Composer, Stage actions, and the shell's inpaint apply
// all funnel through here so the wire contract exists exactly once.
//
// The endpoint answers {"job_id", "status": "queued"} and holds a strict
// single-job lock (409 while one runs). The accepted job id is kept in a
// module-level link so the shell can attribute socket telemetry and terminal
// outcomes to exactly the session item that was dispatched — stale packet
// tails from an earlier job can never bleed into a newer one.
import { ASPECT_RATIO_PRESETS } from "@/types/canvas";
import { ratioOfLabel, videoShape } from "@/lib/imageShape";
import { useModelStore } from "@/store/useModelStore";
import { useSettingsStore } from "@/store/useSettingsStore";

/** Dev-only telemetry simulator flag (mirrors the shell's USE_MOCK). */
export const USE_MOCK_TELEMETRY =
  import.meta.env.DEV && import.meta.env.VITE_ZETHUS_MOCK === "1";

/** Longest edge for the Upscale action (px) — 2x capped to a sane ceiling. */
export const UPSCALE_LIMIT = 2048;

export interface Resolution {
  width: number;
  height: number;
}

/**
 * Video pixel shape for an aspect label: the fixed token shapes for the five
 * presets, a same-budget shape for any other "W:H" label (a 3:2 still
 * animates as 768x512), and the 16:9 preset for anything unreadable.
 */
export function resolutionForAspect(aspectRatio: string): Resolution {
  const preset = ASPECT_RATIO_PRESETS.find((p) => p.label === aspectRatio);
  if (preset) return { width: preset.width, height: preset.height };
  const ratio = ratioOfLabel(aspectRatio);
  if (ratio !== null) return videoShape(ratio);
  return { width: ASPECT_RATIO_PRESETS[0].width, height: ASPECT_RATIO_PRESETS[0].height };
}

/** Only gateway-fetchable frames may travel on the wire (blob: URLs cannot). */
export function isSendableImageUrl(
  url: string | undefined | null
): url is string {
  if (!url) return false;
  return url.startsWith("data:") || /^https?:/i.test(url) || url.startsWith("/");
}

/** Resolve a blob: URL to a data URL so dropped stills can condition jobs. */
async function toSendableImage(url: string): Promise<string | null> {
  if (!url.startsWith("blob:")) return url;
  try {
    const blob = await fetch(url).then((res) => res.blob());
    return await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () =>
        resolve(typeof reader.result === "string" ? reader.result : null);
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(blob);
    });
  } catch {
    return null;
  }
}

export interface GenerateCall {
  prompt: string;
  /** Aspect label; ignored when `resolution` is given explicitly. */
  aspectRatio?: string;
  /** Explicit "WxH" override (upscale derives shapes the presets do not hold). */
  resolution?: string;
  seed?: number;
  /** Session item this job belongs to (drives telemetry attribution). */
  itemId?: string;
  /** Checkpoint to run; defaults to the model picked in the Composer. */
  modelId?: string;
  /** Prompt+ (image models): rewrite the text prompt before rendering. */
  promptEnhancer?: boolean;
  /** Image models: keep the generated alpha channel (transparent-background PNG). */
  rgba?: boolean;
  /** Start-frame conditioning (animate / upscale): data URL, path, or http(s). */
  imageStartUrl?: string | null;
  /** PNG data-URL inpaint mask (spatial conditioning). */
  maskPng?: string;
  /** Base frame the mask conditions (data URL or gateway-reachable URL). */
  baseImageUrl?: string | null;
}

export interface ActiveJobLink {
  /** Gateway job id of the last accepted dispatch. */
  jobId: string;
  /** Session item the job was dispatched for. */
  itemId: string;
}

let activeJob: ActiveJobLink | null = null;

/** Job linkage for the last accepted dispatch (null until one queues). */
export function getActiveJobLink(): ActiveJobLink | null {
  return activeJob;
}

/** Drop the linkage once its terminal outcome has been reconciled. */
export function clearActiveJobLink(): void {
  activeJob = null;
}

/**
 * Dispatch one generation job. Returns true when the gateway accepted it
 * (or when the dev telemetry simulator owns the lifecycle); callers flip
 * their session item to "error" on false. Terminal outcomes arrive later on
 * the telemetry socket and are reconciled by the shell.
 */
export async function dispatchGenerate(call: GenerateCall): Promise<boolean> {
  // Mock mode: no gateway is expected to answer — the simulator drives step
  // progress and the terminal outcome for the minted item instead.
  if (USE_MOCK_TELEMETRY) return true;

  const settings = useSettingsStore.getState();
  const modelId = useModelStore.getState().selectedModelId;

  const body: Record<string, unknown> = {
    model_id: call.modelId ?? modelId ?? "auto",
    prompt: call.prompt,
    negative_prompt: settings.negativePrompt,
    steps: settings.steps,
    resolution:
      call.resolution ??
      (() => {
        const r = resolutionForAspect(call.aspectRatio ?? "16:9");
        return `${r.width}x${r.height}`;
      })(),
    cfg: settings.cfgScale,
    teacache: settings.teacacheEnabled,
    ...(call.seed !== undefined ? { seed: call.seed } : {}),
    ...(call.promptEnhancer ? { prompt_enhancer: "T" } : {}),
    ...(call.rgba ? { rgba: true } : {}),
    ...(call.maskPng ? { mask_png: call.maskPng } : {}),
    ...(isSendableImageUrl(call.baseImageUrl)
      ? { base_image_url: call.baseImageUrl }
      : {}),
  };

  if (call.imageStartUrl) {
    const sendable = await toSendableImage(call.imageStartUrl);
    if (sendable) {
      if (sendable.startsWith("data:")) body.image_b64 = sendable;
      else body.image_path = sendable;
    }
  }

  try {
    const res = await fetch("/api/v1/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) return false; // 409 single-job lock, 503 worker down, ...
    const data = (await res.json().catch(() => ({}))) as { job_id?: unknown };
    if (
      call.itemId &&
      typeof data.job_id === "string" &&
      data.job_id.length > 0
    ) {
      activeJob = { jobId: data.job_id, itemId: call.itemId };
    }
    return true;
  } catch {
    return false; // gateway unreachable — caller flags the item
  }
}
