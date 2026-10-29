/**
 * The reel: an ordered cut of clips from the session, trimmed and joined (BOARD Z-029).
 *
 * A reel is a montage, not a render: the shots already exist as files, so a reel only records which ones, in
 * what order, and which frames of each. Everything here is arithmetic on that record — the pure part — so the
 * numbers the tray shows ("3 clips · 9.4 s · 225 frames at 24 fps") and the payload the exporter receives are
 * decided by functions that can be probed without a browser (`tools/ops/probe_reel_sequencer.mjs`).
 *
 * Frames, not seconds, are the unit: a trim handle lands on a frame, and a clip's length is a frame count. The
 * seconds in the readout are derived, never stored.
 */
import type { StudioItem } from "@/store/useStudioStore";

/** One clip on the reel: a shot, plus which part of it plays and where it sits. */
export interface ReelClip {
  /** The reel entry's own id (a shot added, removed and added again is a new entry). */
  id: string;
  /** The session shot this came from. */
  itemId: string;
  /** The file the exporter reads (a gateway URL, as the catalogue serves it). */
  url: string;
  /** Poster for the tray; falls back to `url`. */
  thumbnailUrl: string;
  prompt: string;
  /** The clip's own length, in frames. */
  frames: number;
  /** The clip's own rate. The reel plays at the first clip's rate; the exporter re-encodes when they differ. */
  fps: number;
  /** First frame that plays (0-based, inclusive). */
  startFrame: number;
  /** One past the last frame that plays (exclusive), never past `frames`. */
  endFrame: number;
}

/** The rate a clip is assumed to run at when the catalogue does not say (Wan 2.2 and LTX-2.5 are 24/25). */
export const DEFAULT_REEL_FPS = 24;

/**
 * The rates a reel can be exported at (Z-033, re-cut to 24 / 48 / 60 by Z-124): the clip's own rate, a 48 fps
 * cut, and 60 fps. Both above 30 ask the exporter to invent the frames between the clip's own (`minterpolate`),
 * which is the exporter's own rule (`target_fps > 30`), so the tray's label and the ffmpeg call cannot disagree.
 * 30 is gone: a broadcast rate was the old middle choice, and the reel's other two are the ones people cut at.
 */
export const REEL_FPS_CHOICES = [24, 48, 60] as const;
export type ReelFps = (typeof REEL_FPS_CHOICES)[number];
export const DEFAULT_EXPORT_FPS: ReelFps = 24;

/**
 * A stored or clicked rate brought back to one of the three choices: 48 and 60 are the ones that ask the exporter
 * to interpolate (below 31 the frames are resampled, not invented), and anything unrecognised — including a reel
 * saved while 30 was still offered — is the default.
 */
export function normalizeExportFps(value: unknown): ReelFps {
  const fps = typeof value === "number" ? Math.round(value) : Number.NaN;
  return (REEL_FPS_CHOICES as readonly number[]).includes(fps) ? (fps as ReelFps) : DEFAULT_EXPORT_FPS;
}

/**
 * True when the rate asks the exporter to invent frames rather than resample them. 48 and 60 are those rates:
 * 48 fps from a 24 fps clip is not a resample the exporter can do by dropping or repeating frames in its join, so
 * `concat_clips` interpolates at anything above 30. This is the same line the exporter draws
 * (`interpolate = interpolate or target_fps > 30`), so the tray's label cannot promise something the gateway
 * will not do.
 */
export function interpolatesAt(fps: number): boolean {
  return fps > 30;
}

/** Longest reel the tray will hold. A montage, not a feature: each entry is a whole clip on the timeline. */
export const MAX_REEL_CLIPS = 24;

const whole = (value: number, fallback: number): number =>
  Number.isFinite(value) ? Math.round(value) : fallback;

/**
 * A trim brought back inside the clip: whole frames, at least one frame long, start before end, end no further
 * than the clip. Both bounds are optional, so a caller can move one handle without having to restate the other;
 * a handle pushed past its neighbour takes the neighbour with it rather than producing an empty clip.
 */
export function clampTrim(
  clip: Pick<ReelClip, "frames">,
  startFrame?: number | null,
  endFrame?: number | null
): { startFrame: number; endFrame: number } {
  const frames = Math.max(1, whole(clip.frames, 1));
  const start = Math.min(Math.max(0, whole(startFrame ?? 0, 0)), frames - 1);
  const end = Math.min(Math.max(start + 1, whole(endFrame ?? frames, frames)), frames);
  return { startFrame: start, endFrame: end };
}

/** How many frames of this clip the reel plays. */
export function clipFrames(clip: ReelClip): number {
  return Math.max(0, clip.endFrame - clip.startFrame);
}

/** Seconds of this clip on the reel, at its own rate. */
export function clipSeconds(clip: ReelClip): number {
  const fps = clip.fps > 0 ? clip.fps : DEFAULT_REEL_FPS;
  return clipFrames(clip) / fps;
}

export interface ReelTotals {
  clips: number;
  frames: number;
  seconds: number;
  /** The rate the readout names: the first clip's, which is what the joined file runs at when nothing is cut. */
  fps: number;
}

/**
 * The readout's numbers: how many clips, how long, in frames and seconds. `exportFps` is the rate the reel will be
 * written at; the duration is the same at any rate, the frame count is not (a 60 fps export of a 24 fps cut has
 * two and a half times the frames, invented by the exporter).
 */
export function reelTotals(
  clips: readonly ReelClip[],
  exportFps: number = DEFAULT_REEL_FPS
): ReelTotals {
  const fps = exportFps > 0 ? exportFps : DEFAULT_REEL_FPS;
  const sourceFrames = clips.reduce((sum, clip) => sum + clipFrames(clip), 0);
  const seconds = sourceFrames / (clips[0]?.fps && clips[0].fps > 0 ? clips[0].fps : DEFAULT_REEL_FPS);
  return { clips: clips.length, frames: Math.round(seconds * fps), seconds, fps };
}

/** "3 clips · 9.4s · 225 frames at 24 fps" — the tray's one line. */
export function describeReel(clips: readonly ReelClip[], exportFps: number = DEFAULT_REEL_FPS): string {
  const totals = reelTotals(clips, exportFps);
  if (totals.clips === 0) return "No clips yet - add one from the timeline";
  const clipsLabel = totals.clips === 1 ? "1 clip" : `${totals.clips} clips`;
  return `${clipsLabel} · ${totals.seconds.toFixed(1)}s · ${totals.frames} frames at ${Math.round(totals.fps)} fps`;
}

/** A shot as a reel entry, or null when it cannot go on a reel (a still, or a shot with no file yet). */
export function reelClipFromItem(item: StudioItem): ReelClip | null {
  if (item.type !== "video") return null;
  const url = typeof item.url === "string" ? item.url : "";
  if (url.length === 0) return null;
  const frames = Math.max(1, whole(item.frames ?? 0, 1));
  return {
    id: newReelClipId(),
    itemId: item.id,
    url,
    thumbnailUrl: item.thumbnailUrl || url,
    prompt: item.prompt,
    frames,
    fps: DEFAULT_REEL_FPS,
    ...clampTrim({ frames }),
  };
}

/** A fresh entry id ("reel_" + random suffix). */
export function newReelClipId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return `reel_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `reel_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const text = (value: unknown): string => (typeof value === "string" ? value : "");

/**
 * The entries of a stored reel, as far as they can be read: an entry missing its file or its length is dropped,
 * and every trim is clamped to its clip again (a clip could have been re-rendered shorter). Never throws.
 */
export function readReelClips(value: unknown): ReelClip[] {
  if (!Array.isArray(value)) return [];
  const clips: ReelClip[] = [];
  const seen = new Set<string>();
  for (const raw of value.slice(0, MAX_REEL_CLIPS)) {
    if (!isRecord(raw)) continue;
    const id = text(raw.id);
    const url = text(raw.url);
    const frames = whole(Number(raw.frames), 0);
    if (id.length === 0 || seen.has(id) || url.length === 0 || frames < 1) continue;
    seen.add(id);
    const fps = Number(raw.fps);
    const { startFrame, endFrame } = clampTrim(
      { frames },
      Number(raw.startFrame),
      Number(raw.endFrame)
    );
    clips.push({
      id,
      itemId: text(raw.itemId),
      url,
      thumbnailUrl: text(raw.thumbnailUrl) || url,
      prompt: text(raw.prompt),
      frames,
      fps: Number.isFinite(fps) && fps > 0 ? fps : DEFAULT_REEL_FPS,
      startFrame,
      endFrame,
    });
  }
  return clips;
}

/**
 * The reel with `clip` on the end, or the reel unchanged when the shot is already on it or the reel is full.
 * Adding a shot twice would put the same frames back to back, which is what duplicating an entry is for, and the
 * tray has no way to tell the two apart — so the second add is a no-op.
 */
export function addToReel(clips: readonly ReelClip[], clip: ReelClip): ReelClip[] {
  if (clips.length >= MAX_REEL_CLIPS) return [...clips];
  if (clips.some((entry) => entry.itemId === clip.itemId)) return [...clips];
  return [...clips, clip];
}

/** The reel without that entry. */
export function removeFromReel(clips: readonly ReelClip[], clipId: string): ReelClip[] {
  return clips.filter((clip) => clip.id !== clipId);
}

/** One step left or right; an edge move leaves the order alone. */
export function moveInReel(clips: readonly ReelClip[], clipId: string, direction: -1 | 1): ReelClip[] {
  const at = clips.findIndex((clip) => clip.id === clipId);
  const to = at + direction;
  if (at === -1 || to < 0 || to >= clips.length) return [...clips];
  const next = [...clips];
  const [moved] = next.splice(at, 1);
  next.splice(to, 0, moved);
  return next;
}

/** The reel with one entry's trim set (both bounds clamped to the clip). */
export function trimInReel(
  clips: readonly ReelClip[],
  clipId: string,
  startFrame?: number | null,
  endFrame?: number | null
): ReelClip[] {
  return clips.map((clip) => {
    if (clip.id !== clipId) return clip;
    const current = { startFrame: clip.startFrame, endFrame: clip.endFrame };
    return {
      ...clip,
      ...clampTrim(clip, startFrame ?? current.startFrame, endFrame ?? current.endFrame),
    };
  });
}

/** One entry of the export payload: the file, and the frames of it that play. */
export interface ConcatClipPayload {
  url: string;
  start_frame: number;
  end_frame: number;
}

// -----------------------------------------------------------------------------------------------------------
// The trim handles (Z-124)
//
// The tray draws the clip's whole length as a bar and the playing part as a lit window between two handles. The
// arithmetic that decides where a handle sits, and which frame a pointer at a given place on the bar means, is
// here rather than in the component: the bar can be probed, and a handle cannot drift off the frame the payload
// says it is on.
// -----------------------------------------------------------------------------------------------------------

/** Where the two handles sit on the bar, as percentages of the clip's own length. */
export function trimWindow(clip: Pick<ReelClip, "frames" | "startFrame" | "endFrame">): {
  startPct: number;
  endPct: number;
} {
  const frames = Math.max(1, whole(clip.frames, 1));
  const start = Math.min(Math.max(0, whole(clip.startFrame, 0)), frames);
  const end = Math.min(Math.max(start, whole(clip.endFrame, frames)), frames);
  const pct = (frame: number) => Math.round((frame / frames) * 10000) / 100;
  return { startPct: pct(start), endPct: pct(end) };
}

/**
 * The frame a pointer at `fraction` of the bar lands on: 0 at the left edge, `frames` at the right one, whole
 * frames in between, clamped so a drag that runs off the bar cannot produce a frame the clip does not have.
 */
export function frameAtFraction(frames: number, fraction: number): number {
  const total = Math.max(1, whole(frames, 1));
  const clamped = Number.isFinite(fraction) ? Math.min(1, Math.max(0, fraction)) : 0;
  return Math.min(total, Math.max(0, Math.round(clamped * total)));
}

/** How far a handle moved, in frames, for a drag across `pixels` of a bar `barPixels` wide. */
export function framesForPixels(frames: number, pixels: number, barPixels: number): number {
  if (!Number.isFinite(barPixels) || barPixels <= 0) return 0;
  return Math.round((pixels / barPixels) * Math.max(1, whole(frames, 1)));
}

/**
 * One clip's audio track, as measured in the browser (`lib/waveform.ts` decodes the file and reads its peaks).
 * "unreadable" is a clip whose audio could not be decoded — a clip with no audio track and a clip in a codec the
 * decoder does not know look the same from here, so the tray says "no readable audio" rather than "silent".
 */
export type ClipAudioState = "unknown" | "audio" | "silent" | "unreadable";

/** What the reel knows about the audio of the clips on it, and what the exporter will therefore do with it. */
export interface ReelAudioSummary {
  total: number;
  /** Clips whose file carries a readable audio track. */
  withAudio: number;
  /** Clips measured and found to carry no readable audio. */
  withoutAudio: number;
  /** Clips not measured yet. */
  unknown: number;
  /**
   * What the join will do with the sound, from the exporter's own rule (`exporter.concat_clips`): audio rides
   * along only when **every** clip has it; a mixed reel is joined picture-only rather than given a silent track
   * that pretends to be sound.
   */
  mode: "joined" | "picture_only" | "silent" | "measuring";
  /** The badge's words. */
  label: string;
  /** The badge's tooltip: what was measured, and what the exporter will do about it. */
  detail: string;
}

/**
 * The reel's audio badge, from the per-clip measurements. A clip nobody measured counts as unknown, so the badge
 * says "measuring" rather than guessing; once every clip is measured the mode mirrors `concat_clips`'s rule, and
 * the detail names the clips' count instead of claiming a sync the exporter does not promise.
 */
export function reelAudioSummary(
  clips: readonly ReelClip[],
  states: Readonly<Record<string, ClipAudioState>> = {}
): ReelAudioSummary {
  const total = clips.length;
  let withAudio = 0;
  let unknown = 0;
  for (const clip of clips) {
    const state = states[clip.id] ?? "unknown";
    if (state === "audio") withAudio += 1;
    else if (state === "unknown") unknown += 1;
  }
  const withoutAudio = total - withAudio - unknown;

  if (total === 0) {
    return {
      total,
      withAudio,
      withoutAudio,
      unknown,
      mode: "silent",
      label: "AUDIO -",
      detail: "No clips on the reel yet.",
    };
  }
  if (unknown > 0) {
    return {
      total,
      withAudio,
      withoutAudio,
      unknown,
      mode: "measuring",
      label: "AUDIO ...",
      detail: `Reading the clips' audio tracks (${unknown} of ${total} still to measure).`,
    };
  }
  if (withAudio === total) {
    return {
      total,
      withAudio,
      withoutAudio,
      unknown,
      mode: "joined",
      label: `AUDIO ${withAudio}/${total}`,
      detail:
        `All ${total} clip${total === 1 ? " carries" : "s carry"} a readable audio track; the exporter joins the ` +
        "pictures and their sound together, each trimmed to the same frames.",
    };
  }
  if (withAudio === 0) {
    return {
      total,
      withAudio,
      withoutAudio,
      unknown,
      mode: "silent",
      label: `AUDIO 0/${total}`,
      detail: `None of the ${total} clips reports a readable audio track, so the export has no sound.`,
    };
  }
  return {
    total,
    withAudio,
    withoutAudio,
    unknown,
    mode: "picture_only",
    label: `AUDIO ${withAudio}/${total}`,
    detail:
      `${withAudio} of ${total} clips carry audio. The exporter joins a reel like this picture-only rather than ` +
      "giving it a silent track that pretends to be sound, so this export will have no sound.",
  };
}

/**
 * What `POST /api/v1/export/concat` receives. Whole clips are sent with their full range rather than with the
 * trim omitted, so the exporter never has to guess what "no trim" means for a file it has not probed.
 */
export function concatPayload(
  clips: readonly ReelClip[],
  exportFps: number = DEFAULT_REEL_FPS
): { clips: ConcatClipPayload[]; fps: number; interpolate: boolean } {
  const fps = normalizeExportFps(exportFps);
  return {
    clips: clips.map((clip) => ({
      url: clip.url,
      start_frame: clip.startFrame,
      end_frame: clip.endFrame,
    })),
    fps,
    // said out loud rather than left for the exporter to infer from the number: 60 means "invent the frames"
    interpolate: interpolatesAt(fps),
  };
}
