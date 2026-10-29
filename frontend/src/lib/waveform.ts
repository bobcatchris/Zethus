/**
 * The clips' audio, measured rather than drawn (Z-124).
 *
 * The reel sequencer shows a waveform under each clip's trim bar and an `AUDIO 2/3` badge on the tray. Both come
 * from the file itself: the browser decodes the clip's audio track (`decodeAudioData`, the same MP4/AAC the
 * gateway wrote) and this module reduces it to a peak envelope. Nothing is synthesised — a clip with no readable
 * audio track draws no waveform and counts as such in the badge, which is the only honest answer for a file
 * nobody could decode.
 *
 * The split matters for what the tray may claim: `reelAudioSummary` mirrors `exporter.concat_clips`'s own rule
 * (audio rides along only when every clip has it, and a mixed reel is joined picture-only), so the badge says
 * what the export will really do instead of promising a soundtrack the join would drop.
 *
 * `peaksFromChannels` and `audioStateOf` are pure and probed in node (`probe_stage_reel_trim.mjs`); the decode
 * and the fetch need a browser and are the thin part around them.
 */
import { useEffect, useState } from "react";
import type { ClipAudioState } from "@/lib/reel";

/** How many columns a waveform is reduced to. Enough to read a sentence of speech, cheap to draw. */
export const WAVEFORM_BUCKETS = 96;

export interface Waveform {
  /** "audio" when a readable track with signal was found, "silent" when the track is empty, "unreadable" when the
   *  file could not be decoded at all (which is also what a clip with no audio track looks like from here). */
  state: ClipAudioState;
  /** Peak amplitude per bucket, 0..1, normalised to the loudest bucket. Empty when there is nothing to draw. */
  peaks: number[];
  /** Channels the decoder found. */
  channels: number;
  /** The track's length in seconds, 0 when it could not be read. */
  durationS: number;
}

export const EMPTY_WAVEFORM: Waveform = { state: "unknown", peaks: [], channels: 0, durationS: 0 };

/**
 * The peak envelope of one or more channel sample arrays, in `buckets` steps, normalised so the loudest bucket is
 * 1. A silent track gives all zeros rather than a flat line at some arbitrary height, and the peak is taken over
 * every channel so a signal panned to one side is still visible.
 */
export function peaksFromChannels(channels: readonly Float32Array[], buckets: number): number[] {
  const usable = channels.filter((channel) => channel !== undefined && channel !== null && channel.length > 0);
  const count = Math.max(1, Math.round(buckets));
  if (usable.length === 0) return [];
  const length = Math.min(...usable.map((channel) => channel.length));
  const peaks: number[] = [];
  for (let bucket = 0; bucket < count; bucket += 1) {
    const from = Math.floor((bucket * length) / count);
    const to = Math.max(from + 1, Math.floor(((bucket + 1) * length) / count));
    let peak = 0;
    for (const channel of usable) {
      const end = Math.min(to, channel.length);
      for (let i = from; i < end; i += 1) {
        const value = Math.abs(channel[i]);
        if (value > peak) peak = value;
      }
    }
    peaks.push(peak);
  }
  const loudest = peaks.reduce((max, peak) => Math.max(max, peak), 0);
  if (loudest <= 0) return peaks.map(() => 0);
  return peaks.map((peak) => Math.round((peak / loudest) * 1000) / 1000);
}

/**
 * What a decoded track is: "silent" when there is no channel or no signal above the noise floor (a track that
 * exists but carries nothing is not audio), "audio" otherwise. The floor is deliberately tiny — a quiet take is
 * still a take.
 */
export function audioStateOf(peaks: readonly number[], channels: number): ClipAudioState {
  if (channels <= 0) return "silent";
  const loudest = peaks.reduce((max, peak) => Math.max(max, peak), 0);
  return loudest > 0.001 ? "audio" : "silent";
}

/** Decode one file's audio and reduce it. A codec the browser cannot read comes back "unreadable", never a throw. */
export async function decodeWaveform(data: ArrayBuffer, buckets: number = WAVEFORM_BUCKETS): Promise<Waveform> {
  const ctor =
    typeof window !== "undefined"
      ? (window.AudioContext ??
        (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext)
      : undefined;
  if (!ctor) return { ...EMPTY_WAVEFORM, state: "unreadable" };
  const context = new ctor();
  try {
    // a copy: some decoders detach the buffer they are handed
    const buffer = await context.decodeAudioData(data.slice(0));
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) =>
      buffer.getChannelData(index)
    );
    const peaks = peaksFromChannels(channels, buckets);
    return {
      state: audioStateOf(peaks, buffer.numberOfChannels),
      peaks,
      channels: buffer.numberOfChannels,
      durationS: buffer.duration,
    };
  } catch {
    return { ...EMPTY_WAVEFORM, state: "unreadable" };
  } finally {
    void context.close?.().catch(() => undefined);
  }
}

/** One decode per file, however many clips point at it. */
const cache = new Map<string, Promise<Waveform>>();

/** Measure one clip file's audio. Never rejects: a failed fetch or decode is an "unreadable" answer. */
export function loadWaveform(url: string, buckets: number = WAVEFORM_BUCKETS): Promise<Waveform> {
  if (typeof url !== "string" || url.length === 0) return Promise.resolve({ ...EMPTY_WAVEFORM });
  const key = `${url}#${buckets}`;
  const held = cache.get(key);
  if (held !== undefined) return held;
  const job = (async (): Promise<Waveform> => {
    try {
      const res = await fetch(url);
      if (!res.ok) return { ...EMPTY_WAVEFORM, state: "unreadable" };
      return await decodeWaveform(await res.arrayBuffer(), buckets);
    } catch {
      return { ...EMPTY_WAVEFORM, state: "unreadable" };
    }
  })();
  cache.set(key, job);
  return job;
}

/** Drop a cached measurement (a clip re-rendered under the same URL). */
export function forgetWaveform(url: string): void {
  for (const key of [...cache.keys()]) {
    if (key.startsWith(`${url}#`)) cache.delete(key);
  }
}

/** The measurement for one clip, as the tray draws it: "unknown" until the decode answers. */
export function useWaveform(url: string | null | undefined): Waveform {
  const [waveform, setWaveform] = useState<Waveform>(EMPTY_WAVEFORM);
  useEffect(() => {
    if (typeof url !== "string" || url.length === 0) {
      setWaveform(EMPTY_WAVEFORM);
      return;
    }
    let live = true;
    void loadWaveform(url).then((answer) => {
      if (live) setWaveform(answer);
    });
    return () => {
      live = false;
    };
  }, [url]);
  return waveform;
}
