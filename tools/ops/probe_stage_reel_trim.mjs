// CPU-only probe for Z-124's reel trim, export rate and audio badge:
//   frontend/src/lib/reel.ts            the frame trim, the 24/48/60 export rate, the concat payload, the audio badge
//   frontend/src/lib/waveform.ts        the peak envelope the waveform is drawn from (the pure half)
//   frontend/src/store/useReelStore.ts  the cut as it is kept, and whether a trim survives a reload
//
// The numbers here are the ones the tray prints and the ones `POST /api/v1/export/concat` receives, so the check
// that matters most is the last one: what a handle drag puts on the wire is exactly what the exporter will read
// (`ConcatRequest.clips[].start_frame` / `end_frame`, `fps`, `interpolate`).
//
//   node tools/ops/probe_stage_reel_trim.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `stageReelTrimProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

globalThis.localStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/reel";',
      'export { peaksFromChannels, audioStateOf, WAVEFORM_BUCKETS } from "@/lib/waveform";',
      'export { useReelStore } from "@/store/useReelStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

/** A reel entry: 96 frames at 24 fps, whole, with audio. */
const clip = (over = {}) => ({
  id: over.id ?? "reel_a",
  itemId: over.itemId ?? "shot_a",
  url: over.url ?? "/outputs/videos/a.mp4",
  thumbnailUrl: "/outputs/videos/a.png",
  prompt: "a lighthouse in fog",
  frames: 96,
  fps: 24,
  startFrame: 0,
  endFrame: 96,
  ...over,
});

// =============================================================================================================
// 1. The export rate: 24 / 48 / 60, and what each one asks ffmpeg to do
// =============================================================================================================
check(
  "the chip offers exactly 24 / 48 / 60",
  JSON.stringify([...m.REEL_FPS_CHOICES]) === JSON.stringify([24, 48, 60]),
  show([...m.REEL_FPS_CHOICES])
);
check(
  "48 and 60 ask the exporter to interpolate; 24 is the clips' own rate",
  m.interpolatesAt(48) === true && m.interpolatesAt(60) === true && m.interpolatesAt(24) === false,
  show([24, 48, 60].map((fps) => [fps, m.interpolatesAt(fps)]))
);
check(
  "each offered rate survives a round trip through the store's normaliser",
  [24, 48, 60].every((fps) => m.normalizeExportFps(fps) === fps),
  show([24, 48, 60].map((fps) => m.normalizeExportFps(fps)))
);
check(
  "a reel saved while 30 was still offered comes back at 24 (30 is no longer a choice)",
  m.normalizeExportFps(30) === 24 && m.normalizeExportFps(23.6) === 24,
  show([30, 23.6].map((fps) => m.normalizeExportFps(fps)))
);
check(
  "the payload's fps and interpolate flag follow the chip",
  (() => {
    const at24 = m.concatPayload([clip()], 24);
    const at48 = m.concatPayload([clip()], 48);
    const at60 = m.concatPayload([clip()], 60);
    return at24.fps === 24 && at24.interpolate === false && at48.fps === 48 && at48.interpolate === true
      && at60.fps === 60 && at60.interpolate === true;
  })()
);
check(
  "the readout names the rate the file will be written at",
  m.describeReel([clip(), clip({ id: "reel_b", itemId: "shot_b" })], 48).endsWith("at 48 fps"),
  m.describeReel([clip(), clip({ id: "reel_b", itemId: "shot_b" })], 48)
);
check(
  "...and the duration is the same at any rate (only the frame count changes)",
  (() => {
    const clips = [clip()];
    const a = m.reelTotals(clips, 24);
    const b = m.reelTotals(clips, 60);
    return Math.abs(a.seconds - b.seconds) < 1e-9 && a.frames === 96 && b.frames === 240;
  })()
);

// =============================================================================================================
// 2. The trim handles: where they sit, and which frame a pointer means
// =============================================================================================================
let window_ = m.trimWindow(clip({ startFrame: 24, endFrame: 72 }));
check(
  "a 96-frame clip trimmed to 24..72 puts its handles at 25 % and 75 %",
  window_.startPct === 25 && window_.endPct === 75,
  show(window_)
);
check(
  "a whole clip has its handles on the edges",
  (() => {
    const w = m.trimWindow(clip());
    return w.startPct === 0 && w.endPct === 100;
  })(),
  show(m.trimWindow(clip()))
);
check(
  "a one-frame clip still spans the bar",
  (() => {
    const w = m.trimWindow(clip({ frames: 1, startFrame: 0, endFrame: 1 }));
    return w.startPct === 0 && w.endPct === 100;
  })(),
  show(m.trimWindow(clip({ frames: 1, startFrame: 0, endFrame: 1 })))
);
check(
  "a pointer at the middle of a 96-frame bar is frame 48",
  m.frameAtFraction(96, 0.5) === 48,
  show(m.frameAtFraction(96, 0.5))
);
check(
  "a drag past either edge stops at the clip's own frames",
  m.frameAtFraction(96, -0.4) === 0 && m.frameAtFraction(96, 1.4) === 96,
  show([m.frameAtFraction(96, -0.4), m.frameAtFraction(96, 1.4)])
);
check(
  "a NaN fraction is frame 0 rather than a broken handle",
  m.frameAtFraction(96, Number.NaN) === 0
);
check(
  "a drag is measured in whole frames of the bar it crosses",
  m.framesForPixels(96, 152, 152) === 96 && m.framesForPixels(96, 76, 152) === 48,
  show([m.framesForPixels(96, 152, 152), m.framesForPixels(96, 76, 152)])
);
check(
  "a bar with no width moves nothing",
  m.framesForPixels(96, 20, 0) === 0 && m.framesForPixels(96, 20, Number.NaN) === 0
);

// -- the trim is non-destructive: the clip keeps its length, only the window moves --------------------------
const reel = [clip({ id: "reel_a" }), clip({ id: "reel_b", itemId: "shot_b", url: "/outputs/videos/b.mp4" })];
const trimmed = m.trimInReel(reel, "reel_a", 24, 72);
check(
  "trimming one entry sets its window and leaves its length alone",
  trimmed[0].startFrame === 24 && trimmed[0].endFrame === 72 && trimmed[0].frames === 96,
  show(trimmed[0])
);
check(
  "...and the reel it came from is untouched (the cut is copied, not mutated)",
  reel[0].startFrame === 0 && reel[0].endFrame === 96,
  show(reel[0])
);
check(
  "...and the other entries are the same objects",
  trimmed[1] === reel[1]
);
check(
  "the played length is the window, and the seconds follow the clip's own rate",
  m.clipFrames(trimmed[0]) === 48 && Math.abs(m.clipSeconds(trimmed[0]) - 2) < 1e-9,
  show([m.clipFrames(trimmed[0]), m.clipSeconds(trimmed[0])])
);
check(
  "a handle pushed past its neighbour takes it along instead of emptying the clip",
  (() => {
    const next = m.trimInReel(reel, "reel_a", 90, 40);
    return next[0].startFrame === 90 && next[0].endFrame === 91;
  })(),
  show(m.trimInReel(reel, "reel_a", 90, 40)[0])
);
check(
  "a window wider than the clip is clamped to it",
  (() => {
    const next = m.trimInReel(reel, "reel_a", -12, 400);
    return next[0].startFrame === 0 && next[0].endFrame === 96;
  })(),
  show(m.trimInReel(reel, "reel_a", -12, 400)[0])
);
check(
  "clampTrim never produces an empty or inverted window",
  (() => {
    const cases = [[0, 0], [96, 96], [200, 3], [50, 50]];
    return cases.every(([start, end]) => {
      const c = m.clampTrim({ frames: 96 }, start, end);
      return c.endFrame > c.startFrame && c.startFrame >= 0 && c.endFrame <= 96;
    });
  })()
);

// =============================================================================================================
// 3. What the exporter is told: the payload the trim produces
// =============================================================================================================
const payload = m.concatPayload(trimmed, 60);
check(
  "the payload carries one entry per clip, in order, with its frame range",
  payload.clips.length === 2 &&
    payload.clips[0].url === "/outputs/videos/a.mp4" &&
    payload.clips[0].start_frame === 24 &&
    payload.clips[0].end_frame === 72 &&
    payload.clips[1].start_frame === 0 &&
    payload.clips[1].end_frame === 96,
  show(payload)
);
check(
  "a whole clip is sent with its full range rather than with the trim omitted",
  payload.clips[1].start_frame === 0 && payload.clips[1].end_frame === 96,
  show(payload.clips[1])
);
check(
  "...and the rate and the interpolate flag ride beside the clips",
  payload.fps === 60 && payload.interpolate === true,
  show({ fps: payload.fps, interpolate: payload.interpolate })
);
check(
  "the payload uses the gateway's own field names (ConcatRequest)",
  JSON.stringify(Object.keys(payload).sort()) === JSON.stringify(["clips", "fps", "interpolate"]) &&
    JSON.stringify(Object.keys(payload.clips[0]).sort()) === JSON.stringify(["end_frame", "start_frame", "url"]),
  show({ top: Object.keys(payload), clip: Object.keys(payload.clips[0]) })
);
check(
  "an empty reel makes an empty payload, not a broken one",
  (() => {
    const empty = m.concatPayload([], 24);
    return empty.clips.length === 0 && empty.fps === 24 && empty.interpolate === false;
  })()
);

// =============================================================================================================
// 4. The audio badge: measured peaks in, and what the join will really do out
// =============================================================================================================
const ramp = new Float32Array([0, 0.25, 0.5, 1, 0.5, 0.25, 0, 0]);
let peaks = m.peaksFromChannels([ramp], 4);
check(
  "the envelope takes the loudest sample of each bucket, normalised to the loudest bucket",
  JSON.stringify(peaks) === JSON.stringify([0.25, 1, 0.5, 0]),
  show(peaks)
);
check(
  "two channels are read together, so a signal panned to one side still shows",
  (() => {
    const left = new Float32Array([0, 0, 0, 0]);
    const right = new Float32Array([0, 0.8, 0.4, 0]);
    const both = m.peaksFromChannels([left, right], 2);
    return both[0] === 1 && both[1] === 0.5;
  })(),
  show(
    m.peaksFromChannels([new Float32Array([0, 0, 0, 0]), new Float32Array([0, 0.8, 0.4, 0])], 2)
  )
);
check(
  "a silent track is all zeros, not a flat invented line",
  JSON.stringify(m.peaksFromChannels([new Float32Array([0, 0, 0, 0])], 3)) === JSON.stringify([0, 0, 0]),
  show(m.peaksFromChannels([new Float32Array([0, 0, 0, 0])], 3))
);
check(
  "no channels at all gives no peaks",
  m.peaksFromChannels([], 8).length === 0 && m.peaksFromChannels([new Float32Array(0)], 8).length === 0
);
check(
  "the bucket count is honoured (the waveform's resolution)",
  m.peaksFromChannels([ramp], m.WAVEFORM_BUCKETS).length === m.WAVEFORM_BUCKETS
);
check(
  "a track with signal is 'audio', an empty one is 'silent', no channel at all is 'silent'",
  m.audioStateOf([0.2, 0.9, 0.1], 2) === "audio" &&
    m.audioStateOf([0, 0, 0], 2) === "silent" &&
    m.audioStateOf([], 0) === "silent",
  show([m.audioStateOf([0.2, 0.9, 0.1], 2), m.audioStateOf([0, 0, 0], 2), m.audioStateOf([], 0)])
);

const three = [clip({ id: "a" }), clip({ id: "b", itemId: "s_b" }), clip({ id: "c", itemId: "s_c" })];
let audio = m.reelAudioSummary([], {});
check(
  "an empty reel says so instead of 'AUDIO 0/0'",
  audio.total === 0 && audio.mode === "silent" && audio.label === "AUDIO -",
  show(audio)
);
audio = m.reelAudioSummary(three, {});
check(
  "clips nobody has measured read as 'measuring', not as silent",
  audio.unknown === 3 && audio.mode === "measuring" && audio.detail.includes("still to measure"),
  show(audio)
);
audio = m.reelAudioSummary(three, { a: "audio", b: "audio", c: "audio" });
check(
  "every clip with audio reads as a joined reel",
  audio.mode === "joined" && audio.withAudio === 3 && audio.label === "AUDIO 3/3",
  show(audio)
);
check(
  "...and its detail promises exactly what the exporter does",
  audio.detail.includes("joins the pictures and their sound"),
  audio.detail
);
audio = m.reelAudioSummary(three, { a: "audio", b: "silent", c: "audio" });
check(
  "a mixed reel says the export will be picture-only (exporter.concat_clips drops the audio)",
  audio.mode === "picture_only" && audio.label === "AUDIO 2/3",
  show(audio)
);
check(
  "...and says so in words, including that there will be no sound",
  audio.detail.includes("picture-only") && audio.detail.includes("no sound"),
  audio.detail
);
audio = m.reelAudioSummary(three, { a: "silent", b: "unreadable", c: "silent" });
check(
  "a reel with no readable audio says the export has no sound",
  audio.mode === "silent" && audio.label === "AUDIO 0/3" && audio.detail.includes("no sound"),
  show(audio)
);
check(
  "an unreadable clip counts as 'no readable audio', not as unknown",
  m.reelAudioSummary(three, { a: "unreadable", b: "unreadable", c: "unreadable" }).unknown === 0
);
check(
  "a half-measured reel stays 'measuring' (the badge never guesses)",
  m.reelAudioSummary(three, { a: "audio" }).mode === "measuring" &&
    m.reelAudioSummary(three, { a: "audio" }).unknown === 2
);
check(
  "one clip with audio reads 'AUDIO 1/1'",
  m.reelAudioSummary([clip()], { reel_a: "audio" }).label === "AUDIO 1/1"
);

// =============================================================================================================
// 5. The cut as the store keeps it: a trim survives a reload
// =============================================================================================================
const store = m.useReelStore;
store.getState().clear();
store.getState().addClip({
  id: "shot_a",
  type: "video",
  url: "/outputs/videos/a.mp4",
  thumbnailUrl: "/outputs/videos/a.png",
  prompt: "a lighthouse in fog",
  seed: 7,
  aspectRatio: "16:9",
  frames: 96,
  status: "completed",
});
check(
  "adding a clip puts it on the reel whole",
  store.getState().clips.length === 1 &&
    store.getState().clips[0].startFrame === 0 &&
    store.getState().clips[0].endFrame === 96,
  show(store.getState().clips)
);
const clipId = store.getState().clips[0].id;
store.getState().setTrim(clipId, 24, 72);
check(
  "the store's trim is the one the bar drew",
  store.getState().clips[0].startFrame === 24 && store.getState().clips[0].endFrame === 72,
  show(store.getState().clips[0])
);
store.getState().setExportFps(48);
check("the chosen rate is kept on the store", store.getState().exportFps === 48);

const stored = JSON.parse(JSON.stringify(store.getState().clips));
const reopened = m.readReelClips(stored);
check(
  "a stored trim reopens on the same frames",
  reopened.length === 1 && reopened[0].startFrame === 24 && reopened[0].endFrame === 72,
  show(reopened)
);
check(
  "a stored trim beyond a re-rendered shorter clip is clamped, not trusted",
  (() => {
    const short = m.readReelClips([{ ...stored[0], frames: 30 }]);
    return short[0].startFrame === 24 && short[0].endFrame === 30;
  })(),
  show(m.readReelClips([{ ...stored[0], frames: 30 }]))
);
check(
  "a stored rate that is no longer offered comes back as the default",
  m.normalizeExportFps(30) === 24 && m.normalizeExportFps("48") === 24
);

// =============================================================================================================
// 6. Brand purity (Operating Law 7)
// =============================================================================================================
const BANNED = ["zethus", "zethus", "kokon", "comfyui", "automatic1111", "sd-webui"];
const uiText = [
  ...m.REEL_FPS_CHOICES.map(String),
  m.reelAudioSummary(three, { a: "audio", b: "silent", c: "audio" }).label,
  m.reelAudioSummary(three, { a: "audio", b: "silent", c: "audio" }).detail,
  m.reelAudioSummary(three, { a: "audio", b: "audio", c: "audio" }).detail,
  m.describeReel(three, 48),
].join(" ");
check(
  "every chip, badge and line the tray prints is brand-pure",
  BANNED.every((term) => !uiText.toLowerCase().includes(term)),
  uiText
);

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
