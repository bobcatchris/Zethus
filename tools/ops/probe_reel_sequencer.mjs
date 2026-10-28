// CPU-only probe for the reel sequencer (BOARD Z-029):
//   frontend/src/lib/reel.ts          what a reel is: the cut, the trims, the numbers the tray prints
//   frontend/src/store/useReelStore.ts  the cut as it is kept (zethus-reel), and what survives a reload
//
//   node tools/ops/probe_reel_sequencer.mjs
//
// The join itself is ffmpeg on the gateway (`backend/app/engine/exporter.py:concat_clips`), which needs real
// files; this probe covers everything up to the request body - the order, the trim arithmetic, the totals and the
// payload - so a broken number shows up here rather than in a rendered montage.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);
const same = (a, b) => show(a) === show(b);

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

const out = path.join(tempDir, `reelProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/reel";',
      'export { useReelStore } from "@/store/useReelStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  define: { "import.meta.env.DEV": "false", "import.meta.env.VITE_ZETHUS_MOCK": '""' },
  outfile: out,
  logLevel: "silent",
});

async function load({ storage = makeStorage(), boot = 1 } = {}) {
  globalThis.localStorage = storage;
  globalThis.window = { localStorage: storage };
  const loaded = await import(pathToFileURL(out).href + `?boot=${boot}&t=${Date.now()}`);
  return { ...loaded, storage };
}

const first = await load({ boot: 1 });
const {
  DEFAULT_REEL_FPS, MAX_REEL_CLIPS, addToReel, clampTrim, clipFrames, clipSeconds, concatPayload,
  describeReel, moveInReel, readReelClips, reelClipFromItem, reelTotals, removeFromReel, trimInReel,
} = first;

const shot = (over = {}) => ({
  id: "studio_a1",
  type: "video",
  url: "/outputs/videos/a.mp4",
  thumbnailUrl: "/outputs/videos/a.png",
  prompt: "a lighthouse on a cliff at dusk",
  seed: 7,
  aspectRatio: "16:9",
  frames: 96,
  status: "completed",
  ...over,
});

// -- 1. a shot as a reel entry ---------------------------------------------------------------------------------
console.log("\n# a shot on the reel");
const a = reelClipFromItem(shot());
check("a finished clip becomes an entry, whole and untrimmed",
  a !== null && a.frames === 96 && a.startFrame === 0 && a.endFrame === 96 && a.fps === DEFAULT_REEL_FPS, show(a));
check("...carrying its file and its words", a.url === "/outputs/videos/a.mp4" && a.prompt.startsWith("a lighthouse"));
check("a still cannot go on a reel", reelClipFromItem(shot({ type: "image" })) === null);
check("a clip with no file yet cannot either", reelClipFromItem(shot({ url: "" })) === null);
check("a clip with no frame count is at least one frame",
  reelClipFromItem(shot({ frames: undefined }))?.frames === 1);
check("two entries of the same shot get different ids",
  reelClipFromItem(shot()).id !== reelClipFromItem(shot()).id);

// -- 2. adding, removing, ordering -------------------------------------------------------------------------------
console.log("\n# the cut");
let reel = addToReel([], a);
check("the first add appends", reel.length === 1 && reel[0].id === a.id);
const b = reelClipFromItem(shot({ id: "studio_b2", url: "/outputs/videos/b.mp4", frames: 48 }));
const c = reelClipFromItem(shot({ id: "studio_c3", url: "/outputs/videos/c.mp4", frames: 72 }));
reel = addToReel(reel, b);
reel = addToReel(reel, c);
check("three clips, in the order they were added",
  reel.map((clip) => clip.itemId).join(",") === "studio_a1,studio_b2,studio_c3", show(reel.map((x) => x.itemId)));
check("the same shot added twice is a no-op",
  addToReel(reel, reelClipFromItem(shot())).length === 3);
check("a full reel takes no more", (() => {
  let full = [];
  for (let i = 0; i < MAX_REEL_CLIPS + 3; i += 1) {
    full = addToReel(full, reelClipFromItem(shot({ id: `studio_${i}`, url: `/outputs/videos/${i}.mp4` })));
  }
  return full.length === MAX_REEL_CLIPS;
})());

check("a step left moves the entry, not its neighbours",
  moveInReel(reel, b.id, -1).map((clip) => clip.itemId).join(",") === "studio_b2,studio_a1,studio_c3");
check("a step right moves it back",
  moveInReel(moveInReel(reel, b.id, -1), b.id, 1).map((clip) => clip.itemId).join(",") === "studio_a1,studio_b2,studio_c3");
check("the first entry cannot move left", moveInReel(reel, a.id, -1).map((x) => x.itemId).join(",") === reel.map((x) => x.itemId).join(","));
check("the last entry cannot move right", moveInReel(reel, c.id, 1).map((x) => x.itemId).join(",") === reel.map((x) => x.itemId).join(","));
check("a move never changes the count", moveInReel(reel, b.id, -1).length === 3);
check("remove takes exactly one entry",
  removeFromReel(reel, b.id).map((clip) => clip.itemId).join(",") === "studio_a1,studio_c3");
check("removing an id that is not there changes nothing", removeFromReel(reel, "reel_nope").length === 3);
check("the cut is never mutated in place", (() => {
  const before = show(reel);
  moveInReel(reel, b.id, -1);
  trimInReel(reel, a.id, 5, 10);
  removeFromReel(reel, a.id);
  return show(reel) === before;
})());

// -- 3. trim boundaries -------------------------------------------------------------------------------------------
console.log("\n# trim boundaries");
check("both bounds inside the clip are kept", same(clampTrim({ frames: 96 }, 10, 40), { startFrame: 10, endFrame: 40 }));
check("a negative start is clamped to 0", clampTrim({ frames: 96 }, -5, 40).startFrame === 0);
check("an end past the clip is clamped to its length", clampTrim({ frames: 96 }, 10, 500).endFrame === 96);
check("an end at or before the start keeps one frame",
  same(clampTrim({ frames: 96 }, 40, 40), { startFrame: 40, endFrame: 41 })
  && same(clampTrim({ frames: 96 }, 40, 12), { startFrame: 40, endFrame: 41 }));
check("a start at the last frame still leaves one frame",
  same(clampTrim({ frames: 96 }, 95, 96), { startFrame: 95, endFrame: 96 }));
check("a start past the clip is pulled back", clampTrim({ frames: 96 }, 400, 500).startFrame === 95);
check("fractional frames are rounded, not carried", same(clampTrim({ frames: 96 }, 10.6, 40.2), { startFrame: 11, endFrame: 40 }));
check("no bounds means the whole clip", same(clampTrim({ frames: 96 }), { startFrame: 0, endFrame: 96 }));
check("one bound means the other stays as it was", same(clampTrim({ frames: 96 }, 12), { startFrame: 12, endFrame: 96 }));
check("a clip with no length is still one frame", same(clampTrim({ frames: 0 }), { startFrame: 0, endFrame: 1 }));

const trimmed = trimInReel(reel, a.id, 24, 72);
check("a trim lands on that entry only",
  trimmed[0].startFrame === 24 && trimmed[0].endFrame === 72
  && trimmed[1].startFrame === 0 && trimmed[1].endFrame === 48);
check("a trim past the clip is clamped on the way in", (() => {
  const out = trimInReel(reel, a.id, -10, 900);
  return out[0].startFrame === 0 && out[0].endFrame === 96;
})());

// -- 4. the numbers the tray prints -------------------------------------------------------------------------------
console.log("\n# the readout");
const three = [
  { ...a, startFrame: 0, endFrame: 75 },
  { ...b, startFrame: 0, endFrame: 75 },
  { ...c, startFrame: 0, endFrame: 75 },
];
const totals = reelTotals(three);
check("225 frames at 24 fps is 9.375 s", totals.frames === 225 && Math.abs(totals.seconds - 9.375) < 1e-9, show(totals));
check("the readout reads as asked", describeReel(three) === "3 clips · 9.4s · 225 frames at 24 fps", describeReel(three));
check("one clip is singular", describeReel([three[0]]).startsWith("1 clip ·"), describeReel([three[0]]));
check("an empty reel says so", describeReel([]).startsWith("No clips yet"), describeReel([]));
check("a trimmed clip counts only its frames", clipFrames({ ...a, startFrame: 10, endFrame: 20 }) === 10);
check("...and its seconds at its own rate", Math.abs(clipSeconds({ ...a, startFrame: 0, endFrame: 12, fps: 24 }) - 0.5) < 1e-9);
check("an entry with a broken rate still counts at the default",
  clipSeconds({ ...a, startFrame: 0, endFrame: 24, fps: 0 }) === 1);
check("the total is the sum of the trimmed lengths, not of the clips",
  reelTotals([{ ...a, startFrame: 0, endFrame: 10 }, { ...b, startFrame: 5, endFrame: 15 }]).frames === 20);

// -- 5. what the exporter receives ---------------------------------------------------------------------------------
console.log("\n# the export payload");
const payload = concatPayload(three);
check("one entry per clip, in order", payload.clips.length === 3
  && payload.clips.map((clip) => clip.url).join(",") === "/outputs/videos/a.mp4,/outputs/videos/b.mp4,/outputs/videos/c.mp4");
check("each entry carries its frames, not its seconds",
  same(payload.clips[0], { url: "/outputs/videos/a.mp4", start_frame: 0, end_frame: 75 }), show(payload.clips[0]));
check("a trimmed entry carries the trimmed range",
  same(concatPayload([{ ...a, startFrame: 12, endFrame: 40 }]).clips[0], { url: "/outputs/videos/a.mp4", start_frame: 12, end_frame: 40 }));
check("the payload names the rate to join at", payload.fps === 24, show(payload.fps));
check("the payload is JSON-serialisable as it stands", (() => {
  try {
    return JSON.parse(JSON.stringify(payload)).clips.length === 3;
  } catch {
    return false;
  }
})());

// -- 6. the store, and a reload --------------------------------------------------------------------------------------
console.log("\n# the store");
const store = first.useReelStore;
store.getState().clear();
check("a fresh studio has an empty reel", store.getState().clips.length === 0);
check("a clip added through the store lands on the reel", store.getState().addClip(shot()) === true
  && store.getState().clips.length === 1);
check("the same shot again is refused, and says so", store.getState().addClip(shot()) === false
  && store.getState().clips.length === 1);
check("a still is refused", store.getState().addClip(shot({ id: "studio_img", type: "image" })) === false);
store.getState().addClip(shot({ id: "studio_b2", url: "/outputs/videos/b.mp4", frames: 48 }));
const ids = store.getState().clips.map((clip) => clip.id);
store.getState().moveClip(ids[1], -1);
check("the store reorders", store.getState().clips.map((clip) => clip.itemId).join(",") === "studio_b2,studio_a1",
  show(store.getState().clips.map((clip) => clip.itemId)));
store.getState().setTrim(store.getState().clips[0].id, 5, 500);
check("the store clamps a trim it is given", store.getState().clips[0].startFrame === 5
  && store.getState().clips[0].endFrame === 48, show(store.getState().clips[0]));
check("the cut is written under zethus-reel",
  JSON.parse(first.storage.map.get("zethus-reel") ?? "{}")?.state?.clips?.length === 2,
  first.storage.map.get("zethus-reel"));

const second = await load({ storage: first.storage, boot: 2 });
check("a reload brings the cut back, trims and all",
  second.useReelStore.getState().clips.length === 2
  && second.useReelStore.getState().clips[0].itemId === "studio_b2"
  && second.useReelStore.getState().clips[0].startFrame === 5,
  show(second.useReelStore.getState().clips.map((clip) => [clip.itemId, clip.startFrame])));

check("a stored entry that cannot be read is dropped, not shown broken",
  readReelClips([{ id: "reel_1", url: "", frames: 10 }, { id: "reel_2", url: "/outputs/x.mp4", frames: 0 },
    { id: "reel_3", url: "/outputs/x.mp4", frames: 10, startFrame: 2, endFrame: 99 }]).length === 1);
check("...and its trim is clamped again on the way in",
  same(readReelClips([{ id: "reel_3", url: "/outputs/x.mp4", frames: 10, startFrame: 2, endFrame: 99 }])[0],
    { id: "reel_3", itemId: "", url: "/outputs/x.mp4", thumbnailUrl: "/outputs/x.mp4", prompt: "",
      frames: 10, fps: DEFAULT_REEL_FPS, startFrame: 2, endFrame: 10 }));
check("a stored reel that is not a list is an empty reel", readReelClips("nope").length === 0 && readReelClips(null).length === 0);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
