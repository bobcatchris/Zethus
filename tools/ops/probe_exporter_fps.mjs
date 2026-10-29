// Probe for the reel's export frame rate (BOARD Z-033):
//   frontend/src/lib/reel.ts            the three rates (24 / 48 / 60 since Z-124), the readout at each, the body
//   frontend/src/store/useReelStore.ts  the chosen rate, kept under zethus-reel
//   backend/app/engine/exporter.py      what the gateway does with it: resample at 24, interpolate above 30 (48, 60)
//
//   node tools/ops/probe_exporter_fps.mjs
//
// The backend half runs ffmpeg on the CPU over two one-second clips it makes itself - no engine worker, no GPU -
// and reads the rate back out of the files it produced, so "60 fps" is checked against a real 60 fps MP4 rather
// than against the number the exporter reported.
//
// ZETHUS_PROBE_FRONTEND=<dir> points the frontend half at a copy of frontend/ (the mutation runner uses it);
// ZETHUS_PROBE_PYTHON points at the interpreter (defaults to the backend's own python).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const python = process.env.ZETHUS_PROBE_PYTHON ?? "C:/Users/Christian/AppData/Local/Programs/Python/Python312/python.exe";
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

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

const out = path.join(tempDir, `fpsProbe.${process.pid}.bundle.mjs`);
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
  DEFAULT_EXPORT_FPS, REEL_FPS_CHOICES, concatPayload, describeReel, interpolatesAt, normalizeExportFps, reelTotals,
} = first;

const clip = (id, frames = 48, fps = 24) => ({
  id: `reel_${id}`, itemId: `studio_${id}`, url: `/outputs/videos/${id}.mp4`, thumbnailUrl: "", prompt: id,
  frames, fps, startFrame: 0, endFrame: frames,
});
const reel = [clip("a"), clip("b")];

// -- 1. the rates the tray offers -----------------------------------------------------------------------------------
console.log("\n# the rates");
check("three choices: 24, 48, 60", show(REEL_FPS_CHOICES) === show([24, 48, 60]), show(REEL_FPS_CHOICES));
check("the default is the clips' own rate", DEFAULT_EXPORT_FPS === 24);
check("a stored rate is brought back to a choice",
  [24, 48, 60].every((fps) => normalizeExportFps(fps) === fps));
check("a reel saved while 30 was offered comes back at 24", normalizeExportFps(30) === 24);
check("anything else falls back to 24",
  [0, 25, -60, 120, "60", null, undefined, Number.NaN].every((value) => normalizeExportFps(value) === 24),
  show([0, 25, -60, 120, "60", null, undefined].map(normalizeExportFps)));
check("a stored 59.94 is the nearest choice (60), not a rejection", normalizeExportFps(59.94) === 60,
  String(normalizeExportFps(59.94)));
check("48 and 60 are the rates that have to invent frames; 24 only resamples",
  interpolatesAt(48) === true && interpolatesAt(60) === true && interpolatesAt(24) === false);
check("...and the line is the exporter's own (> 30), not the chip list", interpolatesAt(30) === false);

// -- 2. the readout ---------------------------------------------------------------------------------------------------
console.log("\n# the readout");
const at24 = reelTotals(reel, 24);
const at48 = reelTotals(reel, 48);
const at60 = reelTotals(reel, 60);
check("the duration does not change with the rate",
  at24.seconds === at48.seconds && at48.seconds === at60.seconds && at24.seconds === 4, show([at24.seconds, at60.seconds]));
check("the frame count does", at24.frames === 96 && at48.frames === 192 && at60.frames === 240,
  show([at24.frames, at48.frames, at60.frames]));
check("the readout names the rate it will be written at",
  describeReel(reel, 24) === "2 clips · 4.0s · 96 frames at 24 fps" && describeReel(reel, 60) === "2 clips · 4.0s · 240 frames at 60 fps",
  `${describeReel(reel, 24)} | ${describeReel(reel, 60)}`);
check("the default readout is unchanged", describeReel(reel) === "2 clips · 4.0s · 96 frames at 24 fps", describeReel(reel));

// -- 3. the request body -----------------------------------------------------------------------------------------------
console.log("\n# the request body");
const body24 = concatPayload(reel, 24);
const body48 = concatPayload(reel, 48);
const body60 = concatPayload(reel, 60);
check("the body carries the rate", body24.fps === 24 && body48.fps === 48 && body60.fps === 60);
check("24 asks for no interpolation", body24.interpolate === false);
check("48 and 60 ask for it", body48.interpolate === true && body60.interpolate === true);
check("a junk rate is normalised on the way out", concatPayload(reel, 25).fps === 24);
check("the clips are unchanged by the rate", show(body60.clips) === show(body24.clips), show(body60.clips[0]));
check("the body is JSON-serialisable as it stands", (() => {
  try {
    return JSON.parse(JSON.stringify(body60)).interpolate === true;
  } catch {
    return false;
  }
})());

// -- 4. the store ---------------------------------------------------------------------------------------------------------
console.log("\n# the store");
const store = first.useReelStore;
store.getState().clear();
check("a fresh reel exports at 24", store.getState().exportFps === 24);
store.getState().setExportFps(60);
check("the toggle sets the rate", store.getState().exportFps === 60);
store.getState().setExportFps(25);
check("a rate that is not a choice falls back", store.getState().exportFps === 24);
store.getState().setExportFps(60);
check("the rate is written with the cut",
  JSON.parse(first.storage.map.get("zethus-reel") ?? "{}")?.state?.exportFps === 60,
  first.storage.map.get("zethus-reel"));
const second = await load({ storage: first.storage, boot: 2 });
check("a reload reopens at the chosen rate", second.useReelStore.getState().exportFps === 60,
  String(second.useReelStore.getState().exportFps));

// -- 5. what the exporter does with it ---------------------------------------------------------------------------------------
console.log("\n# the exporter (ffmpeg, CPU)");
const script = `
import json, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, r"${path.join(root, "backend")}")
from app.engine import exporter

ff = exporter.find_ffmpeg()
tmp = Path(tempfile.mkdtemp(prefix="z033_"))
def make(name):
    out = tmp / name
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=24:duration=1", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast", str(out)], check=True)
    return out

def frames_of(path):
    probe = subprocess.run([ff, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                            "-f", "null", "-"], capture_output=True, text=True)
    import re
    found = re.findall(r"frame=\\s*(\\d+)", probe.stderr)
    return int(found[-1]) if found else None

a, b = make("a.mp4"), make("b.mp4")
results = {"filter": exporter.interpolation_filter(60), "runs": {}}
for rate in (24, 30, 60):
    info = exporter.concat_clips([{"path": a}, {"path": b}], tmp / f"out{rate}.mp4", fps=rate)
    results["runs"][rate] = {
        "mode": info["mode"], "fps": info["fps"], "frames": info["frames"],
        "interpolated": info["interpolated"],
        "probed_fps": exporter.probe_video(Path(info["path"]))["fps"],
        "file_frames": frames_of(Path(info["path"])),
        "bytes": info["bytes"],
    }
print(json.dumps(results))
`;
const run = spawnSync(python, ["-c", script], { encoding: "utf8", timeout: 300000 });
if (run.status !== 0) {
  check("the exporter ran", false, (run.stderr || "").trim().slice(-300));
} else {
  const result = JSON.parse(run.stdout.trim().split("\n").pop());
  check("the filter is the motion-compensated one",
    result.filter === "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc", result.filter);
  const r24 = result.runs["24"];
  const r30 = result.runs["30"];
  const r60 = result.runs["60"];
  check("24 fps is still a stream copy", r24.mode === "copy" && r24.probed_fps === 24, show(r24));
  check("30 fps is resampled, not copied", r30.mode === "filter" && r30.probed_fps === 30, show(r30));
  check("...and the file really runs at 30", Math.abs((r30.file_frames ?? 0) - 60) <= 2, show(r30.file_frames));
  check("60 fps is interpolated", r60.mode === "filter+interp" && r60.interpolated === true && r60.probed_fps === 60, show(r60));
  check("...and the file really has the extra frames", (r60.file_frames ?? 0) >= 112 && r60.file_frames > r24.file_frames,
    `60: ${r60.file_frames} vs 24: ${r24.file_frames}`);
  check("...twice the frames of the same cut at 30", (r60.file_frames ?? 0) > (r30.file_frames ?? 0) * 1.8,
    `${r60.file_frames} vs ${r30.file_frames}`);
  check("...and the duration is unchanged", Math.abs((r60.frames / 60) - 2) < 0.05, show(r60.frames));
}

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
