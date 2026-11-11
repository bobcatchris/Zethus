// tools/ops/probe_wb_z385_continuation_contract.mjs
// Pure Node contract & arithmetic probe for Z-385 (Continuation UI Plan & Contract)
//
// Asserts:
//   1. All 5 continuationRefusal rules:
//      - Refusal 1: Truncate without source ("continue_truncate needs a continuation source")
//      - Refusal 2: Upload source with missing/empty payload ("upload the video to continue")
//      - Refusal 3: Path source with missing/empty path ("pick the video to continue")
//      - Refusal 4: Unwired family prefix ("this family has no continuation leg yet...")
//      - Refusal 5: H3 family with start image ("the H3 engine drops the continuation when a first frame is set...")
//   2. The 4 wired family prefixes:
//      - "h3_", "ltx", "sulphur", "wan22"
//      - Negative checks on non-wired families (qwen, flux, null, undefined)
//   3. Clean wire payload serialization (continuationFields):
//      - Source "none" produces empty object {}
//      - Source "upload" carries continue_video_b64 only (trimmed)
//      - Source "path" carries continue_video_path only (trimmed)
//      - Source "last" carries continue_last_video: true only
//      - Truncate rides as Math.trunc integer; omitted when 0 or source is none
//   4. Store state machine (useContinuationStore):
//      - Default state, setUpload, setVideoPath, setTruncate, reset
//
// Exit code 0 = all checks passed.

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";
import assert from "node:assert/strict";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `probe_z385.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* ignore */
  }
});

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/continuation";',
      'export { useContinuationStore } from "@/store/useContinuationStore";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  outfile: out,
  logLevel: "silent",
});

const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let checksPassed = 0;
function check(name, fn) {
  try {
    fn();
    console.log(`PASS  ${name}`);
    checksPassed++;
  } catch (err) {
    console.error(`FAIL  ${name}: ${err.message}`);
    process.exitCode = 1;
  }
}

console.log("# Z-385 Continuation Contract Probe\n");

// ---------------------------------------------------------------------------
// 1. All 5 continuationRefusal rules
// ---------------------------------------------------------------------------
console.log("## Section 1: All 5 continuationRefusal Rules");

check("Refusal 1: truncate without source yields 'continue_truncate needs a continuation source'", () => {
  const rPos = lib.continuationRefusal({ source: "none", truncate: 15 }, "h3_fl2va", false);
  assert.equal(rPos, "continue_truncate needs a continuation source");

  const rNeg = lib.continuationRefusal({ source: "none", truncate: -10 }, "ltx25_distilled", false);
  assert.equal(rNeg, "continue_truncate needs a continuation source");

  const rZero = lib.continuationRefusal({ source: "none", truncate: 0 }, "h3_fl2va", false);
  assert.equal(rZero, null);
});

check("Refusal 2: upload source with missing/empty data yields 'upload the video to continue'", () => {
  assert.equal(lib.continuationRefusal({ source: "upload" }, "h3_fl2va", false), "upload the video to continue");
  assert.equal(lib.continuationRefusal({ source: "upload", uploadData: null }, "h3_fl2va", false), "upload the video to continue");
  assert.equal(lib.continuationRefusal({ source: "upload", uploadData: "" }, "h3_fl2va", false), "upload the video to continue");
  assert.equal(lib.continuationRefusal({ source: "upload", uploadData: "   " }, "h3_fl2va", false), "upload the video to continue");

  // Valid upload data passes
  assert.equal(lib.continuationRefusal({ source: "upload", uploadData: "data:video/mp4;base64,AAAA" }, "ltx25_distilled", false), null);
});

check("Refusal 3: path source with missing/empty videoPath yields 'pick the video to continue'", () => {
  assert.equal(lib.continuationRefusal({ source: "path" }, "ltx25_distilled", false), "pick the video to continue");
  assert.equal(lib.continuationRefusal({ source: "path", videoPath: null }, "ltx25_distilled", false), "pick the video to continue");
  assert.equal(lib.continuationRefusal({ source: "path", videoPath: "" }, "ltx25_distilled", false), "pick the video to continue");
  assert.equal(lib.continuationRefusal({ source: "path", videoPath: "   " }, "ltx25_distilled", false), "pick the video to continue");

  // Valid path passes
  assert.equal(lib.continuationRefusal({ source: "path", videoPath: "/outputs/videos/render_01.mp4" }, "ltx25_distilled", false), null);
});

check("Refusal 4: unwired family yields exact continuationRefusal sentence mentioning H3, LTX, sulphur and wan22", () => {
  const expectedRefusal = "this family has no continuation leg yet; Continue Video runs on the H3, LTX, sulphur and wan22 families";
  assert.equal(lib.continuationRefusal({ source: "last" }, "qwen21_turbo", false), expectedRefusal);
  assert.equal(lib.continuationRefusal({ source: "last" }, "flux_dev", false), expectedRefusal);
  assert.equal(lib.continuationRefusal({ source: "last" }, null, false), expectedRefusal);
  assert.equal(lib.continuationRefusal({ source: "last" }, undefined, false), expectedRefusal);
});

check("Refusal 5: H3 family with start image yields engine drop refusal", () => {
  const expectedH3Drop = "the H3 engine drops the continuation when a first frame is set: clear the first frame to continue a video";
  assert.equal(lib.continuationRefusal({ source: "last" }, "h3_fl2va", true), expectedH3Drop);
  assert.equal(lib.continuationRefusal({ source: "last" }, "h3_eros", true), expectedH3Drop);
  assert.equal(lib.continuationRefusal({ source: "last" }, "h3_fasth3_omni", true), expectedH3Drop);

  // H3 WITHOUT start image is allowed
  assert.equal(lib.continuationRefusal({ source: "last" }, "h3_fl2va", false), null);

  // Non-H3 family WITH start image is allowed (LTX allows conditioning frame beside continuation)
  assert.equal(lib.continuationRefusal({ source: "last" }, "ltx25_distilled", true), null);
  assert.equal(lib.continuationRefusal({ source: "last" }, "wan22_t2v", true), null);
});

// ---------------------------------------------------------------------------
// 2. The 4 wired family prefixes
// ---------------------------------------------------------------------------
console.log("\n## Section 2: Wired Family Prefixes");

check("4 wired prefixes ['h3_', 'ltx', 'sulphur', 'wan22'] correctly recognized by continueWired", () => {
  assert.deepEqual([...lib.CONTINUE_WIRED_PREFIXES], ["h3_", "ltx", "sulphur", "wan22"]);

  // All 4 families positive test
  assert.ok(lib.continueWired("h3_fl2va"));
  assert.ok(lib.continueWired("h3_eros"));
  assert.ok(lib.continueWired("h3_fasth3_omni"));
  assert.ok(lib.continueWired("ltx25_distilled"));
  assert.ok(lib.continueWired("ltx25_uncensored"));
  assert.ok(lib.continueWired("sulphur"));
  assert.ok(lib.continueWired("sulphur_firstlast"));
  assert.ok(lib.continueWired("wan22"));
  assert.ok(lib.continueWired("wan22_t2v"));

  // Negative test
  assert.ok(!lib.continueWired("qwen21_turbo"));
  assert.ok(!lib.continueWired("flux_dev"));
  assert.ok(!lib.continueWired("sdxl"));
  assert.ok(!lib.continueWired(""));
  assert.ok(!lib.continueWired(null));
  assert.ok(!lib.continueWired(undefined));
});

// ---------------------------------------------------------------------------
// 3. Clean wire payload serialization (continuationFields)
// ---------------------------------------------------------------------------
console.log("\n## Section 3: Clean Wire Payload Serialization");

check("clean wire payload: source 'none' yields empty object even if truncate or paths are passed", () => {
  assert.deepEqual(lib.continuationFields({ source: "none" }), {});
  assert.deepEqual(lib.continuationFields({ source: "none", truncate: 25 }), {});
  assert.deepEqual(lib.continuationFields({ source: "none", videoPath: "/outputs/a.mp4" }), {});
});

check("clean wire payload: source 'upload' serializes continue_video_b64 only", () => {
  const fields = lib.continuationFields({
    source: "upload",
    uploadData: "  data:video/mp4;base64,AAAA  ",
    videoPath: "/outputs/ignore.mp4",
  });
  assert.deepEqual(fields, { continue_video_b64: "data:video/mp4;base64,AAAA" });
  assert.equal("continue_video_path" in fields, false);
  assert.equal("continue_last_video" in fields, false);
});

check("clean wire payload: source 'path' serializes continue_video_path only", () => {
  const fields = lib.continuationFields({
    source: "path",
    videoPath: " /outputs/videos/scene1.mp4 ",
    uploadData: "data:video/mp4;base64,AAAA",
  });
  assert.deepEqual(fields, { continue_video_path: "/outputs/videos/scene1.mp4" });
  assert.equal("continue_video_b64" in fields, false);
  assert.equal("continue_last_video" in fields, false);
});

check("clean wire payload: source 'last' serializes continue_last_video: true only", () => {
  const fields = lib.continuationFields({ source: "last" });
  assert.deepEqual(fields, { continue_last_video: true });
});

check("clean wire payload: truncate rides with active source as integer; omitted when 0", () => {
  const withTrunc = lib.continuationFields({ source: "last", truncate: -16.8 });
  assert.deepEqual(withTrunc, { continue_last_video: true, continue_truncate: -16 });

  const withZeroTrunc = lib.continuationFields({ source: "last", truncate: 0 });
  assert.deepEqual(withZeroTrunc, { continue_last_video: true });
  assert.equal("continue_truncate" in withZeroTrunc, false);
});

// ---------------------------------------------------------------------------
// 4. Store State Machine (useContinuationStore)
// ---------------------------------------------------------------------------
console.log("\n## Section 4: Store State Machine");

check("store state transitions: default state, setUpload, setVideoPath, setTruncate, reset", () => {
  const store = lib.useContinuationStore;
  store.getState().reset();

  // Initial
  assert.deepEqual(store.getState().source, "none");
  assert.equal(store.getState().truncate, 0);
  assert.equal(store.getState().uploadData, null);
  assert.equal(store.getState().uploadName, null);
  assert.equal(store.getState().videoPath, null);

  // setUpload
  store.getState().setUpload("data:video/mp4;base64,TEST", "my_clip.mp4");
  assert.equal(store.getState().source, "upload");
  assert.equal(store.getState().uploadData, "data:video/mp4;base64,TEST");
  assert.equal(store.getState().uploadName, "my_clip.mp4");

  // setVideoPath
  store.getState().setVideoPath("/outputs/videos/target.mp4");
  assert.equal(store.getState().source, "path");
  assert.equal(store.getState().videoPath, "/outputs/videos/target.mp4");

  // setTruncate with float
  store.getState().setTruncate(24.7);
  assert.equal(store.getState().truncate, 24);

  // setTruncate with negative float
  store.getState().setTruncate(-12.9);
  assert.equal(store.getState().truncate, -12);

  // setTruncate with NaN
  store.getState().setTruncate(Number.NaN);
  assert.equal(store.getState().truncate, 0);

  // reset
  store.getState().reset();
  assert.equal(store.getState().source, "none");
  assert.equal(store.getState().uploadData, null);
  assert.equal(store.getState().uploadName, null);
  assert.equal(store.getState().videoPath, null);
  assert.equal(store.getState().truncate, 0);
});

console.log(`\nAll ${checksPassed} Z-385 continuation contract checks PASSED.`);
