// CPU-only probe for the Studio half of Z-646 (M458): the continue fields the rack may send, and the refusals the
// gateway would give, decided first so the Studio never sends a continuation the gateway refuses.
//
//   node tools/ops/probe_continuation_studio.mjs
//
//   frontend/src/lib/continuation.ts   the refusals, the fields, the wired set
//   frontend/src/lib/gateway.ts        the body carries the fields only when set
//
// The gateway's own rules are `check_continuation` on swarm/bridge/z646-continue-video (not yet landed); this probe
// pins the Studio's mirror of them. Exit code 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const readSrc = (p) => fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");

const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const out = path.join(root, "Temp", `continuationProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});
await esbuild.build({
  stdin: { contents: 'export * from "@/lib/continuation";', resolveDir: path.join(frontend, "src"), loader: "ts" },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  outfile: out,
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

console.log("\n# the wired set (mirrors the gateway's CONTINUE_WIRED_FAMILIES)");
check("H3 and LTX families are wired", lib.continueWired("h3_fasth3_omni") && lib.continueWired("h3_fl2va") && lib.continueWired("ltx25_distilled") && lib.continueWired("ltx25_uncensored"));
// ZCode-2's second read (12:22): the gateway's fold widened the set to sulphur and wan22 (backend/app/main.py:1738).
// The Studio's prefixes must equal that tuple, read from the gateway itself, not from a memory of an old ruling.
const gatewayWired = (() => {
  const m = readSrc(path.join(root, "backend", "app", "main.py")).match(/^CONTINUE_WIRED_FAMILIES = \(([^)]*)\)/m);
  return m ? [...m[1].matchAll(/"([^"]+)"/g)].map((x) => x[1]) : null;
})();
check("the Studio's wired prefixes equal the gateway's CONTINUE_WIRED_FAMILIES (main.py), in order",
  gatewayWired !== null && show(lib.CONTINUE_WIRED_PREFIXES) === show(gatewayWired), `studio ${show(lib.CONTINUE_WIRED_PREFIXES)} gateway ${show(gatewayWired)}`);
check("sulphur and wan22 are wired (the fold's widening, landed)", lib.continueWired("sulphur") && lib.continueWired("wan22") && lib.continueWired("sulphur_firstlast"));
check("an image family and no family are not wired", !lib.continueWired("qwen21_turbo") && !lib.continueWired(null) && !lib.continueWired(undefined));

console.log("\n# refusals (the gateway's own rules)");
check("no source and no truncate: nothing to refuse", lib.continuationRefusal({ source: "none" }, "h3_fl2va", false) === null);
check("a truncate with no source is refused, in the gateway's words",
  lib.continuationRefusal({ source: "none", truncate: -5 }, "h3_fl2va", false) === "continue_truncate needs a continuation source");
check("a path with no path is refused", lib.continuationRefusal({ source: "path", videoPath: "  " }, "h3_fl2va", false) === "pick the video to continue");
check("a non-wired family is refused with the wired families named",
  /H3, LTX, sulphur and wan22/.test(lib.continuationRefusal({ source: "last" }, "qwen21_turbo", false) ?? ""));
check("H3 with a start image is refused (its engine drops the continuation)",
  /drops the continuation/.test(lib.continuationRefusal({ source: "last" }, "h3_fasth3_omni", true) ?? ""));
check("H3 without a start image is allowed", lib.continuationRefusal({ source: "last" }, "h3_fasth3_omni", false) === null);
check("LTX with a start image is allowed (the LTX leg reads the picture as a first frame)",
  lib.continuationRefusal({ source: "last" }, "ltx25_distilled", true) === null);
check("a chosen path on a wired family is allowed", lib.continuationRefusal({ source: "path", videoPath: "/outputs/videos/a.mp4" }, "ltx25_uncensored", false) === null);

console.log("\n# fields (only what differs from the gateway's default travels)");
check("no continuation sends no field", Object.keys(lib.continuationFields({ source: "none" })).length === 0, show(lib.continuationFields({ source: "none" })));
check("Continue Last sends continue_last_video only", show(lib.continuationFields({ source: "last" })) === show({ continue_last_video: true }));
check("a chosen path sends continue_video_path, trimmed",
  show(lib.continuationFields({ source: "path", videoPath: " /outputs/videos/a.mp4 " })) === show({ continue_video_path: "/outputs/videos/a.mp4" }));
check("a truncate rides with the source, as a whole number",
  show(lib.continuationFields({ source: "last", truncate: -12.7 })) === show({ continue_last_video: true, continue_truncate: -12 }));
check("a zero truncate sends no truncate key", !("continue_truncate" in lib.continuationFields({ source: "last", truncate: 0 })));
check("a truncate without a source sends nothing (the refusal stops it first)",
  Object.keys(lib.continuationFields({ source: "none", truncate: 4 })).length === 0);

console.log("\n# the wire (gateway.ts)");
const gw = readSrc(path.join(frontend, "src", "lib", "gateway.ts"));
check("the gateway copies the continuation keys onto the generate body only when set",
  /if \(call\.continuation\) Object\.assign\(body, call\.continuation\);/.test(gw));
check("the continuation type is the lib's own (no second copy of the field names)",
  /import type \{ ContinuationFields \} from "@\/lib\/continuation";/.test(gw));

console.log(`\n${failures === 0 ? "probe_continuation_studio: all passed" : `probe_continuation_studio: ${failures} FAILED`}`);
process.exit(failures === 0 ? 0 : 1);
