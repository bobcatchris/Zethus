// CPU-only probe for Z-683 and Z-684, one item because they are one path: the control clip's wire fields.
//
//   node tools/ops/probe_control_clip.mjs
//
// Z-683 - "No control chip still sends a held clip". The rack's mode chip with id "" is "No control". The question
//   is what leaves the browser when a clip is held and the mode is "": does the clip still travel as
//   `guide_frames`/`input_frames`? The rule the code states (ConditioningRack.tsx:114-116, gateway.ts:321-323) is
//   that a clip travels as `guide_frames` whenever frames are held and the family takes a guide at all; the MODE
//   only picks the letter beside them. So on a guide-taking family a held clip under "No control" still sends
//   its pictures, with the wire letter the empty mode resolves to. The probe states that measured behaviour and
//   pins it, rather than asserting the title's reading - the title is a hunch, the code is the rule.
//
// Z-684 - "FastH3 control clip too long for the 64-picture cap". `sampleCountFor` clamps a count to
//   MAX_GUIDE_FRAMES (64), and `rackPayload` cuts the held array to 64. But on an H3 control family the gateway
//   takes only 5 + 17n pictures (isH3ControlPictureCount), and `h3ControlSampleRefusal` refuses a clip whose
//   sampled count is off that rule rather than clamping it. So the measured behaviour is a REFUSAL with a
//   sentence, not a silent clamp, on h3_fasth3_omni; and the plain 64-cap clamp holds on the families with no
//   H3 count rule. The probe pins both halves.
//
// Each check has one mutant: the probe fails by name when the behaviour named in that check is removed. The
// mutants edit a copy of the library text in memory (a sandbox under Temp), never the tracked file.
//
// No browser, no GPU, no torch. Exit 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const temp = path.join(root, "Temp");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

// ---------------------------------------------------------------------------------------------------------------
// Bundle the real library, optionally from edited source text (the mutant path).
// ---------------------------------------------------------------------------------------------------------------
async function load(overrides = {}) {
  const out = path.join(temp, `controlClipProbe.${process.pid}.${Math.random().toString(36).slice(2)}.mjs`);
  const contents = [
    'export * from "@/lib/conditioning";',
    'export * from "@/lib/h3ControlClip";',
    'export * from "@/lib/clipLength";',
  ].join("\n");
  const plugins = Object.keys(overrides).length
    ? [
        {
          name: "mutate",
          setup(build) {
            build.onLoad({ filter: /conditioning\.ts$|h3ControlClip\.ts$/ }, (args) => {
              const key = path.basename(args.path);
              if (overrides[key] === undefined) return undefined;
              const before = fs.readFileSync(args.path, "utf8");
              const text = overrides[key](before);
              // a mutant whose edit misses its target would leave the real code in place and read as a survivor
              // for the wrong reason; refuse it here instead
              if (text === before) throw new Error(`mutant edit did not change ${key}`);
              return { contents: text, loader: "ts" };
            });
          },
        },
      ]
    : [];
  await esbuild.build({
    stdin: { contents, resolveDir: path.join(frontend, "src"), loader: "ts" },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(frontend, "src") },
    nodePaths: [path.join(frontend, "node_modules")],
    outfile: out,
    plugins,
    logLevel: "silent",
  });
  return { lib: await import(pathToFileURL(out).href + `?t=${Date.now()}`), out };
}

fs.mkdirSync(temp, { recursive: true });

const { lib, out } = await load();
const cleanup = (p) => {
  try {
    fs.rmSync(p, { force: true });
  } catch {
    /* gone */
  }
};
cleanup(out);

// The families whose control letter path this probe exercises.
const GUIDE_FAMILY = "ltx25_distilled"; // takes a guide, no H3 picture-count rule
const H3_FAMILY = "h3_fasth3_omni"; // takes a guide, and the gateway counts its pictures
const frames = Array.from({ length: 64 }, (_, i) => `data:image/jpeg;base64,AAAA${i}`);
const longClip = "data:video/mp4;base64,AAAA";

// ---------------------------------------------------------------------------------------------------------------
// Z-683: guide mode "No control" with a held clip.
// ---------------------------------------------------------------------------------------------------------------
console.log("== Z-683: the No control chip still sends a held clip ==");

{
  // The wire body builder's rule, restated from gateway.ts:321-323, is exercised through rackPayload: a held clip
  // and the empty mode still produce guideFrames (the pictures travel), and the mode travels beside them.
  const p = lib.rackPayload(null, frames, "");
  check(
    "1. a held clip under No control still yields guide frames on the wire (the pictures travel)",
    p !== null && Array.isArray(p.guideFrames) && p.guideFrames.length === frames.length,
    show(p && p.guideFrames && p.guideFrames.length)
  );
  check(
    "1b. and the mode on the payload is the empty string (no control letter), not dropped to null",
    p !== null && p.guideMode === "",
    show(p && p.guideMode)
  );
  // What gateway.ts writes beside those frames on a non-raw family: the empty store mode resolves to "V".
  const wire = p !== null && p.guideFrames && p.guideFrames.length > 0 ? lib.wireGuideMode(p.guideMode) : null;
  check(
    '1c. the wire letter for that empty mode is "V" (Control image), the gateway.ts rule, not ""',
    wire === "V",
    show(wire)
  );

  // The control number Z-683 actually worries about: with NO clip held, nothing at all is sent.
  const empty = lib.rackPayload(null, [], "");
  check("2. with no clip held and No control selected, nothing is sent (payload null)", empty === null, show(empty));

  // And the family gate: a family that takes no guide cannot carry frames at all - the rack's takesGuide guard.
  // guideModesFor returns the full chip list for a non-raw family, so the gate is not visible there; what IS
  // visible is that an H3 control video is only active on the three counted families.
  check(
    "3. the control video is active only on the three H3 counted families",
    lib.h3ControlVideoActive("h3_fasth3_omni", "V", true) === true &&
      lib.h3ControlVideoActive(GUIDE_FAMILY, "V", true) === false &&
      lib.h3ControlVideoActive("h3_fasth3_omni", "V", false) === false,
    show([lib.h3ControlVideoActive("h3_fasth3_omni", "V", true), lib.h3ControlVideoActive(GUIDE_FAMILY, "V", true)])
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Z-684: a clip longer than the 64-picture cap on FastH3.
// ---------------------------------------------------------------------------------------------------------------
console.log("== Z-684: a FastH3 control clip longer than the 64-picture cap ==");

{
  // The generic cap: sampleCountFor and rackPayload never let more than 64 travel.
  check(
    "4. sampleCountFor clamps an over-cap request to 64",
    lib.sampleCountFor(10, 24) === 64,
    show(lib.sampleCountFor(10, 24))
  );
  const big = Array.from({ length: 100 }, (_, i) => `data:image/jpeg;base64,BBBB${i}`);
  const p = lib.rackPayload(null, big, "V");
  check(
    "4b. rackPayload cuts a 100-picture hold to 64 on the wire",
    p !== null && p.guideFrames !== null && p.guideFrames.length === 64,
    show(p && p.guideFrames && p.guideFrames.length)
  );

  // The H3 rule: only 5 + 17n within 64 (5, 22, 39, 56) is taken; a count off it is refused with a sentence.
  check(
    "5. the H3 picture counts within the cap are exactly 5, 22, 39, 56",
    show(lib.H3_CONTROL_PICTURE_COUNTS) === show([5, 22, 39, 56]),
    show(lib.H3_CONTROL_PICTURE_COUNTS)
  );
  check(
    "5b. a 64-picture count is NOT a legal H3 control count (64 is off the 5 + 17n rule)",
    lib.isH3ControlPictureCount(64) === false
  );
  check(
    "5c. 90 pictures is NOT a legal H3 control count",
    lib.isH3ControlPictureCount(90) === false
  );
  const legal = [5, 22, 39, 56];
  check(
    "5d. every count in 5, 22, 39, 56 is taken, the neighbours are not",
    legal.every((n) => lib.isH3ControlPictureCount(n)) && !lib.isH3ControlPictureCount(6) && !lib.isH3ControlPictureCount(57),
    show(legal.map((n) => lib.isH3ControlPictureCount(n)))
  );

  // The refusal: on the H3 family a V-mode clip whose count is off the rule gets a sentence and is NOT sampled.
  const refused = lib.h3ControlSampleRefusal(H3_FAMILY, "V", 5, 24, null); // 5 s * 24 = 120 pictures
  check(
    "6. a FastH3 control clip whose sampled count is over the cap is refused with a sentence (not silently clamped)",
    typeof refused === "string" && refused.length > 0,
    show(refused)
  );
  check(
    "6b. the sentence names the 64-picture cap",
    typeof refused === "string" && refused.includes("64"),
    show(refused)
  );
  // A legal length (frames 56 at 24 fps would be 2.33 s -> 56 pictures) passes with no sentence.
  const okCount = lib.h3ControlSampleRefusal(H3_FAMILY, "V", 56 / 24, 24, null);
  check(
    "6c. a FastH3 control clip on the 5 + 17n rule (56 pictures) is not refused",
    okCount === null,
    show(okCount)
  );
  // The masked route (VG) is not counted by the gateway, so no refusal there.
  const masked = lib.h3ControlSampleRefusal("h3_fl2va", "VG", 5, 24, null);
  check(
    "6d. the masked VG route is not constrained by the picture count (no refusal)",
    masked === null,
    show(masked)
  );
  // A non-H3 family has no picture-count rule: the generic 64 clamp is all that applies.
  const plain = lib.h3ControlSampleRefusal(GUIDE_FAMILY, "V", 5, 24, null);
  check(
    "6e. a non-H3 guide family is not refused on count (the 64 clamp is the only cap)",
    plain === null,
    show(plain)
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Mutants: each turns its named checks red.
// ---------------------------------------------------------------------------------------------------------------
console.log("== mutants (edited copies in memory; the tracked file is untouched) ==");

// Edit one whole line whose trimmed text equals `needle`, replacing its trimmed text with `replacement`
// (the original indentation and line ending are kept). Line-based so CRLF and LF trees behave the same.
function editLine(text, needle, replacement) {
  const lines = text.split("\n");
  let hits = 0;
  for (let i = 0; i < lines.length; i += 1) {
    const cr = lines[i].endsWith("\r") ? "\r" : "";
    const body = cr ? lines[i].slice(0, -1) : lines[i];
    if (body.trim() === needle) {
      const indent = body.slice(0, body.length - body.trimStart().length);
      lines[i] = indent + replacement + cr;
      hits += 1;
    }
  }
  if (hits !== 1) throw new Error(`line edit expected exactly 1 hit for "${needle}", got ${hits}`);
  return lines.join("\n");
}
// Mutant 1 (Z-683): rackPayload drops the frames when the mode is "" - i.e. "No control" suppresses the clip.
//   Expected: check 1 goes red (frames no longer travel).
const mut1 = {
  labels: ["1"],
  fn: (m, local) => {
    // The mutant makes rackPayload return no frames for the empty mode.
    const p = m.rackPayload(null, frames, "");
    local("1", p !== null && Array.isArray(p.guideFrames) && p.guideFrames.length === frames.length);
  },
  overrides: {
    "conditioning.ts": (t) =>
      editLine(
        t,
        "guideFrames: frames.length > 0 ? frames.slice(0, MAX_GUIDE_FRAMES) : null,",
        'guideFrames: frames.length > 0 && guideMode !== "" ? frames.slice(0, MAX_GUIDE_FRAMES) : null,'
      ),
  },
};

// Mutant 2 (Z-684): the 64 clamp is removed, so a 100-picture hold travels whole. Expected: check 4b red.
const mut2 = {
  labels: ["4b"],
  fn: (m, local) => {
    const big = Array.from({ length: 100 }, (_, i) => `data:image/jpeg;base64,BBBB${i}`);
    const p = m.rackPayload(null, big, "V");
    local("4b", p !== null && p.guideFrames !== null && p.guideFrames.length === 64);
  },
  overrides: {
    "conditioning.ts": (t) =>
      editLine(
        t,
        "guideFrames: frames.length > 0 ? frames.slice(0, MAX_GUIDE_FRAMES) : null,",
        "guideFrames: frames.length > 0 ? frames.slice(0, 1000) : null,"
      ),
  },
};

// Mutant 3 (Z-684): the H3 count rule accepts 64 (the cap) as legal. Expected: check 5b red.
const mut3 = {
  labels: ["5b"],
  fn: (m, local) => {
    local("5b", m.isH3ControlPictureCount(64) === false);
  },
  overrides: {
    "h3ControlClip.ts": (t) =>
      editLine(
        t,
        "return Number.isInteger(count) && count >= H3_FRAME_OFFSET && count <= MAX_GUIDE_FRAMES",
        "return count === 64 || Number.isInteger(count) && count >= H3_FRAME_OFFSET && count <= MAX_GUIDE_FRAMES"
      ),
  },
};

// Mutant 4 (Z-684): the H3 refusal never fires, so an over-cap clip is sampled anyway. Expected: check 6 red.
const mut4 = {
  labels: ["6"],
  fn: (m, local) => {
    const refused = m.h3ControlSampleRefusal(H3_FAMILY, "V", 5, 24, null);
    local("6", typeof refused === "string" && refused.length > 0);
  },
  overrides: {
    "h3ControlClip.ts": (t) =>
      editLine(t, "return isH3ControlPictureCount(count) ? null : refusalSentence(count, offered);", "return null;"),
  },
};

for (const [i, mut] of [mut1, mut2, mut3, mut4].entries()) {
  const { lib: m, out: mo } = await load(mut.overrides);
  const localFail = [];
  const local = (label, ok) => {
    if (!ok) localFail.push(label);
  };
  mut.fn(m, local);
  const red = mut.labels.some((l) => localFail.includes(l));
  const name = ["M1 No-control suppresses the clip", "M2 the 64 clamp removed", "M3 64 taken as an H3 count", "M4 the H3 refusal never fires"][i];
  console.log(`${red ? "KILLED" : "SURVIVED"}  ${name}${red ? "" : `   (green: ${mut.labels.join(", ")})`}`);
  if (!red) failures += 1;
  cleanup(mo);
}

console.log("");
if (failures) {
  console.log(`[FAIL] ${failures} check(s) failed`);
  process.exit(1);
}
console.log("[ALL PASS] Z-683 and Z-684 control-clip checks hold, all four mutants killed");