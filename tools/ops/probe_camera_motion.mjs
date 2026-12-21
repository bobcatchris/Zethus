// CPU-only probe for the Director's camera palette (BOARD Z-028):
//   frontend/src/types/canvas.ts         the eleven moves and the labels the chips and the shot badge read
//   frontend/src/store/useComposerStore.ts  the chosen move, persisted with the composer's other choices
//   frontend/src/lib/gateway.ts          that the move reaches POST /api/v1/generate as `camera_motion`
//
//   node tools/ops/probe_camera_motion.mjs
//
// The move is conditioning, not a parameter: the studio sends the id, and the engine turns it into prompt
// tokens for the video families (backend/app/engine/engine_bridge.py `camera_motion_prompt`). So what is checked
// here is that the id is the right one, that it survives a reload, and that it travels without touching the
// prompt the user typed.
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

function makeStorage(seed = {}) {
  const map = new Map(Object.entries(seed));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => void map.set(key, String(value)),
    removeItem: (key) => void map.delete(key),
  };
}

// one bundle file per process, so probes running side by side (the mutation runner) never share one
const out = path.join(tempDir, `cameraProbe.${process.pid}.bundle.mjs`);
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
      'export * from "@/types/canvas";',
      'export * from "@/lib/routeLimits";',
      'export { useComposerStore } from "@/store/useComposerStore";',
      'export { useModelStore } from "@/store/useModelStore";',
      'export { useSettingsStore } from "@/store/useSettingsStore";',
      'export { dispatchGenerate } from "@/lib/gateway";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(root, "frontend", "node_modules")],
  // import.meta.env exists under vite; under node the bundle needs the keys the modules read
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});

/** A fresh copy of the modules over the given browser globals (a storage, and a fetch that records bodies). */
async function load({ storage = makeStorage(), boot = 1 } = {}) {
  globalThis.localStorage = storage;
  globalThis.window = { localStorage: storage };
  const sent = [];
  globalThis.fetch = async (url, init = {}) => {
    sent.push({ url: String(url), body: init.body ? JSON.parse(String(init.body)) : null });
    return { ok: true, status: 200, json: async () => ({ job_id: "zethus_job_probe", status: "queued" }) };
  };
  const loaded = await import(pathToFileURL(out).href + `?boot=${boot}&t=${Date.now()}`);
  return { ...loaded, sent, storage };
}

const first = await load({ boot: 1 });
const { CAMERA_MOTIONS, CAMERA_MOTION_LABELS, useComposerStore, dispatchGenerate } = first;

// -- 1. the palette -----------------------------------------------------------------------------------------------
console.log("\n# the Director's palette");
check("eleven moves, in the Director's order",
  show(CAMERA_MOTIONS) === show(["static", "pan_left", "pan_right", "tilt_up", "tilt_down", "zoom_in", "zoom_out", "roll_cw", "roll_ccw", "orbit_left", "orbit_right"]),
  show(CAMERA_MOTIONS));
check("every move has a label", CAMERA_MOTIONS.every((id) => typeof CAMERA_MOTION_LABELS[id] === "string" && CAMERA_MOTION_LABELS[id].length > 0));
check("the labels are the crisp ones the chips show",
  show(CAMERA_MOTIONS.map((id) => CAMERA_MOTION_LABELS[id])) ===
    show(["Static", "Pan Left", "Pan Right", "Tilt Up", "Tilt Down", "Push In", "Pull Out", "Roll CW", "Roll CCW", "Orbit Left", "Orbit Right"]),
  show(CAMERA_MOTIONS.map((id) => CAMERA_MOTION_LABELS[id])));
check("no two labels read the same", new Set(Object.values(CAMERA_MOTION_LABELS)).size === CAMERA_MOTIONS.length);

// -- 2. the store ------------------------------------------------------------------------------------------------
console.log("\n# the composer store");
const store = useComposerStore;
check("a fresh studio holds still", store.getState().cameraMotion === "static", store.getState().cameraMotion);
store.getState().setCameraMotion("orbit_left");
check("a press sets the move", store.getState().cameraMotion === "orbit_left", store.getState().cameraMotion);
check("the move is written with the composer's other choices",
  JSON.parse(first.storage.map.get("zethus-composer") ?? "{}")?.state?.cameraMotion === "orbit_left",
  first.storage.map.get("zethus-composer"));
check("a move this build does not ship falls back to a still that holds", (() => {
  store.getState().setCameraMotion("dolly_zoom");
  return store.getState().cameraMotion === "static";
})(), store.getState().cameraMotion);
check("...and the typed prompt is not touched by any of it", (() => {
  store.getState().setPrompt("a lighthouse on a cliff at dusk");
  store.getState().setCameraMotion("tilt_up");
  return store.getState().prompt === "a lighthouse on a cliff at dusk";
})(), store.getState().prompt);

// -- 3. it survives a reload ---------------------------------------------------------------------------------------
console.log("\n# it survives a reload");
store.getState().setCameraMotion("roll_cw");
const second = await load({ storage: first.storage, boot: 2 });
check("a new page opens on the move that was chosen", second.useComposerStore.getState().cameraMotion === "roll_cw",
  second.useComposerStore.getState().cameraMotion);
const stale = makeStorage({
  "zethus-composer": JSON.stringify({ state: { cameraMotion: "dolly_zoom" }, version: 2 }),
});
const third = await load({ storage: stale, boot: 3 });
check("a stored move this build dropped reopens as static, not as a broken chip",
  third.useComposerStore.getState().cameraMotion === "static", third.useComposerStore.getState().cameraMotion);

// -- 4. the wire ---------------------------------------------------------------------------------------------------
console.log("\n# the wire");
const session = await load({ boot: 4 });
session.useModelStore.setState({ selectedModelId: "qwen-image-2.1-turbo-int8-convrot" });
session.useSettingsStore.setState({ negativePrompt: "blurry, low quality" });

const send = async (call) => {
  session.sent.length = 0;
  await session.dispatchGenerate({ prompt: "a lighthouse on a cliff at dusk", seed: 7, ...call });
  return session.sent[0]?.body ?? {};
};

let body = await send({ cameraMotion: "pan_left" });
check("a move travels as camera_motion", body.camera_motion === "pan_left", show(body.camera_motion));
check("...next to the prompt the user typed, unchanged", body.prompt === "a lighthouse on a cliff at dusk", show(body.prompt));
check("...and the negative prompt is untouched by the move", body.negative_prompt === "blurry, low quality", show(body.negative_prompt));
body = await send({ cameraMotion: "roll_ccw" });
check("every move serialises as its own id", body.camera_motion === "roll_ccw", show(body.camera_motion));
body = await send({ cameraMotion: "static" });
check("static is a real answer and travels too", body.camera_motion === "static", show(body.camera_motion));
body = await send({});
check("a call that says nothing about the camera leaves the field out", !("camera_motion" in body), show(body.camera_motion));
body = await send({ cameraMotion: "tilt_up", prompt: "x".repeat(1200) });
check("a long prompt is not truncated on the way out", body.prompt.length === 1200 && body.camera_motion === "tilt_up", `${body.prompt?.length}`);

// -- Z-178: the move is refused by the core, and the deck must not send one it refuses -------------------------
console.log("\n# what the core refuses (Z-178)");
const { routeRefusesCameraMove, routeIsCore, cameraMoveRefusal } = first;

const coreSrc = fs.readFileSync(path.join(root, "native", "core", "src", "ipc_engine.cpp"), "utf8");
const moveRefusals = coreSrc.split("\n").filter((line) => /the camera move '.*' is not defined by this route/.test(line));
check("the core still refuses every move but static, in both validators", moveRefusals.length === 2, `${moveRefusals.length} refusal(s)`);
check("the refusal names the move it was handed", /camera move 'tilt_up'/.test(cameraMoveRefusal("tilt_up")));

check("a native route refuses a move", routeRefusesCameraMove({ mode: "native" }) === true);
check("a hybrid route refuses a move", routeRefusesCameraMove({ mode: "hybrid" }) === true);
check("a legacy route takes a move", routeRefusesCameraMove({ mode: "legacy" }) === false);
check("a route the gateway did not publish makes no claim", routeRefusesCameraMove(null) === false && routeRefusesCameraMove(undefined) === false);
check("the same predicate answers for LoRAs and for moves", routeIsCore({ mode: "hybrid" }) === routeRefusesCameraMove({ mode: "hybrid" }));

// M1-048: a route that publishes `camera_motion` takes the move as words in the prompt (the gateway folds it in and the core is never told of it)
console.log("\n# a route that takes the move itself (M1-048)");
check("a hybrid or native route that publishes camera_motion takes a move",
  routeRefusesCameraMove({ mode: "hybrid", camera_motion: true }) === false && routeRefusesCameraMove({ mode: "native", camera_motion: true }) === false);
check("a flag that is not true takes nothing",
  routeRefusesCameraMove({ mode: "hybrid", camera_motion: false }) === true && routeRefusesCameraMove({ mode: "hybrid", camera_motion: undefined }) === true);
check("a forced native route skips the gateway's step, so it still refuses", routeRefusesCameraMove({ mode: "native", forced: true, camera_motion: true }) === true);
check("a legacy route takes a move with or without the flag", routeRefusesCameraMove({ mode: "legacy", camera_motion: true }) === false);
const typesSrc = fs.readFileSync(path.join(frontend, "src", "types", "zethus.ts"), "utf8");
check("ModelRoute carries the published flag", /camera_motion\?: boolean;/.test(typesSrc));

const deckSrc = fs.readFileSync(path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx"), "utf8");
check(
  "the run sends a still camera when the route refuses a move",
  /cameraMotion: moveInEffect/.test(deckSrc) && /const moveInEffect = cameraShown \? cameraMotion : "static"/.test(deckSrc) &&
    /const cameraShown = !imageMode && !moveRefused && firstImageUrl !== null/.test(deckSrc),
);
check(
  "an animate run follows the checkpoint it really lands on",
  /runMoveRefused \? "static" : cameraMotion/.test(deckSrc) && /const runMoveRefused = routeRefusesCameraMove\(runModel\?\.route/.test(deckSrc),
);
check(
  "the camera row is not drawn where the route refuses a move or no picture starts the clip, and its tip says what the move does (owner msg-59/60, M1-048)",
  /\{cameraShown && \(\s*<div className="deck-row pair" data-camera-row>/.test(deckSrc) &&
    /Models the native engine cannot take a move for do not show this row/.test(deckSrc) && !/disabled=\{moveRefused\}/.test(deckSrc) &&
    /added to your prompt as words/.test(deckSrc),
);
check("the tip quotes the core's own sentence", /cameraMoveRefusal\(cameraMotion === "static" \? "pan_left" : cameraMotion\)/.test(deckSrc));
check(
  "the engine tip lists the move as fixed, and quotes the core's sentence, only where the route refuses it",
  /\{moveRefused \? "camera move, " : ""\}/.test(deckSrc) &&
    /\{moveRefused \? `\$\{cameraMoveRefusal\(cameraMotion === "static" \? "pan_left" : cameraMotion\)\}\. ` : ""\}/.test(deckSrc),
);

// -- M1-060: H3 families take camera moves natively on core routes ----------------------------
console.log("\n# native H3 camera motion (M1-060)");
const { cameraWorkerNote, CAMERA_MOTION_NATIVE_FAMILIES } = first;
const H3_FAMILIES = ["h3_fl2va", "h3_fasth3_omni", "h3_fasth3_omni_w4a8", "h3_eros"];

check(
  "all H3 families are registered in CAMERA_MOTION_NATIVE_FAMILIES",
  H3_FAMILIES.every((fam) => CAMERA_MOTION_NATIVE_FAMILIES?.has(fam)),
);

for (const fam of H3_FAMILIES) {
  check(
    `${fam}: native route does not refuse camera move`,
    routeRefusesCameraMove({ mode: "native" }, fam) === false,
  );
  check(
    `${fam}: hybrid route does not refuse camera move`,
    routeRefusesCameraMove({ mode: "hybrid" }, fam) === false,
  );
  check(
    `${fam}: no worker fallback note on native route`,
    cameraWorkerNote({ mode: "native" }, fam, "pan_left") === null,
  );
  check(
    `${fam}: no worker fallback note on hybrid route`,
    cameraWorkerNote({ mode: "hybrid" }, fam, "tilt_up") === null,
  );
  check(
    `${fam}: forced native does not fail on camera move`,
    cameraWorkerNote({ mode: "native", forced: true }, fam, "zoom_in") === null,
  );
  check(
    `${fam}: forced hybrid does not fail on camera move`,
    cameraWorkerNote({ mode: "hybrid", forced: true }, fam, "roll_cw") === null,
  );
}

// -- a move the route does not take (the Python worker route is gone, handoff 2026-12-20) --------------------------------
console.log("\n# a move the route does not take: the job is refused, never sent to a Python worker");
const refusedMove = cameraWorkerNote({ mode: "native" }, "ltx25_distilled", "pan_left");
check("a non-static move on a route that takes none says the gateway refuses the job, and names no Python worker",
  refusedMove === "The gateway refuses this run, so the job is not started: the camera move 'pan_left' is not defined by this checkpoint's route (it takes \"static\" only).",
  show(refusedMove));

// negative mutant tests
console.log("\n# negative mutant tests (M1-060)");
check(
  "MUTANT: if an H3 family refused camera move, probe catches it",
  (() => {
    const mutantRefuses = (route, fam) => fam === "h3_fl2va" || routeRefusesCameraMove(route, fam);
    return mutantRefuses({ mode: "native" }, "h3_fl2va") === true;
  })(),
);

check(
  "MUTANT: if cameraWorkerNote emitted worker fallback for H3, probe catches it",
  (() => {
    const mutantNote = (route, fam, move) =>
      fam === "h3_fasth3_omni"
        ? `This run goes to the Python worker: ${move}`
        : cameraWorkerNote(route, fam, move);
    return mutantNote({ mode: "native" }, "h3_fasth3_omni", "pan_left") !== null;
  })(),
);

check(
  "MUTANT: if forced native reported core refusal for H3, probe catches it",
  (() => {
    const mutantForcedNote = (route, fam, move) =>
      fam === "h3_eros" && route?.forced
        ? `The core refuses the camera move '${move}' on this route, so the job will fail.`
        : cameraWorkerNote(route, fam, move);
    return mutantForcedNote({ mode: "native", forced: true }, "h3_eros", "orbit_left") !== null;
  })(),
);

console.log();
console.log(failures === 0 ? "node probe: all pass" : `node probe: ${failures} FAILED`);
console.log(`(${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
