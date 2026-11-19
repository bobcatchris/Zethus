// CPU-only probe for the studio side of the engine settings and the conditioning rack (Z-050 / Z-051 / Z-052):
//   frontend/src/lib/engineSettings.ts   the profiles and attention backends the panel offers, how the card reads
//   frontend/src/lib/conditioning.ts     the rack's payload, its picture cap, the sampling count
// Run by tools/ops/probe_engine_settings.py, which checks the gateway side against the same figures.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const out = path.join(root, "Temp", `engineSettingsProbe.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});
await esbuild.build({
  stdin: {
    contents: ['export * from "@/lib/engineSettings";', 'export * from "@/lib/conditioning";'].join("\n"),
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

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// ---- engine settings (Z-050 / Z-052) -----------------------------------------------------------------
const base = lib.DEFAULT_ENGINE_SETTINGS;
check("the panel offers Profiles 4, 2 and 1, the safe one first",
  JSON.stringify(lib.profileOptions(base).map((p) => p.id)) === JSON.stringify([4, 2, 1]),
  JSON.stringify(lib.profileOptions(base).map((p) => p.id)));
check("Profile 4 is offered even when an older gateway sends a shorter list",
  lib.profileOptions({ ...base, memory_profiles: [{ id: 1, label: "one" }] }).some((p) => p.id === 4));
check("every profile has a one-line hint", [1, 2, 4].every((id) => lib.profileHint(id).length > 20));
check("a profile reads as 'Profile 4'", lib.profileShortName(4) === "Profile 4" && lib.activeProfileLabel(base) === "Profile 4");

const hw = { vendor: "AMD", backend: "rocm", device: "AMD Radeon RX 7900 XTX", total_vram_mb: 24560, vram_cap_mb: 20876, attention_modes: ["auto", "veda", "flash", "sdpa"] };
check("the card line reads the installed VRAM and the cap the guard uses",
  lib.describeVram(hw) === "24.0 GB · cap 20.4 GB", lib.describeVram(hw));
check("the backend line reads 'AMD · ROCm'", lib.describeBackend(hw) === "AMD · ROCm", lib.describeBackend(hw));
check("a CUDA machine reads 'NVIDIA · CUDA'", lib.describeBackend({ ...hw, vendor: "NVIDIA", backend: "cuda" }) === "NVIDIA · CUDA");
check("a machine with no worker yet says so instead of printing zeros",
  /not reported/.test(lib.describeVram(null)) && /not reported/.test(lib.describeBackend(null)));

// ---- the status pill names the card the worker found, and measures it against that card's cap (NVIDIA Linux cell) ------
const rtx = { vendor: "NVIDIA", backend: "cuda", device: "NVIDIA GeForce RTX 5070 Ti", total_vram_mb: 15833.4, vram_cap_mb: 13458, attention_modes: ["auto", "sdpa"] };
check("the pill names the RX 7900 XTX until a worker has reported, and when it reports one",
  lib.cardShortName(null) === "RX 7900 XTX" && lib.cardShortName(hw) === "RX 7900 XTX", `${lib.cardShortName(null)} / ${lib.cardShortName(hw)}`);
check("the pill names an RTX 5070 Ti as such, without the vendor and the family word",
  lib.cardShortName(rtx) === "RTX 5070 Ti", lib.cardShortName(rtx));
check("the pill's budget is the studio's 20.8 GB until a worker has reported, and for an AMD card whatever cap it reports",
  lib.vramBudgetMb(null) === 21280 && lib.vramBudgetMb(hw) === 21280 && lib.budgetGb(lib.vramBudgetMb(hw)) === "20.8",
  `${lib.vramBudgetMb(null)} / ${lib.vramBudgetMb(hw)}`);
check("an RTX 5070 Ti is measured against the cap its worker reports, 13.1 GB, not against 20.8",
  lib.vramBudgetMb(rtx) === 13458 && lib.budgetGb(lib.vramBudgetMb(rtx)) === "13.1", `${lib.vramBudgetMb(rtx)} ${lib.budgetGb(lib.vramBudgetMb(rtx))}`);
check("a card that reports no cap falls back to the studio's budget, not to zero",
  lib.vramBudgetMb({ ...rtx, vram_cap_mb: null }) === 21280 && lib.vramBudgetMb({ ...rtx, vram_cap_mb: 0 }) === 21280);
// owner msg-55, msg-57: on a Linux host the guard cancels a job only when the card is out of room (less than 256 MB free), and the pill, on any vendor, is measured against that line
const rtxLive = { ...rtx, vram_guard_limit_mb: 15449, vram_guard_live: true };
check("on a host whose guard judges the card's free memory the pill is measured against that line: 15.1 GB, not the old 13.1",
  lib.vramBudgetMb(rtxLive) === 15449 && lib.budgetGb(lib.vramBudgetMb(rtxLive)) === "15.1" && lib.liveGuardLimitMb(rtxLive) === 15449,
  `${lib.vramBudgetMb(rtxLive)} ${lib.budgetGb(lib.vramBudgetMb(rtxLive))}`);
check("an AMD card on such a host is measured against it too: a 16 GB card is not measured against 20.8 GB",
  lib.vramBudgetMb({ ...hw, total_vram_mb: 16304, vram_guard_limit_mb: 15920, vram_guard_live: true }) === 15920);
check("a guard line that is not the free-memory one (a Windows host) is not read: the old budgets stand",
  lib.vramBudgetMb({ ...rtx, vram_guard_limit_mb: 14809, vram_guard_live: false }) === 13458
    && lib.vramBudgetMb({ ...hw, vram_guard_limit_mb: 20876, vram_guard_live: false }) === 21280
    && lib.liveGuardLimitMb({ ...rtx, vram_guard_limit_mb: 14809, vram_guard_live: false }) === null && lib.liveGuardLimitMb(null) === null);
check("a live flag with no usable line falls back to what the page did before",
  lib.vramBudgetMb({ ...rtx, vram_guard_live: true, vram_guard_limit_mb: 0 }) === 13458
    && lib.vramBudgetMb({ ...rtx, vram_guard_live: true, vram_guard_limit_mb: null }) === 13458
    && lib.vramBudgetMb({ ...rtx, vram_guard_live: true }) === 13458);
check("the card line names the line the guard holds: 15.5 GB · cap 15.1 GB",
  lib.describeVram(rtxLive) === "15.5 GB · cap 15.1 GB" && lib.describeVram(rtx) === "15.5 GB · cap 13.1 GB",
  `${lib.describeVram(rtxLive)} / ${lib.describeVram(rtx)}`);
check("the flyout and the settings tag keep 'Navi 31 - gfx1100' for the 7900 XTX and say what was found for any other card",
  lib.cardArchLabels(null).flyout === "Navi 31 - gfx1100" && lib.cardArchLabels(hw).tag === "gfx1100"
    && lib.cardArchLabels(rtx).flyout === "NVIDIA GeForce RTX 5070 Ti - cuda" && lib.cardArchLabels(rtx).tag === "cuda",
  JSON.stringify([lib.cardArchLabels(null), lib.cardArchLabels(hw), lib.cardArchLabels(rtx)]));
check("only the attention backends this card reports are offered, auto first",
  JSON.stringify(lib.attentionOptions({ ...base, hardware: hw }).map((o) => o.id)) === JSON.stringify(["auto", "veda", "flash", "sdpa"]),
  JSON.stringify(lib.attentionOptions({ ...base, hardware: hw }).map((o) => o.id)));
check("a card without veda does not offer it",
  !lib.attentionOptions({ ...base, hardware: { ...hw, attention_modes: ["auto", "flash", "sdpa"] } }).some((o) => o.id === "veda"));
check("a waiting change is named and says when it lands",
  (lib.pendingNote({ ...base, pending: { memory_profile: 2 } }) ?? "").includes("Profile 2")
    && (lib.pendingNote(base) === null));
// Z-424 (1): the chip, its checked state and the refusal note read the CHOICE (queued until the next job), not the applied value
check("the attention choice is the waiting one when there is one, else the applied one",
  lib.chosenAttention({ ...base, attention: "auto", pending: { attention: "veda" } }) === "veda"
    && lib.chosenAttention({ ...base, attention: "flash", pending: null }) === "flash"
    && lib.chosenAttention({ ...base, attention: "flash", pending: { memory_profile: 2 } }) === "flash");
check("a Veda pick on an LTX checkpoint shows its refusal by name before any job applies it",
  (lib.attentionRefusalNote("ltx25_distilled", lib.chosenAttention({ ...base, attention: "auto", pending: { attention: "veda" } })) ?? "").includes("ltx25_distilled")
    && lib.attentionRefusalNote("ltx25_distilled", lib.chosenAttention({ ...base, attention: "auto", pending: null })) === null);
// Z-424 (2): a queued clear (PUT {memory_profile: 0}) is not announced as a profile
check("a queued clear reads as the engine's own choice, never as 'Profile 0'",
  (() => {
    const note = lib.pendingNote({ ...base, pending: { memory_profile: 0 } }) ?? "";
    return note.includes("own choice") && !note.includes("Profile 0") && note.includes("next job");
  })());

// ---- conditioning rack (Z-051) -----------------------------------------------------------------------
check("there are three guide modes, the plain one first", lib.GUIDE_MODES.length === 3 && lib.GUIDE_MODES[0].id === "");
check("the wire letters are V and VG", lib.GUIDE_MODES.map((m) => m.id).join(",") === ",V,VG");
check("a 33-frame clip at 16 fps is sampled into 33 pictures (one per frame, under the cap)",
  lib.sampleCountFor(33 / 16, 16) === 33, String(lib.sampleCountFor(33 / 16, 16)));
check("a very long clip is held to 64 pictures", lib.sampleCountFor(60, 24) === 64);
check("a clip with no length still samples something", lib.clampSampleCount(Number.NaN) === 24 && lib.sampleCountFor(0, 0) === 24);
check("an empty rack sends nothing", lib.rackPayload(null, [], "") === null);
const payload = lib.rackPayload("data:image/png;base64,AA", ["data:image/jpeg;base64,A", "data:image/jpeg;base64,B"], "V");
check("a last frame and a control clip travel together",
  payload.imageEndUrl === "data:image/png;base64,AA" && payload.guideFrames.length === 2 && payload.guideMode === "V");
check("a mode without a clip sends nothing at all (the engine would refuse it)",
  lib.rackPayload(null, [], "V") === null && lib.rackPayload(null, [], "VG") === null);
check("the rack never sends more than the gateway's cap",
  lib.rackPayload(null, Array(80).fill("data:image/jpeg;base64,A"), "V").guideFrames.length === 64);
check("the summary names what is held",
  lib.rackSummary(null, ["a", "b"], "V") === "2 control frames (Control image)"
    && lib.rackSummary("data:x", [], "") === "last frame"
    && lib.rackSummary(null, [], "") === "nothing but the prompt");

// Z-668: the FastH3 reference picker's fields (Argon msg-528/530)
const refsIn = ["data:image/png;base64,AA", "https://x/y.png", "data:image/jpeg;base64,B"];
check("a family that takes no reference pictures sends none",
  Object.keys(lib.referenceFields("h3_eros", refsIn, 150, false)).length === 0);
check("a route that refuses images sends no reference fields",
  Object.keys(lib.referenceFields("h3_fasth3_omni", refsIn, 150, true)).length === 0);
const fasth3Refs = lib.referenceFields("h3_fasth3_omni", refsIn, 150, false);
check("FastH3 keeps the picture data URLs only, and the given size",
  JSON.stringify(fasth3Refs.imageRefs) === JSON.stringify(["data:image/png;base64,AA", "data:image/jpeg;base64,B"])
    && fasth3Refs.imageRefsRelativeSize === 150);
check("FastH3 with no pictures still sends the size, and no list",
  lib.referenceFields("h3_fasth3_omni", [], 100, false).imageRefs === null
    && lib.referenceFields("h3_fasth3_omni", [], 100, false).imageRefsRelativeSize === 100);
check("the size is clamped to 50..400 and rounded to a whole percent",
  lib.referenceFields("h3_fasth3_omni", [], 900, false).imageRefsRelativeSize === 400
    && lib.referenceFields("h3_fasth3_omni", [], 10, false).imageRefsRelativeSize === 50
    && lib.referenceFields("h3_fasth3_omni", [], 120.6, false).imageRefsRelativeSize === 121);
check("a missing size is the handler's 100", lib.referenceFields("h3_fasth3_omni", [], NaN, false).imageRefsRelativeSize === 100);
check("at most nine pictures travel",
  lib.referenceFields("h3_fasth3_omni", Array.from({ length: 12 }, (_, i) => `data:image/png;base64,${i}`), 100, false).imageRefs.length === 9);

console.log(failures === 0 ? "node side: all passed" : `node side: ${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
