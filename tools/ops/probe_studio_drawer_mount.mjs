// CPU-only probe for the Generation settings drawer mount (Z-665 follow-on, owner word 23:01 "mount it"; Argon msg-594
// ruled the amendment: cut the four dead controls, keep the duplicates, header "Generation settings"; held branch
// swarm/bridge/z665-drawer-mount). The drawer (components/studio/StudioSettingsDrawer.tsx) was imported by no module before
// this branch. Here it is mounted from InspectorDeck, and its controls are bound to the stores the deck already uses.
//
//   A  the deck imports the drawer and the aspect table, renders the drawer once, and has the trigger; the header reads
//      "Generation settings"; a closed panel is visibility hidden; Escape closes; focus goes in on open and back on close
//      (Argon msg-595). These are TEXT pins: they cannot see focus or visibility at run time. The behaviour (focus in on
//      open, Escape, Tab out of a closed panel) is driven in headless Chrome by QA's script, Temp\qa\drawer_cdp.mjs.
//   B  the drawer's props are bound to the deck's own state and stores (no second copy of any value); the mount passes
//      exactly the props the drawer declares
//   C  the write rules: CFG 0 means the family's own (the deck's convention); LoRA writes go to useLoraStore
//   D  the four cut controls are gone from the drawer and the mount (TeaCache ON/OFF and Threshold, LoRA ON/OFF,
//      ControlNet Reference, Face Likeness); the reasons they were cut still hold (gateway sends teacache false; the LoRA
//      store has no enabled flag)
//   E  the kept duplicates are still in the drawer (Prompt, Model, LoRA Stack, Advanced CFG and Steps, Negative Prompt)
//   F  the edited deck and drawer parse as TSX (esbuild, the frontend's own copy)
//
//   node tools/ops/probe_studio_drawer_mount.mjs
// Exit code 0 = every check passed.
import { createRequire } from "node:module";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const deckPath = path.join(frontend, "src", "components", "inspector", "InspectorDeck.tsx");
const deck = fs.readFileSync(deckPath, "utf8");
const drawer = fs.readFileSync(path.join(frontend, "src", "components", "studio", "StudioSettingsDrawer.tsx"), "utf8");
const loraStore = fs.readFileSync(path.join(frontend, "src", "store", "useLoraStore.ts"), "utf8");
const gateway = fs.readFileSync(path.join(frontend, "src", "lib", "gateway.ts"), "utf8");

// The mount block: from the element's opening tag to its self-closing end.
const mountMatch = deck.match(/<StudioSettingsDrawer\b([\s\S]*?)\/>/);
const mountBlock = mountMatch ? mountMatch[1] : "";
// The drawer's declared props: the names inside its interface body.
const ifaceMatch = drawer.match(/interface StudioSettingsDrawerProps \{([\s\S]*?)\n\}/);
const ifaceBody = ifaceMatch ? ifaceMatch[1] : "";

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${!ok && detail ? `   ${detail}` : ""}`);
}
const count = (src, needle) => src.split(needle).length - 1;
const names = (src, re) => [...src.matchAll(re)].map((m) => m[1]).sort();

console.log("# A. the mount, the trigger and the header");
check("the deck imports StudioSettingsDrawer from the studio folder",
  deck.includes('import { StudioSettingsDrawer } from "@/components/studio/StudioSettingsDrawer";'));
check("the deck imports ASPECT_RATIOS from PromptLab (the aspect id the drawer's PromptLab shows)",
  deck.includes('import { ASPECT_RATIOS } from "@/components/prompt/PromptLab";'));
const mounts = (deck.match(/<StudioSettingsDrawer\b/g) ?? []).length;
check("the drawer is rendered exactly once", mounts === 1, `found ${mounts}`);
check("the drawer sits after the deck's aside, inside a fragment", /<\/aside>\s*\{\/\*[\s\S]*?\*\/\}\s*<StudioSettingsDrawer\b/.test(deck));
check("the trigger is in the deck head and opens the drawer",
  /setStudioSettingsOpen\(true\)[\s\S]{0,200}aria-label="Open generation settings"/.test(deck));
check("the open state starts closed", /const \[studioSettingsOpen, setStudioSettingsOpen\] = useState\(false\)/.test(deck));
check("the trigger icon is Settings2 (exists in the lucide build)", /^\s*Settings2,$/m.test(deck));
check("the drawer header reads Generation settings, and the old Studio Settings label is gone",
  drawer.includes("Generation settings") && !drawer.includes("Studio Settings"));
// Argon msg-595: a closed drawer must not be reachable by Tab, Escape closes it, focus goes in and comes back.
check("a closed panel is visibility hidden (out of the Tab order and the accessibility tree), and visible when open",
  drawer.includes('open ? "visible translate-x-0 transition-transform" : "invisible translate-x-full transition-[transform,visibility]"'));
// QA's 01:02 gate: the base class must carry no visibility transition, or opening never makes the panel visible at once and
// focus cannot move into it (a focus() on a visibility:hidden button is a no-op). Text pin only; the behaviour is QA's CDP run.
check("the base class carries no visibility transition (opening is visible at once, so focus can land on open)",
  (() => {
    const base = drawer.match(/"fixed inset-y-0 right-0 z-50[^"]*"/);
    return base !== null && base[0].includes("duration-300 ease-out") && !base[0].includes("transition-[transform,visibility]");
  })());
check("Escape closes the open panel (a window keydown listener, removed on cleanup)",
  /if \(e\.key === "Escape"\) onClose\(\);/.test(drawer) &&
  drawer.includes('window.addEventListener("keydown", onKey);') &&
  drawer.includes('window.removeEventListener("keydown", onKey);') &&
  /useEffect\(\(\) => \{\s*if \(!open\) return;/.test(drawer));
check("focus moves into the panel on open (the close button), and returns to the prior focus on close",
  drawer.includes("ref={closeRef}") && drawer.includes("closeRef.current?.focus();") &&
  drawer.includes("returnFocusRef.current = document.activeElement") && drawer.includes("returnFocusRef.current.focus();"));
check("the drawer has exactly two closes: the scrim and the close button",
  count(drawer, "onClick={onClose}") === 2);

console.log("\n# B. the drawer's props are the deck's own state");
const props = {
  open: "{studioSettingsOpen}", prompt: "{prompt}", onPromptChange: "{setPrompt}",
  aspectId: "{ASPECT_RATIOS.find((a) => a.label === aspect)?.id}",
  negativePrompt: "{negativePrompt}", onNegativePromptChange: "{setNegativePrompt}",
  cfgScale: "{cfgScale ?? 0}", steps: "{steps ?? familyStepCount ?? 4}", onStepsChange: "{setSteps}",
};
for (const [name, expr] of Object.entries(props)) {
  check(`drawer prop ${name} is bound to ${expr.replace(/^\{|\}$/g, "")}`, mountBlock.includes(`${name}=${expr}`), `missing ${name}=${expr}`);
}
check("the drawer's LoRA list is the store's stack, mapped to name, weight, enabled",
  mountBlock.includes("loras={loraStack.map((entry) => ({ name: entry.id, weight: entry.weight, enabled: true }))}"));
check("the deck's aspect writes its label, as the Format section does", mountBlock.includes("onAspectChange={(a) => setAspect(a.label)}"));
const mountProps = names(mountBlock, /^\s*([A-Za-z]+)=\{/gm);
const declared = names(ifaceBody, /^\s{2}([A-Za-z]+)\??:/gm);
check("the mount passes exactly the props the drawer declares (no leftover, none missing)",
  JSON.stringify(mountProps) === JSON.stringify(declared), `mount=[${mountProps}] declared=[${declared}]`);

console.log("\n# C. the write rules");
check("CFG 0 means the family's own guidance (the deck's convention, samplingChoice)",
  mountBlock.includes("onCfgScaleChange={(v) => setCfgScale(v > 0 ? v : null)}"));
check("a LoRA weight goes to the store by id", mountBlock.includes("if (entry) setStackWeight(entry.id, w);"));
check("a LoRA removal goes to the store by id", mountBlock.includes("if (entry) removeStackEntry(entry.id);"));
check("setStackWeight and removeStackEntry are the store's own setWeight and remove",
  deck.includes("const setStackWeight = useLoraStore((s) => s.setWeight);") && deck.includes("const removeStackEntry = useLoraStore((s) => s.remove);"));
check("the store's setWeight and remove exist", /setWeight:\s*\(id, weight\)/.test(loraStore) && /remove:\s*\(id\)/.test(loraStore));

console.log("\n# D. the four cut controls are gone; the reasons still hold");
check("TeaCache: the gateway sends teacache false on every job (the reason for the cut)", /teacache:\s*false/.test(gateway));
check("TeaCache: no TeaCache control in the drawer or the mount", !/teacache/i.test(drawer) && !/teacache/i.test(mountBlock));
check("LoRA ON/OFF: no toggle prop in the drawer or the mount", !/onLoraToggle/.test(drawer) && !/onLoraToggle/.test(mountBlock));
check("LoRA ON/OFF: the drawer reads no enabled flag, and the LoRA store has none (the reason for the cut)",
  !/\.enabled\b/.test(drawer) && !/\benabled\b/.test(loraStore));
// Code only: the deck's comment names the cut panels, so the check reads JSX use and imports, not prose.
check("ControlNet Reference and Face Likeness: no ControlImagePanel element or import in the drawer or the deck",
  !/<ControlImagePanel\b/.test(drawer) && !/<ControlImagePanel\b/.test(deck) &&
  !/import[^;]*\bControlImagePanel\b/.test(drawer) && !/import[^;]*\bControlImagePanel\b/.test(deck));

console.log("\n# E. the kept duplicates are still in the drawer");
check("Prompt (PromptLab) is in the drawer", drawer.includes("<PromptLab"));
check("Model (ModelSelector) is in the drawer", drawer.includes("<ModelSelector"));
check("LoRA Stack section is in the drawer", drawer.includes("LoRA Stack"));
check("Advanced section holds CFG Scale and Steps", drawer.includes("CFG Scale") && drawer.includes("Steps"));
check("Negative Prompt section is in the drawer", drawer.includes("Negative Prompt"));

console.log("\n# F. the deck and the drawer parse as TSX");
let esbuild = null;
for (const from of [path.join(frontend, "package.json"), path.join(root, "frontend", "package.json")]) {
  try { esbuild = createRequire(from)("esbuild"); break; } catch { /* try the next */ }
}
if (esbuild) {
  for (const [label, src] of [["InspectorDeck.tsx", deck], ["StudioSettingsDrawer.tsx", drawer]]) {
    try {
      esbuild.transformSync(src, { loader: "tsx" });
      check(`${label} parses`, true);
    } catch (err) {
      check(`${label} parses`, false, String(err.message ?? err).slice(0, 200));
    }
  }
} else {
  check("esbuild is available to the probe", false, "no frontend/node_modules/esbuild");
}

console.log(`\n${failures === 0 ? "ALL PASS" : `${failures} FAILED`}  (${passes} passed, ${failures} failed)`);
process.exit(failures === 0 ? 0 : 1);
