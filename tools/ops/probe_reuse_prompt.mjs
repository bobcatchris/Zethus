// owner msg-35: "no way to copy old prompt from prior generations".
// A shot keeps the prompt it was rendered with; the stage bar of the selected shot now has "Use prompt" (the prompt goes into the
// prompt box) and a copy button (the prompt goes on the clipboard).
//
// This probe runs the real `lib/reusePrompt.ts` (`promptToReuse`, `copyText`) and pins the wiring by source: the two buttons exist on
// the stage bar, are disabled for a shot with no prompt, "Use prompt" writes the composer's prompt (and the negative prompt only when
// the shot recorded one) and opens the inspector.
//
//   node tools/ops/probe_reuse_prompt.mjs
//
// CPU only: no gateway, no socket, no GPU, no browser.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
function findUp(start, rel) {
  let dir = path.resolve(start);
  for (;;) {
    const candidate = path.join(dir, rel);
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}
const esbuildDir = findUp(root, path.join("frontend", "node_modules", "esbuild"));
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_reuse_prompt");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, "reusePrompt.bundle.mjs");
await esbuild.build({
  entryPoints: [path.join(SRC, "lib", "reusePrompt.ts")],
  outfile: out,
  bundle: true,
  format: "esm",
  platform: "node",
  alias: { "@": SRC },
  logLevel: "silent",
});
const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${name}${detail ? ` - ${detail}` : ""}`);
}

// -- what "Use prompt" sets ----------------------------------------------------------------------------------------
const plain = lib.promptToReuse({ prompt: "a red fox in snow" });
check("a shot with a prompt gives it back untouched", plain?.prompt === "a red fox in snow");
check("a shot that recorded no negative prompt leaves the negative box alone (null, not an empty wipe)", plain?.negativePrompt === null);
check("a recorded negative prompt comes back too",
  lib.promptToReuse({ prompt: "p", negativePrompt: "blurry" })?.negativePrompt === "blurry");
check("a blank negative prompt counts as none", lib.promptToReuse({ prompt: "p", negativePrompt: "   " })?.negativePrompt === null);
check("a shot with no prompt gives nothing to reuse (the buttons are disabled)",
  lib.promptToReuse({ prompt: "" }) === null && lib.promptToReuse({ prompt: "  \n " }) === null && lib.promptToReuse({}) === null);
check("the prompt's own spacing and line breaks are kept",
  lib.promptToReuse({ prompt: "line one\n\nline two  " })?.prompt === "line one\n\nline two  ");

// -- the clipboard -------------------------------------------------------------------------------------------------
let copied = null;
Object.defineProperty(globalThis, "navigator", {
  value: { clipboard: { writeText: async (t) => { copied = t; } } },
  configurable: true,
});
check("copyText writes through the clipboard API and says so", (await lib.copyText("hello")) === true && copied === "hello");
Object.defineProperty(globalThis, "navigator", {
  value: { clipboard: { writeText: async () => { throw new Error("denied"); } } },
  configurable: true,
});
check("a refused clipboard with no page to fall back on is reported as not copied", (await lib.copyText("x")) === false);

// -- the wiring, pinned by source ----------------------------------------------------------------------------------
const stage = fs.readFileSync(path.join(SRC, "components", "stage", "Stage.tsx"), "utf8");
check("the stage bar has a Use prompt button, disabled when the shot has no prompt",
  /onClick=\{\(\) => handleUsePrompt\(activeItem\)\}\s+disabled=\{promptToReuse\(activeItem\) === null\}/.test(stage) && /data-use-prompt="true"/.test(stage));
check("the stage bar has a Copy button, disabled when the shot has no prompt",
  /onClick=\{\(\) => handleCopyPrompt\(activeItem\)\}\s+disabled=\{promptToReuse\(activeItem\) === null\}/.test(stage) && /data-copy-prompt="true"/.test(stage));
check("Use prompt writes the composer's prompt, the negative only when recorded, opens the inspector and focuses the box",
  /useComposerStore\.getState\(\)\.setPrompt\(reuse\.prompt\)/.test(stage)
    && /if \(reuse\.negativePrompt !== null\) useSettingsStore\.getState\(\)\.setNegativePrompt\(reuse\.negativePrompt\)/.test(stage)
    && /useShellStore\.getState\(\)\.open\("inspector"\);\s+focusPrompt\(\);/.test(stage));

check("a refused copy is shown as refused rather than looking like nothing happened",
  /setCopyOutcome\(\{ id: item\.id, ok \}\)/.test(stage) && /data-copy-state=/.test(stage) && /"refused"/.test(stage));

console.log(failures === 0 ? "ALL PASS  probe_reuse_prompt" : `${failures} FAILED  probe_reuse_prompt`);
process.exit(failures === 0 ? 0 : 1);
