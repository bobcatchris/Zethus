// Animate seed (frontend/src/components/inspector/InspectorDeck.tsx handleAnimate, the second copy of the seed rule): an Animate run
// on a conditioned still takes the locked seed, rolls a fresh one when unlocked, and the Seed field shows the seed that was sent.
// The seed rule is the same expression in Generate (first occurrence, line ~741) and Animate (second occurrence, line ~877), so both
// mutants name occurrence 2. Generate's own checks are in probe_deck_seed_ui.mjs.
//
//   node tools/ops/probe_deck_animate_seed_ui.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs; occurrence support from 4b0ce804). The real deck is mounted with a named native LTX
// checkpoint and a conditioned still (the composer's conditioning and the active item, as probe_deck_camera_move_ui does). Each run
// re-primes the still, presses the primary (Animate, since a still is conditioned), and reads the body the gateway would receive.
// Mutants: (1) the Animate seed rule replaced by a fresh roll (occurrence 2 of the rule); (2) the Animate write-back of the rolled seed
// removed (occurrence 2 of "setSeed(runSeed);"). Each must be caught by its named check on a green good page.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { useModelStore } from "@/store/useModelStore";
import { useStudioStore } from "@/store/useStudioStore";
import { useComposerStore } from "@/store/useComposerStore";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });
const tick = (ms) => new Promise((r) => setTimeout(r, ms === undefined ? 300 : ms));

const ltxNative = { model_id: "ltx-native", role: "checkpoint", family: "ltx25_distilled", engine_family: "ltx25_distilled", kind: "video", relative_path: "checkpoints/ltx/ltx-native.safetensors", file: "ltx-native.safetensors", quant: "bf16", size_gb: 20, route: { mode: "native", forced: false, reason: "fixture: native two-stage route", qualification: "verified", cell: "windows+gfx1100" } };

const errs = [];
console.error = (...a) => errs.push(a.map((x) => String(x && x.message ? x.message : x)).join(" ").slice(0, 240));
window.addEventListener("error", (e) => errs.push("window: " + String(e.message)));

const stubObserver = class { observe() {} unobserve() {} disconnect() {} };
if (!window.ResizeObserver) window.ResizeObserver = stubObserver;
if (!window.IntersectionObserver) window.IntersectionObserver = stubObserver;
if (!window.matchMedia) window.matchMedia = () => ({ matches: false, media: "", addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {} });
if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => {};

const calls = [];
window.fetch = async (input, init) => {
  const url = String(input && input.url ? input.url : input);
  calls.push({ url, method: (init && init.method) || "GET", body: init && init.body !== undefined ? String(init.body) : null });
  if (url.indexOf("/api/v1/generate") >= 0) {
    return new Response(JSON.stringify({ job_id: "job-animate-seed-" + calls.length }), { status: 202, headers: { "content-type": "application/json" } });
  }
  throw new TypeError("no gateway in this probe: refused " + (init && init.method ? init.method : "GET") + " " + url);
};

function setNative(el, value) {
  const proto = Object.getPrototypeOf(el);
  Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

const still = { itemId: "item-still-1", url: "data:image/png;base64,iVBORw0KGgo=", prompt: "", aspectRatio: "16:9" };
const stillItem = { id: "item-still-1", type: "image", url: still.url, thumbnailUrl: still.url, prompt: "", negativePrompt: "", seed: 1, status: "done", step: 0, totalSteps: 0, aspectRatio: "16:9", width: 1280, height: 720 };
const primeStill = () => {
  flushSync(() => {
    useStudioStore.setState({ items: [stillItem], activeItemId: stillItem.id, sessions: [] });
    useComposerStore.getState().setConditioning(still);
  });
};

async function main() {
  flushSync(() => useModelStore.setState({ models: [ltxNative], selectedModelId: "ltx-native", familyDefaults: {} }));
  primeStill();
  const { InspectorDeck } = await import("@/components/inspector/InspectorDeck");
  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(InspectorDeck, { state: { isOpen: true, isVisible: true }, dockable: false, phone: false })));
  await tick(600);

  const field = div.querySelector("#deck-prompt");
  if (field) setNative(field, "a heron over still water");
  await tick(80);
  const seedField = () => div.querySelector('input[aria-label="Seed"]');
  const lockBtn = () => div.querySelector('button[title^="Seed "]');
  const primary = () => div.querySelector("button.generate:not(.stop)");
  const runAnimate = async () => {
    calls.length = 0;
    primeStill();
    await tick(120);
    const p = primary();
    if (p && !p.disabled) p.click();
    await tick(300);
    const sent = calls.filter((c) => c.url.indexOf("/api/v1/generate") >= 0);
    return sent.length === 1 ? JSON.parse(sent[0].body) : null;
  };

  check("animate seed: the Seed field and its lock are mounted with a still", !!seedField() && !!lockBtn(), "errors " + JSON.stringify(errs.slice(0, 2)));

  setNative(seedField(), "777");
  await tick(60);
  flushSync(() => lockBtn().click());
  await tick(60);
  const body1 = await runAnimate();
  check("animate seed: a locked animate run sends the typed seed", !!body1 && body1.seed === 777, "seed " + (body1 && body1.seed) + " sent " + calls.length + " calls");
  const body2 = await runAnimate();
  check("animate seed: a second locked animate run sends the same seed", !!body2 && body2.seed === 777, "seed " + (body2 && body2.seed));

  flushSync(() => lockBtn().click());
  await tick(60);
  const body3 = await runAnimate();
  check("animate seed: an unlocked animate run sends a numeric seed", !!body3 && typeof body3.seed === "number", "seed " + (body3 && body3.seed));
  check("animate seed: after an unlocked animate run the Seed field shows the seed sent", !!body3 && seedField() && seedField().value === String(body3.seed), "field " + (seedField() && seedField().value) + " sent " + (body3 && body3.seed));
  const item = useStudioStore.getState().items.find((i) => i.status === "generating");
  check("animate seed: the studio item keeps the seed sent", !!body3 && !!item && item.seed === body3.seed, "item seed " + (item && item.seed) + " sent " + (body3 && body3.seed));

  flushSync(() => useStudioStore.setState({ items: [], activeItemId: null, sessions: [] }));
  flushSync(() => useModelStore.setState({ models: [], selectedModelId: null, status: "idle" }));
  flushSync(() => useComposerStore.getState().setConditioning(null));

  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
}
main().catch((err) => {
  results.push({ name: "page ran to the end", ok: false, detail: String(err && err.stack) });
  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
});
`;

const mutants = [
  {
    key: "animate-rule-fresh-roll",
    label: "the Animate run rolls a fresh seed even when the seed is locked",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "const runSeed = seedLocked && seed !== null && seed >= 0 ? seed : randomSeed();",
    to: "const runSeed = randomSeed();",
    occurrence: 2,
    expect: "animate seed: a locked animate run sends the typed seed",
  },
  {
    key: "animate-no-writeback",
    label: "the Animate unlocked run does not write its seed back to the Seed field",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "setSeed(runSeed);",
    to: "void runSeed;",
    occurrence: 2,
    expect: "animate seed: after an unlocked animate run the Seed field shows the seed sent",
  },
];

const code = await runBred({ name: "deck_animate_seed", entry, mutants });
process.exit(code);
