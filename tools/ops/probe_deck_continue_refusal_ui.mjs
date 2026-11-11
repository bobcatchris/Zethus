// Z-646 (ContinuePanel, frontend/src/components/inspector/ContinuePanel.tsx; refusals in frontend/src/lib/continuation.ts): a continue the
// gateway would refuse sends nothing and says why. The deck refuses in handleGenerate (InspectorDeck.tsx: `return false` before the studio
// item exists and before the job is dispatched); the panel shows the same sentence in a role="alert" under the continue choice.
//
//   node tools/ops/probe_deck_continue_refusal_ui.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs). The real deck is mounted in video mode (no conditioned still), the continuation store is set,
// and Generate is pressed. Scenarios:
//   R1 refused: family with no continuation leg (sdxl_base), source "path": no request, no studio item, alert "has no continuation leg yet".
//   R2 refused: wired family (ltx_2_dev), source "path" with an empty path: no request, no studio item, alert "pick the video to continue".
//   P  positive control: wired family, source "path" with a chosen path: the request IS sent (the probe can send), no alert.
// Mutants: the handleGenerate refusal return (InspectorDeck.tsx) and the panel alert (ContinuePanel.tsx). Each must be caught by R1 or R2.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { useModelStore } from "@/store/useModelStore";
import { useStudioStore } from "@/store/useStudioStore";
import { useContinuationStore } from "@/store/useContinuationStore";
import { useReelStore } from "@/store/useReelStore";
import { useComposerStore } from "@/store/useComposerStore";
import { useRackStore } from "@/store/useRackStore";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });
const tick = (ms) => new Promise((r) => setTimeout(r, ms === undefined ? 300 : ms));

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
  throw new TypeError("no gateway in this probe: refused " + (init && init.method ? init.method : "GET") + " " + url);
};

function setNative(el, value) {
  const proto = Object.getPrototypeOf(el);
  Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

function videoModel(family) {
  return { model_id: family + "-model", role: "checkpoint", family, engine_family: family, kind: "video", relative_path: "checkpoints/" + family + ".safetensors", file: family + ".safetensors", quant: "bf16", size_gb: 18, route: null };
}

const ALERT_NO_LEG = "has no continuation leg yet";
const ALERT_PICK = "pick the video to continue";
const ALERT_H3 = "the H3 engine drops the continuation when a first frame is set";

async function scenario(tag, family, continuation, expect) {
  const model = videoModel(family);
  flushSync(() => useModelStore.setState({ models: [model], selectedModelId: model.model_id, status: "ready", familyDefaults: {} }));
  flushSync(() => useStudioStore.setState({ items: [], sessions: [] }));
  flushSync(() => useContinuationStore.setState(continuation));
  // a conditioning still makes the primary button Animate to Video (InspectorDeck: animating = conditioning !== null)
  flushSync(() => useComposerStore.setState({ conditioning: expect.still ? { itemId: "it-1", url: expect.still, prompt: "a heron", aspectRatio: "16:9" } : null }));
  // the run's first frame: the rack's start picture (null when the scenario names none)
  flushSync(() => useRackStore.setState({ startUrl: expect.rackStart ? expect.rackStart : null }));
  const { InspectorDeck } = await import("@/components/inspector/InspectorDeck");
  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(InspectorDeck, { state: { isOpen: true, isVisible: true }, dockable: false, phone: false })));
  await tick(500);
  const field = div.querySelector("#deck-prompt");
  if (field) setNative(field, "a heron over still water");
  await tick(80);
  calls.length = 0;
  const itemsBefore = useStudioStore.getState().items.length;
  const section = div.querySelector('section[aria-label="Continue video"]');
  const alertEl = section ? section.querySelector('[role="alert"]') : null;
  const alertText = section ? section.textContent : "";
  check(tag + ": the deck stays mounted", !!div.querySelector(".deck-foot"), "errors " + JSON.stringify(errs.slice(0, 2)));
  check(tag + ": the continue panel is rendered", !!section, "section " + !!section);
  if (expect.alert !== undefined) {
    check(tag + ": the panel says why: " + (expect.alert === null ? "no reason shown" : JSON.stringify(expect.alert)), expect.alert === null ? !alertEl : alertText.indexOf(expect.alert) >= 0, "panel " + JSON.stringify(alertText.slice(0, 140)));
  }
  const generate = div.querySelector("button.generate:not(.stop)");
  if (generate && !generate.disabled) generate.click();
  await tick(250);
  const gen = calls.filter((c) => c.url.indexOf("/api/v1/generate") >= 0);
  const itemsAfter = useStudioStore.getState().items.length;
  if (expect.sends) {
    check(tag + ": a valid continue sends one request", gen.length === 1, "requests " + gen.length);
    if (expect.bodyField) {
      // the body the request carried (Cursor d01): one request going is not the continuation going with it
      let sent = null;
      try { sent = JSON.parse(gen[0] ? String(gen[0].body) : "null"); } catch (e) { sent = null; }
      check(tag + ": the request body carries " + expect.bodyField[0], sent !== null && sent[expect.bodyField[0]] === expect.bodyField[1], "body " + (gen[0] ? String(gen[0].body).slice(0, 160) : "no request"));
    }
  } else {
    check(tag + ": a refused continue sends nothing", gen.length === 0, "requests " + gen.length + (gen[0] ? " body " + String(gen[0].body).slice(0, 120) : ""));
    check(tag + ": a refused continue adds no studio item", itemsAfter === itemsBefore, "items " + itemsBefore + " -> " + itemsAfter);
  }
  flushSync(() => root.unmount());
  div.remove();
}

async function mountPanel(family, continuation, reelClips) {
  const model = videoModel(family);
  flushSync(() => useModelStore.setState({ models: [model], selectedModelId: model.model_id, status: "ready", familyDefaults: {} }));
  flushSync(() => useStudioStore.setState({ items: [], sessions: [] }));
  flushSync(() => useContinuationStore.setState(continuation));
  flushSync(() => useReelStore.setState({ clips: reelClips }));
  const { InspectorDeck } = await import("@/components/inspector/InspectorDeck");
  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(InspectorDeck, { state: { isOpen: true, isVisible: true }, dockable: false, phone: false })));
  await tick(500);
  return { div, root };
}

async function main() {
  await scenario("R1 no continuation leg", "sdxl_base", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, { alert: ALERT_NO_LEG, sends: false });
  await scenario("R2 empty path", "ltx_2_dev", { source: "path", videoPath: "", truncate: 0, uploadData: null, uploadName: null }, { alert: ALERT_PICK, sends: false });
  await scenario("P wired path", "ltx_2_dev", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, { alert: null, sends: true, bodyField: ["continue_video_path", "/outputs/videos/clip.mp4"] });
  // H3 first frame (D3 rows 7 and 8): a continue beside a rack first frame is refused on generate, and the panel says why
  await scenario("H3 first frame", "h3_fasth3_omni", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, { alert: ALERT_H3, sends: false, rackStart: "/outputs/first_frame.png" });
  flushSync(() => useRackStore.setState({ startUrl: null }));
  // Animate to Video (D3 rows 1 and 2): the still is the conditioning, the run is handleAnimate
  await scenario("Animate continue", "ltx_2_dev", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, { alert: null, sends: true, bodyField: ["continue_video_path", "/outputs/videos/clip.mp4"], still: "/outputs/still.png" });
  await scenario("Animate refused", "sdxl_base", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, { alert: ALERT_NO_LEG, sends: false, still: "/outputs/still.png" });
  flushSync(() => useComposerStore.setState({ conditioning: null }));
  // The continue panel (D3 rows 3 to 6): each check reads the store the panel writes, or the panel itself
  {
    // row 3: no source, a truncate set: the panel names no reason (the alert needs a source)
    const p3 = await mountPanel("ltx_2_dev", { source: "none", videoPath: null, truncate: 5, uploadData: null, uploadName: null }, []);
    const sec3 = p3.div.querySelector('section[aria-label="Continue video"]');
    check("P2 no source with a truncate: the panel names no reason", !(sec3 && sec3.querySelector('[role="alert"]')), "panel " + JSON.stringify(sec3 ? sec3.textContent.slice(0, 120) : "none"));
    flushSync(() => p3.root.unmount());
    p3.div.remove();

    // row 4: the truncate field writes the store
    const p4 = await mountPanel("ltx_2_dev", { source: "path", videoPath: "/outputs/videos/clip.mp4", truncate: 0, uploadData: null, uploadName: null }, []);
    const trunc = p4.div.querySelector('input[aria-label="Continue truncate"]');
    if (trunc) setNative(trunc, "5");
    await tick(80);
    check("P4 typing 5 in the truncate field sets truncate 5 in the store", useContinuationStore.getState().truncate === 5, "truncate " + useContinuationStore.getState().truncate + (trunc ? "" : " (no truncate field)"));
    flushSync(() => p4.root.unmount());
    p4.div.remove();

    // row 5: an upload names its file in the store
    const p5 = await mountPanel("ltx_2_dev", { source: "none", videoPath: null, truncate: 0, uploadData: null, uploadName: null }, []);
    const fileInput = p5.div.querySelector('input[aria-label="Video to continue"]');
    if (fileInput) {
      const dt = new DataTransfer();
      dt.items.add(new File(["x"], "clip.mp4", { type: "video/mp4" }));
      fileInput.files = dt.files;
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    }
    for (let i = 0; i < 30 && useContinuationStore.getState().uploadName !== "clip.mp4"; i++) await tick(50);
    check("P5 an upload names its file in the store (clip.mp4)", useContinuationStore.getState().uploadName === "clip.mp4", "uploadName " + useContinuationStore.getState().uploadName + " source " + useContinuationStore.getState().source);
    flushSync(() => p5.root.unmount());
    p5.div.remove();

    // row 6: a reel clip sets the path to the clip's own URL
    const clip = { id: "c1", itemId: "it-1", url: "/outputs/reel/clip1.mp4", thumbnailUrl: "/outputs/reel/clip1.jpg", prompt: "a heron", frames: 25 };
    const p6 = await mountPanel("ltx_2_dev", { source: "path", videoPath: "", truncate: 0, uploadData: null, uploadName: null }, [clip]);
    const sel = p6.div.querySelector('select[aria-label="Reel clip to continue"]');
    if (sel) { sel.value = "c1"; sel.dispatchEvent(new Event("change", { bubbles: true })); }
    await tick(80);
    check("P6 a reel clip continues from its own URL (the store path is the clip's URL)", useContinuationStore.getState().videoPath === "/outputs/reel/clip1.mp4", "videoPath " + useContinuationStore.getState().videoPath);
    flushSync(() => p6.root.unmount());
    p6.div.remove();
    flushSync(() => useReelStore.setState({ clips: [] }));
  }
  flushSync(() => useContinuationStore.setState({ source: "none", videoPath: null, truncate: 0, uploadData: null, uploadName: null }));
  flushSync(() => useModelStore.setState({ models: [], selectedModelId: null, status: "idle" }));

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
    key: "refused-continue-still-sends",
    label: "a refused continue is not stopped before the job is sent",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "if (continuationRefusal(continueChoice, family, Boolean(startImage))) return false;",
    to: "if (continuationRefusal(continueChoice, family, Boolean(startImage))) void 0;",
    expect: "R1 no continuation leg: a refused continue sends nothing",
  },
  {
    key: "refusal-not-shown",
    label: "the continue panel does not say why",
    fileEnd: "src/components/inspector/ContinuePanel.tsx",
    from: "{refusal && choice.source !== \"none\" && wired && (",
    to: "{false && (",
    expect: "R2 empty path: the panel says why: \"pick the video to continue\"",
  },
  {
    key: "generate-drops-continuation-text-kept",
    label: "the generate dispatch's continuation field is commented out, the text kept (Cursor d01)",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "continuation: continuationFields(continueChoice),",
    to: "/* continuation: continuationFields(continueChoice), */",
    expect: "P wired path: the request body carries continue_video_path",
  },
  {
    key: "h3-first-frame-generate-flag-false",
    label: "the generate refusal is told there is no first frame, so an H3 continue beside one is sent (D3 row 7)",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "continuationRefusal(continueChoice, family, Boolean(startImage))",
    to: "continuationRefusal(continueChoice, family, false)",
    expect: "H3 first frame: a refused continue sends nothing",
  },
  {
    key: "h3-first-frame-panel-flag-false",
    label: "the panel is told there is no first frame, so it does not say why (D3 row 8)",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "hasStartImage={!imagesRefused && Boolean(rackStart || conditioning?.url)}",
    to: "hasStartImage={false}",
    expect: "H3 first frame: the panel says why: \"the H3 engine drops the continuation when a first frame is set\"",
  },
  {
    key: "animate-drops-continuation-text-kept",
    label: "the animate dispatch's continuation field is commented out, the text kept (D3 row 1, Cursor d02)",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "continuation: continuationFields(runContinue),",
    to: "/* continuation: continuationFields(runContinue), */",
    expect: "Animate continue: the request body carries continue_video_path",
  },
  {
    key: "animate-refusal-dead",
    label: "animate's continuation refusal is made dead, the text kept (D3 row 2, Cursor d04)",
    fileEnd: "src/components/inspector/InspectorDeck.tsx",
    from: "if (continuationRefusal(runContinue, runModel?.engine_family ?? null, !runImagesRefused)) return false;",
    to: "if (false && continuationRefusal(runContinue, runModel?.engine_family ?? null, !runImagesRefused)) return false;",
    expect: "Animate refused: a refused continue sends nothing",
  },
  {
    key: "panel-alert-without-source",
    label: "the panel names a refusal with no source chosen (D3 row 3, Cursor p02)",
    fileEnd: "src/components/inspector/ContinuePanel.tsx",
    from: "{refusal && choice.source !== \"none\" && wired && (",
    to: "{refusal && wired && (",
    expect: "P2 no source with a truncate: the panel names no reason",
  },
  {
    key: "truncate-never-reaches-store",
    label: "the truncate field never reaches the store (D3 row 4, Cursor p04)",
    fileEnd: "src/components/inspector/ContinuePanel.tsx",
    from: "onChange={(e) => choice.setTruncate(Number(e.target.value))}",
    to: "onChange={() => undefined}",
    expect: "P4 typing 5 in the truncate field sets truncate 5 in the store",
  },
  {
    key: "upload-name-lost",
    label: "an upload loses its file name (D3 row 5, Cursor p05)",
    fileEnd: "src/components/inspector/ContinuePanel.tsx",
    from: "choice.setUpload(await readAsDataUrl(file), file.name);",
    to: "choice.setUpload(await readAsDataUrl(file), \"\");",
    expect: "P5 an upload names its file in the store (clip.mp4)",
  },
  {
    key: "reel-clip-bare-name",
    label: "a reel clip sets the path to a bare file name, not its URL (D3 row 6, Cursor p03)",
    fileEnd: "src/components/inspector/ContinuePanel.tsx",
    from: "if (clip) choice.setVideoPath(clip.url);",
    to: "if (clip) choice.setVideoPath(clip.url.split(\"/\").pop() ?? \"\");",
    expect: "P6 a reel clip continues from its own URL (the store path is the clip's URL)",
  },
];

const code = await runBred({ name: "deck_continue_refusal", entry, mutants });
process.exit(code);
