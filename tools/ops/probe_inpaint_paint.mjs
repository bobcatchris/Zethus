// Feature gap (inpaint mask painting): probe_mask_ops.mjs tests the mask as operations; nothing painted on the real editor.
// A stroke that lands in the wrong place, or erases instead of painting, sends the wrong region for the repaint with no sign.
//   components/inpaint/InpaintEditor.tsx   pointerdown/move -> stroke at pictureAt(); erase flag; apply -> INPAINT_APPLY_EVENT
//   lib/maskRaster.ts (via apply)          the mask PNG: white = repaint, black = keep
//
//   node tools/ops/probe_inpaint_paint.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs). The editor is opened through its own request event with a 64x64 PNG; strokes are
// synthetic PointerEvents on the real viewport (the editor's capture helper tolerates them); the real Apply button is clicked and
// the apply event's mask PNG is decoded. Nothing reaches the gateway. Not covered: touch and pinch, the eraser tool and right-button
// swap (the mutant touches the erase flag, but no check paints the eraser), zoom and pan, undo/redo, the mask's soft edges.
// Exit 0 = good case green and both mutants caught.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { InpaintEditor, INPAINT_REQUEST_EVENT, INPAINT_APPLY_EVENT } from "@/components/inpaint/InpaintEditor";
import { useStudioStore } from "@/store/useStudioStore";
import { useModelStore } from "@/store/useModelStore";
import { useCoarsePointer } from "@/lib/useCoarsePointer";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });
const tick = (ms) => new Promise((r) => setTimeout(r, ms === undefined ? 200 : ms));

const errs = [];
console.error = (...a) => errs.push(a.map((x) => String(x && x.message ? x.message : x)).join(" ").slice(0, 200));
const stubObserver = class { observe() {} unobserve() {} disconnect() {} };
if (!window.ResizeObserver) window.ResizeObserver = stubObserver;
if (!window.IntersectionObserver) window.IntersectionObserver = stubObserver;
// the coarse query is a stub the probe can flip: a change fires the listeners the hook subscribed, as a browser does
let coarseMatch = false;
const mqListeners = new Set();
let lastCoarse = null;
function setCoarse(value) {
  coarseMatch = value;
  mqListeners.forEach((f) => f());
}
window.matchMedia = (query) => ({
  get matches() { return query === "(pointer: coarse)" && coarseMatch; },
  media: query,
  addListener() {}, removeListener() {},
  addEventListener(type, f) { mqListeners.add(f); },
  removeEventListener(type, f) { mqListeners.delete(f); },
});
function CoarseReader() {
  lastCoarse = useCoarsePointer();
  return null;
}
if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => {};

async function pngUrl(colour) {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");
  ctx.fillStyle = colour;
  ctx.fillRect(0, 0, 64, 64);
  return c.toDataURL("image/png");
}

function pointer(type, el, x, y) {
  el.dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, clientX: x, clientY: y, button: 0, buttons: type === "pointerup" ? 0 : 1, pointerType: "mouse", pointerId: 1, isPrimary: true }));
}

function pixelAt(data, w, x, y) {
  const i = (y * w + x) * 4;
  return [data[i], data[i + 1], data[i + 2], data[i + 3]];
}

async function main() {
  const base = await pngUrl("#3366aa");
  useModelStore.setState({
    models: [{ model_id: "img-inpaint", role: "checkpoint", kind: "image", family: "sdxl", engine_family: "sdxl", relative_path: "checkpoints/img/img-inpaint.safetensors", file: "img-inpaint.safetensors", quant: "bf16", size_gb: 6, runnable: true, features: { inpaint: "ready" }, route: { mode: "worker", forced: false, reason: "fixture", qualification: "verified", cell: "windows+gfx1100" } }],
    selectedModelId: "img-inpaint",
    familyDefaults: {},
  });
  useStudioStore.setState({
    items: [{ id: "s1", type: "image", url: base, thumbnailUrl: base, prompt: "a cat", negativePrompt: "", seed: 1, status: "completed", step: 0, totalSteps: 8, modelId: "img-inpaint", aspectRatio: "1:1", width: 64, height: 64 }],
  });

  let applied = null;
  const onApply = (e) => { applied = e.detail; };
  window.addEventListener("zethus:inpaint-apply", onApply);

  // No app stylesheet here: give the editor's overlay and viewport a real size, so the view fits the 64x64 picture at a sane scale.
  const style = document.createElement("style");
  style.textContent = ".mask-editor{position:fixed;left:0;top:0;width:800px;height:600px;} .mask-viewport{position:absolute;left:0;top:0;width:800px;height:600px;}";
  document.head.appendChild(style);
  const holder = document.createElement("div");
  holder.style.cssText = "position:fixed;left:0;top:0;width:800px;height:600px;";
  document.body.appendChild(holder);
  const root = createRoot(holder);
  // The editor loads its base frame with a real image decode (new Image, onload). Strokes are ignored until that load
  // lands, so the probe waits for the first image's own load event instead of a virtual timer.
  const OImg = window.Image;
  const baseLoaded = new Promise((res) => {
    window.Image = class extends OImg {
      constructor(...args) {
        super(...args);
        this.addEventListener("load", () => res(), { once: true });
      }
    };
  });
  flushSync(() => root.render(h(React.Fragment, null, h(InpaintEditor, null), h(CoarseReader, null))));
  // The request listener is attached in a passive effect: retry the request until the editor has taken it.
  for (let i = 0; i < 20 && !document.querySelector(".mask-viewport"); i++) {
    await tick(100);
    window.dispatchEvent(new CustomEvent(INPAINT_REQUEST_EVENT, { detail: { itemId: "s1", baseImageUrl: base } }));
  }
  await baseLoaded;
  window.Image = OImg;
  await tick(400);

  const viewport = document.querySelector(".mask-viewport");
  const apply = document.querySelector(".mask-apply");
  check("paint: the editor opens on the shot with its viewport and Apply", !!viewport && !!apply, "req " + INPAINT_REQUEST_EVENT + " item " + JSON.stringify(useStudioStore.getState().items[0] && useStudioStore.getState().items[0].id) + " dom " + JSON.stringify(holder.innerHTML.slice(0, 80)) + " errors " + JSON.stringify(errs.slice(0, 2)));
  check("paint: Apply is disabled before any stroke", !!apply && apply.disabled === true, "disabled " + (apply && apply.disabled));
  // the hint names the controls for the pointer the hook reports (the hint shows before the first stroke)
  const hintText = () => {
    const el = document.querySelector(".mask-hint");
    return el ? el.textContent : null;
  };
  const MOUSE_HINT = "Wheel to zoom, hold Space to move, right-click erases";
  const TOUCH_HINT = "Two fingers zoom and move the picture";
  check("the hint names the mouse controls while the pointer is a mouse (the hook's state)", hintText() === MOUSE_HINT && lastCoarse === false, "hint " + hintText() + " / hook " + lastCoarse);
  setCoarse(true);
  await tick(100);
  check("a finger on the pointer changes the hint to the touch controls (the hook's state)", hintText() === TOUCH_HINT && lastCoarse === true, "hint " + hintText() + " / hook " + lastCoarse);
  setCoarse(false);
  await tick(100);

  const rect = viewport.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  pointer("pointerdown", viewport, cx - 60, cy);
  await tick(20);
  pointer("pointermove", viewport, cx, cy);
  await tick(20);
  pointer("pointermove", viewport, cx + 60, cy);
  await tick(20);
  pointer("pointerup", viewport, cx + 60, cy);
  await tick(120);

  check("paint: Apply is enabled after the stroke", !!document.querySelector(".mask-apply") && document.querySelector(".mask-apply").disabled === false, "disabled " + document.querySelector(".mask-apply")?.disabled);

  document.querySelector(".mask-apply")?.click();
  await tick(300);
  check("paint: Apply sends one repaint for shot s1 with a mask PNG", !!applied && applied.itemId === "s1" && typeof applied.maskPng === "string" && applied.maskPng.indexOf("data:image/png") === 0, applied ? "item " + applied.itemId : "no apply event");

  if (applied) {
    const img = new Image();
    img.src = applied.maskPng;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    const mid = Math.floor(c.width / 2);
    const centre = pixelAt(data, c.width, mid, mid);
    const corner = pixelAt(data, c.width, 2, 2);
    check("paint: the mask is white where the pointer painted (the centre)", centre[0] > 200 && centre[1] > 200 && centre[2] > 200, "centre " + centre.join(","));
    check("paint: the mask stays black away from the stroke (the corner)", corner[0] < 40 && corner[1] < 40 && corner[2] < 40, "corner " + corner.join(","));
    check("paint: the mask is the picture's size (64x64)", c.width === 64 && c.height === 64, c.width + "x" + c.height);
  }

  window.removeEventListener("zethus:inpaint-apply", onApply);
  flushSync(() => root.unmount());
  holder.remove();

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
  s.textContent = JSON.stringify(results);
  document.body.appendChild(s);
});
`;

const mutants = [
  {
    key: "hint-always-mouse",
    label: "the hint names the mouse controls whatever the pointer",
    fileEnd: "src/components/inpaint/InpaintEditor.tsx",
    from: "{coarse",
    to: "{false",
    expect: "a finger on the pointer changes the hint to the touch controls (the hook's state)",
  },
  {
    key: "coarse-hook-never-finger",
    label: "useCoarsePointer never reports a finger",
    fileEnd: "src/lib/useCoarsePointer.ts",
    from: "return useSyncExternalStore(subscribe, () => window.matchMedia(QUERY).matches, () => false);",
    to: "return false;",
    expect: "a finger on the pointer changes the hint to the touch controls (the hook's state)",
  },
  {
    key: "stroke-at-corner",
    label: "every stroke lands at the picture's corner",
    fileEnd: "src/components/inpaint/InpaintEditor.tsx",
    from: "return [Math.min(picture.width, Math.max(0, x)), Math.min(picture.height, Math.max(0, y))];",
    to: "return [0, 0];",
    expect: "paint: the mask is white where the pointer painted (the centre)",
  },
  {
    key: "stroke-erases",
    label: "a brush stroke erases instead of painting",
    fileEnd: "src/components/inpaint/InpaintEditor.tsx",
    from: 'const erase = event.button === 2 ? tool !== "eraser" : tool === "eraser";',
    to: "const erase = true;",
    expect: "paint: Apply is enabled after the stroke",
  },
];

const code = await runBred({ name: "inpaint_paint", entry, mutants });
process.exit(code);
