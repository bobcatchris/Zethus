// probe_use_coarse_pointer.mjs: the touch branch of lib/useCoarsePointer.ts (Z-754 gap; the inpaint editor reads it).
//
//   lib/useCoarsePointer.ts   useCoarsePointer(): useSyncExternalStore over matchMedia("(pointer: coarse)"), false on the server.
//
//   node tools/ops/probe_use_coarse_pointer.mjs
//
// Headless Chrome has a mouse, so the real media query is fine. The probe replaces window.matchMedia with a fake whose
// "(pointer: coarse)" answer is a flag, and whose change listeners the probe fires by hand: a finger arriving is a flag
// change plus a change event, which is what the browser sends when a tablet's pointer changes. The mutant makes the
// snapshot always false, so a finger never reads as coarse and the second check names it.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { useCoarsePointer } from "@/lib/useCoarsePointer";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

let coarse = false;
const listeners = [];
window.matchMedia = (query) => ({
  get matches() { return query === "(pointer: coarse)" ? coarse : false; },
  addEventListener: (type, fn) => { if (type === "change") listeners.push(fn); },
  removeEventListener: (type, fn) => {
    const at = listeners.indexOf(fn);
    if (type === "change" && at >= 0) listeners.splice(at, 1);
  },
});

function Pointer() {
  const isCoarse = useCoarsePointer();
  return h("div", { id: "cp", "data-coarse": isCoarse ? "yes" : "no" });
}

function yieldTask() {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => resolve();
    channel.port2.postMessage(0);
  });
}

async function settle() {
  for (let i = 0; i < 5; i++) await yieldTask();
}

async function main() {
  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  const read = () => {
    const el = document.getElementById("cp");
    return el ? el.getAttribute("data-coarse") : "none";
  };
  const pointerChanges = (value) => {
    coarse = value;
    flushSync(() => { for (const fn of listeners.slice()) fn(); });
  };

  flushSync(() => root.render(h(Pointer)));
  await settle();
  check("a mouse pointer reads fine (not coarse) at mount", read() === "no", "reads " + read());

  pointerChanges(true);
  await settle();
  check("a finger on the screen reads coarse once the pointer changes (touch branch)", read() === "yes", "reads " + read());

  pointerChanges(false);
  await settle();
  check("the mouse comes back and the reading returns to fine", read() === "no", "reads " + read());

  flushSync(() => root.unmount());
  div.remove();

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
    key: "coarse-branch-dead",
    label: "the snapshot never reads coarse (the touch branch is dead)",
    fileEnd: "src/lib/useCoarsePointer.ts",
    from: "() => window.matchMedia(QUERY).matches, () => false",
    to: "() => false, () => false",
    expect: "a finger on the screen reads coarse once the pointer changes (touch branch)",
  },
];

const code = await runBred({ name: "use_coarse_pointer", entry, mutants });
process.exit(code);
