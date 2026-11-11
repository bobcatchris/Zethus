// probe_use_develop_progress.mjs: the progress value of lib/useDevelopProgress.ts (Z-754 gap; Stage's develop look reads it).
//
//   lib/useDevelopProgress.ts   useDevelopProgress(jobKey, sample): the develop state (lib/develop.ts advanceDevelop) read back as 0..1
//
//   node tools/ops/probe_use_develop_progress.mjs
//
// One component, re-rendered with new props under flushSync; its value is written to data-progress as a whole percentage.
// The checks: the value follows the denoising steps; it holds its high-water mark through a decode step (the counter is
// not denoising); a new job restarts at its own step. The mutant returns 0 always, so the first check names it.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { useDevelopProgress } from "@/lib/useDevelopProgress";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

function Developed(props) {
  const p = useDevelopProgress(props.jobKey, props.sample);
  return h("div", { id: "dev", "data-progress": String(Math.round(p * 100)) });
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
  const show = (jobKey, sample) => {
    flushSync(() => root.render(h(Developed, { jobKey: jobKey, sample: sample })));
  };
  const read = () => {
    const el = document.getElementById("dev");
    return el ? el.getAttribute("data-progress") : "none";
  };

  show("job-a", { status: "denoising", step: 4, totalSteps: 10 });
  await settle();
  const first = read();
  check("the progress follows the denoising steps (4 of 10 reads 40)", first === "40", "progress " + first);

  show("job-a", { status: "denoising", step: 8, totalSteps: 10 });
  await settle();
  check("a later denoising step moves the progress on (8 of 10 reads 80)", read() === "80", "progress " + read());

  show("job-a", { status: "decoding_vae", step: 1, totalSteps: 10 });
  await settle();
  check("the progress holds its high-water mark through a decode step (still 80)", read() === "80", "progress " + read());

  show("job-b", { status: "denoising", step: 2, totalSteps: 10 });
  await settle();
  check("a new job restarts the progress at its own step (2 of 10 reads 20)", read() === "20", "progress " + read());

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
    key: "develop-progress-zero",
    label: "the develop progress is always zero (the value is never read back)",
    fileEnd: "src/lib/useDevelopProgress.ts",
    from: "return next.progress;",
    to: "return 0;",
    expect: "the progress follows the denoising steps (4 of 10 reads 40)",
  },
];

const code = await runBred({ name: "use_develop_progress", entry, mutants });
process.exit(code);
