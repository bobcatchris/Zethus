// probe_use_fit.mjs: the fit box of lib/useFit.ts (Z-754 gap; the stage's media box is sized by it).
//
//   lib/useFit.ts   useFit(aspect): measures the container the ref is on (clientWidth x clientHeight) and returns the largest
//                   box of the given aspect that fits: w = min(W, H * aspect), h = w / aspect; also the measured viewport.
//
//   node tools/ops/probe_use_fit.mjs
//
// Mounted with flushSync; the container's size is set by its style, so the measurement is the real layout. Two
// containers: a wide one (600 x 200) where the height is the limit, and a tall one (300 x 600) where the width is.
// The wide one is the case the mutant breaks (w = W gives 600 x 300, taller than the container). Exit 0 = the good
// case green and the mutant caught by name.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { useFit } from "@/lib/useFit";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

function Fitted(props) {
  const f = useFit(props.aspect);
  return h("div", {
    ref: f.ref,
    id: props.id,
    style: { width: props.width + "px", height: props.height + "px" },
    "data-box": f.box.w + "x" + f.box.h,
    "data-viewport": f.viewport.width + "x" + f.viewport.height,
  });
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
  flushSync(() =>
    root.render(
      h("div", null,
        h(Fitted, { id: "wide", aspect: 2, width: 600, height: 200 }),
        h(Fitted, { id: "tall", aspect: 2, width: 300, height: 600 })
      )
    )
  );
  await settle();

  const wide = document.getElementById("wide");
  const tall = document.getElementById("tall");
  const wideBox = wide ? wide.getAttribute("data-box") : "no container";
  const wideVp = wide ? wide.getAttribute("data-viewport") : "no container";
  const tallBox = tall ? tall.getAttribute("data-box") : "no container";

  check("a wide container (600x200) fits a 2:1 box of 400x200", wideBox === "400x200", "box " + wideBox);
  check("the wide container's own size is measured as 600x200", wideVp === "600x200", "viewport " + wideVp);
  check("a tall container (300x600) fits a 2:1 box of 300x150", tallBox === "300x150", "box " + tallBox);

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
    key: "fit-width-ignores-aspect",
    label: "the fit box takes the container's full width (the height limit is ignored)",
    fileEnd: "src/lib/useFit.ts",
    from: "const w = Math.min(W, H * aspect);",
    to: "const w = W;",
    expect: "a wide container (600x200) fits a 2:1 box of 400x200",
  },
];

const code = await runBred({ name: "use_fit", entry, mutants });
process.exit(code);
