// Feature gap (the style chips the inspector shows): components/inspector/StyleMatrix.tsx was never mounted by a probe. probe_style_matrix.mjs
// pins the store (toggleStyle, clearStyles) and the prompt composer, but not the row a person presses: that a chip press turns its
// preset on and shows it pressed, that the note names exactly what the chip adds, that a second chip stacks with the first, that a
// press turns it off again, that None clears the whole row and is disabled when nothing is on, and that no press writes into the
// prompt field (the header says the chips never write into it).
//   components/inspector/StyleMatrix.tsx   onClick toggleStyle(preset.id); aria-pressed; the "N on" count; the note ("Adds: ..." or the
//                                          no-preset line); onClick clearStyles on None, disabled while nothing is on
//
//   node tools/ops/probe_style_matrix_ui.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs). A pure render: the matrix is mounted with flushSync and the chips are pressed with
// their own click handlers; the store is read back. The composer store is persisted in the Chrome profile, so the probe resets it to
// a known state first. No timer and no wait: a broken row fails a named check. Not covered: the hover hint text (title), the layout of
// the chips on screen, and the store's persistence across a reload. Exit 0 = the good case green and both mutants caught.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { StyleMatrix } from "@/components/inspector/StyleMatrix";
import { STYLE_PRESETS, stylePromptTokens } from "@/lib/stylePresets";
import { useComposerStore } from "@/store/useComposerStore";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

const errs = [];
console.error = (...a) => errs.push(a.map((x) => String(x && x.message ? x.message : x)).join(" ").slice(0, 240));

const EMPTY_NOTE = "No preset. A chip adds its look to the prompt; your text stays as typed.";
const TYPED = "a fox at dusk";

function main() {
  useComposerStore.setState({ styleIds: [], prompt: TYPED });

  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(StyleMatrix)));

  const chips = () => Array.from(div.querySelectorAll("button.style-chip"));
  const chipFor = (label) => chips().find((b) => b.textContent === label);
  const none = () => chips().find((b) => b.textContent === "None");
  const count = () => div.querySelector(".style-count").textContent;
  const note = () => div.querySelector(".style-note").textContent;
  const ids = () => useComposerStore.getState().styleIds;
  const [P0, P1] = [STYLE_PRESETS[0], STYLE_PRESETS[1]];

  check("the matrix shows one chip per preset, plus None", chips().length === STYLE_PRESETS.length + 1, "chips " + chips().length);
  check("with nothing on, the count reads off and the note says no preset is on", count() === "off" && note() === EMPTY_NOTE, count() + " / " + note());

  flushSync(() => chipFor(P0.label).click());
  check("a chip press turns the preset on: stored, pressed, counted", ids().length === 1 && ids()[0] === P0.id && chipFor(P0.label).getAttribute("aria-pressed") === "true" && count() === "1 on", "ids=" + ids().join(",") + " pressed=" + chipFor(P0.label).getAttribute("aria-pressed") + " count=" + count());
  check("the note names exactly what the chip adds", note() === "Adds: " + stylePromptTokens([P0.id]), note());
  check("the chips never write into the prompt field", useComposerStore.getState().prompt === TYPED, useComposerStore.getState().prompt);

  flushSync(() => chipFor(P1.label).click());
  check("a second chip stacks with the first", ids().length === 2 && ids()[0] === P0.id && ids()[1] === P1.id, "ids=" + ids().join(","));

  flushSync(() => chipFor(P0.label).click());
  check("pressing a chip again turns it off", ids().length === 1 && ids()[0] === P1.id && chipFor(P0.label).getAttribute("aria-pressed") === "false", "ids=" + ids().join(","));

  flushSync(() => none().click());
  check("None clears every chip, shows off, and is disabled while nothing is on", ids().length === 0 && count() === "off" && none().disabled === true && note() === EMPTY_NOTE, "ids=" + ids().join(",") + " disabled=" + none().disabled);
  check("the prompt field is still exactly what was typed after None", useComposerStore.getState().prompt === TYPED, useComposerStore.getState().prompt);

  flushSync(() => root.unmount());
  div.remove();
  // the composer store persists under zethus-composer on file://, shared by every probe in this Chrome profile: leave no chip behind
  try { window.localStorage.removeItem("zethus-composer"); } catch (e) {}

  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
}
try {
  main();
} catch (err) {
  results.push({ name: "page ran to the end", ok: false, detail: String(err && err.stack) });
  const s = document.createElement("script");
  s.type = "application/json";
  s.id = "bred-result";
  s.textContent = JSON.stringify(results).split("<").join("\\u003c");
  document.body.appendChild(s);
}
`;

const mutants = [
  {
    key: "chip-press-dead",
    label: "a chip press no longer toggles its preset",
    fileEnd: "src/components/inspector/StyleMatrix.tsx",
    from: "onClick={() => toggleStyle(preset.id)}",
    to: "onClick={() => undefined}",
    expect: "a chip press turns the preset on: stored, pressed, counted",
  },
  {
    key: "none-clears-nothing",
    label: "the None chip clears nothing",
    fileEnd: "src/components/inspector/StyleMatrix.tsx",
    from: "onClick={clearStyles}",
    to: "onClick={() => undefined}",
    expect: "None clears every chip, shows off, and is disabled while nothing is on",
  },
];

const code = await runBred({ name: "style_matrix_ui", entry, mutants });
process.exit(code);
