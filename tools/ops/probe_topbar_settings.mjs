// Feature gap (the top bar and its Studio Settings popover): components/shell/TopBar.tsx had no mounted probe. Its header says
// the popover owns the persisted generation defaults (steps, guidance) that the inspector reads at generate time, so a break
// here changes what a job is generated with and nothing on screen says so. What was not pinned: that the sliders write the
// settings store, that the popover closes on Escape and on a press outside it, that the Skip Steps switch is withheld while no
// family publishes a cache, and that the Inspector button toggles the inspector and not the sidebar.
//   components/shell/TopBar.tsx   the Steps and Guidance SliderRows (onChange -> setSteps / setCfgScale); the popover's open
//                                 state (aria-expanded, role=dialog); Escape and pointerdown-outside close it (window listeners
//                                 attached in an effect); the Skip Steps radiogroup is shown only when stepCacheControl offers
//                                 it; the Inspector button -> toggle("inspector")
//
//   node tools/ops/probe_topbar_settings.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs). The real TopBar is mounted (its children are real: EngineStatusPill, PhoneAccess,
// HardwareSettings, ThemeToggle). Every fetch is refused by the probe's stub. Slider values are set through the input's own value
// setter and an input event, the way a drag arrives; the store is read back. The settings and shell stores are persisted in the
// Chrome profile, so the probe resets them to known values before it checks anything. The popover's effects and the window
// listeners attach in a later task, so the probe yields to the task queue after each open and close (no timer, no observer).
// Not covered: the Skip Steps switch when a family publishes a cache (the probe runs with none published), the readout text for
// each value, and the sidebar toggle in the un-docked layout. Exit 0 = the good case green and both mutants caught.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { TopBar } from "@/components/shell/TopBar";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useShellStore } from "@/store/useShellStore";
import { useShellMode } from "@/lib/useShell";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

const errs = [];
console.error = (...a) => errs.push(a.map((x) => String(x && x.message ? x.message : x)).join(" ").slice(0, 240));
const stubObserver = class { observe() {} unobserve() {} disconnect() {} };
if (!window.ResizeObserver) window.ResizeObserver = stubObserver;
if (!window.IntersectionObserver) window.IntersectionObserver = stubObserver;
window.fetch = async () => { throw new TypeError("no gateway in this probe: refused"); };
window.matchMedia = () => ({ matches: false, media: "", addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {} });

// one task of the event loop, five times: lets React's passive effects and the scheduled re-render land
function settle() {
  let n = 0;
  return new Promise((res) => {
    const step = () => {
      n += 1;
      if (n >= 5) return res();
      const channel = new MessageChannel();
      channel.port1.onmessage = () => { channel.port1.close(); step(); };
      channel.port2.postMessage(null);
    };
    step();
  });
}

function setRange(el, value) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
  setter.call(el, String(value));
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

let lastMode = null;
function ModeReader() {
  lastMode = useShellMode();
  return null;
}

async function main() {
  useSettingsStore.getState().setSteps(null);
  useSettingsStore.getState().setCfgScale(null);
  useShellStore.setState({ sidebarOpen: true, inspectorOpen: true, drawer: null });

  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(React.Fragment, null, h(TopBar), h(ModeReader))));

  const settingsBtn = div.querySelector('button[title="Studio Settings"]');
  check("the top bar has the Studio Settings button, closed at first", !!settingsBtn && settingsBtn.getAttribute("aria-expanded") === "false", settingsBtn ? settingsBtn.getAttribute("aria-expanded") : "no button");

  flushSync(() => settingsBtn.click());
  await settle();
  const dlg = () => document.querySelector('[role="dialog"][aria-label="Studio settings"]');
  check("the settings button opens the Studio settings dialog", !!dlg() && settingsBtn.getAttribute("aria-expanded") === "true", dlg() ? "open" : "no dialog");

  const steps = dlg() && dlg().querySelector('input[aria-label="Steps"]');
  const guidance = dlg() && dlg().querySelector('input[aria-label="Guidance"]');
  if (steps) setRange(steps, 12);
  check("the Steps slider writes the step count to the settings store", useSettingsStore.getState().steps === 12, "steps=" + useSettingsStore.getState().steps);
  if (guidance) setRange(guidance, 7.5);
  check("the Guidance slider writes the guidance to the settings store", useSettingsStore.getState().cfgScale === 7.5, "cfgScale=" + useSettingsStore.getState().cfgScale);

  check("no Skip Steps switch is offered while no family publishes a cache (the note takes its place)", !!dlg() && dlg().querySelector('[role="radiogroup"][aria-label="Skip Steps"]') === null, "radiogroup present=" + (!!dlg() && !!dlg().querySelector('[role="radiogroup"][aria-label="Skip Steps"]')));

  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  await settle();
  check("Escape closes the settings popover", !dlg() && settingsBtn.getAttribute("aria-expanded") === "false", dlg() ? "still open" : "closed");

  flushSync(() => settingsBtn.click());
  await settle();
  check("the popover reopens on the next press of the settings button", !!dlg(), dlg() ? "open" : "no dialog");
  document.body.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
  await settle();
  check("a press outside the popover closes it", !dlg(), dlg() ? "still open" : "closed");

  // the mode the toggle sets (useShellMode, what the button shows in aria-pressed), not the store
  const m0 = lastMode;
  const inspectorBtn = div.querySelector('button[aria-label="Inspector"]');
  flushSync(() => inspectorBtn.click());
  const m1 = lastMode;
  const inspectorMoved = m1.inspector !== m0.inspector;
  const sidebarMoved = m1.sidebar !== m0.sidebar;
  check("the Inspector button toggles the inspector, not the sidebar", inspectorMoved && !sidebarMoved, "inspector " + m0.inspector + "->" + m1.inspector + ", sidebar " + m0.sidebar + "->" + m1.sidebar);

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
    key: "steps-slider-dead",
    label: "the Steps slider no longer writes to the settings store",
    fileEnd: "src/components/shell/TopBar.tsx",
    from: "onChange={setSteps}",
    to: "onChange={() => undefined}",
    expect: "the Steps slider writes the step count to the settings store",
  },
  {
    key: "inspector-button-toggles-sidebar",
    label: "the Inspector button toggles the sidebar",
    fileEnd: "src/components/shell/TopBar.tsx",
    from: 'onClick={() => toggle("inspector")}',
    to: 'onClick={() => toggle("sidebar")}',
    expect: "the Inspector button toggles the inspector, not the sidebar",
  },
];

const code = await runBred({ name: "topbar_settings", entry, mutants });
process.exit(code);
