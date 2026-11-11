// Feature gap (the Hardware console, the docked telemetry panel): components/hud/HardwareHUD.tsx was never mounted by a probe.
// probe_attention_telemetry_ui.mjs and probe_core_phase_status.mjs read its source for two strings, but not the console a person looks at:
// that the spill badge reads 0.0 MB SHARED (WDDM SAFE) at zero and names a spill above zero, that the connection chip reads LIVE, SYNC,
// OFFLINE or FAULT with the store's state, that the placeholder says awaiting packets only when the link is open, that the step line reads
// the step and the total, that the job's phase is named (DENOISING, not a generic label), that GPU temperature turns crimson above 90 C, that
// the sparkline says awaiting step history until it has two samples, and that the footer names the job (or "no job").
//   components/hud/HardwareHUD.tsx   SharedMemoryBadge (spill = sharedMb > 0); CONNECTION_META; STATUS_META; tempClass (> 90 crimson);
//                                    the "Awaiting telemetry packets" / "Telemetry offline" placeholder; STEP {step}/{total}; IterationSparkline
//
//   node tools/ops/probe_hardware_hud_ui.mjs
//
// Headless Chrome (tools/ops/bred_harness.mjs). The console is mounted with flushSync; its stores (connection, telemetry, stepTimes, engine
// metrics) are set directly. Effects are awaited by yielding through a MessageChannel (the passive effects of the job-progress hooks). No
// virtual timer is waited on: the checks read the rendered text and classes. Not covered: the animation, the spark path's exact geometry,
// the thermometer and the TFLOPS gauge themselves (their own components). Exit 0 = the good case green and both mutants caught.
import { runBred } from "./bred_harness.mjs";

const entry = `
import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { HardwareHUD } from "@/components/hud/HardwareHUD";
import { useZethusStore } from "@/store/useZethusStore";
import { useEngineStore } from "@/store/useEngineStore";
import { submitClock } from "@/lib/jobClock";
import { useJobProgress } from "@/lib/useLongJob";
import { barFraction, phaseLine } from "@/lib/longJob";

const h = React.createElement;
const results = [];
const check = (name, ok, detail) => results.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

const errs = [];
console.error = (...a) => errs.push(a.map((x) => String(x && x.message ? x.message : x)).join(" ").slice(0, 240));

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

function packet(over) {
  return Object.assign({
    job_id: "job-hud", status: "denoising", phase: "denoising", pass_no: 1, step: 4, total_steps: 10,
    cu_occupancy_pct: 62, gpu_temp_c: 60, step_time_s: 1.25, eta_s: 9, teacache_skipped: 0,
  }, over);
}

let lastJP = null;
let lastSample = null;
let lastRunning = false;
// the hook under test, fed the packet the way the HUD feeds it (same keys, same sample), so its state is read, not inferred
function JobReader() {
  const t = useZethusStore((s) => s.telemetry);
  const sample = t ? { status: t.status, phase: t.phase, passNo: t.pass_no, step: t.step, totalSteps: t.total_steps } : null;
  lastJP = useJobProgress(t ? t.job_id : null, sample);
  lastSample = sample;
  lastRunning = t !== null && (t.status === "denoising" || t.status === "loading" || t.status === "decoding_vae");
  return null;
}

async function main() {
  flushSync(() => {
    useZethusStore.setState({ connection: "open", telemetry: null, stepTimes: [], teacacheSkips: 0 });
    useEngineStore.setState({ metrics: Object.assign({}, useEngineStore.getState().metrics, { vram_allocated_mb: 0, vram_shared_mb: 0, tflops: 0 }) });
  });

  const div = document.createElement("div");
  document.body.appendChild(div);
  const root = createRoot(div);
  flushSync(() => root.render(h(React.Fragment, null, h(HardwareHUD), h(JobReader))));
  await settle();

  const text = () => div.textContent;
  const shield = () => div.querySelector('[role="status"]');
  const conn = () => div.querySelector(".rounded-full.border");

  check("with the link open and no packet yet, the console says awaiting telemetry packets", text().indexOf("Awaiting telemetry packets") >= 0, "");
  check("the connection chip reads LIVE on an open link", text().indexOf("LIVE") >= 0, "");

  flushSync(() => useZethusStore.setState({ connection: "closed" }));
  await settle();
  check("a closed link reads OFFLINE and the placeholder says telemetry offline", text().indexOf("OFFLINE") >= 0 && text().indexOf("Telemetry offline") >= 0, "");
  flushSync(() => useZethusStore.setState({ connection: "error" }));
  await settle();
  check("an error on the link reads FAULT", text().indexOf("FAULT") >= 0, "");
  flushSync(() => useZethusStore.setState({ connection: "open" }));
  await settle();

  flushSync(() => useZethusStore.setState({ telemetry: packet({}) }));
  await settle();
  check("a packet replaces the placeholder with the metrics", text().indexOf("Awaiting telemetry packets") < 0 && text().indexOf("STEP 4/10") >= 0, "step line: " + (text().match(/STEP[^\\n]{0,24}/) || ["none"])[0]);
  check("the job's phase is named DENOISING, not a generic label", text().indexOf("DENOISING") >= 0, "");
  check("the footer names the job", text().indexOf("job-hud") >= 0, "");
  // the bar and the phase come from the hook's state (the same hook, fed the same packet), not from this pass
  const stepSpan = () => Array.from(div.querySelectorAll("span")).find((s) => /^STEP /.test(s.textContent));
  const hookBar = () => {
    const box = stepSpan() && stepSpan().parentElement && stepSpan().parentElement.parentElement;
    const bar = box && box.querySelector(".h-full");
    return bar ? parseFloat(bar.style.width) : NaN;
  };
  const expectedBar = () => barFraction(lastJP, lastRunning) * 100;
  const expectedPhase = () => phaseLine(lastJP, lastSample);
  check("the bar's width is the hook's job progress (the state, not the pass)", Math.abs(hookBar() - expectedBar()) < 0.5, "bar " + hookBar() + " vs hook " + expectedBar());
  check("with zero shared memory the badge reads 0.0 MB SHARED (WDDM SAFE)", shield() && shield().textContent.indexOf("0.0 MB SHARED (WDDM SAFE)") >= 0, shield() ? shield().textContent : "no badge");
  check("with zero shared memory the badge does not pulse", shield() && shield().className.indexOf("animate-pulse") < 0, "");

  flushSync(() => useEngineStore.setState({ metrics: Object.assign({}, useEngineStore.getState().metrics, { vram_shared_mb: 512 }) }));
  await settle();
  check("a shared reading above zero is named a WDDM spill and pulses", shield() && shield().textContent.indexOf("WDDM SPILL DETECTED") >= 0 && shield().className.indexOf("animate-pulse") >= 0, shield() ? shield().textContent : "no badge");

  flushSync(() => useEngineStore.setState({ metrics: Object.assign({}, useEngineStore.getState().metrics, { vram_shared_mb: 0 }) }));
  flushSync(() => useZethusStore.setState({ telemetry: packet({ gpu_temp_c: 95 }) }));
  await settle();
  const temp = Array.from(div.querySelectorAll("span")).find((s) => /95°C$/.test(s.textContent));
  check("a GPU at 95 C reads in crimson", temp !== undefined && temp.className.indexOf("text-telemetry-crimson") >= 0, temp ? temp.className : "no temperature");

  flushSync(() => useZethusStore.setState({ telemetry: packet({ gpu_temp_c: 60 }) }));
  await settle();
  const cool = Array.from(div.querySelectorAll("span")).find((s) => /60°C$/.test(s.textContent));
  check("a GPU at 60 C reads in the safe colour, not crimson", cool !== undefined && cool.className.indexOf("text-telemetry-crimson") < 0, cool ? cool.className : "no temperature");

  check("with no step times the sparkline says awaiting step history", text().indexOf("AWAITING STEP HISTORY") >= 0, "");
  flushSync(() => useZethusStore.setState({ stepTimes: [1.2, 1.1, 1.3] }));
  await settle();
  check("with three step times the sparkline draws a line", div.querySelector("svg polyline") !== null && text().indexOf("AWAITING STEP HISTORY") < 0, "");

  flushSync(() => useZethusStore.setState({ telemetry: packet({ step: 10, total_steps: 10, pass_no: 1 }) }));
  await settle();
  // the reducer's high-water rule: a repeat packet with a lower step inside the same pass does not move the bar back
  const beforeRepeat = lastJP.fraction;
  check("the bar reads the whole of pass 1 once its last step is in (the reducer's value, not only its direction)", Math.abs(beforeRepeat - 1) < 1e-9, "fraction " + beforeRepeat);
  flushSync(() => useZethusStore.setState({ telemetry: packet({ step: 6, total_steps: 10, pass_no: 1 }) }));
  await settle();
  check("a repeat packet with a lower step in the same pass does not move the bar backwards (the reducer's high-water)", lastJP.fraction >= beforeRepeat - 1e-9, "fraction before " + beforeRepeat + " after " + lastJP.fraction);
  flushSync(() => useZethusStore.setState({ telemetry: packet({ step: 2, total_steps: 10, pass_no: 2 }) }));
  await settle();
  check("at the pass boundary the reducer lands on the whole job, 12 of 20 (the boundary may fall; it may not hold)", Math.abs(lastJP.fraction - 12 / 20) < 1e-9, "fraction " + lastJP.fraction);
  check("on a second pass the bar stays on the whole job (the hook's state), not this pass's 2 of 10", Math.abs(hookBar() - expectedBar()) < 0.5 && Math.abs(hookBar() - 20) > 0.5, "bar " + hookBar() + " hook " + expectedBar());
  check("on a second pass the step line names the pass and its step (the hook's phase)", expectedPhase() !== null && !!stepSpan() && stepSpan().textContent.indexOf(expectedPhase()) >= 0, "hook phase " + expectedPhase() + " / step line " + (stepSpan() ? stepSpan().textContent : "none"));
  // useLongJob: the phase suffix (pass 2 names its phase beside the step) and the elapsed label (the job has run about 65 s).
  flushSync(() => useZethusStore.setState({ telemetry: packet({ pass_no: 2, phase: "Stage 2", step: 3, total_steps: 8 }) }));
  await settle();
  check("on a second pass the phase is named beside the step (Stage 2, STEP 3/8)", text().indexOf("Stage 2") >= 0 && text().indexOf("STEP 3/8") >= 0, "step line: " + (text().match(/STEP[^\\n]{0,24}/) || ["none"])[0]);
  flushSync(() => useZethusStore.setState({ jobClock: submitClock(Date.now() - 65000) }));
  await settle();
  const clockEl = div.querySelector("[data-job-elapsed]");
  const elapsedValue = clockEl ? Number(clockEl.getAttribute("data-job-elapsed")) : NaN;
  check("the elapsed reading is the job's running time (about 65 s, not zero)", elapsedValue >= 60 && elapsedValue <= 75, "data-job-elapsed " + elapsedValue);
  check("the elapsed label reads ELAPSED 1:0x beside the ETA", text().indexOf("ELAPSED 1:0") >= 0, "");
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
    key: "phase-suffix-idle",
    label: "the job-progress hook returns idle: no pass is named on a second pass",
    fileEnd: "src/lib/useLongJob.ts",
    from: "return state.jobKey === jobKey ? state : JOB_PROGRESS_IDLE;",
    to: "return JOB_PROGRESS_IDLE;",
    expect: "on a second pass the phase is named beside the step (Stage 2, STEP 3/8)",
  },
  {
    key: "elapsed-label-blank",
    label: "the elapsed hook blanks its label and zeroes its reading",
    fileEnd: "src/lib/useLongJob.ts",
    from: "return { label: elapsedLabel(clock, now), elapsedS: elapsedSeconds(clock, now) };",
    to: "return { label: \"\", elapsedS: 0 };",
    expect: "the elapsed reading is the job's running time (about 65 s, not zero)",
  },
  {
    key: "reducer-high-water-dropped",
    label: "the job reducer moves the bar back on a repeat packet (advanceJobProgress's high-water dropped)",
    fileEnd: "src/lib/longJob.ts",
    from: "const shown = newPass ? fraction : Math.max(current.fraction, fraction);",
    to: "const shown = fraction;",
    expect: "a repeat packet with a lower step in the same pass does not move the bar backwards (the reducer's high-water)",
  },
  {
    key: "reducer-max-turned-min",
    label: "the reducer takes the lower of the two readings on a repeat packet (Math.max turned into Math.min)",
    fileEnd: "src/lib/longJob.ts",
    from: "const shown = newPass ? fraction : Math.max(current.fraction, fraction);",
    to: "const shown = newPass ? fraction : Math.min(current.fraction, fraction);",
    expect: "the bar reads the whole of pass 1 once its last step is in (the reducer's value, not only its direction)",
  },
  {
    key: "reducer-new-pass-exemption-dropped",
    label: "the new-pass exemption is dropped: a pass boundary holds the bar instead of letting it fall",
    fileEnd: "src/lib/longJob.ts",
    from: "const shown = newPass ? fraction : Math.max(current.fraction, fraction);",
    to: "const shown = Math.max(current.fraction, fraction);",
    expect: "at the pass boundary the reducer lands on the whole job, 12 of 20 (the boundary may fall; it may not hold)",
  },
  {
    key: "bar-per-pass",
    label: "the bar follows this pass, not the whole job",
    fileEnd: "src/components/hud/HardwareHUD.tsx",
    from: "const progressPct = barFraction(jobProgress, running) * 100;",
    to: "const progressPct = telemetry && telemetry.total_steps > 0 ? (telemetry.step / telemetry.total_steps) * 100 : 0;",
    expect: "on a second pass the bar stays on the whole job (the hook's state), not this pass's 2 of 10",
  },
  {
    key: "phase-dropped",
    label: "the step line names no phase",
    fileEnd: "src/components/hud/HardwareHUD.tsx",
    from: '{jobPhase !== null ? ` · ${jobPhase}` : ""}',
    to: '{""}',
    expect: "on a second pass the step line names the pass and its step (the hook's phase)",
  },
  {
    key: "spill-threshold-raised",
    label: "a shared reading of 512 MB is no longer named a spill",
    fileEnd: "src/components/hud/HardwareHUD.tsx",
    from: "const spill = sharedMb > 0;",
    to: "const spill = sharedMb > 1000;",
    expect: "a shared reading above zero is named a WDDM spill and pulses",
  },
  {
    key: "crimson-threshold-raised",
    label: "a GPU at 95 C is no longer crimson",
    fileEnd: "src/components/hud/HardwareHUD.tsx",
    from: 'if (c > 90) return "text-telemetry-crimson";',
    to: 'if (c > 990) return "text-telemetry-crimson";',
    expect: "a GPU at 95 C reads in crimson",
  },
];

const code = await runBred({ name: "hardware_hud_ui", entry, mutants });
process.exit(code);
