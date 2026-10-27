// CPU-only probe for the session lifecycle (BOARD Z-041):
//   frontend/src/lib/sessions.ts            titles, what survives a reload, how stored data is read back, ages
//   frontend/src/lib/debouncedStorage.ts    one write for a burst of changes
//   frontend/src/lib/promptFocus.ts         the cursor goes into the prompt, now or when the field mounts
//   frontend/src/store/useStudioStore.ts    "+ New", open, rename, delete, a render landing in another session,
//                                           the stored copy and its reload
// It also holds the composer's and the settings' side of "+ New" (prompt, negative prompt, reference still;
// model, aspect, tier, clip length and steps stay). Nothing here draws: the sidebar, the top bar and the
// stage need a browser and are checked in the real UI (outputs/receipts/ui/z041_*.png).
//
//   node tools/ops/probe_sessions.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND) : path.join(root, "frontend");
const require = createRequire(path.join(root, "frontend", "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });

let failures = 0;
let passes = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);
const same = (a, b) => show(a) === show(b);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// A clock the probe moves by hand: timers set while it is installed fire, in order, when `advance` passes them.
// Nothing may await a real timer (`sleep`) while it is installed.
function fakeClock() {
  const real = { setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout };
  const timers = new Map();
  let now = 0;
  let next = 0;
  globalThis.setTimeout = (fn, ms = 0) => {
    next += 1;
    timers.set(next, { at: now + ms, fn });
    return next;
  };
  globalThis.clearTimeout = (id) => void timers.delete(id);
  return {
    advance(ms) {
      const end = now + ms;
      for (;;) {
        let due = null;
        for (const [id, timer] of timers) if (timer.at <= end && (due === null || timer.at < due.timer.at)) due = { id, timer };
        if (due === null) break;
        timers.delete(due.id);
        now = due.timer.at;
        due.timer.fn();
      }
      now = end;
    },
    restore() {
      globalThis.setTimeout = real.setTimeout;
      globalThis.clearTimeout = real.clearTimeout;
    },
  };
}

// ---- the browser's storage, as far as the studio uses it ---------------------------------------------------
function makeStorage() {
  const map = new Map();
  const log = { sets: 0 };
  return {
    map,
    log,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => {
      log.sets += 1;
      map.set(key, String(value));
    },
    removeItem: (key) => void map.delete(key),
  };
}

// one bundle file per process, so probes running side by side (the mutation runner) never share one
const out = path.join(tempDir, `sessionsProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

async function load(storage) {
  globalThis.localStorage = storage;
  await esbuild.build({
    stdin: {
      contents: [
        'export * from "@/lib/sessions";',
        'export * from "@/lib/promptFocus";',
        'export * from "@/lib/debouncedStorage";',
        'export { useStudioStore, newStudioItemId, randomSeed } from "@/store/useStudioStore";',
        'export { useComposerStore } from "@/store/useComposerStore";',
        'export { useSettingsStore } from "@/store/useSettingsStore";',
        'export { useModelStore } from "@/store/useModelStore";',
      ].join("\n"),
      resolveDir: path.join(frontend, "src"),
      loader: "ts",
    },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(frontend, "src") },
    // packages are looked up in the real frontend even when the sources are a copy (the mutation runner)
    nodePaths: [path.join(root, "frontend", "node_modules")],
    outfile: out,
    logLevel: "silent",
  });
  const loaded = await import(pathToFileURL(out).href + `?t=${Date.now()}${Math.random()}`);
  // A store writes itself back once it has read its storage; let that write land in this storage before the
  // next load swaps the global (the debounced write goes to whichever storage is current when it fires).
  await sleep(450);
  return loaded;
}

const firstStorage = makeStorage();
const m = await load(firstStorage);
const {
  isDurableUrl, sessionTitle, cleanName, liveSession, saveSession, itemForStorage, sessionForStorage, fitBudget, toStored,
  isStoredItem, readSession, readStored, relativeAge, isRendering, newSessionId,
  MAX_SAVED_SESSIONS, MAX_STORED_CHARS, TITLE_MAX, NAME_MAX, INTERRUPTED_NOTE, NEVER_STARTED_NOTE,
  bindPromptField, bindPromptOpener, focusPrompt, hasPromptField, debouncedStorage,
  useStudioStore, useComposerStore, useSettingsStore, useModelStore,
} = m;

const item = (over = {}) => ({
  id: "studio_a", type: "image", url: "/outputs/videos/a.png", thumbnailUrl: "", prompt: "a fox in snow", seed: 7,
  aspectRatio: "16:9", status: "completed", ...over,
});
const session = (id, over = {}) => ({
  id, name: "", createdAt: 1000, updatedAt: 2000, items: [item({ id: `${id}_i1` })], activeItemId: `${id}_i1`, ...over,
});

// -- 1. limits ------------------------------------------------------------------------------------------------
console.log("\n# limits");
check("60 saved sessions, 3 million stored characters, 38 title characters, 60 name characters",
  MAX_SAVED_SESSIONS === 60 && MAX_STORED_CHARS === 3_000_000 && TITLE_MAX === 38 && NAME_MAX === 60,
  show([MAX_SAVED_SESSIONS, MAX_STORED_CHARS, TITLE_MAX, NAME_MAX]));

// -- 2. which addresses survive a reload ----------------------------------------------------------------------------
console.log("\n# durable addresses");
for (const [url, want] of [
  ["/outputs/videos/a.png", true], ["/api/v1/outputs/file/a.png", true], ["http://127.0.0.1:31100/outputs/a.png", true],
  ["https://example.com/a.png", true], ["HTTP://EXAMPLE.COM/a.png", true],
  ["blob:http://localhost:31101/2f1c", false], ["data:image/png;base64,AAAA", false], ["", false], ["//cdn.example/a.png", false],
  ["outputs/a.png", false], ["ftp://x/a.png", false], [undefined, false], [null, false], [5, false],
]) check(`isDurableUrl(${show(url)}) = ${want}`, isDurableUrl(url) === want);

// -- 3. titles and names -----------------------------------------------------------------------------------------------
console.log("\n# titles and names");
check("a name wins over the prompt", sessionTitle({ name: "Fox study", items: [item()] }) === "Fox study");
check("a name is trimmed", sessionTitle({ name: "  Fox study  ", items: [] }) === "Fox study");
check("a blank name falls back to the first prompt", sessionTitle({ name: "   ", items: [item({ prompt: "a red door" })] }) === "a red door");
check("no shots: New project", sessionTitle({ name: "", items: [] }) === "New project");
check("shots with no prompt: Untitled shot", sessionTitle({ name: "", items: [item({ prompt: "" }), item({ prompt: "  " })] }) === "Untitled shot");
check("the first non-empty prompt names it", sessionTitle({ name: "", items: [item({ prompt: "" }), item({ prompt: "second", id: "b" }), item({ prompt: "third", id: "c" })] }) === "second");
check("whitespace in a prompt is folded", sessionTitle({ name: "", items: [item({ prompt: "a  fox\n\tin   snow" })] }) === "a fox in snow");
const p38 = "x".repeat(38);
check("a 38-character prompt is kept whole", sessionTitle({ name: "", items: [item({ prompt: p38 })] }) === p38);
check("a 39-character prompt is cut to 37 plus an ellipsis", sessionTitle({ name: "", items: [item({ prompt: "x".repeat(39) })] }) === `${"x".repeat(37)}…`);
check("the cut does not leave a space before the ellipsis", sessionTitle({ name: "", items: [item({ prompt: `${"x".repeat(36)} ${"y".repeat(10)}` })] }) === `${"x".repeat(36)}…`);
check("cleanName folds whitespace and trims", cleanName("  a \n b\t c  ") === "a b c");
check("cleanName cuts to 60", cleanName("n".repeat(80)) === "n".repeat(60));
check("cleanName leaves no trailing space after the cut", cleanName(`${"n".repeat(59)} tail`) === "n".repeat(59));
check("cleanName of blanks is empty", cleanName(" \n ") === "");

// -- 4. one shot as it is kept for the next load ----------------------------------------------------------------
console.log("\n# a shot as kept for a reload");
{
  const done = itemForStorage(item({ thumbnailUrl: "blob:x", step: 8, totalSteps: 8, failure: "old", inpaint: { baseUrl: "data:a", maskPng: "data:b" } }));
  check("a finished shot with a served file is kept", done !== null && done.status === "completed" && done.url === "/outputs/videos/a.png");
  check("its blob thumbnail becomes the file itself", done !== null && done.thumbnailUrl === "/outputs/videos/a.png", show(done));
  check("progress, failure and the repaint's data are dropped", done !== null && !("step" in done) && !("totalSteps" in done) && !("failure" in done) && !("inpaint" in done), show(done));
  const keptThumb = itemForStorage(item({ thumbnailUrl: "/outputs/videos/thumb.png" }));
  check("a served thumbnail is kept as it is", keptThumb !== null && keptThumb.thumbnailUrl === "/outputs/videos/thumb.png");
  check("a finished shot in a blob address is dropped (an import dies with the page)", itemForStorage(item({ url: "blob:http://localhost/1" })) === null);
  check("a finished shot in a data address is dropped", itemForStorage(item({ url: "data:image/png;base64,AAAA" })) === null);
  check("a finished shot with no address is dropped", itemForStorage(item({ url: "" })) === null);

  const rendering = itemForStorage(item({ status: "generating", url: "", thumbnailUrl: "blob:t", step: 3, totalSteps: 8 }));
  check("a shot still rendering comes back failed, with the reason", rendering !== null && rendering.status === "error" && rendering.failure === INTERRUPTED_NOTE, show(rendering));
  check("…without progress and without a dead address", rendering !== null && !("step" in rendering) && !("totalSteps" in rendering) && rendering.url === "" && rendering.thumbnailUrl === "", show(rendering));
  const servedThumb = itemForStorage(item({ status: "generating", url: "", thumbnailUrl: "/outputs/videos/p.png" }));
  check("…a served thumbnail stays", servedThumb !== null && servedThumb.thumbnailUrl === "/outputs/videos/p.png");
  const regen = itemForStorage(item({ status: "generating", thumbnailUrl: "/outputs/videos/a.png", step: 2, totalSteps: 8 }));
  check("a Regenerate cut short returns as its previous picture", regen !== null && regen.status === "completed" && regen.url === "/outputs/videos/a.png" && !("step" in regen) && !("failure" in regen), show(regen));
  const idle = itemForStorage(item({ status: "idle", url: "", thumbnailUrl: "" }));
  check("a shot that was never started comes back failed, with that reason", idle !== null && idle.status === "error" && idle.failure === NEVER_STARTED_NOTE, show(idle));
  const idleWithFile = itemForStorage(item({ status: "idle" }));
  check("an idle shot that has a served picture returns as that picture", idleWithFile !== null && idleWithFile.status === "completed");
  const failed = itemForStorage(item({ status: "error", url: "", failure: "The gateway said no." }));
  check("a failed shot stays failed and keeps the gateway's words", failed !== null && failed.status === "error" && failed.failure === "The gateway said no.", show(failed));
  const stopped = itemForStorage(item({ status: "cancelled", url: "", thumbnailUrl: "", step: 3, totalSteps: 8, failure: "old" }));
  check("a shot stopped on purpose comes back stopped, not failed (a stop is not a failure)",
    stopped !== null && stopped.status === "cancelled" && !("failure" in stopped) && !("step" in stopped), show(stopped));
  const stoppedOnPicture = itemForStorage(item({ status: "cancelled", url: "/outputs/videos/a.png", thumbnailUrl: "/outputs/videos/a.png" }));
  check("…and a stop on a Regenerate keeps the picture it was replacing",
    stoppedOnPicture !== null && stoppedOnPicture.status === "cancelled" && stoppedOnPicture.url === "/outputs/videos/a.png", show(stoppedOnPicture));
  const failedNoWords = itemForStorage(item({ status: "error", url: "" }));
  check("a failed shot without words gets none made up", failedNoWords !== null && !("failure" in failedNoWords), show(failedNoWords));
  const failedKeeps = itemForStorage(item({ status: "error", failure: "x", inpaint: { baseUrl: "d", maskPng: "d" } }));
  check("a failed shot keeps its served picture and drops a repaint's data", failedKeeps !== null && failedKeeps.url === "/outputs/videos/a.png" && !("inpaint" in failedKeeps));
  const failedBlob = itemForStorage(item({ status: "error", url: "blob:http://localhost/9", thumbnailUrl: "data:image/png;base64,AAAA" }));
  check("a failed shot loses a blob or data address (url and thumbnail)", failedBlob !== null && failedBlob.url === "" && failedBlob.thumbnailUrl === "", show(failedBlob));
  const original = item({ status: "generating", url: "", step: 1 });
  itemForStorage(original);
  check("the shot given in is not changed", original.status === "generating" && original.step === 1);
}

// -- 5. a session as kept ------------------------------------------------------------------------------------------
console.log("\n# a session as kept for a reload");
{
  const allImports = session("s1", { items: [item({ id: "x", url: "blob:1" }), item({ id: "y", url: "data:a" })], activeItemId: "x" });
  check("nothing can come back: null", sessionForStorage(allImports) === null);
  const mixed = session("s2", { items: [item({ id: "a" }), item({ id: "b", url: "blob:1" }), item({ id: "c", status: "generating", url: "" })], activeItemId: "b" });
  const kept = sessionForStorage(mixed);
  check("what can come back stays, in order", kept !== null && same(kept.items.map((i) => i.id), ["a", "c"]), show(kept));
  check("the active shot was dropped: the last one is shown", kept !== null && kept.activeItemId === "c", show(kept));
  const nullActive = sessionForStorage(session("s3", { activeItemId: null }));
  check("no active shot stays no active shot", nullActive !== null && nullActive.activeItemId === null);
  const stillActive = sessionForStorage(mixed.activeItemId === "b" ? { ...mixed, activeItemId: "a" } : mixed);
  check("an active shot that survives stays active", stillActive !== null && stillActive.activeItemId === "a");
  check("name, ids and times pass through", kept !== null && kept.id === "s2" && kept.createdAt === 1000 && kept.updatedAt === 2000);
}

// -- 6. saving ---------------------------------------------------------------------------------------------------------
console.log("\n# saving");
{
  const live = { sessionId: "L", sessionName: "Live", sessionCreatedAt: 5, items: [item({ id: "l1" })], activeItemId: "l1" };
  const snap = liveSession(live, 9999);
  check("the live session is stamped with the time it was left", snap.id === "L" && snap.name === "Live" && snap.createdAt === 5 && snap.updatedAt === 9999 && snap.items.length === 1 && snap.activeItemId === "l1");
  const saved = [session("a"), session("b")];
  check("a saved session goes first", same(saveSession(saved, snap).map((s) => s.id), ["L", "a", "b"]));
  check("an older copy of it is replaced, not repeated", same(saveSession([snap, ...saved], { ...snap, name: "Renamed" }).map((s) => [s.id, s.name]), [["L", "Renamed"], ["a", ""], ["b", ""]]));
  const many = Array.from({ length: 60 }, (_, i) => session(`s${i}`));
  const capped = saveSession(many, snap);
  check("the 61st drops the oldest", capped.length === 60 && capped[0].id === "L" && capped[59].id === "s58", show(capped.map((s) => s.id).slice(-3)));
  check("the list given in is not changed", saved.length === 2);
  check("isRendering: a generating shot", isRendering([item(), item({ status: "generating" })]) === true);
  check("isRendering: none generating", isRendering([item(), item({ status: "error" })]) === false);
  check("isRendering: no shots", isRendering([]) === false);
}

// -- 7. the size of the stored copy -----------------------------------------------------------------------------
console.log("\n# the stored copy fits its budget");
{
  const big = (id) => session(id, { items: [item({ id: `${id}_x`, prompt: "p".repeat(2000) })], activeItemId: `${id}_x` });
  const live = session("live", { items: [item({ id: "lv", prompt: "q".repeat(2000) })], activeItemId: "lv" });
  const stored = { live, sessions: [big("n1"), big("n2"), big("n3"), big("n4")] };
  const whole = JSON.stringify(stored).length;
  check("a stored copy under the budget is untouched", same(fitBudget(stored, whole), stored));
  const trimmed = fitBudget(stored, whole - 1);
  check("one character over drops the oldest session only", same(trimmed.sessions.map((s) => s.id), ["n1", "n2", "n3"]) && trimmed.live === live, show(trimmed.sessions.map((s) => s.id)));
  const two = fitBudget(stored, JSON.stringify({ live, sessions: stored.sessions.slice(0, 2) }).length);
  check("it keeps the newest that fit", same(two.sessions.map((s) => s.id), ["n1", "n2"]), show(two.sessions.map((s) => s.id)));
  const none = fitBudget(stored, 10);
  check("a budget nothing fits in leaves the live session alone", none.sessions.length === 0 && none.live === live);
  check("the default budget is the 3 million", fitBudget(stored).sessions.length === 4);
  const sets = toStored({ sessionId: "L", sessionName: "", sessionCreatedAt: 1, items: [item({ id: "ok" }), item({ id: "imp", url: "blob:1" })], activeItemId: "imp" }, [session("a"), session("onlyImports", { items: [item({ id: "z", url: "blob:2" })], activeItemId: "z" })], 777);
  check("toStored: the live session is cut down and stamped", sets.live !== null && same(sets.live.items.map((i) => i.id), ["ok"]) && sets.live.updatedAt === 777 && sets.live.activeItemId === "ok", show(sets.live));
  check("toStored: a saved session with nothing left is not stored", same(sets.sessions.map((s) => s.id), ["a"]), show(sets.sessions.map((s) => s.id)));
  const emptyLive = toStored({ sessionId: "L", sessionName: "", sessionCreatedAt: 1, items: [], activeItemId: null }, [], 5);
  check("toStored: a live session with no shots is stored as null", emptyLive.live === null);
}

// -- 8. reading storage back ---------------------------------------------------------------------------------------
console.log("\n# reading storage back");
{
  for (const junk of [null, undefined, 5, "x", true, [], [1, 2], {}, { live: 5, sessions: "no" }, { live: [], sessions: {} }]) {
    const read = readStored(junk);
    check(`readStored(${show(junk)}) is an empty studio`, read.live === null && read.sessions.length === 0, show(read));
  }
  check("isStoredItem: a whole item", isStoredItem(item()) === true);
  for (const [label, bad] of [
    ["no id", { ...item(), id: undefined }], ["empty id", item({ id: "" })], ["bad type", item({ type: "audio" })], ["no url", { ...item(), url: undefined }],
    ["no thumbnail", { ...item(), thumbnailUrl: undefined }], ["no prompt", { ...item(), prompt: undefined }], ["seed a string", item({ seed: "7" })],
    ["seed NaN", item({ seed: Number.NaN })], ["no aspect", { ...item(), aspectRatio: undefined }], ["bad status", item({ status: "paused" })], ["null", null], ["array", [item()]],
  ]) check(`isStoredItem: ${label} is refused`, isStoredItem(bad) === false);
  check("a stored item with no optional field is fine", isStoredItem({ id: "a", type: "video", url: "", thumbnailUrl: "", prompt: "", seed: 0, aspectRatio: "1:1", status: "idle" }) === true);

  const ok = readSession(session("s1", { name: "  My  fox  " }));
  check("a session reads back, with its name cleaned", ok !== null && ok.id === "s1" && ok.name === "My fox" && ok.items.length === 1 && ok.activeItemId === "s1_i1", show(ok));
  check("no id: not a session", readSession({ ...session("x"), id: undefined }) === null);
  check("empty id: not a session", readSession({ ...session("x"), id: "" }) === null);
  check("items not a list: not a session", readSession({ ...session("x"), items: "no" }) === null);
  for (const [label, items] of [["an object", {}], ["a number", 5], ["null", null], ["missing", undefined]]) {
    check(`items ${label}: not a session, and no throw`, (() => { try { return readSession({ ...session("x"), items }) === null; } catch { return false; } })());
  }
  check("no readable shot: not a session", readSession({ ...session("x"), items: [{ id: "a" }, 5, null] }) === null);
  const partial = readSession({ ...session("x"), items: [item({ id: "a" }), { id: "b" }, item({ id: "a", prompt: "dup" }), item({ id: "c" })], activeItemId: "c" });
  check("unreadable and repeated shots are left out", partial !== null && same(partial.items.map((i) => i.id), ["a", "c"]) && partial.items[0].prompt === "a fox in snow", show(partial));
  check("an active id that is not there becomes none", readSession({ ...session("x"), activeItemId: "ghost" }).activeItemId === null);
  check("a rendering shot in storage reads back failed", (() => {
    const r = readSession({ ...session("x"), items: [item({ id: "a", status: "generating", url: "" }), item({ id: "b", status: "idle", url: "" })] });
    return r !== null && r.items.every((i) => i.status === "error" && i.failure === INTERRUPTED_NOTE);
  })());
  check("…and keeps words it already had", readSession({ ...session("x"), items: [item({ id: "a", status: "generating", url: "", failure: "kept" })] }).items[0].failure === "kept");
  const noTimes = readSession({ ...session("x"), createdAt: "yesterday", updatedAt: undefined });
  check("times that are not numbers read as 0", noTimes !== null && noTimes.createdAt === 0 && noTimes.updatedAt === 0, show(noTimes));
  const onlyUpdatedBad = readSession({ ...session("x"), createdAt: 400, updatedAt: Number.NaN });
  check("a missing update time follows the creation time", onlyUpdatedBad !== null && onlyUpdatedBad.updatedAt === 400, show(onlyUpdatedBad));
  check("a name that is not text reads as none", readSession({ ...session("x"), name: 7 }).name === "");

  const stored = readStored({
    live: session("live", { updatedAt: 50 }),
    sessions: [session("old", { updatedAt: 10 }), session("new", { updatedAt: 90 }), session("live", { updatedAt: 99 }), session("dup", { updatedAt: 30 }), session("dup", { updatedAt: 31 }), { bogus: true }, session("mid", { updatedAt: 60 })],
  });
  check("the live session is read apart", stored.live !== null && stored.live.id === "live");
  check("saved sessions come newest first, without the live one or repeats", same(stored.sessions.map((s) => s.id), ["new", "mid", "dup", "old"]), show(stored.sessions.map((s) => s.id)));
  const lots = readStored({ live: null, sessions: Array.from({ length: 75 }, (_, i) => session(`s${i}`, { updatedAt: i })) });
  check("at most 60 are read, the newest", lots.sessions.length === 60 && lots.sessions[0].id === "s74" && lots.sessions[59].id === "s15", show([lots.sessions.length, lots.sessions[0]?.id, lots.sessions[59]?.id]));
}

// -- 9. ages -------------------------------------------------------------------------------------------------------------
console.log("\n# ages");
{
  const now = 10_000_000_000;
  const age = (seconds) => relativeAge(now - seconds * 1000, now);
  for (const [seconds, want] of [
    [0, "just now"], [44, "just now"], [44.9, "just now"], [45, "1 min ago"], [89, "1 min ago"], [90, "2 min ago"], [300, "5 min ago"], [3569, "59 min ago"], [3570, "1 h ago"], [3600, "1 h ago"],
    [5399, "1 h ago"], [5400, "2 h ago"], [7200, "2 h ago"], [84599, "23 h ago"], [84600, "yesterday"], [86400, "yesterday"], [129599, "yesterday"], [129600, "2 d ago"],
    [172799, "2 d ago"], [172800, "2 d ago"], [6 * 86400, "6 d ago"], [561599, "6 d ago"], [-50, "just now"],
  ]) check(`${seconds} s ago reads "${want}"`, age(seconds) === want, age(seconds));
  check("561600 s (6.5 days) reads as a date", /^[A-Z][a-z]{2} \d{1,2}$/.test(age(561600)), age(561600));
  const week = relativeAge(Date.UTC(2026, 9, 3, 12), Date.UTC(2026, 9, 26, 12));
  check("a week or more reads as a date", week === "Oct 3", week);
}

// -- 10. the id ---------------------------------------------------------------------------------------------------------------
console.log("\n# ids");
{
  const a = newSessionId();
  const b = newSessionId();
  check("a session id looks like session_xxxxxxxx and is new each time", /^session_[0-9a-f-]{8}$|^session_[0-9a-z]+_[0-9a-z]+$/.test(a) && a !== b, `${a} ${b}`);
}

// -- 11. the cursor ---------------------------------------------------------------------------------------------------------
console.log("\n# focusPrompt");
{
  const field = (value) => ({ isConnected: true, value, focusCalls: [], selection: null, focus(opts) { this.focusCalls.push(opts); }, setSelectionRange(a, b) { this.selection = [a, b]; } });
  const atLoad = field("typed before");
  bindPromptField(atLoad);
  check("a field that mounts when nothing asked for focus is left alone (the page loads without grabbing the cursor)", atLoad.focusCalls.length === 0 && atLoad.selection === null && hasPromptField() === true);
  bindPromptField(null);
  check("no field: hasPromptField is false and focusPrompt says so", hasPromptField() === false && focusPrompt() === false);
  const late = field("hello");
  bindPromptField(late);
  check("the request that waited is served when the field mounts, caret at the end", late.focusCalls.length === 1 && same(late.selection, [5, 5]) && same(late.focusCalls[0], { preventScroll: true }), show([late.focusCalls, late.selection]));
  check("a second mount does not focus again", (() => { bindPromptField(null); bindPromptField(late); return late.focusCalls.length === 1; })());
  check("with a field on screen focusPrompt focuses it at once", focusPrompt() === true && late.focusCalls.length === 2);
  late.isConnected = false;
  check("a field that left the page counts as none", hasPromptField() === false && focusPrompt() === false && late.focusCalls.length === 2);
  const next = field("");
  bindPromptField(next);
  check("…and the next one gets the waiting request", next.focusCalls.length === 1 && same(next.selection, [0, 0]));
  bindPromptField(null);
}

// The prompt lives in the inspector, which may be folded away or a closed drawer: a field that is mounted but not
// on screen cannot take focus. The request asks the panel to open (`bindPromptOpener`) and is tried again after
// the panel is drawn (60 ms) and after its slide (450 ms).
console.log("\n# focusPrompt: the panel may be folded away");
{
  const clock = fakeClock();
  const screen = { shown: false };
  globalThis.document = { activeElement: null };
  const onScreen = () => globalThis.document.activeElement;
  const field = (value) => ({
    isConnected: true, value, focusCalls: 0, selection: null,
    focus() { this.focusCalls += 1; if (screen.shown) globalThis.document.activeElement = this; },
    setSelectionRange(a, b) { this.selection = [a, b]; },
  });
  let opened = 0;
  bindPromptOpener(() => void (opened += 1));

  const f = field("abc");
  bindPromptField(f);
  check("a field that cannot take focus: focusPrompt says no and asks the panel to open once", focusPrompt() === false && opened === 1 && f.focusCalls === 1 && onScreen() !== f, show([opened, f.focusCalls]));
  clock.advance(59);
  check("nothing is tried before 60 ms", f.focusCalls === 1);
  clock.advance(1);
  check("at 60 ms the panel is still folded: tried again, still waiting", f.focusCalls === 2 && onScreen() !== f && f.selection === null);
  screen.shown = true;
  clock.advance(389);
  check("nothing is tried between 60 and 450 ms", f.focusCalls === 2 && onScreen() !== f);
  clock.advance(1);
  check("at 450 ms the field can take it: focused, caret at the end", f.focusCalls === 3 && onScreen() === f && same(f.selection, [3, 3]), show([f.focusCalls, f.selection]));
  clock.advance(5000);
  check("and nothing more is tried", f.focusCalls === 3);
  check("with the field on screen focusPrompt serves at once and does not ask the panel again", focusPrompt() === true && opened === 1 && f.focusCalls === 4);

  // served at the first retry: the second one has nothing left to do
  screen.shown = false;
  globalThis.document.activeElement = null;
  const g = field("hello");
  bindPromptField(g);
  check("a second request asks the panel again", focusPrompt() === false && opened === 2 && g.focusCalls === 1);
  screen.shown = true;
  clock.advance(60);
  check("served at 60 ms", onScreen() === g && g.focusCalls === 2 && same(g.selection, [5, 5]));
  globalThis.document.activeElement = null;
  clock.advance(450);
  check("the 450 ms retry finds nothing waiting and leaves the cursor alone", g.focusCalls === 2 && onScreen() === null, show([g.focusCalls, onScreen() === null]));

  // no opener: nothing is scheduled
  screen.shown = false;
  bindPromptOpener(null);
  const h = field("x");
  bindPromptField(h);
  check("with no panel to open the request only waits", focusPrompt() === false && opened === 2 && h.focusCalls === 1);
  clock.advance(5000);
  check("…and nothing is tried again on a timer", h.focusCalls === 1);
  screen.shown = true;
  bindPromptField(null);
  bindPromptField(h);
  check("the request is served when the field is bound again and can take it", onScreen() === h && h.focusCalls === 2 && same(h.selection, [1, 1]));

  // a field that mounts while the request waits but is not on screen yet does not end the wait
  screen.shown = false;
  globalThis.document.activeElement = null;
  bindPromptField(null);
  check("no field: the request waits", focusPrompt() === false);
  const k = field("kk");
  bindPromptField(k);
  check("a field that mounts off screen is tried once and the request keeps waiting", k.focusCalls === 1 && onScreen() === null);
  screen.shown = true;
  bindPromptField(null);
  bindPromptField(k);
  check("…and is served when it is bound again on screen", onScreen() === k && k.focusCalls === 2 && same(k.selection, [2, 2]));
  bindPromptField(null);
  bindPromptField(k);
  check("a served request is not served twice", k.focusCalls === 2);

  // a field with no caret to place (the browser refuses) still takes focus
  const t = field("tt");
  t.setSelectionRange = () => { throw new Error("this input has no caret"); };
  bindPromptField(t);
  let caretError = null;
  let served = null;
  try { served = focusPrompt(); } catch (error) { caretError = error; }
  check("a field that has no caret still takes focus", caretError === null && served === true && onScreen() === t, show([caretError && caretError.message, served]));

  // the panel is closed again before a retry runs: the field is gone, or its node has left the page
  bindPromptOpener(() => void (opened += 1));
  screen.shown = false;
  globalThis.document.activeElement = null;
  const m = field("mm");
  bindPromptField(m);
  const openedBefore = opened;
  check("a request while the panel is folded asks it to open", focusPrompt() === false && opened === openedBefore + 1 && m.focusCalls === 1);
  bindPromptField(null);
  let retryError = null;
  try { clock.advance(500); } catch (error) { retryError = error; }
  check("a retry that finds no field does nothing", retryError === null && m.focusCalls === 1, show(retryError && retryError.message));
  screen.shown = true;
  const clean = field("");
  bindPromptField(clean);
  check("…and the next field to mount is served", onScreen() === clean && clean.focusCalls === 1);

  screen.shown = false;
  globalThis.document.activeElement = null;
  const n = field("nn");
  bindPromptField(n);
  check("another request while folded", focusPrompt() === false && n.focusCalls === 1);
  n.isConnected = false;
  screen.shown = true;
  clock.advance(500);
  check("a retry that finds the field's node gone from the page leaves it alone", n.focusCalls === 1 && onScreen() === null, show([n.focusCalls, onScreen() === null]));
  const clean2 = field("");
  bindPromptField(clean2);
  check("…the request is still waiting for the next field", onScreen() === clean2 && clean2.focusCalls === 1);

  // a second request that is served at once ends the first one that was still waiting for its retries
  screen.shown = false;
  globalThis.document.activeElement = null;
  const p = field("pp");
  bindPromptField(p);
  check("a request while folded, retries pending", focusPrompt() === false && p.focusCalls === 1);
  screen.shown = true;
  check("a second request, once the panel is open, is served at once", focusPrompt() === true && p.focusCalls === 2 && onScreen() === p);
  globalThis.document.activeElement = null;
  clock.advance(500);
  check("the pending retries then find nothing waiting", p.focusCalls === 2 && onScreen() === null, show([p.focusCalls, onScreen() === null]));
  bindPromptField(null);
  bindPromptField(p);
  check("…and a field bound later is not focused", p.focusCalls === 2 && onScreen() === null);

  bindPromptField(null);
  bindPromptOpener(null);
  clock.restore();
  delete globalThis.document;
}

// -- 12. the studio store: "+ New" ------------------------------------------------------------------------------------------
console.log("\n# + New");
const studio = () => useStudioStore.getState();
const shot = (id, over = {}) => item({ id, prompt: `shot ${id}`, ...over });
function freshStudio() {
  useStudioStore.setState({ sessionId: "S0", sessionName: "", sessionCreatedAt: 1, items: [], activeItemId: null, sessions: [] });
  useComposerStore.setState({ conditioning: null, prompt: "", aspect: "16:9", tier: "auto", clipSeconds: 5 });
  useSettingsStore.setState({ negativePrompt: "blurry", steps: 8 });
  useModelStore.setState({ selectedModelId: "model-a" });
  bindPromptField(null);
}
{
  freshStudio();
  const field = { isConnected: true, value: "", focusCalls: 0, focus() { this.focusCalls += 1; }, setSelectionRange() {} };
  bindPromptField(field);
  useComposerStore.setState({ prompt: "a draft", conditioning: { itemId: "ghost", url: "/outputs/videos/r.png", prompt: "r", aspectRatio: "1:1" } });
  studio().newSession();
  check("an empty session: nothing is saved", studio().sessions.length === 0);
  check("an empty session: a new id is minted", studio().sessionId !== "S0" && studio().sessionId.startsWith("session_"));
  check("an empty session: the draft prompt and the negative prompt stay", useComposerStore.getState().prompt === "a draft" && useSettingsStore.getState().negativePrompt === "blurry");
  check("an empty session: the reference still is cleared", useComposerStore.getState().conditioning === null);
  check("the cursor goes into the prompt", field.focusCalls === 1);
  const id1 = studio().sessionId;
  studio().newSession();
  studio().newSession();
  check("clicking again never piles up empty sessions", studio().sessions.length === 0 && studio().sessionId !== id1);
}
{
  freshStudio();
  const field = { isConnected: true, value: "", focusCalls: 0, focus() { this.focusCalls += 1; }, setSelectionRange() {} };
  bindPromptField(field);
  studio().addItem(shot("a"));
  studio().addItem(shot("b", { status: "generating", url: "", step: 2, totalSteps: 8 }));
  studio().renameSession("S0", "Fox study");
  useComposerStore.setState({ prompt: "next one", aspect: "9:16", tier: "2k", clipSeconds: 4, conditioning: { itemId: "a", url: "/outputs/videos/a.png", prompt: "p", aspectRatio: "16:9" } });
  useSettingsStore.setState({ negativePrompt: "no hands", steps: 12 });
  useModelStore.setState({ selectedModelId: "model-z" });
  const before = studio().items;
  studio().newSession();
  const s = studio();
  check("a session with shots is saved, whole, under its old id", s.sessions.length === 1 && s.sessions[0].id === "S0" && s.sessions[0].items === before && s.sessions[0].name === "Fox study", show(s.sessions.map((x) => x.id)));
  check("…with its active shot", s.sessions[0].activeItemId === "b");
  check("…stamped with the time it was left", Math.abs(s.sessions[0].updatedAt - Date.now()) < 5000);
  check("a new sessionId, no shots, nothing active, no name", s.sessionId !== "S0" && s.items.length === 0 && s.activeItemId === null && s.sessionName === "");
  check("the shot that was rendering stays rendering in the saved session", s.sessions[0].items[1].status === "generating" && s.sessions[0].items[1].step === 2);
  check("prompt and negative prompt are cleared", useComposerStore.getState().prompt === "" && useSettingsStore.getState().negativePrompt === "");
  check("the reference still is cleared", useComposerStore.getState().conditioning === null);
  check("aspect, quality tier and clip length stay", useComposerStore.getState().aspect === "9:16" && useComposerStore.getState().tier === "2k" && useComposerStore.getState().clipSeconds === 4);
  check("steps stay", useSettingsStore.getState().steps === 12);
  check("the model stays", useModelStore.getState().selectedModelId === "model-z");
  check("the cursor goes into the prompt", field.focusCalls === 1);
  check("the new session has a fresh creation time", Math.abs(s.sessionCreatedAt - Date.now()) < 5000);
}
{
  freshStudio();
  // no field on screen: the request waits for the one that mounts (the inspector was closed)
  studio().addItem(shot("a"));
  studio().newSession();
  const late = { isConnected: true, value: "", focusCalls: 0, focus() { this.focusCalls += 1; }, setSelectionRange() {} };
  bindPromptField(late);
  check("no field when + New was pressed: the cursor goes in when one mounts", late.focusCalls === 1);
  bindPromptField(null);
}

// -- 13. opening, renaming, deleting ------------------------------------------------------------------------------------------
console.log("\n# open, rename, delete");
{
  freshStudio();
  studio().addItem(shot("a1"));
  studio().addItem(shot("a2"));
  const first = studio().sessionId;
  studio().newSession();
  studio().addItem(shot("b1"));
  const second = studio().sessionId;
  useComposerStore.setState({ conditioning: { itemId: "b1", url: "/outputs/videos/b.png", prompt: "p", aspectRatio: "1:1" }, prompt: "keep this" });
  studio().openSession(first);
  let s = studio();
  check("open: the saved session is on the stage with its shots and active shot", s.sessionId === first && same(s.items.map((i) => i.id), ["a1", "a2"]) && s.activeItemId === "a2");
  check("open: the session that was there is saved, and the opened one is no longer in the list", same(s.sessions.map((x) => x.id), [second]) && s.sessions[0].items[0].id === "b1");
  check("open: the reference still (a shot of the session that left) is cleared", useComposerStore.getState().conditioning === null);
  check("open: the prompt text is left alone", useComposerStore.getState().prompt === "keep this");
  const snapshot = studio().sessions;
  studio().openSession(first);
  check("open: the session already on the stage is a no-op", studio().sessions === snapshot);
  studio().openSession("session_nope");
  check("open: an unknown id is a no-op", studio().sessions === snapshot && studio().sessionId === first);
  studio().openSession(second);
  s = studio();
  check("open again: the two swap back", s.sessionId === second && same(s.items.map((i) => i.id), ["b1"]) && same(s.sessions.map((x) => x.id), [first]));

  // an empty live session is dropped, not saved, when another one is opened
  studio().newSession(); // second is saved, live is empty
  check("setup: second saved, live empty", studio().items.length === 0 && studio().sessions.length === 2);
  studio().openSession(first);
  check("open from an empty session: the empty one is not saved", studio().sessions.length === 1 && studio().sessions[0].id === second, show(studio().sessions.map((x) => x.id)));

  // an opened session whose active shot was never set shows its last shot
  useStudioStore.setState({ sessions: [{ id: "noactive", name: "", createdAt: 1, updatedAt: 2, items: [shot("n1"), shot("n2")], activeItemId: null }, ...studio().sessions] });
  studio().openSession("noactive");
  check("open: a session with no active shot shows its last one", studio().activeItemId === "n2");

  freshStudio();
  useStudioStore.setState({ sessions: [session("x", { name: "Old" }), session("y")] });
  studio().renameSession("x", "  New   name  ");
  check("rename: a saved session", studio().sessions[0].name === "New name" && studio().sessions[1].name === "");
  studio().renameSession("S0", "Live one");
  check("rename: the session on the stage", studio().sessionName === "Live one" && studio().sessions[0].name === "New name");
  studio().renameSession("S0", "z".repeat(90));
  check("rename: cut to 60 characters", studio().sessionName.length === 60);
  studio().renameSession("x", "   ");
  check("rename: a blank name clears it (the title comes from the prompt again)", studio().sessions[0].name === "");
  const before = studio().sessions;
  studio().renameSession("session_nope", "x");
  check("rename: an unknown id changes nothing", same(studio().sessions, before));

  studio().deleteSession("y");
  check("delete: a saved session goes", same(studio().sessions.map((x) => x.id), ["x"]));
  studio().deleteSession("session_nope");
  check("delete: an unknown id changes nothing", same(studio().sessions.map((x) => x.id), ["x"]));
  studio().addItem(shot("l1"));
  useComposerStore.setState({ prompt: "typed", conditioning: { itemId: "l1", url: "/outputs/videos/l.png", prompt: "p", aspectRatio: "1:1" } });
  useSettingsStore.setState({ negativePrompt: "neg" });
  const liveId = studio().sessionId;
  studio().deleteSession(liveId);
  check("delete: the session on the stage starts a clean one, saving nothing", studio().sessionId !== liveId && studio().items.length === 0 && studio().activeItemId === null && same(studio().sessions.map((x) => x.id), ["x"]));
  check("delete: …and clears the reference, the prompt and the negative prompt like + New", useComposerStore.getState().conditioning === null && useComposerStore.getState().prompt === "" && useSettingsStore.getState().negativePrompt === "");
  useComposerStore.setState({ prompt: "draft" });
  useSettingsStore.setState({ negativePrompt: "keepme" });
  studio().deleteSession(studio().sessionId);
  check("delete: an empty session on the stage keeps the draft", useComposerStore.getState().prompt === "draft" && useSettingsStore.getState().negativePrompt === "keepme");
}

// -- 14. a render that lands in another session ----------------------------------------------------------------------------------
console.log("\n# a render lands in its own session");
{
  freshStudio();
  studio().addItem(shot("r1", { status: "generating", url: "", step: 1, totalSteps: 8 }));
  const home = studio().sessionId;
  studio().newSession();
  studio().addItem(shot("n1"));
  check("itemById: a shot of the session on the stage", studio().itemById("n1")?.id === "n1");
  check("itemById: a shot of a saved session", studio().itemById("r1")?.status === "generating");
  check("itemById: nothing for an unknown id", studio().itemById("ghost") === undefined);
  studio().updateItem("r1", { step: 5, totalSteps: 8 });
  check("updateItem: progress lands in the saved session", studio().sessions.find((x) => x.id === home).items[0].step === 5);
  studio().updateItem("r1", { status: "completed", url: "/outputs/videos/r1.png" });
  const landed = studio().sessions.find((x) => x.id === home).items[0];
  check("updateItem: the finished render lands in the saved session", landed.status === "completed" && landed.url === "/outputs/videos/r1.png");
  check("updateItem: the session on the stage is untouched", same(studio().items.map((i) => i.id), ["n1"]) && studio().items[0].status === "completed");
  studio().updateItem("n1", { prompt: "edited" });
  check("updateItem: a shot on the stage is patched there", studio().items[0].prompt === "edited" && studio().sessions[0].items[0].prompt !== "edited");
  const stateBefore = studio();
  studio().updateItem("ghost", { step: 1 });
  check("updateItem: an unknown id changes nothing (the same state object)", studio() === stateBefore);
  studio().openSession(home);
  check("open: the landed render is there when the session is opened", studio().items[0].url === "/outputs/videos/r1.png" && studio().items[0].status === "completed");
}

// -- 14b. the shots of the session on the stage ---------------------------------------------------------------------------------
console.log("\n# the shots on the stage");
{
  freshStudio();
  for (const id of ["a", "b", "c"]) studio().addItem(shot(id));
  check("addItem: the new shot becomes the active one", studio().activeItemId === "c" && studio().items.length === 3);
  studio().selectItem("a");
  check("selectItem: a shot of the session", studio().activeItemId === "a");
  studio().selectItem("ghost");
  check("selectItem: an unknown id changes nothing", studio().activeItemId === "a");
  studio().selectItem("b");
  studio().removeItem("b");
  check("removeItem: removing the active shot shows the one before it", same(studio().items.map((i) => i.id), ["a", "c"]) && studio().activeItemId === "a", show([studio().items.map((i) => i.id), studio().activeItemId]));
  studio().selectItem("c");
  studio().removeItem("a");
  check("removeItem: removing another shot keeps the active one", studio().activeItemId === "c" && same(studio().items.map((i) => i.id), ["c"]));
  const sameState = studio();
  studio().removeItem("ghost");
  check("removeItem: an unknown id changes nothing", studio() === sameState);
  studio().removeItem("c");
  check("removeItem: the last shot leaves nothing active", studio().items.length === 0 && studio().activeItemId === null);
  for (const id of ["p", "q", "r"]) studio().addItem(shot(id));
  studio().selectItem("p");
  studio().removeItem("p");
  check("removeItem: removing the first active shot shows the next one", studio().activeItemId === "q", show(studio().activeItemId));
}

// -- 15. the stored copy and the reload ------------------------------------------------------------------------------------------
console.log("\n# the stored copy and the reload");
await sleep(600); // the first copy of the modules writes its pending state into its own storage before another is loaded
{
  const storage = makeStorage();
  const a = await load(storage);
  const S = a.useStudioStore;
  S.getState().addItem(shot("keep1", { prompt: "the first prompt" }));
  S.getState().addItem(shot("import", { url: "blob:http://localhost/9", thumbnailUrl: "blob:http://localhost/9" }));
  S.getState().addItem(shot("busy", { status: "generating", url: "", step: 4, totalSteps: 8, inpaint: { baseUrl: "data:x", maskPng: "data:y" } }));
  S.getState().renameSession(S.getState().sessionId, "Main");
  const mainId = S.getState().sessionId;
  S.getState().newSession();
  S.getState().addItem(shot("second1"));
  const secondId = S.getState().sessionId;
  S.getState().newSession();
  S.getState().addItem(shot("third1", { status: "generating", url: "" }));
  const thirdId = S.getState().sessionId;
  S.getState().renameSession(thirdId, "Third");
  S.setState({ sessionCreatedAt: 424242 });
  await sleep(700);
  const text = storage.map.get("zethus-sessions");
  check("the studio wrote its stored copy", typeof text === "string" && text.length > 0);
  const parsed = JSON.parse(text);
  const live = parsed.state.live;
  check("stored: the live session is there with its id", live !== null && live.id === thirdId, show(live && live.id));
  check("stored: a rendering shot is stored as failed with the reason", live.items[0].status === "error" && live.items[0].failure === a.INTERRUPTED_NOTE, show(live.items[0]));
  check("stored: two saved sessions, newest first", same(parsed.state.sessions.map((x) => x.id), [secondId, mainId]), show(parsed.state.sessions.map((x) => x.id)));
  const main = parsed.state.sessions.find((x) => x.id === mainId);
  check("stored: the import is gone and the rest stays", same(main.items.map((i) => i.id), ["keep1", "busy"]) && main.name === "Main", show(main.items.map((i) => i.id)));
  check("stored: the repaint's data addresses are not written", !text.includes("data:x") && !text.includes("data:y") && !text.includes("blob:"), "found a data or blob address");
  check("stored: the unrendered shot became failed in its own session", main.items[1].status === "error" && main.items[1].failure === a.INTERRUPTED_NOTE);

  // the reload: a fresh copy of the modules reads the same storage
  const b = await load(storage);
  const R = b.useStudioStore.getState();
  check("reload: the live session is back under its id", R.sessionId === thirdId && R.items.length === 1 && R.items[0].id === "third1" && R.activeItemId === "third1", show([R.sessionId, R.items.map((i) => i.id)]));
  check("reload: …its rendering shot is failed, not spinning", R.items[0].status === "error");
  check("reload: …with the name it was given and the time it was started", R.sessionName === "Third" && R.sessionCreatedAt === 424242, show([R.sessionName, R.sessionCreatedAt]));
  check("reload: the saved sessions are back, newest first, with their names", same(R.sessions.map((x) => [x.id, x.name]), [[secondId, ""], [mainId, "Main"]]), show(R.sessions.map((x) => x.id)));
  check("reload: nothing is generating anywhere", !R.items.some((i) => i.status === "generating") && !R.sessions.some((x) => x.items.some((i) => i.status === "generating")));
  check("reload: a session can be opened and shows its shots", (() => { b.useStudioStore.getState().openSession(mainId); return b.useStudioStore.getState().items.map((i) => i.id).join() === "keep1,busy"; })());

  // storage that is not ours or not readable
  for (const [label, content] of [["not JSON", "{oops"], ["a number", "5"], ["no state", "{\"version\":1}"], ["state is a list", "{\"state\":[],\"version\":1}"], ["live is a number", "{\"state\":{\"live\":5,\"sessions\":7},\"version\":1}"]]) {
    const junkStorage = makeStorage();
    junkStorage.map.set("zethus-sessions", content);
    const c = await load(junkStorage);
    const s = c.useStudioStore.getState();
    check(`storage that is ${label}: the studio starts clean`, s.items.length === 0 && s.sessions.length === 0 && s.activeItemId === null && s.sessionId.startsWith("session_"), show([s.items.length, s.sessions.length]));
  }
  const emptyStorage = makeStorage();
  const e = await load(emptyStorage);
  check("no storage at all: the studio starts clean", e.useStudioStore.getState().items.length === 0 && e.useStudioStore.getState().sessions.length === 0);
}

// -- 16. the cap, and one write for a burst ---------------------------------------------------------------------------------------
console.log("\n# the cap and the writes");
{
  const storage = makeStorage();
  const many = Array.from({ length: 70 }, (_, i) => session(`s${i}`, { updatedAt: i + 1 }));
  storage.map.set("zethus-sessions", JSON.stringify({ state: { live: null, sessions: many }, version: 1 }));
  const a = await load(storage);
  check("70 stored sessions: 60 are read, the newest", a.useStudioStore.getState().sessions.length === 60 && a.useStudioStore.getState().sessions[0].id === "s69");

  const burst = makeStorage();
  const b = await load(burst);
  const setsBefore = burst.log.sets;
  for (let i = 0; i < 80; i += 1) b.useStudioStore.getState().addItem(shot(`b${i}`));
  b.useStudioStore.getState().updateItem("b0", { step: 3 });
  await sleep(700);
  check("80 changes in a burst are one write", burst.log.sets - setsBefore === 1, `writes: ${burst.log.sets - setsBefore}`);
  const stored = JSON.parse(burst.map.get("zethus-sessions"));
  check("…and it holds the last state", stored.state.live.items.length === 80);

  // the storage wrapper on its own
  const raw = makeStorage();
  globalThis.localStorage = raw;
  const wrapper = debouncedStorage(60);
  wrapper.setItem("k", "1");
  wrapper.setItem("k", "2");
  check("a pending write is what a read returns", wrapper.getItem("k") === "2" && raw.map.has("k") === false);
  await sleep(150);
  check("after the delay only the last value was written, once", raw.map.get("k") === "2" && raw.log.sets === 1, show([raw.map.get("k"), raw.log.sets]));
  wrapper.setItem("j", "x");
  wrapper.removeItem("j");
  await sleep(150);
  check("a removed key is never written", raw.map.has("j") === false);
  wrapper.setItem("m", "y");
  await sleep(150);
  check("a second batch is written too (the timer starts again after a write)", raw.map.get("m") === "y", show([...raw.map.keys()]));
  check("a value is written once: the next batch does not write the last one again", raw.log.sets === 2, show(raw.log.sets));
  raw.map.set("z", "1");
  wrapper.removeItem("z");
  check("removeItem removes the stored key at once", raw.map.has("z") === false);

  // the delay on a fake clock, so these checks do not depend on how fast the machine is
  {
    const clock = fakeClock();
    try {
      const paced = makeStorage();
      globalThis.localStorage = paced;
      const stream = debouncedStorage(200);
      for (let i = 0; i < 10; i += 1) {
        stream.setItem("s", String(i)); // a change every 60 ms for 600 ms
        clock.advance(60);
      }
      check("a steady stream of changes is written while it goes on (the delay counts from the first change)", paced.map.get("s") === "7" && paced.log.sets === 2, show([paced.map.get("s"), paced.log.sets]));
      clock.advance(200);
      check("…and its last value is written one delay after the last batch began", paced.map.get("s") === "9" && paced.log.sets === 3, show([paced.map.get("s"), paced.log.sets]));

      const later = makeStorage();
      globalThis.localStorage = later;
      const late = debouncedStorage(400);
      late.setItem("s", "1");
      clock.advance(150);
      late.setItem("s", "2");
      clock.advance(150);
      late.setItem("s", "3");
      clock.advance(100); // 400 ms in: the first delay is over
      check("the first delay ends and writes the latest value", later.map.get("s") === "3", show(later.map.get("s")));
      clock.advance(50);
      late.setItem("s", "4"); // 450 ms in
      clock.advance(250); // 700 ms in: older timers must not write this one early
      check("a change after a write waits a full delay of its own", later.map.get("s") === "3", show(later.map.get("s")));
      clock.advance(300); // 1000 ms in
      check("…and is written when that delay ends", later.map.get("s") === "4", show(later.map.get("s")));
    } finally {
      clock.restore();
      globalThis.localStorage = raw;
    }
  }

  // the page going away writes what is still waiting (a reload must not lose the last seconds)
  const listeners = { window: new Map(), document: new Map() };
  globalThis.window = { addEventListener: (type, fn) => listeners.window.set(type, fn) };
  globalThis.document = { visibilityState: "visible", addEventListener: (type, fn) => listeners.document.set(type, fn) };
  const leaving = makeStorage();
  globalThis.localStorage = leaving;
  const unload = debouncedStorage(60_000);
  unload.setItem("p", "1");
  listeners.window.get("pagehide")?.();
  check("pagehide writes what is waiting", leaving.map.get("p") === "1", show([...leaving.map.keys()]));
  unload.setItem("q", "2");
  listeners.window.get("beforeunload")?.();
  check("beforeunload writes what is waiting", leaving.map.get("q") === "2", show([...leaving.map.keys()]));
  unload.setItem("r", "3");
  listeners.document.get("visibilitychange")?.();
  check("the page becoming visible writes nothing", leaving.map.has("r") === false);
  globalThis.document.visibilityState = "hidden";
  listeners.document.get("visibilitychange")?.();
  check("the page becoming hidden writes what is waiting", leaving.map.get("r") === "3", show([...leaving.map.keys()]));
  delete globalThis.window;
  delete globalThis.document;
  globalThis.localStorage = raw;

  const refusing = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("quota"); }, removeItem: () => { throw new Error("denied"); } };
  globalThis.localStorage = refusing;
  const careful = debouncedStorage(10);
  let threw = false;
  try {
    careful.setItem("k", "v");
    await sleep(60);
    careful.getItem("zz");
    careful.removeItem("zz");
  } catch {
    threw = true;
  }
  check("storage that refuses (quota, switched off) never throws into the studio", threw === false);
  check("…and a read from it is null", careful.getItem("zz") === null);
}

console.log(`\n${failures === 0 ? "ALL PASS" : "FAILURES"}  (${passes} pass, ${failures} fail)`);
process.exit(failures === 0 ? 0 : 1);
