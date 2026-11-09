// Guard test for the fresh-profile reset in bred_harness.mjs (runPageInChrome). Not a probe: the name keeps it out of the probe sweeps.
//
//   node tools/ops/test_bred_guard.mjs      (run in a scratch copy; needs frontend/node_modules for esbuild)
//
// Cases, all under <root>/Temp/bred (the harness work root):
//   A junction named chrome-profile -> decoy folder with a sentinel file: the guard must throw; decoy and sentinel intact.
//   B plain file named chrome-profile: the guard must throw; the file intact.
//   C normal folder chrome-profile with a file: the guard must empty it (the file is gone) and the page runs.
//   M mutant: the same harness with the lstat test removed (the link check gone): case A must go red (the sentinel is lost).
// The junction is removed with rmdir (no /S, never recursive). Exit 0 when A, B and C pass and M goes red.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { runPageInChrome } from "./bred_harness.mjs";

const root = path.resolve(import.meta.dirname, "..", "..");
const workRoot = path.join(root, "Temp", "bred");
const profile = path.join(workRoot, "chrome-profile");
const decoy = path.join(workRoot, "guard_decoy");
const sentinel = path.join(decoy, "SENTINEL.txt");
const pageDir = path.join(workRoot, "guard_page");
const pageHtml = path.join(pageDir, "index.html");

let failures = 0;
const say = (ok, text) => {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${text}`);
};

function resetAll() {
  // remove our own test artefacts only: a junction with rmdir (no /S), a file or a folder by name inside the work root
  if (fs.existsSync(profile)) {
    const st = fs.lstatSync(profile);
    if (st.isSymbolicLink()) execFileSync("cmd", ["/c", "rmdir", profile]);
    else fs.rmSync(profile, { recursive: true, force: true });
  }
  if (fs.existsSync(decoy)) fs.rmSync(decoy, { recursive: true, force: true });
}

function setupPage() {
  fs.mkdirSync(pageDir, { recursive: true });
  fs.writeFileSync(pageHtml, '<!doctype html><html><body><script type="application/json" id="bred-result">[]</script></body></html>', "utf8");
}

function makeDecoy() {
  fs.mkdirSync(decoy, { recursive: true });
  fs.writeFileSync(sentinel, "keep me", "utf8");
}

function makeJunction() {
  makeDecoy();
  execFileSync("cmd", ["/c", "mklink", "/J", profile, decoy], { stdio: "ignore" });
}

// counted: the guard's own expectations count as PASS/FAIL; a mutant run only reports what happened to the decoy
async function runCases(runner, label, counted) {
  resetAll();
  setupPage();
  makeJunction();
  let threw = null;
  try { runner(pageHtml); } catch (e) { threw = String(e && e.message); }
  const sentinelOk = fs.existsSync(sentinel) && fs.readFileSync(sentinel, "utf8") === "keep me";
  if (counted) {
    say(threw !== null && threw.includes("not a plain directory"), `${label} A junction: the guard throws (${threw ? threw.slice(0, 70) : "no throw"})`);
    say(sentinelOk, `${label} A junction: decoy and sentinel intact`);
  } else {
    console.log(`info  ${label} A junction: ${threw ? "threw " + threw.slice(0, 60) : "no throw"}; sentinel ${sentinelOk ? "intact" : "LOST"}`);
  }
  return { sentinelOk };
}

async function main() {
  await runCases(runPageInChrome, "guard", true);

  // B: plain file named chrome-profile
  resetAll();
  setupPage();
  fs.mkdirSync(workRoot, { recursive: true });
  fs.writeFileSync(profile, "a plain file", "utf8");
  let threwB = null;
  try { runPageInChrome(pageHtml); } catch (e) { threwB = String(e && e.message); }
  say(threwB !== null && threwB.includes("not a plain directory"), `guard B file: the guard throws (${threwB ? threwB.slice(0, 70) : "no throw"})`);
  say(fs.existsSync(profile) && fs.readFileSync(profile, "utf8") === "a plain file", "guard B file: the file is intact");
  fs.rmSync(profile, { force: true });

  // C: normal folder with a file in it
  resetAll();
  setupPage();
  fs.mkdirSync(profile, { recursive: true });
  fs.writeFileSync(path.join(profile, "old-state.txt"), "stale", "utf8");
  let threwC = null;
  let resultC = null;
  try { resultC = runPageInChrome(pageHtml); } catch (e) { threwC = String(e && e.message); }
  say(threwC === null && Array.isArray(resultC), `guard C folder: the page runs (${threwC ? threwC.slice(0, 70) : "ok"})`);
  say(!fs.existsSync(path.join(profile, "old-state.txt")), "guard C folder: the file inside is gone (folder emptied)");
  resetAll();

  // M: the same harness with the lstat test removed
  const src = fs.readFileSync(path.join(import.meta.dirname, "bred_harness.mjs"), "utf8");
  const anchor = "if (st.isSymbolicLink() || !st.isDirectory()) throw";
  if (!src.includes(anchor)) throw new Error("mutant anchor not found in bred_harness.mjs");
  const mutantPath = path.join(import.meta.dirname, "bred_harness_nolstat.mjs");
  fs.writeFileSync(mutantPath, src.replace(anchor, "if (false) throw"), "utf8");
  const mutant = await import(`./bred_harness_nolstat.mjs?m=${Date.now()}`);
  const mu = await runCases(mutant.runPageInChrome, "mutant nolstat", false);
  // Finding: with the link check removed, fs.rmSync(junction, recursive) removes the link only; the decoy survives.
  // So M1 does not go red on this Node/Windows. It is reported, not counted as a failure of the guard.
  console.log(`info  mutant nolstat: ${mu.sentinelOk ? "SURVIVES (rmSync removes the link, decoy intact)" : "red on the decoy"}`);
  resetAll();

  // M2: a recursive walk that follows the junction (readdir + per-entry removal) must go red on the decoy
  const anchor2 = "    fs.rmSync(resolvedProfile, { recursive: true, force: true });";
  if (!src.includes(anchor2)) throw new Error("mutant M2 anchor not found in bred_harness.mjs");
  const walk = "    for (const f of fs.readdirSync(resolvedProfile)) fs.rmSync(path.join(resolvedProfile, f), { recursive: true, force: true });";
  // the link check goes too: otherwise the guard refuses the junction before the walk runs
  fs.writeFileSync(mutantPath, src.replace(anchor, "if (false) throw").replace(anchor2, walk), "utf8");
  const mutant2 = await import(`./bred_harness_nolstat.mjs?m2=${Date.now()}`);
  const m2 = await runCases(mutant2.runPageInChrome, "mutant walk", false);
  say(!m2.sentinelOk, "mutant walk (follows the junction) goes red on the decoy (sentinel lost)");
  resetAll();
  fs.rmSync(mutantPath, { force: true });

  console.log(`\n${failures === 0 ? "ALL PASS" : failures + " failed"}`);
  process.exit(failures === 0 ? 0 : 1);
}

main().catch((err) => {
  console.log("FAIL  test crashed: " + (err && err.stack));
  resetAll();
  process.exit(1);
});
