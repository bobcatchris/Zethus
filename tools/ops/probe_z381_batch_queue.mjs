// Z-381: batches and prompt lists in the Studio - the manifest, the sequential queue and the words it stops with.
//
//   node tools/ops/probe_z381_batch_queue.mjs [--mutants]
//
// The Studio runs one job at a time: the gateway holds the lock and answers a second submit with 409 (Z-310), so a
// batch is a manifest of ordinary shots walked through that one door, the next only after the one before it has
// settled. This probe bundles the real modules - `lib/batchManifest.ts` and `lib/batchRunner.ts` - rather than a
// copy of the rule (the earlier contract probe carried its own `expandBatchManifest`, which would keep passing
// after the Studio's was deleted), and pins:
//
//   A  the manifest: one prompt per line, blanks and `#` lines dropped, `shotsPerPrompt` per line, a locked seed
//      walking seed, seed + 1, ... and an unlocked one taking the maker's own seed;
//   B  the 24-shot cap: refused before anything is dispatched, in one sentence, with no shots;
//   C  the queue: order is the manifest's, and shot k+1 is not started until shot k has settled;
//   D  the stops: a stop, a guard spill (the guard's own sentence) and an ordinary failure each end the batch at
//      the shot in flight, and nothing after it is started;
//   E  the Studio's wiring: the store holds the queue, the deck runs it through `handleGenerate` and the strip
//      shows the position.
//
// Every check has a mutant that must turn it red; each edits the library text in memory and rebundles. No browser,
// no GPU. Exit 0 = every check passed.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");
const temp = path.join(root, "Temp");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (v) => JSON.stringify(v);

async function load(mutate = null) {
  const out = path.join(temp, `z381probe.${process.pid}.${Math.random().toString(36).slice(2)}.mjs`);
  const plugins = mutate
    ? [
        {
          name: "mutate",
          setup(build) {
            build.onLoad({ filter: /batchManifest\.ts$|batchRunner\.ts$/ }, (args) => {
              const before = fs.readFileSync(args.path, "utf8");
              const text = mutate(path.basename(args.path), before);
              if (text === undefined) return undefined;
              if (text === before) throw new Error(`mutant edit did not change ${path.basename(args.path)}`);
              return { contents: text, loader: "ts" };
            });
          },
        },
      ]
    : [];
  await esbuild.build({
    stdin: {
      contents: 'export * from "@/lib/batchManifest";\nexport * from "@/lib/batchRunner";',
      resolveDir: path.join(frontend, "src"),
      loader: "ts",
    },
    bundle: true,
    platform: "node",
    format: "esm",
    alias: { "@": path.join(frontend, "src") },
    nodePaths: [path.join(frontend, "node_modules")],
    outfile: out,
    plugins,
    logLevel: "silent",
  });
  const lib = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* gone */
  }
  return lib;
}

const read = (rel) => fs.readFileSync(path.join(root, rel), "utf8");
const STORE = read("frontend/src/store/useStudioStore.ts");
const DECK = read("frontend/src/components/inspector/InspectorDeck.tsx");
const STRIP = read("frontend/src/components/stage/BatchStrip.tsx");

async function run(lib, label) {
  console.log(`\n== ${label}`);
  // ---------------------------------------------------------------- A: the manifest
  const listed = lib.expandBatchManifest({
    mode: "prompt_list",
    promptListText: "  # the opener\n\nfirst shot\n  second shot  \n# trailing\n",
    seed: 100,
    seedLocked: true,
  });
  check(
    "A1 a prompt list is one prompt per line - blanks and # lines are not shots, the text is trimmed",
    listed.ok === true && show(listed.shots.map((s) => s.prompt)) === show(["first shot", "second shot"]),
    show(listed.shots)
  );
  check(
    "A2 a locked seed walks seed, seed + 1, ... in shot order (a sweep is reproducible)",
    listed.ok === true && show(listed.shots.map((s) => s.seed)) === show([100, 101]),
    show(listed.shots?.map((s) => s.seed))
  );
  const perPrompt = lib.expandBatchManifest({ promptListText: "one\ntwo", shotsPerPrompt: 3, seed: 7, seedLocked: true });
  check(
    "A3 shotsPerPrompt renders each line that many times, still walking the seed",
    perPrompt.ok === true && perPrompt.shots.length === 6 && perPrompt.shots[3].prompt === "two" && perPrompt.shots[5].seed === 12,
    show(perPrompt.shots)
  );
  const unlocked = lib.expandBatchManifest({ promptListText: "x", seed: 5, seedLocked: false, randomSeed: () => 99 });
  check("A4 an unlocked seed takes the maker's own seed rather than walking", unlocked.ok === true && unlocked.shots[0].seed === 99, show(unlocked.shots));
  const sweep = lib.expandBatchManifest({ mode: "seed_sweep", prompt: " one prompt ", shotsPerPrompt: 4, seed: 0, seedLocked: true });
  check(
    "A5 a seed sweep is one prompt at successive seeds",
    sweep.ok === true && sweep.shots.length === 4 && sweep.shots.every((s) => s.prompt === "one prompt") && sweep.shots[3].seed === 3,
    show(sweep.shots)
  );

  // ---------------------------------------------------------------- B: the cap
  const big = lib.expandBatchManifest({ promptListText: Array.from({ length: 25 }, (_, i) => `p${i}`).join("\n") });
  check(
    "B1 a batch over 24 shots is refused before anything is dispatched, in one sentence, with no shots",
    big.ok === false && big.shots.length === 0 && big.refusal === "A batch holds at most 24 shots; this one has 25.",
    show({ ok: big.ok, refusal: big.refusal, shots: big.shots.length })
  );
  const atCap = lib.expandBatchManifest({ promptListText: Array.from({ length: 24 }, (_, i) => `p${i}`).join("\n") });
  check("B2 exactly 24 shots is allowed", atCap.ok === true && atCap.shots.length === 24, show(atCap.ok));

  // ---------------------------------------------------------------- C: the queue
  const shots = [{ prompt: "a", seed: 1 }, { prompt: "b", seed: 2 }, { prompt: "c", seed: 3 }];
  const order = [];
  let inFlight = null;
  const outcome = await lib.runBatch(shots, {
    start: async (shot, i) => {
      order.push(`start:${i}:${shot.prompt}:inflight=${inFlight}`);
      inFlight = i;
      return true;
    },
    settled: async () => {
      inFlight = null;
      return { kind: "completed" };
    },
  });
  check(
    "C1 shots start in the manifest's order and shot k+1 starts only after shot k has settled",
    show(order) === show(["start:1:a:inflight=null", "start:2:b:inflight=null", "start:3:c:inflight=null"]),
    show(order)
  );
  check("C2 a clean batch reports every shot dispatched and finished", outcome.finished === true && outcome.dispatched === 3 && outcome.stopped === null, show(outcome));

  // ---------------------------------------------------------------- D: the stops
  const stopShots = [{ prompt: "a", seed: 1 }, { prompt: "b", seed: 2 }, { prompt: "c", seed: 3 }];
  const started = [];
  const cancelled = await lib.runBatch(stopShots, {
    start: async (shot, i) => {
      started.push(i);
      return true;
    },
    settled: async (_shot, i) => (i === 2 ? { kind: "cancelled" } : { kind: "completed" }),
  });
  check(
    "D1 a stop on shot 2 ends the batch there: shot 3 is never started, and the sentence names both counts",
    show(started) === show([1, 2]) && cancelled.stopped === "You stopped Shot 2 of 3. The rest of the batch was not started.",
    show({ started, stopped: cancelled.stopped })
  );
  const guardStarted = [];
  const guard = await lib.runBatch(stopShots, {
    start: async (_shot, i) => {
      guardStarted.push(i);
      return true;
    },
    settled: async (_shot, i) => (i === 1 ? { kind: "guard", frames: 481 } : { kind: "completed" }),
  });
  check(
    "D2 a guard spill on the first shot stops the batch with the guard's own sentence and starts nothing else",
    show(guardStarted) === show([1]) &&
      guard.stopped !== null &&
      guard.stopped.startsWith("Shot 1 of 3: ") &&
      guard.stopped.includes("began using shared GPU memory") &&
      guard.stopped.includes("481-frame clip") &&
      guard.stopped.endsWith("The rest of the batch was not started."),
    show(guard.stopped)
  );
  const failedStarted = [];
  const failed = await lib.runBatch(stopShots, {
    start: async (_shot, i) => {
      failedStarted.push(i);
      return true;
    },
    settled: async (_shot, i) => (i === 3 ? { kind: "failed", detail: "the core dropped this job" } : { kind: "completed" }),
  });
  check(
    "D3 an ordinary failure stops the batch too, with the engine's words",
    show(failedStarted) === show([1, 2, 3]) && failed.stopped === "Shot 3 of 3: the core dropped this job The rest of the batch was not started.",
    show(failed.stopped)
  );
  const refused = await lib.runBatch(stopShots, { start: async () => false, settled: async () => ({ kind: "completed" }) });
  check("D4 a shot the engine refuses before it begins ends the batch at that shot", refused.dispatched === 1 && refused.finished === false, show(refused));

  // ---------------------------------------------------------------- E: the Studio's wiring
  check(
    "E1 the store holds the queue: a batch, its position, its halt sentence and a way off the stage",
    /batch: StudioBatch \| null/.test(STORE) &&
      /startBatch: \(shots: BatchShot\[\]\) => void/.test(STORE) &&
      /haltBatch: \(sentence: string\) => void/.test(STORE) &&
      /setBatchPosition: \(index: number\) => void/.test(STORE) &&
      /clearBatch: \(\) => void/.test(STORE),
    "the store has no batch queue"
  );
  check(
    "E2 the deck runs the list through handleGenerate - the same door a click uses - one shot at a time",
    /const runBatchList = async/.test(DECK) &&
      /runBatch\(expanded\.shots/.test(DECK) &&
      /current = handleGenerate\(shot\.prompt, shot\.seed\)/.test(DECK) &&
      /settled: async \(\) =>/.test(DECK) &&
      /waitSettled\(current\)/.test(DECK),
    "the deck's batch entry does not walk the manifest through handleGenerate"
  );
  check(
    "E3 the strip shows the position and the sentence the batch stopped with",
    /batchPositionLabel\(batch\.index, batch\.total\)/.test(STRIP) &&
      /data-batch-position=/.test(STRIP) &&
      /batch\.sentence/.test(STRIP),
    "the strip does not name the queue's position or its stop"
  );
}

if (process.argv.includes("--mutants")) {
  const MUTANTS = [
    ["cap-removed", "B1", (file, s) => (file === "batchManifest.ts" ? s.replace("if (shots.length > BATCH_MAX_SHOTS)", "if (false)") : undefined)],
    ["seq-not-awaited", "C1", (file, s) => (file === "batchRunner.ts" ? s.replace("const settlement = await ports.settled(shots[i], index);", "const settlement = { kind: \"completed\" };") : undefined)],
    ["stop-continues", "D1", (file, s) => (file === "batchRunner.ts" ? s.replace('if (settlement.kind === "cancelled") {', 'if (false) {') : undefined)],
  ];
  let caught = 0;
  console.log(`\n== Z-381 mutants: ${MUTANTS.length}, each must turn its named check red ==`);
  for (const [name, expect, edit] of MUTANTS) {
    let lib;
    try {
      lib = await load(edit);
    } catch (err) {
      console.log(`MISSED  ${name}: the bundled mutant did not build: ${err.message}`);
      continue;
    }
    const before = failures;
    let out = "";
    const log = console.log;
    console.log = (line) => {
      out += String(line) + "\n";
    };
    await run(lib, `mutant ${name}`);
    console.log = log;
    failures = before;
    const hit = out.split("\n").some((l) => l.startsWith("FAIL") && l.slice(6).startsWith(expect));
    if (hit) caught += 1;
    console.log(`${hit ? "CAUGHT" : "MISSED"}  ${name} -> ${expect}`);
  }
  console.log(`\n${caught}/${MUTANTS.length} mutants caught`);
  process.exit(caught === MUTANTS.length ? 0 : 1);
}

const lib = await load();
await run(lib, "Z-381: the batch queue and the families it walks");
if (failures > 0) {
  console.log(`\n${failures} FAIL`);
  process.exit(1);
}
console.log("\nALL PASS");
process.exit(0);
