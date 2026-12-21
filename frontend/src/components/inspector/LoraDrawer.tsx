/**
 * LoRA stack drawer (BOARD Z-031; family filter and search Z-172): up to three adapters, each with its own
 * weight, mounted in the inspector deck.
 *
 * The rows are a view over `useLoraStore`; the catalogue comes from `useModelStore` and is filtered to what the
 * gateway marks `role: "lora"` (`lib/lora.ts` `loraCatalogue`). A gateway with no LoRA files sends none, and the
 * drawer says exactly that rather than listing checkpoints or scene-embedding adapters that are not stackable.
 *
 * The store holds 88 adapters across six folders (`krea2`, `ltx2`, `minimax_h3`, `qwen21`, `wan`, `wan_i2v`), so
 * the list is narrowed before it is shown: by the active checkpoint's engine family ("This model"), and by a
 * search over the id and the folder. Both rules live in `lib/lora.ts`; this file holds the two controls. The
 * scope defaults to "All" on purpose - a drawer that silently hid 79 adapters the first time it opened would look
 * broken, and the user has no reason yet to trust what it kept.
 */
import { useMemo, useState } from "react";
import { Layers, Plus, Search, Trash2 } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  LORA_WEIGHT_MAX,
  LORA_WEIGHT_MIN,
  LORA_WEIGHT_STEP,
  MAX_LORAS,
  coreVerdict,
  describeLoraStack,
  doorCoverage,
  doorFit,
  doorNote,
  doorRefusedLoras,
  familyKnown,
  filterLoras,
  formatLoraWeight,
  loraCatalogue,
  loraFit,
  loraFolder,
  routeIsCore,
  routeRefusesLoras,
  stackDoorState,
} from "@/lib/lora";
import { useLoraStore } from "@/store/useLoraStore";
import { useModelStore } from "@/store/useModelStore";
import { useEngineStore } from "@/store/useEngineStore";

/**
 * How many catalogue reads one press of "Ask the core" may spend (Z-269). Fifteen fills the measured store (88
 * adapters, six per read, `20261031-184414_z247_catalogue_check_pass.json`); a read that teaches nothing twice
 * ends the loop well before this, so the cap is a ceiling, not a budget the action is expected to use.
 */
const ASK_READS_MAX = 24;

export function LoraDrawer({ className, headless = false }: { className?: string; headless?: boolean }) {
  const stack = useLoraStore((s) => s.stack);
  const add = useLoraStore((s) => s.add);
  const remove = useLoraStore((s) => s.remove);
  const setWeight = useLoraStore((s) => s.setWeight);
  const clear = useLoraStore((s) => s.clear);
  const models = useModelStore((s) => s.models);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const fetchModels = useModelStore((s) => s.fetchModels);
  // Whether a core is connected at all (Z-269 follow-up): the gateway attaches no verdict without one, so with
  // the core down the drawer can only count 0 and the ask would read the same catalogue twice and stop. Saying so
  // is better than offering a button whose only outcome is a note about having learned nothing.
  const coreConnected = useEngineStore((s) => s.engine?.coreConnected);
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState<"family" | "all">("all");
  const [asking, setAsking] = useState(false);
  const [askNote, setAskNote] = useState<string | null>(null);

  const selected = models.find((model) => model.model_id === selectedModelId) ?? null;
  const family = selected?.engine_family ?? null;
  const familyName = family;
  // A family no store folder is made for has nothing to filter on: the scope would hide all 88 and read as
  // "nothing works here". `filterLoras` makes the same call (`familyKnown`); the flag is only for the note and the
  // chip's title.
  const known = familyKnown(family);

  const all = useMemo(() => loraCatalogue(models), [models]);
  const byFolder = useMemo(
    () => filterLoras(models, { family, query, scope }),
    [models, family, query, scope]
  );
  const matchingSearch = useMemo(
    () => filterLoras(models, { family, query, scope: "all" }),
    [models, family, query]
  );
  // What the core itself says about this stack (Z-216). The folder table above is a guess about how the store is
  // laid out; this is the verdict of the code that loads the weights, and the two disagree - 39 adapters sit in
  // the folder made for `ltx25_distilled` and the core refuses 2 of them. An adapter it refuses is kept out of
  // "This model" (that chip's whole promise is "works with this checkpoint") and is never offered for adding,
  // while an adapter it was never asked about stays exactly where it was.
  const door = useMemo(() => stackDoorState(stack, models, family), [stack, models, family]);
  // Which door note is owed, if any (Z-234): an empty stack has no members for the core to have an opinion about,
  // so it gets no note at all - not the "these 0 adapters" sentence the unasked branch used to print.
  const note = doorNote(door.state, stack.length);
  const shown = byFolder;
  const refusedByDoor = useMemo(
    () => doorRefusedLoras(models, { family, query, scope }),
    [models, family, query, scope]
  );
  // The core refuses a LoRA list for every family whose adapter naming is not ported (ipc_engine.cpp:468), so a
  // stack on a native or hybrid checkpoint is a job that fails after the queue wait - except on the one family it
  // applies them for (Z-179 item 4). The family, not the mode, is what the core reads, so the predicate takes
  // both. The warning is here, before the run, not in the error.
  const refused = routeRefusesLoras(selected?.route ?? null, family) && stack.length > 0;
  // A route forced native (ZETHUS_FORCE_ROUTE=native, route.forced) gets the job as it is: the core refuses the stack and the run fails.
  // Unforced, the gateway refuses the job (Z-411 once sent it elsewhere; that route left with the Python engine).
  const forcedRoute = selected?.route?.forced === true;
  // The other side of the same gate: a core route that binds the stack as low-rank branches beside the layers.
  const applied = routeIsCore(selected?.route ?? null) && !routeRefusesLoras(selected?.route ?? null, family);
  // How much of the store the core has answered for this family (Z-269). The gateway inspects a bounded number of
  // adapters per catalogue read, so a fresh gateway answers the first batch and calls the rest unasked; the Studio
  // reads the catalogue once, so without asking again the door gate covers a handful and says nothing about the
  // rest. This is the count, and `askCore` is the bounded action that moves it.
  const coverage = useMemo(() => doorCoverage(models, family), [models, family]);
  const askCore = async () => {
    setAsking(true);
    setAskNote(null);
    let answered = coverage.answered;
    let stalled = 0;
    try {
      for (let read = 1; read <= ASK_READS_MAX; read += 1) {
        await fetchModels();
        // A read that never reached the gateway is not the core declining to answer: the store keeps its last list
        // and sets `error`, and calling that "the core stopped answering" would blame the wrong end of the pipe.
        if (useModelStore.getState().status === "error") {
          setAskNote("The gateway refused the read, so the core was not asked.");
          return;
        }
        const next = doorCoverage(useModelStore.getState().models, family);
        if (next.answered >= next.total) {
          setAskNote(`The core has answered all ${next.total} adapters.`);
          return;
        }
        if (next.answered <= answered) {
          stalled += 1;
          // Two reads in a row that taught us nothing mean the core stopped answering (no core connected, a stale
          // binary, or every remaining adapter already inspected): stop rather than spin on the same budget.
          if (stalled >= 2) {
            setAskNote(
              `The core stopped answering at ${next.answered} of ${next.total} - it answers a bounded number of adapters per read, and it gave none this time.`
            );
            return;
          }
        } else {
          stalled = 0;
        }
        answered = next.answered;
      }
      setAskNote(`Asked ${ASK_READS_MAX} times: the core has answered ${answered} of ${coverage.total}.`);
    } finally {
      setAsking(false);
    }
  };

  const stacked = new Set(stack.map((entry) => entry.id));
  const free = shown.filter(
    (model) => !stacked.has(model.model_id) && doorFit(model, family) !== "refused"
  );
  const full = stack.length >= MAX_LORAS;
  // Adapters the scope hides, with the search already applied: the number the "All" chip exists to explain. The
  // door's refusals are subtracted because `byFolder` already leaves them out of "This model" - counting them here
  // would call a refused adapter "made for another family", which is a different and false statement (Z-216).
  const hiddenByScope = matchingSearch.length - byFolder.length - refusedByDoor.length;

  // `headless`: the inspector wraps the drawer in a fold whose own row carries the title and the summary, so the
  // drawer draws just its body (the deck's own section label would say "LoRA stack" twice).
  const Frame = headless ? "div" : "section";

  return (
    <Frame className={cn(headless ? "lora-body" : "deck-sec", className)} aria-label="LoRA stack">
      {!headless && (
        <div className="deck-label">
          <span>LoRA stack</span>
          <span className="spacer" />
          <span className="lora-summary">{describeLoraStack(stack)}</span>
        </div>
      )}

      {all.length > 0 && (
        <>
          <div className="lora-tools">
            <label className="lora-search">
              <Search className="size-3" aria-hidden="true" />
              <input
                type="search"
                value={query}
                placeholder="Search LoRAs"
                aria-label="Search LoRAs"
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <div className="chips" role="radiogroup" aria-label="LoRA scope">
              <button
                type="button"
                role="radio"
                aria-checked={scope === "family"}
                aria-label="LoRAs for this model"
                title={
                  familyName === null
                    ? "The catalogue has not named this checkpoint's family yet"
                    : `Only the adapters whose store folder is made for ${familyName}; a folder this build has no table entry for is always shown`
                }
                onClick={() => setScope("family")}
                className={cn("tool sm", scope === "family" && "on")}
              >
                This model
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={scope === "all"}
                aria-label="All LoRAs"
                title="Every adapter in the store, whatever its folder"
                onClick={() => setScope("all")}
                className={cn("tool sm", scope === "all" && "on")}
              >
                All
              </button>
            </div>
          </div>
          {family !== null && coverage.missing > 0 && coreConnected === false && (
            <p className="lora-scope-note" data-lora-coverage data-lora-no-core>
              No core is connected, so there is nothing to ask: the door gate covers {coverage.answered} of{" "}
              {coverage.total} adapters until one is.
            </p>
          )}
          {family !== null && coverage.missing > 0 && coreConnected !== false && (
            <p className="lora-scope-note" data-lora-coverage>
              The core has answered {coverage.answered} of {coverage.total} adapters
              {coverage.pending > 0 ? `, ${coverage.pending} still being inspected` : ""}.{" "}
              <button
                type="button"
                className="lora-clear"
                onClick={() => void askCore()}
                disabled={asking}
                title="Read the catalogue again, which asks the core about the next batch of adapters (bounded per read)"
              >
                {asking ? "Asking…" : "Ask the core"}
              </button>
              {askNote !== null && <span> {askNote}</span>}
            </p>
          )}
          <p className="lora-scope-note">
            {shown.length} of {all.length} adapters
            {hiddenByScope > 0 ? ` · ${hiddenByScope} made for another family` : ""}
            {refusedByDoor.length > 0 ? (
              <span
                className="lora-door-count"
                data-lora-door-hidden={refusedByDoor.map((model) => model.model_id).join(",")}
                title={`The core refuses ${refusedByDoor
                  .map((model) => `${model.model_id}: ${coreVerdict(model, family)?.reason ?? "no reason given"}`)
                  .join("\n\n")}`}
              >
                {` · ${refusedByDoor.length} the core refuses`}
              </span>
            ) : (
              ""
            )}
            {scope === "family" && !known
              ? ` · no folder is made for ${familyName ?? "this checkpoint"}, so nothing is hidden`
              : ""}
          </p>
        </>
      )}

      {refused && (
        <p className="lora-note lora-refused" role="alert" data-lora-refused>
          <strong>{selected?.model_id ?? "This checkpoint"}</strong> does not take LoRAs on the native core for{" "}
          {familyName ?? "this family"}.{" "}
          {forcedRoute
            ? "This route is forced native, so the core gets the stack as it is and the run will fail. Clear the stack to run."
            : "The gateway refuses this run, so the job is not started: nothing is stripped. Clear the stack to run."}{" "}
          <button type="button" className="lora-clear" onClick={() => clear()}>
            Clear the stack
          </button>
        </p>
      )}

      {applied && note === "applies" && (
        <p className="lora-note" data-lora-applied>
          The core applies this stack as low-rank branches beside {familyName}&rsquo;s layers; the checkpoint
          weights are never rewritten.
        </p>
      )}

      {applied && note === "refused" && (
        <div className="lora-note lora-refused" role="alert" data-lora-door-refused>
          <p>
            The core refuses{" "}
            {door.refused.length === 1 ? "this adapter" : `these ${door.refused.length} adapters`} for{" "}
            {familyName ?? "this family"}, so a run with this stack is refused at the door before any work.{" "}
            <button
              type="button"
              className="lora-clear"
              onClick={() => door.refused.forEach((entry) => remove(entry.id))}
            >
              Remove {door.refused.length === 1 ? "it" : "them"}
            </button>
          </p>
          <ul className="lora-door-reasons">
            {door.refused.map((entry) => (
              // The core's sentence already names the adapter ("adapter 1 (id): ..."), so it is printed as it
              // was said rather than prefixed with the id a second time.
              <li key={entry.id} data-lora-door-reason={entry.id}>
                {entry.reason !== "" ? entry.reason : `${entry.id}: the core gave no reason`}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Z-297: the gateway now serves a row it has not finished inspecting as `pending`, which is not the same
          silence as an absent block. Saying "the core has not said" over an adapter it is inspecting right now
          tells the user nothing is happening; this branch says what is. */}
      {applied && note === "pending" && (
        <p className="lora-note" data-lora-door-pending>
          The core is still inspecting{" "}
          {door.pending.length === 1 ? "this adapter" : `these ${door.pending.length} adapters`} for{" "}
          {familyName ?? "this checkpoint"}: the answer arrives with the next catalogue read, and nothing here is
          promised until it does.
        </p>
      )}

      {applied && note === "unasked" && (
        <p className="lora-note" data-lora-door-unasked>
          This stack rides the core as low-rank branches beside {familyName ?? "this checkpoint"}&rsquo;s
          layers, but the core has not said whether{" "}
          {door.unasked.length === 1 ? "this adapter fits" : `these ${door.unasked.length} adapters fit`}:
          nothing here is promised until it answers.
        </p>
      )}

      {stack.length > 0 && (
        <div className="lora-rows">
          {stack.map((entry) => {
            const model = models.find((candidate) => candidate.model_id === entry.id) ?? null;
            const folder = loraFolder(model);
            const fit = loraFit(model, family);
            const verdict = coreVerdict(model, family);
            return (
              <div className="lora-row" key={entry.id} data-lora-row={entry.id}>
                <div className="lora-pick">
                  <select
                    className="lora-select"
                    aria-label={`LoRA ${entry.id}`}
                    value={entry.id}
                    onChange={(e) => {
                      // the select only ever offers a swap to an adapter that is not already stacked
                      const next = e.target.value;
                      if (!next || next === entry.id) return;
                      remove(entry.id);
                      add(next, entry.weight);
                    }}
                  >
                    <option value={entry.id}>{entry.id}</option>
                    {free.map((candidate) => (
                      <option key={candidate.model_id} value={candidate.model_id}>
                        {candidate.model_id}
                      </option>
                    ))}
                  </select>
                  {folder !== null && (
                    <span
                      className={cn("lora-tag", fit === "other" && "foreign")}
                      data-lora-folder={folder}
                      title={
                        fit === "other"
                          ? `From the ${folder} folder, which is not made for ${familyName ?? "this checkpoint"}`
                          : fit === "unknown"
                            ? `From the ${folder} folder; this build has no family table entry for it, so it is never filtered out`
                            : `From the ${folder} folder, made for ${familyName}`
                      }
                    >
                      {folder}
                    </span>
                  )}
                  {verdict !== null && !verdict.fit && (
                    <span
                      className="lora-tag refused"
                      data-lora-door="refused"
                      title={`The core refuses this adapter for ${familyName ?? "this checkpoint"}: ${
                        verdict.reason !== "" ? verdict.reason : "no reason given"
                      }`}
                    >
                      refused
                    </span>
                  )}
                </div>

                <div className="lora-weight">
                  <input
                    type="range"
                    min={LORA_WEIGHT_MIN}
                    max={LORA_WEIGHT_MAX}
                    step={LORA_WEIGHT_STEP}
                    value={entry.weight}
                    aria-label={`Weight for ${entry.id}`}
                    onChange={(e) => setWeight(entry.id, Number(e.target.value))}
                  />
                  <output className={cn("lora-readout", entry.weight === 0 && "muted")} data-lora-weight={entry.id}>
                    {formatLoraWeight(entry.weight)}
                  </output>
                </div>

                <button
                  type="button"
                  className="lora-remove"
                  onClick={() => remove(entry.id)}
                  aria-label={`Remove ${entry.id}`}
                  title="Remove this LoRA from the stack"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {all.length === 0 ? (
        <p className="lora-note">
          No LoRA files in the catalogue. The gateway lists an adapter with <code>role: "lora"</code> once one is
          in the weights folder; until then there is nothing to stack.
        </p>
      ) : (
        <div className="lora-foot">
          <button
            type="button"
            className="lora-add"
            disabled={full || free.length === 0}
            onClick={() => {
              const next = free[0];
              if (next) add(next.model_id);
            }}
            title={
              full
                ? `The engine stacks at most ${MAX_LORAS} LoRAs`
                : free.length === 0
                  ? query.trim() !== ""
                    ? "No adapter in scope matches that search"
                    : "Every adapter in scope is already stacked"
                  : "Add the first adapter in the list"
            }
          >
            <Plus className="size-3.5" aria-hidden="true" />
            Add LoRA
          </button>
          <span className="lora-count">
            <Layers className="size-3" aria-hidden="true" />
            {stack.length}/{MAX_LORAS}
          </span>
        </div>
      )}
    </Frame>
  );
}

export default LoraDrawer;
