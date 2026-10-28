/**
 * LoRA stack drawer (BOARD Z-031): up to three adapters, each with its own weight, mounted in the inspector deck.
 *
 * The rows are a view over `useLoraStore`; the catalogue comes from `useModelStore` and is filtered to what the
 * gateway marks `role: "lora"` (`lib/lora.ts` `loraCatalogue`). A gateway with no LoRA files sends none, and the
 * drawer says exactly that rather than listing checkpoints or scene-embedding adapters that are not stackable.
 */
import { useMemo } from "react";
import { Layers, Plus, Trash2 } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  LORA_WEIGHT_MAX,
  LORA_WEIGHT_MIN,
  LORA_WEIGHT_STEP,
  MAX_LORAS,
  describeLoraStack,
  formatLoraWeight,
  loraCatalogue,
} from "@/lib/lora";
import { useLoraStore } from "@/store/useLoraStore";
import { useModelStore } from "@/store/useModelStore";

export function LoraDrawer({ className }: { className?: string }) {
  const stack = useLoraStore((s) => s.stack);
  const add = useLoraStore((s) => s.add);
  const remove = useLoraStore((s) => s.remove);
  const setWeight = useLoraStore((s) => s.setWeight);
  const models = useModelStore((s) => s.models);

  const available = useMemo(() => loraCatalogue(models), [models]);
  const stacked = new Set(stack.map((entry) => entry.id));
  const free = available.filter((model) => !stacked.has(model.model_id));
  const full = stack.length >= MAX_LORAS;

  return (
    <section className={cn("deck-sec", className)} aria-label="LoRA stack">
      <div className="deck-label">
        <span>LoRA stack</span>
        <span className="spacer" />
        <span className="lora-summary">{describeLoraStack(stack)}</span>
      </div>

      {stack.length > 0 && (
        <div className="lora-rows">
          {stack.map((entry) => (
            <div className="lora-row" key={entry.id} data-lora-row={entry.id}>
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
                {free.map((model) => (
                  <option key={model.model_id} value={model.model_id}>
                    {model.model_id}
                  </option>
                ))}
              </select>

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
          ))}
        </div>
      )}

      {available.length === 0 ? (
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
                  ? "Every installed LoRA is already stacked"
                  : "Add a LoRA to the stack"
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
    </section>
  );
}

export default LoraDrawer;
