// Dynamic Model Selector — replaces the hardcoded preset cards.
//
// Lists the checkpoints the engine renders with (GET /api/v1/models, role
// "checkpoint"), grouped by family (Wan 2.2 / 2.1, MiniMax H3, LTX-Video 2.5 /
// 2.3, Sulphur, Qwen Image 2.1, ...) with quantization tags and on-disk sizes.
// Selecting a row updates the model store, which drives GenerationParams.model_id
// app-wide. The raw files of the weight store (text encoders, vocoders,
// segmenters, ...) are listed only behind the advanced "Show all" switch, as
// greyed rows that cannot be picked.
import { useEffect, useMemo, useState } from "react";
import { Check, RefreshCw, Search, Boxes, CircleAlert } from "lucide-react";
import {
  familyLabelOf,
  groupModels,
  isCheckpoint,
  isRunnable,
  listModels,
  ROUTE_BADGE_WORD,
  routeBadgeOf,
  routeTooltipOf,
  useModelStore,
  type RouteBadge,
} from "@/store/useModelStore";
import type { ModelInfo } from "@/types/zethus";
import { PRECISION_PILL_TONE, precisionOf } from "@/lib/precision";
import { cn } from "@/lib/utils";

/** Rotating telemetry accents for family headers. */
const GROUP_ACCENTS = [
  "text-telemetry-cyan",
  "text-telemetry-emerald",
  "text-telemetry-violet",
  "text-telemetry-amber",
];

/** Capability taglines shown beside family labels. */
const FAMILY_TAGLINES: Record<string, string> = {
  "Wan 2.2": "Cinematic 14B",
  "Wan 2.1": "Cinematic",
  "LTX-Video 2.5": "22B",
  "LTX-Video 2.3": "Video DiT",
  "LTX-Video": "Video DiT",
  "MiniMax H3": "Joint Audio-Video 33B",
  Sulphur: "Video DiT 22B",
  "Qwen Image 2.1": "Image",
};

/**
 * Hardware execution tier shown on each row: the precision the checkpoint really runs in (Z-035), or its GGUF
 * quantization when the five precision badges do not name it.
 */
function tierLabelOf(quant: string): string {
  const precision = precisionOf(quant);
  if (precision !== null) return precision;
  const q = quant.toLowerCase();
  if (/^q[2-8]_k/.test(q)) return `GGUF ${quant.toUpperCase()}`;
  return quant;
}

const TIER_BADGE_STYLES: Record<string, string> = PRECISION_PILL_TONE;

function tierBadgeClass(tier: string): string {
  if (TIER_BADGE_STYLES[tier]) return TIER_BADGE_STYLES[tier];
  if (tier.startsWith("GGUF")) {
    return "border-border/70 bg-secondary text-muted-foreground";
  }
  return "border-border/60 bg-secondary text-muted-foreground";
}

/** Why a raw file cannot be picked (the row's tooltip). */
function rawTitle(model: ModelInfo): string {
  if (model.engine_family) {
    return `${familyLabelOf(model)} renders with its main checkpoint; this file is not picked on its own`;
  }
  return "Raw weights (text encoder, vocoder, segmenter, adapter, ...): not a checkpoint that renders on its own";
}

/**
 * The route badge's tone (Z-121): cyan for the native core, amber for the hybrid label, quiet for a checkpoint no
 * core route takes - the same three tones the engine pill and the stage receipt use, so one colour means one
 * engine everywhere. The word on the badge is `ROUTE_BADGE_WORD`'s (a `legacy` decision draws NONE, not WORKER:
 * nothing renders it).
 */
const ROUTE_BADGE_TONE: Record<RouteBadge, string> = {
  NATIVE: "border-telemetry-cyan/45 bg-telemetry-cyan/10 text-telemetry-cyan",
  HYBRID: "border-telemetry-amber/45 bg-telemetry-amber/10 text-telemetry-amber",
  WORKER: "border-border bg-secondary text-muted-foreground",
};

function ModelRow({
  model,
  selected,
  onSelect,
}: {
  model: ModelInfo;
  selected: boolean;
  onSelect: () => void;
}) {
  const raw = !isCheckpoint(model);
  // A raw file has no pipeline of its own, so it has no route to badge; nor does a checkpoint on a gateway that
  // publishes no routing yet. Either way the row shows no badge rather than a guess.
  const routeBadge = raw ? null : routeBadgeOf(model);
  return (
    <button
      type="button"
      aria-pressed={raw ? undefined : selected}
      aria-disabled={raw || undefined}
      onClick={raw ? undefined : onSelect}
      title={raw ? rawTitle(model) : model.relative_path}
      className={cn(
        "group flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left transition-colors",
        raw
          ? "cursor-default border-transparent opacity-60"
          : cn(
              "cursor-pointer",
              selected
                ? "border-telemetry-cyan/60 bg-telemetry-cyan/5"
                : "border-transparent hover:bg-secondary/50"
            )
      )}
    >
      <span
        className={cn(
          "flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border",
          raw
            ? "border-dashed border-border text-transparent"
            : selected
              ? "border-telemetry-cyan bg-telemetry-cyan/20 text-telemetry-cyan"
              : "border-border text-transparent group-hover:border-primary/40"
        )}
      >
        <Check className="h-2.5 w-2.5" />
      </span>
      <span
        className={cn(
          "min-w-0 flex-1 truncate font-mono text-[11px]",
          selected && !raw
            ? "text-foreground"
            : cn("text-muted-foreground", !raw && "group-hover:text-foreground")
        )}
      >
        {model.model_id}
      </span>
      {/* Where this checkpoint's jobs run, in one word; the tooltip carries the gateway's reason and the
          pipeline's parts (Z-121). Six characters wide, so it costs the id a fixed 44 px and nothing else. */}
      {routeBadge !== null && (
        <span
          data-route={routeBadge}
          title={routeTooltipOf(model)}
          className={cn(
            "w-11 shrink-0 rounded border px-1 py-px text-center font-mono text-[9px] font-semibold",
            ROUTE_BADGE_TONE[routeBadge]
          )}
        >
          {ROUTE_BADGE_WORD[routeBadge]}
        </span>
      )}
      {!isRunnable(model) ? (
        <span
          title="Cataloged, but the engine has no pipeline for this checkpoint yet"
          className="shrink-0 rounded border border-telemetry-amber/40 bg-telemetry-amber/10 px-1 py-px font-mono text-[9px] font-semibold text-telemetry-amber"
        >
          SOON
        </span>
      ) : (
        raw && (
          <span className="shrink-0 rounded border border-border bg-secondary px-1 py-px font-mono text-[9px] font-semibold text-muted-foreground">
            RAW
          </span>
        )
      )}
      <span
        title={`Execution tier: ${model.quant}`}
        className={cn(
          "shrink-0 rounded border px-1 py-px font-mono text-[9px] font-semibold",
          tierBadgeClass(tierLabelOf(model.quant))
        )}
      >
        {tierLabelOf(model.quant)}
      </span>
      <span className="w-12 shrink-0 text-right font-mono text-[9px] text-muted-foreground">
        {model.size_gb >= 10
          ? `${model.size_gb.toFixed(0)} GB`
          : `${model.size_gb.toFixed(1)} GB`}
      </span>
    </button>
  );
}

export interface ModelSelectorProps {
  /** Fetch the catalogue on mount (default true; skip when a parent already did). */
  fetchOnMount?: boolean;
  className?: string;
}

export function ModelSelector({ fetchOnMount = true, className }: ModelSelectorProps) {
  const models = useModelStore((s) => s.models);
  const status = useModelStore((s) => s.status);
  const error = useModelStore((s) => s.error);
  const ckptsDir = useModelStore((s) => s.ckptsDir);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const showAll = useModelStore((s) => s.showAll);
  const setShowAll = useModelStore((s) => s.setShowAll);
  const fetchModels = useModelStore((s) => s.fetchModels);
  const selectModel = useModelStore((s) => s.selectModel);

  const [query, setQuery] = useState("");

  useEffect(() => {
    if (fetchOnMount && status === "idle") void fetchModels();
  }, [fetchOnMount, status, fetchModels]);

  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;

  const view = useMemo(() => listModels(models, query, showAll), [models, query, showAll]);
  const groups = useMemo(() => groupModels(view.shown), [view.shown]);

  return (
    <div className={cn("space-y-2", className)}>
      {/* Current selection summary */}
      <div className="flex items-center gap-2 rounded-md border border-border bg-secondary/40 px-2.5 py-2">
        <Boxes className="h-3.5 w-3.5 shrink-0 text-primary" />
        <span className="w-14 shrink-0 text-[9px] font-semibold uppercase tracking-widest text-muted-foreground">
          Active
        </span>
        {selectedModel ? (
          <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-foreground">
            {selectedModel.model_id}
          </span>
        ) : (
          <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-muted-foreground">
            {status === "loading" ? "scanning ckpts/..." : "no checkpoint selected"}
          </span>
        )}
      </div>

      {/* Search */}
      <div className="flex items-center gap-2 rounded-md border border-border bg-secondary/40 px-2 py-1.5 focus-within:border-primary/50">
        <Search className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter checkpoints..."
          aria-label="Filter model checkpoints"
          className="w-full bg-transparent text-xs text-foreground outline-none placeholder:text-muted-foreground/60"
        />
        <button
          type="button"
          onClick={() => void fetchModels()}
          disabled={status === "loading"}
          title="Rescan ckpts/ directory"
          className="shrink-0 cursor-pointer text-muted-foreground transition-colors hover:text-foreground disabled:opacity-40"
        >
          <RefreshCw className={cn("h-3.5 w-3.5", status === "loading" && "animate-spin")} />
        </button>
      </div>

      {/* Advanced: also list the raw files of the weight store (greyed, not selectable) */}
      {view.rawTotal > 0 && (
        <div className="flex items-center justify-between gap-2 px-0.5">
          <button
            type="button"
            role="switch"
            aria-checked={showAll}
            onClick={() => setShowAll(!showAll)}
            title="Also list raw weights (text encoders, vocoders, segmenters, adapters). They are shown for reference and cannot be picked."
            className="flex cursor-pointer items-center gap-2 text-[10px] font-medium text-muted-foreground transition-colors hover:text-foreground"
          >
            <span
              aria-hidden="true"
              className={cn(
                "relative h-3.5 w-6 shrink-0 rounded-full border transition-colors",
                showAll
                  ? "border-telemetry-cyan/60 bg-telemetry-cyan/20"
                  : "border-border bg-secondary"
              )}
            >
              <span
                className={cn(
                  "absolute top-px size-2.5 rounded-full transition-all",
                  showAll ? "left-[11px] bg-telemetry-cyan" : "left-px bg-muted-foreground/70"
                )}
              />
            </span>
            Show all
          </button>
          <span className="font-mono text-[9px] text-muted-foreground">
            {view.rawTotal} raw {showAll ? "listed" : "hidden"}
          </span>
        </div>
      )}

      {/* Catalogue. The sentence is the store's own and says which failure it is - a gateway that answered
          with an error, one that is away, or one that never answered - so it is not prefixed with a claim
          that may be false. RETRY is the way out of all three (Z-292 criterion 6). */}
      {status === "error" ? (
        <div className="flex flex-col items-center gap-1.5 rounded-md border border-border p-4 text-center">
          <CircleAlert className="h-4 w-4 text-telemetry-amber" />
          <p className="text-[11px] text-muted-foreground">{error}</p>
          <button
            type="button"
            onClick={() => void fetchModels()}
            className="cursor-pointer rounded border border-border bg-secondary px-2 py-1 text-[10px] font-semibold text-muted-foreground transition-colors hover:text-foreground"
          >
            RETRY
          </button>
        </div>
      ) : models.length === 0 && status === "ready" ? (
        <div className="flex flex-col items-center gap-1.5 rounded-md border border-dashed border-border p-4 text-center">
          <Boxes className="h-4 w-4 text-muted-foreground/50" />
          <p className="text-[11px] text-muted-foreground">
            No checkpoints found. Drop .safetensors / .gguf files into ckpts/ and rescan.
          </p>
          {ckptsDir && (
            <p className="break-all font-mono text-[9px] text-muted-foreground/70">
              {ckptsDir}
            </p>
          )}
        </div>
      ) : status === "loading" && models.length === 0 ? (
        <div className="flex items-center justify-center gap-2 rounded-md border border-dashed border-border p-4">
          <RefreshCw className="h-3.5 w-3.5 animate-spin text-muted-foreground" />
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            Scanning checkpoints
          </span>
        </div>
      ) : (
        <div className="max-h-72 space-y-2.5 overflow-y-auto pr-1">
          {groups.map((group, gi) => (
            <div key={group.label}>
              <div className="mb-1 flex items-center gap-2">
                <span
                  className={cn(
                    "text-[9px] font-semibold uppercase tracking-widest",
                    GROUP_ACCENTS[gi % GROUP_ACCENTS.length]
                  )}
                >
                  {group.label}
                </span>
                {FAMILY_TAGLINES[group.label] && (
                  <span className="shrink-0 text-[9px] text-muted-foreground/80">
                    {FAMILY_TAGLINES[group.label]}
                  </span>
                )}
                <span className="h-px flex-1 bg-border/60" />
                <span className="font-mono text-[9px] text-muted-foreground">
                  {group.models.length}
                </span>
              </div>
              <div className="space-y-0.5">
                {group.models.map((model) => (
                  <ModelRow
                    key={model.model_id}
                    model={model}
                    selected={model.model_id === selectedModelId}
                    onSelect={() => selectModel(model.model_id)}
                  />
                ))}
              </div>
            </div>
          ))}
          {groups.length === 0 && (
            <div className="space-y-1 py-3 text-center text-[11px] text-muted-foreground">
              <p>
                {query.trim()
                  ? "No checkpoints match this filter."
                  : "No checkpoint the engine can render with."}
              </p>
              {view.rawHidden > 0 && (
                <button
                  type="button"
                  onClick={() => setShowAll(true)}
                  className="cursor-pointer font-medium text-telemetry-cyan hover:underline"
                >
                  Show all to see {view.rawHidden} raw {view.rawHidden === 1 ? "file" : "files"}
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
