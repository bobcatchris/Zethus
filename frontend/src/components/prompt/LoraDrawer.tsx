// Sliding LoRA manager drawer — ZETHUS_DESIGN_SYSTEM.md §III (Session 3)
// Right-side slide-over listing installed LoRAs with weight sliders
// (-1.0 … +2.0), per-LoRA bypass/mute and removal.
import React, { useEffect } from "react";
import {
  Eye,
  EyeOff,
  Layers,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";

export const LORA_WEIGHT_MIN = -1.0;
export const LORA_WEIGHT_MAX = 2.0;
export const LORA_WEIGHT_STEP = 0.05;

/** Matches the `loras` entry shape of GenerationParams plus an enabled flag
 *  (enabled=false bypasses the LoRA without removing it). */
export interface LoraItem {
  name: string;
  weight: number;
  enabled: boolean;
}

export interface LoraDrawerProps {
  open: boolean;
  onClose: () => void;
  loras: LoraItem[];
  onWeightChange?: (index: number, weight: number) => void;
  onToggle?: (index: number, enabled: boolean) => void;
  onRemove?: (index: number) => void;
  onAdd?: () => void;
}

function weightTone(weight: number): string {
  if (weight < 0) return "text-destructive";
  if (weight > 1.5) return "text-telemetry-amber";
  if (weight === 0) return "text-muted-foreground";
  return "text-foreground";
}

export function LoraDrawer({
  open,
  onClose,
  loras,
  onWeightChange,
  onToggle,
  onRemove,
  onAdd,
}: LoraDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  const activeCount = loras.filter((l) => l.enabled).length;

  return (
    <div
      className={`fixed inset-0 z-50 transition-[visibility] duration-300 ${
        open ? "visible pointer-events-auto" : "invisible pointer-events-none"
      }`}
      aria-hidden={!open}
    >
      {/* Scrim */}
      <div
        onClick={onClose}
        className={`absolute inset-0 bg-black/50 backdrop-blur-[2px] transition-opacity duration-200 ${
          open ? "opacity-100" : "opacity-0"
        }`}
      />

      {/* Slide-over panel */}
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="LoRA Manager"
        className={`absolute right-0 top-0 h-full w-[360px] max-w-[92vw] bg-card border-l border-border shadow-2xl flex flex-col transition-transform duration-300 ${
          open ? "translate-x-0" : "translate-x-full"
        }`}
        style={{ transitionTimingFunction: "cubic-bezier(0.16, 1, 0.3, 1)" }}
      >
        {/* Header */}
        <div className="flex h-12 flex-shrink-0 items-center justify-between px-4 border-b border-border">
          <div className="flex items-center gap-2 min-w-0">
            <Layers className="w-4 h-4 text-primary flex-shrink-0" />
            <span className="text-xs font-semibold uppercase tracking-wider text-foreground truncate">
              LoRA Manager
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-secondary text-muted-foreground border border-border/50">
              {activeCount}/{loras.length}
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            autoFocus={open}
            className="p-1 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
            title="Close (Esc)"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* LoRA cards */}
        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          {loras.length === 0 ? (
            <div className="pt-16 text-center">
              <Layers className="w-10 h-10 mx-auto text-muted-foreground/40 mb-3" />
              <p className="text-xs text-foreground font-medium">No LoRAs loaded</p>
              <p className="text-[10px] text-muted-foreground mt-1 font-mono">
                Place .safetensors files in ckpts/loras/
              </p>
            </div>
          ) : (
            loras.map((lora, index) => (
              <div
                key={`${lora.name}-${index}`}
                className={`rounded-md border border-border bg-secondary/40 p-2.5 transition-opacity ${
                  lora.enabled ? "" : "opacity-50"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-medium text-foreground truncate">
                    {lora.name}
                  </span>
                  <div className="flex items-center gap-1 flex-shrink-0">
                    {lora.weight !== 1 && (
                      <button
                        type="button"
                        onClick={() => onWeightChange?.(index, 1)}
                        className="p-1 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
                        title="Reset weight to 1.00"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onToggle?.(index, !lora.enabled)}
                      aria-pressed={!lora.enabled}
                      className="p-1 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
                      title={lora.enabled ? "Bypass LoRA" : "Enable LoRA"}
                    >
                      {lora.enabled ? (
                        <Eye className="w-3.5 h-3.5" />
                      ) : (
                        <EyeOff className="w-3.5 h-3.5 text-destructive" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onRemove?.(index)}
                      className="p-1 rounded text-muted-foreground hover:text-destructive hover:bg-secondary transition-colors"
                      title="Remove LoRA"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[9px] font-mono text-muted-foreground w-7">
                    {LORA_WEIGHT_MIN.toFixed(1)}
                  </span>
                  <input
                    type="range"
                    min={LORA_WEIGHT_MIN}
                    max={LORA_WEIGHT_MAX}
                    step={LORA_WEIGHT_STEP}
                    value={lora.weight}
                    onChange={(e) =>
                      onWeightChange?.(index, parseFloat(e.target.value))
                    }
                    className="flex-1 accent-primary h-1 bg-secondary rounded-lg cursor-pointer"
                  />
                  <span className="text-[9px] font-mono text-muted-foreground w-7 text-right">
                    +{LORA_WEIGHT_MAX.toFixed(1)}
                  </span>
                  <span
                    className={`text-[11px] font-mono font-semibold w-10 text-right tabular-nums ${weightTone(lora.weight)}`}
                  >
                    {lora.weight.toFixed(2)}
                  </span>
                </div>
              </div>
            ))
          )}
        </div>

        {/* Footer */}
        <div className="flex-shrink-0 border-t border-border p-3 space-y-2">
          {onAdd && (
            <button
              type="button"
              onClick={onAdd}
              className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md border border-dashed border-border hover:border-primary/60 hover:text-primary text-muted-foreground text-xs font-medium transition-colors"
            >
              <Plus className="w-3.5 h-3.5" />
              Add LoRA
            </button>
          )}
          <p className="text-[10px] font-mono text-muted-foreground text-center">
            {activeCount} active / {loras.length} loaded
          </p>
        </div>
      </aside>
    </div>
  );
}
