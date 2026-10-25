import { X, Layers, PenLine, SlidersHorizontal, Boxes } from "lucide-react";
import type { LoraItem } from "@/components/prompt/LoraDrawer";
import {
  LORA_WEIGHT_MAX,
  LORA_WEIGHT_MIN,
  LORA_WEIGHT_STEP,
} from "@/components/prompt/LoraDrawer";
import { PromptLab, type AspectRatioOption } from "@/components/prompt/PromptLab";
import { ControlImagePanel } from "@/components/prompt/ControlImagePanel";
import { ModelSelector } from "@/components/models/ModelSelector";
import { cn } from "@/lib/utils";

/**
 * Studio Settings Drawer (Director Mode, Progressive Disclosure pillar).
 * Right slide-over glass drawer holding the advanced knobs: LoRA stack,
 * CFG scale, TeaCache, negative prompt, and the preset deck. 95% of users
 * never open it; pro directors get complete control.
 */

function SectionLabel({
  icon: Icon,
  children,
}: {
  icon: typeof Layers;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center gap-2 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
      <Icon className="h-3.5 w-3.5 text-primary" />
      {children}
    </div>
  );
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-28 shrink-0 text-[11px] text-muted-foreground">
        {label}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="h-1 flex-1 cursor-pointer rounded-lg bg-secondary accent-primary"
      />
      <span className="w-12 text-right font-mono text-[11px] font-semibold text-foreground">
        {format(value)}
      </span>
    </div>
  );
}

interface StudioSettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  /** Authored prompt (shared with the command dock) */
  prompt: string;
  onPromptChange: (v: string) => void;
  /** Aspect selection shared with the dock's aspect pill */
  aspectId?: string;
  onAspectChange?: (aspect: AspectRatioOption) => void;
  /** Fired when a dropped control image's natural ratio is detected */
  onAspectDetected?: (aspectId: string) => void;
  /** LoRA stack */
  loras: LoraItem[];
  onLoraWeightChange: (index: number, weight: number) => void;
  onLoraToggle: (index: number, enabled: boolean) => void;
  onLoraRemove: (index: number) => void;
  /** Advanced sampler controls */
  negativePrompt: string;
  onNegativePromptChange: (v: string) => void;
  cfgScale: number;
  onCfgScaleChange: (v: number) => void;
  steps: number;
  onStepsChange: (v: number) => void;
  teacacheEnabled: boolean;
  onTeacacheEnabledChange: (v: boolean) => void;
  teacacheThreshold: number;
  onTeacacheThresholdChange: (v: number) => void;
}

export function StudioSettingsDrawer({
  open,
  onClose,
  prompt,
  onPromptChange,
  aspectId,
  onAspectChange,
  onAspectDetected,
  loras,
  onLoraWeightChange,
  onLoraToggle,
  onLoraRemove,
  negativePrompt,
  onNegativePromptChange,
  cfgScale,
  onCfgScaleChange,
  steps,
  onStepsChange,
  teacacheEnabled,
  onTeacacheEnabledChange,
  teacacheThreshold,
  onTeacacheThresholdChange,
}: StudioSettingsDrawerProps) {
  return (
    <>
      {/* Scrim */}
      <div
        onClick={onClose}
        className={cn(
          "fixed inset-0 z-40 bg-black/40 backdrop-blur-[2px] transition-opacity duration-300",
          open ? "opacity-100" : "pointer-events-none opacity-0"
        )}
      />

      {/* Drawer panel */}
      <aside
        className={cn(
          "fixed inset-y-0 right-0 z-50 flex w-[420px] max-w-[92vw] flex-col border-l border-border bg-card/95 backdrop-blur-xl transition-transform duration-300 ease-out",
          open ? "translate-x-0" : "translate-x-full"
        )}
        aria-hidden={!open}
      >
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-primary" />
            <span className="text-sm font-semibold tracking-wide text-foreground">
              Studio Settings
            </span>
          </div>
          <button
            onClick={onClose}
            className="cursor-pointer rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            title="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto p-4">
          {/* Prompt Lab & conditioning images */}
          <section className="space-y-3">
            <SectionLabel icon={PenLine}>Prompt &amp; Conditioning</SectionLabel>
            <PromptLab
              prompt={prompt}
              negativePrompt={negativePrompt}
              aspectId={aspectId}
              onPromptChange={onPromptChange}
              onNegativePromptChange={onNegativePromptChange}
              onAspectChange={onAspectChange}
              defaultOpen={false}
            />
            <ControlImagePanel
              id="control-pose"
              label="ControlNet Reference"
              type="Pose / Depth / Canny"
              prompt={prompt}
              onPromptChange={onPromptChange}
              onAspectDetected={onAspectDetected}
              defaultOpen={false}
            />
            <ControlImagePanel
              id="control-face"
              label="Face Likeness Reference"
              type="Identity / Portrait"
              prompt={prompt}
              onPromptChange={onPromptChange}
              onAspectDetected={onAspectDetected}
              defaultOpen={false}
            />
          </section>

          {/* Dynamic model catalogue */}
          <section className="space-y-3">
            <SectionLabel icon={Boxes}>Model Selector</SectionLabel>
            <ModelSelector />
          </section>

          {/* LoRA stack */}
          <section className="space-y-3">
            <SectionLabel icon={Layers}>LoRA Stack</SectionLabel>
            {loras.length === 0 && (
              <p className="rounded-lg border border-dashed border-border p-3 text-center text-[11px] text-muted-foreground">
                No LoRAs loaded
              </p>
            )}
            {loras.map((lora, i) => (
              <div
                key={lora.name}
                className="space-y-2 rounded-lg border border-border bg-secondary/30 p-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={cn(
                      "truncate font-mono text-[11px]",
                      lora.enabled
                        ? "text-foreground"
                        : "text-muted-foreground line-through"
                    )}
                    title={lora.name}
                  >
                    {lora.name}
                  </span>
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      onClick={() => onLoraToggle(i, !lora.enabled)}
                      className={cn(
                        "rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold transition-colors",
                        lora.enabled
                          ? "border-telemetry-emerald/40 bg-telemetry-emerald/10 text-telemetry-emerald"
                          : "border-border bg-secondary text-muted-foreground"
                      )}
                    >
                      {lora.enabled ? "ON" : "OFF"}
                    </button>
                    <button
                      onClick={() => onLoraRemove(i)}
                      className="rounded px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground transition-colors hover:text-destructive"
                    >
                      REMOVE
                    </button>
                  </div>
                </div>
                <SliderRow
                  label="Weight"
                  value={lora.weight}
                  min={LORA_WEIGHT_MIN}
                  max={LORA_WEIGHT_MAX}
                  step={LORA_WEIGHT_STEP}
                  format={(v) => v.toFixed(2)}
                  onChange={(v) => onLoraWeightChange(i, v)}
                />
              </div>
            ))}
          </section>

          {/* Advanced sampler */}
          <section className="space-y-3">
            <SectionLabel icon={SlidersHorizontal}>Advanced</SectionLabel>
            <div className="space-y-3 rounded-lg border border-border bg-secondary/30 p-3">
              <SliderRow
                label="CFG Scale"
                value={cfgScale}
                min={0}
                max={10}
                step={0.1}
                format={(v) => v.toFixed(1)}
                onChange={onCfgScaleChange}
              />
              <SliderRow
                label="Steps"
                value={steps}
                min={4}
                max={40}
                step={1}
                format={(v) => v.toFixed(0)}
                onChange={onStepsChange}
              />
              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-muted-foreground">
                  TeaCache
                </span>
                <button
                  onClick={() => onTeacacheEnabledChange(!teacacheEnabled)}
                  className={cn(
                    "cursor-pointer rounded border px-2 py-0.5 font-mono text-[10px] font-semibold transition-colors",
                    teacacheEnabled
                      ? "border-telemetry-violet/40 bg-telemetry-violet/15 text-telemetry-violet"
                      : "border-border bg-secondary text-muted-foreground"
                  )}
                >
                  {teacacheEnabled ? "ON" : "OFF"}
                </button>
              </div>
              {teacacheEnabled && (
                <SliderRow
                  label="Threshold"
                  value={teacacheThreshold}
                  min={0.05}
                  max={0.3}
                  step={0.01}
                  format={(v) => v.toFixed(2)}
                  onChange={onTeacacheThresholdChange}
                />
              )}
            </div>
          </section>

          {/* Negative prompt */}
          <section className="space-y-2">
            <SectionLabel icon={X}>Negative Prompt</SectionLabel>
            <textarea
              value={negativePrompt}
              onChange={(e) => onNegativePromptChange(e.target.value)}
              placeholder="blurry, watermark, low resolution, distorted hands..."
              rows={3}
              className="w-full resize-none rounded-lg border border-border bg-secondary/40 p-2.5 text-xs text-foreground outline-none placeholder:text-muted-foreground/60 focus:border-primary/50"
            />
          </section>
        </div>
      </aside>
    </>
  );
}
