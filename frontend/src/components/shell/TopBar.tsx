// Compact 44px studio strip: the Zethus Studio mark on the left, the live
// hardware status pill and a settings popover on the right (in the dev
// server's LAN mode, a phone button between them shows the QR code that opens
// the studio on a phone). The popover owns
// the persisted generation defaults (steps, guidance, telemetry cache, the
// negative prompt) and the color theme — everything the Composer dispatch
// reads at generate time.
import { useEffect, useRef, useState } from "react";
import { Aperture, Plus, Settings2 } from "lucide-react";
import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { ThemeToggle } from "@/components/common/ThemeToggle";
import { PhoneAccess } from "@/components/shell/PhoneAccess";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useStudioStore } from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";
import { cn } from "@/lib/utils";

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
  format: (value: number) => string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          {label}
        </span>
        <span className="font-mono text-[11px] font-semibold text-foreground">
          {format(value)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label={label}
        className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
      />
    </div>
  );
}

export function TopBar() {
  const telemetry = useZethusStore((s) => s.telemetry);
  const newSession = useStudioStore((s) => s.newSession);

  const steps = useSettingsStore((s) => s.steps);
  const cfgScale = useSettingsStore((s) => s.cfgScale);
  const teacacheEnabled = useSettingsStore((s) => s.teacacheEnabled);
  const negativePrompt = useSettingsStore((s) => s.negativePrompt);
  const setSteps = useSettingsStore((s) => s.setSteps);
  const setCfgScale = useSettingsStore((s) => s.setCfgScale);
  const setTeacacheEnabled = useSettingsStore((s) => s.setTeacacheEnabled);
  const setNegativePrompt = useSettingsStore((s) => s.setNegativePrompt);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const settingsRef = useRef<HTMLDivElement>(null);

  const isGenerating =
    telemetry?.status === "loading" ||
    telemetry?.status === "enhancing" ||
    telemetry?.status === "denoising" ||
    telemetry?.status === "decoding_vae";

  // Close the settings popover when clicking anywhere outside it.
  useEffect(() => {
    if (!settingsOpen) return;
    // pointerdown, not mousedown: a tap on a bare patch of page raises no mouse event on iOS
    const onDown = (e: PointerEvent) => {
      if (!settingsRef.current?.contains(e.target as Node)) setSettingsOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSettingsOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [settingsOpen]);

  return (
    <header className="relative z-20 flex h-11 shrink-0 select-none items-center justify-between gap-3 border-b border-border/60 bg-background/70 pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] backdrop-blur-md">
      {/* Left: Zethus Studio mark, and "+ New" (the shots on the stage are saved; a clean session starts) */}
      <div className="flex min-w-0 items-center gap-2">
        <span className="flex size-6 shrink-0 items-center justify-center rounded-md bg-primary/15 text-primary">
          <Aperture className="size-3.5" />
        </span>
        <span className="text-sm font-bold tracking-[0.18em] text-foreground">
          ZETHUS
          <span className="ml-1.5 font-normal tracking-normal text-muted-foreground max-[380px]:hidden">
            Studio
          </span>
        </span>
        <button
          type="button"
          onClick={newSession}
          title="New project - save the shots on the stage and start a clean session"
          aria-label="New project"
          className="tool ml-1"
        >
          <Plus className="size-3.5" />
          <span className="max-[480px]:hidden">New</span>
        </button>
      </div>

      {/* Right: live hardware pill + settings */}
      <div className="flex items-center gap-2">
        <HardwareStatusPill
          isGenerating={isGenerating}
          phase={telemetry?.status}
          currentStep={telemetry?.step ?? 0}
          totalSteps={telemetry?.total_steps ?? 0}
          stepTime={telemetry?.step_time_s ?? 0}
          dedicatedVramMb={telemetry?.vram_dedicated_mb ?? 0}
          sharedVramMb={telemetry?.vram_shared_mb ?? 0}
          tflops={telemetry?.tflops_sustained ?? 0}
        />

        <PhoneAccess />

        <div ref={settingsRef} className="relative">
          <button
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            aria-expanded={settingsOpen}
            aria-haspopup="dialog"
            title="Studio Settings"
            className={cn(
              "flex size-8 cursor-pointer items-center justify-center rounded-full transition-colors [@media(pointer:coarse)]:size-10",
              settingsOpen
                ? "bg-secondary text-foreground"
                : "text-muted-foreground hover:bg-secondary/80 hover:text-foreground"
            )}
          >
            <Settings2 className="size-4" />
          </button>

          {settingsOpen && (
            <div
              role="dialog"
              aria-label="Studio settings"
              className="absolute right-0 top-full z-50 mt-2 w-80 max-w-[calc(100vw-1.5rem)] space-y-4 rounded-2xl border border-border bg-studio-900/95 p-4 shadow-2xl backdrop-blur-xl"
            >
              <div className="flex items-center justify-between border-b border-border pb-3">
                <span className="text-xs font-semibold text-foreground">
                  Studio Settings
                </span>
                <span className="font-mono text-[9px] text-muted-foreground">
                  gfx1100
                </span>
              </div>

              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                  Theme
                </span>
                <ThemeToggle />
              </div>

              <SliderRow
                label="Steps"
                value={steps}
                min={4}
                max={30}
                step={1}
                format={(v) => `${v}`}
                onChange={setSteps}
              />
              <SliderRow
                label="Guidance"
                value={cfgScale}
                min={0}
                max={10}
                step={0.5}
                format={(v) => v.toFixed(1)}
                onChange={setCfgScale}
              />

              <button
                type="button"
                onClick={() => setTeacacheEnabled(!teacacheEnabled)}
                aria-pressed={teacacheEnabled}
                className="flex w-full cursor-pointer items-center justify-between"
              >
                <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                  Inference Cache
                </span>
                <span
                  className={cn(
                    "flex h-5 w-9 items-center rounded-full border px-0.5 transition-colors",
                    teacacheEnabled
                      ? "justify-end border-primary/60 bg-primary/25"
                      : "justify-start border-border bg-secondary"
                  )}
                >
                  <span
                    className={cn(
                      "size-3.5 rounded-full transition-colors",
                      teacacheEnabled ? "bg-primary" : "bg-muted-foreground/60"
                    )}
                  />
                </span>
              </button>

              <div className="space-y-1.5">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                  Negative Prompt
                </span>
                <textarea
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  placeholder="Styles and artifacts to avoid..."
                  rows={2}
                  aria-label="Negative prompt"
                  className="w-full resize-none rounded-lg border border-border bg-secondary/40 px-2.5 py-1.5 text-xs leading-snug text-foreground outline-none transition-colors placeholder:text-muted-foreground/60 focus:border-primary/50"
                />
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
