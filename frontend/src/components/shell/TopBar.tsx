// Compact 44px strip above the stage: the sidebar's toggle and the Zethus Studio mark while the sidebar is not
// docked (the docked sidebar carries both), "+ New", the title of the project on the stage, and on the right the
// phone button (in the dev server's LAN mode: it shows the QR code that opens the studio on a phone), the
// settings popover and the inspector's toggle. The popover owns the persisted generation defaults (steps,
// guidance, the inference cache) and the color theme: everything the inspector's dispatch reads at generate time.
import { useEffect, useRef, useState } from "react";
import { Aperture, PanelLeft, PanelRight, Plus, Settings2 } from "lucide-react";
import { ThemeToggle } from "@/components/common/ThemeToggle";
import { EngineStatusPill } from "@/components/shell/EngineStatusPill";
import { HardwareSettings } from "@/components/shell/HardwareSettings";
import { PhoneAccess } from "@/components/shell/PhoneAccess";
import { cardArchLabels } from "@/lib/engineSettings";
import { cfgReadout, stepsReadout } from "@/lib/samplingChoice";
import { sessionTitle } from "@/lib/sessions";
import { SKIP_STEPS_STRENGTHS, stepCacheControl } from "@/lib/stepCache";
import { useShellMode } from "@/lib/useShell";
import { useEngineStore } from "@/store/useEngineStore";
import { useModelStore } from "@/store/useModelStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useShellStore } from "@/store/useShellStore";
import { useStudioStore } from "@/store/useStudioStore";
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
  const mode = useShellMode();
  const toggle = useShellStore((s) => s.toggle);
  const newSession = useStudioStore((s) => s.newSession);
  const title = useStudioStore((s) => sessionTitle({ name: s.sessionName, items: s.items }));

  const steps = useSettingsStore((s) => s.steps);
  const cfgScale = useSettingsStore((s) => s.cfgScale);
  const skipStepsStrength = useSettingsStore((s) => s.skipStepsStrength);
  const setSteps = useSettingsStore((s) => s.setSteps);
  const setCfgScale = useSettingsStore((s) => s.setCfgScale);
  // The popover has no model context, so it cannot name a family's own count (the inspector can, from the
  // catalogue). Both sliders therefore print "auto" while the Studio holds no choice of its own, and the handle
  // parks at the gateway's own default rather than at a number the run will not use (Z-184, samplingChoice.ts).
  const stepsShown = stepsReadout(steps, null);
  const cfgShown = cfgReadout(cfgScale);
  const setSkipStepsStrength = useSettingsStore((s) => s.setSkipStepsStrength);
  // The inference cache is a capability, not a preference: the catalogue publishes `features.step_cache` per
  // family and says "none" for all 15, because neither engine reads the flag the switch sets (Z-201,
  // lib/stepCache.ts). Offering the switch anyway would promise a speed-up on every family and deliver none,
  // so it is shown only once a family publishes one, and the note takes its place until then.
  const familyDefaults = useModelStore((s) => s.familyDefaults);
  const cacheControl = stepCacheControl(Object.values(familyDefaults).map((d) => d.stepCache));

  // The tag beside the popover's title names the card's architecture: gfx1100 for the RX 7900 XTX this studio was drawn
  // for (and until the worker reports a card), the driver backend of any other card (lib/engineSettings cardArchLabels).
  const hardware = useEngineStore((s) => s.hardware);
  const archTag = cardArchLabels(hardware).tag;

  const [settingsOpen, setSettingsOpen] = useState(false);
  const settingsRef = useRef<HTMLDivElement>(null);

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

  const sidebarDocked = mode.sidebar === "docked";

  return (
    <header className="topbar">
      {/* Left: the sidebar's toggle and the mark while the sidebar is not docked, "+ New", the project's title */}
      <div className="top-left">
        {!sidebarDocked && (
          <>
            <button
              type="button"
              className="icon-btn sm"
              onClick={() => toggle("sidebar")}
              aria-pressed={mode.sidebar !== "hidden"}
              title="Projects and All Media (Ctrl+B)"
              aria-label="Projects and All Media"
            >
              <PanelLeft className="size-4" />
            </button>
            <span className="brand-mark" aria-hidden="true">
              <Aperture className="size-3.5" />
            </span>
            <span className="brand-name max-[480px]:hidden">
              ZETHUS<span className="brand-sub max-[640px]:hidden"> Studio</span>
            </span>
          </>
        )}
        <button
          type="button"
          onClick={newSession}
          title="New project - save the shots on the stage and start a clean canvas"
          aria-label="New project"
          className="tool"
        >
          <Plus className="size-3.5" />
          <span className="max-[480px]:hidden">New</span>
        </button>
        <span className="top-title" title={title}>
          {title}
        </span>
      </div>

      {/* Right: which engine is running, phone link, settings, the inspector's toggle */}
      <div className="top-right">
        <EngineStatusPill />
        <PhoneAccess />

        <div ref={settingsRef} className="relative">
          <button
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            aria-expanded={settingsOpen}
            aria-haspopup="dialog"
            title="Studio Settings"
            className={cn("icon-btn sm", settingsOpen && "open")}
          >
            <Settings2 className="size-4" />
          </button>

          {settingsOpen && (
            <div
              role="dialog"
              aria-label="Studio settings"
              className="popover right-0 top-full mt-2 w-80 max-w-[calc(100vw-1.5rem)] space-y-4 p-4"
            >
              <div className="flex items-center justify-between border-b border-border pb-3">
                <span className="text-xs font-semibold text-foreground">
                  Studio Settings
                </span>
                <span className="font-mono text-[9px] text-muted-foreground">
                  {archTag}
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
                value={stepsShown.value}
                min={4}
                max={30}
                step={1}
                format={() => stepsShown.text}
                onChange={setSteps}
              />
              <SliderRow
                label="Guidance"
                value={cfgShown.value}
                min={0}
                max={10}
                step={0.5}
                format={() => cfgShown.text}
                onChange={setCfgScale}
              />

              {cacheControl.offered ? (
                <div className="flex flex-col gap-1.5">
                  <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                    Skip Steps
                  </span>
                  {/* Z-642: the first-block cache's strength, or Off. Sent only to a family that publishes one. */}
                  <div role="radiogroup" aria-label="Skip Steps" className="flex flex-wrap gap-1">
                    {[null, ...SKIP_STEPS_STRENGTHS].map((strength) => (
                      <button
                        key={strength === null ? "off" : strength}
                        type="button"
                        role="radio"
                        aria-checked={skipStepsStrength === strength}
                        onClick={() => setSkipStepsStrength(strength)}
                        className={cn(
                          "rounded border px-1.5 py-0.5 text-[10px] tabular-nums",
                          skipStepsStrength === strength ? "border-primary/60 bg-primary/25" : "border-border bg-secondary"
                        )}
                      >
                        {strength === null ? "Off" : strength.toFixed(2)}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="text-[10px] leading-snug text-muted-foreground/80">{cacheControl.note}</p>
              )}

              {/* the card, the memory profile and the attention backend (Z-050 / Z-052) */}
              <HardwareSettings />
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={() => toggle("inspector")}
          aria-pressed={mode.inspector !== "hidden"}
          title="Inspector: prompt, model and format"
          aria-label="Inspector"
          className={cn("icon-btn sm", mode.inspector !== "hidden" && "open")}
        >
          <PanelRight className="size-4" />
        </button>
      </div>
    </header>
  );
}
