import { useRef, useState } from "react";
import {
  Sparkles,
  ArrowUpRight,
  Image as ImageIcon,
  Volume2,
  Clock,
  Monitor,
  Film,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * Floating Command Dock (Director Mode, Design System §II.1).
 * Glassmorphism dock anchored at the bottom center: start/end frame slots,
 * auto-expanding prompt (Ctrl+Enter), glowing Generate button, and quick
 * pills for aspect ratio, duration, preset, and audio.
 */

export const DOCK_ASPECTS = [
  { label: "16:9", width: 1280, height: 720 },
  { label: "9:16", width: 720, height: 1280 },
  { label: "1:1", width: 1024, height: 1024 },
  { label: "4:3", width: 1024, height: 768 },
  { label: "2.39:1", width: 1280, height: 536 },
] as const;

export const DOCK_DURATIONS = [
  { label: "2s", frames: 49 },
  { label: "5s", frames: 121 },
  { label: "10s", frames: 241 },
] as const;

export const DOCK_PRESETS = ["Fast", "Cinematic", "Lip-Sync", "LTX"] as const;

const cycle = <T,>(list: readonly T[], current: T): T => {
  const i = list.indexOf(current);
  return list[(i + 1) % list.length];
};

interface FloatingCommandDockProps {
  onGenerate: (prompt: string) => void;
  /** Authored prompt text — controlled by the shell so the Prompt Library and
   *  Camera PoV sync can write into the dock's textarea. Omitted = internal. */
  prompt?: string;
  onPromptChange?: (prompt: string) => void;
  /** Mirrored dock state — the dock notifies the shell on every change. */
  aspectRatio?: string;
  duration?: string;
  preset?: string;
  audioEnabled?: boolean;
  startFrameUrl?: string | null;
  endFrameUrl?: string | null;
  onAspectChange?: (label: string) => void;
  onDurationChange?: (label: string) => void;
  onPresetChange?: (label: string) => void;
  onAudioChange?: (enabled: boolean) => void;
  onStartFrameChange?: (url: string | null) => void;
  onEndFrameChange?: (url: string | null) => void;
  /** Hide the dock (Cinema Zen Mode) without unmounting its state. */
  hidden?: boolean;
}

export function FloatingCommandDock({
  onGenerate,
  prompt: promptProp,
  onPromptChange,
  aspectRatio: aspectProp,
  duration: durationProp,
  preset: presetProp,
  audioEnabled: audioProp,
  startFrameUrl,
  endFrameUrl,
  onAspectChange,
  onDurationChange,
  onPresetChange,
  onAudioChange,
  onStartFrameChange,
  onEndFrameChange,
  hidden = false,
}: FloatingCommandDockProps) {
  const [prompt, setPrompt] = useState("");
  const [aspectRatio, setAspectRatio] = useState("16:9");
  const [duration, setDuration] = useState("5s");
  const [preset, setPreset] = useState<string>("Fast");
  const [audioEnabled, setAudioEnabled] = useState(true);

  const aspect = aspectProp ?? aspectRatio;
  const dur = durationProp ?? duration;
  const pre = presetProp ?? preset;
  const audio = audioProp ?? audioEnabled;
  const promptText = promptProp ?? prompt;

  const changePrompt = (value: string) => {
    setPrompt(value);
    onPromptChange?.(value);
  };

  const startInput = useRef<HTMLInputElement>(null);
  const endInput = useRef<HTMLInputElement>(null);

  const pickFrame = (
    file: File | undefined,
    onChange?: (url: string | null) => void
  ) => {
    if (!file || !file.type.startsWith("image/")) return;
    onChange?.(URL.createObjectURL(file));
  };

  const generate = () => {
    if (!promptText.trim()) return;
    onGenerate(promptText);
  };

  return (
    <div
      className={cn(
        "fixed bottom-6 left-1/2 w-full max-w-4xl -translate-x-1/2 px-4 z-50 select-none transition-all duration-300",
        hidden ? "pointer-events-none translate-y-8 opacity-0" : "opacity-100"
      )}
    >
      <div className="relative flex flex-col gap-2.5 rounded-2xl border border-white/10 bg-studio-900/80 p-3 shadow-2xl backdrop-blur-xl transition-all focus-within:border-primary/50">
        {/* Main input row: Start Frame + prompt + End Frame + Generate */}
        <div className="flex items-center gap-3">
          <input
            ref={startInput}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => pickFrame(e.target.files?.[0], onStartFrameChange)}
          />
          <span className="group relative shrink-0">
            <button
              onClick={() => startInput.current?.click()}
              className="flex h-11 w-11 flex-col items-center justify-center overflow-hidden rounded-xl border border-dashed border-white/20 bg-studio-850/50 text-muted-foreground transition-colors hover:border-primary/60 hover:text-foreground"
              title="Add Start Frame"
            >
              {startFrameUrl ? (
                <img
                  src={startFrameUrl}
                  alt="Start frame"
                  className="h-full w-full object-cover"
                />
              ) : (
                <>
                  <ImageIcon className="h-4 w-4" />
                  <span className="mt-0.5 text-[9px] font-medium">Start</span>
                </>
              )}
            </button>
            {startFrameUrl && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onStartFrameChange?.(null);
                }}
                className="absolute right-0.5 top-0.5 flex h-4 w-4 items-center justify-center rounded bg-black/70 text-white/80 opacity-0 transition-opacity group-hover:opacity-100"
                title="Clear start frame"
              >
                <X className="h-2.5 w-2.5" />
              </button>
            )}
          </span>

          <textarea
            value={promptText}
            onChange={(e) => changePrompt(e.target.value)}
            onInput={(e) => {
              const el = e.currentTarget;
              el.style.height = "auto";
              el.style.height = `${Math.min(el.scrollHeight, 128)}px`;
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                generate();
              }
            }}
            placeholder="Describe your scene in cinematic detail... (Ctrl + Enter to create)"
            rows={1}
            className="max-h-32 flex-1 resize-none border-0 bg-transparent py-2.5 text-sm text-foreground outline-none placeholder:text-muted-foreground/60 focus:ring-0"
          />

          <input
            ref={endInput}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => pickFrame(e.target.files?.[0], onEndFrameChange)}
          />
          <span className="group relative shrink-0">
            <button
              onClick={() => endInput.current?.click()}
              className="flex h-11 w-11 flex-col items-center justify-center overflow-hidden rounded-xl border border-dashed border-white/20 bg-studio-850/50 text-muted-foreground transition-colors hover:border-primary/60 hover:text-foreground"
              title="Add End Frame"
            >
              {endFrameUrl ? (
                <img
                  src={endFrameUrl}
                  alt="End frame"
                  className="h-full w-full object-cover"
                />
              ) : (
                <>
                  <ImageIcon className="h-4 w-4" />
                  <span className="mt-0.5 text-[9px] font-medium">End</span>
                </>
              )}
            </button>
            {endFrameUrl && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onEndFrameChange?.(null);
                }}
                className="absolute right-0.5 top-0.5 flex h-4 w-4 items-center justify-center rounded bg-black/70 text-white/80 opacity-0 transition-opacity group-hover:opacity-100"
                title="Clear end frame"
              >
                <X className="h-2.5 w-2.5" />
              </button>
            )}
          </span>

          {/* Primary Generate button */}
          <button
            onClick={generate}
            disabled={!promptText.trim()}
            className="flex h-11 cursor-pointer items-center gap-2 rounded-xl bg-primary px-5 font-semibold tracking-wide text-primary-foreground shadow-neon-cyan transition-all hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <span className="text-xs">Generate</span>
            <ArrowUpRight className="h-4 w-4" />
          </button>
        </div>

        {/* Quick settings pill row */}
        <div className="flex items-center justify-between border-t border-white/5 pt-1 text-xs text-muted-foreground">
          <div className="flex items-center gap-2">
            {/* Aspect Ratio pill — cycles 16:9 / 9:16 / 1:1 / 4:3 / 2.39:1 */}
            <button
              onClick={() => {
                const next = cycle(
                  DOCK_ASPECTS.map((a) => a.label),
                  aspect
                );
                setAspectRatio(next);
                onAspectChange?.(next);
              }}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-white/5 bg-studio-850/80 px-2.5 py-1 text-foreground transition-colors hover:bg-studio-850"
              title="Cycle aspect ratio"
            >
              <Monitor className="h-3.5 w-3.5 text-primary" />
              <span className="text-[11px] font-medium">{aspect}</span>
            </button>

            {/* Duration pill — cycles 2s / 5s / 10s */}
            <button
              onClick={() => {
                const next = cycle(
                  DOCK_DURATIONS.map((d) => d.label),
                  dur
                );
                setDuration(next);
                onDurationChange?.(next);
              }}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-white/5 bg-studio-850/80 px-2.5 py-1 text-foreground transition-colors hover:bg-studio-850"
              title="Cycle clip duration"
            >
              <Clock className="h-3.5 w-3.5 text-primary" />
              <span className="text-[11px] font-medium">{dur}</span>
            </button>

            {/* Preset pill — cycles Fast / Cinematic / Lip-Sync / LTX */}
            <button
              onClick={() => {
                const next = cycle(DOCK_PRESETS, pre as (typeof DOCK_PRESETS)[number]);
                setPreset(next);
                onPresetChange?.(next);
              }}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-white/5 bg-studio-850/80 px-2.5 py-1 text-foreground transition-colors hover:bg-studio-850"
              title="Cycle quality preset"
            >
              <Film className="h-3.5 w-3.5 text-accent" />
              <span className="text-[11px] font-medium">{pre}</span>
            </button>

            {/* Audio toggle pill */}
            <button
              onClick={() => {
                setAudioEnabled(!audio);
                onAudioChange?.(!audio);
              }}
              className={cn(
                "flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 transition-colors",
                audio
                  ? "border-purple-500/30 bg-purple-950/40 text-purple-300"
                  : "border-white/5 bg-studio-850/50 text-muted-foreground"
              )}
              title="Toggle synchronized audio generation"
            >
              <Volume2 className="h-3.5 w-3.5" />
              <span className="text-[11px] font-medium">
                Audio: {audio ? "ON" : "OFF"}
              </span>
            </button>
          </div>

          {/* Prompt enhancer */}
          <button
            className="flex cursor-pointer items-center gap-1 text-[11px] text-muted-foreground transition-colors hover:text-primary"
            title="Enhance prompt"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Enhance</span>
          </button>
        </div>
      </div>
    </div>
  );
}
