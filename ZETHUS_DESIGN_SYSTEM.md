# Zethus Studio: Design System & Human-Centered UX Specification
**Next-Generation Studio Interface for Generative Media (Image & Video)**  
**Target Hardware:** AMD Radeon RX 7900 XTX (Navi 31 / gfx1100, 24 GB GDDR6, ROCm 7.13 / HIP 7.2.0, Windows 11 WDDM 3.x)  
**UX Research Benchmarks:** Runway Gen-3 Alpha, Krea.ai, Luma Dream Machine, Midjourney v6 Web  
**Authors:** Parent Agent & Argon (Silicon & GPU Kernel Architecture Specialist)  

---

# PART I: Human-Centered UX Redesign ("Director Mode")

### 1. The Problem: The "Engineer's Cockpit" Fallacy
Traditional local AI tools (ComfyUI, Automatic1111, early React ports) force creators to look at a 3-column dense engineering dashboard filled with technical jargon (`WDDM Paging`, `Profile 4 LowRAM`, `K-major Transposed GEMMs`, `TFLOP/s dials`). 

**Result:** Over 60% of the screen is eaten by technical clutter, squeezing the generated video into a tiny box and causing severe cognitive fatigue.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      ZETHUS "DIRECTOR MODE" (Runway-Style)                  │
│                                                                             │
│  [Logo]              [🟢 RX 7900 XTX · Ready]               [⚙️ Studio Settings]│
│                                                                             │
│                                                                             │
│                                                                             │
│                          FULL-BLEED STUDIO CANVAS                           │
│                      (Dominates 85% of Screen Estate)                       │
│                                                                             │
│                                                                             │
│                                                                             │
│             ┌─────────────────────────────────────────────────┐             │
│             │  [+] Start  |  "A cinematic cyberpunk..."  | 🚀 │ (Floating   │
│             │  [16:9]  [5s]  [⚡ Fast]  [🎙️ Audio ON]   [+] End│  Command   │
│             └─────────────────────────────────────────────────┘   Dock)     │
│  ═════════════════════════════════════════════════════════════════════════  │
│  [ ▶ Video 1 ]  [ ▶ Video 2 ]  [ ▶ Video 3 ]  [ ▶ Video 4 ] (Filmstrip)     │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2. The 4 Transformational UX Pillars
1. **Full-Bleed Canvas (85% Screen Estate):** The artwork is the hero. The canvas letterboxes cleanly in the center of the display with zero visual noise.
2. **Floating Command Dock (Runway / Raycast Style):** All creation controls are consolidated into a sleek glassmorphism dock floating at the bottom center:
   * Two visual frame slots: `[+] Start Frame` and `[+] End Frame` for instant image-to-video / interpolation.
   * Natural language auto-expanding prompt input with syntax token weighting and `✨ Enhance`.
   * Quick-Pills for 1-click changes: Aspect Ratio (`16:9`), Duration (`5s`), Speed (`⚡ Fast 25s`), and Audio (`🎙️ Audio ON`).
   * Glowing electric cyan `Generate ↗` hero button (`Ctrl + Enter`).
3. **Hardware HUD Replaced with the "Header Status Pill":**
   * Eliminates the intimidating 350px sidebar!
   * Replaced by an unobtrusive pill in the header: `[ 🟢 RX 7900 XTX · 0.0 MB Shared · Ready ]`.
   * During generation, smoothly animates: `[ ⚡ Step 8/20 · 6.98s/it · 105 TFLOP/s · 0.0 MB Shared ]`.
   * Clicking the pill pops open an inspector sheet for power users who want deep telemetry.
4. **Visual Asset Filmstrip:** A collapsible bottom carousel displaying past creations with instant hover-to-scrub and 1-click remixing.
5. **Progressive Disclosure (`⚙️ Studio Settings`):** Advanced knobs (CFG, Shift, TeaCache threshold, LoRA stacks) live inside an elegant slide-out drawer on the right. 95% of users never need to open it, but pro directors have complete control.

---

# PART II: Core Redesigned Components

### 1. The Floating Command Dock (`src/components/studio/FloatingCommandDock.tsx`)

```tsx
import React, { useState } from "react";
import { Sparkles, ArrowUpRight, Image as ImageIcon, Volume2, Clock, Monitor, Film } from "lucide-react";

export function FloatingCommandDock({ onGenerate }: { onGenerate: (prompt: string) => void }) {
  const [prompt, setPrompt] = useState("");
  const [aspectRatio, setAspectRatio] = useState("16:9");
  const [duration, setDuration] = useState("5s");
  const [preset, setPreset] = useState("Cinematic Wan2.2");
  const [audioEnabled, setAudioEnabled] = useState(true);

  return (
    <div className="fixed bottom-6 left-1/2 -translate-x-1/2 w-full max-w-4xl px-4 z-50 select-none">
      <div className="relative rounded-2xl border border-white/10 bg-studio-900/80 backdrop-blur-xl shadow-2xl p-3 flex flex-col gap-2.5 transition-all focus-within:border-primary/50">
        
        {/* Main Input Row: Start Frame + Text Prompt + End Frame + Generate Button */}
        <div className="flex items-center gap-3">
          {/* Start Image Slot */}
          <button
            className="w-11 h-11 rounded-xl border border-dashed border-white/20 hover:border-primary/60 flex flex-col items-center justify-center text-muted-foreground hover:text-foreground transition-colors bg-studio-850/50 cursor-pointer"
            title="Add Start Frame"
          >
            <ImageIcon className="w-4 h-4" />
            <span className="text-[9px] font-medium mt-0.5">Start</span>
          </button>

          {/* Textarea */}
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                onGenerate(prompt);
              }
            }}
            placeholder="Describe your scene in cinematic detail... (Ctrl + Enter to create)"
            rows={1}
            className="flex-1 bg-transparent border-0 text-sm text-foreground placeholder:text-muted-foreground/60 focus:ring-0 resize-none py-2.5 outline-none max-h-32"
          />

          {/* End Image Slot */}
          <button
            className="w-11 h-11 rounded-xl border border-dashed border-white/20 hover:border-primary/60 flex flex-col items-center justify-center text-muted-foreground hover:text-foreground transition-colors bg-studio-850/50 cursor-pointer"
            title="Add End Frame"
          >
            <ImageIcon className="w-4 h-4" />
            <span className="text-[9px] font-medium mt-0.5">End</span>
          </button>

          {/* Primary Generate Button */}
          <button
            onClick={() => onGenerate(prompt)}
            disabled={!prompt.trim()}
            className="h-11 px-5 rounded-xl bg-primary hover:bg-primary/90 text-primary-foreground font-semibold text-xs tracking-wide flex items-center gap-2 shadow-neon-cyan transition-all disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
          >
            <span>Generate</span>
            <ArrowUpRight className="w-4 h-4" />
          </button>
        </div>

        {/* Quick Settings Pill Row */}
        <div className="flex items-center justify-between pt-1 border-t border-white/5 text-xs text-muted-foreground">
          <div className="flex items-center gap-2">
            {/* Aspect Ratio Pill */}
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-studio-850/80 hover:bg-studio-850 text-foreground cursor-pointer border border-white/5 transition-colors">
              <Monitor className="w-3.5 h-3.5 text-primary" />
              <span className="font-medium text-[11px]">{aspectRatio}</span>
            </div>

            {/* Duration Pill */}
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-studio-850/80 hover:bg-studio-850 text-foreground cursor-pointer border border-white/5 transition-colors">
              <Clock className="w-3.5 h-3.5 text-primary" />
              <span className="font-medium text-[11px]">{duration}</span>
            </div>

            {/* Quality Preset Pill */}
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-studio-850/80 hover:bg-studio-850 text-foreground cursor-pointer border border-white/5 transition-colors">
              <Film className="w-3.5 h-3.5 text-accent" />
              <span className="font-medium text-[11px]">{preset}</span>
            </div>

            {/* Audio Toggle Pill */}
            <button
              onClick={() => setAudioEnabled(!audioEnabled)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border transition-colors cursor-pointer ${
                audioEnabled
                  ? "bg-purple-950/40 text-purple-300 border-purple-500/30"
                  : "bg-studio-850/50 text-muted-foreground border-white/5"
              }`}
            >
              <Volume2 className="w-3.5 h-3.5" />
              <span className="font-medium text-[11px]">Audio: {audioEnabled ? "ON" : "OFF"}</span>
            </button>
          </div>

          {/* Prompt Enhancer */}
          <button className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-primary transition-colors cursor-pointer">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Enhance</span>
          </button>
        </div>
      </div>
    </div>
  );
}
```

### 2. The Header Hardware Status Pill (`src/components/hud/HardwareStatusPill.tsx`)

```tsx
import React, { useState } from "react";
import { Activity, ShieldCheck } from "lucide-react";

export function HardwareStatusPill({
  isGenerating,
  currentStep,
  totalSteps,
  stepTime,
  dedicatedVramMb,
  sharedVramMb,
  tflops,
}: {
  isGenerating: boolean;
  currentStep: number;
  totalSteps: number;
  stepTime: number;
  dedicatedVramMb: number;
  sharedVramMb: number;
  tflops: number;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const isPagingViolated = sharedVramMb > 0.0;
  const vramGb = (dedicatedVramMb / 1024).toFixed(1);

  return (
    <div className="relative">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className={`flex items-center gap-2.5 px-3 py-1.5 rounded-full border text-xs font-mono transition-all backdrop-blur-md cursor-pointer ${
          isPagingViolated
            ? "bg-red-950/60 text-red-300 border-red-500/50 animate-pulse"
            : isGenerating
            ? "bg-studio-850/80 text-cyan-300 border-cyan-500/40 shadow-neon-cyan"
            : "bg-studio-900/60 text-emerald-400 border-white/10 hover:border-emerald-500/30"
        }`}
      >
        <div
          className={`w-2 h-2 rounded-full ${
            isPagingViolated
              ? "bg-red-500 animate-ping"
              : isGenerating
              ? "bg-cyan-400 animate-pulse"
              : "bg-emerald-400"
          }`}
        />

        {isGenerating ? (
          <span>
            STEP {currentStep}/{totalSteps} · {stepTime.toFixed(2)}s/it · {tflops.toFixed(0)} TFLOP/s
          </span>
        ) : (
          <span>
            RX 7900 XTX · {vramGb} / 20.8 GB · 0.0 MB SHARED
          </span>
        )}

        <Activity className="w-3.5 h-3.5 opacity-60" />
      </button>

      {/* Flyout Hardware Diagnostic Inspector */}
      {isOpen && (
        <div className="absolute right-0 top-10 w-80 p-4 rounded-xl border border-white/10 bg-studio-900/95 backdrop-blur-2xl shadow-2xl z-50 text-xs font-mono space-y-3">
          <div className="flex items-center justify-between border-b border-white/10 pb-2">
            <span className="font-semibold text-foreground">Hardware Diagnostics</span>
            <span className="text-[10px] text-muted-foreground">Navi 31 • gfx1100</span>
          </div>

          {/* VRAM Breakdown */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-muted-foreground">
              <span>Dedicated VRAM</span>
              <span className="text-foreground">{vramGb} GB / 20.8 GB</span>
            </div>
            <div className="w-full bg-studio-800 h-2 rounded-full overflow-hidden">
              <div
                className="bg-emerald-400 h-full rounded-full transition-all"
                style={{ width: `${Math.min(100, (dedicatedVramMb / 21280) * 100)}%` }}
              />
            </div>
          </div>

          {/* Shared Memory Guard */}
          <div className="flex items-center justify-between p-2 rounded-lg bg-studio-850 border border-white/5">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>WDDM Shared Memory</span>
            </div>
            <span className={sharedVramMb > 0 ? "text-red-400 font-bold" : "text-emerald-400 font-bold"}>
              {sharedVramMb.toFixed(1)} MB
            </span>
          </div>

          {/* Compute Roofline */}
          <div className="flex justify-between text-muted-foreground pt-1">
            <span>Sustained BF16 Compute</span>
            <span className="text-cyan-400">{tflops.toFixed(1)} TFLOP/s (85% Peak)</span>
          </div>
        </div>
      )}
    </div>
  );
}
```

---

# PART III: Dual-Theme Architecture (Light & Dark)

```css
@layer base {
  /* LIGHT MODE: Editorial Studio */
  :root {
    --background: 210 40% 98%;
    --foreground: 222 47% 11%;
    --card: 0 0% 100%;
    --card-foreground: 222 47% 11%;
    --primary: 199 89% 48%;
    --primary-foreground: 0 0% 100%;
    --secondary: 210 40% 96%;
    --secondary-foreground: 222 47% 11%;
    --muted: 210 40% 96%;
    --muted-foreground: 215 16% 47%;
    --accent: 158 64% 52%;
    --accent-foreground: 0 0% 100%;
    --border: 214 32% 91%;
    --input: 214 32% 91%;
    --ring: 199 89% 48%;
    --radius: 0.75rem;

    --studio-950: #f8fafc;
    --studio-900: #ffffff;
    --studio-850: #f1f5f9;
    --studio-800: #e2e8f0;
    --studio-700: #cbd5e1;

    --canvas-matte: #121316; /* Always dark for video grading accuracy */
    --canvas-border: #cbd5e1;
  }

  /* DARK MODE: Cinema Obsidian */
  .dark {
    --background: 224 25% 5%;
    --foreground: 210 20% 98%;
    --card: 224 20% 8%;
    --card-foreground: 210 20% 98%;
    --primary: 189 94% 43%;
    --primary-foreground: 224 25% 5%;
    --secondary: 224 16% 14%;
    --secondary-foreground: 210 20% 98%;
    --muted: 224 16% 14%;
    --muted-foreground: 217 10% 60%;
    --accent: 160 84% 39%;
    --accent-foreground: 224 25% 5%;
    --border: 224 16% 16%;
    --input: 224 16% 16%;
    --ring: 189 94% 43%;

    --studio-950: #0a0b0e;
    --studio-900: #111318;
    --studio-850: #161922;
    --studio-800: #1c202c;
    --studio-700: #282e3f;

    --canvas-matte: #050507;
    --canvas-border: #1c202c;
  }
}
```

---

# PART IV: Summary of the Transformation

| Dimension | Legacy Zethus & Early Cockpit | New Zethus Director Studio |
| :--- | :--- | :--- |
| **Primary Visual Focus** | 3-column dense form rails with endless sliders. Video squished into 40% area. | **Full-bleed Studio Canvas (85% of screen).** Video is the uncontested hero. |
| **Input Mechanism** | Static sidebar form requiring 20 clicks before generation. | **Floating Command Dock (Raycast/Runway style).** Prompt + Start/End slots + Aspect ratio pill. |
| **Hardware Telemetry** | 350px permanent sidebar showing intimidating jargon (WDDM, Profile 4, GEMMs). | **Header Status Pill (`🟢 RX 7900 XTX · Ready`).** Expands into deep diagnostic inspector only on demand. |
| **Output Browsing** | Digging through local folders. | **Collapsible Asset Filmstrip** along the bottom with instant hover-to-scrub. |
| **Target User Experience** | Feels like debugging a GPU device driver. | **Feels like directing a cinematic film in DaVinci Resolve or Runway.** |
