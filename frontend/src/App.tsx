import { useEffect, useState } from "react";
import {
  BookOpen,
  Maximize2,
  Minimize2,
  PhotoFilm,
  Settings2,
  ShieldAlert,
  Zap,
} from "lucide-react";
import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { ThemeToggle } from "@/components/common/ThemeToggle";
import { SpatialCanvas } from "@/components/canvas/SpatialCanvas";
import { ContextDock } from "@/components/dock/ContextDock";
import { PromptLibrary } from "@/components/library/PromptLibrary";
import { OutputGallery } from "@/components/gallery/OutputGallery";
import { StudioSettingsDrawer } from "@/components/studio/StudioSettingsDrawer";
import type { LoraItem } from "@/components/prompt/LoraDrawer";
import { useCanvasStore } from "@/store/useCanvasStore";
import { useLayoutStore } from "@/store/useLayoutStore";
import { useModelStore } from "@/store/useModelStore";
import { useZethusStore } from "@/store/useZethusStore";
import type { AspectRatioConfig, CameraMotion } from "@/types/canvas";
import type { GenerationParams } from "@/types/zethus";
import { cn } from "@/lib/utils";

/**
 * Zethus Studio — spatial canvas shell.
 *
 * SpatialCanvas owns the main viewport (node graph + pan/zoom through
 * useCanvasStore); ContextDock morphs at the bottom center to match the
 * selection (video transport / image tools / master prompt well). The
 * header keeps the hardware status pill, theme toggle, prompt library,
 * and studio settings. Cinema Zen Mode (Tab / Z) strips every chrome
 * layer for pure canvas immersion.
 */

const USE_MOCK =
  import.meta.env.DEV && import.meta.env.VITE_ZETHUS_MOCK === "1";

const DEFAULT_PARAMS: Partial<GenerationParams> = {
  width: 1280,
  height: 720,
  frames: 121,
  fps: 24,
  steps: 8,
  cfg_scale: 1,
  teacache_enabled: false,
  teacache_threshold: 0.1,
};

export default function App() {
  const zenMode = useLayoutStore((s) => s.zenMode);
  const setZenMode = useLayoutStore((s) => s.setZenMode);

  const telemetry = useZethusStore((s) => s.telemetry);
  const sharedMb = telemetry?.vram_shared_mb ?? 0;

  // Canvas graph selection (drives the ContextDock morph)
  const selectedNode = useCanvasStore((s) =>
    s.nodes.find((n) => n.id === s.selectedNodeId)
  );
  const updateNode = useCanvasStore((s) => s.updateNode);
  const connectNodes = useCanvasStore((s) => s.connectNodes);
  const createImageToVideoBranch = useCanvasStore(
    (s) => s.createImageToVideoBranch
  );

  // Overlays
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [galleryOpen, setGalleryOpen] = useState(false);

  // Studio-level aspect (shared with the settings drawer)
  const [aspectLabel, setAspectLabel] = useState("16:9");

  // Generation params + studio settings. model_id is owned by the model store
  // (dynamic catalogue from GET /api/v1/models) and synced into params below.
  const [params, setParams] = useState<Partial<GenerationParams>>(DEFAULT_PARAMS);
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState(
    "blurry, low quality, artifacts, watermark"
  );
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [loras, setLoras] = useState<LoraItem[]>([
    { name: "CinematicFilmGrain_v2.safetensors", weight: 0.85, enabled: true },
    { name: "AnamorphicBokeh_v1.safetensors", weight: 0.6, enabled: true },
  ]);

  // Dynamic checkpoint catalogue (fetch on mount) + model_id sync
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const fetchModels = useModelStore((s) => s.fetchModels);
  useEffect(() => {
    void fetchModels();
  }, [fetchModels]);
  useEffect(() => {
    if (selectedModelId) {
      setParams((prev) =>
        prev.model_id === selectedModelId ? prev : { ...prev, model_id: selectedModelId }
      );
    }
  }, [selectedModelId]);

  // Transport
  const [currentFrame, setCurrentFrame] = useState(0);

  const frameCount = params.frames ?? 121;
  const fps = params.fps ?? 24;
  const width = params.width ?? 1280;
  const height = params.height ?? 720;
  const isGenerating =
    telemetry?.status === "loading" ||
    telemetry?.status === "denoising" ||
    telemetry?.status === "decoding_vae";

  // Keep the transport inside the clip whenever the timeline length changes
  useEffect(() => {
    setCurrentFrame((f) => Math.min(f, Math.max(0, frameCount - 1)));
  }, [frameCount]);

  // Wire live telemetry socket (or dev simulator)
  useEffect(() => {
    if (!USE_MOCK) {
      const { connect, disconnect } = useZethusStore.getState();
      connect();
      return () => disconnect();
    }
    let stop: (() => void) | undefined;
    let cancelled = false;
    void import("@/store/mockTelemetry").then((mod) => {
      if (!cancelled) stop = mod.startMockTelemetry();
    });
    return () => {
      cancelled = true;
      stop?.();
    };
  }, []);

  /** Aspect selection (drawer) drives the studio generation params. */
  const handleAspectChange = (label: string) => {
    setAspectLabel(label);
    const [w, h] = label.split(":").map(Number);
    if (w > 0 && h > 0) {
      setParams((prev) => ({ ...prev, width: w * 80, height: h * 80 }));
    }
  };

  /** Canvas node mutations routed from the ContextDock. */
  const handleNodeAspectChange = (
    nodeId: string,
    preset: AspectRatioConfig
  ) => {
    updateNode(nodeId, {
      aspectRatio: preset.label,
      resolution: { width: preset.width, height: preset.height },
    });
  };

  const handleNodeCameraMotionChange = (nodeId: string, motion: CameraMotion) => {
    updateNode(nodeId, { cameraMotion: motion });
    const edge = useCanvasStore
      .getState()
      .edges.find((e) => e.targetNodeId === nodeId);
    if (edge) connectNodes(edge.sourceNodeId, edge.targetNodeId, motion);
  };

  /** Image node -> connected video branch with reference conditioning. */
  const handleAnimateToVideo = (node: { id: string }) => {
    createImageToVideoBranch(node.id);
  };

  /** Generate: best-effort dispatch to the gateway (single-job lock is server-side). */
  const handleGenerate = (prompt: string) => {
    void fetch("/api/v1/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: params.model_id ?? selectedModelId ?? "auto",
        prompt,
        negative_prompt: negativePrompt,
        steps: params.steps ?? 8,
        resolution: `${width}x${height}`,
        cfg: params.cfg_scale ?? 1,
        teacache: params.teacache_enabled ?? false,
        loras: loras.filter((l) => l.enabled),
      }),
    }).catch((err) => {
      console.info("[zethus] generate deferred — gateway unreachable:", err);
    });
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-background text-foreground select-none">
      {/* Header collapses away in Zen Mode */}
      <header
        className={cn(
          "z-20 shrink-0 overflow-hidden border-b border-border bg-card/60 backdrop-blur-sm transition-all duration-300 ease-out",
          zenMode ? "h-0 border-transparent opacity-0" : "h-12 opacity-100"
        )}
      >
        <div className="flex h-12 items-center justify-between gap-3 px-4">
          <div className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-primary text-primary-foreground shadow-neon-cyan">
              <Zap className="h-4 w-4" />
            </span>
            <span className="text-sm font-bold tracking-[0.18em] text-foreground">
              ZETHUS
              <span className="ml-1.5 font-normal tracking-normal text-muted-foreground">
                Studio
              </span>
            </span>
            <span className="rounded border border-border bg-secondary px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground">
              v1.0-dev
            </span>
          </div>

          {/* Hardware status replaces the telemetry sidebar */}
          <HardwareStatusPill
            isGenerating={isGenerating}
            currentStep={telemetry?.step ?? 0}
            totalSteps={telemetry?.total_steps ?? 0}
            stepTime={telemetry?.step_time_s ?? 0}
            dedicatedVramMb={telemetry?.vram_dedicated_mb ?? 0}
            sharedVramMb={sharedMb}
            tflops={telemetry?.tflops_sustained ?? 0}
          />

          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-1.5 rounded border border-border/70 bg-secondary/50 px-2 py-1 font-mono text-[9px] tracking-wider text-muted-foreground lg:flex">
              <Maximize2 className="h-3 w-3" />
              TAB / Z — CINEMA ZEN
            </span>
            <ThemeToggle />
            <button
              type="button"
              onClick={() => setGalleryOpen(true)}
              title="Output Gallery"
              className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border border-border bg-secondary/60 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <PhotoFilm className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setLibraryOpen(true)}
              title="Prompt Library"
              className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border border-border bg-secondary/60 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <BookOpen className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              title="Studio Settings"
              className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border border-border bg-secondary/60 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              <Settings2 className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setZenMode(!zenMode)}
              title={zenMode ? "Exit Cinema Zen Mode (Tab)" : "Enter Cinema Zen Mode (Tab)"}
              className="flex h-8 cursor-pointer items-center gap-1.5 rounded-md border border-border bg-secondary/60 px-2.5 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
            >
              {zenMode ? (
                <Minimize2 className="h-3.5 w-3.5" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" />
              )}
              <span className="text-[10px] font-semibold uppercase tracking-wider">
                Zen
              </span>
            </button>
          </div>
        </div>
      </header>

      {/* Spatial canvas owns the main viewport — the graph is the hero */}
      <main className="relative min-h-0 flex-1 overflow-hidden">
        <SpatialCanvas className="h-full w-full" />
      </main>

      {/* Context-aware dock at the bottom center (hidden in Zen Mode) */}
      <ContextDock
        hidden={zenMode}
        selectedNode={selectedNode ?? null}
        prompt={prompt}
        onPromptChange={setPrompt}
        onGenerate={handleGenerate}
        onOpenLibrary={() => setLibraryOpen(true)}
        onNodeAspectChange={handleNodeAspectChange}
        onNodeCameraMotionChange={handleNodeCameraMotionChange}
        onAnimateToVideo={handleAnimateToVideo}
        frameCount={frameCount}
        fps={fps}
        currentFrame={currentFrame}
        onFrameChange={setCurrentFrame}
      />

      {/* Prompt Library modal (search, tags, apply to selection) */}
      <PromptLibrary
        open={libraryOpen}
        onClose={() => setLibraryOpen(false)}
      />

      {/* Output Gallery modal (rendered videos / stills + folder shortcut) */}
      <OutputGallery open={galleryOpen} onClose={() => setGalleryOpen(false)} />

      {/* Studio Settings slide-over */}
      <StudioSettingsDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        prompt={prompt}
        onPromptChange={setPrompt}
        aspectId={aspectLabel}
        onAspectChange={(a) => handleAspectChange(a.id)}
        onAspectDetected={handleAspectChange}
        loras={loras}
        onLoraWeightChange={(index, weight) =>
          setLoras((prev) => prev.map((l, i) => (i === index ? { ...l, weight } : l)))
        }
        onLoraToggle={(index, enabled) =>
          setLoras((prev) => prev.map((l, i) => (i === index ? { ...l, enabled } : l)))
        }
        onLoraRemove={(index) =>
          setLoras((prev) => prev.filter((_, i) => i !== index))
        }
        negativePrompt={negativePrompt}
        onNegativePromptChange={setNegativePrompt}
        cfgScale={params.cfg_scale ?? 1}
        onCfgScaleChange={(v) => setParams((prev) => ({ ...prev, cfg_scale: v }))}
        steps={params.steps ?? 8}
        onStepsChange={(v) => setParams((prev) => ({ ...prev, steps: v }))}
        teacacheEnabled={params.teacache_enabled ?? false}
        onTeacacheEnabledChange={(v) =>
          setParams((prev) => ({ ...prev, teacache_enabled: v }))
        }
        teacacheThreshold={params.teacache_threshold ?? 0.1}
        onTeacacheThresholdChange={(v) =>
          setParams((prev) => ({ ...prev, teacache_threshold: v }))
        }
      />

      {/* Zen Mode: floating exit affordance + safety alerts */}
      {zenMode && (
        <>
          <button
            type="button"
            onClick={() => setZenMode(false)}
            className="fixed bottom-4 right-4 z-50 flex items-center gap-2 rounded-full border border-white/15 bg-black/60 px-4 py-2 font-mono text-xs tracking-wider text-white/80 opacity-60 shadow-lg backdrop-blur-md transition-all hover:opacity-100"
          >
            <Minimize2 className="h-3.5 w-3.5" />
            TAB — EXIT CINEMA ZEN
          </button>
          {sharedMb > 0 && (
            <div className="fixed left-1/2 top-4 z-50 flex -translate-x-1/2 items-center gap-2 rounded-md border border-[var(--hud-alarm-border)] bg-[var(--hud-alarm-bg)] px-4 py-2 font-mono text-xs font-semibold text-[var(--hud-alarm-text)] shadow-neon-crimson animate-pulse">
              <ShieldAlert className="h-4 w-4" />
              {sharedMb.toFixed(1)} MB SHARED — WDDM SPILL DETECTED
            </div>
          )}
        </>
      )}
    </div>
  );
}
