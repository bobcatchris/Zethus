import { useEffect } from "react";
import { TopBar } from "@/components/shell/TopBar";
import { Stage } from "@/components/stage/Stage";
import { Timeline } from "@/components/stage/Timeline";
import { Composer } from "@/components/composer/Composer";
import {
  InpaintEditor,
  INPAINT_APPLY_EVENT,
  type InpaintApplyDetail,
} from "@/components/inpaint/InpaintEditor";
import {
  clearActiveJobLink,
  dispatchGenerate,
  getActiveJobLink,
  USE_MOCK_TELEMETRY,
} from "@/lib/gateway";
import { isFurtherAlong } from "@/lib/develop";
import { useModelStore } from "@/store/useModelStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * Zethus Studio — linear session shell.
 *
 * TopBar keeps the mark, the live hardware pill, and settings. The main
 * column carries the hero Stage (active item full-size), the session
 * Timeline rail, the floating Composer (prompt + aspect + model + primary
 * action), and the shell-level Inpaint mask editor overlay. The shell wires
 * the telemetry socket, the checkpoint catalogue, and reconciles live job
 * progress and terminal outcomes onto whichever session item is generating.
 */

const USE_MOCK = USE_MOCK_TELEMETRY;

export default function App() {
  const telemetry = useZethusStore((s) => s.telemetry);
  const jobOutcome = useZethusStore((s) => s.jobOutcome);

  // Dynamic checkpoint catalogue (fetch on mount).
  const fetchModels = useModelStore((s) => s.fetchModels);
  useEffect(() => {
    void fetchModels();
  }, [fetchModels]);

  // Wire live telemetry socket (or dev simulator).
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

  // Live step progress -> the item the running job was dispatched for. The
  // gateway holds a single-job lock and answers with the queued job_id, so a
  // packet whose job_id does not match the active link is a stale tail from
  // an earlier job and is dropped before it can touch a newer item.
  useEffect(() => {
    if (!telemetry) return;
    const link = getActiveJobLink();
    if (
      link !== null &&
      telemetry.job_id.length > 0 &&
      telemetry.job_id !== link.jobId
    ) {
      return;
    }
    // Only denoising steps are an item's progress: loading counts text-encoder layers, decoding counts
    // VAE tiles, and a second pass restarts the counter. None of them may rewind it.
    if (telemetry.status !== "denoising" || telemetry.total_steps <= 0) return;
    const store = useStudioStore.getState();
    const running = store.items.find((i) => i.status === "generating");
    if (!running) return;
    const next = { step: telemetry.step, totalSteps: telemetry.total_steps };
    if (!isFurtherAlong(running, next)) return;
    store.updateItem(running.id, next);
  }, [telemetry]);

  // Terminal job outcome -> complete or fail the generating item. When the
  // outcome carries the active link's job_id it is attributed to exactly the
  // dispatched item and the link is retired; without a link (mock simulator,
  // remount races) it falls back to whichever items are still generating —
  // an idempotent patch either way. job_completed swaps the rendered media
  // in (clip or PNG still — a PNG finalize flips the item to an image) and
  // job_failed flags the error face.
  useEffect(() => {
    if (!jobOutcome) return;
    const store = useStudioStore.getState();
    const link = getActiveJobLink();
    const linkedItemId =
      link !== null && link.jobId === jobOutcome.jobId ? link.itemId : null;
    const running = store.items.filter(
      (i) =>
        i.status === "generating" &&
        (linkedItemId === null || i.id === linkedItemId)
    );
    for (const item of running) {
      if (jobOutcome.event === "job_failed") {
        store.updateItem(item.id, { status: "error" });
        continue;
      }
      const mediaUrl = jobOutcome.videoUrl ?? jobOutcome.imageUrl;
      store.updateItem(item.id, {
        status: "completed",
        step: item.totalSteps ?? item.step,
        ...(mediaUrl !== null ? { url: mediaUrl } : {}),
        ...(jobOutcome.image ? { type: "image" } : {}),
        // an upscale reports the size it really made (the gateway holds it to its limit)
        ...(jobOutcome.upscaledSize ?? {}),
        // set outright, so a render that wrote no prompt never keeps the previous run's
        promptUsed: jobOutcome.features?.promptUsed ?? undefined,
        notes:
          jobOutcome.features && jobOutcome.features.notes.length > 0
            ? jobOutcome.features.notes
            : undefined,
      });
    }
    if (linkedItemId !== null) clearActiveJobLink();
  }, [jobOutcome]);

  // Apply Inpaint: the mask editor packages its PNG mask; append a masked
  // regeneration branch conditioned on the painted frame and dispatch it.
  useEffect(() => {
    const onInpaintApply = (e: Event) => {
      const detail = (e as CustomEvent<InpaintApplyDetail>).detail;
      if (!detail) return;
      const store = useStudioStore.getState();
      const source = store.items.find((i) => i.id === detail.itemId);
      if (!source) return;
      const settings = useSettingsStore.getState();
      const item: StudioItem = {
        id: newStudioItemId(),
        type: "video",
        url: "",
        thumbnailUrl: source.url,
        prompt: source.prompt,
        negativePrompt: settings.negativePrompt,
        seed: randomSeed(),
        aspectRatio: source.aspectRatio,
        parentId: source.id,
        status: "generating",
        step: 0,
        totalSteps: settings.steps,
      };
      store.addItem(item);
      void dispatchGenerate({
        prompt: item.prompt,
        aspectRatio: item.aspectRatio,
        seed: item.seed,
        itemId: item.id,
        maskPng: detail.maskPng,
        baseImageUrl: detail.baseImageUrl,
      }).then((ok) => {
        if (!ok) useStudioStore.getState().updateItem(item.id, { status: "error" });
      });
    };
    window.addEventListener(INPAINT_APPLY_EVENT, onInpaintApply);
    return () => window.removeEventListener(INPAINT_APPLY_EVENT, onInpaintApply);
  }, []);

  return (
    <div className="flex flex-col h-dvh w-full bg-studio-950 text-foreground overflow-hidden select-none">
      <TopBar />
      <main className="app-main flex-1 flex flex-col relative overflow-hidden">
        <Stage />
        <Timeline />
        <Composer />
        <InpaintEditor />
      </main>
    </div>
  );
}
