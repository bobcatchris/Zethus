import { useEffect } from "react";
import { OutputGallery } from "@/components/gallery/OutputGallery";
import { InspectorDeck } from "@/components/inspector/InspectorDeck";
import { Sidebar } from "@/components/shell/Sidebar";
import { TopBar } from "@/components/shell/TopBar";
import { Stage } from "@/components/stage/Stage";
import { Timeline } from "@/components/stage/Timeline";
import { ReelSequencer } from "@/components/timeline/ReelSequencer";
import {
  InpaintEditor,
  INPAINT_APPLY_EVENT,
  type InpaintApplyDetail,
} from "@/components/inpaint/InpaintEditor";
import {
  clearActiveJobLink,
  dispatchGenerate,
  fetchJobRecord,
  getActiveJobLink,
  readActiveJobId,
  setActiveJobLink,
  USE_MOCK_TELEMETRY,
} from "@/lib/gateway";
import { closestAspectPreset } from "@/components/stage/ingest";
import { isFurtherAlong } from "@/lib/develop";
import { failurePatchOf } from "@/lib/coreDisconnect";
import { interruptedShots, planReattach } from "@/lib/reattach";
import { canDock } from "@/lib/shellLayout";
import { useShellMode, useShellWindow } from "@/lib/useShell";
import { useLayoutStore } from "@/store/useLayoutStore";
import { useModelStore } from "@/store/useModelStore";
import { useEngineStore } from "@/store/useEngineStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useShellStore } from "@/store/useShellStore";
import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * Zethus Studio — three-panel workspace.
 *
 * Left: the sidebar (brand, New project, the project list, All Media, the hardware card). Centre: the TopBar,
 * the hero Stage (active item full-size, zoom and pan) and the session Timeline rail docked on its bottom
 * edge. Right: the inspector deck (prompt, model, format, Generate). The shell-level Inpaint mask editor and
 * the All Media window sit over all three. A window under 1200 px folds the sidebar into a drawer, one under
 * 900 px does the same to the inspector (a bottom sheet on a phone); `lib/shellLayout.ts` holds the rules.
 * The shell wires the telemetry socket, the checkpoint catalogue, and reconciles live job progress and
 * terminal outcomes onto whichever session item is generating.
 */

const USE_MOCK = USE_MOCK_TELEMETRY;

export default function App() {
  const telemetry = useZethusStore((s) => s.telemetry);
  const jobOutcome = useZethusStore((s) => s.jobOutcome);

  // Panels: the window's width, Ctrl+B and Escape, and what each panel is doing right now.
  useShellWindow();
  const mode = useShellMode();
  const width = useShellStore((s) => s.width);
  const zenMode = useLayoutStore((s) => s.zenMode);
  const galleryOpen = useShellStore((s) => s.galleryOpen);
  const setGalleryOpen = useShellStore((s) => s.setGalleryOpen);
  const closeDrawer = useShellStore((s) => s.closeDrawer);
  const drawerOpen = mode.sidebar === "drawer" || mode.inspector === "drawer";

  // Dynamic checkpoint catalogue (fetch on mount), plus each family's own recipe so the "auto" sampling
  // controls can print the number the run will use (Z-184).
  const fetchModels = useModelStore((s) => s.fetchModels);
  const fetchFamilyDefaults = useModelStore((s) => s.fetchFamilyDefaults);
  useEffect(() => {
    void fetchModels();
    void fetchFamilyDefaults();
  }, [fetchModels, fetchFamilyDefaults]);

  // Wire live telemetry socket (or dev simulator). The engine store follows the same socket for the three
  // HUD figures, and polls the health for the engine pill and the card (Z-055).
  useEffect(() => {
    const detachTelemetry = useEngineStore.getState().attachTelemetry();
    const stopHealthPoll = useEngineStore.getState().startHealthPoll();
    if (!USE_MOCK) {
      const { connect, disconnect } = useZethusStore.getState();
      connect();
      return () => {
        disconnect();
        detachTelemetry();
        stopHealthPoll();
      };
    }
    let stop: (() => void) | undefined;
    let cancelled = false;
    void import("@/store/mockTelemetry").then((mod) => {
      if (!cancelled) stop = mod.startMockTelemetry();
    });
    return () => {
      cancelled = true;
      stop?.();
      detachTelemetry();
      stopHealthPoll();
    };
  }, []);

  // A page load that interrupted a render asks the gateway what became of it (Z-043). The stored copy of a
  // shot that was still rendering reads as failed with the "page was closed" note; it keeps its job id, and the
  // gateway still knows that job — `active_job_id` while it runs, `/api/v1/jobs/<id>` after it ends. A shot that
  // is in fact still running goes back to rendering (and the live socket carries on with it); one that finished
  // while the tab was away comes back completed with its file; one that was stopped or failed says so.
  useEffect(() => {
    if (USE_MOCK) return; // the simulator owns the lifecycle; there is no gateway to ask
    let cancelled = false;
    void (async () => {
      const store = useStudioStore.getState();
      // a render can outlive "+ New", so the shots of the saved sessions are candidates too
      const candidates = [
        ...interruptedShots(store.items),
        ...store.sessions.flatMap((session) => interruptedShots(session.items)),
      ];
      if (candidates.length === 0) return;
      const activeJobId = await readActiveJobId();
      for (const item of candidates) {
        if (cancelled) return;
        const job = await fetchJobRecord(item.jobId ?? "");
        const plan = planReattach(item, { activeJobId, job });
        if (plan.action === "leave") continue;
        useStudioStore.getState().updateItem(plan.itemId, plan.patch);
        // the link tells the socket's telemetry and the terminal outcome which shot they belong to
        if (plan.action === "resume") setActiveJobLink({ jobId: plan.jobId, itemId: plan.itemId });
      }
    })();
    return () => {
      cancelled = true;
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
    // The shot the job was dispatched for, in whichever session it sits (a render goes on when "+ New" is
    // pressed). Without a link (mock simulator, remount races) it is the one on the stage that is rendering.
    const running = link !== null ? store.itemById(link.itemId) : store.items.find((i) => i.status === "generating");
    if (!running || running.status !== "generating") return;
    const next = { step: telemetry.step, totalSteps: telemetry.total_steps };
    if (!isFurtherAlong(running, next)) return;
    store.updateItem(running.id, next);
  }, [telemetry]);

  // The gateway's routing decision, announced before a job runs (Z-119), belongs to the shot that was
  // dispatched for it: the stage can then say which engine is rendering while it renders, instead of only at
  // the end. A decision for another job (a stale tail, a second tab) is dropped the same way step packets are.
  const route = useZethusStore((s) => s.route);
  useEffect(() => {
    if (!route || route.provenance === null) return;
    const link = getActiveJobLink();
    const store = useStudioStore.getState();
    const announcedForLink = link !== null && (route.jobId === "" || route.jobId === link.jobId);
    const target =
      announcedForLink && link !== null
        ? store.itemById(link.itemId)
        : store.items.find((i) => i.status === "generating");
    if (!target) return;
    store.updateItem(target.id, { ...route.provenance });
  }, [route]);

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
    // A linked outcome belongs to exactly the dispatched shot, wherever its session is now; an unlinked one
    // falls back to whatever is rendering on the stage.
    const running =
      linkedItemId !== null
        ? [store.itemById(linkedItemId)].filter(
            (i): i is StudioItem => i !== undefined && i.status === "generating"
          )
        : store.items.filter((i) => i.status === "generating");
    // what the job said about how it ran, kept on the shot as its receipt (Z-119)
    const provenance = jobOutcome.provenance ? { ...jobOutcome.provenance } : {};
    for (const item of running) {
      if (jobOutcome.event === "job_failed") {
        // A dropped native core is not an ordinary refusal: the worker's own words are kept and the shot is marked
        // so the stage can offer Retry Shot (Z-125). Every other failure stays exactly as it was.
        store.updateItem(item.id, { ...failurePatchOf({ error: jobOutcome.error }), ...provenance });
        continue;
      }
      const mediaUrl = jobOutcome.videoUrl ?? jobOutcome.imageUrl;
      store.updateItem(item.id, {
        status: "completed",
        step: item.totalSteps ?? item.step,
        ...(mediaUrl !== null ? { url: mediaUrl } : {}),
        ...(jobOutcome.image ? { type: "image" } : {}),
        // an upscale reports the size it really made (the gateway holds it to its limit), a repaint the size of its picture
        ...(jobOutcome.resultSize ?? {}),
        // set outright, so a render that wrote no prompt never keeps the previous run's
        promptUsed: jobOutcome.features?.promptUsed ?? undefined,
        promptEnhancerSeconds: jobOutcome.features?.promptEnhancerSeconds ?? undefined,
        // set outright, so a shot rendered without a preset never keeps the previous run's recipe row
        preset: jobOutcome.preset ?? undefined,
        // set outright for the same reason: a job that recorded no geometry must not keep the previous run's snap
        geometry: jobOutcome.geometry ?? undefined,
        notes:
          jobOutcome.features && jobOutcome.features.notes.length > 0
            ? jobOutcome.features.notes
            : undefined,
        ...provenance,
      });
    }
    if (linkedItemId !== null) clearActiveJobLink();
  }, [jobOutcome]);

  // Apply Inpaint: the mask editor packages its mask, the picture it was painted over and what the painted
  // area should show. The repaint is a new still branching off the shot, drawn by a checkpoint that can
  // repaint and answered at the picture's own size; Regenerate repeats it from the same mask.
  useEffect(() => {
    const onInpaintApply = (e: Event) => {
      const detail = (e as CustomEvent<InpaintApplyDetail>).detail;
      if (!detail || !detail.baseImageUrl) return;
      const store = useStudioStore.getState();
      const source = store.items.find((i) => i.id === detail.itemId);
      if (!source) return;
      const settings = useSettingsStore.getState();
      const prompt = detail.prompt || source.prompt;
      const item: StudioItem = {
        id: newStudioItemId(),
        type: "image",
        url: "",
        thumbnailUrl: detail.baseImageUrl,
        prompt,
        negativePrompt: settings.negativePrompt,
        seed: randomSeed(),
        aspectRatio: closestAspectPreset(detail.width, detail.height),
        width: detail.width,
        height: detail.height,
        ...(detail.modelId ? { modelId: detail.modelId } : {}),
        parentId: source.id,
        action: "inpaint",
        inpaint: { baseUrl: detail.baseImageUrl, maskPng: detail.maskPng },
        status: "generating",
        step: 0,
        totalSteps: settings.steps ?? 0,
      };
      store.addItem(item);
      void dispatchGenerate({
        prompt,
        resolution: `${detail.width}x${detail.height}`,
        seed: item.seed,
        itemId: item.id,
        ...(detail.modelId ? { modelId: detail.modelId } : {}),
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
    <div
      className="shell bg-studio-950 text-foreground select-none"
      data-sidebar={mode.sidebar}
      data-inspector={mode.inspector}
      data-phone={mode.phone}
      data-zen={zenMode ? "true" : "false"}
    >
      <Sidebar state={mode.sidebar} dockable={canDock("sidebar", width)} />
      <div className="shell-center">
        <TopBar />
        <main className="flex-1 flex flex-col relative overflow-hidden">
          <Stage />
          <Timeline />
          {/* Reel sequencer (Z-029): the montage tray, folded to one line until it is used */}
          <ReelSequencer />
          <InpaintEditor />
        </main>
      </div>
      <InspectorDeck state={mode.inspector} dockable={canDock("inspector", width)} phone={mode.phone} />
      {drawerOpen && (
        <button type="button" className="shell-scrim" onClick={closeDrawer} aria-label="Close the panel" tabIndex={-1} />
      )}
      <OutputGallery open={galleryOpen} onClose={() => setGalleryOpen(false)} />
    </div>
  );
}
