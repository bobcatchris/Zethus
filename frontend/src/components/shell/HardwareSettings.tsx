// Hardware & Compute panel of the Studio settings popover (Z-050 / Z-052, owner msg-010).
//
// It shows what the worker probed on this machine (card, driver backend, installed VRAM and the cap the
// VRAM guard uses) and one engine-wide choice: the attention backend. A choice is sent to the gateway,
// which hands it to the worker; it takes effect at the next job start, so the panel says so instead of
// pretending a running render changed under itself.
//
// The memory profile is a readout here, not a control (Z-165): the engine picks it per family kind
// (`config.set_profile_for_kind`), and the panel states which one is in force.
import { useEffect, useState } from "react";
import { Cpu, PowerOff } from "lucide-react";
import { dispatchUnloadGpu } from "@/lib/gateway";
import { unloadOutcome, type UnloadOutcome } from "@/lib/unloadOutcome";
import {
  attentionChipLabel,
  attentionHint,
  attentionOptions,
  attentionRefusalNote,
  attentionResolutionNote,
  describeBackend,
  describeVram,
  pendingNote,
  platformAttention,
  profileHint,
  profileLockNote,
} from "@/lib/engineSettings";
import { useEngineStore } from "@/store/useEngineStore";
import { useModelStore } from "@/store/useModelStore";
import { cn } from "@/lib/utils";

export function HardwareSettings() {
  const settings = useEngineStore((s) => s.settings);
  const saving = useEngineStore((s) => s.saving);
  const fetchSettings = useEngineStore((s) => s.fetchSettings);
  const setAttention = useEngineStore((s) => s.setAttention);
  // The selected checkpoint's family is what Auto resolves against, so the note under the chips names it
  // instead of describing the rule in the abstract (Z-134).
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const family = useModelStore(
    (s) => s.models.find((m) => m.model_id === selectedModelId)?.engine_family ?? null
  );
  // What Auto resolves to on this card; the Auto chip names it so the drawer and the panel agree (Z-389).
  const attentionPlatform = platformAttention(settings.hardware);

  useEffect(() => {
    void fetchSettings();
  }, [fetchSettings]);

  const [isUnloading, setIsUnloading] = useState(false);
  const [unload, setUnload] = useState<UnloadOutcome | null>(null);

  const handleUnload = async () => {
    if (isUnloading) return;
    setIsUnloading(true);
    setUnload(null);
    try {
      // Same rules as the dock (Z-167): a 200 from this route can mean "no worker was running".
      const res = await dispatchUnloadGpu();
      setUnload(unloadOutcome(res));
      if (res.ok) await useEngineStore.getState().refreshHealth();
    } finally {
      setIsUnloading(false);
    }
  };

  const hardware = settings.hardware;
  const attentions = attentionOptions(settings);
  const pending = pendingNote(settings);
  const currentRefusal = attentionRefusalNote(family, settings.attention);

  return (
    <section className="space-y-2 border-t border-border pt-3" aria-label="Hardware and compute">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          <Cpu className="size-3.5 text-primary" aria-hidden="true" />
          Hardware &amp; Compute
        </span>
        <span className="font-mono text-[9px] text-muted-foreground" title={describeVram(hardware)}>
          {describeBackend(hardware)}
        </span>
      </div>

      <p className="text-[11px] text-foreground" title={hardware?.device ?? undefined}>
        {hardware?.device ?? "Card not reported yet"}
        <span className="ml-1 text-muted-foreground">{describeVram(hardware)}</span>
      </p>

      <div className="space-y-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          Memory profile
        </span>
        {/* A readout, not a control (Z-165, owner msg-024 item 7): the engine enforces the profile per family
            kind, so offering a switch here promised a tuning knob the platform does not want turned. */}
        <p className="text-[11px] leading-snug text-foreground" role="status">
          {profileLockNote(settings)}
        </p>
        <p className="text-[11px] leading-snug text-muted-foreground">{profileHint(settings.memory_profile)}</p>
        <div className="pt-1 space-y-1">
          <button
            type="button"
            onClick={handleUnload}
            disabled={isUnloading}
            className="hw-unload-btn"
            title="Unload resident pipeline and release VRAM (Z-164)"
          >
            <PowerOff className="size-3" aria-hidden="true" />
            <span>{isUnloading ? "Unloading..." : "Unload GPU"}</span>
          </button>
          {unload && (
            <p
              className={cn(
                "text-[10px] leading-snug",
                unload.tone === "released" ? "text-muted-foreground" : "text-amber-400"
              )}
              title={unload.text}
              data-unload-tone={unload.tone}
            >
              {unload.text}
            </p>
          )}
        </div>
      </div>

      {/* Z-278's byte-reduction switch is NOT rendered (Argon msg-121 section 7, ruling): "the switch ships hidden
          until an engine reader exists". `grep -rn byte_reduction backend/ native/` finds no reader, so a control
          here would promise a trade nothing performs - the Z-275/Z-290 shape, a control the core cannot honour.
          The store key and the request field stay (docs/Z278_BYTE_REDUCTION_BRIEF.md section 6 is the engine
          half's contract, pinned by probe_block_bytes_option), and the panel's sentence that quoted an unmeasured
          1.9 s figure came out with it. Re-offering the control is a revert of this block once a reader lands. */}

      <div className="space-y-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          Attention
        </span>
        <div className="chips" role="radiogroup" aria-label="Attention backend">
          {attentions.map((option) => {
            // A mode the selected family's core declares no path for is not offered (Z-290): picking it is a job
            // the core refuses by name, or a pick the loader ignores. The chip says why in its title.
            const refusal = attentionRefusalNote(family, option.id);
            // Family and platform travel into the label for the same reason as the panel's chips (Z-389).
            const label = attentionChipLabel(option.id, family, attentionPlatform);
            return (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={settings.attention === option.id}
                aria-label={label}
                aria-disabled={refusal !== null ? true : undefined}
                disabled={saving || refusal !== null}
                data-attention-refused={refusal !== null ? "" : undefined}
                title={refusal ?? `${label} - ${attentionHint(option.id)}`}
                onClick={() => void setAttention(option.id)}
                className={cn("tool sm", settings.attention === option.id && "on")}
              >
                {label}
              </button>
            );
          })}
        </div>
        <p className="text-[11px] leading-snug text-muted-foreground" role="status">
          {attentionResolutionNote(settings, family)}
        </p>
        {/* A choice persisted from before this family was selected: the chip above is disabled, and this says why
            rather than leaving a lit chip that cannot run. */}
        {currentRefusal && (
          <p className="text-[11px] leading-snug text-amber-400" role="note" data-attention-current-refused>
            {currentRefusal}
          </p>
        )}
      </div>

      {pending && (
        <p className="text-[10px] leading-snug text-muted-foreground" role="status">
          {pending}
        </p>
      )}
    </section>
  );
}
