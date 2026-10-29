// Hardware & Compute panel of the Studio settings popover (Z-050 / Z-052, owner msg-010).
//
// It shows what the worker probed on this machine (card, driver backend, installed VRAM and the cap the
// VRAM guard uses) and the two engine-wide choices: the memory profile and the attention backend. A choice
// is sent to the gateway, which hands it to the worker; it takes effect at the next job start, so the panel
// says so instead of pretending a running render changed under itself.
import { useEffect } from "react";
import { Cpu } from "lucide-react";
import {
  activeProfileLabel,
  attentionChipLabel,
  attentionHint,
  attentionOptions,
  attentionResolutionNote,
  describeBackend,
  describeVram,
  pendingNote,
  profileHint,
  profileOptions,
} from "@/lib/engineSettings";
import { useEngineStore } from "@/store/useEngineStore";
import { useModelStore } from "@/store/useModelStore";
import { cn } from "@/lib/utils";

export function HardwareSettings() {
  const settings = useEngineStore((s) => s.settings);
  const saving = useEngineStore((s) => s.saving);
  const fetchSettings = useEngineStore((s) => s.fetchSettings);
  const setMemoryProfile = useEngineStore((s) => s.setMemoryProfile);
  const setAttention = useEngineStore((s) => s.setAttention);
  // The selected checkpoint's family is what Auto resolves against, so the note under the chips names it
  // instead of describing the rule in the abstract (Z-134).
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const family = useModelStore(
    (s) => s.models.find((m) => m.model_id === selectedModelId)?.engine_family ?? null
  );

  useEffect(() => {
    void fetchSettings();
  }, [fetchSettings]);

  const hardware = settings.hardware;
  const profiles = profileOptions(settings);
  const attentions = attentionOptions(settings);
  const pending = pendingNote(settings);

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
        <div className="chips" role="radiogroup" aria-label="Memory profile">
          {profiles.map((option) => (
            <button
              key={option.id}
              type="button"
              role="radio"
              aria-checked={settings.memory_profile === option.id}
              disabled={saving}
              title={`${option.label} - ${profileHint(option.id)}`}
              onClick={() => void setMemoryProfile(option.id)}
              className={cn("tool sm", settings.memory_profile === option.id && "on")}
            >
              {activeProfileLabel({ ...settings, memory_profile: option.id })}
            </button>
          ))}
        </div>
        <p className="text-[11px] leading-snug text-muted-foreground">{profileHint(settings.memory_profile)}</p>
      </div>

      <div className="space-y-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          Attention
        </span>
        <div className="chips" role="radiogroup" aria-label="Attention backend">
          {attentions.map((option) => (
            <button
              key={option.id}
              type="button"
              role="radio"
              aria-checked={settings.attention === option.id}
              aria-label={attentionChipLabel(option.id)}
              disabled={saving}
              title={`${attentionChipLabel(option.id)} - ${attentionHint(option.id)}`}
              onClick={() => void setAttention(option.id)}
              className={cn("tool sm", settings.attention === option.id && "on")}
            >
              {attentionChipLabel(option.id)}
            </button>
          ))}
        </div>
        <p className="text-[11px] leading-snug text-muted-foreground" role="status">
          {attentionResolutionNote(settings, family)}
        </p>
      </div>

      {pending && (
        <p className="text-[10px] leading-snug text-muted-foreground" role="status">
          {pending}
        </p>
      )}
    </section>
  );
}
