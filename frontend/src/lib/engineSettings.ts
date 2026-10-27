// The engine settings the studio may change (owner msg-010, Z-050) and the hardware the worker found
// (Z-052). Pure helpers so the rules can be probed without a browser (tools/ops/probe_engine_settings.mjs):
// which memory profiles and attention backends are offered, what a profile means, and how the detected
// card reads on screen.

export interface MemoryProfileOption {
  id: number;
  label: string;
}

export interface AttentionOption {
  id: string;
  label: string;
}

export interface HardwareInfo {
  vendor: string | null;
  backend: string | null;
  device: string | null;
  total_vram_mb: number | null;
  vram_cap_mb: number | null;
  attention_modes: string[];
}

export interface EngineSettings {
  memory_profile: number;
  memory_profiles: MemoryProfileOption[];
  attention: string;
  attention_modes: AttentionOption[];
  hardware: HardwareInfo | null;
  /** What the studio asked for and the worker has not applied yet (it applies at the next job start). */
  pending: { memory_profile?: number; attention?: string } | null;
}

export const DEFAULT_ENGINE_SETTINGS: EngineSettings = {
  memory_profile: 4,
  memory_profiles: [
    { id: 1, label: "Profile 1 - everything resident (High RAM, High VRAM)" },
    { id: 2, label: "Profile 2 - fast staging (High RAM, Low VRAM)" },
    { id: 4, label: "Profile 4 - safe streaming (Low RAM, Low VRAM)" },
  ],
  attention: "auto",
  attention_modes: [
    { id: "auto", label: "Auto" },
    { id: "veda", label: "Veda" },
    { id: "flash", label: "Flash" },
    { id: "sage", label: "Sage" },
    { id: "sdpa", label: "SDPA" },
  ],
  hardware: null,
  pending: null,
};

/** A short name for a memory profile ("Profile 4"). */
export function profileShortName(id: number): string {
  return `Profile ${id}`;
}

/** What a profile trades, in one line, for the settings panel. */
export function profileHint(id: number): string {
  if (id === 1) return "Whole model in VRAM: fastest steps, needs a big card and plenty of host RAM.";
  if (id === 2) return "Keeps more resident than Profile 4 and streams in a fast ring: a good middle on 24 GB.";
  return "Streams layers over the bus: slowest steps, the one that fits a 24 GB card beside the desktop.";
}

/**
 * The profiles to offer: the gateway's list, and Profile 4 always (the safe default must never disappear
 * from the panel because an older gateway sent a shorter list).
 */
export function profileOptions(settings: EngineSettings): MemoryProfileOption[] {
  const seen = new Map<number, MemoryProfileOption>();
  for (const option of settings.memory_profiles) seen.set(option.id, option);
  if (!seen.has(4)) seen.set(4, { id: 4, label: DEFAULT_ENGINE_SETTINGS.memory_profiles[2].label });
  return [...seen.values()].sort((a, b) => b.id - a.id); // 4 first: the safe one leads
}

/** The attention backends this machine can actually run, "auto" first. */
export function attentionOptions(settings: EngineSettings): AttentionOption[] {
  const supported = settings.hardware?.attention_modes ?? [];
  const offered = settings.attention_modes.filter(
    (option) => option.id === "auto" || supported.length === 0 || supported.includes(option.id)
  );
  return offered.length > 0 ? offered : DEFAULT_ENGINE_SETTINGS.attention_modes.slice(0, 1);
}

/** "24.0 GB · cap 20.4 GB", or a plain word when the worker has not reported yet. */
export function describeVram(hardware: HardwareInfo | null): string {
  const total = hardware?.total_vram_mb ?? null;
  const cap = hardware?.vram_cap_mb ?? null;
  if (total === null || total <= 0) return "VRAM not reported yet";
  const gb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`;
  return cap !== null && cap > 0 ? `${gb(total)} · cap ${gb(cap)}` : gb(total);
}

/** "AMD · ROCm", "NVIDIA · CUDA", "CPU". */
export function describeBackend(hardware: HardwareInfo | null): string {
  if (!hardware) return "not reported yet";
  const vendor = hardware.vendor ?? "unknown";
  const backend = hardware.backend ?? "unknown";
  if (backend === "cpu") return "CPU";
  const name = backend === "rocm" ? "ROCm" : backend === "cuda" ? "CUDA" : backend;
  return `${vendor} · ${name}`;
}

/** The label the settings button shows for the active profile ("Profile 4"). */
export function activeProfileLabel(settings: EngineSettings): string {
  return profileShortName(settings.memory_profile);
}

/** What the panel says about a change that is waiting for the next job. */
export function pendingNote(settings: EngineSettings): string | null {
  const pending = settings.pending;
  if (!pending) return null;
  const parts: string[] = [];
  if (typeof pending.memory_profile === "number" && pending.memory_profile !== settings.memory_profile) {
    parts.push(profileShortName(pending.memory_profile));
  }
  if (typeof pending.attention === "string" && pending.attention !== settings.attention) {
    parts.push(`attention ${pending.attention}`);
  }
  return parts.length > 0 ? `${parts.join(" and ")} takes effect at the next job (nothing is unloaded now)` : null;
}
