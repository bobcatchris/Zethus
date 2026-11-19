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
  /** Where the memory guard cancels a job (owner msg-55, msg-57): on a Linux host the line where the card has almost nothing free (less than 256 MB), not a share kept for the desktop. */
  vram_guard_limit_mb?: number | null;
  /** True when that limit is the free-memory one, so the pill measures against it on any vendor. */
  vram_guard_live?: boolean;
  attention_modes: string[];
}

/** The limit the guard holds the card to when it is the free-memory one (a Linux host), else null. */
export function liveGuardLimitMb(hardware: HardwareInfo | null): number | null {
  const limit = hardware?.vram_guard_limit_mb ?? null;
  return hardware?.vram_guard_live === true && limit !== null && limit > 0 ? limit : null;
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
  // The fallback list, in the gateway's own order (`config.ATTENTION_MODES`). It is only used before the gateway
  // answers, but it must not be a stale subset: a build that defaulted to four backends would hide VSA from the
  // panel on any gateway that sent no list of its own.
  attention_modes: [
    { id: "auto", label: "Auto" },
    { id: "veda", label: "Veda" },
    { id: "vsa", label: "VSA" },
    { id: "flash", label: "Flash" },
    { id: "sage", label: "Sage" },
    { id: "sdpa", label: "SDPA" },
  ],
  hardware: null,
  pending: null,
};

/**
 * The attention backend the owner has CHOSEN: the one waiting for the next job when there is one, else the applied one
 * (Z-424). `PUT /api/v1/settings` only queues a change, so `settings.attention` (the applied value) stays on Auto until a job
 * starts; a chip, its checked state and the refusal sentence under it read the choice, or a Veda pick on an LTX checkpoint
 * could never show its refusal before a job ran. What actually ran is the receipt's `attention_resolved`, never this.
 */
export function chosenAttention(settings: EngineSettings): string {
  const waiting = settings.pending?.attention;
  return typeof waiting === "string" && waiting !== "" ? waiting : settings.attention;
}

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
  const cap = liveGuardLimitMb(hardware) ?? hardware?.vram_cap_mb ?? null;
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

/**
 * The card the status pill names until the worker has said which one it found: the RX 7900 XTX this studio was
 * first drawn for, and the 20.8 GB (21,280 MB) the memory guard holds that card to.
 */
export const DEFAULT_CARD_NAME = "RX 7900 XTX";
export const DEFAULT_VRAM_BUDGET_MB = 21280;

/** "NVIDIA GeForce RTX 5070 Ti" -> "RTX 5070 Ti", "AMD Radeon RX 7900 XTX" -> "RX 7900 XTX": the vendor and the family word are the pill's noise. */
export function cardShortName(hardware: HardwareInfo | null): string {
  const device = (hardware?.device ?? "").trim();
  if (!device) return DEFAULT_CARD_NAME;
  const short = device.replace(/^(NVIDIA|AMD)\s+/i, "").replace(/^(GeForce|Radeon)\s+/i, "").trim();
  return short || DEFAULT_CARD_NAME;
}

/**
 * The dedicated memory the pill measures against, in MB. On a Linux host the guard cancels a job only when the card is out of room, almost
 * nothing free (owner msg-55, msg-57: the card's free memory, not an assumed cap), and the pill reads that limit on any vendor. Elsewhere a
 * card that is not an AMD one is measured against the cap the
 * worker reports for it (an RTX 5070 Ti is held to 13.1 GB, not to 20.8). An AMD card keeps the studio's own 20.8 GB, and
 * so does a machine whose worker has not reported yet: that figure is the one the AMD documents quote, and reading the
 * worker's cap there would move a number nobody asked to move.
 */
export function vramBudgetMb(hardware: HardwareInfo | null): number {
  const live = liveGuardLimitMb(hardware);
  if (live !== null) return live;
  const cap = hardware?.vram_cap_mb ?? null;
  const vendor = (hardware?.vendor ?? "").toUpperCase();
  return vendor !== "" && vendor !== "AMD" && cap !== null && cap > 0 ? cap : DEFAULT_VRAM_BUDGET_MB;
}

/** "20.8", "13.1": a budget in GB with one decimal, the way the pill prints it. */
export function budgetGb(budgetMb: number): string {
  return (budgetMb / 1024).toFixed(1);
}

/** How far above the budget the pill's gauge turns amber (the 7900 XTX's 20.8 GB -> 21.8 GB tight margin, 1,040 MB). */
export const VRAM_TIGHT_MARGIN_MB = 1040;

/**
 * The architecture the diagnostics flyout and the settings popover name. The RX 7900 XTX keeps the names the studio
 * was drawn with; any other card says what the worker found (device and driver backend), because "Navi 31 - gfx1100"
 * on an RTX 5070 Ti is a label that lies.
 */
export function cardArchLabels(hardware: HardwareInfo | null): { flyout: string; tag: string } {
  const device = hardware?.device ?? "";
  if (!hardware || !device || device.includes("7900 XTX")) return { flyout: "Navi 31 - gfx1100", tag: "gfx1100" };
  const backend = hardware.backend ?? "";
  return { flyout: backend ? `${device} - ${backend}` : device, tag: backend || "gpu" };
}

/** The label the settings button shows for the active profile ("Profile 4"). */
export function activeProfileLabel(settings: EngineSettings): string {
  return profileShortName(settings.memory_profile);
}

/**
 * What the panel says in place of a profile switch (Z-165, owner msg-024 item 7).
 *
 * It names the profile the engine applied and the rule behind it, rather than a fixed "Profile 4": that
 * badge would be false twice over. Stills run Profile 1 (`config.MEMORY_PROFILE_IMAGE_DEFAULT`), and on a
 * card under 20 GB even stills run 4 (`config.set_vram_cap_from_total`), so the panel reads the applied
 * profile out of the gateway and states the split instead of pinning one number.
 *
 * The chips are gone from the Studio; `PUT /api/v1/settings` still honours an operator override, which is
 * what `config.set_profile_for_kind` is written to respect and `ci_check` stage 4 pins.
 */
export function profileLockNote(settings: EngineSettings): string {
  return (
    `${profileShortName(settings.memory_profile)} - enforced by the engine: video 4, stills 1 ` +
    "(stills 4 on a card under 20 GB). No switch here."
  );
}

/** What the panel says about a change that is waiting for the next job. */
export function pendingNote(settings: EngineSettings): string | null {
  const pending = settings.pending;
  if (!pending) return null;
  const parts: string[] = [];
  if (typeof pending.memory_profile === "number" && pending.memory_profile !== settings.memory_profile) {
    // 0 is the clearing value (Z-401): "Profile 0" is no profile. A queued clear returns the engine to its own split.
    parts.push(
      pending.memory_profile === 0 ? "the engine's own choice (video Profile 4, stills Profile 1)" : profileShortName(pending.memory_profile)
    );
  }
  if (typeof pending.attention === "string" && pending.attention !== settings.attention) {
    parts.push(`attention ${pending.attention}`);
  }
  return parts.length > 0 ? `${parts.join(" and ")} takes effect at the next job (nothing is unloaded now)` : null;
}

// -----------------------------------------------------------------------------------------------------------
// The attention selector (Z-134)
//
// The wire's four backends, in the words the panel shows them in. The label carries the trade, because "Veda"
// and "Flash" mean nothing on their own to someone choosing: Veda is the learned *sparse* path (H3's own,
// 3.75 ms vs 5.40 ms dense on this card), Flash is the dense fused WMMA kernel, SDPA is the portable fallback.
// "Auto" is not "let the engine pick at random" - it resolves per family, and on MiniMax H3 it resolves to
// Veda. The resolution table below mirrors `config.attention_for` in the worker so the panel can say what
// Auto will really do before a job runs; `probe_attention_telemetry_ui.mjs` pins the two against each other.
// -----------------------------------------------------------------------------------------------------------

/** A resolved backend's short name, for the Auto chip that has to say what Auto picked. */
const ATTENTION_SHORT_NAME: Readonly<Record<string, string>> = {
  veda: "Veda",
  vsa: "VSA",
  flash: "Flash",
  sage: "Sage",
  sdpa: "SDPA",
};

/**
 * The chip label for one backend id. An id this build does not know is shown as the wire sent it.
 *
 * Z-389: the Auto chip printed "Auto (Veda on H3)" on every model, because the label was H3's resolution with
 * no family in hand. On an LTX GGUF checkpoint that put the word Veda on the lit chip of a panel whose Auto
 * resolves to flash (`GET /api/v1/families` says flash for every LTX family), and the owner read it as Veda
 * having been selected for him. A label may name a backend only when the family and the platform in hand
 * resolve to it: with a platform it prints what Auto resolves to *here*, and with neither it says "Auto" and
 * claims nothing. The sentence under the chips (`attentionResolutionNote`) carries the longer version.
 */
export function attentionChipLabel(id: string, family?: string | null, platform?: string): string {
  switch (id) {
    case "auto": {
      if (platform === undefined) return "Auto";
      const resolved = resolveAttention("auto", family ?? null, platform);
      const short = ATTENTION_SHORT_NAME[resolved];
      return short === undefined ? "Auto" : `Auto (${short} here)`;
    }
    case "veda":
      return "Veda (Sparse)";
    case "vsa":
      return "VSA (Sparse)";
    case "flash":
      return "Flash (Dense)";
    case "sage":
      return "Sage (Quantized)";
    case "sdpa":
      return "SDPA";
    default:
      return id.toUpperCase();
  }
}

/** One line on what a backend is, for the chip's tooltip. */
export function attentionHint(id: string): string {
  switch (id) {
    case "auto":
      return (
        "Each family's own best: Veda on MiniMax H3, VSA on FastH3 Omni, the platform's fused kernel everywhere " +
        "else. Sparse execution requires ≥ 100 frames and passed sparse attention gates; otherwise execution " +
        "falls back to platform dense attention. The native core runs Flash (Dense) at every length until a " +
        "visual-quality gate approves the sparse path - except FastH3 Omni, whose manifest declares no dense " +
        "mode, so auto is its VSA there too. The shot's receipt says which ran."
      );
    case "veda":
      return "Learned sparse attention - MiniMax H3's own path, and the fastest of the four on this card.";
    case "vsa":
      return "Video Sparse Attention - FastH3 Omni's own path; no predictor bundle, dense prefix plus sparse reference tiles.";
    case "flash":
      return "Dense fused attention: the WMMA kernel. Every token attends to every token.";
    case "sage":
      return "Quantized attention. Needs its own runtime, so it is only offered when the worker reports it.";
    case "sdpa":
      return "PyTorch's portable fallback: correct everywhere, the slowest of the four.";
    default:
      return id;
  }
}

/** Families whose own attention path Auto selects (mirrors `config.ATTENTION_FAMILY_AUTO`). */
export const ATTENTION_FAMILY_AUTO: Readonly<Record<string, string>> = {
  h3_eros: "veda",
  h3_fl2va: "veda",
  h3_fasth3_omni: "vsa",
  ph3_image: "flash",
  minimax_h3_image: "flash",
  minimax_h3_image_hybrid: "flash",
  h3_fl2va_w4a8: "veda",
  h3_fasth3_omni_w4a8: "vsa",
  // no predictor file, so its own automatic attention is dense flash (named here, or Auto would read as the platform's word)
  h3_ref2va_w4a8: "flash",
};

/**
 * The backend the worker would pick for a family on this machine under auto.
 * Note: Under AUTO, this names the family's capable sparse mode (e.g. Veda/VSA), while sparse gateway
 * execution requires meeting frame thresholds (≥ 100 frames) and passing SPARSE_ATTENTION_GATES;
 * when gates are unengaged or frame count is below threshold, gateway execution falls back to platform
 * dense/flash attention.
 */
export function resolveAttention(
  mode: string,
  family: string | null | undefined,
  platform: string
): string {
  if (mode !== "auto") return mode;
  return (family !== null && family !== undefined && ATTENTION_FAMILY_AUTO[family]) || platform;
}

/**
 * What this card runs when nothing is chosen: the first fused backend the worker reported, else SDPA. This is
 * the worker's own `_PLATFORM_ATTENTION` read from the health rather than assumed.
 */
export function platformAttention(hardware: HardwareInfo | null): string {
  const modes = hardware?.attention_modes ?? [];
  if (modes.includes("flash")) return "flash";
  if (modes.includes("veda")) return "veda";
  return "sdpa";
}

/**
 * Families whose native manifest declares no dense attention mode, so the core's `auto` is that family's own
 * sparse path instead of dense Flash. This mirrors `auto_for_family` (`native/core/src/ipc_engine.cpp:101`),
 * which returns `Auto` when a manifest declares `flash` or `sdpa` (or no modes at all) and otherwise the sparse
 * mode it does declare. Read off the manifests rather than assumed: `h3_fasth3_omni` declares `["vsa"]`,
 * `h3_fl2va` declares `["sdpa", "flash", "veda"]`, `ltx2_5_distilled` declares `["sdpa"]` - only the first has
 * nowhere dense to fall.
 */
export const NATIVE_AUTO_SPARSE: Readonly<Record<string, string>> = {
  h3_fasth3_omni: "vsa",
  h3_fasth3_omni_w4a8: "vsa",
};

/**
 * Families whose loader forces a backend whatever the studio chose, so an explicit chip is a request and not a
 * promise. Measured in `engine_bridge._load_h3`, which sets `offload.shared_state["_attention"]` from the wiring
 * it just loaded rather than from the setting: `vsa` unconditionally for the FastH3 Omni student, `veda` only
 * when the choice IS Veda *and* the family ships `veda_predictor`, `flash` for every other choice on the other
 * H3 families. The non-H3 loaders (`_load_ltx*`, `_load_wan*`) never set the key at all. So "Flash (Dense) on
 * every family" was false on both counts, in the same way the Auto note was before Z-152 / Z-156.
 */
export const ATTENTION_CHOICE_FORCED: Readonly<Record<string, string>> = {
  h3_fasth3_omni: "vsa",
  h3_fasth3_omni_w4a8: "vsa",
};

/** Families whose legacy loader takes the sparse path only when the choice is exactly Veda (see above). */
export const H3_SPARSE_ONLY_BY_VEDA: readonly string[] = ["h3_eros", "h3_fl2va", "h3_fl2va_w4a8"];

/**
 * The attention modes each family's native manifest declares (`attention_modes` in
 * `native/manifests/<family>.json`). `validate_h3_job` refuses an explicit mode outside its family's list by
 * name (`native/core/src/ipc_engine.cpp:558-566`), so a mode this table does not carry is not a setting the
 * core can honour for that family - it is a job that dies after the queue wait (Z-290).
 *
 * Every family that ships a manifest is listed, not only the H3 pair (Z-390). The two-stage validator does
 * not read `attention` at all (`validate_two_stage_job`), so an LTX pick was silently dropped and the dense
 * path ran whatever the panel said - the Z-290 class one family over. Their manifests declare `["sdpa"]`
 * only, so Veda, VSA, Flash and Sage are modes the LTX core has no path for, and the note now says so
 * instead of the pick looking honoured.
 *
 * `probe_attention_telemetry_ui.mjs` pins the table against every manifest file on disk and against
 * `H3_VALIDATOR_FAMILIES`, so neither a third H3 family nor a new LTX manifest can appear without this list
 * being updated, and a family dropped from it reds by name.
 */
import { CORE_DECLARED_ATTENTION } from "./declaredAttention.generated";
export { CORE_DECLARED_ATTENTION };

/**
 * The modes the hybrid path rewrites to `auto` before the core validates them (`h3_hybrid.py:411-413`), so they
 * never reach that refusal: an explicit Veda or VSA on a native H3 job runs the family's own `auto` instead.
 * Those are ignored rather than refused, and the note under the chips already says so.
 */
export const HYBRID_CLAMPED_ATTENTION: readonly string[] = ["veda", "vsa"];

/**
 * The families that clamp runs for. `wire_attention_mode` lives in `h3_hybrid.py`, and the H3 hybrid path is
 * the only caller, so the exemption from `veda`/`vsa` is an H3 fact and not a rule about attention in general.
 * Scoping it matters for Z-390: read family-blind, the exemption would keep the note silent on exactly the two
 * chips an LTX family cannot run, which is the defect the row was filed for. The probe pins this set against
 * `H3_VALIDATOR_FAMILIES` so a family that gains the clamp has to be added here.
 */
export const HYBRID_CLAMP_FAMILIES: ReadonlySet<string> = new Set([
  "h3_fl2va",
  "h3_fasth3_omni",
  "h3_eros",
  "h3_fl2va_w4a8",
  "h3_fasth3_omni_w4a8",
  "h3_ref2va_w4a8",
]);

/**
 * True when this family's core declares no such mode and nothing clamps the choice before it, so picking it
 * cannot run there: the native route refuses the job by name and the legacy loader ignores the pick. `auto` is
 * always available, and a family with no manifest of its own makes no claim.
 */
export function attentionModeRefused(family: string | null | undefined, mode: string): boolean {
  if (family === null || family === undefined || family === "") return false;
  const declared = CORE_DECLARED_ATTENTION[family];
  if (declared === undefined) return false;
  if (mode === "auto") return false;
  // The clamp is an H3 fact (HYBRID_CLAMP_FAMILIES), not a general one: on an LTX family nothing rewrites the
  // pick, so Veda and VSA are refused like any other undeclared mode (Z-390).
  if (HYBRID_CLAMPED_ATTENTION.includes(mode) && HYBRID_CLAMP_FAMILIES.has(family)) return false;
  return !declared.includes(mode);
}

/**
 * The sentence for a chip this family cannot run, or null when the chip is fine. It stays true whichever way
 * the backend settles Z-290: "the core cannot run it there" holds whether the core refuses the mode by name
 * (as it does now) or the hybrid path rewrites it to `auto` before the core ever sees it (the one-line fix
 * filed on `h3_hybrid.py`), which is why it does not promise a refusal.
 */
export function attentionRefusalNote(family: string | null | undefined, mode: string): string | null {
  if (!attentionModeRefused(family, mode)) return null;
  const declared = (family !== null && family !== undefined ? CORE_DECLARED_ATTENTION[family] : undefined) ?? [];
  // An arrow, not the bare function: `map` would hand the label helper an index as its second argument, which
  // is now the family (Z-389).
  const names = declared.map((mode) => attentionChipLabel(mode)).join(", ");
  return `${attentionChipLabel(mode)} is not a mode ${family} declares: its manifest offers ${names} only, so the core cannot run it there. The legacy loader runs the family's own path whatever is chosen here.`;
}

/**
 * The panel's own sentence about what the current choice resolves to: "Auto -> Veda on MiniMax H3, VSA on
 * FastH3 Omni, Flash elsewhere" under Auto, and what the family's loader will really load under an explicit
 * chip. Null while the hardware has not reported, because the resolution of Auto depends on it.
 *
 * Since the 2026-10-29 19:30 dual-model directive there are two H3 paths, and they do not share a backend: the
 * FL2VA model takes Veda, the 8-step FastH3 Omni takes its own VSA student. A note that named only Veda would
 * be wrong for half the H3 checkpoints, so it names both.
 *
 * The note names the route because the two routes resolve `auto` differently and the old sentence promised a
 * fallback neither one implements. The legacy worker sets the key from the loaded wiring (`engine_bridge._load_h3`,
 * 30bd7dc): `vsa` for FastH3 Omni, `veda` for FL2VA when its predictor bundle is present, `flash` otherwise - at
 * every clip length, with no tile-budget test. The native core's `auto` is dense Flash at every length until a
 * visual-quality gate approves the sparse path (`VedaOptions::auto_min_budget_tiles` is infinity by default,
 * d15edd7, so `SparseAttention::advise` declines every job) - except on a family whose manifest declares no
 * dense mode at all, where `auto_for_family` resolves to that family's sparse mode and a core without the module
 * refuses the job by name (a0aa46a, `h3_fasth3_omni`). A note reading "Flash on a short clip" would be false on
 * both routes: the legacy one never falls back, and the native one never stops.
 */
export function attentionResolutionNote(settings: EngineSettings, family?: string | null): string | null {
  if (settings.hardware === null) return null;
  const platform = platformAttention(settings.hardware);
  const pick = chosenAttention(settings);
  if (pick !== "auto") {
    const chosen = attentionChipLabel(pick);
    // An explicit chip used to read "on every family", which is false: `_load_h3` overwrites the key from the
    // loaded wiring, so FastH3 Omni runs VSA whatever is picked and the other H3 families run the dense wiring
    // unless the pick is Veda. Name that instead of repeating the setting back.
    const forced = family ? ATTENTION_CHOICE_FORCED[family] : undefined;
    if (forced) {
      return `${chosen} is a request: ${family} loads its own sparse wiring and runs ${attentionChipLabel(forced)} whatever is chosen here. The shot's receipt says which ran.`;
    }
    if (family && H3_SPARSE_ONLY_BY_VEDA.includes(family)) {
      return pick === "veda"
        ? `${chosen} loads the Veda wiring on ${family}; the legacy loader takes the sparse path only for Veda. The shot's receipt says which ran.`
        : `${chosen} is a request: the legacy loader takes the sparse wiring only for Veda, so ${family} runs Flash (Dense) there. The shot's receipt says which ran.`;
    }
    return `${chosen} is what the engine is asked for; each family's loader can override it, and the shot's receipt names what ran.`;
  }
  if (family) {
    const sparse = resolveAttention("auto", family, platform);
    const label = attentionChipLabel(sparse);
    // The two H3 families have a sparse path, and which route runs decides whether `auto` takes it: the legacy
    // worker loads the sparse wiring and never falls back, the native core runs dense Flash at every length
    // until the quality gate - unless the manifest declares no dense mode, in which case both routes land on the
    // same sparse path and the note says so instead of promising a dense run that cannot happen.
    if (NATIVE_AUTO_SPARSE[family] === sparse) {
      return `Auto resolves to ${label} on ${family} on both routes: the legacy worker loads its sparse wiring, and the native core declares no dense mode for this family, so auto is ${label} there too.`;
    }
    return sparse === "veda" || sparse === "vsa"
      ? `Auto resolves to ${label} on ${family} on the legacy route (sparse execution requires ≥ 100 frames and passed sparse gates; with unengaged gates, the gateway falls back to Flash (Dense)); the native core runs Flash (Dense) at every length until a visual-quality gate approves the sparse path.`
      : `Auto resolves to ${label} on ${family}.`;
  }
  // No checkpoint, so there is no resolution for *this* selection to report: the table is what Auto does per
  // family, and it says so rather than opening with "Auto resolves to Veda" (Z-389 - on an empty panel that
  // read as a claim about the next job).
  return `No checkpoint selected: Auto resolves per family - Veda on MiniMax H3 (FL2VA), VSA on FastH3 Omni, ${attentionChipLabel(platform)} everywhere else.`;
}
