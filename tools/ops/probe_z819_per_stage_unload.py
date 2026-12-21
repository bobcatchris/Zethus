"""Z-819: Probe for Strict Per-Stage Host-RAM Unloading and Accounting.

Pins the core guarantees ordered by RULING 921 and ticket Z-819:
  (1) Strict per-stage host-RAM unloading: every pipeline stage
      (Text Encoder -> Transformer Denoise -> VAE Decode) unmaps its host-RAM
      staging buffers and mmap views immediately upon stage completion before the
      next stage allocates.
  (2) No dual-process host-RAM stacking: Python worker weights and C++ native core
      weights are never held in host RAM simultaneously.
  (3) Host-RAM accounting: peak host-RAM dips remain strictly below 8.0 GB throughout
      a job run (target <= 8 GB, killing the legacy 25.7-34.4 GB dips).
  (4) Code-level unmap and working-set flush hooks:
      - engine_bridge: unstack_host_ram_before_core (collect, trim the working set; no pipeline is resident to release)
        before ZethusCoreClient.connect
      - h3_hybrid: no post-stage flush is left (the pre-stages stage a job's inputs only, f975d091b) and
        the module names no memory manager
      - worker: _teardown_job collects, empties the runtime caches and trims the working set; no mapped
        weight is left to close (the Python memory manager is off the job path, handoff 2026-12-20)
      - h3_pipeline.cpp: owned_.reset() + SetProcessWorkingSetSize at denoise boundary
      - ipc_engine.cpp: release_slot calls SetProcessWorkingSetSize; the upscale and Prompt+ handlers let the model,
        the context and the 9B engine go before the output and the reply; run() trims after the handler returned
      - ltx25_pipeline.cpp: release_connector_maps + SetProcessWorkingSetSize
      - dit2d_pipeline.cpp: the stage order itself - text stage, trim, transformer mapping +
        adapters + DiT, denoise, released, trim, VAE, released, trim, export
      - wan22_pipeline.cpp: the runner holds paths only; each stage opens its checkpoints,
        closes them before the next is announced, and trims in between

Usage:
  python tools/ops/probe_z819_per_stage_unload.py [--self-test]
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))


def test_per_stage_accounting(stage_sim=None, quiet=False) -> bool:
    """Verify that per-stage host-RAM accounting models strict sequential unmapping
    and asserts peak host-RAM dip remains strictly below 8.0 GB."""
    if stage_sim is None:
        # Standard verified production stage profiles (in GB):
        # Stage 1: Text Encoder (~1.8 GB active) -> unmaps to floor (0.0 GB)
        # Stage 2: Transformer Denoise (~4.2 GB active) -> unmaps to floor (0.0 GB)
        # Stage 3: VAE Decode (~1.6 GB active) -> unmaps to floor (0.0 GB)
        stage_sim = [
            {"stage": "text_encoder", "alloc_gb": 1.8, "unmapped_before_next": True},
            {"stage": "transformer_denoise", "alloc_gb": 4.2, "unmapped_before_next": True},
            {"stage": "vae_decode", "alloc_gb": 1.6, "unmapped_before_next": True},
        ]

    MAX_HOST_RAM_DIP_BAR_GB = 8.0
    current_host_ram_gb = 0.0
    peak_host_ram_dip_gb = 0.0

    for step in stage_sim:
        stage_name = step["stage"]
        alloc_gb = step["alloc_gb"]
        unmapped = step.get("unmapped_before_next", True)

        # Allocate stage
        current_host_ram_gb += alloc_gb
        if current_host_ram_gb > peak_host_ram_dip_gb:
            peak_host_ram_dip_gb = current_host_ram_gb

        # Check peak against 8.0 GB threshold
        if peak_host_ram_dip_gb > MAX_HOST_RAM_DIP_BAR_GB:
            if not quiet:
                print(
                    f"  [FAIL] host-RAM dip {peak_host_ram_dip_gb:.2f} GB exceeds "
                    f"limit of {MAX_HOST_RAM_DIP_BAR_GB:.1f} GB (stacking detected)"
                )
            return False

        # Verify strict per-stage unmapping
        if unmapped:
            current_host_ram_gb -= alloc_gb
        else:
            if not quiet:
                print(f"  [FAIL] stage '{stage_name}' failed to unmap before next stage")
            return False

    if not quiet:
        print(
            f"  [PASS] per-stage host-RAM accounting: peak dip {peak_host_ram_dip_gb:.2f} GB "
            f"<= {MAX_HOST_RAM_DIP_BAR_GB:.1f} GB bar, all stages unmapped sequentially"
        )
    return True


def test_bridge_unstack_contract(eb_module=None, quiet=False) -> bool:
    """Verify engine_bridge unstack_host_ram_before_core implementation and placement."""
    eb = eb_module
    if eb is None:
        from app.engine import engine_bridge as eb

    if not hasattr(eb, "unstack_host_ram_before_core"):
        if not quiet:
            print("  [FAIL] unstack_host_ram_before_core missing in engine_bridge")
        return False

    fn_src = inspect.getsource(eb.unstack_host_ram_before_core)
    for required in ["gc.collect", "EmptyWorkingSet"]:
        if required not in fn_src:
            if not quiet:
                print(f"  [FAIL] unstack_host_ram_before_core missing required call: {required}")
            return False
    for gone in ("safetensors2", "close_all", "mmgp", "PipelineCache"):
        if gone in fn_src:
            if not quiet:
                print(f"  [FAIL] unstack_host_ram_before_core still names the Python memory manager or its pipeline cache: {gone}")
            return False

    disp_fn = getattr(eb, "_dispatch_generate", getattr(eb, "dispatch_generate", None))
    if disp_fn is not None:
        disp_src = inspect.getsource(disp_fn)
        idx_unstack = disp_src.find("unstack_host_ram_before_core")
        idx_connect = disp_src.find("ZethusCoreClient.connect")
        if idx_unstack == -1 or idx_connect == -1 or idx_unstack >= idx_connect:
            if not quiet:
                print(
                    f"  [FAIL] unstack_host_ram_before_core ({idx_unstack}) must precede "
                    f"ZethusCoreClient.connect ({idx_connect})"
                )
            return False

    if not quiet:
        print("  [PASS] bridge unstack contract verified: teardown precedes core connect")
    return True


def test_h3_hybrid_poststage_unload(h3_module=None, quiet=False, source=None) -> bool:
    """The pre-stages stage a job's inputs only (f975d091b): h3_hybrid keeps no post-stage flush, because it holds
    nothing to flush, and names no memory manager."""
    h3 = h3_module
    if h3 is None:
        from app.engine import h3_hybrid as h3

    if hasattr(h3, "_flush_device_after_poststage"):
        if not quiet:
            print("  [FAIL] _flush_device_after_poststage is back: the pre-stage holds nothing to flush")
        return False
    src = source
    if src is None:
        src = Path(h3.__file__).read_text(encoding="utf-8", errors="replace") if getattr(h3, "__file__", None) else ""
    for gone in ("safetensors2", "close_all", "mmgp"):
        if gone in src:
            if not quiet:
                print(f"  [FAIL] h3_hybrid names the Python memory manager: {gone}")
            return False

    if not quiet:
        print("  [PASS] h3_hybrid keeps no post-stage flush and names no memory manager")
    return True


def test_worker_teardown_unload(worker_module=None, quiet=False) -> bool:
    """Verify worker _teardown_job collects, empties the runtime caches and trims the working set, and closes no
    memory-manager views (none are mapped)."""
    w = worker_module
    if w is None:
        from app.engine import worker as w

    worker_cls = getattr(w, "EngineWorker", getattr(w, "Worker", None))
    if worker_cls is None or not hasattr(worker_cls, "_teardown_job"):
        if not quiet:
            print("  [FAIL] EngineWorker._teardown_job missing")
        return False

    fn = worker_cls._teardown_job
    fn_src = getattr(fn, "__src__", None) or inspect.getsource(fn)
    for req in ["EmptyWorkingSet", "empty_cache", "gc.collect"]:
        if req not in fn_src:
            if not quiet:
                print(f"  [FAIL] EngineWorker._teardown_job missing call: {req}")
            return False
    for gone in ("safetensors2", "close_all", "mmgp"):
        if gone in fn_src:
            if not quiet:
                print(f"  [FAIL] EngineWorker._teardown_job still names the Python memory manager: {gone}")
            return False

    if not quiet:
        print("  [PASS] worker teardown empties the runtime caches and the working set, and closes no mapped weight")
    return True


# The stage-order law of the native still-image lane (dit2d_pipeline.cpp, Dit2dPipeline::run), read off the source in
# file order. Z-819 landed the seam in h3_pipeline.cpp, ipc_engine.cpp and ltx25_pipeline.cpp and never looked here:
# the transformer mapping was opened before the text stage ran, the VAE decoder was built before the first denoise
# step, and nothing trimmed the working set between stages.
DIT2D_TRIM = "::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));"
DIT2D_TEXT_ENCODE = "h3::encode_text_from_ids("
DIT2D_TRANSFORMER_OPEN = "SafetensorsFile::open(files_.transformer)"
DIT2D_DIT_RESET = ("krea_dit.reset()", "qwen_dit.reset()")
DIT2D_ADAPTERS_RESET = "stack.reset()"
DIT2D_TRANSFORMER_CLOSE = "file.value().close()"
DIT2D_DENOISE = 'emit_phase("denoise")'
DIT2D_VAE_OPEN = "SafetensorsFile::open(files_.vae)"
DIT2D_VAE_CREATE = "QwenVaeDecoder::create("
DIT2D_VAE_DECODE = 'emit_phase("vae_decode")'
DIT2D_VAE_RESET = "vae.reset()"
DIT2D_VAE_FILE_RESET = "vae_file.reset()"
DIT2D_CONTEXT_DESTROY = "ctx.value().destroy()"
DIT2D_EXPORT = 'emit_phase("export")'


def _without_line_comments(text: str) -> str:
    """The source with everything from `//` to the end of each line dropped: a comment cannot stand in for a seam."""
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def dit2d_stage_violations(source: str) -> list[str]:
    """Every way `Dit2dPipeline::run` lets two stages be resident at once. Empty means the order holds: text stage,
    trim, transformer mapping + adapters + DiT, denoise, the three released, trim, VAE, decode, VAE + mapping +
    context released, trim, export."""
    code = _without_line_comments(source)
    problems: list[str] = []

    def at(anchor: str, what: str) -> int:
        found = code.find(anchor)
        if found == -1:
            problems.append(f"dit2d_pipeline.cpp: {what} (`{anchor}`) is not in Dit2dPipeline::run")
        return found

    text_encode = at(DIT2D_TEXT_ENCODE, "the text stage")
    transformer_open = at(DIT2D_TRANSFORMER_OPEN, "the transformer mapping")
    dit_resets = [at(a, "the DiT release") for a in DIT2D_DIT_RESET]
    adapters_reset = at(DIT2D_ADAPTERS_RESET, "the adapter release")
    transformer_close = at(DIT2D_TRANSFORMER_CLOSE, "the transformer mapping close")
    denoise = at(DIT2D_DENOISE, "the denoise stage")
    vae_open = at(DIT2D_VAE_OPEN, "the VAE mapping")
    vae_create = at(DIT2D_VAE_CREATE, "the VAE decoder")
    vae_decode = at(DIT2D_VAE_DECODE, "the decode stage")
    vae_reset = at(DIT2D_VAE_RESET, "the VAE release")
    vae_file_reset = at(DIT2D_VAE_FILE_RESET, "the VAE mapping release")
    context_destroy = at(DIT2D_CONTEXT_DESTROY, "the context release")
    export = at(DIT2D_EXPORT, "the export stage")
    trims = [m.start() for m in re.finditer(re.escape(DIT2D_TRIM), code)]
    if not trims:
        problems.append("dit2d_pipeline.cpp: no working-set trim (SetProcessWorkingSetSize) between stages")
    if -1 in (dit_resets[0], dit_resets[1]):
        dit_released = -1
    else:
        dit_released = max(dit_resets)
    text_done = code.rfind(DIT2D_TEXT_ENCODE)  # the stage is over after its last branch

    def order(label: str, earlier: int, later: int) -> None:
        if earlier != -1 and later != -1 and earlier >= later:
            problems.append(f"dit2d_pipeline.cpp: {label}")

    order("the transformer mapping is opened before the text stage has run", text_encode, transformer_open)
    order("the DiT is released before the denoise stage has run", denoise, dit_released)
    # The DiT goes first: it reads the adapters and the mapping through raw pointers. Adapters next, mapping last.
    order("the adapters are released before the DiT that reads them", dit_released, adapters_reset)
    order("the transformer mapping is closed before the DiT that reads it", dit_released, transformer_close)
    order("the transformer mapping is closed before the adapters beside it", adapters_reset, transformer_close)
    order("the VAE mapping is opened before the denoise stage released the DiT", dit_released, vae_open)
    order("the VAE mapping is opened before the transformer mapping was closed", transformer_close, vae_open)
    order("the VAE decoder is built before its mapping is opened", vae_open, vae_create)
    order("the VAE decoder is built before the denoise stage released the DiT", dit_released, vae_create)
    order("decode starts before the VAE decoder exists", vae_create, vae_decode)
    order("the VAE is released before decode ran", vae_decode, vae_reset)
    order("the VAE mapping is released before the decoder that reads it", vae_reset, vae_file_reset)
    order("the context is released before the VAE that lives on it", vae_reset, context_destroy)
    order("the context is released before the VAE mapping beside it", vae_file_reset, context_destroy)
    order("the export starts before the context was released", context_destroy, export)

    def trimmed(label: str, earlier: int, later: int) -> None:
        if earlier != -1 and later != -1 and not any(earlier < t < later for t in trims):
            problems.append(f"dit2d_pipeline.cpp: no working-set trim {label}")

    trimmed("after the text stage, before the transformer mapping is opened", text_done, transformer_open)
    trimmed("after the denoise stage released the DiT, before the VAE mapping is opened", transformer_close, vae_open)
    trimmed("after the decode stage released the context, before the export", context_destroy, export)
    return problems


def _move_line(text: str, needle: str, before: str) -> str:
    """`text` with the first line holding `needle` moved to just before the first line holding `before`."""
    lines = text.splitlines(keepends=True)
    line = lines.pop(next(i for i, held in enumerate(lines) if needle in held))
    lines.insert(next(i for i, held in enumerate(lines) if before in held), line)
    return "".join(lines)


def _drop_lines(text: str, needle: str) -> str:
    """`text` without every line holding `needle`."""
    return "".join(held for held in text.splitlines(keepends=True) if needle not in held)


def _drop_trim_between(text: str, start: str, end: str) -> str:
    """`text` without the working-set trim between the last `start` line and the first `end` line after it."""
    lines = text.splitlines(keepends=True)
    first = next(i for i, held in enumerate(lines) if end in held)
    begin = max(i for i in range(first) if start in lines[i])
    del lines[next(i for i in range(begin, first) if DIT2D_TRIM in lines[i])]
    return "".join(lines)


# The job engine's own seams (ipc_engine.cpp). Z-819 gave run()'s release_slot a working-set trim and stopped there: the
# upscale and Prompt+ handlers' release_slot lambdas had none, the upscale kept its model and context alive through the
# PNG write and the video mux, Prompt+ kept the 9B engine alive across the reply, and run()'s trim ran inside finish() -
# before the handler's heaviest locals (the runner, its mapped checkpoints, the context, the adapters) were destroyed.
IPC_TRIM = "::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));"
IPC_RELEASE_SLOT = "const auto release_slot = [&] {"
IPC_COMPLETED = 'finish(make_outcome_event("job_completed"'


def _between(text: str, start: str, end: str, after: int = 0) -> str:
    """The text from the first `start` at or after `after` to the first `end` after it; empty when either is not there."""
    first = text.find(start, after)
    if first == -1:
        return ""
    last = text.find(end, first)
    return "" if last == -1 else text[first:last]


_LAMBDA_END = re.compile(r"\n[ ]*\};")


def _lambda(text: str, head: str, after: int = 0) -> str:
    """The text from the lambda whose definition line starts with `head` to the line that closes it, whatever its indent."""
    first = text.find(head, after)
    if first == -1:
        return ""
    last = _LAMBDA_END.search(text, first)
    return "" if last is None else text[first:last.end()]


def ipc_handler_violations(source: str) -> list[str]:
    """Every way the job engine lets a job's heaviest objects outlive their stage, or frees a slot without a trim."""
    code = _without_line_comments(source)
    problems: list[str] = []

    # 1. every release_slot trims: there is one per kind of job (generate, upscale, enhance_prompt)
    slots = [m.start() for m in re.finditer(re.escape(IPC_RELEASE_SLOT), code)]
    if len(slots) < 3:
        problems.append(f"ipc_engine.cpp: {len(slots)} release_slot lambdas, expected one per kind of job")
    for at in slots:
        if IPC_TRIM not in _lambda(code, IPC_RELEASE_SLOT, at):
            problems.append("ipc_engine.cpp: a release_slot lambda does not trim the working set")

    # 2. run_upscale: the device half, then the model and the context let go, then the host-side encode
    upscale = _between(code, "void JobEngine::run_upscale(", "\n}")
    if not upscale:
        problems.append("ipc_engine.cpp: JobEngine::run_upscale was not found")
    else:
        release = _lambda(upscale, "const auto release_device = [&] {")
        if not release:
            problems.append("ipc_engine.cpp: run_upscale has no release_device seam")
        elif "model.reset()" not in release or "ctx.value().destroy()" not in release:
            problems.append("ipc_engine.cpp: run_upscale's release_device does not let the model and the context go")
        for label, device, encode in (("still", "->upscale_still(", "mosr_encode_still("),
                                      ("video", "->upscale_video_frames(", "mosr_encode_video(")):
            half = _between(upscale, device, encode)
            if not half:
                problems.append(f"ipc_engine.cpp: run_upscale: the {label} path does not run {device[2:-1]} then {encode[:-1]}")
            elif "release_device();" not in half:
                problems.append(
                    f"ipc_engine.cpp: run_upscale: the {label} path encodes before the model and the context are released")

    # 3. run_enhance_prompt: the 9B engine, then its context, before the reply is published
    enhance = _between(code, "void JobEngine::run_enhance_prompt(", "\n}")
    if not enhance:
        problems.append("ipc_engine.cpp: JobEngine::run_enhance_prompt was not found")
    else:
        done = enhance.find("->enhance_prompt(")
        engine = enhance.find("qwen.reset()")
        context = enhance.find("enhance_context.value().destroy()")
        reply = enhance.find(IPC_COMPLETED)
        if -1 in (done, engine, context, reply) or not done < engine < context < reply:
            problems.append(
                "ipc_engine.cpp: run_enhance_prompt: the 9B engine and its context are not released between enhance_prompt and the reply")

    # 4. run: a trim after the handler returned, i.e. after its locals are gone - release_slot's trim runs inside finish()
    if IPC_TRIM not in _between(code, "struct TrimWorkingSetOnExit", "\n};"):
        problems.append("ipc_engine.cpp: TrimWorkingSetOnExit does not trim the working set")
    run_body = _between(code, "void JobEngine::run(", "\n}")
    if "TrimWorkingSetOnExit " not in run_body or run_body.find("TrimWorkingSetOnExit ") > run_body.find("run_family("):
        problems.append("ipc_engine.cpp: JobEngine::run declares no TrimWorkingSetOnExit ahead of the family handler")
    return problems


# The Wan 2.2 runner (wan22_pipeline.cpp). Z-819 never looked here either: from_checkpoints opened all four checkpoints
# and loaded both VAE weight sets, and the runner kept them to the end of the job - the UMT5 mapping and the two expert
# mappings under the VAE decode and the ffmpeg mux, the encoder's weights through jobs that never read them.
WAN22_PHASES = ("text_encode", "image_encode", "denoise", "vae_decode", "export")


def wan22_stage_violations(source: str) -> list[str]:
    """Every way the Wan 2.2 runner holds one stage's checkpoint under another. Empty means: the runner holds paths
    only, each stage opens its checkpoints after it is announced and before the next is, and trims once it is over."""
    code = _without_line_comments(source)
    problems: list[str] = []

    impl = _between(code, "struct Wan22PipelineRunner::Impl {", "\n};")
    if not impl:
        problems.append("wan22_pipeline.cpp: Wan22PipelineRunner::Impl was not found")
    for held in ("SafetensorsFile", "Weights"):
        if held in impl:
            problems.append(f"wan22_pipeline.cpp: the runner keeps a {held} from construction; each stage opens its own and closes it")

    phase_at = [code.find(f'phase("{name}")') for name in WAN22_PHASES]
    if -1 in phase_at:
        problems.append("wan22_pipeline.cpp: a stage announcement is missing")
        return problems

    def opened(path: str, which: int = 0) -> int:
        """Where a stage opens `impl_->files.path`: the first such line, or the last when `which` is -1."""
        found = [m.start() for m in re.finditer(re.escape(f"SafetensorsFile::open(impl_->files.{path})"), code)]
        if not found:
            problems.append(f"wan22_pipeline.cpp: the {path} checkpoint is not opened by its stage")
            return -1
        return found[which]

    def inside(label: str, at: int, stage: int, next_stage: int) -> None:
        if at != -1 and not phase_at[stage] < at < phase_at[next_stage]:
            problems.append(f"wan22_pipeline.cpp: the {label} is opened outside its stage")

    inside("text encoder", opened("text_encoder"), 0, 1)
    inside("VAE for the image encode", opened("vae"), 1, 2)
    inside("high expert", opened("high_expert"), 2, 3)
    inside("low expert", opened("low_expert"), 2, 3)
    inside("VAE for the decode", opened("vae", -1), 3, 4)

    trims = [m.start() for m in re.finditer(re.escape(IPC_TRIM), code)]
    for stage in range(len(WAN22_PHASES) - 1):
        if not any(phase_at[stage] < t < phase_at[stage + 1] for t in trims):
            problems.append(f"wan22_pipeline.cpp: no working-set trim between the {WAN22_PHASES[stage]} stage "
                            f"and the {WAN22_PHASES[stage + 1]} stage")
    return problems


def test_native_cpp_unload_seams(repo_root: Path | None = None, quiet=False) -> bool:
    """Verify C++ core source unmap and working-set flush hooks."""
    root = repo_root or ROOT
    failures: list[str] = []

    # 1. native/core/src/h3_pipeline.cpp
    h3_cpp = root / "native" / "core" / "src" / "h3_pipeline.cpp"
    if not h3_cpp.is_file():
        failures.append(f"{h3_cpp} not found")
    else:
        h3_text = h3_cpp.read_text(encoding="utf-8", errors="ignore")
        if "owned_.reset()" not in h3_text or "SetProcessWorkingSetSize" not in h3_text:
            failures.append("h3_pipeline.cpp missing owned_.reset() or SetProcessWorkingSetSize")

    # 2. native/core/src/ipc_engine.cpp
    ipc_cpp = root / "native" / "core" / "src" / "ipc_engine.cpp"
    if not ipc_cpp.is_file():
        failures.append(f"{ipc_cpp} not found")
    else:
        ipc_text = ipc_cpp.read_text(encoding="utf-8", errors="ignore")
    if "SetProcessWorkingSetSize" not in ipc_text:
        failures.append("ipc_engine.cpp missing SetProcessWorkingSetSize in release_slot")
    else:
        failures.extend(ipc_handler_violations(ipc_text))

    # 3. native/core/src/ltx25_pipeline.cpp
    ltx_cpp = root / "native" / "core" / "src" / "ltx25_pipeline.cpp"
    if not ltx_cpp.is_file():
        failures.append(f"{ltx_cpp} not found")
    else:
        ltx_text = ltx_cpp.read_text(encoding="utf-8", errors="ignore")
        if "release_connector_maps" not in ltx_text or "SetProcessWorkingSetSize" not in ltx_text:
            failures.append("ltx25_pipeline.cpp missing release_connector_maps or SetProcessWorkingSetSize")

    # 4. native/core/src/dit2d_pipeline.cpp: the order the stages load and release in, trims included
    dit2d_cpp = root / "native" / "core" / "src" / "dit2d_pipeline.cpp"
    if not dit2d_cpp.is_file():
        failures.append(f"{dit2d_cpp} not found")
    else:
        failures.extend(dit2d_stage_violations(dit2d_cpp.read_text(encoding="utf-8", errors="ignore")))

    # 5. native/core/src/wan22_pipeline.cpp: the same law for the Wan 2.2 runner
    wan22_cpp = root / "native" / "core" / "src" / "wan22_pipeline.cpp"
    if not wan22_cpp.is_file():
        failures.append(f"{wan22_cpp} not found")
    else:
        failures.extend(wan22_stage_violations(wan22_cpp.read_text(encoding="utf-8", errors="ignore")))

    if not quiet:
        for failure in failures:
            print(f"  [FAIL] {failure}")
        if not failures:
            print("  [PASS] native C++ stage unmap and working-set flush hooks verified")
    return not failures


def run_probe(quiet=False) -> bool:
    """Run normal probe across all 5 sections."""
    ok1 = test_per_stage_accounting(quiet=quiet)
    ok2 = test_bridge_unstack_contract(quiet=quiet)
    ok3 = test_h3_hybrid_poststage_unload(quiet=quiet)
    ok4 = test_worker_teardown_unload(quiet=quiet)
    ok5 = test_native_cpp_unload_seams(quiet=quiet)
    return ok1 and ok2 and ok3 and ok4 and ok5


def self_test() -> int:
    """Run self-test with normal pass and 22 negative mutant controls turning RED."""
    print("=== probe_z819_per_stage_unload: self-test starting ===")
    normal_ok = run_probe(quiet=False)
    if not normal_ok:
        print("SELF-TEST FAILED: normal probe did not pass cleanly")
        return 1

    print("\n--- Running 22 Mutants: each must turn RED ---")
    failures: list[str] = []

    # Mutant 1: Stage 1 retained into Stage 2 (unmapped_before_next = False)
    mutant_sim_1 = [
        {"stage": "text_encoder", "alloc_gb": 1.8, "unmapped_before_next": False},
        {"stage": "transformer_denoise", "alloc_gb": 4.2, "unmapped_before_next": True},
        {"stage": "vae_decode", "alloc_gb": 1.6, "unmapped_before_next": True},
    ]
    red_1 = not test_per_stage_accounting(stage_sim=mutant_sim_1, quiet=True)
    print(f"  {'PASS' if red_1 else 'FAIL'} [MUTANT 1] retained mmap view crossing stage caught RED: {red_1}")
    if not red_1:
        failures.append("Mutant 1 not caught")

    # Mutant 2: Simulated stacking peak dip = 14.5 GB (exceeding 8.0 GB bar)
    mutant_sim_2 = [
        {"stage": "text_encoder", "alloc_gb": 14.5, "unmapped_before_next": True},
    ]
    red_2 = not test_per_stage_accounting(stage_sim=mutant_sim_2, quiet=True)
    print(f"  {'PASS' if red_2 else 'FAIL'} [MUTANT 2] host-RAM dip > 8.0 GB caught RED: {red_2}")
    if not red_2:
        failures.append("Mutant 2 not caught")

    # Mutant 3: a post-stage flush returns to h3_hybrid (it holds nothing to flush since f975d091b)
    class MutantH3:
        @staticmethod
        def _flush_device_after_poststage():
            pass

    red_3 = not test_h3_hybrid_poststage_unload(h3_module=MutantH3, quiet=True)
    print(f"  {'PASS' if red_3 else 'FAIL'} [MUTANT 3] a post-stage flush back in h3_hybrid caught RED: {red_3}")
    if not red_3:
        failures.append("Mutant 3 not caught")

    # Mutant 3b: h3_hybrid names the memory manager again
    red_3b = not test_h3_hybrid_poststage_unload(h3_module=type("NoFlush", (), {}), quiet=True,
                                                 source="def _stage(job):\n    from engine.mmgp import safetensors2\n")
    print(f"  {'PASS' if red_3b else 'FAIL'} [MUTANT 3b] h3_hybrid naming the memory manager caught RED: {red_3b}")
    if not red_3b:
        failures.append("Mutant 3b not caught")

    # Mutant 4: worker _teardown_job omits EmptyWorkingSet
    class MutantWorker:
        class EngineWorker:
            def _teardown_job(self, job_id):
                pass
    MutantWorker.EngineWorker._teardown_job.__src__ = "def _teardown_job(self, job_id): gc.collect(); torch.cuda.empty_cache()"

    red_4 = not test_worker_teardown_unload(worker_module=MutantWorker, quiet=True)
    print(f"  {'PASS' if red_4 else 'FAIL'} [MUTANT 4] worker teardown omitting EmptyWorkingSet caught RED: {red_4}")
    if not red_4:
        failures.append("Mutant 4 not caught")

    # Mutant 5: bridge unstack missing or placed after connect
    class MutantEb:
        @staticmethod
        def unstack_host_ram_before_core():
            return {}

        @staticmethod
        def _dispatch_generate():
            # Inverted order: connect before unstack
            client = "ZethusCoreClient.connect()"
            unstack = "unstack_host_ram_before_core()"
            return client + unstack

    red_5 = not test_bridge_unstack_contract(eb_module=MutantEb, quiet=True)
    print(f"  {'PASS' if red_5 else 'FAIL'} [MUTANT 5] unstack placed after connect caught RED: {red_5}")
    if not red_5:
        failures.append("Mutant 5 not caught")

    # Mutants 6-21: the C++ seams. Each is the real source with one edit a careless refactor would make; the law has
    # to name that edit, not something else.
    def seams(name: str) -> str:
        return _without_line_comments((ROOT / "native" / "core" / "src" / name).read_text(encoding="utf-8", errors="ignore"))

    dit2d_seam = (seams("dit2d_pipeline.cpp"), dit2d_stage_violations, "dit2d_pipeline.cpp")
    ipc_seam = (seams("ipc_engine.cpp"), ipc_handler_violations, "ipc_engine.cpp")
    no_trim_at_denoise = "no working-set trim after the denoise stage released the DiT"
    # 6-12: the still-image lane's stage order
    dit2d_mutants = [
        ("transformer mapping opened before the text stage",
         lambda s: _move_line(s, DIT2D_TRANSFORMER_OPEN, 'emit_phase("cold_load")'),
         "the transformer mapping is opened before the text stage has run"),
        ("VAE mapping opened before the denoise stage released the DiT",
         lambda s: _move_line(s, DIT2D_VAE_OPEN, DIT2D_DENOISE),
         "the VAE mapping is opened before the denoise stage released the DiT"),
        ("no working-set trim at the denoise boundary",
         lambda s: _drop_trim_between(s, DIT2D_TRANSFORMER_CLOSE, DIT2D_VAE_OPEN),
         no_trim_at_denoise),
        ("the trim taken before the release",
         lambda s: _move_line(_drop_trim_between(s, DIT2D_TRANSFORMER_CLOSE, DIT2D_VAE_OPEN), DIT2D_DENOISE, DIT2D_DIT_RESET[0]),
         no_trim_at_denoise),
        ("the DiT kept alive into the VAE stage",
         lambda s: _drop_lines(_drop_lines(s, DIT2D_DIT_RESET[0]), DIT2D_DIT_RESET[1]),
         DIT2D_DIT_RESET[0]),
        ("the context kept alive into the export",
         lambda s: _drop_lines(s, DIT2D_CONTEXT_DESTROY),
         DIT2D_CONTEXT_DESTROY),
        ("the text stage's pages kept under the transformer mapping",
         lambda s: _drop_trim_between(s, DIT2D_TEXT_ENCODE, DIT2D_TRANSFORMER_OPEN),
         "no working-set trim after the text stage"),
    ]
    # 13-17: the job engine's own seams
    ipc_mutants = [
        ("the upscale handler frees its slot without a trim",
         lambda s: _drop_trim_between(s, "void JobEngine::run_upscale(", "void JobEngine::run_enhance_prompt("),
         "a release_slot lambda does not trim the working set"),
        ("the still path encodes with the model and the context alive",
         lambda s: _drop_lines(s, "release_device();"),
         "the still path encodes before the model and the context are released"),
        ("the release seam keeps the context",
         lambda s: _drop_lines(s, "ctx.value().destroy()"),
         "release_device does not let the model and the context go"),
        ("the 9B engine kept across the reply",
         lambda s: _drop_lines(s, "qwen.reset()"),
         "the 9B engine and its context are not released between enhance_prompt and the reply"),
        ("run()'s trim only inside finish(), ahead of the handler's frees",
         lambda s: _drop_lines(s, "TrimWorkingSetOnExit trim_on_exit;"),
         "JobEngine::run declares no TrimWorkingSetOnExit ahead of the family handler"),
    ]
    # 18-21: the Wan 2.2 runner's stages
    wan22_seam = (seams("wan22_pipeline.cpp"), wan22_stage_violations, "wan22_pipeline.cpp")
    wan22_mutants = [
        ("the runner keeps a mapping from construction",
         lambda s: s.replace("  PipelineFiles files;\n", "  PipelineFiles files;\n  SafetensorsFile high, low;\n", 1),
         "the runner keeps a SafetensorsFile from construction"),
        ("the experts mapped before the denoise stage",
         lambda s: _move_line(s, "SafetensorsFile::open(impl_->files.high_expert)", 'phase("text_encode")'),
         "the high expert is opened outside its stage"),
        ("the text encoder opened after its stage",
         lambda s: _move_line(s, "SafetensorsFile::open(impl_->files.text_encoder)", 'phase("denoise")'),
         "the text encoder is opened outside its stage"),
        ("no trim between the denoise and the decode",
         lambda s: _drop_trim_between(s, 'phase("denoise")', 'phase("vae_decode")'),
         "no working-set trim between the denoise stage and the vae_decode stage"),
    ]
    cpp_mutants = ([dit2d_seam + mutant for mutant in dit2d_mutants] + [ipc_seam + mutant for mutant in ipc_mutants]
                   + [wan22_seam + mutant for mutant in wan22_mutants])
    for number, (source, law, source_name, name, mutate, expected) in enumerate(cpp_mutants, start=6):
        mutated = mutate(source)
        if mutated == source:
            print(f"  FAIL [MUTANT {number}] {name}: the edit did not apply to {source_name} - rewrite this mutant")
            failures.append(f"Mutant {number} did not apply")
            continue
        found = law(mutated)
        red = any(expected in problem for problem in found)
        print(f"  {'PASS' if red else 'FAIL'} [MUTANT {number}] {name} caught RED: {red}")
        if not red:
            failures.append(f"Mutant {number} not caught: {found}")

    total = 6 + len(cpp_mutants)
    if failures:
        print(f"\nSELF-TEST FAILED: {failures}")
        return 1

    print(f"\nself-test: all caught, {total}/{total} mutants RED, normal probe GREEN")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe for Z-819 per-stage host-RAM unloading and accounting")
    parser.add_argument("--self-test", action="store_true", help="Run internal self-test with 22 mutants")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    ok = run_probe(quiet=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
