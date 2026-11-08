"""Make one clip from a prompt on a Linux cell: the product's own gateway, its worker's text pre-stage and the core (CUDA on the NVIDIA cell, HIP with
--baseline tools/baselines/ltx25_distilled_gfx1201_v1.json on the AMD one), on the one card.

This is linux_cell_session.py with a job of your own instead of the frozen plan: the same lease (one process on the card at a time, refused when a
foreign compute context is on it), the same memory-capped scope, the same teardown of exactly the two process groups it started, and the committed route
table and claim (so the job runs native only where the repository says the cell is qualified). It judges nothing and writes no receipt: a clip made here is
a clip, not evidence. The text cache is kept, so a prompt you have used before skips the Gemma encode.

    python native/tools/gateway_session/linux_generate.py --prompt "a paper boat drifting down a rain-filled gutter, soft morning light"
        [--frames 65] [--resolution 832x480] [--seed 1234] [--negative-prompt TEXT] [--out clip.mp4]

What the cell takes (docs/NVIDIA_LINUX_CELL.md): text to video, frames = 8k + 1, up to the route entry's ceiling of 19,136 stage-2 tokens (361 frames, 15 s,
at 832x512). A bigger request is refused here with the arithmetic, because the gateway would send it to the Python worker. Needs the gateway's own Python
(torch, transformers 4.56.2, websockets): run it with that interpreter or pass --python. Measured on the RTX 5070 Ti: 31 s for 65 frames, 42 s for 121 and
136 s for 361 once the prompt's text is cached, about 9 s more the first time a prompt is seen (Gemma loads and encodes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DRIVER = HERE / "linux_cell_session.py"
BASELINE = REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v2.json"
ROUTES = REPO / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
WORK = REPO / "Temp" / "linux_generate"


def slug(text: str, limit: int = 48) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "clip"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage2_tokens(frames: int, resolution: str) -> int:
    """The core's count of stage-2 video tokens, from the gateway's own function (backend/app/config.py, torch-free), so the two cannot drift."""
    sys.path.insert(0, str(REPO / "backend"))
    from app import config   # the gateway's config module (it reads the environment, so it is imported only when asked)
    return int(config._ltx_stage2_tokens(frames, resolution))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--frames", type=int, default=65, help="8k + 1: 65 is 2.7 s, 121 is 5.0 s, 361 is 15 s at 24 fps")
    ap.add_argument("--resolution", default="832x480", help="WxH; the core serves it rounded up to a multiple of 64 on both axes (832x480 is served as 832x512)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="", help="where to put the clip (a file, or a directory); default outputs/generated/<prompt-slug>_<frames>f_s<seed>.mp4")
    ap.add_argument("--python", default="", help="the gateway's interpreter (default: this one)")
    ap.add_argument("--port", type=int, default=31199)
    ap.add_argument("--ckpts", default="")
    ap.add_argument("--mem-cap", default="36G")
    ap.add_argument("--min-free-mib", type=int, default=12000)
    ap.add_argument("--timeout-min", type=float, default=20.0)
    ap.add_argument("--allow-proc", action="append", default=[],
                    help="a program whose compute context may be on the card (repeatable): a clip is made by a person at a desktop whose card also draws the desktop, so obsidian's "
                         "context of a few tens of MiB is always allowed, as it is for --serve")
    ap.add_argument("--ceiling-tokens", type=int, default=0,
                    help="EXPERIMENT: run a clip above the qualified ceiling by raising it for this one session (a session-local copy of the route table; nothing in the "
                         "repository changes). Not part of the proof: what the cell was shown to do stops at the ceiling. The memory cap and the lease still apply.")
    ap.add_argument("--worker", action="store_true",
                    help="run the job on the Python worker (the legacy engine, memory profile 4) instead of the core: the session's route table is a copy without this "
                         "cell's entry. Not qualified on this cell, and the worker's own limits apply; for a comparison or for a clip the core's route would not take.")
    ap.add_argument("--baseline", default=str(BASELINE),
                    help="the baseline whose family, cell and prompt template the job uses: the default is the NVIDIA cell's; on the RX 9070 XT it is "
                         "tools/baselines/ltx25_distilled_gfx1201_v1.json (the card and the lease are the session driver's, not this option's)")
    args = ap.parse_args()
    if args.worker and args.ceiling_tokens:
        print("REFUSED: --worker and --ceiling-tokens are two different experiments (the first sends the job to the Python worker, the second keeps it on the core)")
        return 3

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    family, cell = base["family"], base["cell"]
    core = f"{str(base.get('backend') or 'cuda').upper()} core"
    entry = next((r for r in json.loads(ROUTES.read_text(encoding="utf-8")).get("routes", [])
                  if r.get("family") == family and r.get("capability_cell") == cell), None)
    if entry is None:
        print(f"REFUSED: the committed route table has no entry for {family} on {cell}: nothing would run on the {core} "
              f"(and the legacy path needs a worker environment this tool does not set up)")
        return 3
    ceiling = int(entry.get("max_stage2_tokens") or base["bounds"]["stage2_tokens_ceiling"])
    if args.frames < 9 or (args.frames - 1) % 8 != 0:
        print(f"REFUSED: {args.frames} frames is not 8k + 1 (9, 17, ..., 65, ..., 121): the model's temporal grid")
        return 3
    if not re.fullmatch(r"\d+x\d+", args.resolution.strip().lower()):
        print(f"REFUSED: resolution {args.resolution!r} is not WxH")
        return 3
    tokens = stage2_tokens(args.frames, args.resolution.strip().lower())
    experiment = args.ceiling_tokens > ceiling
    if experiment:
        print(f"[generate] EXPERIMENT: the qualified ceiling is {ceiling:,} stage-2 tokens; this session runs under {args.ceiling_tokens:,}. Beyond what the cell was shown to do: "
              f"the card's memory cap and the lease still apply, and a job that does not fit is cancelled or fails, nothing more.", flush=True)
        ceiling = args.ceiling_tokens
    if args.worker:
        print(f"[generate] WORKER: this session has no route entry for {family} on {cell}, so the gateway sends the job to the Python worker (the legacy engine) "
              f"and nothing runs on the {core}. Not qualified on this cell; the worker's own limits apply.", flush=True)
    elif tokens > ceiling:
        longest = max((n for n in range(9, 2049, 8) if stage2_tokens(n, "832x480") <= ceiling), default=0)
        print(f"REFUSED: {args.frames} frames at {args.resolution} is {tokens:,} stage-2 tokens; the route's ceiling on this cell is {ceiling:,} "
              f"({longest} frames at 832x512). A bigger clip would run on the Python worker, which this cell has not qualified (see docs/NVIDIA_LINUX_CELL.md and docs/AMD_LINUX_CELL.md); "
              f"--worker runs it there (the legacy engine, slower), --ceiling-tokens {tokens} runs it on the {core} as an experiment, beyond what was proved")
        return 3

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    workdir = WORK / stamp
    workdir.mkdir(parents=True, exist_ok=True)
    template = next(iter(base["workloads"].values()))
    adhoc = dict(base)
    adhoc["workloads"] = {"adhoc": {"model_id": template["model_id"], "prompt": args.prompt, "negative_prompt": args.negative_prompt,
                                    "resolution": args.resolution.strip().lower(), "frames": args.frames, "seed": args.seed, "steps": None}}
    adhoc["plan"] = [{"id": "g1", "kind": "complete", "workload": "adhoc"}]
    adhoc["what"] = "an ad-hoc single job made by linux_generate.py; not the frozen plan"
    routes_path = None
    if experiment or args.worker:
        table = json.loads(ROUTES.read_text(encoding="utf-8"))
        if args.worker:
            table["routes"] = [r for r in table["routes"] if not (r.get("family") == family and r.get("capability_cell") == cell)]
        else:
            for route in table["routes"]:
                if route.get("family") == family and route.get("capability_cell") == cell:
                    route["max_stage2_tokens"] = ceiling
                    route["reason"] = f"EXPERIMENT (linux_generate.py --ceiling-tokens {ceiling}): the ceiling is raised for one session; " + str(route.get("reason", ""))
        routes_path = workdir / ("native_routes.worker.json" if args.worker else "native_routes.experiment.json")
        routes_path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    baseline_path = workdir / "adhoc_baseline.json"
    baseline_path.write_text(json.dumps(adhoc, indent=2) + "\n", encoding="utf-8")

    cmd = [sys.executable, str(DRIVER), "--baseline", str(baseline_path), "--use-repo-tables", "--no-judge", "--keep-text-cache",
           "--task", "linux_generate", "--python", args.python or sys.executable, "--port", str(args.port), "--mem-cap", args.mem_cap,
           "--min-free-mib", str(args.min_free_mib), "--timeout-min", str(args.timeout_min), "--deadline-min", str(max(5.0, args.timeout_min - 3))]
    if args.ckpts:
        cmd += ["--ckpts", args.ckpts]
    for allowed in dict.fromkeys(["obsidian", *args.allow_proc]):
        cmd += ["--allow-proc", allowed]
    if routes_path is not None:
        cmd += ["--routes", str(routes_path)]
    print(f"[generate] {args.frames} frames at {args.resolution} ({tokens:,} stage-2 tokens, ceiling {ceiling:,}), seed {args.seed}: {args.prompt[:100]!r}", flush=True)
    done = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    record = None
    assert done.stdout is not None

    def relay() -> None:
        nonlocal record
        for line in done.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            found = re.search(r"\[session\] record (\S+legs\.json)", line)
            if found:
                record = Path(found.group(1))

    try:
        relay()
    except KeyboardInterrupt:
        # the terminal sent the Ctrl-C to the driver as well; it stops its core and its gateway and lets the lease go, and these are its last lines
        print("[generate] interrupted: waiting for the session to stop its core and gateway and release the lease", flush=True)
        relay()
    code = done.wait()
    if record is None or not record.is_file():
        print("[generate] no record: the session did not get as far as writing one (see the lines above)")
        return code or 1
    legs = json.loads(record.read_text(encoding="utf-8"))
    job = (legs.get("jobs") or [{}])[0]
    final = job.get("final_event") or {}
    clip = job.get("clip") or {}
    if final.get("event") != "job_completed" or not clip.get("path"):
        print(f"[generate] the job did not complete: {final.get('event') or job.get('post_status')}; errors {legs.get('errors')}; record {record}")
        return code or 2
    result = final.get("result") or {}
    if not args.worker and (result.get("execution_mode") != "hybrid" or result.get("engine") != "zethus-core"):
        print(f"[generate] NOTE: the job ran as {result.get('execution_mode')!r} on {result.get('engine')!r}, not the hybrid {core} route")

    source = Path(clip["path"])
    out = Path(args.out) if args.out else REPO / "outputs" / "generated"
    if args.out == "" or out.is_dir() or str(args.out).endswith("/"):
        out.mkdir(parents=True, exist_ok=True)
        out = out / f"{slug(args.prompt)}_{args.frames}f_s{args.seed}.mp4"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, out)
    steps = job.get("step_events") or []
    print(f"\n[generate] done in {job.get('wall_s')} s: {out} ({out.stat().st_size:,} bytes, sha256 {sha256_file(out)[:16]}...)")
    print(f"[generate] {result.get('width_out')}x{result.get('height_out')}, {result.get('frames_out')} frames, {result.get('audio_samples')} audio samples at "
          f"{result.get('audio_sample_rate')} Hz; text cache {'hit' if (result.get('staging') or {}).get('text_cache', {}).get('hit') else 'miss (encoded)'}; "
          f"{'worker' if args.worker else 'core'} peak {result.get('vram_dedicated_peak_mb')} MB; {len(steps)} progress events; record {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
