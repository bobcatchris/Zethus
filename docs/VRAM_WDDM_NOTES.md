# WDDM VRAM notes: what the OS counter says versus what the runtime says

Measured on this machine (AMD Radeon RX 7900 XTX, ROCm 7.2 / torch 2.12.0a0+rocm7.13.0a20260313,
Windows WDDM), 2026-10-28, during the Z-095/Z-098 investigations. Every figure below comes from the
same two sources every subsystem reads: the worker's `torch.cuda.mem_get_info` view and the Windows
performance counters `\GPU Process Memory(*)\Dedicated Usage` / `\Shared Usage` (pid-filtered on the
instance name, which is how `gpu_lease.py` and `rocm_pacing._gpu_memory_counters` both read them).

## The two views disagree, by design

| what is measured | source | typical figure after a model cycle |
|---|---|---|
| the engine's own live allocations | `torch.cuda.mem_get_info` (worker `vram_dedicated_used_mb`) | 400 - 900 MB idle after unload |
| everything Windows has committed to the process | `\GPU Process Memory(pid_*)\Dedicated Usage` | ~3300 - 4000 MB after a model cycle |
| a truly cold worker | OS counter, fresh spawn | **195.8 MB** |

Neither is wrong. `mem_get_info` answers "what can this process still allocate" through the HIP
runtime's view; the OS counter answers "what has Windows committed charged to this process". On WDDM
the runtime releases freed blocks back to **its own pool**, not to the OS, so after an unload the
runtime view returns to the context baseline while the OS commit stays high. See Z-089 for the guard
consequence: the cap breach is judged on `max(runtime view, OS commit)` precisely because the runtime
view can sit ~2 GB under the OS figure while other processes hold VRAM.

## The idle unload: what it frees and what it cannot

Sequence from the Z-095 controlled cycle (cold :31110 worker, one Krea Noct 512x512 generation,
then the Z-034 idle unload at 600 s):

| stage | OS dedicated commit | worker runtime view |
|---|---|---|
| cold worker | 195.8 MB | ~200 MB |
| after the generation | 4003.2 MB | 851.0 MB |
| after the idle unload | **3569.7 MB** | **409.0 MB** |

The unload frees everything the engine holds - the runtime view returns to the context baseline
(409 MB), `PipelineCache.release()` runs the offload manager's own release, `gc.collect()` and
`empty_cache()`. What it cannot free is the **HIP runtime's retained segments**: committed blocks the
runtime keeps pooled for reuse by this process. They are reusable by the same worker on its next job
and invisible to no one - Windows charges them to the process until the process exits.

Consequences:
- An idle unload does **not** reset what `gpu_lease.py` sees. A warm gateway keeps ~3.5 GB of
  OS-committed VRAM after a correct unload. Only the worker process exiting returns it.
- `IDLE_WORKER_EXIT_S` (default 3600, `ZETHUS_IDLE_WORKER_EXIT_S`) bounds that: past an hour idle the
  worker exits, the OS reclaims every retained segment, and the gateway respawns a fresh worker on
  the next job through `ensure_worker`.

## The compositor is part of the machine, not a workload

`dwm` holds 1.8 - 3.3 GB dedicated depending on how many windows the desktop is showing. It fluctuates
across a shift and no threshold separates it from a workload, which is why the Z-098 ruling keeps
`DEFAULT_MIN_DEDICATED_MB` at 2048 and ships **identity** (`zethus_workloads()`) as the primary Rule 1
signal: `status` lists every live Zethus GPU process by command line whether or not it clears the bar,
and prints a computed device-run bar (largest desktop holder + 10%, rounded to 100 MB) when the only
holders are the desktop shell. For a device run, `acquire --min-dedicated-mb 3700` or higher clears
the compositor while still catching a model-resident worker.

## Probing this path

`tools/ops/probe_supervisor_cancel.py` sections 8-11 pin the behavior: the idle unload at 600 s,
the worker exit past `IDLE_WORKER_EXIT_S` (full sequence: `idle_unload`, `worker_idle_exit`,
`worker_stopped`, lock released, pid unregistered), the guard judging the larger of the two views,
and the cache declining a flattened input instead of rotating or allocating wrongly. The live
per-process figures in this document are reproducible with `tools/ops/z095_measure.py`-style queries
(`\GPU Process Memory(*)\...` pid-filtered on the instance name; argv-based subprocess, never shell
escaped) and `gpu_lease.py status`.
