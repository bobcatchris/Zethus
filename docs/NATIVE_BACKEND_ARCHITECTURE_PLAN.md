# Native Backend Architecture and One-Week Landing Plan

Status: approved execution plan  
Primary targets: AMD RDNA3 `gfx1100`, AMD RDNA4 `gfx1201`, NVIDIA
Blackwell `sm_120`, dual NVIDIA Blackwell `sm_120` tensor parallel 2  
Priority models: MiniMax H3 and LTX  
CI model: mixed Windows/Linux, local self-hosted hardware lab

## 1. Executive decision

Zethus will replace its performance-critical Python inference worker with a
C++20 process named `zethus-core`. The existing torch-free FastAPI gateway,
REST API, WebSocket framing, Studio, and output URLs remain stable. Native HIP
and CUDA implementations live in separate loadable backends behind a small
versioned C ABI. The current Python worker remains a supervised compatibility
backend until each model, quantization, operating system, and GPU architecture
cell passes correctness, memory, cancellation, and performance qualification.

The migration order is:

1. LTX 2.5 Distilled correctness.
2. MiniMax H3 int8 ConvRot correctness.
3. H3 Eros NVFP4 and Veda sparse attention.
4. LTX 2.3 and the remaining quantization combinations.
5. Other current Zethus families after the native runtime is proven.

This is a staged replacement, not a big-bang rewrite. A route can be native,
hybrid, or legacy, but it can never fall back silently. Every job receipt must
name the execution mode, component routes, kernel IDs, transformed-weight
versions, and reasons for any non-native route.

### 1.1 Non-negotiable invariants

- The gateway stays torch-, HIP-, CUDA-, and ROCm-runtime-free. See
  [`AGENTS.md`](../AGENTS.md) and
  [`backend/app/main.py`](../backend/app/main.py).
- Every model, generation, and test uses one of the memory manager's own profiles, never a
  re-tuned layout: still-image pipelines default to Profile 1, video pipelines to Profile 4
  (owner msg-010 opened the choice, msg-011 set the split). The only permitted override is
  `pinnedMemory=False`.
- Measured shared GPU memory **spill**, as defined by
  [`shared_accounting.py`](../backend/app/engine/shared_accounting.py), remains
  exactly `0.0 MB`.
- One process owns the selected GPU set at a time. TP2 owns both GPUs under one
  hardware lease.
- A cancel request reaches scratch-release/unwind in less than 250 ms.
- A benchmark result is invalid if an unreported fallback kernel, quality
  change, altered scheduler, altered cache policy, or relaxed memory rule was
  used.
- Existing public REST, WebSocket JSON, eight-byte latent preview header,
  output URL, frame-grid, and model-feature contracts remain compatible.

### 1.2 Schedule truth

The runnable Python reference implementations for H3, LTX, Wan, and memory
management are vendored directly inside this repository under `backend/engine/`
(see commit `57ff106`), and `config.REFERENCE_ENGINE_ROOT` defaults to that path.
No external drive or private upstream repository access is required to run, trace, or
inspect the model implementations. Consequently:

- Day one can credibly deliver the final native process boundary, protocol,
  mock and legacy routes, host/runtime primitives, manifest and safetensors
  readers, native vendor-library GEMM, and one real traced model block
  referenced directly from `backend/engine/models/`.
- Day-one native end-to-end H3 and LTX generation is conditional only on placing
  the checkpoint weights (`.safetensors`) in `ckpts/` and obtaining intermediate
  golden tensors.
- The one-week stretch objective is one canonical H3 or LTX workload at
  `>=1.5x` current Python/Triton warm throughput, while the second priority
  family reaches native correctness or an explicitly described hybrid route.
- Fully production-native H3 and LTX across every listed GPU, OS, quant, cache,
  and TP2 combination is expected to continue beyond one week unless the
  frozen operator inventory proves much smaller than the current bridge
  implies.

No status report may call a component native merely because a C++ process
delegates it to Python.

## 2. Success contract

### 2.1 Frozen workloads

Before optimization, define at least these canonical workload IDs:

- `ltx25-short`: LTX 2.5 Distilled, fixed prompt and conditioning, fixed seed,
  640x384, 17 frames, the exact distilled schedule, audio enabled.
- `h3-int8-short`: H3 FL2VA int8 ConvRot, fixed prompt and conditioning, fixed
  seed, the smallest representative frame grid, audio enabled.
- `h3-eros-short`: the same H3 geometry using Eros NVFP4 and Veda.
- `ltx25-production`: the currently preferred real Studio preset and output
  geometry.
- `h3-production`: the currently preferred real Studio preset and output
  geometry.

The baseline manifest fixes the model and component SHA-256 digests, prompt,
negative prompt, conditioning assets, seed, dimensions, frame count, steps,
scheduler, cache settings, attention mode, Profile 4, export settings, and
quality thresholds.

### 2.2 Performance claim

A `1.5x` claim requires:

- the geometric mean of the agreed workload suite, with per-workload results
  also published;
- two warmup runs followed by at least five measured runs;
- median throughput and latency, with coefficient of variation no greater than
  3%;
- separate cold load, text encode, denoise, VAE, audio/vocoder, export, and
  end-to-end timings;
- no unreported fallback;
- equivalent quality under thresholds fixed before optimization;
- zero shared spill and the same Profile 4 behavior;
- cancellation under 250 ms;
- no non-target canonical workload slower by more than 5%;
- a result qualified only for the exact backend, architecture, OS, driver,
  toolchain, model, and quantization cells that ran.

The first week is successful even if the stretch claim is missed when one
priority family completes native generation with parity, the architecture and
CI foundations are production-grade, and the remaining gap has profiler
evidence rather than speculation.

### 2.3 Qualification states

Use these exact states in manifests, receipts, and status reports:

- `build_verified`: host and target artifacts built and loaded.
- `operator_verified`: required operator goldens passed on target hardware.
- `graph_verified`: intermediate model graph checkpoints passed.
- `e2e_verified`: a fixed-seed output completed and passed quality gates.
- `memory_verified`: Profile 4 trace and zero-spill gates passed.
- `performance_qualified`: statistical benchmark gates passed.
- `production_enabled`: routing defaults to native for that exact capability
  cell and rollback has been tested.

Passing one state does not imply a later state.

## 3. Target process topology

```mermaid
flowchart LR
    Studio[ReactStudio] --> Gateway[FastAPIGateway]
    Gateway -->|"Protobuf control over pipe or UDS"| Core[zethus_core]
    Core --> Registry[ManifestAndKernelRegistry]
    Core --> Legacy[PythonCompatibilityWorker]
    Core --> Hip[HIPBackendPlugin]
    Core --> Cuda[CUDABackendPlugin]
    Hip --> AMD1[gfx1100]
    Hip --> AMD2[gfx1201]
    Cuda --> NV1[sm_120SingleGPU]
    Cuda --> NV2[sm_120TP2]
    Core -->|"existing event semantics"| Gateway
    Gateway --> Live[RESTAndWebSocketClients]
```

### 3.1 Gateway boundary

[`backend/app/main.py`](../backend/app/main.py) continues to own HTTP
validation, model discovery presentation, concurrency admission, output
serving, and process supervision. It replaces multiprocessing queue transport
with an RPC client but does not import native GPU libraries.

[`backend/app/ws/telemetry.py`](../backend/app/ws/telemetry.py) continues to
fan out current event names. The internal source changes from an event queue to
the native event stream. Existing frontend code should require no coordinated
protocol migration for the first native release.

`GET /api/v1/system/health` must name the engine that would take the next job
(`engine_kind`: `python_worker` or `native_core`) and, when a job is routed, the
route and its reason. The Studio's engine pill is currently inferred from
`worker_pid` because no such field is published (Z-055); the first native
release declares it, and every job receipt carries the same value.

### 3.2 Core process

`zethus-core` owns:

- protocol negotiation and capability reporting;
- job lifecycle, hardware leases, cancellation, and crash recovery;
- model and kernel manifest validation;
- graph and scheduler orchestration;
- Profile 4 memory policy and residency decisions;
- backend selection and explicit compatibility routing;
- telemetry, receipts, and output lifecycle;
- transformed-weight and graph-cache invalidation.

It does not contain architecture-specific kernel source.

### 3.3 Backend plugins

Build one plugin per vendor:

- `zethus_backend_hip.dll` / `libzethus_backend_hip.so`
- `zethus_backend_cuda.dll` / `libzethus_backend_cuda.so`

The core loads exactly one vendor backend in a process. The C ABI exposes a
versioned function table and opaque handles. Never cross the ABI with STL
containers, exceptions, RTTI-owned types, C++ allocators, or compiler-specific
strings. Every call returns a stable status code and writes a bounded error
record owned by the caller.

Backend plugins own:

- device discovery and capability queries;
- streams, events, allocations, transfers, graph capture, and native metrics;
- GEMM, convolution, attention, normalization, activation, quantization, and
  collective primitives;
- architecture-specific AOT artifacts and dispatch candidates.

HIP and CUDA implement the same operation semantics through separate code.
Avoid a pseudo-portable macro layer that hides different wave/warp, matrix
instruction, graph, memory, or profiler behavior.

### 3.4 Compatibility process

The existing [`worker.py`](../backend/app/engine/worker.py) and
[`engine_bridge.py`](../backend/app/engine/engine_bridge.py) remain the
behavioral oracle and compatibility backend. `zethus-core` supervises it as a
child process when a job or component is not yet native.

Compatibility is explicit:

- capability negotiation decides the route before allocation;
- the health and model endpoints expose the route and reason;
- benchmark mode refuses compatibility and fallback routes;
- a compatibility crash cannot corrupt core state;
- native promotion is reversible by manifest/routing policy without a code
  rollback.

## 4. Protocol and ABI

### 4.1 Transport

Use length-prefixed Protobuf messages over:

- Windows named pipes;
- Unix-domain sockets on Linux.

Use separate control and event channels. A cancel message must never wait
behind previews, telemetry, or a large response. Transfer preview images and
future large payloads through named shared-memory regions; Protobuf carries a
descriptor containing region ID, offset, length, media type, generation, and
checksum.

Reject messages before allocation when:

- the frame exceeds the configured maximum;
- arithmetic on offset and length overflows;
- a shared-memory range is outside its mapped object;
- protocol major versions differ;
- required capabilities are absent;
- a sequence number is replayed or out of window.

Every send is bounded. A write that cannot complete within the channel timeout is a protocol error, not an
indefinite block: a wedged or unread pipe must fail the job and be reported, because a read-side deadline
does not cover a blocked send. The conformance client must prove this with a stalled peer (Z-068).

### 4.2 Envelope

Every envelope includes:

- protocol major and minor;
- message kind and schema revision;
- request/event ID and job ID;
- monotonically increasing sequence number;
- sender monotonic timestamp;
- capability epoch;
- payload length and checksum;
- optional trace and parent span IDs.

Minor versions add optional fields. A major mismatch fails the handshake.
Generated protocol compatibility tests retain the previous supported minor
version.

### 4.3 Preserved commands and events

Preserve command semantics from the current worker:

- `generate`
- `cancel`
- `settings`
- `upscale`
- `enhance_prompt`
- `benchmark`
- `shutdown`
- `ping`

Preserve event semantics consumed by the gateway and Studio:

- `worker_ready`
- `job_started`
- `step_progress`
- `vram`
- `vram_violation`
- `latent_frame`
- `job_completed`
- `job_failed`
- `job_cancelled`
- `cancel_ack`
- `job_released`

The current binary latent frame remains an eight-byte little-endian header
followed by WebP until a separately versioned public protocol change.

### 4.4 Cancellation

Cancellation uses a lock-free atomic stop token visible to graph execution,
copy loops, staged offload, collectives, and long custom kernels. Kernels that
cannot observe a stop token declare a worst-case launch duration in the kernel
registry. Dispatch rejects a plan whose cancellation granularity cannot meet
250 ms.

Cancellation measurement starts when the gateway accepts the request and ends
when scratch allocations are released and `job_released` is emitted. Record
gateway, transport, queue, device-drain, and release sub-latencies.

**Owner amendment, 2026-11-02 18:02 (long clips).** The owner relaxed this rule
for long clips ("you can relax the rule for long clips"). The 250 ms bound
stays for a job of 241 frames or fewer and, for every job, for the unwind after
a cancel is observed (the stop token seen to `job_released`). For a job of more
than 241 frames the longest stretch between two cancel polls, in any phase,
may be as long as 5 s, and the cancel's total is that stretch plus the 250 ms
unwind. The poll gauge (`ZETHUS_POLL_GAUGE`, Z-267) is the standing record: it
names the longest stretch per phase and the two places that bound it, and a
long-clip receipt that reads a stretch over 5 s is a finding, not a pass. The
bound is a policy chosen on the 481-frame gauge (longest stretch 1.5 s) with
margin for 721 frames; it is re-set by the owner, not by a lane.

## 5. Repository structure

```text
native/
  CMakeLists.txt
  CMakePresets.json
  cmake/
  proto/
  include/zethus/abi/
  core/
  runtime/
  formats/
  registry/
  generated/
  models/h3/
  models/ltx/
  backends/hip/
  backends/cuda/
models/manifests/
tests/host/
tests/kernels/
tests/graphs/
tests/e2e/
tests/golden/
tools/ci/
tools/profile/
tools/baselines/
```

Ownership rules:

- `native/core/` cannot include HIP or CUDA headers.
- `native/models/` cannot include device kernel headers.
- `native/generated/` is changed only by generators.
- Backend agents submit independent registry fragments; the generator combines
  them. Agents do not contend on one global generated file.
- Model manifests are the single source for the gateway catalogue and native
  registration. Do not add a second C++ family switch equivalent to
  `FAMILY_SPECS`.
- Golden metadata and small numerical vectors are versioned. Checkpoints,
  videos, complete latent dumps, profiler databases, and transformed weights
  remain content-addressed local CI artifacts.

Current landing (Phase 1, `3d643d6`): `CMakeLists.txt`, `CMakePresets.json`, `cmake/`, `abi/`, `core/`,
`runtime/`, `formats/`, `models/` (LTX 2.5 key rules), `manifests/` (at `native/manifests/`), `tests/` and
`tools/`. `proto/`, `registry/` and `generated/` arrive with code generation and dispatch. The Protobuf
contract currently lives at `backend/app/engine/ipc/proto/zethus_ipc.proto` because the gateway-side client
owns it; it moves under `native/proto/` when code generation moves to the core.

QA verification of that landing: a clean `native/tools/build.ps1 -Fresh -Test` builds all targets and
passes ctest 5/5, `inspect` reads a real 16.4 MB safetensors, and `manifest verify` matches all nine
LTX 2.5 components on disk (`outputs/receipts/20261027-212600_z069_native_verified_z068_send_timeout.json`).

## 6. Build and dependency policy

- C++20, CMake 3.28 or newer, and Ninja.
- Checked-in configure/build/test/package presets for Linux host, Windows host,
  HIP `gfx1100`, HIP `gfx1201`, CUDA `sm_120`, and CPU sanitizers.
- Pin host dependencies in a manifest and lockfile. Discover ROCm and CUDA
  toolchains externally and record their exact versions in artifacts.
- Use Protobuf for RPC, a small pinned JSON library for human-authored
  manifests, `fmt`/`spdlog` for diagnostics, and one host test framework.
- Do not make LibTorch a core dependency. It would preserve the largest current
  coupling and would not solve quantization, memory policy, or dual-vendor
  packaging.
- Compile AOT artifacts for each qualified architecture. PTX is a compatibility
  fallback, not a performance-qualified NVIDIA artifact.
- Treat current custom HIP sources as `gfx1100` seeds. Do not compile them for
  `gfx1201` by changing an architecture flag and assume correctness.
- Enable warnings as errors in owned native code, address/undefined behavior
  sanitizers for CPU tests, static analysis, reproducible build metadata, and
  deterministic generated output.
- Windows build/cache/temp output must remain under `S:\Zethus\Temp\`; never
  write repository scratch to `C:`.

## 7. Data, quantization, and cache type systems

### 7.1 TensorSpec

`TensorSpec` contains:

- logical dimensions with semantic axis labels;
- physical strides and layout ID;
- storage, compute, and accumulation scalar types;
- byte order and minimum alignment;
- device and memory tier;
- mutability and aliasing rules;
- quantization reference, if any.

All shape and byte-size arithmetic is checked. A `TensorView` is non-owning and
cannot outlive its allocation generation.

### 7.2 QuantSpec

Quantization is an encoding contract, not a scalar dtype. `QuantSpec` includes:

- encoding ID and schema version;
- bits, signedness, block/group dimensions;
- weight packing and nibble/bit order;
- scale and zero-point scalar types, shapes, and layouts;
- activation quantization and calibration contract;
- transpose and backend transformation rules;
- expected compute and accumulation types;
- reference decoder and tolerance vector IDs.

Initial encodings:

- unquantized BF16/FP16;
- `int8_convrot`;
- scaled FP8 and mixed FP8;
- NVFP4, including scale layout and E2M1 arithmetic;
- W4A8;
- GGUF `q4_0` and only the additional Q4 variants required by frozen models.

Unsupported combinations fail manifest validation. They must not silently
dequantize an entire model to FP32.

### 7.3 ModelManifest

Each model manifest declares:

- model architecture, family, semantic version, and digest;
- component DAG and component checkpoint hashes;
- required tensor names, shapes, dtypes, and quant specs;
- scheduler, sigma/timestep constants, frame and size grids;
- conditioning, audio, VAE, vocoder, and connector features;
- allowed attention and cache modes;
- minimum backend capabilities;
- single-GPU and TP sharding plans;
- golden workload and intermediate tensor IDs;
- production-qualified capability cells.

Generate gateway catalogue data, native registration, and manifest schema tests
from this source.

### 7.4 Typed caches

Use separate cache types for:

- transformed weights;
- prompt embeddings;
- cross-attention KV;
- CFG results;
- TeaCache residual/velocity state;
- Veda predictor and selected tile state;
- captured device graphs;
- VAE tile workspaces.

Every cache declares its quality semantics, model/component digest, shapes,
scheduler and conditioning dependencies, backend and architecture, kernel
build, memory tier, byte budget, cross-job eligibility, and invalidation rule.
Do not use a generic string-key tensor cache.

Transformed-weight keys additionally include the source tensor digest,
QuantSpec version, transformed layout, toolchain/driver compatibility, and TP
rank. Write entries atomically with checksums. Never dequantize and requantize
to create TP shards; shard the canonical packed representation and its scale
metadata.

### 7.5 Safetensors and checkpoint I/O

Implement a bounded, read-only safetensors reader:

- reject oversized, duplicate, overlapping, out-of-range, or overflowed
  entries;
- validate each tensor against its manifest before device allocation;
- use memory maps and explicit lifetime ownership;
- hash immutable source files once and cache verified metadata;
- expose streaming ranges for Profile 4 staging;
- do not reproduce process-wide Python monkey-patching.

The external reference source revision and license must be frozen before its
logic is ported. Capture tensor names, shapes, dtypes, scheduler values,
operator traces, and intermediate tensors from the Python oracle. Checkpoint
filenames alone are not a specification.

## 8. Runtime and model execution

The graph executor consumes validated operation descriptors:

- GEMM and quantized linear;
- 2D/3D convolution;
- dense attention;
- H3 Veda predictor and sparse attention;
- RMSNorm, LayerNorm, and RoPE;
- activation, gating, residual, and elementwise operations;
- scheduler and sampler operations;
- quantize/dequantize/transform;
- VAE, audio VAE, vocoder, and latent upscalers;
- collectives and rank-local operations.

Start with vendor libraries and simple correctness kernels. Replace only
hotspots supported by a trace and a golden test.

### 8.1 LTX closure

LTX 2.5 Distilled is the first end-to-end target because its fixed schedule
bounds the oracle. Required closure includes:

- Gemma text path and split video/audio connectors;
- int8 ConvRot transformer linears with BF16 connector outputs;
- dense attention;
- RMSNorm/RoPE, SwiGLU, gates, and residuals;
- exact stage-one and stage-two distilled schedules;
- spatial and temporal latent upscalers;
- video and audio VAE, vocoder, projection, and mux handoff;
- Profile 4 component sequencing and previews.

LTX 2.3 follows by adding its connector, checkpoint, and schedule differences.
Sulphur remains compatibility-routed until scaled/mixed FP8 is qualified.

### 8.2 H3 closure

H3 int8 ConvRot precedes Eros NVFP4. Required closure includes:

- Qwen3-VL text path;
- transformer, video/audio VAE, and latent 3D upscaler;
- scheduler and joint audio/video output semantics;
- dense attention correctness route;
- Veda predictor, tile selection, sparse gather, and sparse kernel;
- int8 ConvRot, then NVFP4 transformed layouts;
- exact `17n+5` frame behavior, progress callbacks, and audio sample rate.

Veda speedups are accepted only after predictor and selected-tile parity is
verified independently of final attention output.

## 9. Profile memory plan (image = 1, video = 4)

The split defaults of owner msg-011 are the policy the native planner must reproduce: still-image
pipelines run Profile 1 with weights resident, video pipelines run Profile 4 with block streaming, and a
user override chosen in the Studio wins at the next job start. Trace the profile that the checkpoint kind
selects; the zero-spill acceptance below applies to every profile, not only Profile 4.

Trace the current implementation before writing policy. For every component and
transformer block, record:

- allocation and release order;
- host, pinned/locked, and device bytes;
- staging buffer class and lifetime;
- copy stream, compute stream, and overlap;
- warmup/sizing pass and `hold_blocks` decision;
- peak dedicated memory and free margin;
- raw shared, pinned/locked subtraction, runtime floor, and resulting spill;
- model switch and cancellation unwind.

The native planner reproduces this trace before attempting improvements. It may
improve allocator implementation, overlap, or bookkeeping only when externally
visible Profile 4 layout, weight budgets, and streaming behavior remain the
same.

### 9.1 Windows accounting

Receipts retain:

- process raw shared GPU memory;
- adapter/system raw shared memory where available;
- framework/native pinned allocator bytes;
- memory-manager locked RAM;
- runtime floor and any diagnostic override;
- computed spill used by the guard.

`ZETHUS_SHARED_ALLOWANCE_MB` remains diagnostic-only and invalidates a
production performance result.

### 9.2 Linux accounting

Linux receipts record:

- device allocations and free memory;
- host-pinned/locked allocations;
- unified/migratable allocations, page faults, and migrations where supported;
- PCIe transfer bytes during steady denoise;
- an explicit spill verdict.

The public acceptance field remains `0.0 MB`; “counter unavailable” is not
equivalent to zero and cannot qualify a route.

## 10. Tensor parallel 2 on dual RTX 5060 Ti 16 GB

TP2 is first a capacity feature and only then a performance feature. Consumer
cards connected by PCIe may spend more time communicating than they save in
GEMM.

### 10.1 Topology gate

Before model work, record:

- visible devices, UUIDs, NUMA placement, and driver mode;
- PCIe generation, width, switch/root-complex path;
- CUDA peer-access support in each direction;
- NCCL transport and whether transfers are P2P or host-staged;
- sustained unidirectional and bidirectional bandwidth;
- all-reduce/reduce-scatter/all-gather latency by representative payload size;
- clocks, power limit, thermals, and host memory bandwidth.

A host-staged route may pass correctness but fails the TP performance tier
unless an explicit workload result proves otherwise.

### 10.2 Sharding

- Partition Q/K/V and MLP up/gate outputs column-wise.
- Partition attention heads so attention itself remains rank-local.
- Partition attention output and MLP down projections row-wise, reducing one
  output per block.
- Use sequence-parallel normalization when it reduces activation duplication
  and collective volume.
- Store packed quantized shards and corresponding scales directly; never
  dequantize/requantize while sharding.
- Overlap collectives with independent work on dedicated streams.
- Keep text, VAE, audio, and vocoder on one rank or stage them serially based
  on measured memory; do not duplicate large components by default.
- Include rank, world size, partition axis, and shard digest in all transformed
  cache keys.

For each block shape, compare communication cost with compute saved. A shape
can be single-GPU even inside a TP plan when that is both feasible and faster.

## 11. Kernel registry and dispatch

`native/registry/kernels.toml` is declarative input to a generator that emits:

- C++ registration tables;
- capability JSON for health/model endpoints;
- packaging artifact lists;
- mandatory golden vector IDs;
- dispatch audit metadata.

Each implementation declares:

- operation and implementation ID;
- backend, architecture, OS restrictions, and minimum runtime;
- input/output/compute/accumulation types;
- quantization and layout constraints;
- shape, stride, alignment, and divisibility predicates;
- workspace and residency requirements;
- deterministic or tolerated numerical contract;
- cancellation granularity;
- compiler version and artifact hash;
- ordered correctness fallback.

Dispatch validates every predicate and records the selected implementation.
Benchmark mode forbids fallback. Capability errors include the failed
predicate, available implementations, and suggested supported route.

### 11.1 AMD

- Use rocBLAS/hipBLASLt as the first GEMM baseline.
- Seed `gfx1100` attention work from
  [`flash_rdna3.hip`](../backend/app/kernels/src/flash_rdna3.hip) and
  [`veda_sparse_rdna3.hip`](../backend/app/kernels/src/veda_sparse_rdna3.hip).
- Keep `gfx1100` and `gfx1201` implementations and qualification records
  separate. RDNA4 may need different wave/tile, matrix-fragment, LDS, and
  scheduling choices.
- Use ROCprofiler-SDK/`rocprofv3` for application tracing and available Radeon
  counters. Do not assume every Instinct-focused roofline feature supports
  Radeon.
- Preserve measured WDDM pacing on Windows; do not impose it on Linux or RDNA4
  without evidence.

### 11.2 NVIDIA

- Treat RTX 5070 Ti and RTX 5060 Ti as runtime-queried `sm_120`.
- Start with cuBLASLt and CUTLASS 3.8-or-newer paths qualified by the pinned
  CUDA toolchain.
- Use Blackwell FP4/int8/BF16 paths that exist on consumer `sm_120`; do not
  assume data-center Blackwell `tcgen05` instructions.
- Use Nsight Systems for the end-to-end timeline and Nsight Compute roofline,
  memory, occupancy, and instruction analysis for ranked kernels.
- Build native `sm_120` AOT artifacts. PTX fallback is visible and cannot earn
  performance qualification.

## 12. Local hardware CI architecture

The no-GPU machine is the coordinator. It validates a commit, creates a signed
JSON job manifest, and dispatches it over SSH to self-hosted runners. A runner:

1. checks out the exact commit in an isolated worktree;
2. verifies the job signature and clean state;
3. builds into repository-local scratch;
4. acquires the hardware lease;
5. records idle/thermal/topology preconditions;
6. runs one sequential GPU job;
7. uploads append-only receipts, logs, profiles, and content hashes;
8. releases the lease even after timeout or crash.

No cloud GPU is required. Credentials and checkpoint paths remain runner-local.

### 12.1 Capability labels

Use capability labels instead of hostnames:

- `windows+gfx1100`
- `linux+gfx1100`
- `windows+gfx1201`
- `linux+gfx1201`
- `windows+sm120+single`
- `linux+sm120+single`
- `linux+sm120+tp2`

Not every label must exist initially. The scheduler reports missing coverage
rather than treating it as a pass.

Every receipt includes commit, dirty-state rejection, OS build, GPU UUID/SKU
and architecture, driver, runtime, compiler, libraries, firmware where
available, clocks/power, thermal start/end, PCIe topology, model/component
digests, kernel build and IDs, execution mode, cache state, memory profile, and
diagnostic overrides.

### 12.2 CI tiers

Tier 0, every change on any machine:

- format and static analysis;
- host unit, property, fuzz, and protocol compatibility tests;
- manifest schemas and generated-file freshness;
- safetensors malformed-input corpus;
- frontend build and current CPU probes;
- torch-free gateway and Profile 4 policy scans.

Tier 1, affected GPU backend:

- AOT build and plugin load;
- kernel golden vectors, odd tails, guard regions, alignment variants;
- deterministic RNG and allocation/cancellation tests;
- race/sanitizer checks where the toolchain supports them;
- microbenchmark thresholds and fallback audit.

Tier 2, affected model:

- operator closure check;
- graph intermediate differential tests;
- one-step and short-clip jobs;
- quant/cache matrix;
- Profile 4 and zero-spill trace;
- cancellation and injected allocation/backend/child-process failures.

Tier 3, nightly:

- canonical H3 and LTX jobs on every eligible runner;
- cold and warm paths;
- TP2 topology and generation;
- quality metrics, memory timeline, performance statistics, fallback audit;
- native/legacy differential receipts.

Tier 4, release:

- full supported preset and capability matrix;
- repeated statistical performance suite;
- model switching and cache invalidation;
- eight-hour soak;
- package install, upgrade, uninstall, crash recovery, and rollback.

### 12.3 Baselines and artifacts

Track reviewed threshold files under `tools/baselines/`. Keep large videos,
latent dumps, checkpoints, transformed weights, and profiler databases in a
content-addressed artifact store outside Git. A receipt references every
artifact by digest.

A baseline update requires:

- reason and affected capability cells;
- old and new values;
- before/after receipts;
- quality and memory results;
- reviewer approval.

Do not auto-bless a slower result.

## 13. Test and numerical policy

### 13.1 Host tests

- checked shape/stride/byte arithmetic;
- malformed protocol frames and shared-memory descriptors;
- manifest validation and migration;
- malformed/hostile safetensors headers;
- quant pack/unpack property tests;
- cache key completeness and invalidation;
- scheduler constants and frame grids;
- plugin ABI negotiation and older minor protocol compatibility.

### 13.2 Kernel goldens

Every kernel has small deterministic vectors plus representative production
shapes. Compare:

- exact packed bytes and scale interpretation for format conversion;
- absolute/relative error and cosine similarity for GEMM/elementwise;
- stable softmax, masks, and row sums for attention;
- tile IDs and counts before H3 Veda output comparison;
- boundary and seam behavior for VAE tiles;
- every tail, group size, alignment, and non-contiguous layout allowed by its
  registry predicates.

Tolerance is operation-, dtype-, and model-aware and fixed before performance
work. An optimization cannot widen its own tolerance.

### 13.3 Graph and output quality

Capture intermediate oracle tensors at:

- text connector output;
- first, middle, and last transformer blocks;
- each scheduler stage boundary;
- latent upscaler output;
- VAE input and decoded output;
- audio latent, vocoder output, and mux timing.

Use exact checks only where the numerical contract promises exactness.
Otherwise combine tensor error/cosine thresholds with image/video/audio
metrics and a small reviewed visual corpus. Final-output metrics never replace
intermediate checks because diffusion divergence can hide the first incorrect
operator.

## 14. Performance optimization playbook

### 14.1 Measure and rank

Instrument phase and operation spans for:

- model load and transformed-weight cache;
- text encode and connectors;
- each denoise step and transformer block;
- quantized GEMM;
- dense and sparse attention;
- elementwise/norm/RoPE;
- host/device copies and residency transitions;
- TP collectives;
- VAE/upscalers and audio/vocoder;
- preview and export.

Capture one normal end-to-end timeline first. Build a shape histogram and rank
operations by inclusive time, total calls, FLOPs, bytes, arithmetic intensity,
launch gaps, synchronization, transfers, and collectives. Optimize the
cumulative top 80%, not an attractive isolated microbenchmark.

### 14.2 Classify

Compute-bound indicators:

- high arithmetic intensity;
- matrix pipelines near their measured roof;
- memory bandwidth below saturation.

Actions:

- compare vendor-library algorithms before custom code;
- improve wave/warp tile mapping and instruction mix;
- choose split-K only where reduction cost wins;
- batch/group recurring GEMMs;
- fuse bias/activation epilogues;
- reduce conversion and accumulation overhead without changing tolerance.

Bandwidth-bound indicators:

- low arithmetic intensity;
- HBM, L2, L1, or memory-pipe ceiling reached;
- repeated reads/writes of materialized intermediates.

Actions:

- eliminate global-memory dequantized weights and transposes;
- pretransform once into a validated cache when fusion is not best;
- fuse norm/RoPE/gate/residual memory sweeps;
- vectorize and coalesce access;
- compact scale/metadata and improve tile reuse;
- fix strides and alignment before tuning launch geometry.

Latency/occupancy-bound indicators:

- many short kernels and host gaps;
- low achieved occupancy;
- excessive barriers, register pressure, or LDS/shared-memory pressure.

Actions:

- fuse only operations with compatible lifetimes and numerical contracts;
- batch dispatches and specialize common shapes;
- shorten register live ranges;
- capture stable graphs;
- remove host synchronization and unnecessary event waits.

Transfer/communication-bound indicators:

- PCIe or collective spans dominate the critical path;
- compute streams wait for copies/reductions.

Actions:

- overlap copies/collectives with independent compute;
- enlarge useful staging chunks without violating cancel latency;
- shard packed weights directly;
- remove duplicated components;
- verify actual P2P instead of trusting topology labels.

### 14.3 Quantized GEMM

- Never dequantize a complete weight matrix into global memory per invocation.
- Fuse unpack and scale into consumer tiles, or pretransform once when the
  amortized cache path wins.
- Keep K-major or backend-consumer layouts contiguous.
- Align scale groups with MMA K groups and vector loads.
- Fuse bias and activation epilogues where supported.
- Preserve BF16 output at LTX connector boundaries.
- Test odd K/N tails, all production group sizes, partial tiles, and every
  allowed scale layout.
- Report useful-model throughput as well as the inner MMA rate.

### 14.4 Attention

- Bucket exact H3/LTX token, head, head-dimension, mask, and batch shapes.
- Use online softmax with stable FP32 max/sum reductions.
- Avoid materializing score matrices.
- Partition heads rank-locally for TP.
- Measure dense attention QK, softmax, PV, and layout overhead separately.
- For Veda, profile predictor, tile selection, sparse index construction,
  gather, and sparse attention independently. A fast sparse kernel is
  irrelevant if predictor/gather dominates.
- Reject Veda changes that alter predictor or tile-selection contracts outside
  their fixed tolerance.

### 14.5 Elementwise and graph launch

- Start with RMSNorm/RoPE, SwiGLU, and gated residual because each can otherwise
  make multiple full activation sweeps.
- Fuse based on measured bytes and compatible lifetimes, not source-code
  proximity.
- Keep a simple correctness implementation for every fused kernel.
- Capture HIP/CUDA graphs only after addresses, shapes, cache state, and cancel
  behavior are stable. Graph capture must not make cancellation exceed budget.

### 14.6 VAE, upscalers, and audio

Once DiT speeds up, 3D convolution and decode can dominate:

- profile temporal and spatial tiling separately;
- quantify halo duplication and blending;
- avoid repeated layout transforms;
- reuse bounded tile workspaces;
- overlap decode/output only when Profile 4 permits;
- test seams at every tile edge and temporal boundary;
- retain exact frame/audio duration and mux synchronization tests.

### 14.7 Profile 4 and WDDM

- Correlate every residency transition with step time and spill accounting.
- Distinguish intentional staged host memory from paging spill.
- Avoid giant Windows launches that starve the desktop.
- Retain 7–20 ms command pacing only for workload/platform cells where it
  improves throughput and cancellation.
- Do not use extra VRAM, a different profile, or a diagnostic allowance to
  manufacture a speedup.

### 14.8 TP2

For every sharded block:

1. measure rank-local GEMM time;
2. measure exposed collective time;
3. measure overlapped collective time;
4. compare against the single-GPU feasible route;
5. inspect rank imbalance and link utilization.

Fuse reductions only when mathematically and numerically legal. Abandon TP for
a shape when communication exceeds compute saved; capacity and speed are
reported separately.

## 15. Phased execution schedule

### Phase 0: hours 0–4 — freeze oracle and baselines

Parallel work:

- Oracle agent freezes the external engine revision/license and captures H3/LTX
  model manifests, operation traces, scheduler constants, and golden tensors.
- Benchmark agent extends
  [`run_generation_test.py`](../tools/ops/run_generation_test.py) receipt
  concepts and captures current Python/Triton phase, memory, quality, and
  cancellation baselines on every runner.
- Core agent scaffolds native build, protocol, ABI, and mock process on the
  no-GPU machine.

Exit gate:

- immutable reference source digest;
- one H3 and one LTX golden workload;
- explicit missing-baseline map;
- clean native host build on Windows and Linux;
- no claim of parity where the oracle is absent.

### Phase 1: day 1 — vertical slice

Deliver:

- `zethus-core`, pipe/UDS transport, handshake, capabilities, mock route;
- cancellation, telemetry adapter, crash recovery, and legacy delegation;
- strict manifest and safetensors metadata readers;
- device enumeration, tensor allocation/copy, deterministic RNG;
- BF16 vendor GEMM plus one normalization/activation path;
- one real traced H3 or LTX block on one AMD and one NVIDIA runner.

Exit gate:

- current frontend/gateway contract probes pass;
- native routing can be enabled and rolled back;
- cancellation reaches native execution;
- one real block passes oracle tolerance on AMD and NVIDIA;
- end-to-end jobs are honestly marked legacy/hybrid if still delegated.

### Phase 2: days 2–3 — LTX correctness

Deliver the LTX 2.5 closure in Section 8.1, beginning with portable/vendor
correctness implementations and the exact fixed schedule.

Exit gate:

- fixed-seed intermediate checkpoints pass;
- a short clip completes natively or with every hybrid component enumerated;
- Profile 4 trace, zero spill, and cancellation pass;
- unsupported quant/cache combinations are rejected before loading.

### Phase 3: days 3–5 — H3 and quant closure

Deliver H3 int8 first, Eros NVFP4 second, dense attention before Veda sparse.
Implement only the quant formats required by frozen manifests, using the common
QuantSpec contract.

Exit gate:

- H3 block and step goldens pass;
- video/audio component interfaces and timing pass;
- Veda predictor/tile parity passes where Veda is enabled;
- every receipt contains complete kernel provenance.

### Phase 4: days 4–6 — optimization

Run AMD, NVIDIA, memory, and validation streams in parallel. Integrate
only changes that improve a frozen workload outside noise and retain all
quality and safety gates.

Exit gate:

- one canonical workload has a material measured gain on each available
  architecture;
- no target runner records shared spill;
- non-target workloads remain within the regression budget.

(TP2 was in this gate until 2026-10-31; the owner moved it to the end of
Phase 5 — see below and `BOARD.md` Z-192 / `MAILBOX.md` msg-027. This lab
has one GPU under a one-holder lease, so a sharded workload cannot be a
gate on the single-GPU optimization track.)

**Phase 4 closed 2026-10-31** (owner ratification; `MAILBOX.md`
msg-064/msg-066): all three gate criteria met on receipts in the
gfx1100/HIP cell — canonical-workload gains of 3.66x (LTX 2.5
uncensored denoise), −50% (H3 FL2VA step), the staging ring, and the
resident bank at −10% a job byte-identical; judged shared spill 0.0 on
every device receipt; regression budget held by byte-identity proofs.
Phase 5 opened the same day (msg-066): soak first, exact cells only.

### Phase 5: day 7 — qualification and release decision

Run the mixed-OS matrix, statistical benchmark suite, quality comparisons,
fault injection, cancellation, model switching, cold/warm paths, package
tests, and eight-hour soak.

Promote only exact capability cells that pass. Publish profiler-supported
misses and the next bottleneck. Never broaden a result from one GPU/OS/quant
cell to another without running it.

Final item — TP2 (moved here from Phase 4, owner 2026-10-31): once the
release decision above is published and a second compatible GPU is
available in the lab, TP2 completes a sharded block and a bounded full
workload (Section 14.8: rank-local GEMM, exposed vs overlapped collective
time, single-GPU comparison, capacity and speed reported separately).
Phase 5 closes without TP2 if no second GPU has arrived; the TP2 item
then carries to the lab-expansion track as an open, honestly-labelled
debt rather than blocking the 1.0 release decision.

## 16. Parallel agent work packets

Each packet has exclusive primary ownership. Cross-packet changes happen
through reviewed interfaces or small integration commits.

### Packet A: protocol and core

Owns `native/proto/`, `native/core/`, and gateway transport adapter.

Produces:

- protocol/compatibility tests;
- process supervision and legacy route;
- cancellation and telemetry;
- shared-memory payload validation;
- mock backend.

Depends on no GPU work. Must not edit backend plugins or model graph code.

### Packet B: build and packaging

Owns CMake, presets, dependency locks, generated build metadata, and package
assembly.

Produces reproducible host/HIP/CUDA builds and artifact manifests. Must not
implement kernels.

### Packet C: formats and manifests

Owns `native/formats/`, manifest schemas, QuantSpec/TensorSpec serialization,
and model catalogue generation.

Produces hardened safetensors parsing, cache keys, and H3/LTX manifests. Uses
oracle data from Packet D.

### Packet D: oracle and validation

Owns golden extraction tools, differential tests, quality policy, canonical
workloads, and receipts.

Produces immutable reference digests and intermediate tensors. Does not
optimize kernels.

### Packet E: memory runtime

Owns Profile 4 tracing/reproduction, allocators, residency, staging,
copy/compute overlap, spill telemetry, and cancellation unwind.

Must pass trace parity before optimization. Does not alter model schedules.

### Packet F: HIP backend

Owns `native/backends/hip/` and HIP registry fragments.

Produces vendor-library baselines, `gfx1100` qualification, and independent
`gfx1201` implementations/qualification. Does not edit CUDA source or global
generated registries.

### Packet G: CUDA backend

Owns `native/backends/cuda/` single-GPU primitives and CUDA registry fragments.

Produces cuBLASLt/CUTLASS baselines and `sm_120` qualification. TP collective
code remains Packet H.

### Packet H: TP2

Owns topology probes, NCCL transport, sharding plans/tools, collectives, and
dual-5060 tests.

Produces capacity and performance reports separately. Coordinates model
partition descriptors with Packets I/J.

### Packet I: LTX model

Owns `native/models/ltx/` and LTX model manifests in coordination with Packet C.

Produces LTX 2.5 closure, then LTX 2.3. Does not add device-specific kernels.

### Packet J: H3 model

Owns `native/models/h3/` and H3 model manifests in coordination with Packet C.

Produces H3 int8, Eros NVFP4, and Veda orchestration. Device kernels remain
Packet F/G.

### Packet K: lab CI

Owns `tools/ci/`, `tools/profile/`, and `tools/baselines/`.

Produces coordinator/runner, leases, signed jobs, artifact indexing, tier
selection, and regression summaries. It cannot bless baseline changes.

### Integration rhythm

- Hour 0: freeze interfaces and assign one owner per packet.
- Every two hours: merge interface-compatible slices; run Tier 0.
- At each hardware checkpoint: run Tier 1 before model branches consume a new
  kernel.
- Twice daily: merge model branches only after Tier 2 differential receipts.
- Day 7: freeze code before qualification; only qualification-blocking fixes
  enter after freeze.

## 17. Risk register and rollback

### External model source is absent or legally unclear

Impact: native model semantics cannot be established.

Mitigation: freeze source revision and license at Phase 0; keep compatibility
route; do not infer behavior from weights. This blocks graph parity, not core
scaffolding.

### One-week 1.5x target is physically unavailable

Impact: schedule pressure encourages benchmark gaming.

Mitigation: freeze workloads and quality first, profile the whole application,
publish phase ceilings, and accept evidence-based misses. Never relax Profile 4
or spill rules.

### RDNA3 kernels fail or regress on RDNA4

Impact: incorrect results or architecture traps.

Mitigation: separate registry entries and AOT artifacts, vendor-library
correctness baseline, independent `gfx1201` goldens, no architecture override
masquerading as support.

### Consumer Blackwell differs from data-center Blackwell examples

Impact: unsupported instructions or poor FP4 paths.

Mitigation: target runtime-reported `sm_120`, use supported cuBLASLt/CUTLASS
paths, inspect generated SASS, and keep a correctness route.

### Dual 5060 PCIe communication erases TP gains

Impact: TP2 fits but is slower.

Mitigation: topology and collective gate before model port, rank-local heads,
packed sharding, communication overlap, per-shape single-GPU decisions, and
separate capacity/performance claims.

### Numerical drift compounds through diffusion

Impact: plausible final output hides an incorrect operator.

Mitigation: intermediate block/stage goldens, fixed operation tolerances,
quality corpus, and no self-approved tolerance widening.

### Native Profile 4 semantics drift

Impact: OOM, spill, desktop stalls, or misleading speed.

Mitigation: current trace as acceptance oracle, dedicated memory owner, memory
timeline in every Tier 2+ receipt, rollback on any unexplained residency
change.

### Protocol or plugin ABI churn blocks parallel work

Impact: agents repeatedly rebase and duplicate code.

Mitigation: versioned C ABI/Protobuf, conformance mock, additive minor changes,
exclusive ownership, generated registries from fragments.

### Cache invalidation yields stale or wrong tensors

Impact: nondeterministic quality failures.

Mitigation: typed caches with complete digest keys, atomic writes, checksums,
generation ownership, corruption tests, and cache-off differential runs.

### Profiler perturbation produces false conclusions

Impact: replay/serialization changes timing.

Mitigation: use traces for ranking, counters for explanation, normal unprofiled
runs for acceptance; record profiler mode and never compare replay duration to
production duration.

### Native rollout causes production regression

Impact: users lose a working model/platform route.

Mitigation: capability-cell allowlist, compatibility child retained, health
endpoint reports route, single setting/manifest rollback, and rollback tested
in release CI. Remove Python family code only after sustained native
qualification and an explicit later decision.

## 18. Definition of done

Architecture foundation:

- core/gateway boundary is process-isolated and torch-free;
- protocol and plugin ABI are versioned and compatibility-tested;
- manifests generate catalogue and registration;
- no silent fallback exists;
- mixed-OS builds are reproducible.

Per native capability cell:

- operator, graph, E2E, memory, and cancellation gates pass;
- full kernel and cache provenance appears in receipts;
- package and rollback tests pass;
- production routing is allowlisted only for that cell.

Performance:

- statistics and phase breakdowns meet Section 2;
- quality thresholds remain fixed;
- shared spill is `0.0 MB`;
- Profile 4 remains unchanged;
- misses include the ranked bottleneck and profiler evidence.

TP2:

- topology and transport are known;
- packed sharding is deterministic;
- full bounded workload completes;
- capacity and speed results are reported separately;
- rank failure releases both devices.

Project maintainability:

- every generated artifact has a source schema and freshness test;
- every architecture-specific optimization has a correctness fallback and
  golden vector;
- human-readable manifests replace filename heuristics;
- agent work packets have non-overlapping ownership;
- architecture decisions and qualification receipts are durable and
  searchable.

## 19. Landing and follow-up

This document and its README link are the planning deliverable. The initial
landing changes no runtime behavior.

Before landing:

1. run the current safe local CI and CPU probes;
2. verify repository-relative links;
3. inspect the diff for documentation-only changes;
4. confirm generated Graphify and vault artifacts were not edited;
5. commit directly to the clean local `main` branch;
6. do not push without a separate request.

Once implementation begins, regenerate Graphify using
[`docs/GRAPHIFY.md`](GRAPHIFY.md) on a configured development host. Generated
graph artifacts are never hand-edited.
