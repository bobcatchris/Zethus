// The job engine behind the control channel: one job at a time, on its own thread, with the events a
// worker emits and a cancel that is seen between the steps and during the pause after one.
//
// WHAT A JOB DOES. Two kinds of GENERATE run here. The reserved ids (mock, conformance) run the protocol
// conformance workload: each step is one real GEMM through the backend plugin on inputs derived from the
// seed, checked against a host reference, so a step is measured work with a verifiable result, not a
// sleep; it produces no media and its receipt says so. A job that names a carried family runs that family's
// native pipeline instead. ltx25_distilled (ltx25_pipeline.hpp): the staged text states through the native
// text head, the two distilled denoising stages, the upsampler between them, the VAE decoders and the
// vocoder, muxed to a real video file; its receipt declares the hybrid execution (the text encoder ran
// gateway-side) and names every component route that served. h3_fl2va (h3_pipeline.hpp, IPC 1.2): the
// gateway stages the encoded text, its token tags, the noise tape and the keyframe latents; the core runs
// the token refiner, the 50-block transformer and the Euler sampler and answers with the two final latents
// as files (the gateway's post-stage decodes them with the standalone VAEs and muxes); the receipt is
// hybrid too, and the attention that ran is named in it.
//
// ADAPTERS (IPC 1.3). A GENERATE may name adapters (GenerateSpec::loras: name, strength, and since 1.3 the resolved file, the rank and the
// alpha). The conformance workload judges them against the declaration every family of this build shares (models/adapters.hpp: at most
// three, strength -1 to 2, ranks 8/16/32/64 when declared), acknowledges each in the receipt (result.adapters, applied: false) and applies
// none, since it has no weights to merge them into; nothing a descriptor carries is dropped or invented on the way. A family whose adapter
// naming is ported (models::adapter_naming_known: LTX 2.5 distilled) judges them against its declaration in EngineConfig::adapters, opens the
// files the gateway resolved, binds every module they carry to a layer of its transformer and applies them as low-rank branches beside the layers
// (y = W0 x + factor * B (A x): the checkpoint's weights are never changed), and refuses the job at the door, by adapter and module, when it
// cannot; its receipt says what each file held and what became of it (result.adapters, features.loras_applied). Every other family refuses a
// job that names adapters, by name, as every conditioning its route does not define is.
//
// THE QUALIFICATION. A run is evidence for a claim, never the claim. What the core advertises as
// model.<family>, and what a family job's receipt reports, is the claim in EngineConfig::qualifications
// (native/qualification, models/qualification.hpp): build_verified unless a file there says more for this
// backend and cites the receipts that earn it. No model route is enabled by any of this: routing is the
// gateway's, and backend/app/engine/ipc/native_routes.json is not touched.
//
// Events are handed to an EventSink tagged with the control session that issued the command; the sink decides
// which events channel carries them. The engine never blocks on a consumer.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ipc/os_gpu_memory.hpp"
#include "zethus/models/adapters.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/models/qualification.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

class EventSink {
 public:
  virtual ~EventSink() = default;
  // `owner` is the id of the control session whose command the event answers.
  virtual void publish(std::uint64_t owner, Event event) = 0;
};

// ----------------------------------------------------------------------------------------- event helpers

// Nanoseconds since the Unix epoch.
std::uint64_t unix_time_ns();

// 32 lowercase hex digits from the operating system's entropy source.
std::string new_job_id();

// A JSON number for a double: the shortest text that reads back as the same value; null for NaN and infinity.
std::string json_number(double value);

// The lifecycle events (job_started, job_completed, ...): `rest_json` is the compact JSON object holding the
// event's fields other than name, job id and time, exactly as the Python worker's dict would.
Event make_outcome_event(std::string_view name, std::string job_id, std::string rest_json, std::string error = {},
                         double cancel_latency_ms = 0.0, double flag_set_ms = 0.0, double wall_s = 0.0);

// Every other event (pong, ...).
Event make_generic_event(std::string_view name, std::string job_id, std::string json);

// ------------------------------------------------------------------------------------------------ engine

struct EngineConfig {
  // The directory holding zethus_backend_<name> plugin files.
  std::filesystem::path plugin_dir;
  // The backend the workload's GEMMs run on. A backend that executes on an accelerator is refused unless the
  // GPU lease is held (ZETHUS_GPU_LEASE_HELD=1, set by tools/ops/gpu_lease.py's wrappers): Operating Law 1.
  std::string backend{"mock"};
  // The GEMM implementation the workload asks the backend for, by the name the backend lists for it. Empty: the
  // first one that supports the workload's types.
  std::string gemm_implementation;
  // The model families this core carries. Each is advertised as model.<family>=<its claimed state>.
  std::vector<models::Manifest> manifests;
  // What the core claims for those families (native/qualification, models/qualification.hpp). A family
  // with no entry, or whose entry names another backend than `backend`, is claimed at build_verified.
  std::vector<models::Qualification> qualifications;
  // What each family declares about the adapters it can take (native/manifests/adapters, models/adapters.hpp). A declaration for a
  // family no manifest carries does not load. A family with none declares no adapter support.
  std::vector<models::AdapterDeclaration> adapters;
  // Where the families' checkpoint files live: a manifest component's path resolves under this root
  // (models::checkpoint_root's convention). A family job reads its weights from here.
  std::filesystem::path checkpoint_root;
  // Where a family job's output goes: the muxed video under <output_dir>/videos, the job's latent
  // frames under <output_dir>/jobs/<job_id> (and the mux's two input streams there too, until the mux
  // has succeeded: they are deleted then, and ZETHUS_KEEP_JOB_FRAMES=1 keeps them).
  std::filesystem::path output_dir{"outputs"};
  // The mux program a family job runs (ffmpeg), by path or by name.
  std::string ffmpeg{"ffmpeg"};
  // A pause after every step. It is real time, interruptible by a cancel, and exists so a cancel can be seen
  // against a job that would otherwise finish in a few milliseconds.
  std::chrono::milliseconds step_delay{0};
  // A pause between the job seeing its cancel and the job_cancelled event. It is real time and NOT interruptible: it stands for a
  // step that cannot be stopped half way (a kernel sequence on a device), which is how every real job ends a cancel, and it exists so a
  // test can see what the server does with a job that ends well after the cancel was raised.
  std::chrono::milliseconds cancel_delay{0};
  // Z-808, the late-ack window: called by cancel() on the CALLER's thread once the job is found, with no lock held, and before request_cancel takes the job's lock. A seam for tests, which hold the
  // caller here while the job runs to its end, to show that a cancel that finds its job finished raises no flag and is answered active:false. Empty in production: nothing is called.
  std::function<void()> cancel_lookup_seam;
  // Z-810: called by submit() on the CALLER's thread, with no lock held, after the slot is taken for the job and just before the std::thread that runs it is constructed. A seam for tests, which throw from it
  // to stand for a thread that cannot be started (std::system_error from the constructor), to show that the slot is given back and the job is refused by name. Empty in production: nothing is called.
  std::function<void()> job_thread_seam;
  // MiniMax H3 (h3_fl2va). The sparse attention behind "veda" (and "auto"), when this build has one; empty means the dense routes
  // (flash, sdpa) only, and a job that asks for "veda" is refused by name instead of answered with flash.
  h3::SparseAttentionFactory h3_sparse_attention;
  // MiniMax H3 FastH3 Omni (h3_fasth3_omni). The VSA attention behind "vsa" (and "auto": the family declares no dense mode). It reads no
  // file, its tile tables come from the clip's own layout and the pooled-feature scores of each layer, so a core carries it wherever the
  // backend runs its operations. Empty: the family is not advertised and a job for it is refused, because it has no other attention.
  h3::SparseAttentionFactory h3_vsa_attention;
  // Builds the H3 pipeline runner for a job, in place of opening the transformer checkpoint with the real model's dimensions. A seam for
  // tests (a tiny synthetic model on the mock backend); empty in production. It is called with the checkpoint's path when the manifest's
  // file was found, so the file must exist whatever the factory does with it.
  std::function<Result<h3::H3PipelineRunner>(host::Context& context, const std::filesystem::path& transformer)> h3_runner;
  std::uint32_t default_steps{8};  // when the request names none
  std::uint32_t max_steps{2048};
  std::uint32_t max_frames{4096};
  std::uint32_t max_dimension{16384};  // width and height
  std::size_t max_text_bytes{64 * 1024};  // prompt and negative prompt, each
  // One line per fact a job reports about itself for a reader of the core's log (ipc/trace.hpp: how its exit was spent, what the plugin held on the
  // device). May be called from any thread. Empty: nothing is written. The server fills it from its own line sink when the caller left it empty.
  std::function<void(std::string_view)> log;
  // The operating system's own account of this process's GPU memory (ipc/os_gpu_memory.hpp), read beside the plugin's count at every sample a family job's
  // device-memory line carries. nullptr: the lines carry the plugin's count alone. Read from the job's thread only.
  std::shared_ptr<OsGpuMemoryReader> gpu_memory;
};

// What a SETTINGS command asked for. 0 / empty: not given.
struct SettingsRequest {
  std::uint32_t memory_profile{0};
  std::string attention;
  std::uint32_t resident_budget_mb{0};  // the resident block bank's budget for the next job (SettingsCmd::resident_budget_mb); 0 = no bank
};

class JobEngine {
 public:
  JobEngine(EngineConfig config, EventSink& sink);
  ~JobEngine();
  JobEngine(const JobEngine&) = delete;
  JobEngine& operator=(const JobEngine&) = delete;

  // Loads the backend plugin and checks it can run the workload. Nothing is created on a device: the first
  // context is made when a job starts. Must succeed before any job is submitted.
  Status prepare();

  // What the engine says about itself in HELLO_OK: the backend, the commands it implements, one
  // model.<family> per manifest.
  Capabilities capabilities() const;

  // The qualification state this core claims for `family` on its backend: the claim in
  // EngineConfig::qualifications that names both, else build_verified. It is the state the capabilities
  // advertise and a family job's receipt reports.
  std::string qualification_for(std::string_view family) const;

  // True for an id the engine will run a job for, with the family it resolves to ("" when it is not one).
  std::string resolve_family(std::string_view model_id) const;

  // Starts the job on its own thread and returns at once. A request that cannot run (busy, unknown model, a
  // value out of range) is answered with job_rejected then job_released on the same events path, never silently.
  void submit(std::uint64_t owner, std::string job_id, GenerateSpec spec);
  void submit_enhance_prompt(std::uint64_t owner, std::string job_id, EnhancePromptSpec spec);

  // Raises the cancel flag of the running job `job_id` (any job when `job_id` is empty) and publishes
  // cancel_ack for `requester`. The job answers with job_cancelled and job_released from its own thread.
  void cancel(std::uint64_t requester, const std::string& job_id, const std::string& reason);

  // Remembers settings for the next job. Fails, with the reason, for a value this core does not run:
  // the one memory profile is 4, and no attention backend is selectable.
  Result<SettingsRequest> queue_settings(const SettingsRequest& request);

  // The control session `owner` ended: cancel its job, if it has one.
  void owner_gone(std::uint64_t owner);

  void cancel_all(const std::string& reason);
  bool busy() const;
  std::string active_job() const;
  // Waits until no job is running. False when the wait ran out.
  bool wait_idle(std::chrono::milliseconds timeout);

  // The engine takes no new job from now on: submit() answers every request with job_rejected then job_released and starts nothing.
  // A job that is running is left alone (cancel_all ends it). The server closes the engine first when it stops, so that a request
  // that arrives while the last job is being cancelled cannot start another one behind the cancellation. One-way, thread safe.
  void close();
  bool closed() const;

 private:
  struct Job;
  void publish(std::uint64_t owner, Event event);
  void reject(std::uint64_t owner, const std::string& job_id, const std::string& reason);
  void run(const std::shared_ptr<Job>& job);
  // The family path of run(): the native LTX pipeline for a job whose model id resolved to a carried
  // family (anything but the reserved conformance ids). The terminal plumbing is run()'s, handed in, and so are the settings this job
  // starts with (the SETTINGS command's, taken at the job's start).
  void run_family(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                  const std::function<void(const std::string&)>& fail,
                  const std::function<std::optional<std::chrono::steady_clock::time_point>()>& cancelled_at,
                  const std::function<void(std::chrono::steady_clock::time_point)>& finish_cancelled, std::int64_t seed,
                  const SettingsRequest& applied);
  // The h3_fl2va path of run_family: the staged inputs through the native H3 pipeline to two latent files.
  void run_h3(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
              const std::function<void(const std::string&)>& fail,
              const std::function<std::optional<std::chrono::steady_clock::time_point>()>& cancelled_at,
              const std::function<void(std::chrono::steady_clock::time_point)>& finish_cancelled, std::int64_t seed);
  // The 100% in-core ph3_image path: in-core text encoder, native H3 transformer with its pinned ladder, in-core PH3 VAE and PNG writer.
  void run_ph3_image(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                     const std::function<void(const std::string&)>& fail,
                     const std::function<std::optional<std::chrono::steady_clock::time_point>()>& cancelled_at,
                     const std::function<void(std::chrono::steady_clock::time_point)>& finish_cancelled, std::int64_t seed);
  // The wan22 path of run_family: I2V through the native dual-expert pipeline. Route CLOSED until qualified.
  void run_wan22(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                 const std::function<void(const std::string&)>& fail,
                 const std::function<std::optional<std::chrono::steady_clock::time_point>()>& cancelled_at,
                 const std::function<void(std::chrono::steady_clock::time_point)>& finish_cancelled, std::int64_t seed,
                 const SettingsRequest& applied);
  // The dit2d path of run_family: Qwen 2.1 and Krea 2 still images (Z-833).
  void run_dit2d(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                 const std::function<void(const std::string&)>& fail,
                 const std::function<std::optional<std::chrono::steady_clock::time_point>()>& cancelled_at,
                 const std::function<void(std::chrono::steady_clock::time_point)>& finish_cancelled, std::int64_t seed,
                 const SettingsRequest& applied);
  void run_enhance_prompt(const std::shared_ptr<Job>& job, EnhancePromptSpec spec);
  std::string validate(const GenerateSpec& spec) const;
  void request_cancel(const std::shared_ptr<Job>& job, const std::string& reason);

  EngineConfig config_;
  EventSink& sink_;
  std::optional<host::Plugin> plugin_;
  mutable std::uint64_t cached_device_total_bytes_{0};  // Z-820 O4: the door's tier figure, queried once through the backend

  // Z-820 O4: the device's total memory for the door's tier ceiling (0 when the backend cannot say; the standing line then).
  std::uint64_t device_total_bytes() const;
  host::BackendDescription description_;
  zethus_gemm_desc workload_desc_{};

  mutable std::mutex mutex_;
  std::condition_variable idle_cv_;
  std::shared_ptr<Job> active_;
  std::thread worker_;
  SettingsRequest pending_;
  bool closed_{false};  // guarded by mutex_
};

}  // namespace zethus::ipc
