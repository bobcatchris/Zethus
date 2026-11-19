#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/runtime/float_convert.hpp"

#include "zethus/core/vram_tier.hpp"  // Z-820 O4

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <utility>

#include "zethus/core/poll_gauge.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/core/process_wait.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>

extern char** environ;
#endif

namespace zethus::ltx25 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

// Z-319: how a decode too large for one pass is finished. On (or unset): the decoder is tiled and the four pairs Z-318 refused run; 0: today's
// behaviour, the whole decode or Z-318's typed refusal. The A/B arm in one build, like ZETHUS_Q6K_RELEASE and ZETHUS_SCRATCH_RELEASE below.
bool decode_tiled_enabled() {
  static const bool on = [] {
    const char* gate = std::getenv("ZETHUS_DECODE_TILED");
    return gate == nullptr || *gate == '\0' || std::strcmp(gate, "0") != 0;
  }();
  return on;
}

// The seam of a tiled decode, in latent units, as plan_tiled_decode takes it: under one 32nd of the narrowest split the chooser makes, and
// small enough that a halved tile's overlap cannot itself push the tile over the limit.
constexpr std::uint32_t kDecodeTileOverlap = 2;

// The decode phase's ceiling on the card (20,876 MB peak dedicated) less the 1,024 MB headroom the standing lines keep, in bytes: the second
// predicate the tiling choice applies beside the operations' element limit.
constexpr std::uint64_t kDecodeTilePeakLimitBytes = (20876ull - 1024ull) * 1024ull * 1024ull;

// Z-268: whether the model's Q6_K caches are given back with the bank, before the decodes. On unless ZETHUS_Q6K_RELEASE is 0: a diagnostic for the
// A/B arm of a session that has to compare the two in one build, and the way back without a rebuild (not a setting).
bool release_q6k_before_decode() {
  const char* text = std::getenv("ZETHUS_Q6K_RELEASE");
  return text == nullptr || *text == '\0' || std::strcmp(text, "0") != 0;
}

// Z-320: whether the model's scratch (the working buffers its passes size by their tokens: several GB at the stage 2 of a long clip) is given back
// with the bank and the caches, before the decodes. On unless ZETHUS_SCRATCH_RELEASE is 0, on the same terms as ZETHUS_Q6K_RELEASE above: the A/B arm
// in one build and the way back without a rebuild, a diagnostic and not a setting.
bool release_scratch_before_decode() {
  const char* text = std::getenv("ZETHUS_SCRATCH_RELEASE");
  return text == nullptr || *text == '\0' || std::strcmp(text, "0") != 0;
}

// Z-334: whether the mux's two input streams (frames.rgb24 and audio.s16le in the job's work directory) stay there once the mux has succeeded. They go unless
// ZETHUS_KEEP_JOB_FRAMES is 1: a diagnostic and not a setting (the native reference measures them, native/tools/native_reference.py). Unlike the two switches
// above, a value that is neither 1 nor 0 is refused and not guessed at: a job that deletes what its user asked to keep, or keeps the gigabytes it was asked to
// be rid of, cannot be told apart from one that did as it was asked.
Result<bool> keep_job_streams() {
  const char* text = std::getenv("ZETHUS_KEEP_JOB_FRAMES");
  if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) return false;
  if (std::strcmp(text, "1") == 0) return true;
  return make_error(Errc::InvalidArgument, std::string("ZETHUS_KEEP_JOB_FRAMES is '") + text +
                                               "'; it is 1 (keep the mux's two input files) or 0 (the default: delete them once the mux has succeeded)");
}

// The family's scale factors (types.py VIDEO_SCALE_FACTORS) and audio latent rate: latent frames per
// second of video = 16000 / 160 / 4 = 25.
constexpr std::uint32_t kTimeScale = 8;
constexpr std::uint32_t kSpaceScale = 32;

// Z-480: the export's poll spacing. The conversions are polled once per frame (video) and every 16k samples (audio); the writes
// every 32 MiB, which at the A1d leg's disk speed is a fraction of a second each. The bound the owner's law sets for a job above
// 241 frames is 5 s between two polls, and the A1d gauge read 7,212 ms in this span with no poll at all.
constexpr std::size_t kExportPollSamples = 1u << 14u;
constexpr std::size_t kExportWriteChunkBytes = 32u << 20u;

// The output size the phases run at: a size rounded up to a multiple of 64, as the reference pipeline rounds it (ltx2.py's spatial rounding).
// In 64 bits, so that a request judged before its limits are looked at cannot wrap.
std::uint64_t round_up_64(std::uint64_t v) { return (v + 63) / 64 * 64; }

// Z-384: the sliding window's shape, in stage-2 latent frames (one latent frame is 8 output frames). The
// defaults are the parity plan's: a clip longer than 241 output frames (31 latent frames) is a long clip,
// windows of 16 latent frames with 2 latent frames of overlap. The tests force small values.
std::uint32_t sliding_window_limit_frames() {
  const char* text = std::getenv("ZETHUS_SLIDING_WINDOW_LIMIT");
  const unsigned long parsed = text != nullptr ? std::strtoul(text, nullptr, 10) : 0ul;
  return parsed != 0ul ? static_cast<std::uint32_t>(parsed) : 31u;
}

std::uint32_t sliding_window_frames_count() {
  const char* text = std::getenv("ZETHUS_SLIDING_WINDOW_FRAMES");
  const unsigned long parsed = text != nullptr ? std::strtoul(text, nullptr, 10) : 0ul;
  return parsed != 0ul ? static_cast<std::uint32_t>(parsed) : 16u;
}

std::uint32_t sliding_window_overlap_count() {
  const char* text = std::getenv("ZETHUS_SLIDING_WINDOW_OVERLAP");
  const unsigned long parsed = text != nullptr ? std::strtoul(text, nullptr, 10) : 0ul;
  return parsed != 0ul ? static_cast<std::uint32_t>(parsed) : 2u;
}

std::uint32_t audio_latent_frames(std::uint32_t frames, double fps) {
  // AudioLatentShape.from_video_pixel_shape: round(duration * 25), Python's round (half to even).
  return static_cast<std::uint32_t>(std::nearbyint((static_cast<double>(frames) / fps) * 25.0));
}

// -------------------------------------------------------------------------------------------- the exit of a run

// Times the freeing of a job's transformer (Z-267). The transformer is a local of Ltx25PipelineRunner::run, so on every way out of it its destructor
// gives the job's device buffers back before run() returns. The stamp is declared before the model and the mark after it: leaving the scope destroys
// the mark first (the clock starts and the host wrapper's books are read), then the model (its buffers go back), then the stamp (the clock stops, the
// books are read again, the callback is told). A mark that was never made, because the model could not be created, reports nothing. Read-only: it
// changes the order of nothing the run does.
class ExitStamp {
 public:
  ExitStamp(host::Context& context, const PipelineCallbacks& callbacks) : context_(context), callbacks_(callbacks) {}
  ExitStamp(const ExitStamp&) = delete;
  ExitStamp& operator=(const ExitStamp&) = delete;

  void start() {
    before_ = context_.allocation_stats();
    begun_ = Clock::now();
    started_ = true;
  }

  ~ExitStamp() {
    if (!started_ || !callbacks_.exit) return;
    try {
      const Clock::time_point ended = Clock::now();
      const host::AllocationStats after = context_.allocation_stats();
      PipelineExit out;
      out.model_free_ms = ms_between(begun_, ended);
      out.model_frees = after.frees >= before_.frees ? after.frees - before_.frees : 0;
      out.model_freed_mb = before_.live_bytes >= after.live_bytes
                               ? static_cast<double>(before_.live_bytes - after.live_bytes) / (1024.0 * 1024.0)
                               : 0.0;
      callbacks_.exit(out);
    } catch (...) {
      // a reading that cannot be delivered is not worth a job
    }
  }

 private:
  host::Context& context_;
  const PipelineCallbacks& callbacks_;
  host::AllocationStats before_;
  Clock::time_point begun_;
  bool started_{false};
};

class ExitMark {
 public:
  explicit ExitMark(ExitStamp& stamp) noexcept : stamp_(stamp) {}
  ExitMark(const ExitMark&) = delete;
  ExitMark& operator=(const ExitMark&) = delete;
  ~ExitMark() {
    try {
      stamp_.start();
    } catch (...) {
      // the books could not be read: the stamp reports nothing
    }
  }

 private:
  ExitStamp& stamp_;
};

// -------------------------------------------------------------------------------------------- the mux

#ifdef _WIN32
std::string quote_arg(const std::string& arg) {
  if (arg.find_first_of(" \"") == std::string::npos) return arg;
  std::string out = "\"";
  for (const char c : arg) {
    if (c == '"') out += '\\';
    out += c;
  }
  return out + '"';
}
#endif

#ifdef _WIN32
std::wstring widen(const std::string& text) {
  if (text.empty()) return {};
  const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  if (size <= 0) return {};
  std::wstring out(static_cast<std::size_t>(size), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
  return out;
}
#endif

Status write_file(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return make_error(Errc::Io, "cannot open '" + path.string() + "' for writing");
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  out.flush();
  if (!out) return make_error(Errc::Io, "writing '" + path.string() + "' failed");
  return {};
}

// A one-tensor safetensors file: "latent", float32, [channels, frames, height, width], from the
// sampler's token layout ([frames * height * width, channels], tokens in frame, height, width order).
Status write_latent_file(const std::filesystem::path& path, std::span<const float> tokens, std::uint32_t frames,
                         std::uint32_t height, std::uint32_t width, std::uint32_t channels) {
  const std::uint64_t count = static_cast<std::uint64_t>(frames) * height * width * channels;
  if (tokens.size() != count) return make_error(Errc::InvalidArgument, "latent size does not match its grid");
  const std::string header = strf("{\"latent\":{\"dtype\":\"F32\",\"shape\":[%u,%u,%u,%u],\"data_offsets\":[0,%llu]}}",
                                  channels, frames, height, width, static_cast<unsigned long long>(count * 4));
  const std::size_t padded = (header.size() + 7) / 8 * 8;
  std::vector<std::byte> bytes(8 + padded + count * sizeof(float));
  const std::uint64_t header_len = padded;
  std::memcpy(bytes.data(), &header_len, 8);
  std::memcpy(bytes.data() + 8, header.data(), header.size());
  std::memset(bytes.data() + 8 + header.size(), ' ', padded - header.size());
  float* data = reinterpret_cast<float*>(bytes.data() + 8 + padded);
  const std::uint64_t grid = static_cast<std::uint64_t>(height) * width;
  for (std::uint32_t c = 0; c < channels; ++c) {
    for (std::uint64_t p = 0; p < static_cast<std::uint64_t>(frames) * grid; ++p) {
      data[c * static_cast<std::uint64_t>(frames) * grid + p] = tokens[p * channels + c];
    }
  }
  return write_file(path, bytes.data(), bytes.size());
}

// x * std + mean per channel on a channels-last latent, then (x - mean) / std back: the pipeline's
// upsample wrapper around the upscaler itself. Each operation is one float32 rounding, as the
// engine's tensor arithmetic.
void un_normalise(std::span<float> latent, std::span<const float> std_of_means, std::span<const float> mean_of_means) {
  const std::size_t channels = std_of_means.size();
  for (std::size_t i = 0; i < latent.size(); ++i) {
    const std::size_t c = i % channels;
    latent[i] = latent[i] * std_of_means[c] + mean_of_means[c];
  }
}
void normalise(std::span<float> latent, std::span<const float> std_of_means, std::span<const float> mean_of_means) {
  const std::size_t channels = std_of_means.size();
  for (std::size_t i = 0; i < latent.size(); ++i) {
    const std::size_t c = i % channels;
    latent[i] = (latent[i] - mean_of_means[c]) / std_of_means[c];
  }
}

}  // namespace

// ------------------------------------------------------------------------------------ the mux wait (Z-350)

std::chrono::milliseconds mux_time_limit(std::uint64_t raw_stream_bytes) {
  constexpr double kFloorBytesPerSecond = 5.0 * 1024.0 * 1024.0;
  const double seconds = 30.0 + static_cast<double>(raw_stream_bytes) / kFloorBytesPerSecond;
  return std::chrono::milliseconds(std::llround(std::clamp(seconds, 60.0, 1800.0) * 1000.0));
}

// Runs the mux program with the given arguments and waits for it, in slices that ask the job's cancel (zethus::detail::wait_in_slices). A program that cannot be started,
// or that exits nonzero, is an error: there is no other mux to fall back to. A wait that a cancel or the limit ended has not ended the program, so it is stopped here, and
// on Windows given a few seconds to let go of the files it had open, before the caller removes the half-written MP4.
Status run_mux_program(const std::string& program, const std::vector<std::string>& args, const std::function<bool()>* cancel,
                       std::chrono::milliseconds limit) {
  using zethus::detail::ProcessWaitEnd;
  zethus::detail::ProcessWaitPolicy policy;
  policy.limit = limit;
  const auto stopped_error = [&program, limit](ProcessWaitEnd end) {
    if (end == ProcessWaitEnd::Cancelled) return make_error(Errc::Cancelled, "the mux was cancelled and '" + program + "' was stopped");
    return make_error(Errc::LimitExceeded,
                      strf("'%s' did not finish the mux within %.1f s and was stopped", program.c_str(), static_cast<double>(limit.count()) / 1000.0));
  };
#ifdef _WIN32
  std::string line = quote_arg(program);
  for (const std::string& arg : args) line += " " + quote_arg(arg);
  std::wstring wide = widen(line);
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  PROCESS_INFORMATION process{};
  if (!CreateProcessW(nullptr, wide.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                      &process)) {
    return make_error(Errc::Io, "could not start '" + program + "' (the mux program): error " +
                                    std::to_string(GetLastError()));
  }
  const std::function<std::optional<int>()> poll = [&process]() -> std::optional<int> {
    const DWORD signalled = WaitForSingleObject(process.hProcess, 0);
    if (signalled == WAIT_TIMEOUT) return std::nullopt;
    DWORD code = 1;  // a wait that failed is reported as a failed program, and not waited on again
    if (signalled == WAIT_OBJECT_0) GetExitCodeProcess(process.hProcess, &code);
    return static_cast<int>(code);
  };
  const zethus::detail::ProcessWaitResult waited = zethus::detail::wait_in_slices(poll, cancel, policy);
  if (waited.end != ProcessWaitEnd::Exited) {
    TerminateProcess(process.hProcess, 1);
    WaitForSingleObject(process.hProcess, 5000);
  }
  CloseHandle(process.hThread);
  CloseHandle(process.hProcess);
  if (waited.end != ProcessWaitEnd::Exited) return stopped_error(waited.end);
  const DWORD code = static_cast<DWORD>(waited.exit_code);
  if (code != 0) return make_error(Errc::Io, "'" + program + "' failed with exit code " + std::to_string(code));
  return {};
#else
  std::vector<char*> argv;
  argv.push_back(const_cast<char*>(program.c_str()));
  for (const std::string& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
  argv.push_back(nullptr);
  pid_t pid = 0;
  if (const int rc = posix_spawnp(&pid, program.c_str(), nullptr, nullptr, argv.data(), environ); rc != 0) {
    return make_error(Errc::Io, "could not start '" + program + "' (the mux program): " + std::strerror(rc));
  }
  int status = 0;
  bool lost = false;
  const std::function<std::optional<int>()> poll = [pid, &status, &lost]() -> std::optional<int> {
    pid_t got = 0;
    do {
      got = waitpid(pid, &status, WNOHANG);
    } while (got < 0 && errno == EINTR);
    if (got == 0) return std::nullopt;  // still running
    if (got < 0) lost = true;           // not ours to wait for any more
    return got < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ? 1 : 0;
  };
  const zethus::detail::ProcessWaitResult waited = zethus::detail::wait_in_slices(poll, cancel, policy);
  if (waited.end != ProcessWaitEnd::Exited) {
    kill(pid, SIGKILL);
    int reaped = 0;
    while (waitpid(pid, &reaped, 0) < 0 && errno == EINTR) {
    }
    return stopped_error(waited.end);
  }
  if (lost) return make_error(Errc::Io, "waiting for '" + program + "' failed");
  if (waited.exit_code != 0) return make_error(Errc::Io, "'" + program + "' failed (status " + std::to_string(status) + ")");
  return {};
#endif
}

// --------------------------------------------------------------------------------------- staged text

Result<StagedText> read_staged_text(const std::filesystem::path& path, std::uint32_t source_dim, std::uint32_t layers,
                                    std::uint32_t register_period, std::uint32_t padded_tokens) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsFile& file = *opened;
  const TensorInfo* hidden = file.index().find("hidden_states");
  if (hidden == nullptr) {
    return make_error(Errc::NotFound, "the staged text file '" + path.string() + "' holds no 'hidden_states' tensor");
  }
  if (hidden->dtype != DType::F32) {
    return make_error(Errc::Unsupported, "the staged 'hidden_states' must be float32, not " +
                                             std::string(dtype_name(hidden->dtype)));
  }
  // One leading batch axis of extent 1 is the engine's own stack ([1, tokens, 3840, 49]) and is dropped.
  const bool batched = hidden->rank == 4 && hidden->dims[0] == 1;
  if (hidden->rank != 3 && !batched) {
    return make_error(Errc::InvalidArgument, "the staged 'hidden_states' must be a 3-axis tensor of (tokens, " +
                                                 std::to_string(source_dim) + ", " + std::to_string(layers) +
                                                 "), optionally with a leading batch axis of 1");
  }
  const std::size_t first_axis = batched ? 1 : 0;
  // The axis assignment must be the only one that fits: an extent equal to another axis's extent
  // (a prompt of exactly source_dim tokens, say) makes the permutation ambiguous and is refused.
  const std::array<std::uint64_t, 3> d{hidden->dims[first_axis], hidden->dims[first_axis + 1],
                                       hidden->dims[first_axis + 2]};
  std::array<std::uint32_t, 3> axis_of{};  // axis_of[0] = token axis, [1] = hidden axis, [2] = layer axis
  int assignments = 0;
  std::array<std::uint32_t, 3> perm{0, 1, 2};
  do {
    if (d[perm[1]] == source_dim && d[perm[2]] == layers) {
      axis_of = perm;
      ++assignments;
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  if (assignments != 1) {
    return make_error(Errc::InvalidArgument,
                      "the staged 'hidden_states' shape [" + std::to_string(d[0]) + ", " + std::to_string(d[1]) + ", " +
                          std::to_string(d[2]) + "] is not an unambiguous permutation of (tokens, " +
                          std::to_string(source_dim) + ", " + std::to_string(layers) + ")");
  }
  const std::uint64_t tokens64 = d[axis_of[0]];
  if (tokens64 == 0 || tokens64 > (1u << 24)) {
    return make_error(Errc::InvalidArgument, "the staged text names " + std::to_string(tokens64) + " tokens");
  }
  const std::uint32_t tokens = static_cast<std::uint32_t>(tokens64);

  // The context the transformer attends over has the engine's fixed length, whatever the prompt's:
  // the tokenizer left-pads to it and the connector fills the padded rows with its registers, so a
  // shorter staged tensor is padded up to it here and a longer one cannot come from the engine.
  const std::uint32_t period = register_period == 0 ? 1 : register_period;
  const std::uint32_t fixed = padded_tokens == 0 ? 0 : (padded_tokens + period - 1) / period * period;
  if (fixed != 0 && tokens > fixed) {
    return make_error(Errc::InvalidArgument, "the staged text holds " + std::to_string(tokens) +
                                                 " tokens but the engine's tokenizer truncates a prompt at " +
                                                 std::to_string(fixed));
  }
  const std::uint32_t target = fixed != 0 ? fixed : (tokens + period - 1) / period * period;
  const std::uint32_t pad = target - tokens;

  Result<std::span<const std::byte>> raw = file.tensor_bytes(*hidden);
  if (!raw) return std::move(raw).take_error();
  const float* src = reinterpret_cast<const float*>(raw->data());
  StagedText out;
  out.real_tokens = tokens;
  out.tokens = target;
  out.hidden.assign(static_cast<std::size_t>(out.tokens) * source_dim * layers, 0.0F);
  out.mask.assign(out.tokens, 0);
  // Source strides of the (token, hidden, layer) axes, in elements.
  const std::uint64_t stride[3] = {d[1] * d[2], d[2], 1};
  const std::uint64_t axis_stride[3] = {stride[axis_of[0]], stride[axis_of[1]], stride[axis_of[2]]};
  // Every value is checked on its way in: `a <= max` is false for NaN and for either infinity.
  constexpr float kFloatMax = std::numeric_limits<float>::max();
  std::uint64_t non_finite = 0;
  float abs_max = 0.0F;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < source_dim; ++h) {
      const float* from = src + t * axis_stride[0] + h * axis_stride[1];
      float* to = out.hidden.data() + (static_cast<std::size_t>(pad + t) * source_dim + h) * layers;
      for (std::uint32_t l = 0; l < layers; ++l) {
        const float v = from[l * axis_stride[2]];
        const float a = std::fabs(v);
        if (!(a <= kFloatMax)) {
          ++non_finite;
          continue;  // left at zero: the whole staging is refused below
        }
        if (a > abs_max) abs_max = a;
        to[l] = v;
      }
    }
  }
  if (non_finite != 0) {
    return make_error(Errc::InvalidArgument,
                      "the staged 'hidden_states' holds " + std::to_string(non_finite) +
                          " value(s) that are not finite (NaN or an infinity); a text stager must not stage them");
  }
  out.abs_max = abs_max;

  const TensorInfo* mask = file.index().find("attention_mask");
  if (mask == nullptr) {
    // A tensor with the full padded length came from the engine's encoder and its trailing rows are
    // padding: without the mask the prompt's rows cannot be told from them, and guessing would stage
    // a plausible but wrong conditioning. With fewer rows the stager sent only the prompt's.
    if (fixed != 0 && tokens == fixed) {
      return make_error(Errc::InvalidArgument,
                        "the staged text has the engine's full padded length (" + std::to_string(fixed) +
                            " tokens) and no 'attention_mask': the mask says which rows are the prompt's");
    }
    std::fill(out.mask.begin() + pad, out.mask.end(), std::uint8_t{1});
    return out;
  }
  const bool shape_ok = (mask->rank == 1 && mask->dims[0] == tokens) ||
                        (mask->rank == 2 && ((mask->dims[0] == 1 && mask->dims[1] == tokens) ||
                                             (mask->dims[0] == tokens && mask->dims[1] == 1)));
  if (!shape_ok) {
    return make_error(Errc::InvalidArgument, "the staged 'attention_mask' must hold one value per token");
  }
  Result<std::span<const std::byte>> mask_raw = file.tensor_bytes(*mask);
  if (!mask_raw) return std::move(mask_raw).take_error();
  const std::byte* bytes = mask_raw->data();
  for (std::uint32_t t = 0; t < tokens; ++t) {
    double value = 0.0;
    switch (mask->dtype) {
      case DType::F32: { float v; std::memcpy(&v, bytes + 4ull * t, 4); value = v; break; }
      case DType::F64: { double v; std::memcpy(&v, bytes + 8ull * t, 8); value = v; break; }
      case DType::I64: { std::int64_t v; std::memcpy(&v, bytes + 8ull * t, 8); value = static_cast<double>(v); break; }
      case DType::I32: { std::int32_t v; std::memcpy(&v, bytes + 4ull * t, 4); value = static_cast<double>(v); break; }
      case DType::U8: { value = static_cast<double>(std::to_integer<unsigned char>(bytes[t])); break; }
      default:
        return make_error(Errc::Unsupported, "the staged 'attention_mask' has a dtype this core does not read: " +
                                                 std::string(dtype_name(mask->dtype)));
    }
    if (value != 0.0 && value != 1.0) {
      return make_error(Errc::InvalidArgument, "the staged 'attention_mask' holds a value that is not 0 or 1");
    }
    out.mask[pad + t] = static_cast<std::uint8_t>(value);
  }
  return out;
}

// ------------------------------------------------------------------------------------ the size a job decodes

VideoExtent job_latent_extent(std::uint32_t width, std::uint32_t height, std::uint32_t frames) {
  VideoExtent latent;
  latent.frames = frames == 0 ? 0 : (frames - 1) / kTimeScale + 1;
  latent.height = static_cast<std::uint32_t>(round_up_64(height) / kSpaceScale);
  latent.width = static_cast<std::uint32_t>(round_up_64(width) / kSpaceScale);
  return latent;
}

Status check_decode_fits(std::uint32_t width, std::uint32_t height, std::uint32_t frames, std::uint64_t tile_peak_bytes) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent latent = job_latent_extent(width, height, frames);
  const Status whole = check_decode_geometry(plan, latent);
  if (whole.ok()) return {};
  // Z-319: a pair the whole decode cannot finish is admitted when a tiling of it can, which is the same answer the decode call acts on.
  // Z-820 O4: the ceiling is the caller's tier figure (the door call passes the device's own; the default is the standing line),
  // so an 8/12/16 GB card's admission matches the ceiling its decode will tile under.
  const std::uint64_t ceiling = tile_peak_bytes != 0 ? tile_peak_bytes : kDecodeTilePeakLimitBytes;
  if (decode_tiled_enabled()) {
    const DecodeChoice choice = plan_tiled_decode(plan, latent, kDecodeTileOverlap, ceiling);
    if (choice.fits && choice.tiling) return {};
  }
  return make_error(whole.error().code,
                    strf("a %ux%u video of %u frames does not fit one decode: %s", width, height, frames, whole.error().message.c_str()));
}

// ------------------------------------------------------------------------------------ the decode tiling, named (Z-371)

DecodeTilingFacts describe_decode_tiling(const DecodeChoice& choice, VideoExtent latent) {
  DecodeTilingFacts facts;
  facts.latent_frames = latent.frames;
  facts.latent_height = latent.height;
  facts.latent_width = latent.width;
  facts.whole_peak_elements = choice.whole_peak;
  facts.tiles = 1;
  if (choice.tiling) {
    const VideoTiling& t = *choice.tiling;
    facts.tiled = true;
    facts.tile_frames = t.tile_frames;
    facts.overlap_frames = t.overlap_frames;
    facts.tile_rows = t.tile_rows;
    facts.overlap_rows = t.overlap_rows;
    facts.tile_cols = t.tile_cols;
    facts.overlap_cols = t.overlap_cols;
    facts.tiles = choice.tiles;
    facts.tile_peak_elements = choice.tile_peak;
  }
  return facts;
}

std::string decode_tiling_axes(const DecodeTilingFacts& facts) {
  std::string axes;
  const auto add = [&axes](const char* name) {
    if (!axes.empty()) axes += '+';
    axes += name;
  };
  if (facts.tile_frames != 0) add("frames");
  if (facts.tile_rows != 0) add("height");
  if (facts.tile_cols != 0) add("width");
  return axes.empty() ? std::string("none") : axes;
}

namespace {
// The first cut axis's tile size and overlap, in the order decode_tiling_axes names them: the pair `tile_size` and `overlap` carry (0 and 0 when no axis is cut).
std::pair<std::uint32_t, std::uint32_t> first_cut_axis(const DecodeTilingFacts& facts) {
  if (facts.tile_frames != 0) return {facts.tile_frames, facts.overlap_frames};
  if (facts.tile_rows != 0) return {facts.tile_rows, facts.overlap_rows};
  if (facts.tile_cols != 0) return {facts.tile_cols, facts.overlap_cols};
  return {0, 0};
}
}  // namespace

std::string decode_tiling_json(const DecodeTilingFacts& facts) {
  const auto [size, overlap] = first_cut_axis(facts);
  return strf(
      "{\"tiled\":%s,\"axis\":\"%s\",\"tile_size\":%u,\"overlap\":%u,\"count\":%u,"
      "\"tile_frames\":%u,\"overlap_frames\":%u,\"tile_rows\":%u,\"overlap_rows\":%u,\"tile_cols\":%u,\"overlap_cols\":%u,"
      "\"latent\":{\"frames\":%u,\"height\":%u,\"width\":%u},\"whole_peak_elements\":%llu,\"tile_peak_elements\":%llu}",
      facts.tiled ? "true" : "false", decode_tiling_axes(facts).c_str(), size, overlap, facts.tiles, facts.tile_frames, facts.overlap_frames, facts.tile_rows,
      facts.overlap_rows, facts.tile_cols, facts.overlap_cols, facts.latent_frames, facts.latent_height, facts.latent_width,
      static_cast<unsigned long long>(facts.whole_peak_elements), static_cast<unsigned long long>(facts.tile_peak_elements));
}

std::string decode_tiling_line(const DecodeTilingFacts& facts) {
  const auto [size, overlap] = first_cut_axis(facts);
  return strf("decode_tiling axis=%s tile=%u overlap=%u tiles=%u latent=%ux%ux%u (frames x rows x columns) peak_whole=%llu peak_tile=%llu%s",
              decode_tiling_axes(facts).c_str(), size, overlap, facts.tiles, facts.latent_frames, facts.latent_height, facts.latent_width,
              static_cast<unsigned long long>(facts.whole_peak_elements), static_cast<unsigned long long>(facts.tile_peak_elements),
              facts.tiled ? "" : " (the decode was one piece)");
}

// --------------------------------------------------------------------------------------- job evidence

Result<LatentFileFacts> latent_file_facts(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return make_error(Errc::Io, "cannot open the latent file '" + path.string() + "'");
  Sha256 hash;
  std::uint64_t bytes = 0;
  std::array<char, 1 << 16> buffer;
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize got = in.gcount();
    if (got <= 0) break;
    hash.update(buffer.data(), static_cast<std::size_t>(got));
    bytes += static_cast<std::uint64_t>(got);
  }
  if (in.bad()) return make_error(Errc::Io, "cannot read the latent file '" + path.string() + "'");

  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return std::move(opened).take_error();
  const TensorInfo* latent = opened->index().find("latent");
  if (latent == nullptr) {
    return make_error(Errc::NotFound, "the latent file '" + path.string() + "' holds no 'latent' tensor");
  }
  if (latent->dtype != DType::F32) {
    return make_error(Errc::Unsupported, "the latent file '" + path.string() + "' holds " +
                                             std::string(dtype_name(latent->dtype)) + ", not float32");
  }
  LatentFileFacts out;
  const std::string stem = path.stem().string();
  constexpr std::string_view kPrefix = "latent_";
  out.name = stem.compare(0, kPrefix.size(), kPrefix) == 0 ? stem.substr(kPrefix.size()) : stem;
  out.path = path;
  out.sha256 = digest_hex(hash.finish());
  out.bytes = bytes;
  out.shape.assign(latent->dims.begin(), latent->dims.begin() + latent->rank);
  return out;
}

// ----------------------------------------------------------------------------------------- positions

std::vector<float> video_token_positions(std::uint32_t frames, std::uint32_t height, std::uint32_t width, double fps) {
  const std::size_t tokens = static_cast<std::size_t>(frames) * height * width;
  std::vector<float> out(3 * tokens * 2);
  const auto at = [&out, tokens](std::uint32_t axis, std::size_t token, std::uint32_t bound) -> float& {
    return out[(static_cast<std::size_t>(axis) * tokens + token) * 2 + bound];
  };
  std::size_t token = 0;
  for (std::uint32_t f = 0; f < frames; ++f) {
    // Pixel time bounds: latent bounds scaled by 8, shifted by 1 - 8 and clamped at 0 (the causal
    // fix), then divided by the frame rate.
    const std::int64_t t_lo = std::max<std::int64_t>(static_cast<std::int64_t>(f) * kTimeScale + 1 - kTimeScale, 0);
    const std::int64_t t_hi = std::max<std::int64_t>(static_cast<std::int64_t>(f + 1) * kTimeScale + 1 - kTimeScale, 0);
    for (std::uint32_t h = 0; h < height; ++h) {
      for (std::uint32_t w = 0; w < width; ++w, ++token) {
        at(0, token, 0) = static_cast<float>(t_lo) / static_cast<float>(fps);
        at(0, token, 1) = static_cast<float>(t_hi) / static_cast<float>(fps);
        at(1, token, 0) = static_cast<float>(h * kSpaceScale);
        at(1, token, 1) = static_cast<float>((h + 1) * kSpaceScale);
        at(2, token, 0) = static_cast<float>(w * kSpaceScale);
        at(2, token, 1) = static_cast<float>((w + 1) * kSpaceScale);
      }
    }
  }
  return out;
}

std::vector<float> audio_token_positions(std::uint32_t frames) {
  std::vector<float> out(static_cast<std::size_t>(frames) * 2);
  for (std::uint32_t t = 0; t < frames; ++t) {
    // Causal mel alignment: mel frame = (4t + 1 - 4) clamped at 0, in units of hop 160 at 16 kHz.
    const std::int64_t lo = std::max<std::int64_t>(4ll * t - 3, 0);
    const std::int64_t hi = std::max<std::int64_t>(4ll * t + 1, 0);
    out[2 * t] = (static_cast<float>(lo) * 160.0F) / 16000.0F;
    out[2 * t + 1] = (static_cast<float>(hi) * 160.0F) / 16000.0F;
  }
  return out;
}

// ----------------------------------------------------------------------------------------------- noise

std::uint64_t PipelineRng::next_u64() {
  state_ += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = state_;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void PipelineRng::fill_gaussian(std::span<float> out) {
  std::size_t i = 0;
  if (has_spare_ && !out.empty()) {
    out[0] = spare_;
    has_spare_ = false;
    i = 1;
  }
  for (; i < out.size(); i += 2) {
    const double u1 = 1.0 - static_cast<double>(next_u64() >> 11) * 0x1.0p-53;  // (0, 1]
    const double u2 = static_cast<double>(next_u64() >> 11) * 0x1.0p-53;         // [0, 1)
    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double angle = 2.0 * 3.14159265358979323846 * u2;
    out[i] = static_cast<float>(radius * std::cos(angle));
    if (i + 1 < out.size()) {
      out[i + 1] = static_cast<float>(radius * std::sin(angle));
    } else {
      spare_ = static_cast<float>(radius * std::sin(angle));
      has_spare_ = true;
    }
  }
}

// ------------------------------------------------------------------------------------------------ runner

Ltx25PipelineRunner::Ltx25PipelineRunner(host::Context& context, PipelineDims dims, PipelineWeights weights)
    : context_(context), dims_(std::move(dims)), weights_(weights) {}

Ltx25PipelineRunner::Ltx25PipelineRunner(Ltx25PipelineRunner&&) noexcept = default;
Ltx25PipelineRunner::~Ltx25PipelineRunner() = default;

struct Ltx25PipelineRunner::Owned {
  std::optional<SafetensorsFile> transformer;
  // The transformer as a GGUF file (the uncensored family): present instead of `transformer`, never both.
  std::optional<GgufFile> transformer_gguf;
  SafetensorsFile text_projection;
  SafetensorsFile video_connector;
  SafetensorsFile audio_connector;
  SafetensorsFile spatial_upscaler;
  SafetensorsFile video_vae;
  SafetensorsFile audio_vae;
  SafetensorsFile vocoder;
  std::optional<CheckpointJointSource> joint;
  std::optional<GgufJointSource> joint_gguf;
  bool transformer_maps_released = false;  // Z-819 O1: the next run re-opens what this flag says was given back
  CheckpointConnectorSource video_connector_src;
  CheckpointConnectorSource audio_connector_src;
  CheckpointUpscalerSource upscaler_src;
  CheckpointVideoVaeSource video_vae_src;
  CheckpointAudioVaeSource audio_vae_src;
  CheckpointVocoderSource vocoder_src;
  std::vector<float> encoder_std;
  std::vector<float> encoder_mean;

  Owned(SafetensorsFile transformer_file, SafetensorsFile projection_file, SafetensorsFile video_connector_file,
        SafetensorsFile audio_connector_file, SafetensorsFile upscaler_file, SafetensorsFile video_vae_file,
        SafetensorsFile audio_vae_file, SafetensorsFile vocoder_file)
      : transformer(std::move(transformer_file)), text_projection(std::move(projection_file)),
        video_connector(std::move(video_connector_file)), audio_connector(std::move(audio_connector_file)),
        spatial_upscaler(std::move(upscaler_file)), video_vae(std::move(video_vae_file)),
        audio_vae(std::move(audio_vae_file)), vocoder(std::move(vocoder_file)), joint(*transformer),
        video_connector_src(video_connector, Stream::Video), audio_connector_src(audio_connector, Stream::Audio),
        upscaler_src(spatial_upscaler), video_vae_src(video_vae), audio_vae_src(audio_vae), vocoder_src(vocoder) {}

  Owned(GgufFile transformer_file, SafetensorsFile projection_file, SafetensorsFile video_connector_file,
        SafetensorsFile audio_connector_file, SafetensorsFile upscaler_file, SafetensorsFile video_vae_file,
        SafetensorsFile audio_vae_file, SafetensorsFile vocoder_file)
      : transformer_gguf(std::move(transformer_file)), text_projection(std::move(projection_file)),
        video_connector(std::move(video_connector_file)), audio_connector(std::move(audio_connector_file)),
        spatial_upscaler(std::move(upscaler_file)), video_vae(std::move(video_vae_file)),
        audio_vae(std::move(audio_vae_file)), vocoder(std::move(vocoder_file)), joint_gguf(*transformer_gguf),
        video_connector_src(video_connector, Stream::Video), audio_connector_src(audio_connector, Stream::Audio),
        upscaler_src(spatial_upscaler), video_vae_src(video_vae), audio_vae_src(audio_vae), vocoder_src(vocoder) {}

  JointModelWeightSource& joint_source() { return joint_gguf ? static_cast<JointModelWeightSource&>(*joint_gguf) : *joint; }

  // Z-819 O1 (Ruling 921): the transformer, projection and connector checkpoint views are not read after the last denoise pass,
  // and the decodes' host allocations must not stack with them: the mapped views are given back at the denoise -> decode boundary,
  // not at the runner's destruction. The VAE, upscaler and vocoder views are the decode stages' own and stay until their stages
  // end; the model object keeps its non-bank residents until its scope ends (its release calls above freed the bank, the Q6_K caches
  // and the scratch first). The runner is one job's (from_checkpoints per job), so no run follows this one on the same object.
  void release_transformer_source() {
    transformer_maps_released = true;
    joint.reset();
    joint_gguf.reset();
    transformer.reset();
    transformer_gguf.reset();
  }

  void release_connector_maps() {
    transformer_maps_released = true;
    text_projection.close();
    video_connector.close();
    audio_connector.close();
  }

  void release_transformer_maps() { release_transformer_source(); release_connector_maps(); }
};

Result<Ltx25PipelineRunner> Ltx25PipelineRunner::from_checkpoints(host::Context& context, PipelineDims dims,
                                                                  const PipelineFiles& files) {
  const auto open = [](const std::filesystem::path& path) { return SafetensorsFile::open(path); };
  // The transformer is the one component two families carry differently: safetensors for the distilled
  // set, one GGUF file for the uncensored set. The magic decides; the other components are safetensors
  // either way.
  const bool transformer_is_gguf = [&files] {
    std::ifstream in(files.transformer, std::ios::binary);
    char magic[4] = {};
    in.read(magic, 4);
    return in.gcount() == 4 && std::string_view(magic, 4) == "GGUF";
  }();
  std::optional<Result<SafetensorsFile>> transformer_st;
  std::optional<Result<GgufFile>> transformer_gguf;
  if (transformer_is_gguf) {
    transformer_gguf = GgufFile::open(files.transformer);
    if (!*transformer_gguf) return std::move(*transformer_gguf).take_error();
  } else {
    transformer_st = open(files.transformer);
    if (!*transformer_st) return std::move(*transformer_st).take_error();
  }
  Result<SafetensorsFile> projection = open(files.text_projection);
  if (!projection) return std::move(projection).take_error();
  Result<SafetensorsFile> video_connector = open(files.video_connector);
  if (!video_connector) return std::move(video_connector).take_error();
  Result<SafetensorsFile> audio_connector = open(files.audio_connector);
  if (!audio_connector) return std::move(audio_connector).take_error();
  Result<SafetensorsFile> upscaler = open(files.spatial_upscaler);
  if (!upscaler) return std::move(upscaler).take_error();
  Result<SafetensorsFile> video_vae = open(files.video_vae);
  if (!video_vae) return std::move(video_vae).take_error();
  Result<SafetensorsFile> audio_vae = open(files.audio_vae);
  if (!audio_vae) return std::move(audio_vae).take_error();
  Result<SafetensorsFile> vocoder = open(files.vocoder);
  if (!vocoder) return std::move(vocoder).take_error();
  auto owned = transformer_gguf
                   ? std::make_unique<Owned>(std::move(*transformer_gguf).value(), std::move(projection).value(),
                                             std::move(video_connector).value(), std::move(audio_connector).value(),
                                             std::move(upscaler).value(), std::move(video_vae).value(),
                                             std::move(audio_vae).value(), std::move(vocoder).value())
                   : std::make_unique<Owned>(std::move(*transformer_st).value(), std::move(projection).value(),
                                             std::move(video_connector).value(), std::move(audio_connector).value(),
                                             std::move(upscaler).value(), std::move(video_vae).value(),
                                             std::move(audio_vae).value(), std::move(vocoder).value());
  Result<std::vector<float>> std_of_means = owned->video_vae_src.statistic(VaeStatistic::StdOfMeans);
  if (!std_of_means) return std::move(std_of_means).take_error();
  Result<std::vector<float>> mean_of_means = owned->video_vae_src.statistic(VaeStatistic::MeanOfMeans);
  if (!mean_of_means) return std::move(mean_of_means).take_error();
  owned->encoder_std = std::move(std_of_means).value();
  owned->encoder_mean = std::move(mean_of_means).value();

  PipelineWeights weights;
  weights.joint = &owned->joint_source();
  weights.text_projection_file = &owned->text_projection;
  weights.video_connector = &owned->video_connector_src;
  weights.audio_connector = &owned->audio_connector_src;
  weights.upscaler = &owned->upscaler_src;
  weights.video_vae = &owned->video_vae_src;
  weights.audio_vae = &owned->audio_vae_src;
  weights.vocoder = &owned->vocoder_src;
  weights.encoder_std = owned->encoder_std;
  weights.encoder_mean = owned->encoder_mean;
  Ltx25PipelineRunner runner(context, std::move(dims), weights);
  runner.owned_ = std::move(owned);
  runner.files_ = files;  // Z-819 O1: what a released run re-opens at the next run's start
  return runner;
}

Result<PipelineResult> Ltx25PipelineRunner::run(const PipelineJob& job, const PipelineCallbacks& caller) {
  const Clock::time_point begun = Clock::now();
  // Z-819 O1 (Ruling 921): the previous run gave the transformer family's mapped views back at its denoise -> decode boundary;
  // this run re-opens them from the same checkpoints (a run pays the mappings, not the model load).
  if (owned_ && owned_->transformer_maps_released) {
    Result<Ltx25PipelineRunner> fresh = from_checkpoints(context_, dims_, *files_);
    if (!fresh) return std::move(fresh).take_error();
    owned_ = std::move(fresh.value().owned_);
    weights_ = fresh.value().weights_;
  }
  // The poll gauge (ZETHUS_POLL_GAUGE, poll_gauge.hpp) sits between the job and its callbacks when it is on, and writes its file when the run ends, however it
  // ends (it is declared first, so it is destroyed last: the model's free is inside what it times). Off, the job sees the callbacks it was given.
  host::PollGauge gauge;
  PipelineCallbacks callbacks = caller;
  if (gauge.active()) gauge.watch(callbacks);
  PipelineResult result;
  result.output_file = job.output_file;
  // Z-268: what the plugin holds, read where the run already stops to say what it is doing. The plugin's own bookkeeping: no vendor call, nothing
  // waited for. A plugin that does not count (Unsupported) gives no sample at all, never a zero in its place.
  const char* current_phase = "setup";
  std::uint32_t steps_done = 0;
  const auto sample_device = [&] {
    if (!callbacks.device_memory) return;
    Result<host::DeviceMemory> held = context_.device_memory();
    if (!held) return;
    DeviceMemorySample sample;
    sample.t_s = ms_between(begun, Clock::now()) / 1000.0;
    sample.phase = current_phase;
    sample.step = steps_done;
    sample.live_mb = static_cast<double>(held->live_bytes) / (1024.0 * 1024.0);
    sample.peak_mb = static_cast<double>(held->peak_bytes) / (1024.0 * 1024.0);
    callbacks.device_memory(sample);
  };
  const auto phase = [&](const char* name) {
    current_phase = name;
    if (callbacks.phase) callbacks.phase(name);
    sample_device();
  };
  // Every ask of the job's cancel predicate is named for the place it is made at (poll_site.hpp), for the poll gauge.
  const auto is_cancelled = [&callbacks](const char* site) {
    host::current_poll_site = site;
    return callbacks.cancelled && callbacks.cancelled();
  };
  const auto cancel_error = [] { return make_error(Errc::Cancelled, "the job was cancelled"); };
  // The predicate the components poll through: the forward (every block of a pass), the upscaler, the decoders and the vocoder (before every operation they
  // queue, host::PacedOps, and while their weights load, between the blocks of a tensor's read and copy to the device: ltx25_weight_load.hpp) all name their
  // own asks, since they call it through host::ask_cancel, which sets the place. A job with no cancel to ask hands them none: there is nothing to poll, and
  // their run-ahead bound (BlockOptions::run_ahead_ms and its kin) would drain the device only to read a flag.
  const JointCancelFn forward_cancel = [&is_cancelled] { return is_cancelled(host::current_poll_site); };
  const JointCancelFn* const component_cancel = callbacks.cancelled ? &forward_cancel : nullptr;
  // What a component that was cancelled says: the job's own cancel, whatever the component called it.
  const auto component_error = [&cancel_error](Error e) -> Error { return e.code == Errc::Cancelled ? cancel_error() : std::move(e); };
  double vram_peak_mb = 0.0;
  // `report` false: the reading goes into the peak the result carries and no event is published (the events stay at the phase boundaries).
  const auto sample_vram = [&](bool report = true) {
    Result<host::DeviceInfo> info = context_.info();
    if (info && info->total_memory_bytes > 0) {
      const std::uint64_t used = info->total_memory_bytes - std::min(info->free_memory_bytes, info->total_memory_bytes);
      const double mb = static_cast<double>(used) / (1024.0 * 1024.0);
      vram_peak_mb = std::max(vram_peak_mb, mb);
      if (report && callbacks.vram) callbacks.vram(mb);
    }
  };

  // ---- the job against the dims, before anything is created
  // Z-334: what becomes of the mux's input streams, read with the rest of what a job is refused for, so that a value that is not 1 or 0 costs nothing.
  const Result<bool> keep_streams = keep_job_streams();
  if (!keep_streams) return keep_streams.error();
  const std::uint32_t latent_channels = dims_.joint.video.in_channels;
  const std::uint32_t audio_channels = dims_.joint.audio.in_channels;
  if (weights_.joint == nullptr || weights_.text_projection_file == nullptr || weights_.video_connector == nullptr ||
      weights_.audio_connector == nullptr || weights_.upscaler == nullptr || weights_.video_vae == nullptr ||
      weights_.audio_vae == nullptr || weights_.vocoder == nullptr) {
    return make_error(Errc::InvalidArgument, "the pipeline runner was given an incomplete weight set");
  }
  if (job.text == nullptr) return make_error(Errc::InvalidArgument, "the job carries no staged text");
  if (job.stage_1_sigmas.size() < 2 || job.stage_2_sigmas.size() < 2) {
    return make_error(Errc::InvalidArgument, "a sigma schedule needs at least two values");
  }
  if (job.width == 0 || job.height == 0) {
    return make_error(Errc::InvalidArgument, "the job names no output size");
  }
  // The output size the phases run at: the requested size rounded up to a multiple of 64 on both
  // axes, as the reference pipeline rounds it (ltx2.py's spatial rounding), so a size the legacy
  // route accepts is not refused here. The media the job writes is the rounded size (job_latent_extent).
  if (job.frames == 0 || job.fps <= 0.0) return make_error(Errc::InvalidArgument, "the job names no frames or frame rate");
  if (dims_.upscaler.in_channels != latent_channels || dims_.video_decoder.latent_channels != latent_channels ||
      weights_.encoder_std.size() != latent_channels || weights_.encoder_mean.size() != latent_channels) {
    return make_error(Errc::InvalidArgument, "the components disagree on the video latent channel count");
  }
  if (dims_.audio_decoder.token_width() != audio_channels) {
    return make_error(Errc::InvalidArgument, "the audio decoder's token width is not the audio stream's channel count");
  }

  const VideoExtent latent_extent = job_latent_extent(job.width, job.height, job.frames);  // what check_decode_fits judged at the door
  const std::uint32_t latent_frames = latent_extent.frames;
  const std::uint32_t h2 = latent_extent.height, w2 = latent_extent.width;
  const std::uint32_t h1 = h2 / 2, w1 = w2 / 2;
  const std::uint32_t audio_frames = audio_latent_frames(job.frames, job.fps);
  const std::uint32_t video_tokens_1 = latent_frames * h1 * w1;
  const std::uint32_t video_tokens_2 = latent_frames * h2 * w2;
  // Z-384: a long clip's stage 2 runs once per sliding window, so the progress total scales by the
  // window count (the per-window step count is the stage's own; stage 1 stays whole).
  const std::uint32_t sliding_limit = sliding_window_limit_frames();
  const std::uint32_t sliding_window = sliding_window_frames_count();
  const std::uint32_t sliding_overlap = sliding_window_overlap_count();
  const bool sliding_partitioned =
      latent_frames > sliding_limit && sliding_window < latent_frames && sliding_window > sliding_overlap;
  const SlidingWindowPlan sliding_plan =
      sliding_partitioned ? plan_sliding_windows(latent_frames, sliding_window, sliding_overlap) : SlidingWindowPlan{};
  const std::uint32_t sliding_windows = sliding_partitioned ? sliding_plan.window_count : 1u;
  const std::uint32_t total_steps =
      static_cast<std::uint32_t>(job.stage_1_sigmas.size() - 1 + sliding_windows * (job.stage_2_sigmas.size() - 1));
  sample_vram();

  std::error_code fs_ec;
  std::filesystem::create_directories(job.work_dir, fs_ec);
  if (fs_ec) return make_error(Errc::Io, "cannot create the job's work directory '" + job.work_dir.string() + "'");

  // The pages of the checkpoint files the phases read are made ready by helper threads ahead of the readers: a job maps its files afresh, and the
  // first touch of each 4 KiB page of a fresh mapping is a fault the reading thread would wait out (the text head's 4.3 GB are a million of them).
  // The joint model tells its own source about the transformer's blocks. A hint: the reads return the same bytes whether or not the helpers got
  // there first, and ZETHUS_LTX_PREFAULT=0 turns it off.
  const std::unique_ptr<Prefaulter> prefaulter = make_prefaulter("ZETHUS_LTX_PREFAULT");
  if (prefaulter) prefault_tensors(*prefaulter, *weights_.text_projection_file, "text_embedding_projection.");
  weights_.video_connector->will_need();
  weights_.audio_connector->will_need();

  // ---- cold load: the joint transformer
  phase("cold_load");
  const Clock::time_point cold_begun = Clock::now();
  // The job's adapters ride beside the transformer's layers for the whole job: the wrapping source answers every read of weights from the
  // checkpoint's own and the adapters of each layer from the job's provider. The model keeps a pointer to its source, so the wrapper is declared
  // before it and outlives it.
  std::optional<AdaptedJointSource> adapted;
  JointModelWeightSource* joint_source = weights_.joint;
  if (job.adapters != nullptr) {
    adapted.emplace(*weights_.joint, *job.adapters);
    joint_source = &*adapted;
  }
  // The resident block bank (Z-188): the budget the job was given, in bytes. The bank fills during the first pass of the denoise, so the phase
  // boundaries' samples below do not see it; the stages' ends are sampled for the peak (not published) while it stands.
  BlockOptions model_options;
  model_options.resident_bank_bytes = static_cast<std::uint64_t>(job.resident_budget_mb) << 20;
  result.resident_budget_mb = job.resident_budget_mb;
  // The attention the job asked for. "auto" is the composition (SDPA): the family's stage latents are anchored byte-identical to it, and
  // a kernel that is right only to bf16 resolution would break the anchor. "flash" insists: the blocks refuse to exist when the backend
  // cannot (probe_flash_attn, an F32 activation, or a capture), never a silent fall back. An unknown name was refused by the IPC layer's
  // validation; this check keeps the pipeline honest on its own too.
  if (job.attention != "auto" && job.attention != "flash")
    return make_error(Errc::InvalidArgument, strf("ltx25 pipeline: unknown attention '%s' (auto or flash)", job.attention.c_str()));
  model_options.flash_attn = job.attention == "flash";
  result.attention_ran = model_options.flash_attn ? "flash" : "sdpa";
  ExitStamp exit_stamp(context_, callbacks);  // Z-267: destroyed after the model, so it can say what freeing the model cost
  // Z-351: the create asks the job's cancel before each layer, so a cancel in the cold load is seen there and not at the end of it; what the create
  // calls a cancel is the job's own, as for every component below.
  Result<Ltx25JointModel> model = Ltx25JointModel::create(context_, dims_.joint, job.activation, *joint_source, model_options, component_cancel);
  if (!model) return component_error(std::move(model).take_error());
  const ExitMark exit_mark(exit_stamp);  // destroyed before the model: the clock starts here
  result.timings.cold_load_ms = ms_between(cold_begun, Clock::now());
  sample_vram();
  if (is_cancelled("after the cold load")) return cancel_error();

  // ---- text encode: projection and connector of each stream
  phase("text_encode");
  const Clock::time_point text_begun = Clock::now();
  std::vector<float> video_context, audio_context;
  std::vector<float> neg_video_context, neg_audio_context;
  {
    // Z-488 leg 1: the phase's eight component calls are separated by an ask each, so a cancel that arrives while the text is being
    // encoded is read at the next gap instead of at the phase's end (the phase had ONE ask, the pipeline's own after it, and Cursor's
    // full cold-load gauge read 2,111.9 ms between two asks in it). A yes ends the job here, in this phase, as the job's own cancel.
    // Each stream's projection layer goes to the card from the mapped file as it is stored (bfloat16 in a bfloat16 file): no 3 GB float32 copy
    // of the video layer, and none of the audio's 1.5 GB, are formed and encoded again.
    Result<Ltx25TextProjection> video_projection = Ltx25TextProjection::create(
        context_, dims_.video_projection, job.activation, *weights_.text_projection_file, Stream::Video);
    if (!video_projection) return std::move(video_projection).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    Result<Ltx25TextProjection> audio_projection = Ltx25TextProjection::create(
        context_, dims_.audio_projection, job.activation, *weights_.text_projection_file, Stream::Audio);
    if (!audio_projection) return std::move(audio_projection).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    Result<ProjectionResult> video_features =
        video_projection->run(job.text->tokens, job.text->hidden, job.text->mask);
    if (!video_features) return std::move(video_features).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    Result<ProjectionResult> audio_features =
        audio_projection->run(job.text->tokens, job.text->hidden, job.text->mask);
    if (!audio_features) return std::move(audio_features).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    Result<Ltx25Connector> video_connector =
        Ltx25Connector::create(context_, dims_.video_connector, job.activation, *weights_.video_connector);
    if (!video_connector) return std::move(video_connector).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    Result<Ltx25Connector> audio_connector =
        Ltx25Connector::create(context_, dims_.audio_connector, job.activation, *weights_.audio_connector);
    if (!audio_connector) return std::move(audio_connector).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    ConnectorInputs video_in;
    video_in.tokens = job.text->tokens;
    video_in.features = video_features->features;
    video_in.mask = job.text->mask;
    Result<ConnectorResult> video_out = video_connector->run(video_in);
    if (!video_out) return std::move(video_out).take_error();
    if (is_cancelled("between the text encode's steps")) return cancel_error();
    ConnectorInputs audio_in;
    audio_in.tokens = job.text->tokens;
    audio_in.features = audio_features->features;
    audio_in.mask = job.text->mask;
    Result<ConnectorResult> audio_out = audio_connector->run(audio_in);
    if (!audio_out) return std::move(audio_out).take_error();
    video_context = std::move(video_out->out);
    audio_context = std::move(audio_out->out);

    if (job.negative_text && job.cfg > 1.0f) {
      Result<ProjectionResult> neg_video_features =
          video_projection->run(job.negative_text->tokens, job.negative_text->hidden, job.negative_text->mask);
      if (!neg_video_features) return std::move(neg_video_features).take_error();
      if (is_cancelled("between the text encode's steps")) return cancel_error();
      Result<ProjectionResult> neg_audio_features =
          audio_projection->run(job.negative_text->tokens, job.negative_text->hidden, job.negative_text->mask);
      if (!neg_audio_features) return std::move(neg_audio_features).take_error();
      if (is_cancelled("between the text encode's steps")) return cancel_error();
      ConnectorInputs neg_video_in;
      neg_video_in.tokens = job.negative_text->tokens;
      neg_video_in.features = neg_video_features->features;
      neg_video_in.mask = job.negative_text->mask;
      Result<ConnectorResult> neg_video_out = video_connector->run(neg_video_in);
      if (!neg_video_out) return std::move(neg_video_out).take_error();
      if (is_cancelled("between the text encode's steps")) return cancel_error();
      ConnectorInputs neg_audio_in;
      neg_audio_in.tokens = job.negative_text->tokens;
      neg_audio_in.features = neg_audio_features->features;
      neg_audio_in.mask = job.negative_text->mask;
      Result<ConnectorResult> neg_audio_out = audio_connector->run(neg_audio_in);
      if (!neg_audio_out) return std::move(neg_audio_out).take_error();
      neg_video_context = std::move(neg_video_out->out);
      neg_audio_context = std::move(neg_audio_out->out);
    }
  }
  result.timings.text_encode_ms = ms_between(text_begun, Clock::now());
  sample_vram();
  if (is_cancelled("after the text encode")) return cancel_error();

  // ---- denoise: the two joint passes and the upsample between them
  phase("denoise");
  const Clock::time_point denoise_begun = Clock::now();
  PipelineRng main_rng(static_cast<std::uint64_t>(job.seed));
  PipelineRng ancestral_rng(static_cast<std::uint64_t>(job.seed) + 10000u);
  const std::vector<float> positions_1 = video_token_positions(latent_frames, h1, w1, job.fps);
  const std::vector<float> positions_2 = video_token_positions(latent_frames, h2, w2, job.fps);
  const std::vector<float> positions_audio = audio_token_positions(audio_frames);

  const auto run_stage = [&](std::span<const float> sigmas, StepRule rule, std::span<const float> video_state,
                             std::span<const float> audio_state, std::span<const float> positions,
                             std::uint32_t video_tokens, std::uint32_t pass_no, std::uint32_t step_base)
      -> Result<JointSamplerResult> {
    JointStepContext step_context;
    step_context.video_tokens = video_tokens;
    step_context.video_context_tokens = job.text->tokens;
    step_context.video_positions = positions;
    step_context.video_context = video_context;
    step_context.audio_tokens = audio_frames;
    step_context.audio_context_tokens = job.text->tokens;
    step_context.audio_positions = positions_audio;
    step_context.audio_context = audio_context;
    step_context.has_negative = (job.negative_text != nullptr && job.cfg > 1.0f);
    step_context.cfg = job.cfg;
    step_context.negative_context_tokens = job.negative_text ? job.negative_text->tokens : 0;
    step_context.negative_video_context = neg_video_context;
    step_context.negative_audio_context = neg_audio_context;
    JointSamplerCallbacks sampler_callbacks;
    // The job's cancel predicate is polled inside the forward as well as between steps, so a
    // cancel lands within a stage of the block that is running when it arrives.
    sampler_callbacks.velocity = joint_model_velocity(*model, step_context, {}, component_cancel);
    sampler_callbacks.noise = [&ancestral_rng](const StepInfo&, std::span<float> video, std::span<float> audio) {
      ancestral_rng.fill_gaussian(video);
      ancestral_rng.fill_gaussian(audio);
      return Status{};
    };
    sampler_callbacks.cancel = [&is_cancelled](const StepInfo&) { return is_cancelled("between the sampler's steps"); };
    sampler_callbacks.progress = [&callbacks, &steps_done, &sample_device, total_steps, pass_no, step_base](const StepInfo& info,
                                                                                                         double seconds, double) {
      steps_done = step_base + info.index + 1;
      if (callbacks.step) callbacks.step(steps_done, total_steps, pass_no, seconds);
      sample_device();
    };
    SamplerPass pass;
    pass.sigmas = sigmas;
    pass.rule = rule;
    JointSamplerInputs inputs;
    inputs.video = JointLane{Layout{video_tokens, latent_channels}, video_state, {}, {}};
    inputs.audio = JointLane{Layout{audio_frames, audio_channels}, audio_state, {}, {}};
    return run_joint_sampler(pass, inputs, sampler_callbacks);
  };
  // The resident bank at the end of a stage: its size goes into the result, and the device is sampled for the peak while it stands.
  const auto note_bank = [&] {
    sample_vram(false);
    result.blocks_resident = std::max(result.blocks_resident, model->bank_blocks());
    result.vram_resident_blocks_mb =
        std::max(result.vram_resident_blocks_mb, static_cast<double>(model->bank_bytes()) / (1024.0 * 1024.0));
  };
  const auto noised_state = [&main_rng](const Layout& layout, std::span<const float> clean, float scale) {
    std::vector<float> noise(layout.size());
    main_rng.fill_gaussian(noise);
    std::vector<float> state(layout.size());
    (void)add_noise(layout, noise, clean, {}, scale, state);
    return state;
  };

  // Stage 1: pure noise at half resolution, or schedule started part-way from clean base if denoising_strength < 1.0F
  std::span<const float> stage_1_sigmas = job.stage_1_sigmas;
  std::uint32_t step_offset = 0;
  float s1_scale = 1.0F;
  if (job.denoising_strength < 1.0F && stage_1_sigmas.size() > 1) {
    const std::uint32_t total_s1 = static_cast<std::uint32_t>(stage_1_sigmas.size() - 1);
    const std::uint32_t skip = static_cast<std::uint32_t>(std::round(total_s1 * (1.0F - job.denoising_strength)));
    step_offset = std::min(skip, total_s1 > 0 ? total_s1 - 1 : 0);
    stage_1_sigmas = stage_1_sigmas.subspan(step_offset);
    s1_scale = stage_1_sigmas.front();
  }
  const std::vector<float> video_state_1 = noised_state(Layout{video_tokens_1, latent_channels}, {}, s1_scale);
  const std::vector<float> audio_state_1 = noised_state(Layout{audio_frames, audio_channels}, {}, s1_scale);
  Result<JointSamplerResult> stage_1 =
      run_stage(stage_1_sigmas, StepRule::EulerAncestral, video_state_1, audio_state_1, positions_1, video_tokens_1,
                1, step_offset);
  if (!stage_1) return std::move(stage_1).take_error();
  note_bank();
  {
    const std::filesystem::path file = job.work_dir / "latent_stage1.safetensors";
    if (Status s = write_latent_file(file, stage_1->video_latent, latent_frames, h1, w1, latent_channels); !s.ok()) {
      return std::move(s).take_error();
    }
    result.latent_frames.push_back(file);
    if (callbacks.latent_frame) {
      callbacks.latent_frame(file, static_cast<std::uint32_t>(job.stage_1_sigmas.size() - 1));
    }
  }
  if (is_cancelled("after the first stage")) return cancel_error();

  // The upsample between the stages, wrapped in the encoder's per-channel statistics.
  std::vector<float> upscaled = stage_1->video_latent;
  un_normalise(upscaled, weights_.encoder_std, weights_.encoder_mean);
  std::optional<std::vector<float>> upscaled_out;
  {
    Result<LatentUpscaler> upscaler =
        LatentUpscaler::create(context_, dims_.upscaler, job.activation, *weights_.upscaler, component_cancel);
    if (!upscaler) return component_error(std::move(upscaler).take_error());
    Result<std::vector<float>> ran = upscaler->run(upscaled, UpscalerGrid{latent_frames, h1, w1}, component_cancel);
    if (!ran) return component_error(std::move(ran).take_error());
    upscaled_out = std::move(ran).value();
  }
  normalise(*upscaled_out, weights_.encoder_std, weights_.encoder_mean);
  if (upscaled_out->size() != static_cast<std::size_t>(video_tokens_2) * latent_channels) {
    return make_error(Errc::InvalidArgument, "the upscaler's output does not match the stage-2 latent grid");
  }

  // Stage 2: the upsampled latent and the carried-over audio, each re-noised at the first sigma.
  // Z-384: a long clip runs stage 2 once per sliding window (the reference's own long-video shape,
  // wgp.py:13721). Window 0 is noised from the upsampled latent as a whole run's is; every later
  // window's overlap head is anchored on the accumulated latent's blended tail (the continuation
  // anchor), the window denoises on its own positions with the time axis shifted to its place, the
  // seam is measured with Z-319's rel_l2 instrument before the blend, and the blend (a raised-cosine
  // ramp across the overlap) stitches the window into the accumulated latent. The facts ride the
  // result; the receipt's "sliding_window" carries them (the Z-371 pattern).
  const float stage_2_scale = job.stage_2_sigmas.front();
  const std::uint32_t stage_2_steps = static_cast<std::uint32_t>(job.stage_2_sigmas.size() - 1);
  const std::uint32_t stage_2_step_base = static_cast<std::uint32_t>(job.stage_1_sigmas.size() - 1);
  const std::size_t frame_floats_2 = static_cast<std::size_t>(h2) * w2 * latent_channels;
  Result<JointSamplerResult> stage_2 = JointSamplerResult{};
  if (!sliding_partitioned) {
    const std::vector<float> video_state_2 =
        noised_state(Layout{video_tokens_2, latent_channels}, *upscaled_out, stage_2_scale);
    const std::vector<float> audio_state_2 =
        noised_state(Layout{audio_frames, audio_channels}, stage_1->audio_latent, stage_2_scale);
    stage_2 = run_stage(job.stage_2_sigmas, StepRule::Euler, video_state_2, audio_state_2, positions_2, video_tokens_2,
                        2, stage_2_step_base);
    if (!stage_2) return std::move(stage_2).take_error();
    result.sliding_window = SlidingWindowFacts{false, job.frames, latent_frames, latent_frames, 0u, latent_frames,
                                               1u, 0.0};
  } else {
    JointSamplerResult acc;
    acc.video_latent.assign(static_cast<std::size_t>(video_tokens_2) * latent_channels, 0.0F);
    acc.audio_latent.assign(static_cast<std::size_t>(audio_frames) * audio_channels, 0.0F);
    double worst_seam = 0.0;
    for (const SlidingWindowSlice& win : sliding_plan.windows) {
      const std::uint32_t lw = win.length;
      const std::uint32_t tokens_w = lw * h2 * w2;
      // the window's clean video content: the upsampled latent's frames; a later window's overlap head is the
      // accumulated latent's blended tail (the continuation anchor), so the two windows' seam starts close.
      std::vector<float> clean_w(static_cast<std::size_t>(tokens_w) * latent_channels);
      for (std::uint32_t f = 0; f < lw; ++f) {
        const std::size_t src = static_cast<std::size_t>(win.start + f) * frame_floats_2;
        std::copy_n(upscaled_out->begin() + static_cast<std::ptrdiff_t>(src), frame_floats_2,
                    clean_w.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(f) * frame_floats_2));
      }
      if (win.overlap_frames > 0u) {
        const std::size_t anchor_floats = static_cast<std::size_t>(win.overlap_frames) * frame_floats_2;
        const std::size_t acc_tail = (static_cast<std::size_t>(win.start) * frame_floats_2) - anchor_floats;
        std::copy_n(acc.video_latent.begin() + static_cast<std::ptrdiff_t>(acc_tail),
                    static_cast<std::ptrdiff_t>(anchor_floats), clean_w.begin());
      }
      const std::vector<float> video_state_2 = noised_state(Layout{tokens_w, latent_channels}, clean_w, stage_2_scale);
      // the audio lane stays whole: the joint model's audio path is sized by the full extent (its
      // tokens do not slice with the video's windows), and audio is the small stream. Every window
      // denoises the same whole audio state and the last window's answer is the run's audio.
      const std::vector<float> audio_state_2 =
          noised_state(Layout{audio_frames, audio_channels}, stage_1->audio_latent, stage_2_scale);
      // the window's positions: the same function over the window's frames, with the time axis carried to
      // the window's place (the clamp in the formula is inactive from the second latent frame on, so the
      // shift is exact; the first window is the whole run's own head and needs no shift).
      std::vector<float> positions_w = video_token_positions(lw, h2, w2, job.fps);
      if (win.start > 0u) {
        const double shift = static_cast<double>(win.start) * 8.0 / static_cast<double>(job.fps);
        for (std::size_t t = 0; t < tokens_w; ++t) {
          positions_w[(0 * tokens_w + t) * 2 + 0] += static_cast<float>(shift);
          positions_w[(0 * tokens_w + t) * 2 + 1] += static_cast<float>(shift);
        }
      }
      Result<JointSamplerResult> ran = run_stage(job.stage_2_sigmas, StepRule::Euler, video_state_2, audio_state_2,
                                                 positions_w, tokens_w, 2, stage_2_step_base + win.index * stage_2_steps);
      if (!ran) return std::move(ran).take_error();
      acc.audio_latent = ran->audio_latent;  // the audio is whole in every window; the last answer is the run's
      // the seam, measured before the blend: the accumulated latent's overlap tail against the window's
      // denoised head, in Z-319's instrument. The blend (raised cosine) stitches the window in.
      if (win.overlap_frames > 0u) {
        const std::size_t seam_floats = static_cast<std::size_t>(win.overlap_frames) * frame_floats_2;
        const std::size_t acc_tail = (static_cast<std::size_t>(win.start) * frame_floats_2) - seam_floats;
        worst_seam = std::max(worst_seam, seam_rel_l2(
            std::span<const float>(acc.video_latent).subspan(acc_tail, seam_floats),
            std::span<const float>(ran->video_latent).subspan(0, seam_floats)));
        for (std::uint32_t f = 0; f < win.overlap_frames; ++f) {
          const std::size_t dst = (static_cast<std::size_t>(win.start) + f) * frame_floats_2;
          const std::size_t src = static_cast<std::size_t>(f) * frame_floats_2;
          blend_overlap(std::span<const float>(acc.video_latent).subspan(dst, frame_floats_2),
                        std::span<const float>(ran->video_latent).subspan(src, frame_floats_2),
                        std::span<float>(acc.video_latent).subspan(dst, frame_floats_2));
        }
      }
      // stitch the window's new frames (window 0: everything)
      const std::uint32_t new_start = win.start + win.overlap_frames;
      for (std::uint32_t f = win.overlap_frames; f < lw; ++f) {
        const std::size_t dst = static_cast<std::size_t>(new_start + (f - win.overlap_frames)) * frame_floats_2;
        std::copy_n(ran->video_latent.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(f) * frame_floats_2),
                    frame_floats_2, acc.video_latent.begin() + static_cast<std::ptrdiff_t>(dst));
      }
    }
    worst_seam = worst_seam > 1.0 ? 1.0 : worst_seam;
    result.sliding_window = SlidingWindowFacts{true, job.frames, latent_frames, sliding_plan.window,
                                               sliding_plan.overlap, sliding_plan.stride,
                                               sliding_plan.window_count, worst_seam};
    *stage_2 = std::move(acc);
  }
  // the last pass is done: the resident bank is given back before the decodes, which need the card (the model runs no more passes)
  note_bank();
  model->release_bank();
  // and so are the Q6_K caches (Z-268): the model is this job's and decodes nothing more, but the arenas of a GGUF checkpoint's cache stood through the
  // decodes until the model went out of scope after them, in the memory the video decode asks for. The frees are those the model's destructor
  // would have made, made earlier; a cancel after this point has that many fewer to make. A checkpoint with no Q6_K layer has an empty cache: no-op.
  if (release_q6k_before_decode()) model->release_q6k_cache();
  // and the scratch (Z-320): the buffers stage 2 sized by its tokens (several GB at a long clip: the 25,376 video tokens of 832x512 at 481 frames) are
  // not read again either, and stood through the decodes, which ask for the card's memory, until the model went out of scope. The same frees, made
  // earlier; a cancel after this point has that many fewer to make.
  if (release_scratch_before_decode()) model->release_scratch();
  // Z-819 O1 (Ruling 921): the boundary release returns gated for the bisect, so one run names its half: ZETHUS_Q6K_MAP_RELEASE
  // "transformer" = the transformer's own source and file, "connectors" = the projection and the two connectors, "all" = both
  // halves. Unset keeps the call parked (the shipped state; the red's cause is not named yet - the real-checkpoint Q6_K GPU run
  // died inside this window with the call live, and the run 2 reopen is the other suspect the same gate can reach).
  static const std::string map_release = [] {
    const char* text = std::getenv("ZETHUS_Q6K_MAP_RELEASE");
    return text != nullptr ? std::string(text) : std::string();
  }();
  if (owned_) {
    if (map_release == "transformer" || map_release == "all") owned_->release_transformer_source();
    owned_->release_connector_maps();
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }
  {
    const std::filesystem::path file = job.work_dir / "latent_stage2.safetensors";
    if (Status s = write_latent_file(file, stage_2->video_latent, latent_frames, h2, w2, latent_channels); !s.ok()) {
      return std::move(s).take_error();
    }
    result.latent_frames.push_back(file);
    if (callbacks.latent_frame) callbacks.latent_frame(file, total_steps);
  }
  result.timings.denoise_ms = ms_between(denoise_begun, Clock::now());
  sample_vram();
  if (is_cancelled("after the denoise")) return cancel_error();

  // ---- video decode
  phase("vae_decode");
  const Clock::time_point video_begun = Clock::now();
  std::optional<VideoDecodeResult> decoded;
  {
    Result<VideoDecoder> decoder = VideoDecoder::create(context_, dims_.video_decoder, job.activation, *weights_.video_vae, component_cancel);
    if (!decoder) return component_error(std::move(decoder).take_error());
    VideoDecodeOptions decode_options;
    decode_options.cancel = component_cancel;
    decode_options.export_u8 = true;  // Z-820 O5: GPU fused clamp + u8 RGB export (4x smaller PCIe D2H transfer)
    // Z-319: the whole decode when it fits (every pair that ran before this change, bit for bit), a tiled one when it does not.
    // Z-820 O4: the ceiling is the device's own tier (decode_tile_peak_bytes), not the 24 GB standing line: an 8/12/16 GB card
    // tiles as soon as the whole decode cannot fit it, and the 24 GB card keeps every choice it ever made (its tier fraction sits
    // above the standing line, so the min is the standing line). The door (check_decode_fits) still judges at the standing line.
    const Result<host::DeviceInfo> tier_info = context_.info();
    const std::uint64_t tile_peak_limit = decode_tile_peak_bytes(tier_info ? tier_info->total_memory_bytes : 0ull);
    DecodeChoice decode_choice;
    if (decode_tiled_enabled()) {
      decode_choice = plan_tiled_decode(decoder->plan(), latent_extent, kDecodeTileOverlap, tile_peak_limit);
    } else if (!check_decode_geometry(decoder->plan(), latent_extent).ok()) {
      decode_choice = plan_tiled_decode(decoder->plan(), latent_extent, kDecodeTileOverlap, tile_peak_limit);
    }
    Result<VideoDecodeResult> ran = decode_choice.tiling
                                         ? decoder->decode_tiled(stage_2->video_latent, latent_extent, *decode_choice.tiling, decode_options)
                                         : decoder->decode(stage_2->video_latent, latent_extent, decode_options);
    if (!ran) return component_error(std::move(ran).take_error());
    decoded = std::move(ran).value();
    result.decode_tiling = describe_decode_tiling(decode_choice, latent_extent);  // Z-371: what was just done, for the log and the finished event
  }
  result.timings.vae_decode_ms = ms_between(video_begun, Clock::now());
  result.frames_out = decoded->extent.frames;
  result.width_out = decoded->extent.width;
  result.height_out = decoded->extent.height;
  if (is_cancelled("after the video decode")) return cancel_error();

  // ---- audio decode and the vocoder
  phase("audio_vocoder");
  const Clock::time_point audio_begun = Clock::now();
  std::optional<VocoderResult> waveform;
  {
    Result<AudioDecoder> decoder = AudioDecoder::create(context_, dims_.audio_decoder, job.activation, *weights_.audio_vae, component_cancel);
    if (!decoder) return component_error(std::move(decoder).take_error());
    AudioDecodeOptions audio_options;
    audio_options.cancel = component_cancel;
    Result<AudioDecodeResult> mel = decoder->decode(stage_2->audio_latent, audio_frames, audio_options);
    if (!mel) return component_error(std::move(mel).take_error());
    Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(context_, dims_.vocoder, job.activation, *weights_.vocoder, component_cancel);
    if (!vocoder) return component_error(std::move(vocoder).take_error());
    Result<VocoderResult> ran = vocoder->run(mel->spectrogram, mel->extent.frames, false, component_cancel);
    if (!ran) return component_error(std::move(ran).take_error());
    waveform = std::move(ran).value();
  }
  result.timings.audio_vocoder_ms = ms_between(audio_begun, Clock::now());
  result.audio_samples = waveform->samples;
  sample_vram();
  if (is_cancelled("after the audio decode and the vocoder")) return cancel_error();

  // ---- export: raw streams and the mux
  phase("export");
  const Clock::time_point export_begun = Clock::now();
  {
    const std::uint32_t pixel_channels = dims_.video_decoder.pixel_channels;
    if (pixel_channels != 3) {
      return make_error(Errc::Unsupported, "the mux writes RGB frames; the decoder produced " +
                                               std::to_string(pixel_channels) + " channels");
    }
    std::vector<std::uint8_t> rgb;
    std::size_t non_finite = 0;
    if (!decoded->pixels_u8.empty()) {
      // Z-820 O5 fast path: GPU fused clamp + u8 RGB kernel already executed on device,
      // non-finite count reduced atomically on GPU, 4x smaller PCIe transfer completed.
      rgb = std::move(decoded->pixels_u8);
      non_finite = decoded->non_finite_pixels;
    } else {
      rgb.resize(decoded->pixels.size());
      // Z-480: a poll per frame, structured as an outer loop over frames and an inner one over that frame's pixels, so the check is
      // once per frame and the hot loop carries no division (Argon, msg-281: a modulo by a run-time value on each of ~921 million
      // pixels costs a few seconds at 721 frames, and every clip pays it). The A1d gauge read this span as part of a 7,212 ms
      // stretch between the vocoder's poll and the mux's, over the 5 s a job above 241 frames may go.
      //
      // The frame count comes from the decoder's extent and the pixel count from its buffer; if they ever disagree the ceiling
      // division rounds up, so no pixel is left over and there is no second tail path to drift from this one - at worst the loop
      // polls slightly more often than once per frame, which is the safe direction.
      const std::size_t pixel_count = rgb.size();
      const std::size_t frame_count = std::max<std::size_t>(decoded->extent.frames, 1);
      const std::size_t per_frame = pixel_count == 0 ? 1 : (pixel_count + frame_count - 1) / frame_count;   // ceil: no pixel left over
      for (std::size_t start = 0; start < pixel_count; start += per_frame) {
        if (is_cancelled("while the export converts the video frames")) return cancel_error();
        const std::size_t end = std::min(start + per_frame, pixel_count);
        for (std::size_t at = start; at < end; ++at) {
          const float v = decoded->pixels[at];
          if (!std::isfinite(v)) ++non_finite;
          const float scaled = std::clamp((v + 1.0F) * 127.5F, 0.0F, 255.0F);
          rgb[at] = static_cast<std::uint8_t>(std::isfinite(scaled) ? scaled : 0.0F);
        }
      }
    }
    if (non_finite != 0) {
      return make_error(Errc::InvalidArgument, "the decoded video holds " + std::to_string(non_finite) +
                                                   " non-finite pixels; refusing to export it");
    }
    std::vector<std::int16_t> pcm(waveform->waveform.size());
    std::size_t bad_samples = 0;
    // Z-480: the same per-sample check as the video's, polled every `kExportPollSamples` samples. The audio side is small at
    // this shape (751 latent frames), so the poll is cheap and the real time is in the writes below.
    for (std::size_t i = 0; i < pcm.size(); ++i) {
      if (i % kExportPollSamples == 0 && is_cancelled("while the export converts the audio samples")) return cancel_error();
      const float v = waveform->waveform[i];
      if (!std::isfinite(v)) ++bad_samples;
      pcm[i] = static_cast<std::int16_t>(std::clamp(v, -1.0F, 1.0F) * 32767.0F);
    }
    if (bad_samples != 0) {
      return make_error(Errc::InvalidArgument, "the vocoder's waveform holds " + std::to_string(bad_samples) +
                                                   " non-finite samples; refusing to export it");
    }
    const std::filesystem::path frames_file = job.work_dir / "frames.rgb24";
    const std::filesystem::path audio_file = job.work_dir / "audio.s16le";
    // Z-480: the writes are chunked and polled, because one 921 MB `write_file` at this disk's speed can be 4 to 7 s on its own -
    // polling only between the four statements would have left the stretch near the bound. A cancel mid-write leaves a partial
    // stream, which no caller may take for media, so it goes (the same rule as the mux's half an MP4 at line 1209); a job the
    // owner cancelled wants neither stream, so both go unless ZETHUS_KEEP_JOB_FRAMES=1.
    const auto remove_partial = [](const std::filesystem::path& path) {
      std::error_code ignored;
      return std::filesystem::remove(path, ignored);
    };
    const auto write_chunked = [&](const std::filesystem::path& path, const void* data, std::size_t bytes,
                                   const char* site) -> Status {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      if (!out) return make_error(Errc::Io, "cannot open '" + path.string() + "' for writing");
      // a cancel or a failed write removes this stream's partial, unless ZETHUS_KEEP_JOB_FRAMES=1 asked for the streams to be
      // kept: the flag means the same thing here as it does for the mux's success path, and a writer that ignored it would
      // delete a file the operator asked to keep.
      const auto drop = [&](const std::filesystem::path& at) {
        if (!keep_streams.value()) remove_partial(at);
      };
      const auto* bytes_at = static_cast<const char*>(data);
      for (std::size_t at = 0; at < bytes; at += kExportWriteChunkBytes) {
        // the job's own cancel; Result<Error> is implicit, so the lambda's Status return type takes it directly
        if (is_cancelled(site)) {
          out.close();
          drop(path);
          return make_error(Errc::Cancelled, "cancelled");
        }
        const std::size_t piece = std::min<std::size_t>(kExportWriteChunkBytes, bytes - at);
        out.write(bytes_at + static_cast<std::ptrdiff_t>(at), static_cast<std::streamsize>(piece));
        if (!out) {
          out.close();
          drop(path);
          return make_error(Errc::Io, "writing '" + path.string() + "' failed");
        }
      }
      out.flush();
      if (!out) {
        out.close();
        drop(path);
        return make_error(Errc::Io, "writing '" + path.string() + "' failed");
      }
      return {};
    };
    if (Status s = write_chunked(frames_file, rgb.data(), rgb.size(), "while the export writes the video stream"); !s.ok()) {
      Error ended = std::move(s).take_error();
      if (ended.code == Errc::Cancelled && !keep_streams.value()) remove_partial(audio_file);
      return component_error(std::move(ended));
    }
    if (Status s = write_chunked(audio_file, pcm.data(), pcm.size() * sizeof(std::int16_t), "while the export writes the audio stream");
        !s.ok()) {
      Error ended = std::move(s).take_error();
      if (ended.code == Errc::Cancelled && !keep_streams.value()) remove_partial(frames_file);
      return component_error(std::move(ended));
    }
    std::string fps_text;
    if (job.fps == std::trunc(job.fps)) {
      fps_text = std::to_string(static_cast<std::int64_t>(job.fps));
    } else {
      fps_text = strf("%.3f", job.fps);
    }
    const std::vector<std::string> args{
        "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", std::to_string(result.width_out) + "x" + std::to_string(result.height_out),
        "-r", fps_text, "-i", frames_file.string(),
        "-f", "s16le", "-ar", std::to_string(waveform->sample_rate), "-ac", "2", "-i", audio_file.string(),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", job.output_file.string()};
    // Z-350: the mux is waited for in slices that ask the job's cancel (named for the place, for the poll gauge), and it ends at a bound drawn from the size of the
    // streams it reads, so a cancel during the mux of a 721-frame clip reaches it within a slice and a wedged ffmpeg ends the job instead of holding it. A mux that
    // was stopped has left half an MP4, which no caller may take for a result, so it goes; a job the owner cancelled has no use for its streams either (about a
    // gigabyte at 721 frames), so they go with it unless ZETHUS_KEEP_JOB_FRAMES=1. A mux that was only too slow keeps them, as a failed one does.
    const std::function<bool()> mux_cancel = [&is_cancelled] { return is_cancelled("while the mux waits for ffmpeg"); };
    const std::chrono::milliseconds mux_limit =
        job.mux_limit.count() > 0 ? job.mux_limit : mux_time_limit(rgb.size() + pcm.size() * sizeof(std::int16_t));
    if (Status s = run_mux_program(job.ffmpeg, args, callbacks.cancelled ? &mux_cancel : nullptr, mux_limit); !s.ok()) {
      Error ended = std::move(s).take_error();
      const auto remove_quietly = [](const std::filesystem::path& path) {
        std::error_code ignored;
        return std::filesystem::remove(path, ignored);
      };
      if (ended.code == Errc::Cancelled || ended.code == Errc::LimitExceeded) remove_quietly(job.output_file);
      if (ended.code == Errc::Cancelled && !keep_streams.value()) {
        remove_quietly(frames_file);
        remove_quietly(audio_file);
      }
      return component_error(std::move(ended));
    }
    std::error_code size_ec;
    const std::uint64_t size = std::filesystem::file_size(job.output_file, size_ec);
    if (size_ec) return make_error(Errc::Io, "the mux wrote no file at '" + job.output_file.string() + "'");
    result.file_size_bytes = size;
    // Z-334: the MP4 is made and has a size, so the two streams the mux read have done their work. They are the biggest files a job leaves (the first is
    // frames x height x width x 3 bytes: 768 MB, 732 MiB, at 601 frames of 832x512), nothing reads them again, and they go unless ZETHUS_KEEP_JOB_FRAMES=1. A mux that
    // failed returned above and left them: a failed export is read from them. A file that cannot be removed stays where it is and is not counted: the video
    // is made, and the job is not failed for a stream it could not tidy.
    if (!keep_streams.value()) {
      std::error_code frames_ec;
      std::error_code audio_ec;
      const bool frames_gone = std::filesystem::remove(frames_file, frames_ec) && !frames_ec;
      const bool audio_gone = std::filesystem::remove(audio_file, audio_ec) && !audio_ec;
      if (frames_gone) result.raw_streams_freed_bytes += rgb.size();
      if (audio_gone) result.raw_streams_freed_bytes += pcm.size() * sizeof(std::int16_t);
    }
  }
  result.timings.export_ms = ms_between(export_begun, Clock::now());

  result.timings.total_ms = ms_between(begun, Clock::now());
  result.vram_dedicated_peak_mb = vram_peak_mb;
  phase("end_to_end");
  return result;
}

Status check_picture_latents(const char* what, std::size_t index, double strength, std::span<const float> stage_1, std::span<const float> stage_2,
                             std::uint64_t stage_1_values, std::uint64_t stage_2_values) {
  if (!std::isfinite(strength) || strength < 0.0 || strength > 1.0) {
    return make_error(Errc::InvalidArgument, strf("%s %zu has strength %g, which is not in [0, 1]", what, index, strength));
  }
  const struct {
    const char* name;
    std::span<const float> values;
    std::uint64_t want;
  } stages[] = {{"stage-1", stage_1, stage_1_values}, {"stage-2", stage_2, stage_2_values}};
  for (const auto& stage : stages) {
    if (stage.values.size() != stage.want) {
      return make_error(Errc::InvalidArgument, strf("%s %zu's %s latent has %zu values, and its grid holds %llu", what, index, stage.name, stage.values.size(),
                                                    static_cast<unsigned long long>(stage.want)));
    }
    for (const float v : stage.values) {
      if (!std::isfinite(v)) return make_error(Errc::InvalidArgument, strf("%s %zu's %s latent holds a value that is not finite", what, index, stage.name));
    }
  }
  return {};
}


Result<StagedPicture> read_staged_picture(const std::filesystem::path& path, std::uint32_t channels, std::uint32_t height, std::uint32_t width) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsFile& file = *opened;
  const auto read_stage = [&](const char* name, std::uint32_t h, std::uint32_t w) -> Result<std::vector<float>> {
    const TensorInfo* tensor = file.index().find(name);
    if (tensor == nullptr) return make_error(Errc::NotFound, strf("the staged picture '%s' holds no '%s' tensor", path.string().c_str(), name));
    if (tensor->dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("the staged picture's '%s' must be float32, not %s", name, std::string(dtype_name(tensor->dtype)).c_str()));
    }
    // [1, channels, 1, h, w], or the same without the batch axis
    const bool batched = tensor->rank == 5 && tensor->dims[0] == 1;
    if (tensor->rank != 4 && !batched) {
      return make_error(Errc::InvalidArgument, strf("the staged picture's '%s' must be [1, %u, 1, %u, %u] (the batch axis may be left out), not a tensor of %u axes",
                                                    name, channels, h, w, static_cast<unsigned>(tensor->rank)));
    }
    const std::size_t first = batched ? 1 : 0;
    if (tensor->dims[first] != channels || tensor->dims[first + 1] != 1 || tensor->dims[first + 2] != h || tensor->dims[first + 3] != w) {
      return make_error(Errc::InvalidArgument, strf("the staged picture's '%s' is [%llu, %llu, %llu, %llu] (channels, frames, height, width) and this job's grid is [%u, 1, %u, %u]",
                                                    name, static_cast<unsigned long long>(tensor->dims[first]), static_cast<unsigned long long>(tensor->dims[first + 1]),
                                                    static_cast<unsigned long long>(tensor->dims[first + 2]), static_cast<unsigned long long>(tensor->dims[first + 3]),
                                                    channels, h, w));
    }
    Result<std::span<const std::byte>> raw = file.tensor_bytes(*tensor);
    if (!raw) return std::move(raw).take_error();
    const std::size_t grid = static_cast<std::size_t>(h) * w;
    if (raw->size() != grid * channels * sizeof(float)) return make_error(Errc::InvalidArgument, strf("the staged picture's '%s' is not the size its shape says", name));
    std::vector<float> tokens(grid * channels);
    std::vector<float> channel_first(grid * channels);
    std::memcpy(channel_first.data(), raw->data(), raw->size());
    for (std::size_t c = 0; c < channels; ++c) {
      for (std::size_t p = 0; p < grid; ++p) {
        const float v = channel_first[c * grid + p];
        if (!std::isfinite(v)) return make_error(Errc::InvalidArgument, strf("the staged picture's '%s' holds a value that is not finite", name));
        tokens[p * channels + c] = v;
      }
    }
    return tokens;
  };
  StagedPicture out;
  Result<std::vector<float>> first = read_stage("stage_1", height / 2, width / 2);
  if (!first) return std::move(first).take_error();
  out.stage_1 = std::move(first).value();
  Result<std::vector<float>> second = read_stage("stage_2", height, width);
  if (!second) return std::move(second).take_error();
  out.stage_2 = std::move(second).value();
  return out;
}


FrameCondition first_frame_condition(const StagedPicture& picture, double denoising_strength) {
  FrameCondition condition;
  condition.latent_frame = 0;
  condition.strength = denoising_strength == 0.0 ? 1.0 : denoising_strength;
  condition.stage_1 = picture.stage_1;
  condition.stage_2 = picture.stage_2;
  return condition;
}


KeyframeCondition last_frame_condition(const StagedPicture& picture, std::uint32_t frames, double denoising_strength) {
  KeyframeCondition guide;
  guide.pixel_frame = frames == 0 ? 0 : frames - 1;
  guide.strength = denoising_strength == 0.0 ? 1.0 : denoising_strength;
  guide.stage_1 = picture.stage_1;
  guide.stage_2 = picture.stage_2;
  return guide;
}


Status check_frame_conditions(std::span<const FrameCondition> conditions, std::uint32_t latent_frames, std::uint32_t height, std::uint32_t width,
                              std::uint32_t channels) {
  const std::uint64_t stage_2_values = static_cast<std::uint64_t>(height) * width * channels;
  const std::uint64_t stage_1_values = static_cast<std::uint64_t>(height / 2) * (width / 2) * channels;
  for (std::size_t i = 0; i < conditions.size(); ++i) {
    const FrameCondition& c = conditions[i];
    if (c.latent_frame >= latent_frames) {
      return make_error(Errc::InvalidArgument, strf("picture %zu is held at latent frame %u, and the clip has %u latent frames", i, c.latent_frame, latent_frames));
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (conditions[j].latent_frame == c.latent_frame) {
        return make_error(Errc::InvalidArgument, strf("pictures %zu and %zu are both held at latent frame %u", j, i, c.latent_frame));
      }
    }
    if (Status fits = check_picture_latents("picture", i, c.strength, c.stage_1, c.stage_2, stage_1_values, stage_2_values); !fits.ok()) return fits;
  }
  return {};
}


Status check_keyframe_conditions(std::span<const KeyframeCondition> keyframes, std::uint32_t frames, std::uint32_t height, std::uint32_t width,
                                 std::uint32_t channels) {
  const std::uint64_t stage_2_values = static_cast<std::uint64_t>(height) * width * channels;
  const std::uint64_t stage_1_values = static_cast<std::uint64_t>(height / 2) * (width / 2) * channels;
  for (std::size_t i = 0; i < keyframes.size(); ++i) {
    const KeyframeCondition& k = keyframes[i];
    if (k.pixel_frame >= frames) {
      return make_error(Errc::InvalidArgument, strf("keyframe %zu sits at pixel frame %u, and the clip has %u frames", i, k.pixel_frame, frames));
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (keyframes[j].pixel_frame == k.pixel_frame) {
        return make_error(Errc::InvalidArgument, strf("keyframes %zu and %zu both sit at pixel frame %u", j, i, k.pixel_frame));
      }
    }
    if (Status fits = check_picture_latents("keyframe", i, k.strength, k.stage_1, k.stage_2, stage_1_values, stage_2_values); !fits.ok()) return fits;
  }
  return {};
}

std::vector<float> video_token_positions(std::uint32_t frames, std::uint32_t height, std::uint32_t width, double fps,
                                         std::span<const std::uint32_t> keyframe_pixel_frames) {
  const std::size_t grid = static_cast<std::size_t>(height) * width;
  const std::size_t own = static_cast<std::size_t>(frames) * grid;
  const std::size_t tokens = own + keyframe_pixel_frames.size() * grid;
  std::vector<float> out(3 * tokens * 2);
  const auto at = [&out, tokens](std::uint32_t axis, std::size_t token, std::uint32_t bound) -> float& {
    return out[(static_cast<std::size_t>(axis) * tokens + token) * 2 + bound];
  };
  // One latent frame's tokens with the time bounds given in pixel frames (the grid's own bounds on the other axes, in pixels).
  const auto frame_tokens = [&](std::size_t& token, std::int64_t t_lo, std::int64_t t_hi) {
    for (std::uint32_t h = 0; h < height; ++h) {
      for (std::uint32_t w = 0; w < width; ++w, ++token) {
        at(0, token, 0) = static_cast<float>(t_lo) / static_cast<float>(fps);
        at(0, token, 1) = static_cast<float>(t_hi) / static_cast<float>(fps);
        at(1, token, 0) = static_cast<float>(h * kSpaceScale);
        at(1, token, 1) = static_cast<float>((h + 1) * kSpaceScale);
        at(2, token, 0) = static_cast<float>(w * kSpaceScale);
        at(2, token, 1) = static_cast<float>((w + 1) * kSpaceScale);
      }
    }
  };
  std::size_t token = 0;
  for (std::uint32_t f = 0; f < frames; ++f) {
    // Pixel time bounds: latent bounds scaled by 8, shifted by 1 - 8 and clamped at 0 (the causal
    // fix), then divided by the frame rate.
    const std::int64_t t_lo = std::max<std::int64_t>(static_cast<std::int64_t>(f) * kTimeScale + 1 - kTimeScale, 0);
    const std::int64_t t_hi = std::max<std::int64_t>(static_cast<std::int64_t>(f + 1) * kTimeScale + 1 - kTimeScale, 0);
    frame_tokens(token, t_lo, t_hi);
  }
  // A keyframe is one latent frame of its own (latent bounds [0, 1)), put at its pixel frame: the causal shortening of the first latent frame applies
  // to a guide at pixel frame 0 only (the engine's `causal_fix=... if frame_idx == 0 else False`), and the pixel frame is added to both time bounds.
  for (const std::uint32_t pixel_frame : keyframe_pixel_frames) {
    const std::int64_t shortened_hi = std::max<std::int64_t>(static_cast<std::int64_t>(kTimeScale) + 1 - kTimeScale, 0);  // [0, 8) -> [0, 1)
    const std::int64_t t_lo = pixel_frame == 0 ? 0 : static_cast<std::int64_t>(pixel_frame);
    const std::int64_t t_hi = pixel_frame == 0 ? shortened_hi : static_cast<std::int64_t>(pixel_frame) + kTimeScale;
    frame_tokens(token, t_lo, t_hi);
  }
  return out;
}


ConditionedVideo condition_video(std::span<const FrameCondition> pictures, std::span<const KeyframeCondition> keyframes, bool second_stage,
                                 std::span<const float> base, std::uint32_t own_tokens, std::uint32_t frame_tokens, std::uint32_t channels) {
  ConditionedVideo out;
  out.tokens = own_tokens + static_cast<std::uint32_t>(keyframes.size()) * frame_tokens;
  if (pictures.empty() && keyframes.empty()) return out;
  out.clean.assign(static_cast<std::size_t>(out.tokens) * channels, 0.0F);
  if (!base.empty()) std::copy(base.begin(), base.end(), out.clean.begin());
  out.mask.assign(out.tokens, 1.0F);
  for (const FrameCondition& c : pictures) {
    const std::span<const float> picture = second_stage ? c.stage_2 : c.stage_1;
    const std::size_t first_token = static_cast<std::size_t>(c.latent_frame) * frame_tokens;
    std::copy(picture.begin(), picture.end(), out.clean.begin() + static_cast<std::ptrdiff_t>(first_token * channels));
    std::fill_n(out.mask.begin() + static_cast<std::ptrdiff_t>(first_token), frame_tokens, static_cast<float>(1.0 - c.strength));
  }
  // The guides follow the clip's own tokens, in the order given: the engine appends each to the state after every replacement has been made. Its
  // mask for them is torch.full(..., 1.0 - strength, dtype=keyframes.dtype): the latents are bfloat16, so that is 1 - strength rounded to bfloat16
  // (0.2001953125 for a strength of 0.8, where a replaced frame's float32 mask is 0.2); torch.cat then widens it to float32. The engine's golden
  // (native/tests/data/ltx25_keyframe_golden.json) holds both forms.
  std::size_t first_token = own_tokens;
  for (const KeyframeCondition& k : keyframes) {
    const std::span<const float> picture = second_stage ? k.stage_2 : k.stage_1;
    std::copy(picture.begin(), picture.end(), out.clean.begin() + static_cast<std::ptrdiff_t>(first_token * channels));
    std::fill_n(out.mask.begin() + static_cast<std::ptrdiff_t>(first_token), frame_tokens, bf16_to_f32(f32_to_bf16(static_cast<float>(1.0 - k.strength))));
    first_token += frame_tokens;
  }
  return out;
}


constexpr double kDecodeLiveTensors = 3.25;   // the decoder's own tensors live on the card when the decode runs
constexpr std::uint64_t kDecodeLiveReserveBytes = 768ull * 1024ull * 1024ull;
std::uint64_t decode_peak_limit_bytes(std::uint64_t free_bytes) {
  if (free_bytes == 0) return kDecodeTilePeakLimitBytes;  // the card could not be read: the plan's own ceiling stands
  const std::uint64_t room = free_bytes > kDecodeLiveReserveBytes ? free_bytes - kDecodeLiveReserveBytes : 0;
  // elements of the largest tensor the room holds (three of them at two bytes), in the chooser's unit: four bytes an element. At least one element, since
  // the chooser reads 0 as no bound at all; a card with no room at all gets a limit nothing fits under, and the decode that follows says so by failing.
  const double elements = static_cast<double>(room) / (2.0 * kDecodeLiveTensors);
  const std::uint64_t live = std::max<std::uint64_t>(4, static_cast<std::uint64_t>(elements * 4.0));
  return std::min(live, kDecodeTilePeakLimitBytes);
}


Status place_first_frame(JobPictures& out, StagedPicture staged, const VideoExtent& grid, std::uint32_t channels, double denoising_strength, std::string_view label) {
  out.first = std::move(staged);
  out.conditions.push_back(first_frame_condition(*out.first, denoising_strength));
  if (const Status fits = check_frame_conditions(out.conditions, grid.frames, grid.height, grid.width, channels); !fits.ok()) {
    return make_error(fits.error().code, std::string(label) + ": " + fits.error().message);
  }
  return {};
}


Status place_last_frame(JobPictures& out, StagedPicture staged, std::uint32_t frames, const VideoExtent& grid, std::uint32_t channels, double denoising_strength,
                        std::string_view label) {
  out.last = std::move(staged);
  out.keyframes.push_back(last_frame_condition(*out.last, frames, denoising_strength));
  if (const Status fits = check_keyframe_conditions(out.keyframes, frames, grid.height, grid.width, channels); !fits.ok()) {
    return make_error(fits.error().code, std::string(label) + ": " + fits.error().message);
  }
  return {};
}

Result<StagedText> staged_text_from_states(std::span<const float> states, std::uint32_t tokens, std::uint32_t source_dim,
                                           std::uint32_t layers, std::uint32_t register_period, std::uint32_t padded_tokens) {
  if (tokens == 0 || source_dim == 0 || layers == 0) {
    return make_error(Errc::InvalidArgument, "the text states of " + std::to_string(tokens) + " tokens, " + std::to_string(source_dim) +
                                                 " wide, " + std::to_string(layers) + " layers are not a text to stage");
  }
  const std::uint64_t expected = static_cast<std::uint64_t>(tokens) * source_dim * layers;
  if (states.size() != expected) {
    return make_error(Errc::InvalidArgument, "the text states hold " + std::to_string(states.size()) + " values, but " + std::to_string(tokens) +
                                                 " tokens of " + std::to_string(source_dim) + " x " + std::to_string(layers) + " are " +
                                                 std::to_string(expected));
  }
  // The padding rule is read_staged_text's: the fixed length (a multiple of the connector's register period) when the engine has one,
  // else the next multiple of the period.
  const std::uint32_t period = register_period == 0 ? 1 : register_period;
  const std::uint32_t fixed = padded_tokens == 0 ? 0 : (padded_tokens + period - 1) / period * period;
  if (fixed != 0 && tokens > fixed) {
    return make_error(Errc::InvalidArgument, "the text states hold " + std::to_string(tokens) +
                                                 " tokens but the engine's tokenizer truncates a prompt at " + std::to_string(fixed));
  }
  const std::uint32_t target = fixed != 0 ? fixed : (tokens + period - 1) / period * period;
  const std::uint32_t pad = target - tokens;

  StagedText out;
  out.real_tokens = tokens;
  out.tokens = target;
  out.hidden.assign(static_cast<std::size_t>(target) * source_dim * layers, 0.0F);
  out.mask.assign(target, 0);
  std::fill(out.mask.begin() + pad, out.mask.end(), std::uint8_t{1});
  // `a <= max` is false for NaN and for either infinity (the check read_staged_text makes of a file's values).
  constexpr float kFloatMax = std::numeric_limits<float>::max();
  std::uint64_t non_finite = 0;
  float abs_max = 0.0F;
  for (const float v : states) {
    const float a = std::fabs(v);
    if (!(a <= kFloatMax)) {
      ++non_finite;
    } else if (a > abs_max) {
      abs_max = a;
    }
  }
  if (non_finite != 0) {
    return make_error(Errc::InvalidArgument, "the text encoder produced " + std::to_string(non_finite) +
                                                 " value(s) that are not finite (NaN or an infinity); the conditioning would be wrong");
  }
  std::copy(states.begin(), states.end(), out.hidden.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(pad) * source_dim * layers));
  out.abs_max = abs_max;
  return out;
}

Result<EncodedText> encode_text_from_ids(host::Context& context, const std::filesystem::path& encoder_file, std::span<const std::int32_t> ids,
                                         const std::function<bool()>& cancelled, bool keep_states) {
  const auto begun = Clock::now();
  const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
  if (ids.empty()) return make_error(Errc::InvalidArgument, "the text stage was given no token ids");

  Result<SafetensorsFile> file = SafetensorsFile::open(encoder_file);
  if (!file) return std::move(file).take_error();
  Result<GemmaDims> dims = read_gemma_dims(*file);
  if (!dims) return std::move(dims).take_error();
  CheckpointGemmaSource source(*file);
  Result<Ltx25Gemma> encoder = Ltx25Gemma::create(context, *dims, DType::BF16, source);
  if (!encoder) return std::move(encoder).take_error();
  const double made = since(begun);

  GemmaInputs inputs;
  inputs.ids = ids;
  inputs.window = kGemmaMaxTokens;
  inputs.cancelled = cancelled;
  Result<GemmaResult> ran = encoder->run(inputs);
  Status given_back = encoder->release();  // on every way out: the transformer after this finds the device as it was
  if (!ran) return std::move(ran).take_error();
  if (!given_back.ok()) return std::move(given_back).take_error();

  Result<StagedText> staged = staged_text_from_states(ran->states, ran->tokens);
  if (!staged) return std::move(staged).take_error();
  EncodedText out;
  out.staged = std::move(staged).value();
  out.run = std::move(ran).value();
  if (!keep_states) {
    out.run.states.clear();
    out.run.states.shrink_to_fit();  // a full prompt's states are 0.8 GB; the staged form holds them now
  }
  out.made_seconds = made;
  out.seconds = since(begun);
  return out;
}

std::string text_token_ids_digest(std::span<const std::int32_t> ids) {
  Sha256 hash;
  for (const std::int32_t id : ids) hash.update_u32_le(static_cast<std::uint32_t>(id));
  return digest_hex(hash.finish());
}

Result<JobPictures> read_job_pictures(const std::optional<std::filesystem::path>& first_frame_latent, const std::optional<std::filesystem::path>& end_frame_latent,
                                      std::uint32_t width, std::uint32_t height, std::uint32_t frames, std::uint32_t channels, double denoising_strength) {
  JobPictures out;
  if (!first_frame_latent && !end_frame_latent) return out;
  const VideoExtent grid = job_latent_extent(width, height, frames);
  if (first_frame_latent) {
    Result<StagedPicture> staged = read_staged_picture(*first_frame_latent, channels, grid.height, grid.width);
    if (!staged) return make_error(staged.error().code, "the staged first frame: " + staged.error().message);
    if (const Status placed = place_first_frame(out, std::move(staged).value(), grid, channels, denoising_strength, "the staged first frame"); !placed.ok()) {
      return placed.error();
    }
  }
  if (end_frame_latent) {
    Result<StagedPicture> staged = read_staged_picture(*end_frame_latent, channels, grid.height, grid.width);
    if (!staged) return make_error(staged.error().code, "the staged last frame: " + staged.error().message);
    if (const Status placed = place_last_frame(out, std::move(staged).value(), frames, grid, channels, denoising_strength, "the staged last frame"); !placed.ok()) {
      return placed.error();
    }
  }
  return out;
}

Result<JobPictures> make_job_pictures(std::optional<StagedPicture> first, std::optional<StagedPicture> last, std::uint32_t width, std::uint32_t height, std::uint32_t frames,
                                      std::uint32_t channels, double denoising_strength, std::string_view first_label, std::string_view last_label) {
  JobPictures out;
  if (!first && !last) return out;
  const VideoExtent grid = job_latent_extent(width, height, frames);
  if (first) {
    if (const Status placed = place_first_frame(out, std::move(*first), grid, channels, denoising_strength, first_label); !placed.ok()) return placed.error();
  }
  if (last) {
    if (const Status placed = place_last_frame(out, std::move(*last), frames, grid, channels, denoising_strength, last_label); !placed.ok()) return placed.error();
  }
  return out;
}

}  // namespace
