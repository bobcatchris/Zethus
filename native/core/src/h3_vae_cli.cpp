// zethus-h3-vae-decode: see h3_vae_cli.hpp.
#include "zethus/core/h3_vae_cli.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <ostream>
#include <span>
#include <system_error>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::vae::cli {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

Error invalid(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

Error annotate(Error error, const std::string& what) {
  error.message = what + error.message;
  return error;
}

bool gpu_lease_held() {
  const char* value = std::getenv("ZETHUS_GPU_LEASE_HELD");
  return value != nullptr && std::string_view(value) == "1";
}

const char* linear_name(DecoderOptions::Linear linear) { return linear == DecoderOptions::Linear::W8A8 ? "w8a8" : "w8a16"; }

const char* attention_name(DecoderOptions::AttentionMode mode) {
  switch (mode) {
    case DecoderOptions::AttentionMode::Dense: return "dense";
    case DecoderOptions::AttentionMode::Flash: return "flash";
    case DecoderOptions::AttentionMode::Auto: break;
  }
  return "auto";
}

const char* activation_name(DType type) { return type == DType::F32 ? "f32" : type == DType::BF16 ? "bf16" : "other"; }

// "a, b, c" of the first few tensor names a file carries, for a message.
std::string some_names(const SafetensorsIndex& index) {
  std::string out;
  std::size_t shown = 0;
  for (const TensorInfo& t : index.tensors) {
    if (shown == 6) {
      out += ", ...";
      break;
    }
    out += (shown == 0 ? "" : ", ") + t.name;
    ++shown;
  }
  return out.empty() ? "no tensors" : out;
}

std::string shape_text(std::span<const std::uint64_t> shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) out += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  return out + "]";
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------------------- the command line

Result<Options> parse_args(const std::vector<std::string>& args) {
  Options o;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg.rfind("--", 0) != 0) return invalid("'" + arg + "' is not an option (every argument is --name VALUE)");
    std::string name = arg;
    std::string value;
    bool inline_value = false;
    if (const std::size_t eq = arg.find('='); eq != std::string::npos) {
      name = arg.substr(0, eq);
      value = arg.substr(eq + 1);
      inline_value = true;
    }
    if (!inline_value) {
      if (i + 1 >= args.size()) return invalid(name + " needs a value");
      value = args[++i];
    }
    const auto number = [&](std::uint64_t& into) -> Status {
      const char* first = value.data();
      const char* last = first + value.size();
      const auto parsed = std::from_chars(first, last, into);
      if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != last) return invalid(name + " takes a whole number, not '" + value + "'");
      return {};
    };
    if (name == "--vae") {
      o.vae = path_from_utf8(value);
    } else if (name == "--latent") {
      o.latent = path_from_utf8(value);
    } else if (name == "--out") {
      o.out = path_from_utf8(value);
    } else if (name == "--report") {
      o.report = path_from_utf8(value);
    } else if (name == "--plugin-dir") {
      o.plugin_dir = path_from_utf8(value);
    } else if (name == "--backend") {
      if (value.empty()) return invalid("--backend needs a backend name");
      o.backend = value;
    } else if (name == "--tensor") {
      o.tensor = value;
    } else if (name == "--device") {
      std::uint64_t n = 0;
      if (Status s = number(n); !s.ok()) return std::move(s).take_error();
      if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) return invalid("--device " + value + " is not a device ordinal");
      o.device = static_cast<std::int32_t>(n);
    } else if (name == "--frames") {
      std::uint64_t n = 0;
      if (Status s = number(n); !s.ok()) return std::move(s).take_error();
      if (n == 0 || n > std::numeric_limits<std::uint32_t>::max()) return invalid("--frames " + value + " is not a frame count");
      o.frames = static_cast<std::uint32_t>(n);
    } else if (name == "--act") {
      if (value == "bf16") o.activation = DType::BF16;
      else if (value == "f32") o.activation = DType::F32;
      else return invalid("--act is bf16 or f32, not '" + value + "'");
    } else if (name == "--linear") {
      if (value == "w8a16") o.linear = DecoderOptions::Linear::W8A16;
      else if (value == "w8a8") o.linear = DecoderOptions::Linear::W8A8;
      else return invalid("--linear is w8a16 or w8a8, not '" + value + "'");
    } else if (name == "--attention") {
      if (value == "auto") o.attention = DecoderOptions::AttentionMode::Auto;
      else if (value == "dense") o.attention = DecoderOptions::AttentionMode::Dense;
      else if (value == "flash") o.attention = DecoderOptions::AttentionMode::Flash;
      else return invalid("--attention is auto, dense or flash, not '" + value + "'");
    } else {
      return invalid("unknown option '" + name + "'");
    }
  }
  if (o.vae.empty()) return invalid("--vae FILE is required (the video VAE checkpoint)");
  if (o.latent.empty()) return invalid("--latent FILE is required (the staged video latent)");
  if (o.out.empty()) return invalid("--out FILE is required (where the raw RGB frames go)");
  return o;
}

// ----------------------------------------------------------------------------------------------------------------------------------- the latent

Result<LatentGrid> read_latent(const SafetensorsFile& file, std::string_view tensor) {
  const SafetensorsIndex& index = file.index();
  const TensorInfo* info = nullptr;
  if (!tensor.empty()) {
    info = index.find(tensor);
    if (info == nullptr) {
      return make_error(Errc::NotFound, "the latent file has no tensor '" + std::string(tensor) + "' (it has: " + some_names(index) + ")");
    }
  } else {
    for (const std::string_view name : {std::string_view("video_latent"), std::string_view("latent"), std::string_view("video")}) {
      if ((info = index.find(name)) != nullptr) break;
    }
    if (info == nullptr) {
      if (index.tensors.size() != 1) {
        return make_error(Errc::NotFound, "the latent file carries " + some_names(index) + "; expected video_latent, latent or video (or name the tensor with --tensor)");
      }
      info = &index.tensors.front();
    }
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16 && info->dtype != DType::F16) {
    return make_error(Errc::Unsupported, "the video latent '" + info->name + "' is " + std::string(dtype_name(info->dtype)) + "; it is read as float32, bfloat16 or float16");
  }
  const std::span<const std::uint64_t> shape = info->shape();
  std::uint64_t channels = 0, frames = 0, rows = 0, cols = 0;
  if (shape.size() == 5 && shape[0] == 1) {
    channels = shape[1], frames = shape[2], rows = shape[3], cols = shape[4];
  } else if (shape.size() == 4) {
    channels = shape[0], frames = shape[1], rows = shape[2], cols = shape[3];
  } else {
    return make_error(Errc::InvalidArgument, "the video latent '" + info->name + "' has shape " + shape_text(shape) + "; it is [1, 24, T, H, W] or [24, T, H, W]");
  }
  if (channels != kLatentChannels) {
    return make_error(Errc::InvalidArgument, "the video latent '" + info->name + "' has " + std::to_string(channels) + " channels, shape " + shape_text(shape) + "; the decoder takes " +
                                                 std::to_string(kLatentChannels));
  }
  constexpr std::uint64_t kMaxDim = std::numeric_limits<std::uint32_t>::max();
  constexpr std::uint64_t kMaxElements = std::uint64_t{1} << 28;  // 1 GiB of float32: a clip an order of magnitude past the product's
  if (frames == 0 || rows == 0 || cols == 0 || frames > kMaxDim || rows > kMaxDim || cols > kMaxDim || info->element_count > kMaxElements) {
    return make_error(Errc::LimitExceeded, "the video latent '" + info->name + "' has shape " + shape_text(shape) + ", which is empty or larger than this tool decodes");
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  const std::size_t element_bytes = dtype_size(info->dtype);
  if (bytes.value().size() != static_cast<std::size_t>(info->element_count) * element_bytes) {
    return make_error(Errc::Corrupt, "the video latent '" + info->name + "' holds " + std::to_string(bytes.value().size()) + " bytes, not " +
                                         std::to_string(info->element_count * element_bytes));
  }

  const auto value_at = [&](std::size_t i) -> float {
    const std::byte* at = bytes.value().data() + i * element_bytes;
    if (info->dtype == DType::F32) {
      float v = 0.0F;
      std::memcpy(&v, at, sizeof v);
      return v;
    }
    std::uint16_t half = 0;
    std::memcpy(&half, at, sizeof half);
    return info->dtype == DType::BF16 ? bf16_to_f32(half) : f16_to_f32(half);
  };

  LatentGrid grid;
  grid.frames = static_cast<std::uint32_t>(frames);
  grid.rows = static_cast<std::uint32_t>(rows);
  grid.cols = static_cast<std::uint32_t>(cols);
  grid.cells.resize(static_cast<std::size_t>(info->element_count));
  const std::size_t plane = static_cast<std::size_t>(frames) * rows * cols;  // one channel's values
  std::size_t non_finite = 0, first_bad = 0;
  for (std::size_t c = 0; c < kLatentChannels; ++c) {
    for (std::size_t cell = 0; cell < plane; ++cell) {
      const float v = value_at(c * plane + cell);
      if (!std::isfinite(v)) {
        if (non_finite == 0) first_bad = c * plane + cell;
        ++non_finite;
      }
      grid.cells[cell * kLatentChannels + c] = v;
    }
  }
  if (non_finite != 0) {
    return make_error(Errc::InvalidArgument, "the video latent '" + info->name + "' holds " + std::to_string(non_finite) + " values that are not finite (the first at element " +
                                                 std::to_string(first_bad) + "); there is nothing to decode");
  }
  return grid;
}

// --------------------------------------------------------------------------------------------------------------------------------- the decode

Result<Report> decode_with(host::Context& context, const Options& options, const VaeDims& dims, const std::function<bool()>* cancel) {
  const Clock::time_point started = Clock::now();
  Report report;
  report.backend = options.backend;

  Result<SafetensorsFile> vae = SafetensorsFile::open(options.vae);
  if (!vae) return annotate(std::move(vae).take_error(), "the VAE checkpoint '" + path_to_utf8(options.vae) + "': ");
  Result<SafetensorsFile> latent_file = SafetensorsFile::open(options.latent);
  if (!latent_file) return annotate(std::move(latent_file).take_error(), "the latent file '" + path_to_utf8(options.latent) + "': ");
  Result<LatentGrid> grid = read_latent(latent_file.value(), options.tensor);
  if (!grid) return annotate(std::move(grid).take_error(), "'" + path_to_utf8(options.latent) + "': ");
  Result<TemporalPlan> plan = make_temporal_plan(grid.value().frames);
  if (!plan) return std::move(plan).take_error();
  report.latent_frames = grid.value().frames;
  report.latent_rows = grid.value().rows;
  report.latent_cols = grid.value().cols;
  if (options.frames && *options.frames > plan.value().output_frames) {
    return invalid(strf("--frames %u asks for more frames than %u latent frames decode to (%u)", *options.frames, grid.value().frames, plan.value().output_frames));
  }
  report.read_ms = ms_since(started);

  DecoderOptions decoder_options;
  if (options.linear) decoder_options.linear = *options.linear;
  if (options.attention) decoder_options.attention = *options.attention;
  const Clock::time_point creating = Clock::now();
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(context, dims, options.activation, vae.value(), decoder_options);
  if (!decoder) return std::move(decoder).take_error();
  report.create_ms = ms_since(creating);
  report.effective = decoder.value().effective();

  // The frames go to a `.part` file that is renamed when every frame is in it.
  fs::path part = options.out;
  part += ".part";
  std::ofstream stream(part, std::ios::binary | std::ios::trunc);
  if (!stream) return make_error(Errc::Io, "cannot open '" + path_to_utf8(part) + "' for writing");
  const auto discard = [&] {
    stream.close();
    std::error_code ignored;
    fs::remove(part, ignored);
  };

  const std::uint32_t limit = options.frames.value_or(std::numeric_limits<std::uint32_t>::max());
  std::vector<std::uint8_t> rgb;
  // Called from the decoder's helper thread, one block of finished frames at a time and in order.
  const TemporalAssembler::Sink sink = [&](const Pixels& block) -> Status {
    report.frames_decoded += block.frames;
    report.height = block.height;
    report.width = block.width;
    if (report.frames_written >= limit) return {};
    const std::uint32_t take = std::min(block.frames, limit - report.frames_written);
    const std::size_t values = static_cast<std::size_t>(take) * block.frame_floats();
    if (block.data.size() < values) return make_error(Errc::Internal, "a block of frames shorter than its shape");
    rgb.resize(values);
    if (Status converted = to_rgb8(std::span<const float>(block.data.data(), values), rgb, Rounding::Truncate); !converted.ok()) return converted;
    stream.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (!stream) return make_error(Errc::Io, "cannot write to '" + path_to_utf8(part) + "' (the disk may be full)");
    report.frames_written += take;
    report.bytes_written += rgb.size();
    return {};
  };

  const Clock::time_point decoding = Clock::now();
  decoder.value().reset_timings();
  const Status decoded = decoder.value().decode(grid.value().cells, grid.value().frames, grid.value().rows, grid.value().cols, sink, cancel);
  report.decode_ms = ms_since(decoding);
  report.timings = decoder.value().timings();
  if (!decoded.ok()) {
    discard();
    return decoded.error();
  }
  stream.flush();
  if (!stream) {
    discard();
    return make_error(Errc::Io, "cannot write to '" + path_to_utf8(part) + "' (the disk may be full)");
  }
  stream.close();
  std::error_code renamed;
  fs::rename(part, options.out, renamed);
  if (renamed) {
    std::error_code ignored;
    fs::remove(part, ignored);
    return make_error(Errc::Io, "cannot rename '" + path_to_utf8(part) + "' to '" + path_to_utf8(options.out) + "': " + renamed.message());
  }
  report.total_ms = ms_since(started);
  return report;
}

Result<Report> decode_file(const Options& options, const VaeDims& dims) {
  const Clock::time_point started = Clock::now();
  std::error_code ec;
  fs::path plugin_dir = options.plugin_dir.empty() ? executable_dir() : options.plugin_dir;
  if (plugin_dir.empty() || !fs::is_directory(plugin_dir, ec)) {
    return make_error(Errc::NotFound, "'" + path_to_utf8(plugin_dir) + "' is not a directory (name the plugin directory with --plugin-dir)");
  }
  plugin_dir = fs::absolute(plugin_dir, ec);
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir, options.backend));
  if (!plugin) return annotate(std::move(plugin).take_error(), "backend '" + options.backend + "': ");
  Result<host::BackendDescription> described = plugin->describe();
  if (!described) return std::move(described).take_error();
  if (described->device && !gpu_lease_held()) {
    return make_error(Errc::Unsupported,
                      "backend '" + options.backend +
                          "' executes on an accelerator, and nothing may start work on the GPU without the lease: acquire it with tools/ops/gpu_lease.py and set "
                          "ZETHUS_GPU_LEASE_HELD=1");
  }
  Result<host::Context> context = plugin->create_context(options.device);
  if (!context) return annotate(std::move(context).take_error(), "backend '" + options.backend + "': ");
  const double context_ms = ms_since(started);
  Result<Report> report = decode_with(context.value(), options, dims);
  if (!report) return report;
  report.value().create_ms += context_ms;
  report.value().total_ms += context_ms;
  return report;
}

// ----------------------------------------------------------------------------------------------------------------------------------- the report

std::string report_json(const Report& report, const Options& options) {
  json::Writer w(true);
  const auto ms = [](double v) { return strf("%.1f", v); };
  w.begin_object();
  w.key("tool").value("zethus-h3-vae-decode");
  w.key("ok").value(true);
  w.key("backend").value(report.backend);
  w.key("activation").value(activation_name(report.effective.activation));
  w.key("linear").value(linear_name(report.effective.linear));
  w.key("attention").value(attention_name(report.effective.attention));
  w.key("vae").value(path_to_utf8(options.vae));
  w.key("latent_file").value(path_to_utf8(options.latent));
  w.key("out").value(path_to_utf8(options.out));
  w.key("latent").begin_object();
  w.key("frames").value(report.latent_frames);
  w.key("rows").value(report.latent_rows);
  w.key("cols").value(report.latent_cols);
  w.end_object();
  w.key("frames_decoded").value(report.frames_decoded);
  w.key("frames_written").value(report.frames_written);
  w.key("height").value(report.height);
  w.key("width").value(report.width);
  w.key("bytes_written").value(report.bytes_written);
  w.key("ms").begin_object();
  w.key("read").raw(ms(report.read_ms));
  w.key("create").raw(ms(report.create_ms));
  w.key("decode").raw(ms(report.decode_ms));
  w.key("total").raw(ms(report.total_ms));
  w.end_object();
  w.key("decoder_ms").begin_object();
  w.key("embed").raw(ms(report.timings.embed_ms));
  w.key("blocks").raw(ms(report.timings.blocks_ms));
  w.key("head").raw(ms(report.timings.head_ms));
  w.key("stitch").raw(ms(report.timings.stitch_ms));
  w.key("post_wait").raw(ms(report.timings.post_wait_ms));
  w.end_object();
  w.key("passes").value(report.timings.passes);
  w.key("windows").value(report.timings.windows);
  w.key("sweeps").value(report.timings.sweeps);
  w.end_object();
  return w.str();
}

namespace {

std::string failure_json(const Error& error) {
  json::Writer w(true);
  w.begin_object();
  w.key("tool").value("zethus-h3-vae-decode");
  w.key("ok").value(false);
  w.key("error").begin_object();
  w.key("code").value(errc_name(error.code));
  w.key("message").value(error.message);
  w.end_object();
  w.end_object();
  return w.str();
}

// Best effort: the report is for a caller that reads it, and a decode that worked is not turned into a failure by a report that could not be written.
void write_text_file(const fs::path& path, const std::string& text, std::ostream& err) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file << text;
  file.flush();
  if (!file) err << "zethus-h3-vae-decode: cannot write the report '" << path_to_utf8(path) << "'\n";
}

const char* usage() {
  return "zethus-h3-vae-decode: the MiniMax H3 video VAE's decode on the core.\n"
         "\n"
         "usage: zethus-h3-vae-decode --vae FILE --latent FILE --out FILE [options]\n"
         "\n"
         "  --vae FILE          the video VAE checkpoint (video_vae.safetensors)\n"
         "  --latent FILE       the staged video latent: [1, 24, T, H, W] (or [24, T, H, W]) float32, bfloat16 or float16\n"
         "  --out FILE          the frames, raw RGB24: every frame height x width x 3 bytes, one after the other (written under FILE.part, renamed when complete)\n"
         "  --report FILE       a JSON report of what ran and how long it took (written on failure too)\n"
         "  --frames N          keep the first N frames (the decode yields four per latent frame)\n"
         "  --tensor NAME       the latent's tensor (default: video_latent, latent or video, else the file's only tensor)\n"
         "  --backend NAME      the backend plugin (default cuda); a device backend needs the GPU lease (ZETHUS_GPU_LEASE_HELD=1)\n"
         "  --device N          the device ordinal (default 0)\n"
         "  --plugin-dir DIR    where the plugins are (default: beside this program)\n"
         "  --act bf16|f32      the activation type (default bf16)\n"
         "  --linear w8a16|w8a8 the int8 layers' product (default w8a16, the engine's own; w8a8 is faster and differs by the activation quantization)\n"
         "  --attention auto|dense|flash   the attention (default auto: the fused kernel where the backend has it for 64-wide heads)\n"
         "\n"
         "ZETHUS_VAE_LINEAR and ZETHUS_VAE_ATTENTION in the environment override --linear and --attention (diagnostics); the report says what ran.\n"
         "exit status: 0 success, 1 the decode failed, 2 the command line is wrong.\n";
}

}  // namespace

int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  for (const std::string& a : args) {
    if (a == "--help" || a == "-h") {
      out << usage();
      return kExitOk;
    }
  }
  Result<Options> parsed = parse_args(args);
  if (!parsed) {
    err << "zethus-h3-vae-decode: " << parsed.error().message << "\n(zethus-h3-vae-decode --help lists the options)\n";
    return kExitUsage;
  }
  const Options& options = parsed.value();
  Result<Report> report = decode_file(options);
  if (!report) {
    err << "zethus-h3-vae-decode: " << errc_name(report.error().code) << ": " << report.error().message << "\n";
    if (!options.report.empty()) write_text_file(options.report, failure_json(report.error()), err);
    return kExitFailure;
  }
  const Report& r = report.value();
  if (!options.report.empty()) write_text_file(options.report, report_json(r, options), err);
  out << strf("zethus-h3-vae-decode: %u frames of %u x %u (%u latent frames) to %s in %.1f s (decode %.1f s; %s, %s attention, %s)\n", r.frames_written, r.width, r.height,
              r.latent_frames, path_to_utf8(options.out).c_str(), r.total_ms / 1000.0, r.decode_ms / 1000.0, linear_name(r.effective.linear), attention_name(r.effective.attention),
              activation_name(r.effective.activation));
  return kExitOk;
}

}  // namespace zethus::h3::vae::cli
