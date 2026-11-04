// zethus-h3-vae-decode (native/core/h3_vae_cli): the command around the video VAE's decode, on the mock backend and a synthetic decoder checkpoint (the decoder
// itself is judged in h3_video_vae_decoder_test and, on the card, against the engine's pixels in h3_video_vae_golden_test).
//
// What is checked:
//   * the command line: every option in both spellings, the defaults, and a refusal that names the argument at fault for each way it can be wrong;
//   * the staged latent: read channel-last whatever its element type (float32, bfloat16, float16) and its rank, found by the names the core's staging uses, and
//     refused by name when it is the wrong shape, an unreadable type, or holds a value that is not finite;
//   * the decode: the bytes in the file are exactly what the library's own decode, converted the way the pipeline converts a video, gives for the same latent
//     (so the permutation, the sink and the file are right), `--frames` keeps a prefix, nothing is left behind when the job is refused, and the report says what ran;
//   * the program's own gates: the plugin the command line names, and the GPU lease that a device backend needs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "h3_reference.hpp"
#include "h3_video_vae_synthetic.hpp"
#include "zethus/core/h3_vae_cli.hpp"
#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::vae;
using namespace zethus::h3::vae::cli;
using namespace zethus::h3::vae::synth;

namespace fs = std::filesystem;

constexpr Style kStyle = Style::Gentle;

// The same small decoder the decoder test runs: heads of 64, two of them, a feed-forward of twice the width, two blocks.
VaeDims cli_dims() {
  VaeDims d;
  d.hidden = 128;
  d.heads = 2;
  d.head_dim = 64;
  d.ffn = 256;
  d.layers = 2;
  d.rope_pairs = 24;
  return d;
}

fs::path write_checkpoint(const std::string& name) {
  const VaeDims d = cli_dims();
  std::vector<TensorSpec> all = edge_tensors(d, kStyle);
  for (std::uint32_t i = 0; i < d.layers; ++i) {
    std::vector<TensorSpec> block = block_tensors(d, i, 3U * d.heads * d.head_dim, kStyle);
    all.insert(all.end(), block.begin(), block.end());
  }
  return write_safetensors(name, all);
}

// Latents that differ per cell and channel, [frames][rows][cols][24].
std::vector<float> make_cells(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, double phase) {
  std::vector<float> v(static_cast<std::size_t>(frames) * rows * cols * kLatentChannels);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(1.2 * std::sin(0.61 * static_cast<double>(i) + 0.17 + phase) + 0.3 * std::cos(0.013 * static_cast<double>(i * i % 997)));
  return v;
}

// The cells as the denoiser leaves them: [24][frames][rows][cols].
std::vector<float> channel_first(const std::vector<float>& cells, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols) {
  const std::size_t plane = static_cast<std::size_t>(frames) * rows * cols;
  std::vector<float> out(cells.size());
  for (std::size_t cell = 0; cell < plane; ++cell) {
    for (std::size_t c = 0; c < kLatentChannels; ++c) out[c * plane + cell] = cells[cell * kLatentChannels + c];
  }
  return out;
}

// A value of (channel, frame, row, col) that is exact in float32, bfloat16 and float16: a multiple of a quarter in [-4, 4].
float latent_value(std::uint32_t c, std::uint32_t t, std::uint32_t h, std::uint32_t w) {
  return 0.25F * static_cast<float>(static_cast<int>((c * 7U + t * 5U + h * 3U + w) % 33U) - 16);
}

std::vector<float> exact_channel_first(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols) {
  std::vector<float> out;
  out.reserve(static_cast<std::size_t>(kLatentChannels) * frames * rows * cols);
  for (std::uint32_t c = 0; c < kLatentChannels; ++c)
    for (std::uint32_t t = 0; t < frames; ++t)
      for (std::uint32_t h = 0; h < rows; ++h)
        for (std::uint32_t w = 0; w < cols; ++w) out.push_back(latent_value(c, t, h, w));
  return out;
}

const char* dtype_text(DType type) { return type == DType::F32 ? "F32" : type == DType::BF16 ? "BF16" : "F16"; }

std::vector<std::uint8_t> encode(const std::vector<float>& values, DType type) {
  if (type == DType::F32) return f32_bytes(values);
  std::vector<std::uint8_t> out(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t h = type == DType::BF16 ? f32_to_bf16(values[i]) : f32_to_f16(values[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}

TensorSpec latent_tensor(const std::string& name, DType type, std::vector<std::uint64_t> shape, const std::vector<float>& values) {
  return {name, dtype_text(type), std::move(shape), encode(values, type)};
}

SafetensorsFile open_latent(const std::string& name, const std::vector<TensorSpec>& tensors) { return open_file(name, tensors); }

// ---------------------------------------------------------------------------------------------------------------------------- the command line

ZT_TEST(h3_vae_cli, the_defaults_and_both_spellings_of_every_option) {
  Result<Options> minimal = parse_args({"--vae", "v.safetensors", "--latent", "l.safetensors", "--out", "o.rgb"});
  ZT_REQUIRE_OK(minimal);
  const Options& m = minimal.value();
  ZT_CHECK_EQ(m.vae.string(), std::string("v.safetensors"));
  ZT_CHECK_EQ(m.latent.string(), std::string("l.safetensors"));
  ZT_CHECK_EQ(m.out.string(), std::string("o.rgb"));
  ZT_CHECK(m.report.empty());
  ZT_CHECK(m.plugin_dir.empty());
  ZT_CHECK_EQ(m.backend, std::string("cuda"));
  ZT_CHECK_EQ(m.device, 0);
  ZT_CHECK(m.tensor.empty());
  ZT_CHECK(!m.frames.has_value());
  ZT_CHECK(m.activation == DType::BF16);
  ZT_CHECK(!m.linear.has_value());
  ZT_CHECK(!m.attention.has_value());

  Result<Options> spaced = parse_args({"--vae", "v", "--latent", "l", "--out", "o", "--report", "r.json", "--plugin-dir", "/p", "--backend", "hip", "--device", "1", "--tensor",
                                       "video_latent", "--frames", "175", "--act", "f32", "--linear", "w8a8", "--attention", "flash"});
  Result<Options> joined = parse_args({"--vae=v", "--latent=l", "--out=o", "--report=r.json", "--plugin-dir=/p", "--backend=hip", "--device=1", "--tensor=video_latent",
                                       "--frames=175", "--act=f32", "--linear=w8a8", "--attention=flash"});
  ZT_REQUIRE_OK(spaced);
  ZT_REQUIRE_OK(joined);
  for (const Options* o : {&spaced.value(), &joined.value()}) {
    ZT_CHECK_EQ(o->report.string(), std::string("r.json"));
    ZT_CHECK_EQ(o->plugin_dir.string(), std::string("/p"));
    ZT_CHECK_EQ(o->backend, std::string("hip"));
    ZT_CHECK_EQ(o->device, 1);
    ZT_CHECK_EQ(o->tensor, std::string("video_latent"));
    ZT_REQUIRE(o->frames.has_value());
    ZT_CHECK_EQ(*o->frames, 175U);
    ZT_CHECK(o->activation == DType::F32);
    ZT_REQUIRE(o->linear.has_value());
    ZT_CHECK(*o->linear == DecoderOptions::Linear::W8A8);
    ZT_REQUIRE(o->attention.has_value());
    ZT_CHECK(*o->attention == DecoderOptions::AttentionMode::Flash);
  }
  Result<Options> others = parse_args({"--vae", "v", "--latent", "l", "--out", "o", "--linear", "w8a16", "--attention", "dense", "--act", "bf16"});
  ZT_REQUIRE_OK(others);
  ZT_CHECK(*others.value().linear == DecoderOptions::Linear::W8A16);
  ZT_CHECK(*others.value().attention == DecoderOptions::AttentionMode::Dense);
  Result<Options> automatic = parse_args({"--vae", "v", "--latent", "l", "--out", "o", "--attention", "auto"});
  ZT_REQUIRE_OK(automatic);
  ZT_CHECK(*automatic.value().attention == DecoderOptions::AttentionMode::Auto);
}

ZT_TEST(h3_vae_cli, every_wrong_command_line_is_refused_by_the_argument_at_fault) {
  const std::vector<std::string> base = {"--vae", "v", "--latent", "l", "--out", "o"};
  const auto with = [&](std::vector<std::string> extra) {
    std::vector<std::string> args = base;
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
  };
  ZT_CHECK_ERR_MSG(parse_args({}), Errc::InvalidArgument, "--vae");
  ZT_CHECK_ERR_MSG(parse_args({"--vae", "v"}), Errc::InvalidArgument, "--latent");
  ZT_CHECK_ERR_MSG(parse_args({"--vae", "v", "--latent", "l"}), Errc::InvalidArgument, "--out");
  ZT_CHECK_ERR_MSG(parse_args(with({"--nonsense", "1"})), Errc::InvalidArgument, "--nonsense");
  ZT_CHECK_ERR_MSG(parse_args(with({"positional"})), Errc::InvalidArgument, "'positional' is not an option");
  ZT_CHECK_ERR_MSG(parse_args(with({"positional", "x"})), Errc::InvalidArgument, "'positional' is not an option");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames"})), Errc::InvalidArgument, "--frames needs a value");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames", "0"})), Errc::InvalidArgument, "--frames");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames", "ten"})), Errc::InvalidArgument, "whole number");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames", "12x"})), Errc::InvalidArgument, "whole number");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames", "-3"})), Errc::InvalidArgument, "whole number");
  ZT_CHECK_ERR_MSG(parse_args(with({"--frames", "99999999999"})), Errc::InvalidArgument, "--frames");
  ZT_CHECK_ERR_MSG(parse_args(with({"--device", "-1"})), Errc::InvalidArgument, "--device");
  ZT_CHECK_ERR_MSG(parse_args(with({"--device", "9999999999"})), Errc::InvalidArgument, "--device");
  ZT_CHECK_ERR_MSG(parse_args(with({"--act", "fp8"})), Errc::InvalidArgument, "--act");
  ZT_CHECK_ERR_MSG(parse_args(with({"--linear", "w4a4"})), Errc::InvalidArgument, "--linear");
  ZT_CHECK_ERR_MSG(parse_args(with({"--attention", "sage"})), Errc::InvalidArgument, "--attention");
  ZT_CHECK_ERR_MSG(parse_args(with({"--backend="})), Errc::InvalidArgument, "--backend");
}

// ----------------------------------------------------------------------------------------------------------------------------------- the latent

ZT_TEST(h3_vae_cli, the_latent_is_read_channel_last_whatever_its_element_type_and_rank) {
  constexpr std::uint32_t kFrames = 3, kRows = 2, kCols = 5;
  const std::vector<float> values = exact_channel_first(kFrames, kRows, kCols);
  int at = 0;
  for (const DType type : {DType::F32, DType::BF16, DType::F16}) {
    for (const bool batched : {true, false}) {
      std::vector<std::uint64_t> shape = {kLatentChannels, kFrames, kRows, kCols};
      if (batched) shape.insert(shape.begin(), 1);
      const SafetensorsFile file = open_latent("vae_cli_latent_" + std::to_string(at++) + ".safetensors", {latent_tensor("video_latent", type, shape, values)});
      Result<LatentGrid> grid = read_latent(file);
      ZT_REQUIRE_OK(grid);
      ZT_CHECK_EQ(grid.value().frames, kFrames);
      ZT_CHECK_EQ(grid.value().rows, kRows);
      ZT_CHECK_EQ(grid.value().cols, kCols);
      ZT_REQUIRE_EQ(grid.value().cells.size(), std::size_t{kFrames} * kRows * kCols * kLatentChannels);
      std::size_t wrong = 0;
      for (std::uint32_t t = 0; t < kFrames; ++t)
        for (std::uint32_t h = 0; h < kRows; ++h)
          for (std::uint32_t w = 0; w < kCols; ++w)
            for (std::uint32_t c = 0; c < kLatentChannels; ++c) {
              const float got = grid.value().cells[((static_cast<std::size_t>(t) * kRows + h) * kCols + w) * kLatentChannels + c];
              if (got != latent_value(c, t, h, w)) ++wrong;
            }
      if (wrong != 0) std::printf("  %s %s: %zu cells wrong\n", dtype_text(type), batched ? "[1, 24, T, H, W]" : "[24, T, H, W]", wrong);
      ZT_CHECK_EQ(wrong, std::size_t{0});
    }
  }
}

ZT_TEST(h3_vae_cli, the_latent_is_found_by_the_names_the_staging_uses) {
  constexpr std::uint32_t kFrames = 2, kRows = 1, kCols = 2;
  const std::vector<std::uint64_t> shape = {1, kLatentChannels, kFrames, kRows, kCols};
  const std::vector<float> one = exact_channel_first(kFrames, kRows, kCols);
  std::vector<float> other = one;
  for (float& v : other) v = -v - 1.0F;
  const auto first_cell = [](const SafetensorsFile& file, std::string_view name = {}) -> float {
    Result<LatentGrid> grid = read_latent(file, name);
    ZT_REQUIRE_OK(grid);
    return grid.value().cells[0];
  };
  const float want = latent_value(0, 0, 0, 0);
  const float not_want = -want - 1.0F;
  ZT_REQUIRE(want != not_want);

  // video_latent wins over latent wins over video, wherever they sit in the file
  const SafetensorsFile both = open_latent("vae_cli_names_a.safetensors", {latent_tensor("latent", DType::F32, shape, other), latent_tensor("video_latent", DType::F32, shape, one)});
  ZT_CHECK_EQ(first_cell(both), want);
  const SafetensorsFile second = open_latent("vae_cli_names_b.safetensors", {latent_tensor("video", DType::F32, shape, other), latent_tensor("latent", DType::F32, shape, one)});
  ZT_CHECK_EQ(first_cell(second), want);
  // a file's only tensor is the latent, whatever its name
  const SafetensorsFile only = open_latent("vae_cli_names_c.safetensors", {latent_tensor("sample", DType::F32, shape, one)});
  ZT_CHECK_EQ(first_cell(only), want);
  // two tensors none of which has a known name: the caller must say which
  const SafetensorsFile unknown = open_latent("vae_cli_names_d.safetensors", {latent_tensor("a", DType::F32, shape, other), latent_tensor("b", DType::F32, shape, one)});
  ZT_CHECK_ERR_MSG(read_latent(unknown), Errc::NotFound, "a, b");
  ZT_CHECK_EQ(first_cell(unknown, "b"), want);
  ZT_CHECK_EQ(first_cell(unknown, "a"), not_want);
  ZT_CHECK_ERR_MSG(read_latent(unknown, "zzz"), Errc::NotFound, "no tensor 'zzz'");
  // a named tensor is read even where a known name is also there
  ZT_CHECK_EQ(first_cell(both, "latent"), not_want);
}

ZT_TEST(h3_vae_cli, a_latent_the_decoder_cannot_take_is_refused_by_name_before_a_card_is_asked) {
  constexpr std::uint32_t kFrames = 2, kRows = 1, kCols = 2;
  const std::vector<float> good = exact_channel_first(kFrames, kRows, kCols);
  const auto refuse = [&](const std::string& tag, const TensorSpec& spec) { return read_latent(open_latent("vae_cli_bad_" + tag + ".safetensors", {spec})); };

  // channels
  std::vector<float> sixteen(16U * kFrames * kRows * kCols, 0.5F);
  ZT_CHECK_ERR_MSG(refuse("c16", latent_tensor("video_latent", DType::F32, {1, 16, kFrames, kRows, kCols}, sixteen)), Errc::InvalidArgument, "16 channels");
  // rank and batch
  ZT_CHECK_ERR_MSG(refuse("r3", latent_tensor("video_latent", DType::F32, {kLatentChannels, kFrames, kRows * kCols}, good)), Errc::InvalidArgument, "[24, 2, 2]");
  std::vector<float> two_batches = good;
  two_batches.insert(two_batches.end(), good.begin(), good.end());
  ZT_CHECK_ERR_MSG(refuse("b2", latent_tensor("video_latent", DType::F32, {2, kLatentChannels, kFrames, kRows, kCols}, two_batches)), Errc::InvalidArgument, "[2, 24, 2, 1, 2]");
  // an element type it does not read
  TensorSpec doubles{"video_latent", "F64", {1, kLatentChannels, kFrames, kRows, kCols}, std::vector<std::uint8_t>(good.size() * 8, 0)};
  ZT_CHECK_ERR_MSG(refuse("f64", doubles), Errc::Unsupported, "F64");
  // values that are not finite, in each of the types
  for (const DType type : {DType::F32, DType::BF16, DType::F16}) {
    std::vector<float> bad = good;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    bad[40] = std::numeric_limits<float>::infinity();
    ZT_CHECK_ERR_MSG(refuse(std::string("nan_") + dtype_text(type), latent_tensor("video_latent", type, {1, kLatentChannels, kFrames, kRows, kCols}, bad)), Errc::InvalidArgument,
                     "2 values that are not finite");
  }
}

// ----------------------------------------------------------------------------------------------------------------------------------- the decode

// The library's own decode of the cells, converted the way the pipeline converts a video: what the command's file must hold, byte for byte.
std::vector<std::uint8_t> library_bytes(const fs::path& vae, const std::vector<float>& cells, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols,
                                        std::uint32_t* frames_out) {
  Result<SafetensorsFile> file = SafetensorsFile::open(vae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = ref::mock_context();
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(ctx, cli_dims(), DType::F32, file.value(), options);
  ZT_REQUIRE_OK(decoder);
  std::vector<std::uint8_t> bytes;
  std::uint32_t seen = 0;
  const TemporalAssembler::Sink sink = [&](const Pixels& block) -> Status {
    std::vector<std::uint8_t> rgb(block.data.size());
    Status converted = to_rgb8(block.data, rgb, Rounding::Truncate);
    if (!converted.ok()) return converted;
    bytes.insert(bytes.end(), rgb.begin(), rgb.end());
    seen += block.frames;
    return {};
  };
  ZT_REQUIRE_OK(decoder.value().decode(cells, frames, rows, cols, sink));
  *frames_out = seen;
  return bytes;
}

struct Job {
  static constexpr std::uint32_t kFrames = 8, kRows = 1, kCols = 2;
  fs::path vae;
  fs::path latent;
  std::vector<float> cells;
  std::uint32_t plan_frames{0};

  explicit Job(const std::string& tag) {
    vae = write_checkpoint("vae_cli_" + tag + "_ckpt.safetensors");
    cells = make_cells(kFrames, kRows, kCols, 1.7);
    latent = write_safetensors("vae_cli_" + tag + "_latent.safetensors",
                               {latent_tensor("video_latent", DType::F32, {1, kLatentChannels, kFrames, kRows, kCols}, channel_first(cells, kFrames, kRows, kCols))});
    Result<TemporalPlan> plan = make_temporal_plan(kFrames);
    ZT_REQUIRE_OK(plan);
    plan_frames = plan.value().output_frames;
  }

  Options options(const std::string& tag) const {
    Options o;
    o.vae = vae;
    o.latent = latent;
    o.out = vae.parent_path() / ("vae_cli_" + tag + "_out.rgb");
    o.backend = "mock";
    o.activation = DType::F32;
    o.attention = DecoderOptions::AttentionMode::Dense;
    return o;
  }
};

// Sets (or, with nullptr, removes) a variable of this process's environment.
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
  (void)_putenv_s(name, value != nullptr ? value : "");
#else
  if (value != nullptr) {
    (void)setenv(name, value, 1);
  } else {
    (void)unsetenv(name);
  }
#endif
}

bool present(const fs::path& p) {
  std::error_code ec;
  return fs::exists(p, ec);
}

ZT_TEST(h3_vae_cli, the_file_holds_the_frames_the_library_decodes_and_the_report_says_what_ran) {
  const Job job("a");
  Options o = job.options("a");
  std::uint32_t want_frames = 0;
  const std::vector<std::uint8_t> want = library_bytes(job.vae, job.cells, Job::kFrames, Job::kRows, Job::kCols, &want_frames);
  ZT_REQUIRE_EQ(want_frames, job.plan_frames);

  host::Context ctx = ref::mock_context();
  Result<Report> report = decode_with(ctx, o, cli_dims());
  ZT_REQUIRE_OK(report);
  const Report& r = report.value();
  ZT_CHECK_EQ(r.latent_frames, Job::kFrames);
  ZT_CHECK_EQ(r.latent_rows, Job::kRows);
  ZT_CHECK_EQ(r.latent_cols, Job::kCols);
  ZT_CHECK_EQ(r.frames_decoded, job.plan_frames);
  ZT_CHECK_EQ(r.frames_written, job.plan_frames);
  ZT_CHECK_EQ(r.height, Job::kRows * kSpatialRatio);
  ZT_CHECK_EQ(r.width, Job::kCols * kSpatialRatio);
  ZT_CHECK_EQ(r.bytes_written, std::uint64_t{job.plan_frames} * r.height * r.width * 3);
  ZT_CHECK(r.effective.attention == DecoderOptions::AttentionMode::Dense);
  ZT_CHECK(r.effective.linear == DecoderOptions::Linear::W8A16);
  ZT_CHECK(r.effective.activation == DType::F32);
  ZT_CHECK(r.timings.windows >= 1U);
  ZT_CHECK(r.decode_ms > 0.0 && r.total_ms >= r.decode_ms);

  ZT_REQUIRE(present(o.out));
  ZT_CHECK(!present(fs::path(o.out.string() + ".part")));
  const std::vector<std::uint8_t> got = zt::read_file(o.out);
  ZT_REQUIRE_EQ(got.size(), r.bytes_written);
  ZT_REQUIRE_EQ(got.size(), want.size());
  ZT_CHECK(got == want);

  // the report is JSON that says the same
  const std::string text = report_json(r, o);
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  ZT_CHECK(text.find("\"ok\": true") != std::string::npos);
  ZT_CHECK(text.find("\"frames_written\": " + std::to_string(job.plan_frames)) != std::string::npos);
  ZT_CHECK(text.find("\"attention\": \"dense\"") != std::string::npos);
  ZT_CHECK(text.find("\"linear\": \"w8a16\"") != std::string::npos);
  ZT_CHECK(text.find("\"backend\": \"mock\"") != std::string::npos);
}

ZT_TEST(h3_vae_cli, frames_keeps_a_prefix_and_asking_for_more_than_there_are_is_refused_with_nothing_left_behind) {
  const Job job("b");
  std::uint32_t full_frames = 0;
  const std::vector<std::uint8_t> full = library_bytes(job.vae, job.cells, Job::kFrames, Job::kRows, Job::kCols, &full_frames);
  const std::size_t frame_bytes = std::size_t{Job::kRows} * kSpatialRatio * Job::kCols * kSpatialRatio * 3;
  ZT_REQUIRE(job.plan_frames > 4);

  Options o = job.options("b");
  o.frames = job.plan_frames - 3;
  host::Context ctx = ref::mock_context();
  Result<Report> report = decode_with(ctx, o, cli_dims());
  ZT_REQUIRE_OK(report);
  ZT_CHECK_EQ(report.value().frames_decoded, job.plan_frames);  // the decode still made them all (the cross-fade needs the tail)
  ZT_CHECK_EQ(report.value().frames_written, job.plan_frames - 3);
  const std::vector<std::uint8_t> got = zt::read_file(o.out);
  ZT_REQUIRE_EQ(got.size(), frame_bytes * (job.plan_frames - 3));
  ZT_CHECK(std::equal(got.begin(), got.end(), full.begin()));
  // the report keeps the two counts apart
  const std::string text = report_json(report.value(), o);
  ZT_CHECK(text.find("\"frames_decoded\": " + std::to_string(job.plan_frames)) != std::string::npos);
  ZT_CHECK(text.find("\"frames_written\": " + std::to_string(job.plan_frames - 3)) != std::string::npos);
  ZT_CHECK(text.find("\"bytes_written\": " + std::to_string(frame_bytes * (job.plan_frames - 3))) != std::string::npos);

  // exactly the number there are is fine; one more is not, and no file (nor a .part) is left
  o.out = job.vae.parent_path() / "vae_cli_b_out2.rgb";
  o.frames = job.plan_frames;
  ZT_CHECK_OK(decode_with(ctx, o, cli_dims()));
  ZT_CHECK_EQ(zt::read_file(o.out).size(), full.size());
  o.out = job.vae.parent_path() / "vae_cli_b_out3.rgb";
  o.frames = job.plan_frames + 1;
  ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::InvalidArgument, "more frames");
  ZT_CHECK(!present(o.out));
  ZT_CHECK(!present(fs::path(o.out.string() + ".part")));
}

ZT_TEST(h3_vae_cli, a_job_that_cannot_run_leaves_no_file_and_names_what_was_wrong) {
  const Job job("c");
  host::Context ctx = ref::mock_context();
  {  // an output in a directory that is not there
    Options o = job.options("c");
    o.out = job.vae.parent_path() / "no_such_directory" / "frames.rgb";
    ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::Io, ".part");
    ZT_CHECK(!present(o.out));
  }
  {  // a checkpoint that is not there, and a latent that is not there
    Options o = job.options("c");
    o.vae = job.vae.parent_path() / "no_such_vae.safetensors";
    ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::NotFound, "the VAE checkpoint");
    ZT_CHECK(!present(o.out));
    o = job.options("c");
    o.latent = job.vae.parent_path() / "no_such_latent.safetensors";
    ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::NotFound, "the latent file");
    ZT_CHECK(!present(o.out));
  }
  {  // a latent of the wrong shape: refused before the decoder is made
    const fs::path bad = write_safetensors("vae_cli_c_bad_latent.safetensors", {latent_tensor("video_latent", DType::F32, {1, 16, 2, 1, 2}, std::vector<float>(16U * 2 * 1 * 2, 0.0F))});
    Options o = job.options("c");
    o.latent = bad;
    ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::InvalidArgument, "16 channels");
    ZT_CHECK(!present(o.out));
  }
  {  // a refusal in the middle of the job, after the output was opened (the fused attention is a bfloat16 operation, and these activations are float32): the
     // file that was being written is removed
    Options o = job.options("c");
    o.attention = DecoderOptions::AttentionMode::Flash;
    ZT_CHECK_ERR_MSG(decode_with(ctx, o, cli_dims()), Errc::Unsupported, "bfloat16");
    ZT_CHECK(!present(o.out));
    ZT_CHECK(!present(fs::path(o.out.string() + ".part")));
  }
  {  // a checkpoint that is not the VAE's: the decoder's own refusal comes through, and nothing is written
    const fs::path other = write_safetensors("vae_cli_c_not_a_vae.safetensors", {latent_tensor("something", DType::F32, {2, 2}, {1.0F, 2.0F, 3.0F, 4.0F})});
    Options o = job.options("c");
    o.vae = other;
    Result<Report> report = decode_with(ctx, o, cli_dims());
    ZT_CHECK(!report.ok());
    ZT_CHECK(!present(o.out));
    ZT_CHECK(!present(fs::path(o.out.string() + ".part")));
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ the program's gates

ZT_TEST(h3_vae_cli, the_backend_is_loaded_from_the_plugin_directory_named_or_the_one_beside_the_program) {
  const Job job("d");
  std::uint32_t want_frames = 0;
  const std::vector<std::uint8_t> want = library_bytes(job.vae, job.cells, Job::kFrames, Job::kRows, Job::kCols, &want_frames);

  Options o = job.options("d");
  o.plugin_dir = ZETHUS_BIN_DIR;
  Result<Report> named = decode_file(o, cli_dims());
  ZT_REQUIRE_OK(named);
  ZT_CHECK_EQ(named.value().backend, std::string("mock"));
  ZT_CHECK_EQ(named.value().frames_written, job.plan_frames);
  ZT_CHECK(zt::read_file(o.out) == want);
  ZT_CHECK(named.value().create_ms > 0.0);

  // no directory named: beside the running program, which is where the build puts the plugins
  o.plugin_dir.clear();
  o.out = job.vae.parent_path() / "vae_cli_d_out_default.rgb";
  Result<Report> beside = decode_file(o, cli_dims());
  ZT_REQUIRE_OK(beside);
  ZT_CHECK(zt::read_file(o.out) == want);

  // a backend that is not there, a directory that is not there
  o.backend = "nosuch";
  o.out = job.vae.parent_path() / "vae_cli_d_out_nosuch.rgb";
  Result<Report> missing = decode_file(o, cli_dims());
  ZT_REQUIRE(!missing.ok());
  ZT_CHECK(missing.error().message.find("backend 'nosuch'") != std::string::npos);
  ZT_CHECK(!present(o.out));
  o.backend = "mock";
  o.plugin_dir = job.vae.parent_path() / "no_such_plugin_directory";
  ZT_CHECK_ERR_MSG(decode_file(o, cli_dims()), Errc::NotFound, "--plugin-dir");
}

// A backend that executes on an accelerator is refused without the lease, before any context (so before any work on the card) is made.
ZT_TEST(h3_vae_cli, a_device_backend_is_refused_without_the_gpu_lease) {
  std::string device_backend;
  for (const std::string& name : host::discover_plugins(ZETHUS_BIN_DIR)) {
    if (name != "mock") {
      device_backend = name;
      break;
    }
  }
  if (device_backend.empty()) ZT_SKIP("no accelerator plugin beside the test binaries");
  const char* held = std::getenv("ZETHUS_GPU_LEASE_HELD");
  const std::string saved = held != nullptr ? held : "";
  const bool had = held != nullptr;
  set_env("ZETHUS_GPU_LEASE_HELD", nullptr);
  const Job job("e");
  Options o = job.options("e");
  o.backend = device_backend;
  o.plugin_dir = ZETHUS_BIN_DIR;
  Result<Report> refused = decode_file(o, cli_dims());
  if (had) set_env("ZETHUS_GPU_LEASE_HELD", saved.c_str());
  ZT_CHECK_ERR_MSG(refused, Errc::Unsupported, "without the lease");
  ZT_CHECK(!present(o.out));
}

ZT_TEST(h3_vae_cli, run_prints_the_usage_exits_two_on_a_bad_line_and_one_on_a_failed_decode_with_the_reason_in_the_report) {
  {
    std::ostringstream out, err;
    ZT_CHECK_EQ(run({"--help"}, out, err), kExitOk);
    ZT_CHECK(out.str().find("usage: zethus-h3-vae-decode") != std::string::npos);
    ZT_CHECK(out.str().find("--attention") != std::string::npos);
    ZT_CHECK(err.str().empty());
  }
  {
    std::ostringstream out, err;
    ZT_CHECK_EQ(run({}, out, err), kExitUsage);
    ZT_CHECK(err.str().find("--vae") != std::string::npos);
    ZT_CHECK(out.str().empty());
  }
  {
    std::ostringstream out, err;
    ZT_CHECK_EQ(run({"--vae", "v", "--latent", "l", "--out", "o", "--frames", "0"}, out, err), kExitUsage);
    ZT_CHECK(err.str().find("--frames") != std::string::npos);
  }
  {
    const Job job("f");
    const fs::path report = job.vae.parent_path() / "vae_cli_f_report.json";
    const fs::path out_file = job.vae.parent_path() / "vae_cli_f_out.rgb";
    std::ostringstream out, err;
    const int code = run({"--vae", job.vae.string(), "--latent", job.latent.string(), "--out", out_file.string(), "--backend", "nosuch", "--plugin-dir", ZETHUS_BIN_DIR, "--report",
                          report.string()},
                         out, err);
    ZT_CHECK_EQ(code, kExitFailure);
    ZT_CHECK(err.str().find("nosuch") != std::string::npos);
    ZT_CHECK(!present(out_file));
    ZT_REQUIRE(present(report));
    const std::vector<std::uint8_t> bytes = zt::read_file(report);
    const std::string text(bytes.begin(), bytes.end());
    ZT_CHECK(text.find("\"ok\": false") != std::string::npos);
    ZT_CHECK(text.find("nosuch") != std::string::npos);
    ZT_CHECK_OK(json::parse(text));
  }
}

}  // namespace
