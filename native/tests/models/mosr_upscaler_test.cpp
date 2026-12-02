// Native MoSR 4x super-resolution tests: tile geometry, scale clamping, synthetic 24-block
// exact parity against reference math, PNG metadata injection, cancel interruption, and real weights.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/mosr_upscaler.hpp"
#include "zethus/media/image.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::core::upscale;

namespace {

std::vector<std::uint8_t> build_synthetic_mosr_safetensors() {
  struct TensorDef {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> data;
  };
  std::vector<TensorDef> tensors;
  auto add = [&](std::string name, std::vector<std::uint64_t> shape, float val) {
    std::uint64_t count = 1;
    for (auto d : shape) count *= d;
    std::vector<float> data(static_cast<std::size_t>(count), 0.0f);
    if (val != 0.0f) {
      for (std::size_t i = 0; i < data.size(); ++i) data[i] = val;
    }
    tensors.push_back({std::move(name), std::move(shape), std::move(data)});
  };
  add("gblocks.0.weight", {64, 3, 3, 3}, 0.0f);
  add("gblocks.0.bias", {64}, 0.0f);
  for (int i = 1; i <= 24; ++i) {
    std::string p = "gblocks." + std::to_string(i);
    add(p + ".norm.weight", {64}, 1.0f);
    add(p + ".norm.bias", {64}, 0.0f);
    add(p + ".fc1.weight", {192, 64, 3, 3}, 0.0f);
    add(p + ".fc1.bias", {192}, 0.0f);
    add(p + ".conv.weight", {64, 1, 7, 7}, 0.0f);
    add(p + ".conv.bias", {64}, 0.0f);
    add(p + ".fc2.weight", {64, 96, 3, 3}, 0.0f);
    add(p + ".fc2.bias", {64}, 0.0f);
  }
  add("gblocks.25.weight", {128, 64, 3, 3}, 0.0f);
  add("gblocks.25.bias", {128}, 0.0f);
  add("gblocks.27.weight", {64, 128, 3, 3}, 0.0f);
  add("gblocks.27.bias", {64}, 0.0f);
  add("gblocks.29.weight", {64, 64, 1, 1}, 0.0f);
  add("gblocks.29.bias", {64}, 0.0f);
  add("shortcut.block.0.weight", {64, 3, 3, 3}, 0.0f);
  add("shortcut.block.0.bias", {64}, 0.0f);
  add("shortcut.block.2.weight", {64, 64, 3, 3}, 0.0f);
  add("shortcut.block.2.bias", {64}, 0.0f);
  add("shortcut.conv11.weight", {64, 3, 1, 1}, 0.0f);
  add("shortcut.conv11.bias", {64}, 0.5f);  // shortcut = 0.5 => shortcut - 0.5 == 0 unless set
  // Wait: if gblocks(0)=0 and shortcut(x)=0.5, gblocks(x)+(shortcut(x)-0.5)=0; make bias=1.5 => input to upsampler = 1.0
  tensors.back().data.assign(64, 1.5f);

  // Set upsampler.0 so output channel c matches a known constant across 4x4 subpixels:
  // with input=1.0 across 64 channels and bias = c * 0.1 - 64*0.0... simpler: zero weight, bias[i] = 0.25f/0.5f/0.75f
  add("upsampler.0.weight", {48, 64, 3, 3}, 0.0f);
  std::vector<float> up_bias(48, 0.0f);
  for (int i = 0; i < 16; ++i) up_bias[i] = 0.2f;        // R -> 51
  for (int i = 16; i < 32; ++i) up_bias[i] = 0.4f;     // G -> 102
  for (int i = 32; i < 48; ++i) up_bias[i] = 0.8f;     // B -> 204
  tensors.push_back({"upsampler.0.bias", {48}, std::move(up_bias)});

  std::string header = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) header += ",";
    const std::uint64_t bytes = tensors[i].data.size() * 4ULL;
    header += "\"" + tensors[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (std::size_t s = 0; s < tensors[i].shape.size(); ++s) {
      if (s > 0) header += ",";
      header += std::to_string(tensors[i].shape[s]);
    }
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> out(8 + header.size() + static_cast<std::size_t>(off));
  const std::uint64_t hlen = header.size();
  std::memcpy(out.data(), &hlen, 8);
  std::memcpy(out.data() + 8, header.data(), header.size());
  std::size_t pos = 8 + header.size();
  for (const auto& t : tensors) {
    const std::size_t bytes = t.data.size() * 4;
    std::memcpy(out.data() + pos, t.data.data(), bytes);
    pos += bytes;
  }
  return out;
}

}  // namespace

ZT_TEST(mosr_upscaler, tile_spans_fit_scale_and_credit_match_contract) {
  auto single = mosr_tile_spans(512, 640, 32);
  ZT_REQUIRE_OK(single);
  ZT_REQUIRE_EQ(single->size(), 1u);
  ZT_CHECK_EQ((*single)[0].start, 0);
  ZT_CHECK_EQ((*single)[0].end, 512);

  auto multi = mosr_tile_spans(1200, 640, 32);
  ZT_REQUIRE_OK(multi);
  ZT_CHECK_EQ(multi->size(), 3u);
  ZT_CHECK_EQ((*multi)[0].keep_start, 0);
  ZT_CHECK_EQ((*multi)[1].keep_start, (*multi)[0].keep_end);
  ZT_CHECK_EQ((*multi)[2].keep_start, (*multi)[1].keep_end);
  ZT_CHECK_EQ((*multi)[2].keep_end, 1200);

  auto fit2x = mosr_fit_scale(1024, 768, 2.0, 8192);
  ZT_REQUIRE_OK(fit2x);
  ZT_CHECK_EQ(fit2x->width, 2048);
  ZT_CHECK_EQ(fit2x->height, 1536);

  auto clamped = mosr_fit_scale(4096, 2048, 4.0, 8192);
  ZT_REQUIRE_OK(clamped);
  ZT_CHECK_EQ(clamped->width, 8192);
  ZT_CHECK_EQ(clamped->height, 4096);

  ZT_CHECK_ERR(mosr_fit_scale(8192, 4096, 4.0, 8192), Errc::InvalidArgument);
  ZT_CHECK_ERR(mosr_fit_scale(512, 512, 1.0, 8192), Errc::InvalidArgument);
  ZT_CHECK(mosr_credit(2.0).find("4xNomos2_hq_mosr") != std::string::npos);
}

ZT_TEST(mosr_upscaler, synthetic_network_runs_pixelshuffle_and_cancel_on_mock_backend) {
  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  const std::filesystem::path st_path = zt::scratch_dir() / "synth_mosr.safetensors";
  zt::write_file(st_path, build_synthetic_mosr_safetensors());

  auto model = MosrModel::load(*ctx, st_path);
  ZT_REQUIRE_OK(model);

  const std::vector<std::uint8_t> rgb(8 * 6 * 3, 128);
  auto up = model->upscale_rgb(*ctx, rgb, 8, 6, 4, 1);  // forces 2x2 tiling
  ZT_REQUIRE_OK(up);
  ZT_REQUIRE_EQ(up->size(), static_cast<std::size_t>(32 * 24 * 3));
  ZT_CHECK_EQ(up.value()[0], 51);
  ZT_CHECK_EQ(up.value()[1], 102);
  ZT_CHECK_EQ(up.value()[2], 204);

  int checks = 0;
  auto cancelled = model->upscale_rgb(*ctx, rgb, 8, 6, 4, 1, [&]() { return ++checks >= 2; });
  ZT_CHECK_ERR(cancelled, Errc::Cancelled);
}

ZT_TEST(mosr_upscaler, still_png_roundtrip_embeds_credit_and_preserves_size) {
  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  const std::filesystem::path st_path = zt::scratch_dir() / "synth_mosr_still.safetensors";
  zt::write_file(st_path, build_synthetic_mosr_safetensors());
  auto model = MosrModel::load(*ctx, st_path);
  ZT_REQUIRE_OK(model);

  media::RgbaImage src;
  src.width = 6;
  src.height = 4;
  src.pixels.assign(6 * 4 * 4, 255);
  auto png_in = media::encode_png(src, false);
  ZT_REQUIRE_OK(png_in);

  auto out = model->upscale_still_bytes(*ctx, *png_in, 2.0);
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(out.value().width, 12);
  ZT_CHECK_EQ(out.value().height, 8);
  auto decoded = media::decode_image_bytes(out.value().png_bytes, false);
  ZT_REQUIRE_OK(decoded);
  ZT_CHECK_EQ(decoded.value().image.width, 12);
  ZT_CHECK_EQ(decoded.value().image.height, 8);
  const std::string as_text(reinterpret_cast<const char*>(out.value().png_bytes.data()), out.value().png_bytes.size());
  ZT_CHECK(as_text.find("4xNomos2_hq_mosr") != std::string::npos);
}

ZT_TEST(mosr_upscaler, real_weights_match_pytorch_golden_on_mock_backend) {
  const std::filesystem::path repo(ZETHUS_REPO_ROOT_DIR);
  std::filesystem::path weights;
  if (const char* env_root = std::getenv("ZETHUS_CHECKPOINT_ROOT"); env_root && *env_root) {
    weights = std::filesystem::path(env_root) / "upscalers" / kMosrWeightsFile;
  }
  if (!std::filesystem::is_regular_file(weights)) weights = repo / "ckpts" / "upscalers" / kMosrWeightsFile;
  if (!std::filesystem::is_regular_file(weights)) {
    weights = repo.parent_path().parent_path().parent_path() / "ckpts" / "upscalers" / kMosrWeightsFile;
  }
  if (!std::filesystem::is_regular_file(weights)) ZT_SKIP("4xNomos2_hq_mosr.safetensors not present on disk");

  auto in_bytes = zt::read_file(repo / "native" / "tests" / "data" / "mosr_in_32x24.png");
  auto ref_bytes = zt::read_file(repo / "native" / "tests" / "data" / "mosr_golden_128x96.png");
  auto in_dec = media::decode_image_bytes(in_bytes, false);
  auto ref_dec = media::decode_image_bytes(ref_bytes, false);
  ZT_REQUIRE_OK(in_dec);
  ZT_REQUIRE_OK(ref_dec);
  const int w = in_dec->image.width;
  const int h = in_dec->image.height;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
    rgb[i * 3 + 0] = in_dec->image.pixels[i * 4 + 0];
    rgb[i * 3 + 1] = in_dec->image.pixels[i * 4 + 1];
    rgb[i * 3 + 2] = in_dec->image.pixels[i * 4 + 2];
  }

  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);
  auto model = MosrModel::load(*ctx, weights);
  ZT_REQUIRE_OK(model);
  auto got = model->upscale_rgb(*ctx, rgb, w, h);
  ZT_REQUIRE_OK(got);
  ZT_REQUIRE_EQ(got->size(), static_cast<std::size_t>(ref_dec->image.width) * ref_dec->image.height * 3);

  int max_diff = 0;
  double sum_abs = 0.0;
  const std::size_t n_px = static_cast<std::size_t>(ref_dec->image.width) * ref_dec->image.height;
  for (std::size_t i = 0; i < n_px; ++i) {
    for (int c = 0; c < 3; ++c) {
      const int d = std::abs(static_cast<int>(got.value()[i * 3 + c]) - static_cast<int>(ref_dec->image.pixels[i * 4 + c]));
      max_diff = std::max(max_diff, d);
      sum_abs += static_cast<double>(d);
    }
  }
  const double mae = sum_abs / static_cast<double>(n_px * 3);
  ZT_CHECK(max_diff <= 1);
  ZT_CHECK(mae <= 0.1);
}

ZT_TEST(mosr_upscaler, video_file_upscale_scales_and_keeps_fps_on_mock_backend) {
  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  const std::filesystem::path st_path = zt::scratch_dir() / "synth_mosr_vid.safetensors";
  zt::write_file(st_path, build_synthetic_mosr_safetensors());
  auto model = MosrModel::load(*ctx, st_path);
  ZT_REQUIRE_OK(model);

  // Build a tiny 3-frame 16x12 rawvideo clip with ffmpeg.
  const std::filesystem::path raw_in = zt::scratch_dir() / "tiny_in.rgb24";
  const std::filesystem::path mp4_in = zt::scratch_dir() / "tiny_in.mp4";
  const std::filesystem::path mp4_out = zt::scratch_dir() / "tiny_out.mp4";
  std::filesystem::remove(mp4_in);
  std::filesystem::remove(mp4_out);
  std::vector<std::uint8_t> raw(3 * 16 * 12 * 3, 96);
  zt::write_file(raw_in, raw);

  Status made = ltx25::run_mux_program(
      "ffmpeg", {"-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x12", "-r", "12", "-i", raw_in.string(),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4_in.string()});
  if (!made.ok()) ZT_SKIP("ffmpeg not available to synthesize tiny clip");

  int last_done = 0;
  int last_total = 0;
  auto res = model->upscale_video_file(
      *ctx, mp4_in, mp4_out, "ffmpeg", 2.0, 12.0, "h264", {},
      [&](int done, int total) {
        last_done = done;
        last_total = total;
      });
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->width, 32);
  ZT_CHECK_EQ(res->height, 24);
  ZT_CHECK_EQ(res->frames, 3);
  ZT_CHECK_NEAR(res->fps, 12.0, 1e-3);
  ZT_CHECK_EQ(last_done, 3);
  ZT_CHECK_EQ(last_total, 3);
  ZT_CHECK(std::filesystem::is_regular_file(mp4_out));
  ZT_CHECK(res->file_size_bytes > 512u);
  ZT_CHECK(res->credit.find("4xNomos2_hq_mosr") != std::string::npos);
}

// Z-819: the still path is two halves. upscale_still is the device half - the decode and the 4x MoSR, nothing else -
// and mosr_encode_still is the host half, which needs neither the model nor the context: both are released between
// them here, and the answer is the one-call path's, byte for byte.
ZT_TEST(mosr_upscaler, still_is_a_device_half_then_a_host_encode) {
  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  const std::filesystem::path st_path = zt::scratch_dir() / "synth_mosr_still_split.safetensors";
  zt::write_file(st_path, build_synthetic_mosr_safetensors());

  media::RgbaImage src;
  src.width = 6;
  src.height = 4;
  src.pixels.assign(6 * 4 * 4, 255);
  for (std::size_t i = 0; i < src.pixels.size(); i += 4) {
    src.pixels[i + 0] = static_cast<std::uint8_t>(i);
    src.pixels[i + 1] = static_cast<std::uint8_t>(255 - (i % 256));
  }
  auto png_in = media::encode_png(src, false);
  ZT_REQUIRE_OK(png_in);

  // the one-call path, for the answer
  std::vector<std::uint8_t> reference;
  {
    auto model = MosrModel::load(*ctx, st_path);
    ZT_REQUIRE_OK(model);
    auto out = model->upscale_still_bytes(*ctx, *png_in, 2.0);
    ZT_REQUIRE_OK(out);
    reference = std::move(out).value().png_bytes;
  }

  // the device half; then the model and the context are gone before the host half runs
  std::optional<MosrModel::StillUpscaled> up;
  {
    auto model = MosrModel::load(*ctx, st_path);
    ZT_REQUIRE_OK(model);
    auto made = model->upscale_still(*ctx, *png_in);
    ZT_REQUIRE_OK(made);
    up.emplace(std::move(made).value());
  }
  ZT_REQUIRE(up.has_value());
  ZT_CHECK_EQ(up->width, 6);
  ZT_CHECK_EQ(up->height, 4);
  ZT_CHECK_EQ(up->big_rgb.size(), static_cast<std::size_t>(6 * 4) * (4 * 4) * 3);
  ZT_CHECK(!up->keep_alpha);
  ZT_CHECK_OK(ctx->destroy());

  auto out = mosr_encode_still(*up, 2.0);
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(out->width, 12);
  ZT_CHECK_EQ(out->height, 8);
  ZT_CHECK_EQ(out->png_bytes.size(), reference.size());
  ZT_CHECK(out->png_bytes == reference);
}

// Z-819: the video path is two halves as well. upscale_video_frames is the frame loop, the only stage that needs the
// model; mosr_encode_video is the mux. What passes between them owns its scratch directory and removes it when it
// dies, so the extracted frames are gone whether the encode runs or not.
ZT_TEST(mosr_upscaler, video_is_a_frame_loop_then_a_mux_and_the_scratch_is_owned) {
  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  const std::filesystem::path st_path = zt::scratch_dir() / "synth_mosr_vid_split.safetensors";
  zt::write_file(st_path, build_synthetic_mosr_safetensors());

  const std::filesystem::path raw_in = zt::scratch_dir() / "tiny_split_in.rgb24";
  const std::filesystem::path mp4_in = zt::scratch_dir() / "tiny_split_in.mp4";
  const std::filesystem::path mp4_out = zt::scratch_dir() / "tiny_split_out.mp4";
  std::filesystem::remove(mp4_in);
  std::filesystem::remove(mp4_out);
  std::vector<std::uint8_t> raw(3 * 16 * 12 * 3, 96);
  zt::write_file(raw_in, raw);
  Status made = ltx25::run_mux_program(
      "ffmpeg", {"-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x12", "-r", "12", "-i", raw_in.string(),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4_in.string()});
  if (!made.ok()) ZT_SKIP("ffmpeg not available to synthesize tiny clip");

  // dropped without an encode: the scratch goes with it
  std::filesystem::path scratch;
  {
    auto model = MosrModel::load(*ctx, st_path);
    ZT_REQUIRE_OK(model);
    auto frames = model->upscale_video_frames(*ctx, mp4_in, mp4_out, "ffmpeg", 2.0, 12.0, "h264");
    ZT_REQUIRE_OK(frames);
    scratch = frames->scratch_dir;
    ZT_CHECK_EQ(frames->frames, 3);
    ZT_CHECK(std::filesystem::is_regular_file(frames->raw_path));
  }
  ZT_CHECK(!scratch.empty());
  ZT_CHECK(!std::filesystem::exists(scratch));

  // handed on: the scratch moves with it, the model and the context are gone before the mux, and the scratch is
  // removed once the mux is done
  std::optional<MosrModel::VideoFrames> held;
  {
    auto model = MosrModel::load(*ctx, st_path);
    ZT_REQUIRE_OK(model);
    auto frames = model->upscale_video_frames(*ctx, mp4_in, mp4_out, "ffmpeg", 2.0, 12.0, "h264");
    ZT_REQUIRE_OK(frames);
    scratch = frames->scratch_dir;
    held.emplace(std::move(frames).value());
  }
  ZT_REQUIRE(held.has_value());
  ZT_CHECK(std::filesystem::is_regular_file(scratch / "frames.rgb24"));
  ZT_CHECK_OK(ctx->destroy());

  auto res = mosr_encode_video(std::move(held).value(), mp4_in, mp4_out, "ffmpeg");
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->width, 32);
  ZT_CHECK_EQ(res->height, 24);
  ZT_CHECK_EQ(res->frames, 3);
  ZT_CHECK_NEAR(res->fps, 12.0, 1e-3);
  ZT_CHECK(std::filesystem::is_regular_file(mp4_out));
  ZT_CHECK(!std::filesystem::exists(scratch));
}
