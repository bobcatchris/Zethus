#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/wan22_noise.hpp"
#include "zethus/core/wan22_pipeline.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/wan22_vae_checkpoint.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

using namespace zethus;
namespace wan = zethus::models::wan22;
namespace pipe = zethus::wan22;
using fixtures::Tensor;

namespace {

// ---------------------------------------------------------------------------------------------- shared
void store_f32(Tensor& t, std::size_t i, float x) { std::memcpy(t.data.data() + i * 4, &x, 4); }
void store_bf16(Tensor& t, std::size_t i, float x) {
  const auto b = f32_to_bf16(x);
  t.data[2 * i] = static_cast<std::uint8_t>(b);
  t.data[2 * i + 1] = static_cast<std::uint8_t>(b >> 8);
}
void store(Tensor& t, std::size_t i, float x) {
  if (t.dtype == DType::F32) store_f32(t, i, x);
  else store_bf16(t, i, x);
}
std::vector<float> ramp(std::size_t n, std::uint32_t seed, float magnitude) {
  fixtures::XorShift random{0x12345678abcdefull + seed * 179ull};
  std::vector<float> out(n);
  for (auto& x : out) x = (static_cast<float>(random.below(2001)) - 1000.0f) * (magnitude / 1000.0f);
  return out;
}
Tensor plain(std::string name, DType dtype, std::vector<std::uint64_t> shape, std::uint32_t seed,
             float magnitude = 0.02f, float base = 0.0f) {
  auto t = fixtures::make_tensor(std::move(name), dtype, std::move(shape));
  std::size_t n = 1;
  for (auto e : t.shape) n *= static_cast<std::size_t>(e);
  const auto v = ramp(n, seed, magnitude);
  for (std::size_t i = 0; i < v.size(); ++i) store(t, i, base + v[i]);
  return t;
}
void write_set(const std::filesystem::path& path, const std::vector<Tensor>& ts) {
  zt::write_file(path, fixtures::build_file(ts));
}

// ---------------------------------------------------------------------------------------------- expert
void add_linear(std::vector<Tensor>& ts, const char* name, DType type, std::vector<std::uint64_t> shape,
                std::uint32_t seed) {
  const auto out = shape[0];
  ts.push_back(plain(std::string(name) + ".weight", type, std::move(shape), seed));
  ts.push_back(plain(std::string(name) + ".bias", type, {out}, seed + 1, 0.06f));
}
std::vector<Tensor> expert_tensors(const wan::ModelConfig& c, std::uint32_t expert_seed) {
  const auto d = c.block.dim;
  std::vector<Tensor> out;
  add_linear(out, "patch_embedding", DType::F32, {d, 36, 1, 2, 2}, expert_seed + 1);
  add_linear(out, "text_embedding.0", DType::BF16, {d, c.text_dim}, expert_seed + 3);
  add_linear(out, "text_embedding.2", DType::BF16, {d, d}, expert_seed + 5);
  add_linear(out, "time_embedding.0", DType::F32, {d, c.frequency_dim}, expert_seed + 7);
  add_linear(out, "time_embedding.2", DType::F32, {d, d}, expert_seed + 9);
  add_linear(out, "time_projection.1", DType::F32, {6 * d, d}, expert_seed + 11);
  add_linear(out, "head.head", DType::F32, {64, d}, expert_seed + 13);
  out.push_back(plain("head.modulation", DType::F32, {1, 2, d}, expert_seed + 15, 0.1f));
  constexpr const char* names[]{"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
      "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};
  for (std::uint32_t index = 0; index < c.blocks; ++index) {
    const auto prefix = "blocks." + std::to_string(index) + ".";
    auto seed = expert_seed + 97 * index + 23;
    for (std::size_t layer = 0; layer < 10; ++layer) {
      const auto rows = layer == 8 ? c.block.ffn_dim : d;
      const auto cols = layer == 9 ? c.block.ffn_dim : d;
      const auto stem = prefix + names[layer];
      auto data = fixtures::make_tensor(stem + ".weight._data", DType::I8, {rows, cols});
      fixtures::XorShift random{0xface1234ull + seed * 139ull};
      for (auto& byte : data.data)
        byte = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(random.below(33)) - 16));
      out.push_back(std::move(data));
      out.push_back(plain(stem + ".weight._scale", DType::BF16, {rows, 1}, seed, 0.0013f, 0.0031f));
      out.push_back(plain(stem + ".bias", DType::BF16, {rows}, seed + 1, 0.08f));
      out.push_back(plain(stem + ".input_scale", DType::BF16, {}, seed + 2, 0, 11.5f));
      out.push_back(plain(stem + ".output_scale", DType::BF16, {}, seed + 3, 0, 0.0234375f));
      seed += 7;
    }
    for (const char* norm : {"self_attn.norm_q.weight", "self_attn.norm_k.weight",
                             "cross_attn.norm_q.weight", "cross_attn.norm_k.weight"})
      out.push_back(plain(prefix + norm, DType::BF16, {d}, seed++, 0.1f, 1.0f));
    out.push_back(plain(prefix + "norm3.weight", DType::F32, {d}, seed++, 0.1f, 1.0f));
    out.push_back(plain(prefix + "norm3.bias", DType::F32, {d}, seed++, 0.1f));
    out.push_back(plain(prefix + "modulation", DType::BF16, {1, 6, d}, seed, 0.25f));
  }
  std::reverse(out.begin(), out.end());
  return out;
}

// ---------------------------------------------------------------------------------------------- UMT5
Tensor umt5_values(std::string name, std::vector<std::uint64_t> shape, int seed, float base, float amplitude) {
  auto t = fixtures::make_tensor(std::move(name), DType::BF16, std::move(shape));
  for (std::size_t i = 0; i < t.data.size() / 2; ++i)
    store(t, i, base + static_cast<float>(static_cast<int>((i * 13 + seed * 11) % 29) - 14) * amplitude);
  return t;
}
std::vector<Tensor> umt5_tensors(const pipe::Umt5Config& c) {
  constexpr std::array<const char*, 8> stems{
      "attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate.0", "ffn.fc1", "ffn.fc2", "pos_embedding.embedding"};
  std::vector<Tensor> ts;
  ts.push_back(umt5_values("token_embedding.weight", {c.vocab, c.dim}, 3, 0, 0.063f));
  ts.push_back(umt5_values("norm.weight", {c.dim}, 5, 1.05f, 0.028f));
  for (std::uint32_t b = 0; b < c.num_blocks; ++b) {
    const auto p = "blocks." + std::to_string(b) + ".";
    ts.push_back(umt5_values(p + "norm1.weight", {c.dim}, static_cast<int>(b) + 6, 1.0f, 0.033f));
    ts.push_back(umt5_values(p + "norm2.weight", {c.dim}, static_cast<int>(b) + 8, 0.95f, 0.025f));
    for (std::size_t j = 0; j < stems.size(); ++j) {
      const auto out = j == 7 ? c.num_buckets : j == 4 || j == 5 ? c.ffn_dim : c.dim;
      const auto in = j == 7 ? c.num_heads : j == 6 ? c.ffn_dim : c.dim;
      const auto stem = p + stems[j];
      auto t = fixtures::make_tensor(stem + ".weight._data", DType::I8, {out, in});
      for (std::size_t i = 0; i < t.data.size(); ++i) {
        const int raw = static_cast<int>((i * 17 + b * 7 + j * 13) % 23) - 11;
        t.data[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(raw));
      }
      ts.push_back(std::move(t));
      auto scale = umt5_values(stem + ".weight._scale", {out, 1}, 0, 0, 0);
      for (std::uint32_t r = 0; r < out; ++r)
        store(scale, r, (r % 3 == 0 ? -1.0f : 1.0f) * (j == 7 ? 0.0137f : 0.0073f) * static_cast<float>(r % 5 + 1));
      ts.push_back(std::move(scale));
      ts.push_back(umt5_values(stem + ".input_scale", {}, 0, 11.5f + static_cast<float>(b), 0));
      ts.push_back(umt5_values(stem + ".output_scale", {}, 0, 0.0234375f, 0));
    }
  }
  return ts;
}

// ---------------------------------------------------------------------------------------------- VAE
struct VaeSynthetic {
  std::vector<Tensor> tensors;
  std::vector<float> scalar(const std::string& name, std::vector<std::uint64_t> shape) {
    Tensor t{name, DType::F32, std::move(shape), {}};
    std::size_t n = 1;
    for (auto e : t.shape) n *= static_cast<std::size_t>(e);
    std::vector<float> values(n);
    t.data.resize(n * sizeof(float));
    const auto seed = tensors.size() + 1;
    for (std::size_t i = 0; i < n; ++i) {
      const auto integer = static_cast<int>((seed * 100003 + i * 17) % 1000003) - 500001;
      values[i] = static_cast<float>(integer) * (1.0f / 16777216.0f);
      store_f32(t, i, values[i]);
    }
    tensors.push_back(std::move(t));
    return values;
  }
  wan::VaeNormWeights norm(const std::string& stem, std::size_t c, bool spatial = false) {
    return {scalar(stem + ".gamma", spatial ? std::vector<std::uint64_t>{c, 1, 1}
                                           : std::vector<std::uint64_t>{c, 1, 1, 1})};
  }
  wan::VaeConvWeights conv(const std::string& stem, std::size_t out, std::size_t in,
                           std::array<std::size_t, 3> k, bool spatial = false) {
    wan::VaeConvWeights w;
    w.in_channels = in;
    w.out_channels = out;
    w.kernel = k;
    w.weight = scalar(stem + ".weight", spatial ? std::vector<std::uint64_t>{out, in, k[1], k[2]}
                                               : std::vector<std::uint64_t>{out, in, k[0], k[1], k[2]});
    w.bias = scalar(stem + ".bias", {out});
    return w;
  }
  wan::VaeResidualWeights residual(const std::string& stem, std::size_t in, std::size_t out) {
    wan::VaeResidualWeights w;
    w.norm1 = norm(stem + ".residual.0", in);
    w.conv1 = conv(stem + ".residual.2", out, in, {3, 3, 3});
    w.norm2 = norm(stem + ".residual.3", out);
    w.conv2 = conv(stem + ".residual.6", out, out, {3, 3, 3});
    if (in != out) w.shortcut = conv(stem + ".shortcut", out, in, {1, 1, 1});
    return w;
  }
  wan::VaeMiddleWeights middle(const std::string& stem, std::size_t c) {
    wan::VaeMiddleWeights w;
    w.first = residual(stem + ".0", c, c);
    w.attention.norm = norm(stem + ".1.norm", c, true);
    w.attention.qkv = conv(stem + ".1.to_qkv", 3 * c, c, {1, 1, 1}, true);
    w.attention.projection = conv(stem + ".1.proj", c, c, {1, 1, 1}, true);
    w.second = residual(stem + ".2", c, c);
    return w;
  }
  void encoder(const wan::VaeConfig& c) {
    scalar("encoder.conv1.weight", {c.dim, 3, 3, 3, 3});
    scalar("encoder.conv1.bias", {c.dim});
    const std::vector<std::vector<int>> ids = c.num_res_blocks == 2
        ? std::vector<std::vector<int>>{{0, 1}, {3, 4}, {6, 7}, {9, 10}}
        : std::vector<std::vector<int>>{{0}, {2}, {4}, {6}};
    const std::array<int, 3> sample = c.num_res_blocks == 2 ? std::array<int, 3>{2, 5, 8}
                                                         : std::array<int, 3>{1, 3, 5};
    const std::array<std::size_t, 4> inputs{c.dim, c.dim, 2 * c.dim, 4 * c.dim};
    const std::array<std::size_t, 4> outputs{c.dim, 2 * c.dim, 4 * c.dim, 4 * c.dim};
    for (std::size_t s = 0; s < 4; ++s) {
      for (std::size_t r = 0; r < ids[s].size(); ++r)
        residual("encoder.downsamples." + std::to_string(ids[s][r]), r == 0 ? inputs[s] : outputs[s], outputs[s]);
      if (s == 3) continue;
      const auto stem = "encoder.downsamples." + std::to_string(sample[s]);
      conv(stem + ".resample.1", outputs[s], outputs[s], {1, 3, 3}, true);
      if (s != 0) conv(stem + ".time_conv", outputs[s], outputs[s], {3, 1, 1});
    }
    middle("encoder.middle", 4 * c.dim);
    norm("encoder.head.0", 4 * c.dim);
    conv("encoder.head.2", 2 * c.z_dim, 4 * c.dim, {3, 3, 3});
    conv("conv1", 2 * c.z_dim, 2 * c.z_dim, {1, 1, 1});
  }
  void decoder(const wan::VaeConfig& c) {
    conv("conv2", c.z_dim, c.z_dim, {1, 1, 1});
    conv("decoder.conv1", 4 * c.dim, c.z_dim, {3, 3, 3});
    middle("decoder.middle", 4 * c.dim);
    const std::vector<std::vector<int>> ids = c.num_res_blocks == 2
        ? std::vector<std::vector<int>>{{0, 1, 2}, {4, 5, 6}, {8, 9, 10}, {12, 13, 14}}
        : std::vector<std::vector<int>>{{0, 1}, {3, 4}, {6, 7}, {9, 10}};
    const std::array<int, 3> sample = c.num_res_blocks == 2 ? std::array<int, 3>{3, 7, 11}
                                                         : std::array<int, 3>{2, 5, 8};
    const std::array<std::size_t, 4> inputs{4 * c.dim, 2 * c.dim, 2 * c.dim, c.dim};
    const std::array<std::size_t, 4> outputs{4 * c.dim, 4 * c.dim, 2 * c.dim, c.dim};
    for (std::size_t s = 0; s < 4; ++s) {
      for (std::size_t r = 0; r < ids[s].size(); ++r)
        residual("decoder.upsamples." + std::to_string(ids[s][r]), r == 0 ? inputs[s] : outputs[s], outputs[s]);
      if (s == 3) continue;
      const auto stem = "decoder.upsamples." + std::to_string(sample[s]);
      conv(stem + ".resample.1", outputs[s] / 2, outputs[s], {1, 3, 3}, true);
      if (s != 2) conv(stem + ".time_conv", 2 * outputs[s], outputs[s], {3, 1, 1});
    }
    norm("decoder.head.0", c.dim);
    conv("decoder.head.2", 3, c.dim, {3, 3, 3});
  }
};

// ---------------------------------------------------------------------------------------------- rig
pipe::PipelineConfig reduced_config() {
  pipe::PipelineConfig c;
  c.model.block = wan::BlockConfig{128, 17, 1, 1e-6f};  // head_dim must stay 128
  c.model.frequency_dim = 4;
  c.model.text_dim = 8;
  c.model.text_tokens = 4;
  c.model.blocks = 2;
  c.text.vocab = 19;
  c.text.dim = c.text.dim_attn = 8;
  c.text.ffn_dim = 11;
  c.text.num_heads = 2;
  c.text.num_blocks = 2;
  c.vae = wan::VaeConfig{4, 16, 1};  // z_dim stays 16: the latent channel count is fixed
  return c;
}
struct Checkpoints {
  pipe::PipelineFiles files;
  pipe::PipelineConfig config;
};
Checkpoints make_checkpoints(const std::string& tag) {
  Checkpoints cp;
  cp.config = reduced_config();
  const auto dir = zt::scratch_dir();
  cp.files.high_expert = dir / (tag + "_high.safetensors");
  cp.files.low_expert = dir / (tag + "_low.safetensors");
  cp.files.text_encoder = dir / (tag + "_text.safetensors");
  cp.files.vae = dir / (tag + "_vae.safetensors");
  write_set(cp.files.high_expert, expert_tensors(cp.config.model, 11));
  write_set(cp.files.low_expert, expert_tensors(cp.config.model, 29));
  write_set(cp.files.text_encoder, umt5_tensors(cp.config.text));
  VaeSynthetic vae;
  vae.encoder(cp.config.vae);
  vae.decoder(cp.config.vae);
  write_set(cp.files.vae, vae.tensors);
  return cp;
}
host::Context context() {
#ifdef ZETHUS_WAN22_HIP_PIPELINE
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held");
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, backend));
  ZT_REQUIRE_OK(p);
  auto c = p->create_context();
  ZT_REQUIRE_OK(c);
  return std::move(c).value();
}
pipe::PipelineJob tiny_job(const std::string& tag) {
  pipe::PipelineJob job;
  job.width = 16;
  job.height = 16;
  job.frames = 5;  // 4k+1 -> latent_t 2
  job.fps = 16.0;
  job.seed = 12345;
  job.sampler.steps = 4;
  job.image.shape = {3, 1, 16, 16};
  job.image.values = ramp(3 * 16 * 16, 7, 0.3f);
  job.prompt_ids = {1, 2, 3};
  job.prompt_mask = {1, 1, 1};
  job.negative_ids = {4, 5};
  job.negative_mask = {1, 1};
  job.work_dir = zt::scratch_dir() / (tag + "_work");
  job.output_file = zt::scratch_dir() / (tag + ".mp4");
  return job;
}
std::vector<std::uint8_t> host_boundary_rgb(const Checkpoints& cp, const pipe::PipelineJob& job) {
  auto ctx = context();
  auto text_file = SafetensorsFile::open(cp.files.text_encoder);
  ZT_REQUIRE_OK(text_file);
  pipe::TextOptions opts;
  opts.tokens = cp.config.model.text_tokens;
  auto text = pipe::Wan22TextEncoder::create(ctx, std::make_shared<const SafetensorsFile>(*text_file), cp.config.text, opts);
  ZT_REQUIRE_OK(text);
  const auto encode_text = [&](std::vector<std::int64_t> ids, std::vector<std::uint8_t> mask) {
    ids.resize(opts.tokens, 0);
    mask.resize(opts.tokens, 0);
    auto encoded = text->encode(ids, mask);
    ZT_REQUIRE_OK(encoded);
    return std::move(encoded).value();
  };
  const auto positive = encode_text(job.prompt_ids, job.prompt_mask);
  const auto negative = job.negative_ids.empty()
      ? std::vector<float>(opts.tokens * cp.config.model.text_dim, 0.0f)
      : encode_text(job.negative_ids, job.negative_mask);
  const wan::ModelGrid grid{(job.frames - 1) / 4 + 1, job.height / 8, job.width / 8};
  const auto n = std::size_t{grid.frames} * grid.height * grid.width;
  wan::VaeTensor rgb{{3, job.frames, job.height, job.width}, std::vector<float>(3ull * job.frames * job.height * job.width)};
  const auto pixels = std::size_t{job.height} * job.width;
  for (std::size_t c = 0; c < 3; ++c)
    std::copy_n(job.image.values.begin() + static_cast<std::ptrdiff_t>(c * pixels), pixels,
                rgb.values.begin() + static_cast<std::ptrdiff_t>(c * job.frames * pixels));
  auto vae_file = SafetensorsFile::open(cp.files.vae);
  ZT_REQUIRE_OK(vae_file);
  auto encoder_weights = wan::load_vae_encoder_weights(*vae_file, cp.config.vae);
  ZT_REQUIRE_OK(encoder_weights);
  auto encoder = pipe::Wan22VaeEncoder::create(ctx, *encoder_weights, cp.config.vae, rgb.shape);
  ZT_REQUIRE_OK(encoder);
  auto image = encoder->encode(rgb);
  ZT_REQUIRE_OK(image);
  std::vector<float> mask(4 * n, 0.0f);
  for (std::size_t c = 0; c < 4; ++c)
    std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(c * n), std::size_t{grid.height} * grid.width, 1.0f);
  std::vector<float> initial(16 * n);
  pipe::fill_initial_noise(static_cast<std::uint64_t>(job.seed), initial);
  auto high = SafetensorsFile::open(cp.files.high_expert);
  ZT_REQUIRE_OK(high);
  auto low = SafetensorsFile::open(cp.files.low_expert);
  ZT_REQUIRE_OK(low);
  auto transformer = pipe::Wan22Transformer::create(ctx, *high, *low, cp.config.model, grid);
  ZT_REQUIRE_OK(transformer);
  auto sampler = pipe::Wan22DeviceSampler::create(ctx, job.sampler, initial.size());
  ZT_REQUIRE_OK(sampler);
  pipe::DeviceCallbacks callbacks;
  callbacks.denoise = [&](const wan::SamplerStep& step, bool neg, host::BufferRef latent,
                          host::BufferRef velocity, const std::function<bool()>&) -> Status {
    std::vector<float> input(36 * n);
    ZT_REQUIRE_OK(ctx.download(*latent.buffer, latent.offset_bytes,
                               std::as_writable_bytes(std::span(input).first(16 * n))));
    std::copy(mask.begin(), mask.end(), input.begin() + static_cast<std::ptrdiff_t>(16 * n));
    std::copy(image->values.begin(), image->values.end(), input.begin() + static_cast<std::ptrdiff_t>(20 * n));
    auto output = transformer->forward(step.expert, input, neg ? negative : positive, step.timestep);
    ZT_REQUIRE_OK(output);
    return ctx.upload(*velocity.buffer, velocity.offset_bytes, std::as_bytes(std::span<const float>(*output)));
  };
  auto latent = sampler->run(initial, callbacks);
  ZT_REQUIRE_OK(latent);
  auto decoder_weights = wan::load_vae_decoder_weights(*vae_file, cp.config.vae);
  ZT_REQUIRE_OK(decoder_weights);
  auto decoder = pipe::Wan22VaeDecoder::create(ctx, *decoder_weights, cp.config.vae, {16, grid.frames, grid.height, grid.width});
  ZT_REQUIRE_OK(decoder);
  auto decoded = decoder->decode({{16, grid.frames, grid.height, grid.width}, std::move(latent).value()});
  ZT_REQUIRE_OK(decoded);
  std::vector<std::uint8_t> expected(decoded->values.size());
  const auto positions = decoded->shape.t * decoded->shape.h * decoded->shape.w;
  for (std::size_t p = 0; p < positions; ++p)
    for (std::size_t c = 0; c < 3; ++c)
      expected[3 * p + c] = static_cast<std::uint8_t>(std::clamp((decoded->values[c * positions + p] + 1.0f) * 127.5f, 0.0f, 255.0f));
  return expected;
}

bool ffmpeg_available() {
#ifdef _WIN32
  return std::system("ffmpeg -version >NUL 2>&1") == 0;
#else
  return std::system("ffmpeg -version >/dev/null 2>&1") == 0;
#endif
}

}  // namespace

ZT_TEST(wan22_pipeline, the_initial_noise_replays_the_legacy_torch_stream) {
  const std::filesystem::path golden =
      std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "wan22_noise_golden.json";
  std::ifstream in(golden, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* schema = doc->find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string("zethus.wan22-noise-golden/1"));
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  ZT_CHECK_EQ(cases->as_array().size(), std::size_t{11});

  // The stream and the kernel's thread-element mapping are exact; the residual is the device's
  // fast sin/cos, which a host libm answers a ulp away. The gates state what was measured
  // against the captured wheel (torch 2.12.0a0+rocm7.13): every pinned element within 1e-3
  // absolute, the vectors within 1e-5 relative L2, and at least 15 percent of the bits exact.
  std::uint64_t pinned = 0, exact_bits = 0;
  double worst_abs = 0.0, squares = 0.0, want_squares = 0.0;
  std::string worst_where;
  double worst_want = 0.0, worst_have = 0.0;
  for (const json::Value& c : cases->as_array()) {
    // the parser leaves u64 empty for a negative number, so the seed reads from its exact text
    const std::int64_t seed = std::stoll(c.find("seed")->as_number().text);
    const std::size_t numel = static_cast<std::size_t>(c.find("numel")->as_number().u64);
    const std::vector<json::Value>& bits = c.find("bits")->as_array();
    const std::vector<json::Value>* anchors = nullptr;
    if (const json::Value* sparse = c.find("anchors"); sparse != nullptr) {
      anchors = &sparse->as_array();
      ZT_REQUIRE_EQ(anchors->size(), bits.size());
    } else {
      ZT_REQUIRE_EQ(bits.size(), numel);
    }
    std::vector<float> got(numel);
    pipe::fill_initial_noise(static_cast<std::uint64_t>(seed), got);
    for (std::size_t i = 0; i < bits.size(); ++i) {
      const std::size_t element = anchors != nullptr ? static_cast<std::size_t>((*anchors)[i].as_number().u64) : i;
      const std::string& hex = bits[i].as_string();
      ZT_REQUIRE_EQ(hex.size(), std::size_t{8});
      const std::uint32_t word = static_cast<std::uint32_t>(std::stoul(hex, nullptr, 16));
      float want = 0.0f;
      std::memcpy(&want, &word, 4);
      std::uint32_t have_word = 0;
      std::memcpy(&have_word, &got[element], 4);
      ++pinned;
      if (have_word == word) ++exact_bits;
      const double diff = std::fabs(static_cast<double>(got[element]) - static_cast<double>(want));
      if (diff > worst_abs) {
        worst_abs = diff;
        worst_where = "seed " + std::to_string(seed) + " numel " + std::to_string(numel) + " element " +
                      std::to_string(element) + " bits " + hex;
        worst_want = static_cast<double>(want);
        worst_have = static_cast<double>(got[element]);
      }
      squares += diff * diff;
      want_squares += static_cast<double>(want) * static_cast<double>(want);
    }
  }
  ZT_CHECK_EQ(pinned, std::uint64_t{404938});
  if (worst_abs > 2e-3) {
    zt::record_failure(__FILE__, __LINE__, "worst absolute noise delta " + std::to_string(worst_abs) +
                       " at " + worst_where + " want " + std::to_string(worst_want) + " have " +
                       std::to_string(worst_have));
  }
  ZT_CHECK(worst_abs <= 2e-3);
  ZT_CHECK(std::sqrt(squares / want_squares) <= 1e-5);
  ZT_CHECK(static_cast<double>(exact_bits) / static_cast<double>(pinned) >= 0.15);
}

ZT_TEST(wan22_pipeline, from_checkpoints_refuses_a_missing_file) {
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_missing");
  cp.files.low_expert = zt::scratch_dir() / "wan22_pipe_no_such_low.safetensors";
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_CHECK(!runner);
}

ZT_TEST(wan22_pipeline, run_refuses_invalid_jobs) {
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_invalid");
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_REQUIRE_OK(runner);

  auto bad_frames = tiny_job("wan22_pipe_bad_frames");
  bad_frames.frames = 6;  // not 4k+1
  ZT_CHECK_ERR(runner->run(bad_frames, {}), Errc::InvalidArgument);

  auto bad_size = tiny_job("wan22_pipe_bad_size");
  bad_size.width = 17;  // not a multiple of 16
  ZT_CHECK_ERR(runner->run(bad_size, {}), Errc::InvalidArgument);

  auto no_prompt = tiny_job("wan22_pipe_no_prompt");
  no_prompt.prompt_ids.clear();
  ZT_CHECK_ERR(runner->run(no_prompt, {}), Errc::InvalidArgument);

  auto bad_image = tiny_job("wan22_pipe_bad_image");
  bad_image.image.shape = {3, 1, 8, 8};  // does not match the job's 16x16
  bad_image.image.values.resize(3 * 8 * 8);
  ZT_CHECK_ERR(runner->run(bad_image, {}), Errc::InvalidArgument);

  auto short_image = tiny_job("wan22_pipe_short_image");
  short_image.image.values.pop_back();
  ZT_CHECK_ERR(runner->run(short_image, {}), Errc::InvalidArgument);

  auto nonfinite_image = tiny_job("wan22_pipe_nonfinite_image");
  nonfinite_image.image.values[0] = std::nanf("");
  ZT_CHECK_ERR(runner->run(nonfinite_image, {}), Errc::InvalidArgument);

  auto out_of_range_image = tiny_job("wan22_pipe_image_range");
  out_of_range_image.image.values[0] = 1.1f;
  ZT_CHECK_ERR(runner->run(out_of_range_image, {}), Errc::InvalidArgument);

  auto bad_fps = tiny_job("wan22_pipe_bad_fps");
  bad_fps.fps = std::nan("");
  ZT_CHECK_ERR(runner->run(bad_fps, {}), Errc::InvalidArgument);
  bad_fps.fps = 0.0;
  ZT_CHECK_ERR(runner->run(bad_fps, {}), Errc::InvalidArgument);

  auto too_large = tiny_job("wan22_pipe_large");
  too_large.width = 0xfffffff0u;
  too_large.height = 0xfffffff0u;
  too_large.image.shape = {3, 1, too_large.height, too_large.width};
  ZT_CHECK_ERR(runner->run(too_large, {}), Errc::LimitExceeded);
}

ZT_TEST(wan22_pipeline, a_whole_tiny_run_muxes_a_video_and_reports_its_phases) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_full");
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_REQUIRE_OK(runner);

  auto job = tiny_job("wan22_pipe_full");
  std::vector<std::string> phases;
  std::uint32_t last_step = 0, total = 0;
  pipe::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) { phases.emplace_back(name); };
  callbacks.step = [&](std::uint32_t step, std::uint32_t t, double seconds) {
    ZT_CHECK_EQ(step, last_step + 1);
    ZT_CHECK(seconds > 0.0);
    last_step = step;
    total = t;
  };
  auto result = runner->run(job, callbacks);
  ZT_REQUIRE_OK(result);

  ZT_CHECK_EQ(result->frames_out, 5u);
  ZT_CHECK_EQ(result->width_out, 16u);
  ZT_CHECK_EQ(result->height_out, 16u);
  ZT_CHECK(result->file_size_bytes > 0);
  ZT_CHECK(std::filesystem::exists(result->output_file));
  ZT_CHECK_EQ(last_step, job.sampler.steps);
  ZT_CHECK_EQ(total, job.sampler.steps);

  const std::vector<std::string> expected{"text_encode", "image_encode", "denoise", "vae_decode", "export", "done"};
  ZT_CHECK_EQ(phases.size(), expected.size());
  for (std::size_t i = 0; i < expected.size() && i < phases.size(); ++i) ZT_CHECK_EQ(phases[i], expected[i]);
  ZT_CHECK(result->timings.total_ms > 0.0);
  const auto decoded_file = job.work_dir / "decoded.rgb24";
  const std::vector<std::string> decode_args{
      "-y", "-i", job.output_file.string(), "-f", "rawvideo", "-pix_fmt", "rgb24", decoded_file.string()};
  ZT_REQUIRE_OK(ltx25::run_mux_program(job.ffmpeg, decode_args, nullptr, std::chrono::seconds(30)));
  ZT_CHECK_EQ(std::filesystem::file_size(decoded_file), 5ull * 16 * 16 * 3);
  std::error_code ec;
  std::filesystem::remove(decoded_file, ec);
  std::filesystem::remove(job.output_file, ec);
}

ZT_TEST(wan22_pipeline, the_same_seed_muxes_identical_bytes) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_det");
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_REQUIRE_OK(runner);

  const auto read_bytes = [](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };
  auto first = tiny_job("wan22_pipe_det_a");
  auto a = runner->run(first, {});
  ZT_REQUIRE_OK(a);
  const auto bytes_a = read_bytes(first.output_file);

  auto second = tiny_job("wan22_pipe_det_b");
  second.seed = first.seed;
  auto b = runner->run(second, {});
  ZT_REQUIRE_OK(b);
  const auto bytes_b = read_bytes(second.output_file);

  ZT_CHECK(!bytes_a.empty());
  ZT_CHECK_EQ(bytes_a.size(), bytes_b.size());
  ZT_CHECK(bytes_a == bytes_b);
  std::error_code ec;
  std::filesystem::remove(first.output_file, ec);
  std::filesystem::remove(second.output_file, ec);
}

ZT_TEST(wan22_pipeline, device_boundary_matches_host_rgb_on_nonsquare_multiframe_grids) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  auto cp = make_checkpoints("wan22_pipe_boundary");
  for (std::uint32_t variant = 0; variant < 2; ++variant) {
    auto job = tiny_job("wan22_pipe_boundary_" + std::to_string(variant));
    job.width = variant == 0 ? 32 : 48;
    job.height = variant == 0 ? 48 : 32;
    job.frames = variant == 0 ? 9 : 5;
    job.seed += variant;
    job.image.shape = {3, 1, job.height, job.width};
    job.image.values = ramp(3ull * job.height * job.width, 31 + variant, 0.4f);
    if (variant == 1) {
      job.negative_ids.clear();
      job.negative_mask.clear();
      job.sampler.high_guidance = job.sampler.low_guidance = 1.0f;
    }
    const auto expected = host_boundary_rgb(cp, job);
    auto ctx = context();
    auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
    ZT_REQUIRE_OK(runner);
    std::uint64_t allocations = 0;
    bool exporting = false;
    std::vector<std::uint8_t> actual;
    pipe::PipelineCallbacks callbacks;
    callbacks.step = [&](std::uint32_t step, std::uint32_t, double) {
      if (step == 1) allocations = ctx.allocation_stats().allocations;
      else ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    };
    callbacks.phase = [&](const char* phase) { exporting = std::string(phase) == "export"; };
    callbacks.cancelled = [&] {
      if (exporting && actual.empty()) {
        std::ifstream in(job.work_dir / "frames.rgb24", std::ios::binary);
        actual.assign(std::istreambuf_iterator<char>(in), {});
      }
      return false;
    };
    ZT_REQUIRE_OK(runner->run(job, callbacks));
    ZT_CHECK_EQ(actual.size(), expected.size());
    ZT_CHECK(actual == expected);
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, 0u);
    std::error_code ec;
    std::filesystem::remove(job.output_file, ec);
  }
}

ZT_TEST(wan22_pipeline, cancelled_layout_drains_and_the_runner_can_retry) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  auto cp = make_checkpoints("wan22_pipe_layout_cancel");
  auto ctx = context();
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_REQUIRE_OK(runner);
  struct Gate : host::OpGate {
    bool after;
    std::uint32_t packs{0};
    explicit Gate(bool a) : after(a) {}
    bool input_pack(const zethus_op_desc& d) const {
      return d.kind == ZETHUS_OP_HEADS_MERGE && d.heads == 36 && d.head_dim == 2;
    }
    Status before_op(const zethus_op_desc& d) override {
      if (!after && input_pack(d) && ++packs == 2)
        return make_error(Errc::Cancelled, "layout before-op cancellation");
      return {};
    }
    Status after_op(const zethus_op_desc& d) override {
      if (after && input_pack(d) && ++packs == 2)
        return make_error(Errc::Cancelled, "layout after-op cancellation");
      return {};
    }
  };
  auto job = tiny_job("wan22_pipe_layout_cancel");
  for (bool after : {false, true}) {
    Gate gate(after);
    auto* previous = ctx.set_op_gate(&gate);
    auto cancelled = runner->run(job, {});
    ctx.set_op_gate(previous);
    ZT_CHECK_ERR(cancelled, Errc::Cancelled);
    ZT_CHECK_EQ(gate.packs, 2u);
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, 0u);
    ZT_REQUIRE_OK(runner->run(job, {}));
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, 0u);
  }
  std::error_code ec;
  std::filesystem::remove(job.output_file, ec);
}

ZT_TEST(wan22_pipeline, a_cancel_before_the_denoise_ends_cancelled) {
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_cancel");
  bool cancelled = false;
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, [&] { return cancelled; }, cp.config);
  ZT_REQUIRE_OK(runner);

  auto job = tiny_job("wan22_pipe_cancel");
  pipe::PipelineCallbacks callbacks;
  callbacks.cancelled = [&] { return cancelled; };
  callbacks.phase = [&](const char* name) {
    if (std::string(name) == "denoise") cancelled = true;  // cancel as the denoise begins
  };
  auto result = runner->run(job, callbacks);
  ZT_CHECK_ERR(result, Errc::Cancelled);
}

#if defined(_WIN32)
namespace {

// A checkpoint is mapped for as long as a writer cannot open it: the core maps with FILE_SHARE_READ alone.
bool a_writer_can_open(const std::filesystem::path& path) {
  const HANDLE handle = ::CreateFileW(path.c_str(), GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return false;
  ::CloseHandle(handle);
  return true;
}

}  // namespace
#endif

// Z-819: one stage's checkpoints in host RAM at a time. When a stage is announced nothing is mapped - each stage
// opens what it reads and closes it before the next is announced - and the denoise holds its two experts and
// nothing else while it runs. (The old runner opened all four at construction and kept them to the end of the job.)
ZT_TEST(wan22_pipeline, each_stage_maps_only_its_own_checkpoints_and_unmaps_before_the_next) {
#if defined(_WIN32)
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  auto ctx = context();
  auto cp = make_checkpoints("wan22_pipe_unmap");
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, cp.files, {}, cp.config);
  ZT_REQUIRE_OK(runner);

  const std::vector<std::pair<const char*, std::filesystem::path>> checkpoints{
      {"text_encoder", cp.files.text_encoder}, {"vae", cp.files.vae},
      {"high_expert", cp.files.high_expert}, {"low_expert", cp.files.low_expert}};
  const auto still_mapped = [&] {
    std::string held;
    for (const auto& [name, path] : checkpoints) {
      if (a_writer_can_open(path)) continue;
      if (!held.empty()) held += ",";
      held += name;
    }
    return held;
  };

  auto job = tiny_job("wan22_pipe_unmap");
  std::string announced_with_a_mapping;  // "phase:what was mapped" for every stage that began with one still held
  std::string denoise_steps_holding_more;  // what a denoise step held beyond its two experts
  pipe::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) {
    if (const std::string held = still_mapped(); !held.empty()) announced_with_a_mapping += std::string(name) + ":" + held + " ";
  };
  callbacks.step = [&](std::uint32_t, std::uint32_t, double) {
    if (const std::string held = still_mapped(); held != "high_expert,low_expert") denoise_steps_holding_more += held + " ";
  };
  auto result = runner->run(job, callbacks);
  ZT_REQUIRE_OK(result);
  ZT_CHECK_EQ(announced_with_a_mapping, std::string());
  ZT_CHECK_EQ(denoise_steps_holding_more, std::string());
  ZT_CHECK_EQ(still_mapped(), std::string());
  std::error_code ec;
  std::filesystem::remove(job.output_file, ec);
#else
  ZT_SKIP("the mapping probe reads a Windows sharing rule");
#endif
}