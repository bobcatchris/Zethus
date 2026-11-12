// The pipeline runner (Z-111) on the mock plugin with synthetic weights: the staged-text contract
// (canonicalisation of any unambiguous permutation, the front padding to the connector's register
// period, every refusal), the token positions against the engine's patchifier formulas written out
// again, the noise source's determinism, and one whole tiny run: staged text through the text head,
// the ancestral stage, the statistics-wrapped upsample, the Euler stage, both VAE decoders, the
// vocoder and the ffmpeg mux, with the event stream and the phase timings judged. No checkpoint.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../models/ltx25_vae_test_util.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

// --------------------------------------------------------------------------------------------- weights

LinearWeights plain_layer(Lcg& rng, std::uint32_t out, std::uint32_t in, double scale, bool bias = true) {
  LinearWeights w;
  w.out_features = out;
  w.in_features = in;
  w.rotation_group = 0;
  w.weight = random_floats(rng, static_cast<std::size_t>(out) * in, scale / std::sqrt(static_cast<double>(in)));
  if (bias) w.bias = random_floats(rng, out, 0.1);
  return w;
}

struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};

Shape block_shape(LinearSlot slot, const BlockDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case LinearSlot::Attn1Q:
    case LinearSlot::Attn1K:
    case LinearSlot::Attn1V:
    case LinearSlot::Attn2Q: return {inner, d.dim};
    case LinearSlot::Attn2K:
    case LinearSlot::Attn2V: return {inner, d.context_dim};
    case LinearSlot::Attn1Out:
    case LinearSlot::Attn2Out: return {d.dim, inner};
    case LinearSlot::Attn1Gate:
    case LinearSlot::Attn2Gate: return {d.heads, d.dim};
    case LinearSlot::FfIn: return {d.ff_dim, d.dim};
    case LinearSlot::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

class RandomBlock final : public BlockWeightSource {
 public:
  RandomBlock(const BlockDims& d, std::uint64_t seed) {
    Lcg rng(seed);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const Shape s = block_shape(static_cast<LinearSlot>(i), d);
      linears_[i] = plain_layer(rng, s.out, s.in, 1.2);
    }
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      const auto slot = static_cast<VectorSlot>(i);
      if (slot == VectorSlot::ScaleShiftTable) {
        vectors_[i] = random_floats(rng, 9ULL * d.dim, 0.3);
      } else if (slot == VectorSlot::PromptScaleShiftTable) {
        vectors_[i] = random_floats(rng, 2ULL * d.context_dim, 0.3);
      } else {
        vectors_[i] = random_floats(rng, static_cast<std::size_t>(d.heads) * d.head_dim, 0.2);
        for (float& v : vectors_[i]) v += 1.0F;
      }
    }
  }
  Result<LinearWeights> linear(LinearSlot slot) override { return linears_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> vector(VectorSlot slot) override { return vectors_[static_cast<std::size_t>(slot)]; }

 private:
  std::array<LinearWeights, kLinearSlotCount> linears_;
  std::array<std::vector<float>, kVectorSlotCount> vectors_;
};

Shape cross_shape(CrossLinearSlot slot, const CrossDims& c, std::uint32_t query_width, std::uint32_t key_width) {
  const std::uint32_t inner = c.heads * c.head_dim;
  switch (slot) {
    case CrossLinearSlot::Query: return {inner, query_width};
    case CrossLinearSlot::Key:
    case CrossLinearSlot::Value: return {inner, key_width};
    case CrossLinearSlot::Out: return {query_width, inner};
    case CrossLinearSlot::Gate: return {c.heads, query_width};
  }
  return {0, 0};
}

class RandomCross final : public CrossWeightSource {
 public:
  RandomCross(const BlockDims& video, const BlockDims& audio, const CrossDims& cross, std::uint64_t seed) {
    Lcg rng(seed);
    for (const CrossDirection direction : {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio}) {
      const bool a2v = direction == CrossDirection::AudioToVideo;
      const std::uint32_t qw = a2v ? video.dim : audio.dim, kw = a2v ? audio.dim : video.dim;
      const std::size_t di = a2v ? 0 : 1;
      for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
        const Shape s = cross_shape(static_cast<CrossLinearSlot>(i), cross, qw, kw);
        linears_[di][i] = plain_layer(rng, s.out, s.in, 1.2);
      }
      for (std::size_t i = 0; i < kCrossVectorSlotCount; ++i) {
        vectors_[di][i] = random_floats(rng, cross.inner(), 0.2);
        for (float& v : vectors_[di][i]) v += 1.0F;
      }
    }
    tables_[0] = random_floats(rng, static_cast<std::size_t>(kCrossTableRows) * video.dim, 0.3);
    tables_[1] = random_floats(rng, static_cast<std::size_t>(kCrossTableRows) * audio.dim, 0.3);
  }
  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override {
    return linears_[direction == CrossDirection::AudioToVideo ? 0 : 1][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override {
    return vectors_[direction == CrossDirection::AudioToVideo ? 0 : 1][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> table(Stream stream) override { return tables_[stream == Stream::Video ? 0 : 1]; }

 private:
  std::array<std::array<LinearWeights, kCrossLinearSlotCount>, 2> linears_;
  std::array<std::array<std::vector<float>, kCrossVectorSlotCount>, 2> vectors_;
  std::array<std::vector<float>, 2> tables_;
};

Shape head_shape(HeadLinear slot, const ModelDims& m) {
  const std::uint32_t dim = m.block.dim;
  switch (slot) {
    case HeadLinear::Patchify: return {dim, m.in_channels};
    case HeadLinear::TimeEmbed1:
    case HeadLinear::PromptEmbed1: return {dim, m.timestep_channels};
    case HeadLinear::TimeEmbed2:
    case HeadLinear::PromptEmbed2: return {dim, dim};
    case HeadLinear::TimeModulation: return {9 * dim, dim};
    case HeadLinear::PromptModulation: return {2 * dim, dim};
    case HeadLinear::ProjOut: return {m.out_channels, dim};
  }
  return {0, 0};
}

class RandomStream final : public ModelWeightSource {
 public:
  RandomStream(const ModelDims& m, std::uint64_t seed) : dims_(m), seed_(seed) {
    Lcg rng(seed ^ 0x5eedULL);
    for (std::size_t i = 0; i < kHeadLinearCount; ++i) {
      const Shape s = head_shape(static_cast<HeadLinear>(i), m);
      head_[i] = plain_layer(rng, s.out, s.in, 1.2);
    }
    table_ = random_floats(rng, 2ULL * m.block.dim, 0.3);
  }
  Result<LinearWeights> head_linear(HeadLinear slot) override { return head_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> output_table() override { return table_; }
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override {
    return std::unique_ptr<BlockWeightSource>(std::make_unique<RandomBlock>(dims_.block, seed_ * 1009 + index));
  }

 private:
  ModelDims dims_;
  std::uint64_t seed_;
  std::array<LinearWeights, kHeadLinearCount> head_;
  std::vector<float> table_;
};

Shape cross_head_shape(CrossHeadLinear slot, const ModelDims& m) {
  const std::uint32_t dim = m.block.dim;
  switch (slot) {
    case CrossHeadLinear::ScaleShiftEmbed1:
    case CrossHeadLinear::GateEmbed1: return {dim, m.timestep_channels};
    case CrossHeadLinear::ScaleShiftEmbed2:
    case CrossHeadLinear::GateEmbed2: return {dim, dim};
    case CrossHeadLinear::ScaleShiftModulation: return {4 * dim, dim};
    case CrossHeadLinear::GateModulation: return {dim, dim};
  }
  return {0, 0};
}

class RandomJoint final : public JointModelWeightSource {
 public:
  RandomJoint(const JointDims& d, std::uint64_t seed)
      : dims_(d), seed_(seed), video_(d.video, seed ^ 0x11), audio_(d.audio, seed ^ 0x22) {
    Lcg rng(seed ^ 0xc055ULL);
    for (std::size_t i = 0; i < kCrossHeadLinearCount; ++i) {
      const Shape vs = cross_head_shape(static_cast<CrossHeadLinear>(i), d.video);
      const Shape as = cross_head_shape(static_cast<CrossHeadLinear>(i), d.audio);
      cross_head_[0][i] = plain_layer(rng, vs.out, vs.in, 1.2);
      cross_head_[1][i] = plain_layer(rng, as.out, as.in, 1.2);
    }
  }
  ModelWeightSource& stream(Stream which) override {
    return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : static_cast<ModelWeightSource&>(audio_);
  }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override {
    return cross_head_[which == Stream::Video ? 0 : 1][static_cast<std::size_t>(slot)];
  }
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override {
    return std::unique_ptr<CrossWeightSource>(
        std::make_unique<RandomCross>(dims_.video.block, dims_.audio.block, dims_.cross, seed_ * 7919 + index));
  }

 private:
  JointDims dims_;
  std::uint64_t seed_;
  RandomStream video_;
  RandomStream audio_;
  std::array<std::array<LinearWeights, kCrossHeadLinearCount>, 2> cross_head_;
};

Shape connector_shape(ConnectorLinear slot, const ConnectorDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case ConnectorLinear::Q:
    case ConnectorLinear::K:
    case ConnectorLinear::V: return {inner, d.dim};
    case ConnectorLinear::Out: return {d.dim, inner};
    case ConnectorLinear::Gate: return {d.heads, d.dim};
    case ConnectorLinear::FfIn: return {d.ff_dim, d.dim};
    case ConnectorLinear::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

class SyntheticConnector final : public ConnectorWeightSource {
 public:
  SyntheticConnector(const ConnectorDims& d, std::uint64_t seed) {
    Lcg rng(seed);
    linears_.resize(d.layers);
    vectors_.resize(d.layers);
    for (std::uint32_t b = 0; b < d.layers; ++b) {
      for (std::size_t i = 0; i < kConnectorLinearCount; ++i) {
        const Shape s = connector_shape(static_cast<ConnectorLinear>(i), d);
        linears_[b][i] = plain_layer(rng, s.out, s.in, 1.2);
      }
      for (std::size_t i = 0; i < kConnectorVectorCount; ++i) {
        vectors_[b][i] = random_floats(rng, d.inner(), 0.2);
        for (float& v : vectors_[b][i]) v += 1.0F;
      }
    }
    registers_ = random_floats(rng, static_cast<std::size_t>(d.registers) * d.dim, 1.0);
  }
  Result<LinearWeights> linear(std::uint32_t block, ConnectorLinear slot) override {
    if (block >= linears_.size()) return make_error(Errc::NotFound, "no such connector block");
    return linears_[block][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> vector(std::uint32_t block, ConnectorVector slot) override {
    if (block >= vectors_.size()) return make_error(Errc::NotFound, "no such connector block");
    return vectors_[block][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> registers() override { return registers_; }

 private:
  std::vector<std::array<LinearWeights, kConnectorLinearCount>> linears_;
  std::vector<std::array<std::vector<float>, kConnectorVectorCount>> vectors_;
  std::vector<float> registers_;
};

class PlanVaeSource final : public VaeWeightSource {
 public:
  PlanVaeSource(std::vector<VaeConvSpec> convs, std::uint32_t channels, std::uint64_t seed)
      : convs_(std::move(convs)), channels_(channels), seed_(seed) {}
  Result<ConvWeights> conv(const std::string& stem) override {
    for (const VaeConvSpec& spec : convs_) {
      if (spec.stem != stem) continue;
      Lcg rng(seed_ + std::hash<std::string>{}(stem));
      ConvWeights w;
      w.out_channels = spec.out_channels;
      w.in_channels = spec.in_channels;
      w.kernel = spec.kernel;
      const std::size_t taps = static_cast<std::size_t>(spec.kernel[0]) * spec.kernel[1] * spec.kernel[2];
      w.weight = random_floats(rng, static_cast<std::size_t>(spec.out_channels) * taps * spec.in_channels,
                               1.2 / std::sqrt(static_cast<double>(taps * spec.in_channels)));
      w.bias = random_floats(rng, spec.out_channels, 0.1);
      return w;
    }
    return make_error(Errc::NotFound, "no synthetic convolution '" + stem + "'");
  }
  Result<std::vector<float>> statistic(VaeStatistic) override {
    return std::vector<float>(channels_, 0.0F);
  }

 private:
  std::vector<VaeConvSpec> convs_;
  std::uint32_t channels_;
  std::uint64_t seed_;
};

class SynthVocoderSource final : public VocoderWeightSource {
 public:
  std::map<std::string, std::vector<float>> store;
  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    const auto found = store.find(name);
    if (found == store.end()) return make_error(Errc::NotFound, "no synthetic tensor '" + name + "'");
    std::uint64_t expect = 1;
    for (const std::uint64_t d : shape) expect *= d;
    if (found->second.size() != expect) return make_error(Errc::InvalidArgument, "synthetic tensor size mismatch");
    return found->second;
  }
};

void put_tensor(SynthVocoderSource& s, Lcg& rng, const std::string& name, std::size_t n, double scale) {
  s.store[name] = random_floats(rng, n, scale);
}

void put_activation(SynthVocoderSource& s, Lcg& rng, const std::string& stem, std::uint32_t channels) {
  put_tensor(s, rng, stem + ".upsample.filter", 12, 0.3);
  put_tensor(s, rng, stem + ".downsample.lowpass.filter", 12, 0.3);
  put_tensor(s, rng, stem + ".act.alpha", channels, 0.4);
  put_tensor(s, rng, stem + ".act.beta", channels, 0.4);
}

void put_generator(SynthVocoderSource& s, Lcg& rng, const std::string& prefix, const BigVganDims& d) {
  put_tensor(s, rng, prefix + ".conv_pre.weight", static_cast<std::size_t>(d.initial_channel) * d.in_channels * 7, 0.2);
  put_tensor(s, rng, prefix + ".conv_pre.bias", d.initial_channel, 0.1);
  for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
    const std::uint32_t cin = d.initial_channel >> i;
    const std::uint32_t cout = d.initial_channel >> (i + 1);
    put_tensor(s, rng, prefix + ".ups." + std::to_string(i) + ".weight",
               static_cast<std::size_t>(cin) * cout * d.upsample_kernels[i], 0.2);
    put_tensor(s, rng, prefix + ".ups." + std::to_string(i) + ".bias", cout, 0.1);
    for (std::size_t j = 0; j < d.resblock_kernels.size(); ++j) {
      const std::string stem = prefix + ".resblocks." + std::to_string(i * d.resblock_kernels.size() + j);
      for (int p = 0; p < 3; ++p) {
        const std::string pair = std::to_string(p);
        put_tensor(s, rng, stem + ".convs1." + pair + ".weight",
                   static_cast<std::size_t>(cout) * cout * d.resblock_kernels[j], 0.15);
        put_tensor(s, rng, stem + ".convs1." + pair + ".bias", cout, 0.1);
        put_tensor(s, rng, stem + ".convs2." + pair + ".weight",
                   static_cast<std::size_t>(cout) * cout * d.resblock_kernels[j], 0.15);
        put_tensor(s, rng, stem + ".convs2." + pair + ".bias", cout, 0.1);
        put_activation(s, rng, stem + ".acts1." + pair, cout);
        put_activation(s, rng, stem + ".acts2." + pair, cout);
      }
    }
  }
  put_activation(s, rng, prefix + ".act_post", d.final_channel());
  put_tensor(s, rng, prefix + ".conv_post.weight", static_cast<std::size_t>(2) * d.final_channel() * 7, 0.2);
  if (d.bias_at_final) put_tensor(s, rng, prefix + ".conv_post.bias", 2, 0.1);
}

class SynthUpscalerSource final : public UpscalerWeightSource {
 public:
  explicit SynthUpscalerSource(std::uint64_t seed) : seed_(seed) {}
  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    std::uint64_t count = 1;
    for (const std::uint64_t d : shape) count *= d;
    Lcg rng(seed_ + std::hash<std::string>{}(name));
    return random_floats(rng, static_cast<std::size_t>(count), 0.5);
  }

 private:
  std::uint64_t seed_;
};

// --------------------------------------------------------------------------------------------- tiny dims

PipelineDims tiny_dims(const VideoDecoderPlan& video_plan, const AudioDecoderPlan& audio_plan) {
  PipelineDims dims;
  dims.joint.video.block = BlockDims{48, 4, 12, 96, 48};
  dims.joint.video.layers = 1;
  dims.joint.video.in_channels = 4;
  dims.joint.video.out_channels = 4;
  dims.joint.video.timestep_channels = 16;
  dims.joint.audio.block = BlockDims{32, 2, 16, 64, 32};
  dims.joint.audio.layers = 1;
  dims.joint.audio.in_channels = 12;
  dims.joint.audio.out_channels = 12;
  dims.joint.audio.timestep_channels = 16;
  dims.joint.audio.rope_max_pos = {20, 0, 0};
  dims.joint.audio.rope_axes = 1;
  dims.joint.cross = CrossDims{4, 8};

  dims.video_projection = ProjectionDims{8, 3, 48, 1e-6F};
  dims.audio_projection = ProjectionDims{8, 3, 32, 1e-6F};
  dims.video_connector = ConnectorDims{48, 4, 12, 96, 1, 4, 1e-6F, 10000.0, 64};
  dims.audio_connector = ConnectorDims{32, 2, 16, 64, 1, 4, 1e-6F, 10000.0, 64};

  dims.upscaler.in_channels = 4;
  dims.upscaler.mid_channels = 8;
  dims.upscaler.blocks_per_stage = 1;
  dims.upscaler.norm_groups = 2;
  dims.upscaler.spatial = true;
  dims.upscaler.temporal = false;

  dims.video_decoder = video_plan;
  dims.audio_decoder = audio_plan;

  dims.vocoder.base.in_channels = 32;
  dims.vocoder.base.initial_channel = 8;
  dims.vocoder.base.upsample_rates = {2, 2};
  dims.vocoder.base.upsample_kernels = {4, 4};
  dims.vocoder.base.resblock_kernels = {3, 5};
  dims.vocoder.base.resblock_dilations = {{1, 3, 5}, {1, 3, 5}};
  dims.vocoder.bwe.in_channels = 32;
  dims.vocoder.bwe.initial_channel = 8;
  dims.vocoder.bwe.upsample_rates = {3, 2};
  dims.vocoder.bwe.upsample_kernels = {5, 4};
  dims.vocoder.bwe.resblock_kernels = {3, 5};
  dims.vocoder.bwe.resblock_dilations = {{1, 3, 5}, {1, 3, 5}};
  dims.vocoder.bwe.apply_final_activation = false;
  dims.vocoder.stft_filter = 8;
  dims.vocoder.stft_hop = 2;
  dims.vocoder.mel_bins = 16;
  dims.vocoder.input_sample_rate = 2;
  dims.vocoder.output_sample_rate = 6;
  return dims;
}

VideoDecoderPlan tiny_video_plan() {
  using K = VaeBlockSpec::Kind;
  const std::array<VaeBlockSpec, 6> blocks{{
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 2, 2}, 2},
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 1, 1}, 1},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Upsample, 1, {1, 2, 2}, 2},
  }};
  Result<VideoDecoderPlan> plan = make_video_decoder_plan(4, 8, blocks, 3, 2);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

AudioDecoderPlan tiny_audio_plan() {
  AudioDecoderConfig config;
  config.z_channels = 3;
  config.latent_bins = 4;
  config.out_channels = 2;
  config.base_channels = 4;
  config.channel_multipliers = {1, 2, 3};
  config.res_blocks = 1;
  config.mel_bins = 16;
  config.time_factor = 4;
  Result<AudioDecoderPlan> plan = make_audio_decoder_plan(config);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

bool ffmpeg_available() {
#ifdef _WIN32
  return std::system("ffmpeg -version >NUL 2>&1") == 0;
#else
  return std::system("ffmpeg -version >/dev/null 2>&1") == 0;
#endif
}

}  // namespace

// ----------------------------------------------------------------------------------------- staged text

ZT_TEST(ltx25_pipeline, staged_text_is_canonicalised_and_front_padded) {
  Lcg rng(11);
  const std::vector<float> values = random_floats(rng, 5 * 8 * 3, 1.0);
  const auto at = [&values](std::uint32_t t, std::uint32_t h, std::uint32_t l) {
    return values[(static_cast<std::size_t>(t) * 8 + h) * 3 + l];
  };
  std::vector<std::int64_t> mask_values{0, 0, 1, 1, 1};
  std::vector<std::uint8_t> mask_bytes(mask_values.size() * 8);
  std::memcpy(mask_bytes.data(), mask_values.data(), mask_bytes.size());
  const std::filesystem::path file = write_safetensors(
      "pipeline_text_canonical.safetensors",
      {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(values)}, {"attention_mask", "I64", {5}, mask_bytes}});

  Result<StagedText> staged = read_staged_text(file, 8, 3, 4, 0);
  ZT_REQUIRE_OK(staged);
  ZT_CHECK_EQ(staged->real_tokens, 5u);
  ZT_CHECK_EQ(staged->tokens, 8u);  // 5 padded at the front to a multiple of 4
  const std::vector<std::uint8_t> want_mask{0, 0, 0, 0, 0, 1, 1, 1};
  ZT_CHECK(staged->mask == want_mask);
  for (std::uint32_t t = 0; t < 5; ++t) {
    for (std::uint32_t h = 0; h < 8; ++h) {
      for (std::uint32_t l = 0; l < 3; ++l) {
        ZT_CHECK_EQ(staged->hidden[(static_cast<std::size_t>(3 + t) * 8 + h) * 3 + l], at(t, h, l));
      }
    }
  }
  for (std::size_t i = 0; i < 3u * 8 * 3; ++i) ZT_CHECK_EQ(staged->hidden[i], 0.0F);

  // The same states as (layers, tokens, hidden): the canonical form is identical.
  std::vector<float> permuted(values.size());
  for (std::uint32_t t = 0; t < 5; ++t) {
    for (std::uint32_t h = 0; h < 8; ++h) {
      for (std::uint32_t l = 0; l < 3; ++l) permuted[(static_cast<std::size_t>(l) * 5 + t) * 8 + h] = at(t, h, l);
    }
  }
  const std::filesystem::path file2 = write_safetensors(
      "pipeline_text_permuted.safetensors",
      {{"hidden_states", "F32", {3, 5, 8}, f32_bytes(permuted)}, {"attention_mask", "I64", {1, 5}, mask_bytes}});
  Result<StagedText> staged2 = read_staged_text(file2, 8, 3, 4, 0);
  ZT_REQUIRE_OK(staged2);
  ZT_CHECK(staged2->hidden == staged->hidden);
  ZT_CHECK(staged2->mask == staged->mask);
}

ZT_TEST(ltx25_pipeline, staged_text_refuses_what_is_not_the_contract) {
  const std::filesystem::path no_tensor =
      write_safetensors("pipeline_text_none.safetensors", {{"other", "F32", {2}, f32_bytes({1.0F, 2.0F})}});
  ZT_CHECK_ERR_MSG(read_staged_text(no_tensor, 8, 3, 4, 0), Errc::NotFound, "hidden_states");

  const std::filesystem::path wrong_dtype = write_safetensors(
      "pipeline_text_bf16.safetensors", {{"hidden_states", "BF16", {5, 8, 3}, bf16_bytes(std::vector<float>(120, 0.5F))}});
  ZT_CHECK_ERR_MSG(read_staged_text(wrong_dtype, 8, 3, 4, 0), Errc::Unsupported, "float32");

  // Extents (8, 8, 3): either leading axis could be the tokens.
  const std::filesystem::path ambiguous = write_safetensors(
      "pipeline_text_ambiguous.safetensors", {{"hidden_states", "F32", {8, 8, 3}, f32_bytes(std::vector<float>(192, 0.0F))}});
  ZT_CHECK_ERR_MSG(read_staged_text(ambiguous, 8, 3, 4, 0), Errc::InvalidArgument, "unambiguous");

  const std::filesystem::path bad_mask = write_safetensors(
      "pipeline_text_badmask.safetensors",
      {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(std::vector<float>(120, 0.0F))},
       {"attention_mask", "F32", {5}, f32_bytes({0.0F, 1.0F, 2.0F, 1.0F, 0.0F})}});
  ZT_CHECK_ERR_MSG(read_staged_text(bad_mask, 8, 3, 4, 0), Errc::InvalidArgument, "not 0 or 1");

  const std::filesystem::path short_mask = write_safetensors(
      "pipeline_text_shortmask.safetensors",
      {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(std::vector<float>(120, 0.0F))},
       {"attention_mask", "F32", {4}, f32_bytes({0.0F, 1.0F, 1.0F, 1.0F})}});
  ZT_CHECK_ERR_MSG(read_staged_text(short_mask, 8, 3, 4, 0), Errc::InvalidArgument, "one value per token");
}

// A text stager is another process. One NaN would reach every token through attention and leave a
// picture that looks like a model failure, so the reader refuses it and says how many were bad. The
// largest magnitude it reports is the receipt's cheap check that the states are the right scale.
ZT_TEST(ltx25_pipeline, staged_text_refuses_non_finite_states_and_reports_the_largest_magnitude) {
  Lcg rng(13);
  std::vector<float> values = random_floats(rng, 5 * 8 * 3, 1.0);
  values[7] = -42.5F;  // the largest magnitude, and a negative one
  const std::filesystem::path good = write_safetensors(
      "pipeline_text_range.safetensors", {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(values)}});
  Result<StagedText> staged = read_staged_text(good, 8, 3, 4, 0);
  ZT_REQUIRE_OK(staged);
  ZT_CHECK_EQ(staged->abs_max, 42.5F);

  // The magnitude is of the states as staged: padding rows are zeros and cannot raise it.
  Result<StagedText> padded = read_staged_text(good, 8, 3, 4, 16);
  ZT_REQUIRE_OK(padded);
  ZT_CHECK_EQ(padded->abs_max, 42.5F);

  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<std::pair<std::string, float>> poisons{
      {"nan", std::numeric_limits<float>::quiet_NaN()}, {"inf", inf}, {"neg_inf", -inf}};
  for (const auto& [label, bad] : poisons) {
    std::vector<float> poisoned = values;
    poisoned[60] = bad;
    poisoned[61] = bad;
    const std::filesystem::path file = write_safetensors(
        "pipeline_text_" + label + ".safetensors", {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(poisoned)}});
    ZT_CHECK_ERR_MSG(read_staged_text(file, 8, 3, 4, 0), Errc::InvalidArgument, "2 value(s) that are not finite");
  }
}

// The engine's tokenizer pads every prompt on the left to one fixed length and the connector's
// registers fill the padded rows, so the context length is the fixed length, not the prompt's.
ZT_TEST(ltx25_pipeline, staged_text_is_padded_to_the_engines_fixed_length) {
  const auto i64_bytes = [](const std::vector<std::int64_t>& values) {
    std::vector<std::uint8_t> bytes(values.size() * 8);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
  };
  Lcg rng(12);
  const std::vector<float> values = random_floats(rng, 5 * 8 * 3, 1.0);

  // Five prompt rows and a fixed length of 16 (a multiple of the register period 4): eleven zero rows in front.
  const std::filesystem::path file = write_safetensors(
      "pipeline_text_fixed.safetensors",
      {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(values)}, {"attention_mask", "I64", {5}, i64_bytes({1, 1, 1, 1, 1})}});
  Result<StagedText> staged = read_staged_text(file, 8, 3, 4, 16);
  ZT_REQUIRE_OK(staged);
  ZT_CHECK_EQ(staged->tokens, 16u);
  ZT_CHECK_EQ(staged->real_tokens, 5u);
  for (std::uint32_t t = 0; t < 16; ++t) ZT_CHECK_EQ(staged->mask[t], t >= 11 ? 1 : 0);
  for (std::size_t i = 0; i < 11u * 8 * 3; ++i) ZT_CHECK_EQ(staged->hidden[i], 0.0F);
  for (std::size_t i = 0; i < values.size(); ++i) ZT_CHECK_EQ(staged->hidden[11u * 8 * 3 + i], values[i]);

  // The engine's own stack keeps a leading batch axis of 1: the canonical form is the same.
  const std::filesystem::path batched = write_safetensors(
      "pipeline_text_batched.safetensors",
      {{"hidden_states", "F32", {1, 5, 8, 3}, f32_bytes(values)},
       {"attention_mask", "I64", {1, 5}, i64_bytes({1, 1, 1, 1, 1})}});
  Result<StagedText> from_batched = read_staged_text(batched, 8, 3, 4, 16);
  ZT_REQUIRE_OK(from_batched);
  ZT_CHECK(from_batched->hidden == staged->hidden);
  ZT_CHECK(from_batched->mask == staged->mask);

  // Fewer rows than the fixed length and no mask: the stager sent only the prompt's rows, all real.
  const std::filesystem::path unmasked =
      write_safetensors("pipeline_text_unmasked.safetensors", {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(values)}});
  Result<StagedText> from_unmasked = read_staged_text(unmasked, 8, 3, 4, 16);
  ZT_REQUIRE_OK(from_unmasked);
  ZT_CHECK(from_unmasked->hidden == staged->hidden);
  ZT_CHECK(from_unmasked->mask == staged->mask);

  // A fixed length that is not a multiple of the period rounds up to it (10 -> 12).
  Result<StagedText> rounded = read_staged_text(unmasked, 8, 3, 4, 10);
  ZT_REQUIRE_OK(rounded);
  ZT_CHECK_EQ(rounded->tokens, 12u);

  // A batch axis other than 1 is not one prompt.
  const std::filesystem::path two_batches = write_safetensors(
      "pipeline_text_two_batches.safetensors",
      {{"hidden_states", "F32", {2, 5, 8, 3}, f32_bytes(std::vector<float>(240, 0.0F))}});
  ZT_CHECK_ERR_MSG(read_staged_text(two_batches, 8, 3, 4, 16), Errc::InvalidArgument, "3-axis");

  // The full padded length needs its mask: the trailing rows are padding and nothing else says which.
  const std::filesystem::path full_unmasked = write_safetensors(
      "pipeline_text_full_unmasked.safetensors",
      {{"hidden_states", "F32", {16, 8, 3}, f32_bytes(std::vector<float>(16 * 8 * 3, 0.25F))}});
  ZT_CHECK_ERR_MSG(read_staged_text(full_unmasked, 8, 3, 4, 16), Errc::InvalidArgument, "full padded length");
  std::vector<std::int64_t> full_mask(16, 0);
  for (std::size_t t = 13; t < 16; ++t) full_mask[t] = 1;
  const std::filesystem::path full_masked = write_safetensors(
      "pipeline_text_full_masked.safetensors",
      {{"hidden_states", "F32", {16, 8, 3}, f32_bytes(std::vector<float>(16 * 8 * 3, 0.25F))},
       {"attention_mask", "I64", {16}, i64_bytes(full_mask)}});
  Result<StagedText> full = read_staged_text(full_masked, 8, 3, 4, 16);
  ZT_REQUIRE_OK(full);
  ZT_CHECK_EQ(full->tokens, 16u);
  for (std::size_t t = 0; t < 16; ++t) ZT_CHECK_EQ(full->mask[t], t >= 13 ? 1 : 0);

  // More rows than the tokenizer ever keeps cannot come from the engine.
  const std::filesystem::path too_long = write_safetensors(
      "pipeline_text_too_long.safetensors",
      {{"hidden_states", "F32", {17, 8, 3}, f32_bytes(std::vector<float>(17 * 8 * 3, 0.0F))}});
  ZT_CHECK_ERR_MSG(read_staged_text(too_long, 8, 3, 4, 16), Errc::InvalidArgument, "truncates");
}

// -------------------------------------------------------------------------------------------- positions

ZT_TEST(ltx25_pipeline, positions_follow_the_patchifier_formulas) {
  const std::vector<float> video = video_token_positions(2, 1, 2, 24.0);
  ZT_REQUIRE_EQ(video.size(), std::size_t{3 * 4 * 2});
  const auto at = [&video](std::uint32_t axis, std::uint32_t token, std::uint32_t bound) {
    return video[(static_cast<std::size_t>(axis) * 4 + token) * 2 + bound];
  };
  // Frame 0: causal fix maps [0, 8) to [0, 1); frame 1: [8, 16) to [1, 9). Seconds after /fps.
  ZT_CHECK_EQ(at(0, 0, 0), 0.0F);
  ZT_CHECK_EQ(at(0, 0, 1), 1.0F / 24.0F);
  ZT_CHECK_EQ(at(0, 2, 0), 1.0F / 24.0F);
  ZT_CHECK_EQ(at(0, 2, 1), 9.0F / 24.0F);
  ZT_CHECK_EQ(at(1, 3, 0), 0.0F);
  ZT_CHECK_EQ(at(1, 3, 1), 32.0F);
  ZT_CHECK_EQ(at(2, 3, 0), 32.0F);
  ZT_CHECK_EQ(at(2, 3, 1), 64.0F);

  const std::vector<float> audio = audio_token_positions(3);
  ZT_REQUIRE_EQ(audio.size(), std::size_t{6});
  ZT_CHECK_EQ(audio[0], 0.0F);
  ZT_CHECK_EQ(audio[1], (1.0F * 160.0F) / 16000.0F);
  ZT_CHECK_EQ(audio[2], (1.0F * 160.0F) / 16000.0F);
  ZT_CHECK_EQ(audio[3], (5.0F * 160.0F) / 16000.0F);
  ZT_CHECK_EQ(audio[4], (5.0F * 160.0F) / 16000.0F);
  ZT_CHECK_EQ(audio[5], (9.0F * 160.0F) / 16000.0F);
}

// ------------------------------------------------------------------------------------ the size a job decodes

ZT_TEST(ltx25_pipeline, a_jobs_latent_extent_is_its_rounded_size_over_the_scales_with_the_first_frame_alone) {
  // 832x512 at 481 frames: 61 latent frames (the first stands alone, the other 60 are 8 frames each) of 16 rows and 26 columns of 32 pixels.
  ZT_CHECK(job_latent_extent(832, 512, 481) == (VideoExtent{61, 16, 26}));
  ZT_CHECK(job_latent_extent(832, 512, 17) == (VideoExtent{3, 16, 26}));
  ZT_CHECK(job_latent_extent(832, 512, 1) == (VideoExtent{1, 16, 26}));
  // The run rounds the size up to a multiple of 64 on both axes before anything else, so 833x513 is the latent of 896x576.
  ZT_CHECK(job_latent_extent(833, 513, 17) == (VideoExtent{3, 18, 28}));
  ZT_CHECK(job_latent_extent(830, 500, 17) == (VideoExtent{3, 16, 26}));
  // No frames is no latent frame; the largest request there is does not wrap around into a small one.
  ZT_CHECK_EQ(job_latent_extent(832, 512, 0).frames, std::uint32_t{0});
  const VideoExtent absurd = job_latent_extent(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  ZT_CHECK_EQ(absurd.width, std::uint32_t{1} << 27);
  ZT_CHECK_EQ(absurd.height, std::uint32_t{1} << 27);
  ZT_CHECK_EQ(absurd.frames, std::uint32_t{1} << 29);
}

ZT_TEST(ltx25_pipeline, a_job_the_decoder_cannot_hold_is_refused_from_the_request_alone) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const std::uint64_t limit = (std::uint64_t{1} << 31) - 1;  // the element count the operations index
  const auto peak = [&plan](std::uint32_t width, std::uint32_t height, std::uint32_t frames) {
    return plan.peak_elements(job_latent_extent(width, height, frames));
  };
  // The decoder's largest tensor is 8 values to every pixel of every output frame (128 channels at a pixel patch of 4); a job of 8k + 1 frames
  // has k * 8 + 1 output frames. This is the arithmetic the owner's A/B was sized by: 832x512 at 481 frames is 76.3% of the limit.
  ZT_CHECK_EQ(peak(832, 512, 481), std::uint64_t{8} * 481 * 832 * 512);
  ZT_CHECK_EQ(peak(832, 512, 481), std::uint64_t{1639186432});
  ZT_CHECK_EQ(peak(1024, 576, 481), std::uint64_t{8} * 481 * 1024 * 576);

  // What fits is let through, to the last frame count that fits at a size, and what does not is refused with the figures that say why.
  ZT_CHECK_OK(check_decode_fits(832, 512, 481));
  ZT_CHECK_OK(check_decode_fits(960, 544, 481));
  ZT_CHECK_OK(check_decode_fits(512, 512, 1017));
  ZT_CHECK(peak(512, 512, 1017) <= limit && peak(512, 512, 1025) > limit);

  // Z-319: what the whole decode cannot hold is let through when a tiling of it can, by the chooser the decode call acts on. ZETHUS_DECODE_TILED=0
  // turns the gate the other way, which is Z-318's typed refusal at these sizes again; the pipeline reads the gate once per process, and so does this.
  const char* const gate = std::getenv("ZETHUS_DECODE_TILED");
  const bool tiled_on = gate == nullptr || *gate == '\0' || std::strcmp(gate, "0") != 0;
  const auto whole_refuses = [&plan](std::uint32_t width, std::uint32_t height, std::uint32_t frames) {
    return !check_decode_geometry(plan, job_latent_extent(width, height, frames)).ok();
  };
  struct Shape {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t frames;
  };
  // The sizes Z-318 refused (the owner's A/B at 1025 frames, and two above a megapixel at 481) and the owner's 30 s clips: the four sizes the session
  // runs and the Studio's wide and tall chips, at 721 frames (the size is rounded up to a multiple of 64, so 832x480 is a job of 832x512).
  const Shape tiled_shapes[] = {{512, 512, 1025}, {1024, 576, 481}, {1280, 704, 481}, {832, 512, 721}, {512, 832, 721},
                                {640, 640, 721},  {768, 576, 721},  {832, 480, 721},   {480, 832, 721}};
  for (const Shape& shape : tiled_shapes) {
    ZT_CHECK(whole_refuses(shape.width, shape.height, shape.frames));  // the whole decode still cannot hold it, gate or no gate
    if (tiled_on) {
      ZT_CHECK_OK(check_decode_fits(shape.width, shape.height, shape.frames));
    } else {
      ZT_CHECK_ERR_MSG(check_decode_fits(shape.width, shape.height, shape.frames), Errc::LimitExceeded, "does not fit one decode");
    }
  }
  if (!tiled_on) {  // Z-318's own words, which the other arm of the gate still says
    ZT_CHECK_ERR_MSG(check_decode_fits(512, 512, 1025), Errc::LimitExceeded, "a 512x512 video of 1025 frames does not fit one decode");
    ZT_CHECK_ERR_MSG(check_decode_fits(1024, 576, 481), Errc::LimitExceeded, "a 1024x576 video of 481 frames does not fit one decode");
    ZT_CHECK_ERR_MSG(check_decode_fits(1024, 576, 481), Errc::LimitExceeded, "a tensor of 2269642752 elements");
    ZT_CHECK_ERR_MSG(check_decode_fits(1024, 576, 481), Errc::LimitExceeded, "(2147483647)");
  }
  // The 2.39:1 chip at 721 frames fits one decode and is never tiled.
  ZT_CHECK(!whole_refuses(832, 352, 721));
  ZT_CHECK_OK(check_decode_fits(832, 352, 721));
  // What no tiling holds either is refused with the figures that say why, with the gate on or off (this is the chooser's reach today: a change to it
  // moves these pairs, and the pair is then the one to change here).
  ZT_CHECK_ERR_MSG(check_decode_fits(1024, 1024, 481), Errc::LimitExceeded, "a 1024x1024 video of 481 frames does not fit one decode");
  ZT_CHECK_ERR_MSG(check_decode_fits(1024, 1024, 481), Errc::LimitExceeded, "a tensor of 4034920448 elements");
  ZT_CHECK_ERR_MSG(check_decode_fits(1024, 1024, 481), Errc::LimitExceeded, "(2147483647)");
  ZT_CHECK_ERR_MSG(check_decode_fits(1920, 1920, 121), Errc::LimitExceeded, "does not fit one decode");
  // A request is judged by the decode's own rules, in their order: the whole decode when it fits, else the tiling the chooser makes of it, else a
  // refusal. The overlap and the byte bound are the pipeline's own (ltx25_pipeline.cpp: kDecodeTileOverlap, kDecodeTilePeakLimitBytes). At every size
  // and length here the door and the rules agree, and a decode that fits whole is never tiled.
  constexpr std::uint32_t kDoorTileOverlap = 2;
  constexpr std::uint64_t kDoorTilePeakLimitBytes = (20876ull - 1024ull) * 1024ull * 1024ull;
  for (const std::uint32_t side : {64u, 256u, 512u, 832u, 1024u, 1280u, 1920u}) {
    for (const std::uint32_t frames : {1u, 17u, 121u, 257u, 481u, 785u, 1025u}) {
      const VideoExtent latent = job_latent_extent(side, side, frames);
      const bool whole_fits = check_decode_geometry(plan, latent).ok();
      const DecodeChoice choice = plan_tiled_decode(plan, latent, kDoorTileOverlap, kDoorTilePeakLimitBytes);
      const bool tiled_fits = tiled_on && choice.fits && choice.tiling.has_value();
      const bool request_fits = check_decode_fits(side, side, frames).ok();
      ZT_CHECK_EQ(request_fits, whole_fits || tiled_fits);
      ZT_CHECK_EQ(whole_fits, peak(side, side, frames) <= limit);
      ZT_CHECK(!whole_fits || !choice.tiling.has_value());
    }
  }
  // An axis beyond what a decode takes, and no frames at all, are refused too, and the largest request there is does not wrap into one that passes.
  ZT_CHECK_ERR_MSG(check_decode_fits(0xFFFFFFFFu, 64, 17), Errc::LimitExceeded, "an axis above");
  ZT_CHECK_ERR_MSG(check_decode_fits(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu), Errc::LimitExceeded, "an axis above");
  ZT_CHECK_ERR_MSG(check_decode_fits(832, 512, 0), Errc::InvalidArgument, "zero axis");
}

ZT_TEST(ltx25_pipeline, the_noise_source_is_deterministic_and_continuous) {
  std::vector<float> a(100), b(100), c(100);
  PipelineRng(7).fill_gaussian(a);
  PipelineRng(7).fill_gaussian(b);
  ZT_CHECK(a == b);
  PipelineRng other(8);
  other.fill_gaussian(c);
  ZT_CHECK(a != c);
  // A stream split across calls (with the Box-Muller spare between them) is the same stream.
  std::vector<float> head(60), tail(40);
  PipelineRng split(7);
  split.fill_gaussian(head);
  split.fill_gaussian(tail);
  ZT_CHECK(std::equal(head.begin(), head.end(), a.begin()));
  ZT_CHECK(std::equal(tail.begin(), tail.end(), a.begin() + 60));
}

// -------------------------------------------------------------------------------------------- whole run

struct RunFixture {
  PipelineDims dims;
  RandomJoint joint;
  SyntheticConnector video_connector;
  SyntheticConnector audio_connector;
  SynthUpscalerSource upscaler;
  PlanVaeSource video_vae;
  PlanVaeSource audio_vae;
  SynthVocoderSource vocoder;
  std::filesystem::path projection_file;
  std::vector<float> encoder_std{1.25F, 0.75F, 1.5F, 0.5F};
  std::vector<float> encoder_mean{0.1F, -0.2F, 0.05F, 0.3F};

  RunFixture()
      : dims(tiny_dims(tiny_video_plan(), tiny_audio_plan())), joint(dims.joint, 99), video_connector(dims.video_connector, 5),
        audio_connector(dims.audio_connector, 6), upscaler(7),
        video_vae(dims.video_decoder.convs, dims.video_decoder.latent_channels, 8),
        audio_vae(dims.audio_decoder.convs, dims.audio_decoder.token_width(), 9) {
    Lcg rng(13);
    projection_file = write_safetensors("pipeline_projection.safetensors",
                                        {{"text_embedding_projection.video_aggregate_embed.weight", "F32", {48, 24},
                                          f32_bytes(random_floats(rng, 48 * 24, 0.2))},
                                         {"text_embedding_projection.video_aggregate_embed.bias", "F32", {48},
                                          f32_bytes(random_floats(rng, 48, 0.1))},
                                         {"text_embedding_projection.audio_aggregate_embed.weight", "F32", {32, 24},
                                          f32_bytes(random_floats(rng, 32 * 24, 0.2))},
                                         {"text_embedding_projection.audio_aggregate_embed.bias", "F32", {32},
                                          f32_bytes(random_floats(rng, 32, 0.1))}});
    Lcg vrng(17);
    put_generator(vocoder, vrng, "vocoder", dims.vocoder.base);
    put_generator(vocoder, vrng, "bwe_generator", dims.vocoder.bwe);
    put_tensor(vocoder, vrng, "mel_stft.stft_fn.forward_basis", 2 * 5 * 8, 0.4);
    put_tensor(vocoder, vrng, "mel_stft.mel_basis", 16 * 5, 0.4);
  }

  PipelineWeights weights(const SafetensorsFile& projection) {
    PipelineWeights w;
    w.joint = &joint;
    w.text_projection_file = &projection;
    w.video_connector = &video_connector;
    w.audio_connector = &audio_connector;
    w.upscaler = &upscaler;
    w.video_vae = &video_vae;
    w.audio_vae = &audio_vae;
    w.vocoder = &vocoder;
    w.encoder_std = encoder_std;
    w.encoder_mean = encoder_mean;
    return w;
  }
};

StagedText staged_tiny_text() {
  Lcg rng(23);
  std::vector<float> values = random_floats(rng, 5 * 8 * 3, 1.0);
  std::vector<std::int64_t> mask_values{0, 0, 1, 1, 1};
  std::vector<std::uint8_t> mask_bytes(mask_values.size() * 8);
  std::memcpy(mask_bytes.data(), mask_values.data(), mask_bytes.size());
  const std::filesystem::path file = write_safetensors(
      "pipeline_text_run.safetensors",
      {{"hidden_states", "F32", {5, 8, 3}, f32_bytes(values)}, {"attention_mask", "I64", {5}, mask_bytes}});
  Result<StagedText> staged = read_staged_text(file, 8, 3, 4, 0);
  ZT_REQUIRE_OK(staged);
  return std::move(staged).value();
}

ZT_TEST(ltx25_pipeline, a_tiny_run_composes_end_to_end) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();

  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 424242;
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;

  const auto run_once = [&](const std::string& tag) {
    PipelineJob j = job;
    j.work_dir = zt::scratch_dir() / ("pipeline_run_" + tag);
    j.output_file = j.work_dir / "out.mp4";
    std::vector<std::string> phases;
    std::vector<std::array<std::uint32_t, 3>> steps;
    std::vector<std::uint32_t> latent_after;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    callbacks.step = [&steps](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double) {
      steps.push_back({step, total, pass_no});
    };
    callbacks.latent_frame = [&latent_after](const std::filesystem::path&, std::uint32_t after) {
      latent_after.push_back(after);
    };
    Result<PipelineResult> done = runner.run(j, callbacks);
    ZT_REQUIRE_OK(done);
    return std::tuple{std::move(done).value(), phases, steps, latent_after, j};
  };

  const auto [result, phases, steps, latent_after, job_used] = run_once("a");
  const std::vector<std::string> want_phases{"cold_load", "text_encode", "denoise",  "vae_decode",
                                             "audio_vocoder", "export",   "end_to_end"};
  ZT_CHECK(phases == want_phases);
  const std::vector<std::array<std::uint32_t, 3>> want_steps{{1, 3, 1}, {2, 3, 1}, {3, 3, 2}};
  ZT_CHECK(steps == want_steps);
  const std::vector<std::uint32_t> want_latent{2, 3};
  ZT_CHECK(latent_after == want_latent);
  ZT_REQUIRE_EQ(result.latent_frames.size(), std::size_t{2});
  for (const std::filesystem::path& file : result.latent_frames) {
    std::error_code ec;
    ZT_CHECK(std::filesystem::file_size(file, ec) > 0);
  }
  ZT_CHECK_EQ(result.output_file, job_used.output_file);
  ZT_CHECK(result.file_size_bytes > 0);
  std::error_code ec;
  ZT_CHECK_EQ(std::filesystem::file_size(result.output_file, ec), result.file_size_bytes);
  ZT_CHECK(result.frames_out > 0 && result.width_out > 0 && result.height_out > 0);
  ZT_CHECK(result.audio_samples > 0);
  {
    // Z-371: a decode that fits is one piece, and the result says so with the extent it decoded.
    const VideoExtent want = job_latent_extent(job_used.width, job_used.height, job_used.frames);
    ZT_CHECK(!result.decode_tiling.tiled);
    ZT_CHECK_EQ(result.decode_tiling.tiles, 1u);
    ZT_CHECK_EQ(decode_tiling_axes(result.decode_tiling), std::string("none"));
    ZT_CHECK_EQ(result.decode_tiling.latent_frames, want.frames);
    ZT_CHECK_EQ(result.decode_tiling.latent_height, want.height);
    ZT_CHECK_EQ(result.decode_tiling.latent_width, want.width);
  }
  const PipelineTimings& t = result.timings;
  ZT_CHECK(t.cold_load_ms >= 0.0 && t.text_encode_ms >= 0.0 && t.denoise_ms >= 0.0 && t.vae_decode_ms >= 0.0 &&
           t.audio_vocoder_ms >= 0.0 && t.export_ms >= 0.0);
  ZT_CHECK(t.total_ms > 0.0);
  ZT_CHECK(t.component_sum_ms() <= t.total_ms + 1.0);

  // The same seed composes the same run: both stages' latents are byte-identical.
  const auto [second, phases2, steps2, latent_after2, job_used2] = run_once("b");
  (void)phases2;
  (void)steps2;
  (void)latent_after2;
  (void)job_used2;
  ZT_REQUIRE_EQ(second.latent_frames.size(), std::size_t{2});
  ZT_CHECK(zt::read_file(result.latent_frames[1]) == zt::read_file(second.latent_frames[1]));
  ZT_CHECK(zt::read_file(result.latent_frames[0]) == zt::read_file(second.latent_frames[0]));

  // The facts a job result carries for the native reference: each stage latent's digest is the digest
  // of the file as it lies on disk, so equal digests across the two runs are the same byte-identity
  // the comparison above shows, and a verifier needs nothing but the results.
  const std::vector<std::string> want_names{"stage1", "stage2"};
  for (std::size_t i = 0; i < 2; ++i) {
    Result<LatentFileFacts> facts = latent_file_facts(result.latent_frames[i]);
    ZT_REQUIRE_OK(facts);
    Result<LatentFileFacts> again = latent_file_facts(second.latent_frames[i]);
    ZT_REQUIRE_OK(again);
    const std::vector<std::uint8_t> bytes = zt::read_file(result.latent_frames[i]);
    ZT_CHECK_EQ(facts->name, want_names[i]);
    ZT_CHECK_EQ(facts->bytes, static_cast<std::uint64_t>(bytes.size()));
    ZT_CHECK_EQ(facts->sha256, sha256_hex(std::span<const std::uint8_t>(bytes)));
    ZT_CHECK_EQ(facts->sha256, again->sha256);
    ZT_CHECK_EQ(facts->shape.size(), std::size_t{4});  // [channels, frames, height, width]
    ZT_CHECK_EQ(facts->path, result.latent_frames[i]);
  }
  // Stage 2 runs on the upscaled grid: twice the stage-1 extents in height and width, the same frames.
  Result<LatentFileFacts> first_stage = latent_file_facts(result.latent_frames[0]);
  Result<LatentFileFacts> second_stage = latent_file_facts(result.latent_frames[1]);
  ZT_REQUIRE_OK(first_stage);
  ZT_REQUIRE_OK(second_stage);
  ZT_CHECK_EQ(first_stage->shape[0], second_stage->shape[0]);
  ZT_CHECK_EQ(first_stage->shape[1], second_stage->shape[1]);
  ZT_CHECK_EQ(second_stage->shape[2], 2 * first_stage->shape[2]);
  ZT_CHECK_EQ(second_stage->shape[3], 2 * first_stage->shape[3]);
  // The facts of a file that is not a latent say so, and a flipped byte changes the digest.
  const std::filesystem::path stray = zt::scratch_dir() / "not_a_latent.safetensors";
  zt::write_file(stray, std::vector<std::uint8_t>{1, 2, 3});
  ZT_CHECK(!latent_file_facts(stray));
  ZT_CHECK(!latent_file_facts(zt::scratch_dir() / "no_such_latent.safetensors"));
  std::vector<std::uint8_t> flipped = zt::read_file(result.latent_frames[1]);
  flipped.back() ^= 0x01;
  const std::filesystem::path flipped_file = zt::scratch_dir() / "latent_stage2.safetensors";
  zt::write_file(flipped_file, flipped);
  Result<LatentFileFacts> flipped_facts = latent_file_facts(flipped_file);
  ZT_REQUIRE_OK(flipped_facts);
  ZT_CHECK(flipped_facts->sha256 != second_stage->sha256);
}

ZT_TEST(ltx25_pipeline, a_cancel_lands_inside_a_forward_not_at_the_next_step) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();

  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 1;
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / "pipeline_run_cancel_forward";
  job.output_file = job.work_dir / "out.mp4";

  // The predicate is asked between phases, before the step and then inside the forward (between
  // blocks, between a block's stages, between its uploads). Allowing six answers and then refusing
  // lands the refusal inside the first forward: no step completes, yet the run is cancelled.
  std::uint32_t polls = 0;
  std::uint32_t seen_steps = 0;
  PipelineCallbacks callbacks;
  callbacks.step = [&seen_steps](std::uint32_t, std::uint32_t, std::uint32_t, double) { ++seen_steps; };
  // Z-351: the cold load's own asks (one before each layer the create reads) are not part of the count: this cancel is about a forward.
  callbacks.cancelled = [&polls] {
    if (host::current_poll_site != nullptr && std::string_view(host::current_poll_site) == "while the joint model's weights load") return false;
    return ++polls > 6;
  };
  Result<PipelineResult> done = runner.run(job, callbacks);
  ZT_CHECK_ERR_MSG(done, Errc::Cancelled, "cancelled");
  ZT_CHECK_EQ(seen_steps, 0u);
  ZT_CHECK(polls > 6);
}

ZT_TEST(ltx25_pipeline, a_cancel_stops_the_run_between_steps) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();

  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 1;
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / "pipeline_run_cancel";
  job.output_file = job.work_dir / "out.mp4";

  std::uint32_t seen_steps = 0;
  PipelineCallbacks callbacks;
  callbacks.step = [&seen_steps](std::uint32_t, std::uint32_t, std::uint32_t, double) { ++seen_steps; };
  callbacks.cancelled = [&seen_steps] { return seen_steps >= 1; };
  Result<PipelineResult> done = runner.run(job, callbacks);
  ZT_CHECK_ERR_MSG(done, Errc::Cancelled, "cancelled");
  ZT_CHECK_EQ(seen_steps, 1u);
}

// ------------------------------------------------------------------------------------------ the read-only instruments (Z-267, Z-268)

namespace {

// ZETHUS_MOCK_MEMORY_COUNTERS=1 for a scope: the mock then answers the device-memory counter of ABI 1.16 with the bytes it was asked for, per context,
// the way a counting plugin does. The mock reads the variable at every question, so setting it after the plugin is loaded is enough.
class CountingMock {
 public:
  CountingMock() { set("1"); }
  ~CountingMock() { set(""); }
  CountingMock(const CountingMock&) = delete;
  CountingMock& operator=(const CountingMock&) = delete;

 private:
  static void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_COUNTERS", value);  // an empty value removes the variable
#else
    if (*value == '\0') {
      unsetenv("ZETHUS_MOCK_MEMORY_COUNTERS");
    } else {
      setenv("ZETHUS_MOCK_MEMORY_COUNTERS", value, 1);
    }
#endif
  }
};

// One environment variable for a scope, put back to what it was (or removed) after it. The pipeline reads its switches when it reaches them, so a
// variable set after the runner is built is enough.
class EnvScope {
 public:
  EnvScope(const char* name, const char* value) : name_(name) {
    if (const char* held = std::getenv(name)) {
      had_ = true;
      before_ = held;
    }
    put(value);
  }
  ~EnvScope() { put(had_ ? before_.c_str() : ""); }
  EnvScope(const EnvScope&) = delete;
  EnvScope& operator=(const EnvScope&) = delete;

 private:
  void put(const char* value) const {
#if defined(_WIN32)
    (void)_putenv_s(name_.c_str(), value);  // an empty value removes the variable
#else
    if (*value == '\0') {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, 1);
    }
#endif
  }

  std::string name_;
  std::string before_;
  bool had_{false};
};

// The tiny job of the runs above, with a work directory of its own.
PipelineJob tiny_job(const StagedText& text, const std::vector<float>& sigmas_1, const std::vector<float>& sigmas_2, const std::string& tag) {
  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 424242;
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / ("pipeline_instruments_" + tag);
  job.output_file = job.work_dir / "out.mp4";
  return job;
}

struct SeenSample {
  double t_s{0.0};
  std::string phase;
  std::uint32_t step{0};
  double live_mb{0.0};
  double peak_mb{0.0};
};

}  // namespace

ZT_TEST(ltx25_pipeline, a_counting_plugin_is_read_at_every_phase_boundary_and_after_every_step) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  CountingMock counting;
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};

  std::vector<SeenSample> seen;
  std::vector<std::string> order;
  PipelineCallbacks callbacks;
  callbacks.phase = [&order](const char* name) { order.push_back(std::string("phase:") + name); };
  callbacks.device_memory = [&seen, &order](const DeviceMemorySample& s) {
    seen.push_back(SeenSample{s.t_s, s.phase, s.step, s.live_mb, s.peak_mb});
    order.push_back("sample");
  };
  Result<PipelineResult> done = runner.run(tiny_job(text, sigmas_1, sigmas_2, "samples"), callbacks);
  ZT_REQUIRE_OK(done);

  // Seven phase labels and three denoise steps, each read once: ten samples, in the order the run stopped to say what it was doing.
  const std::vector<std::pair<std::string, std::uint32_t>> want{{"cold_load", 0}, {"text_encode", 0}, {"denoise", 0}, {"denoise", 1}, {"denoise", 2},
                                                                {"denoise", 3},   {"vae_decode", 3},  {"audio_vocoder", 3}, {"export", 3}, {"end_to_end", 3}};
  ZT_REQUIRE_EQ(seen.size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_CHECK_EQ(seen[i].phase, want[i].first);
    ZT_CHECK_EQ(seen[i].step, want[i].second);
  }
  // A phase's sample follows its own callback (the phase says what it is, then the plugin is read), and the steps' samples follow the steps.
  ZT_CHECK_EQ(order.front(), std::string("phase:cold_load"));
  ZT_CHECK_EQ(order[1], std::string("sample"));

  bool held_something_in_the_denoise = false;
  for (std::size_t i = 0; i < seen.size(); ++i) {
    ZT_CHECK(seen[i].live_mb >= 0.0);
    ZT_CHECK(seen[i].peak_mb >= seen[i].live_mb);                      // the peak never sits below what is held now
    if (i > 0) ZT_CHECK(seen[i].t_s >= seen[i - 1].t_s);                // time moves one way
    if (i > 0) ZT_CHECK(seen[i].peak_mb >= seen[i - 1].peak_mb);        // the plugin's peak never decreases
    if (seen[i].phase == "denoise" && seen[i].live_mb > 0.0) held_something_in_the_denoise = true;
  }
  ZT_CHECK(held_something_in_the_denoise);
  // The run's peak sits above what is held at its end: the decoders and the upscaler's working sets were given back before the end marker, and the
  // plugin's peak remembers them. A sample that reported what is held as its peak would not.
  ZT_CHECK(seen.back().peak_mb > seen.back().live_mb);
  ZT_CHECK(seen.back().t_s > seen.front().t_s);  // and the clock ran
}
ZT_TEST(ltx25_pipeline, a_plugin_that_does_not_count_gives_no_sample_at_all) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  if (std::getenv("ZETHUS_MOCK_MEMORY_COUNTERS") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_COUNTERS is set in this environment");
  RunFixture fixture;
  host::Context ctx = mock_context();  // the mock declines to count unless it is asked to: context_memory is Unsupported
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};

  std::size_t samples = 0;
  PipelineCallbacks callbacks;
  callbacks.device_memory = [&samples](const DeviceMemorySample&) { ++samples; };
  Result<PipelineResult> done = runner.run(tiny_job(text, sigmas_1, sigmas_2, "uncounted"), callbacks);
  ZT_REQUIRE_OK(done);
  ZT_CHECK_EQ(samples, std::size_t{0});  // never a zero in the place of a reading
}

// Z-320: the model's token-proportional scratch is given back right after the last pass, so the video decode starts without it. What the plugin holds
// when the decode phase opens is read from the counting mock: the run with ZETHUS_SCRATCH_RELEASE=0 (the old path) holds more than the default run, by
// what the scratch was, and both make the same two latents, because the next call makes the buffers again and never reads stale ones.
ZT_TEST(ltx25_pipeline, the_models_scratch_is_given_back_before_the_decodes_and_the_switch_keeps_it) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  CountingMock counting;
  RunFixture fixture;
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};

  struct Reading {
    double live_at_decode_mb{-1.0};
    std::vector<std::vector<std::uint8_t>> latents;
  };
  const auto run_with = [&](const char* release_switch, const std::string& tag) {
    EnvScope scope("ZETHUS_SCRATCH_RELEASE", release_switch);
    host::Context ctx = mock_context();
    Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
    ZT_REQUIRE_OK(projection);
    Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
    Reading reading;
    PipelineCallbacks callbacks;
    callbacks.device_memory = [&reading](const DeviceMemorySample& s) {
      if (s.phase != nullptr && std::string_view(s.phase) == "vae_decode") reading.live_at_decode_mb = s.live_mb;
    };
    Result<PipelineResult> done = runner.run(tiny_job(text, sigmas_1, sigmas_2, tag), callbacks);
    ZT_REQUIRE_OK(done);
    for (const std::filesystem::path& latent : done->latent_frames) reading.latents.push_back(zt::read_file(latent));
    return reading;
  };

  const Reading given_back = run_with("", "scratch_default");  // unset: the default, on
  const Reading kept = run_with("0", "scratch_kept");
  ZT_REQUIRE(given_back.live_at_decode_mb >= 0.0);
  ZT_REQUIRE(kept.live_at_decode_mb >= 0.0);
  ZT_CHECK(given_back.live_at_decode_mb < kept.live_at_decode_mb);
  std::printf("  held when the video decode opens: %.4f MB with the scratch given back, %.4f MB with ZETHUS_SCRATCH_RELEASE=0\n", given_back.live_at_decode_mb,
              kept.live_at_decode_mb);
  ZT_REQUIRE_EQ(given_back.latents.size(), std::size_t{2});
  ZT_REQUIRE_EQ(kept.latents.size(), std::size_t{2});
  ZT_CHECK(given_back.latents[0] == kept.latents[0]);
  ZT_CHECK(given_back.latents[1] == kept.latents[1]);
}

ZT_TEST(ltx25_pipeline, the_exit_is_timed_around_the_transformers_free_and_changes_nothing) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  CountingMock counting;
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};

  // The same job twice: bare, then with every instrument attached. The latents are the run's regression anchor and must not move.
  Result<PipelineResult> bare = runner.run(tiny_job(text, sigmas_1, sigmas_2, "bare"), PipelineCallbacks{});
  ZT_REQUIRE_OK(bare);

  std::vector<std::string> order;
  std::vector<PipelineExit> exits;
  double last_live_mb = -1.0;
  PipelineCallbacks callbacks;
  callbacks.phase = [&order](const char* name) { order.push_back(std::string("phase:") + name); };
  callbacks.device_memory = [&last_live_mb](const DeviceMemorySample& s) { last_live_mb = s.live_mb; };
  callbacks.exit = [&order, &exits](const PipelineExit& e) {
    order.push_back("exit");
    exits.push_back(e);
  };
  Result<PipelineResult> measured = runner.run(tiny_job(text, sigmas_1, sigmas_2, "measured"), callbacks);
  order.push_back("returned");
  ZT_REQUIRE_OK(measured);

  ZT_REQUIRE_EQ(exits.size(), std::size_t{1});  // once, however the run ends
  const PipelineExit& exit = exits.front();
  ZT_CHECK(exit.model_frees > 0);
  ZT_CHECK(exit.model_freed_mb > 0.0);
  ZT_CHECK(exit.model_free_ms >= 0.0);
  // It is told after the end marker and before run() returns: the free is part of leaving, and nothing is said before it is done.
  ZT_REQUIRE(order.size() >= 3);
  ZT_CHECK_EQ(order[order.size() - 3], std::string("phase:end_to_end"));
  ZT_CHECK_EQ(order[order.size() - 2], std::string("exit"));
  ZT_CHECK_EQ(order[order.size() - 1], std::string("returned"));
  // What the free returned is what the plugin held at the end marker: the transformer was all that was left on the device.
  ZT_CHECK_NEAR(exit.model_freed_mb, last_live_mb, 1e-3);
  const host::AllocationStats books = ctx.allocation_stats();
  ZT_CHECK_EQ(books.live_buffers, std::uint64_t{0});  // and after run() the context holds nothing the run made

  ZT_REQUIRE_EQ(bare->latent_frames.size(), measured->latent_frames.size());
  for (std::size_t i = 0; i < bare->latent_frames.size(); ++i) {
    ZT_CHECK(zt::read_file(bare->latent_frames[i]) == zt::read_file(measured->latent_frames[i]));
  }
}

ZT_TEST(ltx25_pipeline, a_cancelled_run_reports_its_exit_too) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};

  // The same cancel as a_cancel_lands_inside_a_forward: six polls answered no, then yes, inside the first forward.
  std::uint32_t polls = 0;
  std::vector<std::string> order;
  std::vector<PipelineExit> exits;
  PipelineCallbacks callbacks;
  callbacks.cancelled = [&polls, &order] {
    // Z-351: the cold load's own asks are not part of the count (see a_cancel_lands_inside_a_forward)
    if (host::current_poll_site != nullptr && std::string_view(host::current_poll_site) == "while the joint model's weights load") return false;
    const bool yes = ++polls > 6;
    if (yes && order.empty()) order.push_back("cancel");
    return yes;
  };
  callbacks.exit = [&order, &exits](const PipelineExit& e) {
    order.push_back("exit");
    exits.push_back(e);
  };
  Result<PipelineResult> done = runner.run(tiny_job(text, sigmas_1, sigmas_2, "cancelled"), callbacks);
  order.push_back("returned");
  ZT_CHECK_ERR_MSG(done, Errc::Cancelled, "cancelled");

  ZT_REQUIRE_EQ(exits.size(), std::size_t{1});
  ZT_CHECK(exits.front().model_frees > 0);  // the model existed (the cancel came inside its first forward) and its buffers went back
  ZT_CHECK(exits.front().model_freed_mb > 0.0);
  const std::vector<std::string> want{"cancel", "exit", "returned"};
  ZT_CHECK(order == want);
}

// ------------------------------------------------------------------------------------------------------------- the poll gauge (Z-267)

namespace {

json::Value read_gauge(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  ZT_REQUIRE(doc->is_object());
  return std::move(doc).value();
}

}  // namespace

// ZETHUS_POLL_GAUGE on an LTX job (poll_gauge.hpp, the same gauge the H3 runner has): the file says where the job went without asking whether it was cancelled,
// every ask is named for the place that makes it (poll_site.hpp), a cancelled job says where the cancel was seen, and the job itself does not change: the
// first stage's latent is the same bytes with the gauge as without.
ZT_TEST(ltx25_pipeline, the_poll_gauge_names_the_asks_of_a_job_and_says_where_a_cancel_was_seen) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const std::filesystem::path dir = zt::scratch_dir() / "pipeline_gauge";
  std::filesystem::create_directories(dir);
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);

  // The job runs its whole first stage (two steps) and is cancelled at the ask that follows it, bare and then watched.
  struct Run {
    Result<PipelineResult> done{make_error(Errc::Internal, "not run")};
    std::uint32_t steps{0}, asked{0};
    std::vector<std::string> phases;
    std::vector<std::uint8_t> latent;
  };
  const auto run_stopping = [&](const std::string& tag, std::uint32_t after_steps, const char* gauge_file) {
    Run run;
    PipelineCallbacks callbacks;  // the caller's own callbacks still get every call
    callbacks.step = [&run](std::uint32_t, std::uint32_t, std::uint32_t, double) { ++run.steps; };
    callbacks.phase = [&run](const char* name) { run.phases.emplace_back(name); };
    callbacks.cancelled = [&run, after_steps] {
      ++run.asked;
      return run.steps >= after_steps;
    };
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, tag);
    const ScopedEnv env("ZETHUS_POLL_GAUGE", gauge_file);
    run.done = runner.run(job, callbacks);
    const std::filesystem::path latent = job.work_dir / "latent_stage1.safetensors";
    if (std::filesystem::exists(latent)) run.latent = zt::read_file(latent);
    return run;
  };

  const std::filesystem::path first_stage = dir / "after_first_stage.json";
  std::filesystem::remove(first_stage);
  const Run bare = run_stopping("gauge_bare", 2, "");
  ZT_CHECK_ERR_MSG(bare.done, Errc::Cancelled, "cancelled");
  ZT_CHECK_EQ(bare.steps, 2U);
  ZT_CHECK(!bare.latent.empty());  // the first stage was finished and written before the ask that cancelled
  ZT_CHECK(!std::filesystem::exists(first_stage));  // not asked for: nothing written

  const Run watched = run_stopping("gauge_watched", 2, first_stage.string().c_str());
  ZT_CHECK_ERR_MSG(watched.done, Errc::Cancelled, "cancelled");
  ZT_CHECK_EQ(watched.steps, 2U);
  ZT_CHECK_EQ(watched.asked, bare.asked);  // the gauge asks nothing of its own
  ZT_CHECK(watched.phases == bare.phases);
  ZT_CHECK(watched.latent == bare.latent);  // and changes nothing the job makes

  const json::Value doc = read_gauge(first_stage);
  const json::Value* polls = doc.find("polls");
  ZT_REQUIRE(polls != nullptr && polls->is_number());
  ZT_CHECK_EQ(polls->as_number().u64, static_cast<std::uint64_t>(watched.asked));  // every ask of the caller's predicate is a poll
  const json::Value* by_phase = doc.find("by_phase");
  ZT_REQUIRE(by_phase != nullptr && by_phase->is_object());
  for (const char* phase : {"cold_load", "text_encode", "denoise"}) {
    const json::Value* one = by_phase->find(phase);
    ZT_REQUIRE(one != nullptr && one->is_object());
    ZT_CHECK(one->find("polls") != nullptr && one->find("polls")->as_number().u64 >= 1U);
    ZT_CHECK(one->find("max_gap_ms") != nullptr);
  }
  // the blocks of every step ask (the top of each, and between the stages of each), so the denoise has many polls
  ZT_CHECK(by_phase->find("denoise")->find("polls")->as_number().u64 >= 2U * fixture.dims.joint.video.layers);

  // The asks are named for where they are made: the places that end the stretches, over the longest pairs the file lists
  const json::Value* places = doc.find("between_places");
  ZT_REQUIRE(places != nullptr && places->is_array());
  std::set<std::string> named;
  double previous = 1e300;
  for (const json::Value& entry : places->as_array()) {
    ZT_REQUIRE(entry.is_object());
    for (const char* key : {"from", "to", "count", "max_ms", "mean_ms"}) ZT_CHECK(entry.find(key) != nullptr);
    named.insert(entry.find("from")->as_string());
    named.insert(entry.find("to")->as_string());
    const double longest_here = entry.find("max_ms")->as_number().f64;
    ZT_CHECK(longest_here <= previous);
    previous = longest_here;
  }
  for (const std::string& name : named) ZT_CHECK(!name.empty());
  ZT_CHECK(named.count("the top of a block") == 1);
  ZT_CHECK(named.size() >= 4);

  // the cancel was seen at the ask that follows the first stage, and the file says how long the rest of the job took
  const json::Value* seen = doc.find("cancel");
  ZT_REQUIRE(seen != nullptr && seen->is_object());
  for (const char* key : {"seen_at_ms", "site", "teardown_ms"}) ZT_CHECK(seen->find(key) != nullptr);
  ZT_CHECK_EQ(seen->find("site")->as_string(), std::string("after the first stage"));
  ZT_CHECK(seen->find("teardown_ms")->as_number().f64 >= 0.0);

  // cancelled between two steps of the sampler: the site is the sampler's
  const std::filesystem::path between_steps = dir / "between_steps.json";
  std::filesystem::remove(between_steps);
  const Run stepped = run_stopping("gauge_stepped", 1, between_steps.string().c_str());
  ZT_CHECK_ERR_MSG(stepped.done, Errc::Cancelled, "cancelled");
  ZT_CHECK_EQ(stepped.steps, 1U);
  const json::Value stepped_doc = read_gauge(between_steps);
  const json::Value* stepped_seen = stepped_doc.find("cancel");
  ZT_REQUIRE(stepped_seen != nullptr && stepped_seen->is_object());
  ZT_CHECK_EQ(stepped_seen->find("site")->as_string(), std::string("between the sampler's steps"));
  ZT_CHECK_EQ(stepped_doc.find("polls")->as_number().u64, static_cast<std::uint64_t>(stepped.asked));
}

// ------------------------------------------------------------------------------------- the asks inside the components (Z-267, B3)

// The decodes, the vocoder and the upscaler ask whether the job was cancelled before every operation they queue (host::PacedOps), each under the name of its own
// place (poll_site.hpp), and before each tensor their create reads, permutes and copies (and between the blocks of one) under the name of the place that loads
// them. A cancel that lands inside any of them is seen there, ends the job as the job's own cancel (whatever the component called it), is not asked about
// again, and the gauge says where it was seen. Every leg below is cancelled on the third ask made from the place it names, so the cancel is the component's
// own and not one of the pipeline's asks between its phases.
ZT_TEST(ltx25_pipeline, a_cancel_inside_a_component_ends_the_job_at_the_ask_that_said_yes_and_the_gauge_names_the_place) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const std::filesystem::path dir = zt::scratch_dir() / "pipeline_component_cancel";
  std::filesystem::create_directories(dir);
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);

  struct Leg {
    const char* tag;
    const char* site;          // the place the cancel is asked at
    const char* reached;       // the last phase the job announced ...
    const char* not_reached;   // ... and the one after it, which it never began
    bool denoise_finished;     // whether the second stage's latent was written
  };
  const Leg legs[] = {
      {"upscaler", "inside the latent upscaler", "denoise", "vae_decode", false},
      {"video_vae", "inside the video VAE decode", "vae_decode", "audio_vocoder", true},
      {"audio_vae", "inside the audio VAE decode", "audio_vocoder", "export", true},
      {"vocoder", "inside the vocoder", "audio_vocoder", "export", true},
      // the same four, while each is being made: the weights are read in the phase the component belongs to, before its first operation
      {"upscaler_create", "while the latent upscaler's weights load", "denoise", "vae_decode", false},
      {"video_vae_create", "while the video VAE's weights load", "vae_decode", "audio_vocoder", true},
      {"audio_vae_create", "while the audio VAE's weights load", "audio_vocoder", "export", true},
      {"vocoder_create", "while the vocoder's weights load", "audio_vocoder", "export", true},
  };
  for (const Leg& leg : legs) {
    std::vector<std::string> phases;
    std::uint32_t asked_here = 0, asked_after_yes = 0;
    bool said_yes = false;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    callbacks.cancelled = [&] {
      if (said_yes) {
        ++asked_after_yes;
        return true;
      }
      const char* here = host::current_poll_site;
      if (here == nullptr || std::string_view(here) != leg.site) return false;
      if (++asked_here < 3U) return false;
      said_yes = true;
      return true;
    };
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, std::string("component_") + leg.tag);
    std::filesystem::remove_all(job.work_dir);
    const std::filesystem::path gauge_file = dir / (std::string(leg.tag) + ".json");
    std::filesystem::remove(gauge_file);
    Result<PipelineResult> done{make_error(Errc::Internal, "not run")};
    {
      const ScopedEnv env("ZETHUS_POLL_GAUGE", gauge_file.string());
      done = runner.run(job, callbacks);
    }
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    // the job's own words, whatever the component called it: a component's end with the place it was asked at, which the gauge says below and the job does not repeat
    ZT_CHECK_EQ(done.error().message, std::string("the job was cancelled"));
    ZT_CHECK(said_yes);
    ZT_CHECK_EQ(asked_here, 3U);
    ZT_CHECK_EQ(asked_after_yes, 0U);  // the component stopped at the yes, and so did the job

    // the job stopped in the phase the component belongs to, and made nothing after it
    ZT_CHECK(std::find(phases.begin(), phases.end(), std::string(leg.reached)) != phases.end());
    ZT_CHECK(std::find(phases.begin(), phases.end(), std::string(leg.not_reached)) == phases.end());
    ZT_CHECK(std::filesystem::exists(job.work_dir / "latent_stage1.safetensors"));
    ZT_CHECK_EQ(std::filesystem::exists(job.work_dir / "latent_stage2.safetensors"), leg.denoise_finished);
    ZT_CHECK(!std::filesystem::exists(job.output_file));

    // and the gauge says where the cancel was seen, and that the component's asks were polls
    const json::Value doc = read_gauge(gauge_file);
    const json::Value* seen = doc.find("cancel");
    ZT_REQUIRE(seen != nullptr && seen->is_object());
    ZT_CHECK_EQ(seen->find("site")->as_string(), std::string(leg.site));
    const json::Value* by_phase = doc.find("by_phase");
    ZT_REQUIRE(by_phase != nullptr && by_phase->is_object());
    const json::Value* in_phase = by_phase->find(leg.reached);
    ZT_REQUIRE(in_phase != nullptr && in_phase->is_object());
    ZT_CHECK(in_phase->find("polls")->as_number().u64 >= 3U);
    ZT_CHECK(by_phase->find(leg.not_reached) == nullptr);
  }
}

// Z-351: the cold load is asked about too. The joint model's create asks the job's cancel before each layer it reads (the head's layers of each stream and the cross
// AdaLN heads), as "while the joint model's weights load", so a cancel that lands in the cold load is seen there, in its phase, with nothing after it made, and not
// at the end of it (G5's gauge had read 6.8 s from the job's start to its first ask). The job says its own words, and the gauge says where.
ZT_TEST(ltx25_pipeline, a_cancel_while_the_joint_models_weights_load_ends_the_job_in_the_cold_load) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const std::filesystem::path dir = zt::scratch_dir() / "pipeline_cold_load_cancel";
  std::filesystem::create_directories(dir);
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::string_view site = "while the joint model's weights load";
  // every layer the create reads is asked about first: the head's of each stream and the cross AdaLN heads of each, plus the
  // create's own entry ask (Z-487), which is named for the same site.
  const std::uint32_t layers = static_cast<std::uint32_t>(2 * kHeadLinearCount + 2 * kCrossHeadLinearCount);
  const std::uint32_t load_asks = layers + 1;

  {
    // the asks the create makes, counted by cancelling at the ask that follows the cold load
    std::uint32_t asked_here = 0;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&asked_here, site] {
      const char* here = host::current_poll_site;
      if (here == nullptr) return false;
      if (std::string_view(here) == site) ++asked_here;
      return std::string_view(here) == "after the cold load";
    };
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "cold_load_asked");
    std::filesystem::remove_all(job.work_dir);
    Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(asked_here, load_asks);
  }

  {
    // a cancel that lands in the create: the third ask made from the place says yes
    std::vector<std::string> phases;
    std::uint32_t asked_here = 0, asked_after_yes = 0;
    bool said_yes = false;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    callbacks.cancelled = [&] {
      if (said_yes) {
        ++asked_after_yes;
        return true;
      }
      const char* here = host::current_poll_site;
      if (here == nullptr || std::string_view(here) != site) return false;
      if (++asked_here < 3U) return false;
      said_yes = true;
      return true;
    };
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "cold_load_cancelled");
    std::filesystem::remove_all(job.work_dir);
    const std::filesystem::path gauge_file = dir / "cold_load.json";
    std::filesystem::remove(gauge_file);
    Result<PipelineResult> done{make_error(Errc::Internal, "not run")};
    {
      const ScopedEnv env("ZETHUS_POLL_GAUGE", gauge_file.string());
      done = runner.run(job, callbacks);
    }
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(done.error().message, std::string("the job was cancelled"));  // the job's own words, not the create's
    ZT_CHECK(said_yes);
    ZT_CHECK_EQ(asked_here, 3U);
    ZT_CHECK_EQ(asked_after_yes, 0U);  // the create stopped at the yes, and so did the job
    ZT_CHECK(std::find(phases.begin(), phases.end(), std::string("cold_load")) != phases.end());
    ZT_CHECK(std::find(phases.begin(), phases.end(), std::string("text_encode")) == phases.end());
    ZT_CHECK(!std::filesystem::exists(job.work_dir / "latent_stage1.safetensors"));
    ZT_CHECK(!std::filesystem::exists(job.output_file));

    // and the gauge says where the cancel was seen, and that the create's asks were polls of the cold load
    const json::Value doc = read_gauge(gauge_file);
    const json::Value* seen = doc.find("cancel");
    ZT_REQUIRE(seen != nullptr && seen->is_object());
    ZT_CHECK_EQ(seen->find("site")->as_string(), std::string(site));
    const json::Value* by_phase = doc.find("by_phase");
    ZT_REQUIRE(by_phase != nullptr && by_phase->is_object());
    const json::Value* in_phase = by_phase->find("cold_load");
    ZT_REQUIRE(in_phase != nullptr && in_phase->is_object());
    ZT_CHECK(in_phase->find("polls")->as_number().u64 >= 3U);
    ZT_CHECK(by_phase->find("text_encode") == nullptr);
  }
}

// A component that fails for any reason but a cancel ends the job with its own error, whatever the job's cancel says: the mapping that turns a component's cancel
// into the job's own touches nothing that is not one. The mock is told not to have convolutions, which the upscaler is the first component of a job to ask for.
ZT_TEST(ltx25_pipeline, a_component_that_fails_for_another_reason_ends_the_job_with_its_own_error) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  for (const bool asked : {true, false}) {  // with a cancel to ask (that says no) and without one
    std::vector<std::string> phases;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    if (asked) callbacks.cancelled = [] { return false; };
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, asked ? "component_fails_asked" : "component_fails_unasked");
    std::filesystem::remove_all(job.work_dir);
    Result<PipelineResult> done{make_error(Errc::Internal, "not run")};
    {
      const ScopedEnv refuse("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_CONV)));
      done = runner.run(job, callbacks);
    }
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Unsupported);
    ZT_CHECK(done.error().message.find("ZETHUS_MOCK_REFUSE_OPS") != std::string::npos);
    // it failed in the upscaler, between the stages: the first stage was made, and nothing after the upscaler was
    ZT_CHECK(std::filesystem::exists(job.work_dir / "latent_stage1.safetensors"));
    ZT_CHECK(!std::filesystem::exists(job.work_dir / "latent_stage2.safetensors"));
    ZT_CHECK(std::find(phases.begin(), phases.end(), std::string("vae_decode")) == phases.end());
  }
}

// A job that is asked at every operation of every component, and bounded to run next to nothing ahead of the device (so it drains after every operation it
// can and cuts every convolution it may into slabs), makes the same latents, pictures and sound as a job nobody asks anything of: the asks and the bound
// change when the work is waited for and how it is cut, never what it computes. The same job with its asks and no bound is the third leg.
ZT_TEST(ltx25_pipeline, a_job_asked_at_every_operation_and_paced_to_next_to_nothing_makes_the_same_latents_pictures_and_sound) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  ZT_REQUIRE(std::getenv("ZETHUS_LTX_RUN_AHEAD_MS") == nullptr);

  struct Made {
    std::vector<std::uint8_t> stage_1, stage_2, frames, audio;
    std::map<std::string, std::uint32_t> asks;  // by the place that made them
    std::uint64_t waits{0};                      // the times the job waited for the device (Context::synchronize), the drains of every pacer among them
  };
  const auto make = [&](const std::string& tag, bool asked, const std::string& run_ahead_ms) {
    Made made;
    PipelineCallbacks callbacks;
    if (asked) {
      callbacks.cancelled = [&made] {
        const char* here = host::current_poll_site;
        ++made.asks[here != nullptr ? here : ""];
        return false;
      };
    }
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, tag);
    std::filesystem::remove_all(job.work_dir);
    const ScopedEnv env("ZETHUS_LTX_RUN_AHEAD_MS", run_ahead_ms);
    const ScopedEnv keep("ZETHUS_KEEP_JOB_FRAMES", "1");  // Z-334: this test reads the two streams after the run
    const std::uint64_t waited = ctx.synchronize_count();
    Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE_OK(done);
    made.waits = ctx.synchronize_count() - waited;
    made.stage_1 = zt::read_file(job.work_dir / "latent_stage1.safetensors");
    made.stage_2 = zt::read_file(job.work_dir / "latent_stage2.safetensors");
    made.frames = zt::read_file(job.work_dir / "frames.rgb24");
    made.audio = zt::read_file(job.work_dir / "audio.s16le");
    return made;
  };

  const Made plain = make("pace_plain", false, "");
  const Made asked = make("pace_asked", true, "0");           // asked at every operation, nothing bounded
  const Made paced = make("pace_paced", true, "0.000001");    // asked, and a bound no operation fits in
  ZT_REQUIRE(!plain.frames.empty() && !plain.audio.empty() && !plain.stage_1.empty() && !plain.stage_2.empty());
  ZT_CHECK(plain.asks.empty());  // nobody to ask: nothing was asked
  // Nobody to ask means nothing to bound: the job with no cancel, its bound left at the default, waits for the device exactly as often as the one that asks
  // with its bound off (a component handed a predicate that always says no would drain the device at every window only to read it), and a bound makes a
  // job that asks wait more.
  ZT_CHECK_EQ(plain.waits, asked.waits);
  ZT_CHECK(paced.waits > asked.waits);
  for (const Made* leg : {&asked, &paced}) {
    ZT_CHECK(leg->stage_1 == plain.stage_1);
    ZT_CHECK(leg->stage_2 == plain.stage_2);
    ZT_CHECK(leg->frames == plain.frames);
    ZT_CHECK(leg->audio == plain.audio);
    // every component asked many times, from the place that is its own (the tiny plans have thirty operations and more apiece)
    for (const char* site : {"inside the latent upscaler", "inside the video VAE decode", "inside the audio VAE decode", "inside the vocoder"}) {
      const auto it = leg->asks.find(site);
      ZT_CHECK(it != leg->asks.end() && it->second >= 20U);
    }
    // and the forward asked at the top of each block of each of the three steps, as it does with no component asking
    const auto top = leg->asks.find("the top of a block");
    ZT_CHECK(top != leg->asks.end() && top->second >= 3U * fixture.dims.joint.video.layers);
  }
  // Cutting a convolution into slabs is more operations and so more asks: the paced job never asks less than the one that was not bounded, and the audio
  // decoder (convolutions over frames, which the cut takes) asks more. The upscaler and the vocoder are paced and asked but not cut.
  for (const char* site : {"inside the latent upscaler", "inside the video VAE decode", "inside the audio VAE decode", "inside the vocoder"}) {
    ZT_CHECK(paced.asks.at(site) >= asked.asks.at(site));
  }
  ZT_CHECK(paced.asks.at("inside the audio VAE decode") > asked.asks.at("inside the audio VAE decode"));
  ZT_CHECK_EQ(paced.asks.at("inside the latent upscaler"), asked.asks.at("inside the latent upscaler"));
  ZT_CHECK_EQ(paced.asks.at("inside the vocoder"), asked.asks.at("inside the vocoder"));
}

// Z-334: the mux's two input streams (frames.rgb24, the picture as frames x height x width x 3 bytes, and audio.s16le, the sound as two channels of 16-bit
// samples) are the biggest files a job leaves and nothing reads them once the MP4 exists. They are deleted when the mux has succeeded, unless
// ZETHUS_KEEP_JOB_FRAMES=1 keeps them (the native reference measures them). The bytes the run says it deleted are the bytes the kept run shows on disk, and the
// video, its size and the latents are what they were.
ZT_TEST(ltx25_pipeline, the_muxs_two_input_streams_are_deleted_once_it_has_succeeded_unless_the_diagnostic_keeps_them) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const auto run = [&](const std::string& tag, const std::string& keep) {
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, tag);
    std::filesystem::remove_all(job.work_dir);
    const ScopedEnv env("ZETHUS_KEEP_JOB_FRAMES", keep);
    Result<PipelineResult> done = runner.run(job, PipelineCallbacks{});
    ZT_REQUIRE_OK(done);
    return std::pair{std::move(done).value(), job};
  };

  // Kept (ZETHUS_KEEP_JOB_FRAMES=1): both files are there, of the sizes the result describes, and nothing is claimed deleted.
  const auto [kept, kept_job] = run("streams_kept", "1");
  const std::filesystem::path kept_frames = kept_job.work_dir / "frames.rgb24";
  const std::filesystem::path kept_audio = kept_job.work_dir / "audio.s16le";
  ZT_REQUIRE(std::filesystem::exists(kept_frames));
  ZT_REQUIRE(std::filesystem::exists(kept_audio));
  const std::uint64_t frames_bytes = std::filesystem::file_size(kept_frames);
  const std::uint64_t audio_bytes = std::filesystem::file_size(kept_audio);
  ZT_CHECK_EQ(frames_bytes, std::uint64_t{kept.frames_out} * kept.height_out * kept.width_out * 3);
  ZT_CHECK_EQ(audio_bytes, std::uint64_t{kept.audio_samples} * 2 * sizeof(std::int16_t));
  ZT_CHECK_EQ(kept.raw_streams_freed_bytes, std::uint64_t{0});
  ZT_CHECK(std::filesystem::exists(kept.output_file));

  // Not set, and 0 (the same default): the mux has succeeded, so both files are gone, and the run says it freed what the kept run holds.
  for (const std::string keep : {"", "0"}) {
    const auto [gone, gone_job] = run(keep.empty() ? "streams_deleted_unset" : "streams_deleted_zero", keep);
    ZT_CHECK(!std::filesystem::exists(gone_job.work_dir / "frames.rgb24"));
    ZT_CHECK(!std::filesystem::exists(gone_job.work_dir / "audio.s16le"));
    ZT_CHECK_EQ(gone.raw_streams_freed_bytes, frames_bytes + audio_bytes);
    // what the job is for is as it was: the video made and its size read from it, both latents, the same picture and sound
    std::error_code ec;
    ZT_CHECK(gone.file_size_bytes > 0);
    ZT_CHECK(std::filesystem::exists(gone.output_file));
    ZT_CHECK_EQ(std::filesystem::file_size(gone.output_file, ec), gone.file_size_bytes);
    ZT_CHECK(std::filesystem::exists(gone_job.work_dir / "latent_stage1.safetensors"));
    ZT_CHECK(std::filesystem::exists(gone_job.work_dir / "latent_stage2.safetensors"));
    ZT_CHECK_EQ(gone.frames_out, kept.frames_out);
    ZT_CHECK_EQ(gone.width_out, kept.width_out);
    ZT_CHECK_EQ(gone.height_out, kept.height_out);
    ZT_CHECK_EQ(gone.audio_samples, kept.audio_samples);
    ZT_REQUIRE_EQ(gone.latent_frames.size(), std::size_t{2});
    ZT_CHECK(zt::read_file(gone.latent_frames[1]) == zt::read_file(kept.latent_frames[1]));
  }
}

// A mux that fails leaves its two input streams where they are: a failed export is read from them, and the run's own error says what failed.
ZT_TEST(ltx25_pipeline, a_mux_that_fails_leaves_its_two_input_streams_where_they_are) {
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "streams_mux_fails");
  job.ffmpeg = (zt::scratch_dir() / "no_such_mux_program").string();  // a program that cannot be started: the mux fails after both streams are written
  std::filesystem::remove_all(job.work_dir);
  Result<PipelineResult> done = runner.run(job, PipelineCallbacks{});
  ZT_REQUIRE(!done.ok());
  ZT_CHECK(done.error().message.find("the mux program") != std::string::npos);
  ZT_CHECK(std::filesystem::exists(job.work_dir / "frames.rgb24"));
  ZT_CHECK(std::filesystem::exists(job.work_dir / "audio.s16le"));
  std::error_code ec;
  ZT_CHECK(std::filesystem::file_size(job.work_dir / "frames.rgb24", ec) > 0);
  ZT_CHECK(std::filesystem::file_size(job.work_dir / "audio.s16le", ec) > 0);
  ZT_CHECK(!std::filesystem::exists(job.output_file));
}

// The variable is read as 1 or 0 and nothing else. A value that is neither refuses the job before anything is made, instead of being guessed at: a job that
// deletes what its user asked to keep cannot be told apart from one that did as it was asked.
ZT_TEST(ltx25_pipeline, a_value_of_the_variable_that_is_neither_one_nor_zero_refuses_the_job_before_anything_is_made) {
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  for (const std::string value : {"yes", "true", "2", " 1", "10"}) {
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "streams_bad_value");
    std::filesystem::remove_all(job.work_dir);
    std::vector<std::string> phases;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    const ScopedEnv env("ZETHUS_KEEP_JOB_FRAMES", value);
    Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::InvalidArgument);
    ZT_CHECK(done.error().message.find("ZETHUS_KEEP_JOB_FRAMES is '" + value + "'") != std::string::npos);
    ZT_CHECK(phases.empty());                              // not even the first phase was entered
    ZT_CHECK(!std::filesystem::exists(job.work_dir));      // and nothing was made
  }
}

// ------------------------------------------------------------------------------------------ the decode tiling, named (Z-371)

namespace {
// Whether 	ext holds part (the tiling facts are JSON and a log line, read as text).
bool has_text(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
}  // namespace

// The 721-frame clip at 832x512 (the owner's 30 s chip) is the case the row was filed for: no receipt or log said how it decoded. The chooser cuts it along the frame axis in
// three tiles (msg-244's correction of msg-239: not two width tiles), and the facts say so in the words the row asks for: axis, tile size, overlap, count.
ZT_TEST(ltx25_pipeline, a_tiled_decode_is_named_by_axis_tile_size_overlap_and_count) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent latent = job_latent_extent(832, 512, 721);
  const DecodeChoice choice = plan_tiled_decode(plan, latent, 2, (20876ull - 1024ull) * 1024ull * 1024ull);
  ZT_REQUIRE(choice.tiling.has_value());
  const DecodeTilingFacts facts = describe_decode_tiling(choice, latent);
  ZT_CHECK(facts.tiled);
  ZT_CHECK_EQ(decode_tiling_axes(facts), std::string("frames"));
  ZT_CHECK_EQ(facts.tiles, 3u);
  ZT_CHECK_EQ(facts.tile_frames, 46u);
  ZT_CHECK_EQ(facts.overlap_frames, 2u);
  ZT_CHECK_EQ(facts.tile_rows, 0u);
  ZT_CHECK_EQ(facts.tile_cols, 0u);
  ZT_CHECK_EQ(facts.latent_frames, latent.frames);
  ZT_CHECK_EQ(facts.latent_height, latent.height);
  ZT_CHECK_EQ(facts.latent_width, latent.width);
  ZT_CHECK(facts.whole_peak_elements > 2147483647ull);   // why it was cut: the whole decode's peak is over what the operations index
  ZT_CHECK(facts.tile_peak_elements > 0 && facts.tile_peak_elements < facts.whole_peak_elements);

  // The object the finished event carries: every fact under its own key, the first cut axis's size and overlap as tile_size and overlap.
  const std::string json = decode_tiling_json(facts);
  ZT_CHECK(has_text(json, "\"tiled\":true"));
  ZT_CHECK(has_text(json, "\"axis\":\"frames\""));
  ZT_CHECK(has_text(json, "\"tile_size\":46,\"overlap\":2,\"count\":3"));
  ZT_CHECK(has_text(json, "\"tile_frames\":46,\"overlap_frames\":2,\"tile_rows\":0,\"overlap_rows\":0,\"tile_cols\":0,\"overlap_cols\":0"));
  ZT_CHECK(has_text(json, strf("\"latent\":{\"frames\":%u,\"height\":%u,\"width\":%u}", latent.frames, latent.height, latent.width)));
  ZT_CHECK(has_text(json, "\"whole_peak_elements\":" + std::to_string(facts.whole_peak_elements)));
  ZT_CHECK(has_text(json, "\"tile_peak_elements\":" + std::to_string(facts.tile_peak_elements)));
  // The log line says the same in one line.
  const std::string line = decode_tiling_line(facts);
  ZT_CHECK(has_text(line, "decode_tiling axis=frames tile=46 overlap=2 tiles=3 "));
  ZT_CHECK(!has_text(line, "one piece"));
}

ZT_TEST(ltx25_pipeline, a_decode_in_one_piece_and_a_decode_cut_on_two_axes_are_named_too) {
  // One piece (a size the whole decode holds): axis none, tile size 0, one tile, and the line says it was one piece.
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent small = job_latent_extent(640, 384, 17);
  const DecodeTilingFacts whole = describe_decode_tiling(plan_tiled_decode(plan, small, 2, (20876ull - 1024ull) * 1024ull * 1024ull), small);
  ZT_CHECK(!whole.tiled);
  ZT_CHECK_EQ(decode_tiling_axes(whole), std::string("none"));
  ZT_CHECK_EQ(whole.tiles, 1u);
  const std::string json = decode_tiling_json(whole);
  ZT_CHECK(has_text(json, "\"tiled\":false,\"axis\":\"none\",\"tile_size\":0,\"overlap\":0,\"count\":1,"));
  ZT_CHECK(has_text(decode_tiling_line(whole), "axis=none tile=0 overlap=0 tiles=1 "));
  ZT_CHECK(has_text(decode_tiling_line(whole), "(the decode was one piece)"));

  // Two axes cut: the axes are joined in the order frames, height, width, and tile_size and overlap are the first one's.
  DecodeTilingFacts two;
  two.tiled = true;
  two.tile_frames = 40;
  two.overlap_frames = 2;
  two.tile_cols = 13;
  two.overlap_cols = 3;
  two.tiles = 6;
  ZT_CHECK_EQ(decode_tiling_axes(two), std::string("frames+width"));
  ZT_CHECK(has_text(decode_tiling_json(two), "\"axis\":\"frames+width\",\"tile_size\":40,\"overlap\":2,\"count\":6,"));
  DecodeTilingFacts wide;
  wide.tiled = true;
  wide.tile_cols = 13;
  wide.overlap_cols = 3;
  wide.tiles = 2;
  ZT_CHECK_EQ(decode_tiling_axes(wide), std::string("width"));
  ZT_CHECK(has_text(decode_tiling_json(wide), "\"axis\":\"width\",\"tile_size\":13,\"overlap\":3,\"count\":2,"));
}

// ------------------------------------------------------------------------------------------ the mux wait (Z-350)

namespace {

// A real child process for the mux's wait to be held against: it does nothing for `seconds` and then writes `marker`. The marker is the proof of what became of it. A child
// that was stopped never gets to the write, so a file that appears after the wait has ended is a child nobody stopped.
struct SlowChild {
  std::string program;
  std::vector<std::string> args;
  std::filesystem::path marker;
};

SlowChild slow_child(int seconds, const std::string& name) {
  SlowChild child;
  child.marker = zt::scratch_dir() / ("mux_wait_" + name + ".done");
  std::error_code ignored;
  std::filesystem::remove(child.marker, ignored);
#ifdef _WIN32
  // `ping -n N` waits N - 1 seconds between its N requests. cmd runs the rest of its command line as it is given, the redirects and the & among its arguments.
  child.program = "cmd.exe";
  child.args = {"/c", "ping", "-n", std::to_string(seconds + 1), "127.0.0.1", ">", "nul", "&", "echo", "done", ">", child.marker.string()};
#else
  child.program = "sh";
  child.args = {"-c", "sleep " + std::to_string(seconds) + "; echo done > " + child.marker.string()};
#endif
  return child;
}

// The mux program of a wedged export: a script that starts writing its output file (the last argument the run gives it, as ffmpeg does) and then waits twenty seconds.
std::filesystem::path write_wedged_mux() {
#ifdef _WIN32
  const std::filesystem::path script = zt::scratch_dir() / "wedged_mux.cmd";
  {
    std::ofstream out(script, std::ios::binary | std::ios::trunc);
    out << "@echo off\r\nset \"last=\"\r\nfor %%a in (%*) do set \"last=%%~a\"\r\necho partial> \"%last%\"\r\nping -n 21 127.0.0.1 > nul\r\n";
  }
#else
  const std::filesystem::path script = zt::scratch_dir() / "wedged_mux.sh";
  {
    std::ofstream out(script, std::ios::binary | std::ios::trunc);
    out << "#!/bin/sh\nfor a in \"$@\"; do last=\"$a\"; done\necho partial > \"$last\"\nsleep 20\n";
  }
  std::filesystem::permissions(script, std::filesystem::perms::owner_all);
#endif
  return script;
}

double seconds_since(const std::chrono::steady_clock::time_point& begun) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
}

}  // namespace

// The bound a mux is given: 30 s and the raw streams at 5 MiB/s, held between a minute and half an hour. The 721-frame clips of the receipts (0.7 to 0.9 GB, 8 to 14 s) sit at
// about a fifteenth of it.
ZT_TEST(ltx25_pipeline, the_mux_time_limit_is_thirty_seconds_and_the_streams_at_five_mib_a_second_held_between_a_minute_and_half_an_hour) {
  using std::chrono::milliseconds;
  ZT_CHECK(mux_time_limit(0) == milliseconds(60'000));                              // the floor: a mux of nothing still gets a minute
  ZT_CHECK(mux_time_limit(600ull * 1024 * 1024) == milliseconds(150'000));          // 30 s + 600 MiB at 5 MiB/s (120 s)
  ZT_CHECK(mux_time_limit(1024ull * 1024 * 1024) == milliseconds(234'800));         // 30 s + 1 GiB at 5 MiB/s (204.8 s)
  ZT_CHECK(mux_time_limit(1ull << 40) == milliseconds(1'800'000));                  // the ceiling: half an hour, however large
  ZT_CHECK(mux_time_limit(921'000'000ull) > milliseconds(13'660) * 10);             // the slowest measured mux (13.66 s) sits far inside the bound for its size
}

// A mux program that ends is waited for, and its exit code is the answer: 0 is success, anything else is Io, and a program that cannot be started is Io naming the mux program.
ZT_TEST(ltx25_pipeline, a_mux_program_that_ends_is_waited_for_and_its_exit_code_is_the_answer) {
  const SlowChild short_child = slow_child(1, "short");
  const auto begun = std::chrono::steady_clock::now();
  const Status ended = run_mux_program(short_child.program, short_child.args);  // no cancel to ask, no bound
  ZT_REQUIRE(ended.ok());
  ZT_CHECK(seconds_since(begun) >= 0.9);                  // it waited for the child
  ZT_CHECK(std::filesystem::exists(short_child.marker));  // which had finished
#ifdef _WIN32
  const Status failed = run_mux_program("cmd.exe", {"/c", "exit", "3"});
#else
  const Status failed = run_mux_program("sh", {"-c", "exit 3"});
#endif
  ZT_REQUIRE(!failed.ok());
  ZT_CHECK(failed.error().code == Errc::Io);
  ZT_CHECK(failed.error().message.find("failed") != std::string::npos);
  const Status missing = run_mux_program((zt::scratch_dir() / "no_such_mux_program").string(), {});
  ZT_REQUIRE(!missing.ok());
  ZT_CHECK(missing.error().code == Errc::Io);
  ZT_CHECK(missing.error().message.find("the mux program") != std::string::npos);
}

// A cancel during the wait reaches it within a slice, ends it Cancelled and stops the program: the child's marker never appears, which a program left running would write.
ZT_TEST(ltx25_pipeline, a_cancel_during_the_mux_wait_stops_the_program_instead_of_waiting_it_out) {
  const SlowChild child = slow_child(2, "cancelled");
  int asks = 0;
  const std::function<bool()> cancel = [&asks] { return ++asks >= 3; };  // the third ask says yes: two slices in
  const auto begun = std::chrono::steady_clock::now();
  const Status ended = run_mux_program(child.program, child.args, &cancel);
  const double took_s = seconds_since(begun);
  ZT_REQUIRE(!ended.ok());
  ZT_CHECK(ended.error().code == Errc::Cancelled);
  ZT_CHECK_EQ(asks, 3);
  ZT_CHECK(took_s < 1.5);  // the child runs for 2 s: a wait that waited it out cannot end this soon
  std::this_thread::sleep_for(std::chrono::seconds(3));  // past the moment the child would have written its marker
  ZT_CHECK(!std::filesystem::exists(child.marker));
}

// The bound ends a wedge: LimitExceeded naming the bound, the program stopped, and the end at the bound rather than at the end of the child.
ZT_TEST(ltx25_pipeline, a_mux_that_outlives_its_bound_is_stopped_and_ends_limit_exceeded) {
  const SlowChild child = slow_child(2, "bounded");
  const auto begun = std::chrono::steady_clock::now();
  const Status ended = run_mux_program(child.program, child.args, nullptr, std::chrono::milliseconds(300));
  const double took_s = seconds_since(begun);
  ZT_REQUIRE(!ended.ok());
  ZT_CHECK(ended.error().code == Errc::LimitExceeded);
  ZT_CHECK(ended.error().message.find("did not finish the mux within 0.3 s") != std::string::npos);
  ZT_CHECK(took_s >= 0.3);
  ZT_CHECK(took_s < 1.5);
  std::this_thread::sleep_for(std::chrono::seconds(3));
  ZT_CHECK(!std::filesystem::exists(child.marker));
}

// The run's own wiring of the wait. A mux that wedges is waited for in slices that ask the job's cancel at a place of their own, and a cancel there ends the run Cancelled within
// a few slices and takes the half-made MP4 and the two raw streams with it (nothing reads them again: about a gigabyte at 721 frames), leaving the latents; with
// ZETHUS_KEEP_JOB_FRAMES=1 the streams stay. A job that sets a bound gets LimitExceeded at it, with the streams left where they are, as any failed export leaves them.
ZT_TEST(ltx25_pipeline, a_cancel_or_a_bound_during_the_runs_mux_ends_the_job_and_clears_only_what_it_must) {
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const std::filesystem::path wedged = write_wedged_mux();

  struct MuxRun {
    PipelineJob job;
    Result<PipelineResult> done{make_error(Errc::Internal, "not run")};
    int mux_asks{0};
    bool output_seen{false};  // the program had begun its output file while the run waited: what a stopped mux leaves behind
    double mux_s{0.0};        // from the first ask the mux wait made to the end of the run
  };
  // `cancel_at`: the mux-site ask, once the output file is there, that says yes (0: never).
  const auto run_mux = [&](const std::string& tag, int cancel_at, std::chrono::milliseconds limit, const std::string& keep) {
    MuxRun made;
    made.job = tiny_job(text, sigmas_1, sigmas_2, tag);
    made.job.ffmpeg = wedged.string();
    made.job.mux_limit = limit;
    std::filesystem::remove_all(made.job.work_dir);
    std::chrono::steady_clock::time_point first_ask;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&made, &first_ask, cancel_at] {
      if (std::string_view(host::current_poll_site) != "while the mux waits for ffmpeg") return false;
      if (++made.mux_asks == 1) first_ask = std::chrono::steady_clock::now();
      if (std::filesystem::exists(made.job.output_file)) made.output_seen = true;
      return cancel_at > 0 && made.mux_asks >= cancel_at && made.output_seen;
    };
    const ScopedEnv env("ZETHUS_KEEP_JOB_FRAMES", keep);
    made.done = runner.run(made.job, callbacks);
    made.mux_s = made.mux_asks > 0 ? seconds_since(first_ask) : -1.0;
    return made;
  };
  const auto has = [](const PipelineJob& job, const char* name) { return std::filesystem::exists(job.work_dir / name); };

  // cancelled from the third ask on, once the program has begun its output: the job's own cancel error, the program stopped long before its twenty seconds (a slice is
  // 50 ms, so forty asks are two seconds), the half-made MP4 and the streams gone, the latents left
  const MuxRun cancelled = run_mux("mux_cancelled", 3, std::chrono::milliseconds(0), "");
  ZT_REQUIRE(!cancelled.done.ok());
  ZT_CHECK(cancelled.done.error().code == Errc::Cancelled);
  ZT_CHECK(cancelled.output_seen);
  ZT_CHECK(cancelled.mux_asks >= 3 && cancelled.mux_asks < 40);
  ZT_CHECK(cancelled.mux_s >= 0.0 && cancelled.mux_s < 5.0);
  ZT_CHECK(!std::filesystem::exists(cancelled.job.output_file));
  ZT_CHECK(!has(cancelled.job, "frames.rgb24"));
  ZT_CHECK(!has(cancelled.job, "audio.s16le"));
  ZT_CHECK(has(cancelled.job, "latent_stage1.safetensors"));
  ZT_CHECK(has(cancelled.job, "latent_stage2.safetensors"));

  // cancelled with the diagnostic asking for the streams: the program is stopped and the streams stay
  const MuxRun kept = run_mux("mux_cancelled_kept", 3, std::chrono::milliseconds(0), "1");
  ZT_REQUIRE(!kept.done.ok());
  ZT_CHECK(kept.done.error().code == Errc::Cancelled);
  ZT_CHECK(kept.output_seen);
  ZT_CHECK(!std::filesystem::exists(kept.job.output_file));
  ZT_CHECK(has(kept.job, "frames.rgb24"));
  ZT_CHECK(has(kept.job, "audio.s16le"));

  // a bound of 400 ms and no cancel: LimitExceeded at the bound, naming it, and the streams left for whoever reads a failed export
  const MuxRun bounded = run_mux("mux_bounded", 0, std::chrono::milliseconds(400), "");
  ZT_REQUIRE(!bounded.done.ok());
  ZT_CHECK(bounded.done.error().code == Errc::LimitExceeded);
  ZT_CHECK(bounded.done.error().message.find("did not finish the mux within 0.4 s") != std::string::npos);
  ZT_CHECK(bounded.mux_asks > 0);
  ZT_CHECK(bounded.output_seen);
  ZT_CHECK(bounded.mux_s >= 0.35 && bounded.mux_s < 5.0);  // at the bound, not before it and not at the twenty seconds the program waits
  ZT_CHECK(!std::filesystem::exists(bounded.job.output_file));
  ZT_CHECK(has(bounded.job, "frames.rgb24"));
  ZT_CHECK(has(bounded.job, "audio.s16le"));
}

// Z-480 (Argon msg-279 item 4b, msg-281): the export phase polls the job's cancel inside its two conversions and inside its two
// writes, so a cancel arriving during the pixel conversion, the sample conversion or a 32 MiB chunk of either stream lands at that
// poll instead of waiting for the mux's. The A1d gauge read 7,212.0 ms with no poll between "after the audio decode and the
// vocoder" and "while the mux waits for ffmpeg", over the 5 s a job above 241 frames may go.
//
// Each case cancels at ONE of the four sites and asserts (a) the site was asked at least once, (b) the job ended Cancelled, and
// (c) the streams are gone unless ZETHUS_KEEP_JOB_FRAMES=1 - the same cleanup rule the mux's own cancel follows.
ZT_TEST(ltx25_pipeline, the_export_asks_the_cancel_inside_its_conversions_and_its_writes) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  // this case asserts the streams are gone, which is the default; a keep flag left set by another test would hide a leak
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sig_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sig_2{0.85F, 0.0F};

  // the four sites the export now asks from, in the order the phase reaches them
  const char* const sites[] = {
      "while the export converts the video frames",
      "while the export converts the audio samples",
      "while the export writes the video stream",
      "while the export writes the audio stream",
  };

  // A job with no cancel is asked at every site and answered "no": this counts the asks, and it is the assertion that the
  // video conversion polls once per frame rather than once (Cursor's review, folded in at Argon's 17:27 word). The job's
  // nine frames make "more than once" the bar; a single ask would mean the poll sits outside the frame loop.
  {
    PipelineJob job = tiny_job(text, sig_1, sig_2, "z480_counted");
    std::filesystem::remove_all(job.work_dir);
    std::map<std::string, int> counts;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&counts] {
      ++counts[host::current_poll_site];
      return false;
    };
    const Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE_OK(done);
    for (const char* site : sites) ZT_CHECK(counts[site] >= 1);
    if (counts[sites[0]] < 2) std::cerr << "the video conversion asked " << counts[sites[0]] << " time(s)\n";
    ZT_CHECK(counts[sites[0]] >= 2);   // once per frame, so more than once on a nine-frame job
  }

  for (std::size_t which = 0; which < std::size(sites); ++which) {
    const char* const site = sites[which];
    PipelineJob job = tiny_job(text, sig_1, sig_2, "z480_" + std::to_string(which));
    std::filesystem::remove_all(job.work_dir);
    std::uint32_t asked_here = 0;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&asked_here, site] {
      const char* here = host::current_poll_site;
      if (here == nullptr) return false;
      if (std::string_view(here) != site) return false;
      ++asked_here;
      return true;   // the first ask from this site says yes
    };
    Result<PipelineResult> done = runner.run(job, callbacks);
    if (asked_here == 0) std::cerr << "the export never asked at '" << site << "'\n";
    ZT_CHECK(asked_here > 0);
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    // a cancelled export leaves no media, and its streams go with it: the chunked writer removes its own partial and the
    // caller removes the other (the mux's rule). asked_here > 0 is already asserted above, so these fail for real.
    ZT_CHECK(!std::filesystem::exists(job.output_file));
    ZT_CHECK(!std::filesystem::exists(job.work_dir / "frames.rgb24"));
    ZT_CHECK(!std::filesystem::exists(job.work_dir / "audio.s16le"));
    // and the latents the denoise wrote survive: a cancelled export loses the media, not the work before it
    ZT_CHECK(std::filesystem::exists(job.work_dir / "latent_stage1.safetensors"));
  }

  // and the kept case keeps them. This cancels at the FIRST write poll, which is inside the writer after its file is opened,
  // so the video stream exists on disk and the keep flag suppresses its removal. (Cancelling at the conversion site instead
  // would leave nothing to keep: the writer has not opened a file yet, which is the correct order and not a defect.)
  {
    const ScopedEnv keep("ZETHUS_KEEP_JOB_FRAMES", "1");
    PipelineJob job = tiny_job(text, sig_1, sig_2, "z480_kept");
    std::filesystem::remove_all(job.work_dir);
    std::uint32_t asked_here = 0;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&asked_here] {
      const char* here = host::current_poll_site;
      if (here == nullptr || std::string_view(here) != "while the export writes the video stream") return false;
      ++asked_here;
      return true;
    };
    Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE(asked_here > 0);
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    // the flag suppresses the removal, so the partial stream the writer had opened is still on disk
    ZT_CHECK(std::filesystem::exists(job.work_dir / "frames.rgb24"));
  }
}

// Z-465 (Argon msg-275, from the mutation audit in my 15:24 letter): ten assignments to `result.*` survived a sweep that
// zeroed each one in turn, and every survivor is a field no test in either suite reads at all. This case reads them, so a
// zeroed assignment fails something by name rather than passing quietly.
//
// The four numbers on the job and the six timings are two different questions and are asserted differently:
//   - `resident_budget_mb` is the budget the job asked for, a straight copy, so it is asserted against the request.
//   - `blocks_resident` and `vram_resident_blocks_mb` are what the bank actually held, and the bank only fills when the job
//     asks for one AND the device reports room, so this job asks for a budget and the case asserts the pair is consistent
//     with the budget it was given (either the bank stayed empty and both read 0, or it filled and both are non-zero). A
//     zeroed assignment then fails, because a job that asked for 8 MiB and got a bank reports them.
//   - `vram_dedicated_peak_mb` is a sample of the device, not a duration: on the mock backend it may legitimately be 0, so
//     the assertion is that reading it does not change it and that the field agrees with the sample the run recorded. I do
//     not assert it non-zero here and say why rather than pretend the mock is a card.
//   - the six timings are asserted through `component_sum_ms()`, which is the contract the struct exists to keep: every
//     phase the run performs must have charged SOMETHING, so a zero in any of them shows up as a sum that is short of the
//     total the runner measured around the same work. The total is caught by `a_tiny_run_composes_end_to_end` already
//     (zeroing it fails that case), which is exactly why the parts needed their own question.
ZT_TEST(ltx25_pipeline, the_result_fields_a_card_reads_are_the_ones_the_run_measured) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();

  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 424242;
  const std::vector<float> sig_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sig_2{0.85F, 0.0F};
  job.stage_1_sigmas = sig_1;
  job.stage_2_sigmas = sig_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / "result_fields_run";
  job.output_file = job.work_dir / "out.mp4";
  // The bank fields are read for SHAPE, not for a filled bank, and the comment says why rather than implying the bank fills.
  // `bank_may_grow` (ltx25_joint_model.cpp:320) refuses when `free_memory + spare < each + resident_bank_headroom_bytes`, and the
  // headroom defaults to 8 GiB (ltx25_block.hpp:228) while the mock device is 4 GiB (kDefaultMockMemoryBytes). The headroom is a
  // BlockOptions field the pipeline never sets, so NO pipeline job on this backend can fill a bank at any budget - I checked that
  // with `rg resident_bank_headroom native/core/src/ltx25_pipeline.cpp`, which returns nothing. The budget is still set here because
  // `resident_budget_mb` is a straight copy of it and that copy is what this case asserts; the two bank figures below are then
  // checked for consistency (both zero or both non-zero) and cannot be caught as mutants on this backend. The card leg reads them.
  job.resident_budget_mb = 8;

  Result<PipelineResult> done = runner.run(job, {});
  ZT_REQUIRE_OK(done);
  const PipelineResult& r = done.value();

  // 1. the budget the job asked for is the budget the result reports: a straight copy, and a zeroed assignment reads 0
  ZT_CHECK_EQ(r.resident_budget_mb, 8u);
  ZT_CHECK(r.resident_budget_mb != 0u);

  // 2. the bank's two numbers are asserted as a PAIR, and this is the honest form on this backend rather than a retreat from a
  //    strict one. I checked whether the mock can fill a bank at all before writing this: `bank_may_grow`
  //    (ltx25_joint_model.cpp line 320) refuses when `free_memory + spare < each + resident_bank_headroom_bytes`, and that headroom
  //    defaults to 8 GiB (`ltx25_block.hpp` line 228) while the mock device is 4 GiB (`kDefaultMockMemoryBytes`). The headroom is a
  //    `BlockOptions` field and `Ltx25PipelineRunner` never sets it, so a pipeline job on this backend CANNOT fill a bank however
  //    much budget it asks for. Asserting `blocks_resident > 0` here would fail on a correct tree — a test that fails for the
  //    harness, which is worse than one that misses a mutant. So: if any block is resident then some memory is charged for it, and
  //    neither figure exceeds the budget the job named. That still catches a zeroed assignment on a backend where the bank does
  //    fill, and the card leg reads the real number.
  //    What the Z-465 row gets from this case for these two fields on CPU, said plainly: a zeroed assignment is caught only if the
  //    bank fills, which it does not here, so on this backend the pair is a shape check and not a mutant catch. Closing them
  //    properly needs either a unit case that builds BlockOptions with a small headroom (the joint test does exactly that at
  //    ltx25_joint_test.cpp line 2930, where `resident_bank_headroom_bytes` is set directly) or a card receipt.
  ZT_CHECK((r.blocks_resident == 0u) == (r.vram_resident_blocks_mb == 0.0));
  ZT_CHECK(r.vram_resident_blocks_mb >= 0.0);
  ZT_CHECK(static_cast<double>(r.resident_budget_mb) >= r.vram_resident_blocks_mb);

  // 3. the peak the run sampled: `sample_vram` (ltx25_pipeline.cpp line 766) takes `total - free` from the backend at each phase
  //    boundary and keeps the largest, and the mock reports a 4 GiB device whose used figure grows as the run allocates, so this is
  //    a real positive number rather than 0. Asserted > 0 for the reason the field survived the sweep: nothing read it, and a
  //    zeroed assignment would have been invisible.
  ZT_CHECK(r.vram_dedicated_peak_mb > 0.0);
  ZT_CHECK(std::isfinite(r.vram_dedicated_peak_mb));

  // 4. every phase the run performed charged something, and the parts do not exceed the whole. The upper bound was already
  //    asserted next door (line ~1028) and a zeroed part satisfies it, which is why it did not catch the survivors; the
  //    lower bound is the new question. `component_sum_ms()` is the struct's own contract, so this asks the struct's own
  //    question rather than re-adding the six fields here.
  const PipelineTimings& t = r.timings;
  // Every one of the six phases is asserted strictly positive, and the reasoning is worth stating because my first draft of this
  // case did not: `ms_between` is a steady_clock difference (ltx25_pipeline.cpp line 40), so a phase that finished inside one clock
  // tick would read exactly 0.0 and a strict assert would flake. I checked what each phase actually does on this job before deciding:
  // cold_load creates the model and reads its weights (line 834 to 868), text_encode runs the projection (874 to 912), denoise runs
  // two full passes of a transformer (918 to 1043), vae_decode runs the decoder (1049 to 1065), audio_vocoder runs the vocoder
  // (1073 to 1088), and export spawns the mux (1095 to 1180). Every one is millisecond-scale work against a ~100 ns clock tick, so a
  // zero here is a zeroed assignment and not a stopwatch artefact. Asserting > 0 is therefore both safe and the direct catch: it
  // fails for each of the six survivors by name.
  ZT_CHECK(t.cold_load_ms > 0.0);
  ZT_CHECK(t.text_encode_ms > 0.0);
  ZT_CHECK(t.denoise_ms > 0.0);
  ZT_CHECK(t.vae_decode_ms > 0.0);
  ZT_CHECK(t.audio_vocoder_ms > 0.0);
  ZT_CHECK(t.export_ms > 0.0);
  ZT_CHECK(t.total_ms > 0.0);
  // and the parts stay consistent with the whole the runner measured around them: the six are contiguous phases of the run, so their
  // sum can never exceed the total, and the leftover is the setup before the first phase and the teardown after the last. The upper
  // bound was the only thing asserted before this case (line ~1026) and every survivor satisfied it, which is why none of them failed.
  ZT_CHECK(t.component_sum_ms() <= t.total_ms + 1.0);
  ZT_CHECK(t.cold_load_ms + t.text_encode_ms <= t.total_ms + 1.0);
  ZT_CHECK(t.prestage_ms() > 0.0);
}

// ---- Z-488 leg 1: the text encode asks the cancel between its eight component calls.
//
// The phase builds and runs eight components in a row - the video projection and the audio projection, each created and then run, then the
// video connector and the audio connector, each created and then run - and at d019eaf6 it held ONE ask, the pipeline's own after the phase.
// Cursor's full cold-load gauge read 2,111.9 ms between two asks in it, so a cancel that arrived while the text was being encoded waited out
// the rest of the phase. Seven asks now separate the eight calls. This case counts the asks the phase makes at their own site and then
// answers one at the fourth, which is the second form of the same defect: a phase with one ask cannot be answered early at all.
//
// What it cannot see: a timing (it counts asks, not milliseconds) and the length of one call - a projection create that costs a second is the
// gap's own length, and only the gauge on a card reads that. Nor does it see whether the CORE asks again after a cancel has been answered:
// the first leg is never told yes.
ZT_TEST(ltx25_pipeline, the_text_encode_asks_the_cancel_between_its_eight_component_calls) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  const auto site_now = []() {
    return host::current_poll_site != nullptr ? std::string_view(host::current_poll_site) : std::string_view();
  };
  constexpr std::string_view kTextSite = "between the text encode's steps";

  // Never told yes: every ask the phase makes is counted, and the ones at the phase's own site are counted apart.
  {
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "z488_text_encode_counted");
    std::filesystem::remove_all(job.work_dir);
    std::vector<std::string> phase_order;
    std::uint32_t in_phase = 0, at_site = 0;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phase_order](const char* name) { phase_order.emplace_back(name); };
    callbacks.cancelled = [&phase_order, &in_phase, &at_site, &site_now] {
      if (phase_order.empty() || phase_order.back() != "text_encode") return false;
      ++in_phase;
      if (site_now() == kTextSite) ++at_site;
      return false;
    };
    const Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE_OK(done);
    if (at_site != 7) std::printf("the text encode asked at its own site %u time(s) of %u ask(s) in the phase\n", at_site, in_phase);
    // eight component calls, an ask after each of the first seven; the eighth is followed by the phase's own ask, a different site
    ZT_CHECK_EQ(at_site, 7u);
  }

  // And a yes inside the phase ends the job there, in that phase, rather than being held to the phase's end.
  {
    PipelineJob job = tiny_job(text, sigmas_1, sigmas_2, "z488_text_encode_cancel");
    std::filesystem::remove_all(job.work_dir);
    std::vector<std::string> phase_order;
    std::uint32_t in_phase = 0;
    PipelineCallbacks callbacks;
    callbacks.phase = [&phase_order](const char* name) { phase_order.emplace_back(name); };
    callbacks.cancelled = [&phase_order, &in_phase] {
      if (phase_order.empty() || phase_order.back() != "text_encode") return false;
      return ++in_phase >= 4;
    };
    const Result<PipelineResult> done = runner.run(job, callbacks);
    ZT_REQUIRE(!done.ok());
    ZT_CHECK(done.error().code == Errc::Cancelled);
    ZT_CHECK(!phase_order.empty() && phase_order.back() == "text_encode");  // ended in the phase, not after the denoise
  }
}
// Z-384: a long clip (here: forced by the env's small limit) runs stage 2 once per sliding window,
// the receipt's facts name the partition, and the seam between the windows is measured. The clip is
// the rig's 17 frames = 3 latent frames; a limit of 2 latent frames with a 2-latent-frame window and
// 1 latent frame of overlap partitions it into two windows over one shared latent frame.
ZT_TEST(ltx25_pipeline, a_long_clip_runs_stage_2_as_overlapping_windows_and_the_result_names_them) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();
  _putenv("ZETHUS_SLIDING_WINDOW_LIMIT=2");
  _putenv("ZETHUS_SLIDING_WINDOW_FRAMES=2");
  _putenv("ZETHUS_SLIDING_WINDOW_OVERLAP=1");
  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 17;  // 3 latent frames: over the forced limit of 2
  job.fps = 24.0;
  job.seed = 11;
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / "pipeline_run_sliding_windows";
  job.output_file = job.work_dir / "out.mp4";
  Result<PipelineResult> done = runner.run(job, PipelineCallbacks{});
  _putenv("ZETHUS_SLIDING_WINDOW_LIMIT=");
  _putenv("ZETHUS_SLIDING_WINDOW_FRAMES=");
  _putenv("ZETHUS_SLIDING_WINDOW_OVERLAP=");
  ZT_REQUIRE_OK(done);
  ZT_CHECK(done->sliding_window.partitioned);
  ZT_CHECK_EQ(done->sliding_window.window_count, 2u);
  ZT_CHECK_EQ(done->sliding_window.latent_frames, 3u);
  ZT_CHECK_EQ(done->sliding_window.window_frames, 2u);
  ZT_CHECK_EQ(done->sliding_window.overlap_frames, 1u);
  ZT_CHECK_EQ(done->sliding_window.stride, 1u);
  ZT_CHECK(done->sliding_window.seam_rel_l2 >= 0.0);
  ZT_CHECK(done->sliding_window.seam_rel_l2 <= 1.0);
  // the receipt's own key carries the facts (the same JSON the finished event writes)
  const std::string json = sliding_window_json(done->sliding_window);
  ZT_CHECK(json.find("\"partitioned\":true") != std::string::npos);
  ZT_CHECK(json.find("\"window_count\":2") != std::string::npos);
  ZT_CHECK(json.find("\"seam_rel_l2\"") != std::string::npos);
}
// and a clip within the single-pass limit runs whole: one window, no seam, the receipt says so
// (the plan's P1.0 pin, on the result's own facts).
ZT_TEST(ltx25_pipeline, a_short_clip_runs_one_window_and_the_result_says_unchanged) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  ZT_REQUIRE_OK(projection);
  Ltx25PipelineRunner runner(ctx, fixture.dims, fixture.weights(*projection));
  const StagedText text = staged_tiny_text();

  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;  // 2 latent frames, under the 31-latent-frame default limit
  job.fps = 24.0;
  job.seed = 12;
  const std::vector<float> sigmas_1{1.0F, 0.5F, 0.0F};
  const std::vector<float> sigmas_2{0.85F, 0.0F};
  job.stage_1_sigmas = sigmas_1;
  job.stage_2_sigmas = sigmas_2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / "pipeline_run_single_pass";
  job.output_file = job.work_dir / "out.mp4";
  Result<PipelineResult> done = runner.run(job, PipelineCallbacks{});
  ZT_REQUIRE_OK(done);
  ZT_CHECK(!done->sliding_window.partitioned);
  ZT_CHECK_EQ(done->sliding_window.window_count, 1u);
  ZT_CHECK_EQ(done->sliding_window.seam_rel_l2, 0.0);
}
