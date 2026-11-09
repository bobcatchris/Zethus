// The cancel matrix, the export (Z-373 gap a, letter 43): where the export asks the job's cancel, how many times it asks, and what a yes at the first, the middle and
// the last ask of each of its places does. The five places are the four of the export phase of an LTX 2.5 job - the video conversion (one ask per frame), the audio
// conversion (one per 16,384 samples), the video stream's write and the audio stream's write (one per 32 MiB chunk) - and the mux's wait (one per 50 ms slice).
// On the mock backend, no checkpoint, no GPU, and NO ffmpeg: the counting run gives the mux a program that cannot be started, so the run ends Io at the mux with both
// raw streams where they were written, and the asks of the four places are counted exactly; the mux's wait is driven by a small script that waits two seconds
// (the program of the wedged-mux test of ltx25_pipeline_test.cpp, shortened).
//
// A STRUCTURE NET, as cancel_matrix_test.cpp is: no time is asserted. The expected ask counts are not read from the core; each is worked out from what the result of the same job
// run to its end says (frames_out frames of width_out x height_out, audio_samples samples a channel in 2 channels of 16 bits), checked against the size of the stream the
// counting run left on disk, with the spacing the core's own comment states (kExportPollSamples = 1 << 14 samples, kExportWriteChunkBytes = 32 MiB, ltx25_pipeline.cpp lines
// 100 to 101; both are in an unnamed namespace there, so they are copied here and a change to either goes red on this file on purpose, EXCEPT that the small job's audio is 792
// samples and so cannot see a poll spacing above 792: the mutant 1 << 9 is caught, 1 << 12 would not be). The tiny decoder writes a quarter of the job's width and height and
// about half its frames, so a 32 MiB video stream needs a job of 89 frames of 2048 x 2048: that test (two write asks, a yes at the second) is gated behind
// ZETHUS_CANCEL_MATRIX_BIG_EXPORT=1 and was not run when this file was written.
//// THE FIXTURES BELOW ARE COPIES, from cancel_matrix_test.cpp (itself a copy of ltx25_pipeline_test.cpp 44 to 473 and 872 to 935 at dee6bd27). Neither file keeps them in a
// header. The generator is the author's scratch (Temp/ds/make_export_test.py); this file is the source from here on.

#include <array>
#include <bit>
#include <chrono>
#include <climits>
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
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../models/h3_synthetic.hpp"
#include "../models/ltx25_vae_test_util.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {
// The asks of a job, in order, each with the phase the job had announced when it was made, and what a yes did.
struct Ask {
  std::string site;
  std::string phase;
  int stage{1};  // 1 until the pipeline has asked 'after the first stage' (an LTX job's second denoise stage is 2 from the ask after that one); H3 has no second stage
};

struct Plan {
  std::string site;        // empty: the job is never cancelled
  std::string phase;       // when not empty, only the asks made while this phase is the announced one are counted (one place can ask in two phases)
  int stage{0};            // when not 0, only the asks of that denoise stage are counted (see Ask::stage)
  std::uint32_t nth{0};    // the cancel is the nth ask made at `site` (in `phase`, in `stage`) (1 based)
};

struct Seen {
  std::vector<Ask> asks;
  std::vector<std::string> phases;
  std::uint32_t asked_after_yes{0};
  bool said_yes{false};
  std::string yes_phase;
};

// One predicate for a job: records every ask by the place that made it (host::current_poll_site) and says yes at the planned one. After a yes it only counts
// (and keeps saying yes), so `asked_after_yes` is what the job asked after it was told to stop.
struct Watcher {
  Plan plan;
  Seen seen;
  std::string phase{"start"};
  std::uint32_t at_site{0};
  int stage{1};

  bool ask() {
    if (seen.said_yes) {
      ++seen.asked_after_yes;
      return true;
    }
    const char* here = zethus::host::current_poll_site;
    std::string site = here != nullptr ? here : "";
    seen.asks.push_back({site, phase, stage});
    const bool planned = !plan.site.empty() && site == plan.site && (plan.phase.empty() || plan.phase == phase) && (plan.stage == 0 || plan.stage == stage) &&
                         ++at_site == plan.nth;
    if (site == "after the first stage") stage = 2;  // that ask closes stage 1; the ones after it are stage 2's
    if (planned) {
      seen.said_yes = true;
      seen.yes_phase = phase;
      return true;
    }
    return false;
  }
  void on_phase(const char* name) {
    phase = name;
    seen.phases.emplace_back(name);
  }
};

std::uint32_t count_at(const std::vector<Ask>& asks, const std::string& site) {
  return static_cast<std::uint32_t>(std::count_if(asks.begin(), asks.end(), [&](const Ask& a) { return a.site == site; }));
}

std::vector<std::string> sites_in_phase(const std::vector<Ask>& asks, const std::string& phase) {
  std::vector<std::string> out;
  for (const Ask& a : asks) {
    if (a.phase == phase) out.push_back(a.site);
  }
  return out;
}

// the first, the middle and the last ask of a place, once each
std::vector<std::pair<const char*, std::uint32_t>> which_asks(std::uint32_t n) {
  std::vector<std::pair<const char*, std::uint32_t>> out{{"first", 1}};
  if (n >= 3) out.push_back({"middle", (n + 1) / 2});
  if (n >= 2) out.push_back({"last", n});
  return out;
}

#define MATRIX_EXPECT(cond, what)                                   \
  do {                                                              \
    if (!(cond)) zt::record_failure(__FILE__, __LINE__, (what));    \
  } while (false)
}  // namespace

namespace ltx_matrix {
using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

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


// ---- copied: RunFixture and staged_tiny_text (ltx25_pipeline_test.cpp 872 to 935)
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

// ================================================================================================================= the export

const std::vector<float> kSigmas1{1.0F, 0.5F, 0.0F};  // two steps in stage 1
const std::vector<float> kSigmas2{0.85F, 0.0F};       // one step in stage 2

// the core's spacing, copied (see the header)
constexpr std::size_t kExportPollSamples = 1u << 14u;
constexpr std::size_t kExportWriteChunkBytes = 32u << 20u;

constexpr const char* kVideoConvert = "while the export converts the video frames";
constexpr const char* kAudioConvert = "while the export converts the audio samples";
constexpr const char* kVideoWrite = "while the export writes the video stream";
constexpr const char* kAudioWrite = "while the export writes the audio stream";
constexpr const char* kMuxWait = "while the mux waits for ffmpeg";

std::size_t ceil_div(std::size_t a, std::size_t b) { return (a + b - 1) / b; }

std::uintmax_t file_bytes(const std::filesystem::path& path) {
  std::error_code ec;
  const std::uintmax_t n = std::filesystem::file_size(path, ec);
  return ec ? 0 : n;
}

// A mux program that starts writing its output file (the last argument the run gives it, as ffmpeg does), waits two seconds and ends well. The wedged-mux script of
// ltx25_pipeline_test.cpp waits twenty; this one is for a counting run that must END.
std::filesystem::path write_slow_mux() {
#ifdef _WIN32
  const std::filesystem::path script = zt::scratch_dir() / "cancel_matrix_slow_mux.cmd";
  {
    std::ofstream out(script, std::ios::binary | std::ios::trunc);
    out << "@echo off\r\nset \"last=\"\r\nfor %%a in (%*) do set \"last=%%~a\"\r\necho partial> \"%last%\"\r\nping -n 3 127.0.0.1 > nul\r\n";
  }
#else
  const std::filesystem::path script = zt::scratch_dir() / "cancel_matrix_slow_mux.sh";
  {
    std::ofstream out(script, std::ios::binary | std::ios::trunc);
    out << "#!/bin/sh\nfor a in \"$@\"; do last=\"$a\"; done\necho partial > \"$last\"\nsleep 2\n";
  }
  std::filesystem::permissions(script, std::filesystem::perms::owner_all);
#endif
  return script;
}

struct ExportRig {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  std::optional<Ltx25PipelineRunner> runner;
  StagedText text = staged_tiny_text();
  ExportRig() {
    ZT_REQUIRE_OK(projection);
    runner.emplace(ctx, fixture.dims, fixture.weights(*projection));
  }
};

struct ExportSize {
  std::uint32_t width{64};
  std::uint32_t height{64};
  std::uint32_t frames{9};
};

struct ExportRun {
  Seen seen;
  PipelineJob job;
  bool ok{false};
  bool cancelled{false};
  std::string error;
  std::uint64_t video_bytes{0};  // frames.rgb24 as the run left it
  std::uint64_t audio_bytes{0};  // audio.s16le as the run left it
  bool streams_left{false};
  std::uint32_t frames_out{0}, width_out{0}, height_out{0}, audio_samples{0};  // what the result says, when the run ended well
};

ExportRun run_export(ExportRig& rig, const std::string& tag, const ExportSize& size, const Plan& plan, const std::string& ffmpeg) {
  ExportRun r;
  Watcher w;
  w.plan = plan;
  PipelineCallbacks callbacks;
  callbacks.phase = [&w](const char* name) { w.on_phase(name); };
  callbacks.cancelled = [&w] { return w.ask(); };
  PipelineJob job;
  job.width = size.width;
  job.height = size.height;
  job.frames = size.frames;
  job.fps = 24.0;
  job.seed = 424242;
  job.stage_1_sigmas = kSigmas1;
  job.stage_2_sigmas = kSigmas2;
  job.text = &rig.text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / ("cancel_matrix_export_" + tag);
  job.output_file = job.work_dir / "out.mp4";
  job.ffmpeg = ffmpeg;
  std::filesystem::remove_all(job.work_dir);
  Result<PipelineResult> done = rig.runner->run(job, callbacks);
  r.ok = done.ok();
  r.cancelled = !done.ok() && done.error().code == Errc::Cancelled;
  if (!done.ok()) r.error = done.error().message;
  if (done.ok()) {
    r.frames_out = done.value().frames_out;
    r.width_out = done.value().width_out;
    r.height_out = done.value().height_out;
    r.audio_samples = done.value().audio_samples;
  }
  r.video_bytes = file_bytes(job.work_dir / "frames.rgb24");
  r.audio_bytes = file_bytes(job.work_dir / "audio.s16le");
  r.streams_left = std::filesystem::exists(job.work_dir / "frames.rgb24") || std::filesystem::exists(job.work_dir / "audio.s16le");
  r.job = job;
  r.seen = std::move(w.seen);
  return r;
}

// The export phase's asks a job with no cancel makes, in order, as the core's code is laid out: a poll per frame of the video, one per 16,384 samples of the audio, one per
// 32 MiB chunk of the video stream and of the audio stream. Worked out from the two streams' sizes.
struct Expected {
  std::size_t video_convert{0}, audio_convert{0}, video_write{0}, audio_write{0};
  std::vector<std::string> sequence;
};

Expected expected_asks(std::uint32_t frames_out, std::uint64_t video_bytes, std::uint64_t audio_bytes) {
  Expected e;
  e.video_convert = frames_out;
  e.audio_convert = ceil_div(static_cast<std::size_t>(audio_bytes / sizeof(std::int16_t)), kExportPollSamples);
  e.video_write = ceil_div(static_cast<std::size_t>(video_bytes), kExportWriteChunkBytes);
  e.audio_write = ceil_div(static_cast<std::size_t>(audio_bytes), kExportWriteChunkBytes);
  e.sequence.insert(e.sequence.end(), e.video_convert, kVideoConvert);
  e.sequence.insert(e.sequence.end(), e.audio_convert, kAudioConvert);
  e.sequence.insert(e.sequence.end(), e.video_write, kVideoWrite);
  e.sequence.insert(e.sequence.end(), e.audio_write, kAudioWrite);
  return e;
}

// The rows of the four places of the export phase on one job size, from a counting run that never cancels and ends at the mux (the program cannot be started).
void check_export_rows(const char* label, const ExportSize& size, const char* const* only_sites, std::size_t only_count) {
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);  // the rows assert the streams are gone, which is the default
  ExportRig rig;
  const std::string missing = (zt::scratch_dir() / "cancel_matrix_no_such_mux_program").string();
  const ExportRun counting = run_export(rig, std::string(label) + "_counting", size, Plan{}, missing);
  ZT_REQUIRE(!counting.ok);
  MATRIX_EXPECT(!counting.cancelled && counting.error.find("the mux program") != std::string::npos,
                std::string(label) + ": the counting run did not end at the mux that cannot be started: '" + counting.error + "'");
  // The same job run to its end (the two-second script stands for ffmpeg) tells what the result says the streams hold: frames_out frames of width_out x height_out, 3 bytes
  // a pixel, and audio_samples samples a channel in 2 channels of 16 bits. The streams' sizes on disk must be those, and the ask counts are worked out from them. (The tiny
  // decoder's output is NOT the job's size: a 64 x 64 job of 9 frames writes 5 frames of 16 x 16.)
  const ExportRun ended = run_export(rig, std::string(label) + "_ended", size, Plan{}, write_slow_mux().string());
  ZT_REQUIRE(ended.ok);
  const std::uint64_t result_video = static_cast<std::uint64_t>(ended.frames_out) * ended.width_out * ended.height_out * 3;
  const std::uint64_t result_audio = static_cast<std::uint64_t>(ended.audio_samples) * 2 * sizeof(std::int16_t);
  MATRIX_EXPECT(counting.video_bytes == result_video, std::string(label) + ": frames.rgb24 is " + std::to_string(counting.video_bytes) + " bytes, the result says " + std::to_string(result_video) + " (" +
                                                          std::to_string(ended.frames_out) + " frames of " + std::to_string(ended.width_out) + "x" + std::to_string(ended.height_out) + ")");
  MATRIX_EXPECT(counting.audio_bytes == result_audio, std::string(label) + ": audio.s16le is " + std::to_string(counting.audio_bytes) + " bytes, the result says " + std::to_string(result_audio));
  ZT_REQUIRE(counting.audio_bytes > 0 && ended.frames_out > 0);

  const Expected expected = expected_asks(ended.frames_out, counting.video_bytes, counting.audio_bytes);
  const std::vector<std::string> in_export = sites_in_phase(counting.seen.asks, "export");
  std::printf("  %s: export asks: video convert %zu, audio convert %zu (%llu bytes), video write %zu (%llu bytes), audio write %zu\n", label, expected.video_convert,
              expected.audio_convert, static_cast<unsigned long long>(counting.audio_bytes), expected.video_write,
              static_cast<unsigned long long>(counting.video_bytes), expected.audio_write);
  MATRIX_EXPECT(in_export == expected.sequence, std::string(label) + ": the export phase asked " + std::to_string(in_export.size()) + " times in a sequence that is not the one worked out from the streams' sizes (" +
                                                    std::to_string(expected.sequence.size()) + " asks: " + std::to_string(expected.video_convert) + " + " + std::to_string(expected.audio_convert) + " + " +
                                                    std::to_string(expected.video_write) + " + " + std::to_string(expected.audio_write) + ")");
  MATRIX_EXPECT(count_at(counting.seen.asks, kMuxWait) == 0, std::string(label) + ": the mux that cannot be started was waited for");

  const char* const all_sites[] = {kVideoConvert, kAudioConvert, kVideoWrite, kAudioWrite};
  for (std::size_t site_index = 0; site_index < std::size(all_sites); ++site_index) {
    const char* const site = all_sites[site_index];
    bool wanted = only_count == 0;
    for (std::size_t i = 0; i < only_count; ++i) wanted = wanted || std::string_view(only_sites[i]) == site;
    if (!wanted) continue;
    const std::uint32_t n = count_at(counting.seen.asks, site);
    for (const auto& [which, k] : which_asks(n)) {
      const std::string where = std::string(label) + " / '" + site + "' / " + which + " ask (" + std::to_string(k) + " of " + std::to_string(n) + ")";
      Plan plan;
      plan.site = site;
      plan.nth = k;
      const ExportRun r = run_export(rig, std::string(label) + "_" + which + "_" + std::to_string(site_index), size, plan, missing);
      MATRIX_EXPECT(r.cancelled, where + ": the job did not end Cancelled: '" + r.error + "'");
      MATRIX_EXPECT(r.seen.said_yes, where + ": the planned ask was never made");
      MATRIX_EXPECT(r.seen.asked_after_yes == 0, where + ": the job asked " + std::to_string(r.seen.asked_after_yes) + " time(s) after the yes");
      MATRIX_EXPECT(r.seen.yes_phase == "export", where + ": the yes was in phase '" + r.seen.yes_phase + "'");
      MATRIX_EXPECT(count_at(r.seen.asks, site) == k, where + ": the place was asked " + std::to_string(count_at(r.seen.asks, site)) + " times, not " + std::to_string(k));
      // the asks up to the yes are the counting run's, in order: a yes at one place does not change what the earlier places asked
      const std::vector<std::string> made = sites_in_phase(r.seen.asks, "export");
      std::size_t end_at = 0;
      for (std::uint32_t seen_k = 0; end_at < expected.sequence.size(); ++end_at) {
        if (expected.sequence[end_at] == site && ++seen_k == k) break;
      }
      const std::vector<std::string> prefix(expected.sequence.begin(), expected.sequence.begin() + static_cast<std::ptrdiff_t>(end_at + 1));
      MATRIX_EXPECT(made == prefix, where + ": the asks up to the yes are not the counting run's (" + std::to_string(made.size()) + " made, " + std::to_string(prefix.size()) + " expected)");
      MATRIX_EXPECT(!r.streams_left, where + ": a raw stream is left on disk");
      MATRIX_EXPECT(!std::filesystem::exists(r.job.output_file), where + ": an output file exists");
      MATRIX_EXPECT(std::filesystem::exists(r.job.work_dir / "latent_stage1.safetensors") && std::filesystem::exists(r.job.work_dir / "latent_stage2.safetensors"),
                    where + ": a denoise stage's latent is missing (a cancelled export loses the media, not the work before it)");
    }
  }
}

// The nine-frame job: the video stream is 110 KB, the audio stream a few hundred KB; each write is one chunk, so the write places' first ask is their last.
ZT_TEST(cancel_matrix_export, the_four_places_of_the_export_phase_are_asked_as_often_as_the_streams_sizes_say_and_a_yes_at_each_ends_the_job_with_no_stream_left) {
  check_export_rows("9 frames of 64x64", ExportSize{64, 64, 9}, nullptr, 0);
}

// A video stream above 32 MiB. The tiny decoder writes a quarter of the job's width and height and about half its frames, so the job must be large for the stream to pass
// 32 MiB: 89 frames of 2048 x 2048 (45 frames of 512 x 512, 35.4 MB), which is minutes on the mock's host path and is therefore NOT run by default: set
// ZETHUS_CANCEL_MATRIX_BIG_EXPORT=1 to run it. With it the video stream is written in two chunks, and a yes at the second of its two asks arrives after the first chunk is on
// disk and removes the partial stream. The other three places repeat the small job's rows and are not run again.
ZT_TEST(cancel_matrix_export, a_video_stream_above_one_chunk_is_written_in_chunks_each_asking_and_a_yes_at_the_second_removes_the_partial_stream) {
  if (std::getenv("ZETHUS_CANCEL_MATRIX_BIG_EXPORT") == nullptr) ZT_SKIP("a job large enough for two 32 MiB chunks takes minutes on the mock; set ZETHUS_CANCEL_MATRIX_BIG_EXPORT=1");
  const char* const writes[] = {kVideoWrite};
  check_export_rows("89 frames of 2048x2048", ExportSize{2048, 2048, 89}, writes, 1);
}
// The mux's wait asks once per slice (50 ms) while the program runs. A script that waits two seconds stands for ffmpeg; its ask count is a wall-clock number, so the
// rows are the first ask and the fifth (both well inside the two seconds) and not a last: the structure under test is that the wait asks at its place, that a yes ends
// the job Cancelled with no further ask, and that the half-made output and both raw streams go.
ZT_TEST(cancel_matrix_export, the_mux_wait_asks_every_slice_and_a_yes_at_its_first_or_fifth_ask_ends_the_job_and_takes_the_output_and_both_streams) {
  ZT_REQUIRE(std::getenv("ZETHUS_KEEP_JOB_FRAMES") == nullptr);
  ExportRig rig;
  const std::string slow = write_slow_mux().string();
  const ExportSize size{64, 64, 9};
  const ExportRun counting = run_export(rig, "mux_counting", size, Plan{}, slow);
  ZT_REQUIRE(counting.ok);
  const std::uint32_t n = count_at(counting.seen.asks, kMuxWait);
  std::printf("  mux wait asks in a two-second program: %u\n", n);
  MATRIX_EXPECT(n >= 10, "the mux wait asked " + std::to_string(n) + " times in a program that waits two seconds, which is fewer than ten 50 ms slices");
  // the mux's asks are all after the export's own, and consecutive
  const std::vector<std::string> in_export = sites_in_phase(counting.seen.asks, "export");
  MATRIX_EXPECT(in_export.size() > n && std::all_of(in_export.end() - static_cast<std::ptrdiff_t>(n), in_export.end(), [](const std::string& s) { return s == kMuxWait; }),
                "the mux wait's asks are not the last asks of the export phase");
  for (const std::uint32_t k : {1u, 5u}) {
    const std::string where = std::string("mux wait / ask ") + std::to_string(k) + " of " + std::to_string(n);
    Plan plan;
    plan.site = kMuxWait;
    plan.nth = k;
    const ExportRun r = run_export(rig, "mux_" + std::to_string(k), size, plan, slow);
    MATRIX_EXPECT(r.cancelled, where + ": the job did not end Cancelled: '" + r.error + "'");
    MATRIX_EXPECT(r.seen.said_yes && r.seen.yes_phase == "export", where + ": the planned ask was not made in the export phase");
    MATRIX_EXPECT(r.seen.asked_after_yes == 0, where + ": the job asked " + std::to_string(r.seen.asked_after_yes) + " time(s) after the yes");
    MATRIX_EXPECT(count_at(r.seen.asks, kMuxWait) == k, where + ": the wait was asked " + std::to_string(count_at(r.seen.asks, kMuxWait)) + " times, not " + std::to_string(k));
    MATRIX_EXPECT(!r.streams_left, where + ": a raw stream is left on disk");
    MATRIX_EXPECT(!std::filesystem::exists(r.job.output_file), where + ": the half-made output file is still there");
  }
}

}  // namespace ltx_matrix
