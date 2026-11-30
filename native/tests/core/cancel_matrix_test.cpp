// The cancel matrix (Z-373): for every stage of a native LTX 2.5 job and of a native H3 job, where the core asks whether the job was cancelled, and what a yes
// at the first, the middle and the last ask of each place does. On the mock backend, no checkpoint, no GPU, no ffmpeg (every LTX row ends before the export).
//
// WHAT THIS IS, AND IS NOT (the re-scope of msg-206 and ruling 156). It is a STRUCTURE NET: which place asks, how many asks a stage makes, that a yes is the end
// (no ask after it, no later phase announced, nothing of a later stage on disk), and, for the stages that have no ask inside them today, that they still have
// none, so that the day one is added the row says so and is edited on purpose. It is NOT a measure of how fast the core goes idle: the mock runs every
// operation on the host with no device queue, so no time here is the card's, and nothing in this file asserts a number of milliseconds. The 250 ms and the 5 s
// of the law are held by the card legs (D2 c2/c3/c4, B2c, the poll gauge receipts).
//
// One test per stage; a row is (a place, which ask of it): the ask counts come from a counting run of the same job, the yes is said at the k-th ask of the
// place, and every row asserts the same things (see check_rows). The existing tests already cancel at some of these places by a fixed ordinal (the 3rd ask of
// a component, polls/4); this file adds the table, the first/middle/last ask of every place, the asserted ask counts, and the declared rows.
//
// THE FIXTURES BELOW ARE COPIES. The LTX half's weights, tiny dimensions and RunFixture are copied verbatim from ltx25_pipeline_test.cpp (lines 44 to 473 and
// 872 to 935 of its text at dee6bd27), the H3 half's helpers from h3_pipeline_test.cpp; neither file keeps them in a header and neither is edited. A script of the
// author's scratch (Temp/ds/make_cancel_matrix.py) composed this file from them; the file is the source from here on.

#include <algorithm>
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
// ------------------------------------------------------------------------------------------------------------------ what a row looks at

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

std::uint32_t count_in(const std::vector<Ask>& asks, const std::string& site, const std::string& phase) {
  return static_cast<std::uint32_t>(std::count_if(asks.begin(), asks.end(), [&](const Ask& a) { return a.site == site && a.phase == phase; }));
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

std::string sites_text(const std::vector<std::string>& sites) {
  std::string out = "[";
  for (std::size_t i = 0; i < sites.size(); ++i) out += (i != 0 ? ", '" : "'") + sites[i] + "'";
  return out + "]";
}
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

// ================================================================================================================= the LTX 2.5 job

const std::vector<float> kSigmas1{1.0F, 0.5F, 0.0F};  // two steps in stage 1
const std::vector<float> kSigmas2{0.85F, 0.0F};       // one step in stage 2

PipelineJob matrix_job(const StagedText& text, const std::string& tag) {
  PipelineJob job;
  job.width = 64;
  job.height = 64;
  job.frames = 9;
  job.fps = 24.0;
  job.seed = 424242;
  job.stage_1_sigmas = kSigmas1;
  job.stage_2_sigmas = kSigmas2;
  job.text = &text;
  job.activation = DType::F32;
  job.work_dir = zt::scratch_dir() / ("cancel_matrix_ltx_" + tag);
  job.output_file = job.work_dir / "out.mp4";
  return job;
}

// The rig of one stage's test: the fixture, a runner over it and the staged text, kept together.
struct LtxRig {
  RunFixture fixture;
  host::Context ctx = mock_context();
  Result<SafetensorsFile> projection = SafetensorsFile::open(fixture.projection_file);
  std::optional<Ltx25PipelineRunner> runner;
  StagedText text = staged_tiny_text();
  LtxRig() {
    ZT_REQUIRE_OK(projection);
    runner.emplace(ctx, fixture.dims, fixture.weights(*projection));
  }

  Seen run(const std::string& tag, const Plan& plan, bool* ended_cancelled = nullptr, PipelineJob* job_out = nullptr) {
    Watcher w;
    w.plan = plan;
    PipelineCallbacks callbacks;
    callbacks.phase = [&w](const char* name) { w.on_phase(name); };
    callbacks.cancelled = [&w] { return w.ask(); };
    PipelineJob job = matrix_job(text, tag);
    std::filesystem::remove_all(job.work_dir);
    Result<PipelineResult> done = runner->run(job, callbacks);
    if (ended_cancelled != nullptr) *ended_cancelled = !done.ok() && done.error().code == Errc::Cancelled;
    if (!done.ok() && done.error().code != Errc::Cancelled) {
      zt::record_failure(__FILE__, __LINE__, tag + ": the job ended with an error that is not a cancel: " + zt::error_text(done));
    }
    if (job_out != nullptr) *job_out = job;
    return std::move(w.seen);
  }

  // A counting run: no cancel until the export begins (every LTX row ends before it, and the export's own asks have their own test), which also needs no ffmpeg.
  Seen counting() {
    Plan stop_at_export;
    stop_at_export.site = "while the export converts the video frames";
    stop_at_export.nth = 1;
    return run("counting", stop_at_export);
  }
};

// One row = one place, and the first, middle and last ask of it. `phase` is the phase the place belongs to, `next` the one after it (never announced), `stage2`
// says whether the second stage's latent must exist (true), must not (false), or is not asserted (nullopt).
struct LtxRow {
  const char* site;
  const char* phase;
  const char* next;
  std::optional<bool> stage2;
};

void check_ltx_rows(const char* stage, LtxRig& rig, const Seen& counting, const std::vector<LtxRow>& rows) {
  for (const LtxRow& row : rows) {
    const std::uint32_t n = count_at(counting.asks, row.site);
    if (n == 0) {
      zt::record_failure(__FILE__, __LINE__, std::string(stage) + ": the place '" + row.site + "' was never asked in the counting run");
      continue;
    }
    for (const auto& [which, k] : which_asks(n)) {
      const std::string where = std::string(stage) + " / '" + row.site + "' / " + which + " ask (" + std::to_string(k) + " of " + std::to_string(n) + ")";
      bool cancelled = false;
      PipelineJob job;
      Plan plan;
      plan.site = row.site;
      plan.nth = k;
      const Seen seen = rig.run(std::string(stage) + "_" + which, plan, &cancelled, &job);
      MATRIX_EXPECT(cancelled, where + ": the job did not end Cancelled");
      MATRIX_EXPECT(seen.said_yes, where + ": the planned ask was never made");
      MATRIX_EXPECT(seen.asked_after_yes == 0, where + ": the job asked " + std::to_string(seen.asked_after_yes) + " time(s) after the yes");
      MATRIX_EXPECT(seen.yes_phase == row.phase, where + ": the yes was in phase '" + seen.yes_phase + "', not '" + row.phase + "'");
      MATRIX_EXPECT(!seen.phases.empty() && seen.phases.back() == row.phase,
                    where + ": the last phase announced was '" + (seen.phases.empty() ? std::string("none") : seen.phases.back()) + "'");
      if (row.next != nullptr) {
        MATRIX_EXPECT(std::find(seen.phases.begin(), seen.phases.end(), std::string(row.next)) == seen.phases.end(),
                      where + ": the job went on to '" + row.next + "' after the yes");
      }
      MATRIX_EXPECT(count_at(seen.asks, row.site) == k, where + ": the place was asked " + std::to_string(count_at(seen.asks, row.site)) + " times, not " + std::to_string(k));
      MATRIX_EXPECT(!std::filesystem::exists(job.output_file), where + ": an output file exists");
      if (row.stage2.has_value()) {
        MATRIX_EXPECT(std::filesystem::exists(job.work_dir / "latent_stage2.safetensors") == *row.stage2,
                      where + ": the second stage's latent " + (*row.stage2 ? "is missing" : "exists"));
      }
    }
  }
}

ZT_TEST(cancel_matrix_ltx25, cold_load_asks_before_every_layer_and_after_the_load) {
  LtxRig rig;
  const Seen counting = rig.counting();
  std::printf("  cold_load asks: %s\n", sites_text(sites_in_phase(counting.asks, "cold_load")).c_str());
  check_ltx_rows("cold_load", rig, counting,
                 {{"while the joint model's weights load", "cold_load", "text_encode", false}, {"after the cold load", "cold_load", "text_encode", false}});
}

// DECLARED ROW: the LTX text encode now polls between projection/connector steps and after the text encode.
// If asks change inside the stage this test goes red on purpose: edit the list, and add the new place to the rows.
ZT_TEST(cancel_matrix_ltx25, the_text_encode_has_one_ask_and_it_is_after_the_stage_declared_uninterruptible_z488) {
  LtxRig rig;
  const Seen counting = rig.counting();
  const std::vector<std::string> inside = sites_in_phase(counting.asks, "text_encode");
  const std::vector<std::string> expected{
      "between the text encode's steps", "between the text encode's steps", "between the text encode's steps",
      "between the text encode's steps", "between the text encode's steps", "between the text encode's steps",
      "between the text encode's steps", "after the text encode",
  };
  MATRIX_EXPECT(inside == expected, "the asks made in the text_encode phase are " + sites_text(inside));
  check_ltx_rows("text_encode", rig, counting,
                 {{"between the text encode's steps", "text_encode", "denoise", false},
                  {"after the text encode", "text_encode", "denoise", false}});
}

ZT_TEST(cancel_matrix_ltx25, a_denoise_step_boundary_is_asked_and_a_yes_there_ends_before_the_decode) {
  LtxRig rig;
  const Seen counting = rig.counting();
  std::printf("  denoise asks: between the sampler's steps %u, after the first stage %u, after the denoise %u\n", count_at(counting.asks, "between the sampler's steps"),
              count_at(counting.asks, "after the first stage"), count_at(counting.asks, "after the denoise"));
  check_ltx_rows("denoise_boundaries", rig, counting,
                 {{"between the sampler's steps", "denoise", "vae_decode", std::nullopt},
                  {"after the first stage", "denoise", "vae_decode", false},
                  {"after the denoise", "denoise", "vae_decode", true}});
}

// Inside a step: the seven stops of a joint block, the top of a block, and, in the tiny model, the block's creation. The seven stops are made once per block per
// forward, so their counts are equal to each other.
ZT_TEST(cancel_matrix_ltx25, a_yes_inside_a_denoise_step_lands_at_a_block_stage_and_ends_before_the_decode) {
  LtxRig rig;
  const Seen counting = rig.counting();
  const std::vector<std::string> stops{"a block, before its first stage",       "a block, after both streams began",   "a block, after the video attention",
                                       "a block, after the audio attention",    "a block, after the cross attention",  "a block, after the video feed-forward",
                                       "a block, after the audio feed-forward"};
  std::vector<LtxRow> rows{{"the top of a block", "denoise", "vae_decode", std::nullopt}};
  const std::uint32_t first = count_at(counting.asks, stops.front());
  for (const std::string& stop : stops) {
    const std::uint32_t n = count_at(counting.asks, stop);
    MATRIX_EXPECT(n == first && n > 0, "the block stop '" + stop + "' was asked " + std::to_string(n) + " times, the first stop " + std::to_string(first) + " (they are made once per block per forward)");
    rows.push_back({stop.c_str(), "denoise", "vae_decode", std::nullopt});
  }
  std::printf("  each of the seven block stops is asked %u times; the top of a block %u times\n", first, count_at(counting.asks, "the top of a block"));
  check_ltx_rows("denoise_in_step", rig, counting, rows);
}

ZT_TEST(cancel_matrix_ltx25, the_latent_upscaler_asks_at_every_operation_and_while_its_weights_load) {
  LtxRig rig;
  const Seen counting = rig.counting();
  check_ltx_rows("upscaler", rig, counting,
                 {{"inside the latent upscaler", "denoise", "vae_decode", false}, {"while the latent upscaler's weights load", "denoise", "vae_decode", false}});
}

// The tiny job's decode is one piece (the tiling chooser's peak limit is a constant: ltx25_pipeline.cpp), so the tiles' own ask is not reached through run().
ZT_TEST(cancel_matrix_ltx25, the_video_decode_in_one_piece_asks_at_every_operation_and_never_between_tiles) {
  LtxRig rig;
  const Seen counting = rig.counting();
  MATRIX_EXPECT(count_at(counting.asks, "between the video VAE's tiles") == 0, "the tiny job's decode was tiled; the row for the tiles' ask is now reachable through run()");
  check_ltx_rows("vae_decode", rig, counting,
                 {{"inside the video VAE decode", "vae_decode", "audio_vocoder", true},
                  {"while the video VAE's weights load", "vae_decode", "audio_vocoder", true},
                  {"after the video decode", "vae_decode", "audio_vocoder", true}});
}

// THE TILED DECODE IS REACHED BY CALLING decode_tiled DIRECTLY, and that is on purpose: the pipeline tiles only when the decode's peak does not fit the limit
// (kDecodeTilePeakLimitBytes, a constant of ltx25_pipeline.cpp, read from the plan of the decoder), and no tiny job of this file's geometry gets there; making
// it get there would mean a source change (a settable limit), which this file does not ask for. So this row builds the decoder as the pipeline does
// (VideoDecoder::create with the fixture's weights source and the same predicate) and calls decode_tiled with a tiling of its own. What it pins is the decoder's
// part: the ask between two tiles, how many there are (one per tile), a yes there ends the decode, nothing is asked after it. That the pipeline calls decode_tiled
// is read from ltx25_pipeline.cpp (the tiling chooser), not run here.
ZT_TEST(cancel_matrix_ltx25, the_tiled_video_decode_asks_between_its_tiles_and_a_yes_there_ends_it_reached_by_calling_decode_tiled_directly) {
  RunFixture fixture;
  host::Context ctx = mock_context();
  const VideoExtent extent{3, 4, 5};
  const VideoTiling tiling{2, 1, 3, 1, 4, 1};  // 2 frame tiles x 2 row tiles x 2 column tiles
  Lcg rng(31);
  const std::vector<float> latent = random_floats(rng, extent.positions() * fixture.dims.video_decoder.latent_channels, 1.0);
  const std::string between = "between the video VAE's tiles";
  const auto decode_with = [&](const Plan& plan, Seen* seen, bool* cancelled) {
    Watcher w;
    w.plan = plan;
    const std::function<bool()> ask = [&w] { return w.ask(); };
    Result<VideoDecoder> decoder = VideoDecoder::create(ctx, fixture.dims.video_decoder, DType::F32, fixture.video_vae, &ask);
    ZT_REQUIRE_OK(decoder);
    VideoDecodeOptions options;
    options.cancel = &ask;
    Result<VideoDecodeResult> ran = decoder->decode_tiled(latent, extent, tiling, options);
    *cancelled = !ran.ok() && ran.error().code == Errc::Cancelled;
    if (!ran.ok() && ran.error().code != Errc::Cancelled) zt::record_failure(__FILE__, __LINE__, "the tiled decode ended with an error that is not a cancel: " + zt::error_text(ran));
    *seen = std::move(w.seen);
  };
  Seen counting;
  bool cancelled = false;
  decode_with(Plan{}, &counting, &cancelled);
  MATRIX_EXPECT(!cancelled, "the counting decode was cancelled");
  const std::uint32_t tiles = count_at(counting.asks, between);
  MATRIX_EXPECT(tiles == 8, "'" + between + "' was asked " + std::to_string(tiles) + " times for a 2 x 2 x 2 tiling, not 8 (one per tile)");
  for (const auto& [which, k] : which_asks(tiles)) {
    const std::string where = "tiled decode / '" + between + "' / " + which + " ask (" + std::to_string(k) + " of " + std::to_string(tiles) + ")";
    Plan plan;
    plan.site = between;
    plan.nth = k;
    Seen seen;
    decode_with(plan, &seen, &cancelled);
    MATRIX_EXPECT(cancelled, where + ": the decode did not end Cancelled");
    MATRIX_EXPECT(seen.said_yes, where + ": the planned ask was never made");
    MATRIX_EXPECT(seen.asked_after_yes == 0, where + ": the decode asked " + std::to_string(seen.asked_after_yes) + " time(s) after the yes");
    MATRIX_EXPECT(count_at(seen.asks, between) == k, where + ": the place was asked " + std::to_string(count_at(seen.asks, between)) + " times, not " + std::to_string(k));
  }
}

ZT_TEST(cancel_matrix_ltx25, the_audio_decode_and_the_vocoder_ask_at_every_operation_and_while_their_weights_load) {
  LtxRig rig;
  const Seen counting = rig.counting();
  check_ltx_rows("audio_vocoder", rig, counting,
                 {{"inside the audio VAE decode", "audio_vocoder", "export", true},
                  {"while the audio VAE's weights load", "audio_vocoder", "export", true},
                  {"inside the vocoder", "audio_vocoder", "export", true},
                  {"while the vocoder's weights load", "audio_vocoder", "export", true},
                  {"after the audio decode and the vocoder", "audio_vocoder", "export", true}});
}

// STAGE 1 AGAINST STAGE 2. Both stages are phase 'denoise', so the rows above cannot say in which a yes landed. The second stage starts after the pipeline's ask
// 'after the first stage', which is how the watcher tells them apart (Ask::stage). A yes at the first, the middle and the last ask of a place inside stage 1 must
// end the job before 'after the first stage' was asked; one inside stage 2 must end it after that ask was made once, and neither leaves the second stage's latent.
ZT_TEST(cancel_matrix_ltx25, a_yes_in_a_stage_1_step_and_in_a_stage_2_step_each_ends_in_its_own_stage) {
  LtxRig rig;
  const Seen counting = rig.counting();
  const std::vector<std::string> places{"between the sampler's steps", "the top of a block",        "a block, before its first stage", "a block, after both streams began",
                                        "a block, after the video attention", "a block, after the audio attention", "a block, after the cross attention",
                                        "a block, after the video feed-forward", "a block, after the audio feed-forward"};
  const auto count_stage = [&](const Seen& s, const std::string& site, int stage) {
    return static_cast<std::uint32_t>(std::count_if(s.asks.begin(), s.asks.end(), [&](const Ask& a) { return a.site == site && a.stage == stage; }));
  };
  MATRIX_EXPECT(count_at(counting.asks, "after the first stage") == 1, "'after the first stage' is not asked exactly once in the counting run");
  for (const std::string& site : places) {
    std::printf("  %s: stage 1 %u asks, stage 2 %u asks\n", site.c_str(), count_stage(counting, site, 1), count_stage(counting, site, 2));
    for (const int stage : {1, 2}) {
      const std::uint32_t n = count_stage(counting, site, stage);
      if (n == 0) {
        zt::record_failure(__FILE__, __LINE__, "stage " + std::to_string(stage) + ": the place '" + site + "' was never asked in that stage in the counting run");
        continue;
      }
      for (const auto& [which, k] : which_asks(n)) {
        const std::string where = "stage " + std::to_string(stage) + " / '" + site + "' / " + which + " ask (" + std::to_string(k) + " of " + std::to_string(n) + ")";
        bool cancelled = false;
        PipelineJob job;
        Plan plan;
        plan.site = site;
        plan.phase = "denoise";
        plan.stage = stage;
        plan.nth = k;
        const Seen seen = rig.run("stage_" + std::to_string(stage) + "_" + which, plan, &cancelled, &job);
        MATRIX_EXPECT(cancelled, where + ": the job did not end Cancelled");
        MATRIX_EXPECT(seen.said_yes, where + ": the planned ask was never made");
        MATRIX_EXPECT(seen.asked_after_yes == 0, where + ": the job asked " + std::to_string(seen.asked_after_yes) + " time(s) after the yes");
        MATRIX_EXPECT(seen.yes_phase == "denoise" && !seen.phases.empty() && seen.phases.back() == "denoise", where + ": the yes was not in the denoise phase, or the job went on");
        MATRIX_EXPECT(count_at(seen.asks, "after the first stage") == (stage == 1 ? 0U : 1U),
                      where + ": 'after the first stage' was asked " + std::to_string(count_at(seen.asks, "after the first stage")) + " times, the stage says " + (stage == 1 ? "0" : "1"));
        MATRIX_EXPECT(count_stage(seen, site, stage) == k, where + ": the place was asked " + std::to_string(count_stage(seen, site, stage)) + " times in the stage, not " + std::to_string(k));
        MATRIX_EXPECT(!std::filesystem::exists(job.work_dir / "latent_stage2.safetensors"), where + ": the second stage's latent exists");
        MATRIX_EXPECT(!std::filesystem::exists(job.output_file), where + ": an output file exists");
      }
    }
  }
}

// A CANCELLED RUNNER TAKES THE NEXT JOB (the H3 half has this check; this is the LTX half). After a yes at one place of each kind of stage, the same runner runs
// the counting job again, and what it asks, place by place and phase by phase, is what the first counting run asked: nothing of the cancelled job (a flag, a
// half-built component, a held queue) is carried into the next.
ZT_TEST(cancel_matrix_ltx25, a_cancelled_runner_takes_the_next_job_and_asks_exactly_what_it_asked_before) {
  // Z-373, landing reconciliation (Agent-6): every leg below counts the next job with rig.counting(), whose
  // counting run by design says yes at the export's first ask ("while the export converts the video frames")
  // and ends there - so this test depends on that place answering its yes, exactly as the export row does. A
  // mutant that ignores the yes at that place reds this test beside the export's own row; the place is named
  // here so the mutant harness attributes the red to both rows that own it.
  LtxRig rig;
  const Seen baseline = rig.counting();
  const auto same_asks = [&](const Seen& a, const Seen& b) {
    if (a.asks.size() != b.asks.size() || a.phases != b.phases) return false;
    for (std::size_t i = 0; i < a.asks.size(); ++i) {
      if (a.asks[i].site != b.asks[i].site || a.asks[i].phase != b.asks[i].phase) return false;
    }
    return true;
  };
  struct Where {
    const char* site;
    int stage;
    bool last;
  };
  for (const Where& w : {Where{"while the joint model's weights load", 0, false}, Where{"a block, after the audio feed-forward", 2, true}, Where{"inside the latent upscaler", 0, false},
                         Where{"inside the video VAE decode", 0, false}, Where{"inside the vocoder", 0, true}}) {
    const std::uint32_t n = w.stage == 0 ? count_at(baseline.asks, w.site) : static_cast<std::uint32_t>(std::count_if(baseline.asks.begin(), baseline.asks.end(), [&](const Ask& a) {
      return a.site == w.site && a.stage == w.stage;
    }));
    const std::string where = std::string("cancel at '") + w.site + "'" + (w.last ? " (last ask)" : " (middle ask)") + ", then the counting job";
    if (n == 0) {
      zt::record_failure(__FILE__, __LINE__, where + ": the place was never asked");
      continue;
    }
    Plan plan;
    plan.site = w.site;
    plan.stage = w.stage;
    plan.nth = w.last ? n : (n + 1) / 2;
    bool cancelled = false;
    const Seen first = rig.run("reuse_cancelled", plan, &cancelled, nullptr);
    MATRIX_EXPECT(cancelled && first.said_yes, where + ": the first job was not cancelled at the place");
    const Seen next = rig.counting();
    MATRIX_EXPECT(same_asks(baseline, next), where + ": the next job asked something other than the first counting run (" + std::to_string(next.asks.size()) + " asks against " +
                                                 std::to_string(baseline.asks.size()) + ")");
    MATRIX_EXPECT(next.said_yes && next.asked_after_yes == 0, where + ": the next job did not end at the export's first ask");
  }
}

// The export has four places of its own and the mux a fifth, each driven by a test that already exists (the_export_asks_the_cancel_inside_its_conversions_and_its_writes
// and the mux legs of ltx25_pipeline_test.cpp); this file does not repeat them. The row that belongs here: the counting run ended AT the export's first ask, so
// no ask of the export was counted above, and the phase announced before it is the export's.
ZT_TEST(cancel_matrix_ltx25, the_export_begins_after_the_last_decode_ask_and_the_counting_run_ends_at_its_first) {
  LtxRig rig;
  const Seen counting = rig.counting();
  MATRIX_EXPECT(!counting.phases.empty() && counting.phases.back() == "export", "the counting run did not reach the export phase");
  MATRIX_EXPECT(!counting.asks.empty() && counting.asks.back().site == "while the export converts the video frames", "the last ask of the counting run is not the export's first");
  MATRIX_EXPECT(counting.said_yes && counting.asked_after_yes == 0, "the counting run did not end at its yes on the export's first ask (a yes there was ignored, or the export went on and asked again)");
}

// The three places of the joint model's own blocks that the stops above do not name: a block's creation, its weights streaming in, and the top of a block on the reload
// path. They are asked in the denoise (the tiny model streams its blocks), so a yes at any of them ends the job before the decode like the rest of the phase.
ZT_TEST(cancel_matrix_ltx25, a_yes_at_a_blocks_creation_its_weights_streaming_in_or_the_reload_path_ends_before_the_decode) {
  LtxRig rig;
  const Seen counting = rig.counting();
  for (const char* site : {"a block's creation", "a block's weights streaming in", "the top of a block (the reload path)"}) {
    std::set<std::string> phases;
    for (const Ask& a : counting.asks) {
      if (a.site == site) phases.insert(a.phase);
    }
    std::printf("  '%s': %u asks, in phases %s\n", site, count_at(counting.asks, site), sites_text(std::vector<std::string>(phases.begin(), phases.end())).c_str());
  }
  check_ltx_rows("block_creation_and_reload", rig, counting,
                 {{"a block's creation", "denoise", "vae_decode", std::nullopt},
                  {"a block's weights streaming in", "denoise", "vae_decode", std::nullopt},
                  {"the top of a block (the reload path)", "denoise", "vae_decode", std::nullopt}});
}


}  // namespace ltx_matrix

namespace h3_matrix {
using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::ref;
host::Context h3_mock_context() { return mock_context(); }
// ================================================================================================================= the H3 job

struct H3Rig {
  host::Context context = h3_mock_context();
  SyntheticModel model;
  Scene scene;
  std::filesystem::path dir;
  StagedFiles files;
  H3Rig(const std::string& name, std::uint64_t seed) : model(small_model(), 7), scene(make_scene(model.dims, seed)) {
    dir = zt::scratch_dir() / ("cancel_matrix_h3_" + name);
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir);
    files = stage_scene(dir / "staged", scene);
  }
  H3PipelineRunner runner() { return H3PipelineRunner(context, model.dims, model, {}); }

  static PipelineJob job_of(const StagedFiles& f, std::uint32_t steps, const std::filesystem::path& out) {
    PipelineJob job;
    job.staged = f;
    job.steps = steps;
    job.shift = 12.0;
    job.audio_shift = 3.0;
    job.fps = 24.0;
    job.seed = 1234;
    job.attention = AttentionChoice::Dense;
    job.activation = DType::F32;
    job.output_dir = out;
    return job;
  }

  Seen run(H3PipelineRunner& runner, const std::string& tag, const Plan& plan, bool* cancelled, std::filesystem::path* out_dir) {
    Watcher w;
    w.plan = plan;
    PipelineCallbacks callbacks;
    callbacks.phase = [&w](const char* name) { w.on_phase(name); };
    callbacks.cancelled = [&w] { return w.ask(); };
    const std::filesystem::path out = dir / ("out_" + tag);
    std::error_code ignored;
    std::filesystem::remove_all(out, ignored);
    Result<PipelineResult> done = runner.run(job_of(files, 3, out), callbacks);
    if (cancelled != nullptr) *cancelled = !done.ok() && done.error().code == Errc::Cancelled;
    if (!done.ok() && done.error().code != Errc::Cancelled) {
      zt::record_failure(__FILE__, __LINE__, tag + ": the job ended with an error that is not a cancel: " + zt::error_text(done));
    }
    if (out_dir != nullptr) *out_dir = out;
    return std::move(w.seen);
  }

  // a whole run, no cancel
  Seen counting(H3PipelineRunner& runner) { return run(runner, "counting", Plan{}, nullptr, nullptr); }
};

struct H3Row {
  const char* site;
  const char* phase;
  const char* next;  // the phase after it, never announced after the yes (null: none to name)
};

void check_h3_rows(const char* stage, H3Rig& rig, H3PipelineRunner& runner, const Seen& counting, const std::vector<H3Row>& rows) {
  for (const H3Row& row : rows) {
    const std::uint32_t n = count_in(counting.asks, row.site, row.phase);
    if (n == 0) {
      zt::record_failure(__FILE__, __LINE__, std::string(stage) + ": the place '" + row.site + "' was never asked in phase '" + row.phase + "' in the counting run");
      continue;
    }
    for (const auto& [which, k] : which_asks(n)) {
      const std::string where = std::string(stage) + " / '" + row.site + "' / " + which + " ask (" + std::to_string(k) + " of " + std::to_string(n) + ")";
      bool cancelled = false;
      std::filesystem::path out;
      Plan plan;
      plan.site = row.site;
      plan.phase = row.phase;
      plan.nth = k;
      const Seen seen = rig.run(runner, std::string(stage) + "_" + which, plan, &cancelled, &out);
      MATRIX_EXPECT(cancelled, where + ": the job did not end Cancelled");
      MATRIX_EXPECT(seen.said_yes, where + ": the planned ask was never made");
      MATRIX_EXPECT(seen.asked_after_yes == 0, where + ": the job asked " + std::to_string(seen.asked_after_yes) + " time(s) after the yes");
      MATRIX_EXPECT(seen.yes_phase == row.phase, where + ": the yes was in phase '" + seen.yes_phase + "', not '" + row.phase + "'");
      MATRIX_EXPECT(!seen.phases.empty() && seen.phases.back() == row.phase,
                    where + ": the last phase announced was '" + (seen.phases.empty() ? std::string("none") : seen.phases.back()) + "'");
      if (row.next != nullptr) {
        MATRIX_EXPECT(std::find(seen.phases.begin(), seen.phases.end(), std::string(row.next)) == seen.phases.end(),
                      where + ": the job went on to '" + row.next + "' after the yes");
      }
      MATRIX_EXPECT(count_in(seen.asks, row.site, row.phase) == k, where + ": the place was asked " + std::to_string(count_in(seen.asks, row.site, row.phase)) + " times, not " + std::to_string(k));
      bool left_something = false;
      std::error_code ignored;
      if (std::filesystem::exists(out, ignored)) left_something = std::filesystem::directory_iterator(out) != std::filesystem::directory_iterator();
      MATRIX_EXPECT(!left_something, where + ": the cancelled job left a file in its output directory (not even a .part may stay)");
    }
  }
}

// DECLARED ROW: the H3 cold load is UNINTERRUPTIBLE, worst case = its own wall time (result.timings.cold_load_ms; no card receipt of it is cited here, so no number is
// claimed). It has no ask inside it; the pipeline asks once after it (h3_pipeline.cpp, "pipeline: after the cold load"). A create that slices its load and asks
// would turn this red on purpose.
ZT_TEST(cancel_matrix_h3, the_cold_load_has_one_ask_and_it_is_after_the_stage_declared_uninterruptible) {
  H3Rig rig("cold", 81);
  H3PipelineRunner runner = rig.runner();
  const Seen counting = rig.counting(runner);
  const std::vector<std::string> inside = sites_in_phase(counting.asks, "cold_load");
  MATRIX_EXPECT(inside == std::vector<std::string>{"pipeline: after the cold load"}, "the asks made in the cold_load phase are " + sites_text(inside) + ", not the one 'pipeline: after the cold load'");
  check_h3_rows("cold_load", rig, runner, counting, {{"pipeline: after the cold load", "cold_load", "text_encode"}});
}

ZT_TEST(cancel_matrix_h3, the_text_encode_asks_per_refiner_block_and_after_the_job_setup) {
  H3Rig rig("text", 82);
  H3PipelineRunner runner = rig.runner();
  const Seen counting = rig.counting(runner);
  std::printf("  text_encode asks: %s\n", sites_text(sites_in_phase(counting.asks, "text_encode")).c_str());
  // The places the text encode asks at, and no other: a new place turns this red on purpose ('weights' is the weights' own ask while a block's weights are brought in).
  const std::set<std::string> known{"before a refiner block", "weights", "pipeline: after the job setup"};
  for (const std::string& site : sites_in_phase(counting.asks, "text_encode")) {
    MATRIX_EXPECT(known.count(site) == 1, "the text_encode phase asked at a place this row does not know: '" + site + "'");
  }
  check_h3_rows("text_encode", rig, runner, counting,
                {{"before a refiner block", "text_encode", "denoise"}, {"weights", "text_encode", "denoise"}, {"pipeline: after the job setup", "text_encode", "denoise"}});
}

ZT_TEST(cancel_matrix_h3, a_denoise_step_boundary_is_asked_once_per_step_and_a_yes_there_ends_before_the_export) {
  H3Rig rig("steps", 83);
  H3PipelineRunner runner = rig.runner();
  const Seen counting = rig.counting(runner);
  MATRIX_EXPECT(count_at(counting.asks, "pipeline: before a step") == 3, "'pipeline: before a step' was asked " + std::to_string(count_at(counting.asks, "pipeline: before a step")) + " times for a 3 step job");
  check_h3_rows("denoise_boundaries", rig, runner, counting, {{"pipeline: before a step", "denoise", "export"}, {"pipeline: after the denoise", "denoise", "export"}});
}

ZT_TEST(cancel_matrix_h3, a_yes_inside_a_denoise_step_lands_at_a_block_or_head_place_and_ends_before_the_export) {
  H3Rig rig("inside", 84);
  H3PipelineRunner runner = rig.runner();
  const Seen counting = rig.counting(runner);
  std::map<std::string, std::uint32_t> in_denoise;
  for (const Ask& a : counting.asks) {
    if (a.phase == "denoise") ++in_denoise[a.site];
  }
  std::string listing;
  for (const auto& [site, n] : in_denoise) listing += "    " + site + ": " + std::to_string(n) + "\n";
  std::printf("  denoise asks by place:\n%s", listing.c_str());
  // The places a denoise step asks at, and no other: a new place turns this red on purpose (the 'pipeline:' places are the tests above this one's).
  const std::vector<const char*> places{"after the AdaLN tables", "after the video patches", "before a block", "between the attention and the feed-forward", "inside the feed-forward",
                                        "before the audio head", "before the video head", "weights"};
  std::vector<H3Row> rows;
  for (const char* site : places) rows.push_back({site, "denoise", "export"});
  for (const auto& [site, n] : in_denoise) {
    const bool pipeline = site.rfind("pipeline: ", 0) == 0;
    const bool listed = std::find_if(places.begin(), places.end(), [&](const char* p) { return site == p; }) != places.end();
    MATRIX_EXPECT(pipeline || listed, "the denoise phase asked at a place this row does not know: '" + site + "'");
  }
  check_h3_rows("denoise_in_step", rig, runner, counting, rows);
}

// DECLARED ROW: the H3 export (the two latent writes) is UNINTERRUPTIBLE, worst case = the two writes' own time (timings.export_ms; not measured here, so no number is
// claimed). It has no ask inside it; the last ask of a run is the pipeline's 'after the denoise'. The cancelled-job contract
// the matrix does pin: a yes at that ask leaves nothing in the output directory (check_h3_rows) and the runner takes the next job (below).
ZT_TEST(cancel_matrix_h3, the_export_has_no_ask_inside_it_declared_uninterruptible_and_a_cancelled_runner_takes_the_next_job) {
  H3Rig rig("export", 85);
  H3PipelineRunner runner = rig.runner();
  const Seen counting = rig.counting(runner);
  MATRIX_EXPECT(sites_in_phase(counting.asks, "export").empty(), "the asks made in the export phase are " + sites_text(sites_in_phase(counting.asks, "export")) + ", none expected");
  MATRIX_EXPECT(!counting.asks.empty() && counting.asks.back().site == "pipeline: after the denoise", "the last ask of a whole run is not 'pipeline: after the denoise'");
  check_h3_rows("export_edge", rig, runner, counting, {{"pipeline: after the denoise", "denoise", "export"}});
  // the same runner, no cancel: a whole run that leaves the two latents
  PipelineCallbacks none;
  const std::filesystem::path out = rig.dir / "after";
  Result<PipelineResult> after = runner.run(H3Rig::job_of(rig.files, 3, out), none);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(std::filesystem::exists(out / "video_latent.safetensors"));
  ZT_CHECK(std::filesystem::exists(out / "audio_latent.safetensors"));
}

}  // namespace h3_matrix
