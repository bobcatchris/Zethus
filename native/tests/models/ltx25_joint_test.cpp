// The audio/video cross attention of LTX 2.5 and the joint forward of the two streams, with no checkpoint: synthetic weights through
// the mock backend plugin, checked against float64 definitions written in this file that share no code with the code under test.
// The single-stream parts of a joint block are Ltx25Block's and are covered by ltx25_block_test; what is judged here is the cross
// phase (both directions, their order, each stream's own modulation, tables and gate), that a closed cross gate leaves each stream
// exactly as the single-stream block makes it, and the model around the blocks (each stream's cross conditioning from its own noise
// level, the cross position tables, the blocks in order, the heads). The same forward on the real checkpoint against the engine's
// golden tensors is ltx25_joint_golden_test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_conditioning.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"
#include "../../core/src/ltx25_weight_load.hpp"  // Z-488: the ask a decoder makes inside a layer's read

using namespace zethus;
using namespace zethus::ltx25;

namespace {

// The mock reads ZETHUS_MOCK_MEMORY_MB once, when its plugin is loaded (before the first test makes a context), so the pretend device of a test
// that needs a tight one (a_device_with_no_room_for_the_standby_weights_runs_the_forward_on_the_reload_path) is the size this binary sets here.
// Every other test of the file holds a few megabytes at most. A value in the environment of the process wins (to find the size again).
constexpr const char* kMockMegabytes = "25";

[[maybe_unused]] const bool kMockSized = [] {
  if (std::getenv("ZETHUS_MOCK_MEMORY_MB") == nullptr) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", kMockMegabytes);
#else
    (void)setenv("ZETHUS_MOCK_MEMORY_MB", kMockMegabytes, 1);
#endif
  }
  return true;
}();

// ---------------------------------------------------------------------------------------------------------- random

class Lcg {
 public:
  explicit Lcg(std::uint64_t seed) : state_(seed * 2862933555777941757ULL + 3037000493ULL) {}
  // Uniform in (-1, 1).
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }

 private:
  std::uint64_t state_;
};

std::vector<float> random_floats(Lcg& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.next() * scale);
  return out;
}

using Vec = std::vector<double>;

Vec widen(std::span<const float> v) { return Vec(v.begin(), v.end()); }

double rel_l2(std::span<const float> got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

double rel_l2(const Vec& got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = got[i] - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

double max_abs_diff(std::span<const float> got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
  return worst;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ZETHUS_JOINT_TEST_HIP (ltx25_joint_adapter_hip_test, run with the filter "adapters") puts the cases that carry low-rank adapters on the AMD
// plugin, under the GPU lease: the mock queues its "asynchronous" uploads on the calling thread, so the order in which a standby set of
// adapter factors reaches the card, and the swap that makes it the live set, can only be judged on a device whose copies truly overlap the run.
// ZETHUS_JOINT_TEST_CUDA (cuda_ltx25_joint_adapter_test, the same filter) does the same on the NVIDIA plugin.
#if defined(ZETHUS_JOINT_TEST_HIP)
constexpr const char* kPluginName = "hip";
#elif defined(ZETHUS_JOINT_TEST_CUDA)
constexpr const char* kPluginName = "cuda";
#else
constexpr const char* kPluginName = "mock";
#endif

host::Context plugin_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, kPluginName));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// A context on the mock backend whatever plugin this binary's other cases run on. The cases that steer a backend by its environment (ZETHUS_MOCK_ARCHITECTURE: the
// architecture it reports, ZETHUS_MOCK_REFUSE_OPS: the operations it refuses) are about the choices the stages make from what a backend reports and takes, and only
// the mock reads those variables: on a device they changed nothing, and the cases failed on the card for that and not for anything the card did.
host::Context mock_backend_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// ------------------------------------------------------------------------------------------------------ the shapes

// Two streams of different widths, heads and head sizes, and a cross attention whose heads match neither: nothing may assume that
// the cross attention's shape is a stream's. The 22B model's ratios, scaled down (video 4096 = 32 x 128, audio 2048 = 32 x 64, cross
// 2048 = 32 x 64).
struct JointShape {
  BlockDims video;
  BlockDims audio;
  CrossDims cross;
};

JointShape small_shape() {
  JointShape s;
  s.video.dim = 48;
  s.video.heads = 4;
  s.video.head_dim = 12;
  s.video.ff_dim = 96;
  s.video.context_dim = 48;
  s.audio.dim = 32;
  s.audio.heads = 2;
  s.audio.head_dim = 16;
  s.audio.ff_dim = 64;
  s.audio.context_dim = 32;
  s.cross.heads = 4;
  s.cross.head_dim = 8;
  return s;
}

struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};

// Written out here again on purpose: the block's own table must agree with it.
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

// One cross layer's shape, given the query stream's width and the key stream's.
Shape cross_shape_of(CrossLinearSlot slot, const CrossDims& c, std::uint32_t query_width, std::uint32_t key_width) {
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

constexpr std::uint32_t kGroup = 16;  // every quantized layer rotates with this group; every width and inner width is a multiple

// How a source makes its rotated layers: the ConvRot group they rotate with (the default is kGroup; the W8A8 operations are for 256, so the tests of that
// path give a shape whose widths are multiples of it), and whether the int8 rows of an Int8Block / Int8Cross decode to weights with the gain of a trained
// layer (about one, the way RandomBlock's float weights are made) instead of the arbitrary gain the older tests' rows have (about 17 per layer, which a
// forward through several blocks multiplies, and which would drown the comparisons of two paths that differ by activation rounding).
struct RowStyle {
  std::uint32_t group{kGroup};
  bool unit_gain{false};
};

// A stream's block weights: quantized layers rotate with the style's group (kGroup), the gates are plain, the video stream's feed-forward has no bias and
// the audio stream's has one.
class RandomBlock final : public BlockWeightSource {
 public:
  RandomBlock(const BlockDims& d, std::uint64_t seed, bool ff_bias, const RowStyle& style = {}) {
    Lcg rng(seed);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      const Shape s = block_shape(slot, d);
      LinearWeights& w = linears_[i];
      w.out_features = s.out;
      w.in_features = s.in;
      const bool gate = slot == LinearSlot::Attn1Gate || slot == LinearSlot::Attn2Gate;
      const bool ff = slot == LinearSlot::FfIn || slot == LinearSlot::FfOut;
      w.rotation_group = gate ? 0 : style.group;
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
      if (!ff || ff_bias) w.bias = random_floats(rng, s.out, 0.2);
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

// One block's cross attention weights: both directions' layers (every one has a bias, as the checkpoint's do), the four norm weights
// and the two modulation tables. `edit_*` hooks hand out something wrong, for the refusal tests.
class RandomCross final : public CrossWeightSource {
 public:
  RandomCross(const BlockDims& video, const BlockDims& audio, const CrossDims& cross, std::uint64_t seed, const RowStyle& style = {}) : dims_(cross) {
    Lcg rng(seed);
    for (const CrossDirection direction : {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio}) {
      const bool a2v = direction == CrossDirection::AudioToVideo;
      const std::uint32_t query_width = a2v ? video.dim : audio.dim, key_width = a2v ? audio.dim : video.dim;
      for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
        const auto slot = static_cast<CrossLinearSlot>(i);
        const Shape s = cross_shape_of(slot, cross, query_width, key_width);
        LinearWeights& w = linears_[index(direction)][i];
        w.out_features = s.out;
        w.in_features = s.in;
        w.rotation_group = slot == CrossLinearSlot::Gate ? 0 : style.group;
        w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
        w.bias = random_floats(rng, s.out, 0.2);
      }
      for (std::size_t i = 0; i < kCrossVectorSlotCount; ++i) {
        vectors_[index(direction)][i] = random_floats(rng, cross.inner(), 0.2);
        for (float& v : vectors_[index(direction)][i]) v += 1.0F;
      }
    }
    tables_[0] = random_floats(rng, static_cast<std::size_t>(kCrossTableRows) * video.dim, 0.3);
    tables_[1] = random_floats(rng, static_cast<std::size_t>(kCrossTableRows) * audio.dim, 0.3);
  }

  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override {
    LinearWeights w = linears_[index(direction)][static_cast<std::size_t>(slot)];
    if (edit_linear && edit_direction == direction && edit_slot == slot) edit_linear(w);
    return w;
  }
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override {
    std::vector<float> v = vectors_[index(direction)][static_cast<std::size_t>(slot)];
    if (edit_vector && edit_direction == direction && edit_vector_slot == slot) edit_vector(v);
    return v;
  }
  Result<std::vector<float>> table(Stream stream) override {
    if (fail_table) return make_error(Errc::NotFound, "synthetic missing table");
    std::vector<float> t = tables_[stream == Stream::Video ? 0 : 1];
    if (edit_table && edit_table_stream == stream) edit_table(t);
    return t;
  }

  const LinearWeights& layer(CrossDirection direction, CrossLinearSlot slot) const { return linears_[index(direction)][static_cast<std::size_t>(slot)]; }
  const std::vector<float>& vec(CrossDirection direction, CrossVectorSlot slot) const { return vectors_[index(direction)][static_cast<std::size_t>(slot)]; }
  const std::vector<float>& table_of(Stream stream) const { return tables_[stream == Stream::Video ? 0 : 1]; }

  CrossDirection edit_direction{CrossDirection::AudioToVideo};
  CrossLinearSlot edit_slot{CrossLinearSlot::Query};
  void (*edit_linear)(LinearWeights&){nullptr};
  CrossVectorSlot edit_vector_slot{CrossVectorSlot::QueryNorm};
  void (*edit_vector)(std::vector<float>&){nullptr};
  Stream edit_table_stream{Stream::Video};
  void (*edit_table)(std::vector<float>&){nullptr};
  bool fail_table{false};

 private:
  static std::size_t index(CrossDirection d) { return d == CrossDirection::AudioToVideo ? 0 : 1; }
  CrossDims dims_;
  std::array<std::array<LinearWeights, kCrossLinearSlotCount>, 2> linears_;
  std::array<std::array<std::vector<float>, kCrossVectorSlotCount>, 2> vectors_;
  std::array<std::vector<float>, 2> tables_;
};

// ------------------------------------------------------------------------------------- weights as the checkpoint stores them

// The layers that rotate as the checkpoint stores them: int8 rows with one float32 scale per row (the gates stay plain floats, and say so when
// asked for rows), and the values those rows decode to, which is the product the host's decode forms, float32(q) * float32(scale). linear gives
// the decoded layer (what the host route uploads), linear_quantized the rows as stored (what the device route uploads).
struct StoredRows {
  std::vector<std::int8_t> q;
  std::vector<float> scale;
};

// Rows for a layer of shape `s`: every kind of value, the edge -128 included. With `unit_gain` the scales make the decoded weights about as large as
// RandomBlock's float ones (a row of rms-73 values times 0.0126 / sqrt(in), spread over a factor of three between rows), where the default scales
// (0.004 to 0.024) give a layer that multiplies what goes through it by about seventeen: fine for tests that compare two ways of holding the same rows
// bit for bit, wrong for the ones that compare a forward of several blocks.
StoredRows make_rows(Lcg& rng, Shape s, bool unit_gain = false) {
  StoredRows rows;
  rows.q.resize(static_cast<std::size_t>(s.out) * s.in);
  for (std::size_t k = 0; k < rows.q.size(); ++k) {
    rows.q[k] = k % 89 == 0 ? static_cast<std::int8_t>(-128) : static_cast<std::int8_t>(std::lround(rng.next() * 127.0));
  }
  rows.scale.resize(s.out);
  for (float& v : rows.scale) {
    v = unit_gain ? static_cast<float>(0.0126 / std::sqrt(static_cast<double>(s.in)) * (0.5 + std::fabs(rng.next())))
                  : static_cast<float>(0.004 + 0.02 * std::fabs(rng.next()));
  }
  return rows;
}

// `plain` with its weight replaced by what `rows` decode to.
LinearWeights decoded_layer(const LinearWeights& plain, const StoredRows& rows) {
  LinearWeights w = plain;
  for (std::size_t r = 0; r < w.out_features; ++r) {
    for (std::size_t c = 0; c < w.in_features; ++c) {
      w.weight[r * w.in_features + c] = static_cast<float>(rows.q[r * w.in_features + c]) * rows.scale[r];
    }
  }
  return w;
}

QuantizedLinear quantized_view(const LinearWeights& layer, const StoredRows& rows) {
  QuantizedLinear w;
  w.out_features = layer.out_features;
  w.in_features = layer.in_features;
  w.rotation_group = layer.rotation_group;
  w.q = rows.q;
  w.scale = rows.scale;
  w.bias = layer.bias;
  return w;
}

class Int8Block final : public BlockWeightSource {
 public:
  Int8Block(const BlockDims& d, std::uint64_t seed, bool ff_bias, const RowStyle& style = {}) : base_(d, seed, ff_bias, style) {
    Lcg rng(seed * 13 + 5);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const LinearWeights plain = base_.linear(static_cast<LinearSlot>(i)).value();
      if (plain.rotation_group != 0) rows_[i] = make_rows(rng, {plain.out_features, plain.in_features}, style.unit_gain);
    }
  }
  Result<LinearWeights> linear(LinearSlot slot) override {
    const LinearWeights plain = base_.linear(slot).value();
    const auto& rows = rows_[static_cast<std::size_t>(slot)];
    return rows ? decoded_layer(plain, *rows) : plain;
  }
  Result<QuantizedLinear> linear_quantized(LinearSlot slot) override {
    ++rows_asked;
    const auto& rows = rows_[static_cast<std::size_t>(slot)];
    if (!rows) return make_error(Errc::Unsupported, "this layer is stored as floats");
    QuantizedLinear w = quantized_view(base_.linear(slot).value(), *rows);
    if (edit != nullptr) {
      if (Status s = edit(slot, w); !s.ok()) return std::move(s).take_error();
    }
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

  int rows_asked{0};
  Status (*edit)(LinearSlot, QuantizedLinear&){nullptr};  // changes what the rows say: damage, another shape

 private:
  RandomBlock base_;
  std::array<std::optional<StoredRows>, kLinearSlotCount> rows_;
};

class Int8Cross final : public CrossWeightSource {
 public:
  Int8Cross(const BlockDims& video, const BlockDims& audio, const CrossDims& cross, std::uint64_t seed, const RowStyle& style = {})
      : base_(video, audio, cross, seed, style) {
    Lcg rng(seed * 13 + 7);
    for (const CrossDirection direction : {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio}) {
      for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
        const LinearWeights plain = base_.linear(direction, static_cast<CrossLinearSlot>(i)).value();
        if (plain.rotation_group != 0) rows_[index(direction)][i] = make_rows(rng, {plain.out_features, plain.in_features}, style.unit_gain);
      }
    }
  }
  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override {
    const LinearWeights plain = base_.linear(direction, slot).value();
    const auto& rows = rows_[index(direction)][static_cast<std::size_t>(slot)];
    return rows ? decoded_layer(plain, *rows) : plain;
  }
  Result<QuantizedLinear> linear_quantized(CrossDirection direction, CrossLinearSlot slot) override {
    const auto& rows = rows_[index(direction)][static_cast<std::size_t>(slot)];
    if (!rows) return make_error(Errc::Unsupported, "this layer is stored as floats");
    return quantized_view(base_.linear(direction, slot).value(), *rows);
  }
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override { return base_.vector(direction, slot); }
  Result<std::vector<float>> table(Stream stream) override { return base_.table(stream); }

 private:
  static std::size_t index(CrossDirection d) { return d == CrossDirection::AudioToVideo ? 0 : 1; }
  RandomCross base_;
  std::array<std::array<std::optional<StoredRows>, kCrossLinearSlotCount>, 2> rows_;
};

// A stream's block weights with one layer as a GGUF file stores it: Q6_K blocks (random bytes with a sane scale, as ltx25_blockquant_test makes them; this
// file writes no quantizer either) and the values they decode to. A layer that waits as Q6_K blocks replaces its weight whole, so the block that holds
// one has no rotated layer, as a GGUF source's block has none: every layer of this source is unrotated.
class Q6kBlock final : public BlockWeightSource {
 public:
  Q6kBlock(const BlockDims& d, std::uint64_t seed, bool ff_bias, LinearSlot q6k_slot) : base_(d, seed, ff_bias), slot_(q6k_slot) {
    const LinearWeights plain = base_.linear(slot_).value();
    Lcg rng(seed * 29 + 11);
    const auto bits = [&rng] { return static_cast<std::uint32_t>(std::llround((rng.next() + 1.0) * 1073741823.5)); };
    const std::size_t n_blocks = static_cast<std::size_t>(plain.out_features) * (plain.in_features / 256);
    blocks_.resize(n_blocks * kQ6KBlockBytes);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      std::byte* block = blocks_.data() + b * kQ6KBlockBytes;
      for (std::size_t k = 0; k < 192; ++k) block[k] = static_cast<std::byte>(bits() & 0xFF);
      for (std::size_t k = 0; k < 16; ++k) block[192 + k] = static_cast<std::byte>(static_cast<int>(bits() % 13) - 6);
      const std::uint16_t d_bits = f32_to_f16(0.02F);
      block[208] = static_cast<std::byte>(d_bits & 0xFF);
      block[209] = static_cast<std::byte>(d_bits >> 8);
    }
    decoded_ = plain;
    decoded_.rotation_group = 0;
    decoded_.weight.resize(static_cast<std::size_t>(plain.out_features) * plain.in_features);
    if (const Status s = dequantize_q6_k(blocks_, decoded_.weight); !s.ok()) std::abort();
  }
  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == slot_) return decoded_;
    LinearWeights w = base_.linear(slot).value();
    w.rotation_group = 0;
    return w;
  }
  Result<BlockQuantLinear> linear_blockquant(LinearSlot slot) override {
    if (slot != slot_) return BlockWeightSource::linear_blockquant(slot);
    BlockQuantLinear w;
    w.out_features = decoded_.out_features;
    w.in_features = decoded_.in_features;
    w.blocks = std::span<const std::byte>(blocks_);
    w.bias = decoded_.bias;
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 private:
  RandomBlock base_;
  LinearSlot slot_;
  std::vector<std::byte> blocks_;
  LinearWeights decoded_;
};

// ----------------------------------------------------------------------------------------------------------- inputs

struct StreamData {
  std::uint32_t tokens{0}, context_tokens{0};
  std::vector<float> x, context, mod, prompt_mod, cos, sin;
  std::vector<std::uint32_t> runs;  // BlockInputs::run_rows: empty is one run of all the tokens (then `mod` is one run's 9 * dim values)
  BlockInputs view() const { return BlockInputs{tokens, context_tokens, x, context, mod, prompt_mod, cos, sin, runs}; }
};

// RoPE tables [heads, tokens, half] of random angles.
void random_tables(Lcg& rng, std::size_t heads, std::size_t tokens, std::size_t half, std::vector<float>& cos, std::vector<float>& sin) {
  const std::size_t n = heads * tokens * half;
  cos.resize(n);
  sin.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double angle = rng.next() * 3.141592653589793;
    cos[i] = static_cast<float>(std::cos(angle));
    sin[i] = static_cast<float>(std::sin(angle));
  }
}

StreamData make_stream(const BlockDims& d, std::uint32_t tokens, std::uint32_t context_tokens, Lcg& rng) {
  StreamData s;
  s.tokens = tokens;
  s.context_tokens = context_tokens;
  s.x = random_floats(rng, static_cast<std::size_t>(tokens) * d.dim, 2.0);
  s.context = random_floats(rng, static_cast<std::size_t>(context_tokens) * d.context_dim, 2.0);
  s.mod = random_floats(rng, 9ULL * d.dim, 0.4);
  s.prompt_mod = random_floats(rng, 2ULL * d.context_dim, 0.4);
  random_tables(rng, d.heads, tokens, d.head_dim / 2, s.cos, s.sin);
  return s;
}

struct JointData {
  StreamData video, audio;
  // each stream's cross conditioning: the AdaLN outputs (the video stream's for each of its runs, see StreamData::runs) and the cross tables
  std::vector<float> v_scale_shift, v_gate, v_cos, v_sin, a_scale_shift, a_gate, a_cos, a_sin;

  JointBlockInputs view() const {
    JointBlockInputs in;
    in.video = video.view();
    in.audio = audio.view();
    in.video_cross = {v_scale_shift, v_gate, v_cos, v_sin};
    in.audio_cross = {a_scale_shift, a_gate, a_cos, a_sin};
    return in;
  }
};

JointData make_joint(const JointShape& shape, std::uint32_t video_tokens, std::uint32_t audio_tokens, std::uint32_t video_context,
                     std::uint32_t audio_context, std::uint64_t seed) {
  Lcg rng(seed);
  JointData d;
  d.video = make_stream(shape.video, video_tokens, video_context, rng);
  d.audio = make_stream(shape.audio, audio_tokens, audio_context, rng);
  d.v_scale_shift = random_floats(rng, 4ULL * shape.video.dim, 0.5);
  d.v_gate = random_floats(rng, shape.video.dim, 0.5);
  d.a_scale_shift = random_floats(rng, 4ULL * shape.audio.dim, 0.5);
  d.a_gate = random_floats(rng, shape.audio.dim, 0.5);
  random_tables(rng, shape.cross.heads, video_tokens, shape.cross.head_dim / 2, d.v_cos, d.v_sin);
  random_tables(rng, shape.cross.heads, audio_tokens, shape.cross.head_dim / 2, d.a_cos, d.a_sin);
  return d;
}

// The same data with the video stream's tokens cut into runs of equal timestep (the first `runs[0]` tokens, then the next `runs[1]`, and so on; they
// add up to the video tokens): the main AdaLN output and the two cross AdaLN outputs are drawn again, one row of values for each run, so that no two
// runs follow the same conditioning. A held first latent frame is the first run.
JointData with_video_runs(const JointShape& shape, JointData d, const std::vector<std::uint32_t>& runs, std::uint64_t seed) {
  Lcg rng(seed);
  d.video.runs = runs;
  d.video.mod = random_floats(rng, runs.size() * 9ULL * shape.video.dim, 0.4);
  d.v_scale_shift = random_floats(rng, runs.size() * 4ULL * shape.video.dim, 0.5);
  d.v_gate = random_floats(rng, runs.size() * static_cast<std::size_t>(shape.video.dim), 0.5);
  return d;
}

// The same data with every run of the video stream given the conditioning of the first (the vectors of run 0 repeated): the pass the runs only
// relabel, which must be the single-run pass bit for bit.
JointData with_runs_repeating_the_first(const JointShape& shape, JointData d) {
  const std::size_t runs = d.video.runs.size();
  const std::size_t mod = 9ULL * shape.video.dim, scale_shift = 4ULL * shape.video.dim, gate = shape.video.dim;
  for (std::size_t r = 1; r < runs; ++r) {
    std::copy_n(d.video.mod.begin(), mod, d.video.mod.begin() + static_cast<std::ptrdiff_t>(r * mod));
    std::copy_n(d.v_scale_shift.begin(), scale_shift, d.v_scale_shift.begin() + static_cast<std::ptrdiff_t>(r * scale_shift));
    std::copy_n(d.v_gate.begin(), gate, d.v_gate.begin() + static_cast<std::ptrdiff_t>(r * gate));
  }
  return d;
}

// ---------------------------------------------------------------------------------------- the float64 reference

// Entry (i, j) of the regular Hadamard matrix of a group of 4^n: the product, over the base-4 digits of i and j, of the 4x4 matrix
// with -1 on its anti-diagonal and +1 elsewhere; scaled by group^(-1/2).
double hadamard_entry(std::uint32_t group, std::uint32_t i, std::uint32_t j) {
  double sign = 1.0;
  for (std::uint32_t rest = group; rest > 1; rest /= 4, i >>= 2, j >>= 2) {
    if (((i & 3U) + (j & 3U)) == 3U) sign = -sign;
  }
  return sign / std::sqrt(static_cast<double>(group));
}

// y = rotate(x) . W^T + b over `rows` rows (the rotation when the layer has a group).
Vec linear_ref(const Vec& x, std::size_t rows, const LinearWeights& w) {
  const std::size_t K = w.in_features, N = w.out_features;
  ZT_REQUIRE_EQ(x.size(), rows * K);
  Vec input = x;
  if (w.rotation_group != 0) {
    const std::size_t g = w.rotation_group;
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t block = 0; block < K / g; ++block) {
        for (std::size_t j = 0; j < g; ++j) {
          double acc = 0.0;
          for (std::size_t i = 0; i < g; ++i) acc += x[r * K + block * g + i] * hadamard_entry(w.rotation_group, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
          input[r * K + block * g + j] = acc;
        }
      }
    }
  }
  Vec y(rows * N);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t n = 0; n < N; ++n) {
      double acc = w.bias.empty() ? 0.0 : static_cast<double>(w.bias[n]);
      for (std::size_t k = 0; k < K; ++k) acc += input[r * K + k] * static_cast<double>(w.weight[n * K + k]);
      y[r * N + n] = acc;
    }
  }
  return y;
}

Vec rms_rows(const Vec& x, std::size_t rows, std::size_t cols, double eps) {
  Vec y(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (std::size_t c = 0; c < cols; ++c) sum += x[r * cols + c] * x[r * cols + c];
    const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(cols) + eps);
    for (std::size_t c = 0; c < cols; ++c) y[r * cols + c] = x[r * cols + c] * inverse;
  }
  return y;
}

// rms_norm(x) * (1 + scale) + shift, row by row.
Vec modulate_ref(const Vec& x, std::size_t rows, std::size_t cols, double eps, const Vec& scale, const Vec& shift) {
  const Vec base = rms_rows(x, rows, cols, eps);
  Vec y(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) y[r * cols + c] = base[r * cols + c] * (1.0 + scale[c]) + shift[c];
  }
  return y;
}

Vec slice(const Vec& v, std::size_t from, std::size_t count) {
  return Vec(v.begin() + static_cast<std::ptrdiff_t>(from), v.begin() + static_cast<std::ptrdiff_t>(from + count));
}

// Split RoPE of x[tokens, heads * hd] with tables [heads, tokens, hd / 2].
Vec rotate_ref(const Vec& x, std::size_t tokens, std::size_t heads, std::size_t hd, const std::vector<float>& cos, const std::vector<float>& sin) {
  const std::size_t inner = heads * hd;
  Vec y = x;
  for (std::size_t h = 0; h < heads; ++h) {
    for (std::size_t tok = 0; tok < tokens; ++tok) {
      for (std::size_t i = 0; i < hd / 2; ++i) {
        const double c = static_cast<double>(cos[(h * tokens + tok) * (hd / 2) + i]);
        const double s = static_cast<double>(sin[(h * tokens + tok) * (hd / 2) + i]);
        const std::size_t base = tok * inner + h * hd;
        const double a = x[base + i], b = x[base + hd / 2 + i];
        y[base + i] = a * c - b * s;
        y[base + hd / 2 + i] = b * c + a * s;
      }
    }
  }
  return y;
}

// One cross attention: queries and the gate from q_in (tq tokens), keys and values from kv_in (tk tokens), split RoPE on both with
// their own tables, the heads' outputs scaled by 2 * sigmoid(gate logit), the output projection. The attention's output, before the
// stream's gate.
Vec cross_attention_ref(const RandomCross& w, CrossDirection direction, const CrossDims& c, const Vec& q_in, std::size_t tq, const Vec& kv_in,
                        std::size_t tk, const std::vector<float>& q_cos, const std::vector<float>& q_sin, const std::vector<float>& k_cos,
                        const std::vector<float>& k_sin) {
  const std::size_t H = c.heads, hd = c.head_dim, inner = H * hd;
  const Vec qp = linear_ref(q_in, tq, w.layer(direction, CrossLinearSlot::Query));
  const Vec kp = linear_ref(kv_in, tk, w.layer(direction, CrossLinearSlot::Key));
  const Vec vp = linear_ref(kv_in, tk, w.layer(direction, CrossLinearSlot::Value));
  const Vec logits = linear_ref(q_in, tq, w.layer(direction, CrossLinearSlot::Gate));
  const auto weighted = [&](const Vec& x, std::size_t rows, CrossVectorSlot slot) {
    Vec y = rms_rows(x, rows, inner, static_cast<double>(c.norm_eps));
    const std::vector<float>& weight = w.vec(direction, slot);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < inner; ++i) y[r * inner + i] *= static_cast<double>(weight[i]);
    }
    return y;
  };
  const Vec qn = rotate_ref(weighted(qp, tq, CrossVectorSlot::QueryNorm), tq, H, hd, q_cos, q_sin);
  const Vec kn = rotate_ref(weighted(kp, tk, CrossVectorSlot::KeyNorm), tk, H, hd, k_cos, k_sin);

  Vec core(tq * inner);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (std::size_t h = 0; h < H; ++h) {
    for (std::size_t tok = 0; tok < tq; ++tok) {
      Vec row(tk);
      double peak = -1e300;
      for (std::size_t u = 0; u < tk; ++u) {
        double acc = 0.0;
        for (std::size_t i = 0; i < hd; ++i) acc += qn[tok * inner + h * hd + i] * kn[u * inner + h * hd + i];
        row[u] = acc * scale;
        peak = std::max(peak, row[u]);
      }
      double total = 0.0;
      for (double& e : row) total += (e = std::exp(e - peak));
      const double gate_scale = 2.0 / (1.0 + std::exp(-logits[tok * H + h]));
      for (std::size_t i = 0; i < hd; ++i) {
        double acc = 0.0;
        for (std::size_t u = 0; u < tk; ++u) acc += (row[u] / total) * vp[u * inner + h * hd + i];
        core[tok * inner + h * hd + i] = acc * gate_scale;
      }
    }
  }
  return linear_ref(core, tq, w.layer(direction, CrossLinearSlot::Out));
}

// What the cross phase makes of the two streams as they stand after the text cross-attention.
struct CrossRef {
  Vec video_in_v2a, audio_in_v2a, video_in_a2v, audio_in_a2v;  // the modulated norms of both directions
  Vec a2v, v2a;                                                 // the attentions' outputs, before the gates
  Vec video_x3, audio_x3;                                       // the streams after taking the updates
};

enum class Order {
  BothReadBeforeEitherUpdate,  // the engine's: v2a and a2v read the streams as they stand, the updates are added after both
  VideoUpdatesFirst,           // wrong: a2v is added to the video before v2a reads it
};

CrossRef cross_phase_ref(const RandomCross& w, const JointShape& shape, const JointData& data, const Vec& video_x, const Vec& audio_x,
                         Order order = Order::BothReadBeforeEitherUpdate) {
  const std::size_t Tv = data.video.tokens, Ta = data.audio.tokens, Dv = shape.video.dim, Da = shape.audio.dim;
  const double eps = static_cast<double>(shape.cross.norm_eps);
  // the stream's vectors for its run `run`: the table plus the run's cross AdaLN output (the four scale/shift rows, then the gate row)
  const auto vectors = [&](Stream stream, const std::vector<float>& scale_shift, const std::vector<float>& gate, std::size_t width, std::size_t run) {
    const std::vector<float>& table = w.table_of(stream);
    Vec v(kCrossTableRows * width);
    for (std::size_t i = 0; i < 4 * width; ++i) v[i] = static_cast<double>(table[i]) + static_cast<double>(scale_shift[run * 4 * width + i]);
    for (std::size_t i = 0; i < width; ++i) v[4 * width + i] = static_cast<double>(table[4 * width + i]) + static_cast<double>(gate[run * width + i]);
    return v;
  };
  // the video stream's tokens fall into runs of equal timestep, each with its own vectors: one run of every token unless the data says otherwise
  std::vector<std::uint32_t> run_rows = data.video.runs;
  if (run_rows.empty()) run_rows.push_back(static_cast<std::uint32_t>(Tv));
  std::vector<Vec> vv;  // the video stream's vectors of each run
  for (std::size_t r = 0; r < run_rows.size(); ++r) vv.push_back(vectors(Stream::Video, data.v_scale_shift, data.v_gate, Dv, r));
  const Vec av = vectors(Stream::Audio, data.a_scale_shift, data.a_gate, Da, 0);
  const auto row = [](const Vec& v, std::size_t index, std::size_t width) { return slice(v, index * width, width); };
  // rms_norm(x) * (1 + scale) + shift over the video tokens, each run's rows with that run's scale and shift
  const auto modulate_video = [&](const Vec& x, std::size_t scale_slot, std::size_t shift_slot) {
    Vec y;
    y.reserve(x.size());
    std::size_t first = 0;
    for (std::size_t r = 0; r < run_rows.size(); ++r) {
      const Vec part = modulate_ref(slice(x, first * Dv, run_rows[r] * Dv), run_rows[r], Dv, eps, row(vv[r], scale_slot, Dv), row(vv[r], shift_slot, Dv));
      y.insert(y.end(), part.begin(), part.end());
      first += run_rows[r];
    }
    return y;
  };
  // x + update * gate over the video tokens, each run's rows with that run's gate
  const auto add_gated_video = [&](Vec x, const Vec& update) {
    std::size_t first = 0;
    for (std::size_t r = 0; r < run_rows.size(); ++r) {
      const Vec gate = row(vv[r], kCrossGate, Dv);
      for (std::size_t t = first; t < first + run_rows[r]; ++t) {
        for (std::size_t c = 0; c < Dv; ++c) x[t * Dv + c] += update[t * Dv + c] * gate[c];
      }
      first += run_rows[r];
    }
    return x;
  };

  CrossRef out;
  // v2a: audio queries, video keys and values
  out.audio_in_v2a = modulate_ref(audio_x, Ta, Da, eps, row(av, kCrossScaleV2a, Da), row(av, kCrossShiftV2a, Da));
  Vec video_for_v2a = video_x;
  out.video_in_v2a = modulate_video(video_for_v2a, kCrossScaleV2a, kCrossShiftV2a);
  if (order == Order::VideoUpdatesFirst) {
    // the wrong order: a2v first (from the states as they stand), added to the video, and v2a reads the updated video
    const Vec video_in = modulate_video(video_x, kCrossScaleA2v, kCrossShiftA2v);
    const Vec audio_in = modulate_ref(audio_x, Ta, Da, eps, row(av, kCrossScaleA2v, Da), row(av, kCrossShiftA2v, Da));
    const Vec first = cross_attention_ref(w, CrossDirection::AudioToVideo, shape.cross, video_in, Tv, audio_in, Ta, data.v_cos, data.v_sin, data.a_cos, data.a_sin);
    video_for_v2a = add_gated_video(video_x, first);
    out.video_in_v2a = modulate_video(video_for_v2a, kCrossScaleV2a, kCrossShiftV2a);
  }
  out.v2a = cross_attention_ref(w, CrossDirection::VideoToAudio, shape.cross, out.audio_in_v2a, Ta, out.video_in_v2a, Tv, data.a_cos, data.a_sin, data.v_cos,
                                data.v_sin);

  // a2v: video queries, audio keys and values
  out.video_in_a2v = modulate_video(video_x, kCrossScaleA2v, kCrossShiftA2v);
  out.audio_in_a2v = modulate_ref(audio_x, Ta, Da, eps, row(av, kCrossScaleA2v, Da), row(av, kCrossShiftA2v, Da));
  out.a2v = cross_attention_ref(w, CrossDirection::AudioToVideo, shape.cross, out.video_in_a2v, Tv, out.audio_in_a2v, Ta, data.v_cos, data.v_sin, data.a_cos,
                                data.a_sin);

  // the updates, each with its own stream's gate (the video's, run by run)
  out.video_x3 = add_gated_video(video_x, out.a2v);
  out.audio_x3 = audio_x;
  const Vec audio_gate = row(av, kCrossGate, Da);
  for (std::size_t t = 0; t < Ta; ++t) {
    for (std::size_t c = 0; c < Da; ++c) out.audio_x3[t * Da + c] += out.v2a[t * Da + c] * audio_gate[c];
  }
  return out;
}

const std::vector<float>& stage_of(const std::vector<BlockStage>& stages, const std::string& name) {
  for (const BlockStage& s : stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the block reported no stage '" + name + "'");
}

std::vector<std::string> stage_names(const std::vector<BlockStage>& stages) {
  std::vector<std::string> names;
  for (const BlockStage& s : stages) names.push_back(s.name);
  return names;
}

// Every stage name of an attention with the given tag: q_proj ... a.
std::vector<std::string> attention_stage_names(const std::string& tag, bool rotated) {
  std::vector<std::string> names = {"q_proj", "k_proj", "v_proj", "gate_logits", "qn", "kn"};
  if (rotated) {
    names.push_back("qr");
    names.push_back("kr");
  }
  for (const char* n : {"probs", "core", "a"}) names.push_back(n);
  for (std::string& n : names) n += tag;
  return names;
}

// Every stage a joint block reports for a stream, in order. `query_direction` is the direction the stream holds the queries of.
std::vector<std::string> expected_stages(CrossDirection query_direction) {
  std::vector<std::string> names = {"n1", "q_proj1", "k_proj1", "v_proj1", "gate_logits1", "qn1", "kn1", "qr1", "kr1", "probs1", "core1", "a1", "x1", "ctx_mod", "n2",
                                    "q_proj2", "k_proj2", "v_proj2", "gate_logits2", "qn2", "kn2", "probs2", "core2", "a2", "x2"};
  const bool a2v = query_direction == CrossDirection::AudioToVideo;
  // v2a is computed first, then a2v: the video stream (a2v's queries) reports its own two norms, then the attention; the audio
  // stream (v2a's queries) reports its norm and the attention of v2a, then its a2v norm
  if (a2v) {
    names.push_back("ca_in_v2a");
    names.push_back("ca_in_a2v");
    for (const std::string& n : attention_stage_names("_a2v", true)) names.push_back(n);
  } else {
    names.push_back("ca_in_v2a");
    for (const std::string& n : attention_stage_names("_v2a", true)) names.push_back(n);
    names.push_back("ca_in_a2v");
  }
  for (const char* n : {"x3", "nf", "h1", "f", "out"}) names.push_back(n);
  return names;
}

constexpr double kF32Bound = 2e-5;

// Builds the joint block of `shape` from the given weights.
Result<Ltx25JointBlock> make_block(host::Context& ctx, const JointShape& shape, DType act, RandomBlock& video, RandomBlock& audio, RandomCross& cross) {
  return Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, act, video, audio, cross);
}

}  // namespace

// ============================================================================================================ the block

ZT_TEST(ltx25_joint, the_cross_phase_matches_an_independent_float64_computation) {
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 7, false), audio_weights(shape.audio, 8, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 9);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);

  const JointData data = make_joint(shape, 6, 5, 3, 4, 11);
  Result<JointBlockResult> run = block.value().run(data.view(), true);
  ZT_REQUIRE_OK(run);
  const JointBlockResult& result = run.value();

  // every stage each stream reports, in the documented order
  ZT_CHECK(stage_names(result.video_stages) == expected_stages(CrossDirection::AudioToVideo));
  ZT_CHECK(stage_names(result.audio_stages) == expected_stages(CrossDirection::VideoToAudio));

  // the cross phase from the streams as the block itself reports them after the text cross-attention
  const Vec video_x2 = widen(stage_of(result.video_stages, "x2")), audio_x2 = widen(stage_of(result.audio_stages, "x2"));
  const CrossRef ref = cross_phase_ref(cross_weights, shape, data, video_x2, audio_x2);
  struct Judged {
    const char* what;
    const std::vector<float>* got;
    const Vec* want;
  };
  const Judged judged[] = {
      {"video ca_in_v2a", &stage_of(result.video_stages, "ca_in_v2a"), &ref.video_in_v2a},
      {"audio ca_in_v2a", &stage_of(result.audio_stages, "ca_in_v2a"), &ref.audio_in_v2a},
      {"video ca_in_a2v", &stage_of(result.video_stages, "ca_in_a2v"), &ref.video_in_a2v},
      {"audio ca_in_a2v", &stage_of(result.audio_stages, "ca_in_a2v"), &ref.audio_in_a2v},
      {"a2v attention output", &stage_of(result.video_stages, "a_a2v"), &ref.a2v},
      {"v2a attention output", &stage_of(result.audio_stages, "a_v2a"), &ref.v2a},
      {"video after the cross phase", &stage_of(result.video_stages, "x3"), &ref.video_x3},
      {"audio after the cross phase", &stage_of(result.audio_stages, "x3"), &ref.audio_x3},
  };
  double worst = 0.0;
  for (const Judged& j : judged) {
    const double error = rel_l2(*j.got, *j.want);
    worst = std::max(worst, error);
    if (!(error <= kF32Bound)) zt::record_failure(__FILE__, __LINE__, strf("%s: relative error %.3g against the float64 cross phase", j.what, error));
  }
  std::printf("  float32 cross phase against the float64 reference: worst stage relative L2 error %.3e\n", worst);

  // the cross phase did something to both streams
  ZT_CHECK(rel_l2(ref.video_x3, video_x2) > 1e-3);
  ZT_CHECK(rel_l2(ref.audio_x3, audio_x2) > 1e-3);

  // the order matters, and the test can tell: if a2v had been added to the video before v2a read it, the audio would come out
  // differently by far more than the bound
  const CrossRef wrong = cross_phase_ref(cross_weights, shape, data, video_x2, audio_x2, Order::VideoUpdatesFirst);
  const double order_effect = rel_l2(wrong.audio_x3, ref.audio_x3);
  std::printf("  the wrong order (a2v added before v2a reads the video) would move the audio by %.3e\n", order_effect);
  ZT_CHECK(order_effect > 50.0 * kF32Bound);
  ZT_CHECK(rel_l2(stage_of(result.audio_stages, "x3"), wrong.audio_x3) > 50.0 * kF32Bound);

  // the blocks' outputs: the feed-forward comes after the cross phase and the stream's output is the last stage
  ZT_CHECK(same_bits(result.video, result.video_stages.back().values));
  ZT_CHECK(same_bits(result.audio, result.audio_stages.back().values));

  // a second run on the same block gives the same answer: nothing is left behind
  Result<JointBlockResult> again = block.value().run(data.view(), false);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(same_bits(again.value().video, result.video));
  ZT_CHECK(same_bits(again.value().audio, result.audio));
  ZT_CHECK(again.value().video_stages.empty() && again.value().audio_stages.empty());
}

ZT_TEST(ltx25_joint, the_streams_may_have_any_token_counts_including_one) {
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 17, false), audio_weights(shape.audio, 18, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 19);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);
  for (const auto& [video_tokens, audio_tokens] : {std::pair<std::uint32_t, std::uint32_t>{1, 1}, {7, 2}, {2, 9}, {12, 12}}) {
    const JointData data = make_joint(shape, video_tokens, audio_tokens, 2, 3, 100 + video_tokens * 16 + audio_tokens);
    Result<JointBlockResult> run = block.value().run(data.view(), true);
    ZT_REQUIRE_OK(run);
    const CrossRef ref = cross_phase_ref(cross_weights, shape, data, widen(stage_of(run.value().video_stages, "x2")), widen(stage_of(run.value().audio_stages, "x2")));
    const double video_error = rel_l2(stage_of(run.value().video_stages, "x3"), ref.video_x3);
    const double audio_error = rel_l2(stage_of(run.value().audio_stages, "x3"), ref.audio_x3);
    std::printf("  %u video tokens, %u audio tokens: relative L2 error video %.3e, audio %.3e\n", video_tokens, audio_tokens, video_error, audio_error);
    if (!(video_error <= kF32Bound && audio_error <= kF32Bound)) {
      zt::record_failure(__FILE__, __LINE__, strf("%u video tokens, %u audio tokens: relative error video %.3g, audio %.3g", video_tokens, audio_tokens, video_error, audio_error));
    }
  }
}

namespace {

// The cross phase's stages of one joint block run against the float64 reference: the worst relative L2 error over them, every stage over the bound a failure.
double judge_cross_phase(const JointBlockResult& result, const CrossRef& ref, const std::string& label) {
  struct Judged {
    const char* what;
    const std::vector<float>* got;
    const Vec* want;
  };
  const Judged judged[] = {
      {"video ca_in_v2a", &stage_of(result.video_stages, "ca_in_v2a"), &ref.video_in_v2a},
      {"audio ca_in_v2a", &stage_of(result.audio_stages, "ca_in_v2a"), &ref.audio_in_v2a},
      {"video ca_in_a2v", &stage_of(result.video_stages, "ca_in_a2v"), &ref.video_in_a2v},
      {"audio ca_in_a2v", &stage_of(result.audio_stages, "ca_in_a2v"), &ref.audio_in_a2v},
      {"a2v attention output", &stage_of(result.video_stages, "a_a2v"), &ref.a2v},
      {"v2a attention output", &stage_of(result.audio_stages, "a_v2a"), &ref.v2a},
      {"video after the cross phase", &stage_of(result.video_stages, "x3"), &ref.video_x3},
      {"audio after the cross phase", &stage_of(result.audio_stages, "x3"), &ref.audio_x3},
  };
  double worst = 0.0;
  for (const Judged& j : judged) {
    const double error = rel_l2(*j.got, *j.want);
    worst = std::max(worst, error);
    if (!(error <= kF32Bound)) zt::record_failure(__FILE__, __LINE__, strf("%s, %s: relative error %.3g against the float64 cross phase", label.c_str(), j.what, error));
  }
  return worst;
}

// The data of a video stream cut into runs, as the one run of its first: the first run's main and cross vectors alone, no run_rows.
JointData as_single_run_of_the_first(const JointShape& shape, JointData d) {
  d.video.runs.clear();
  d.video.mod.resize(9ULL * shape.video.dim);
  d.v_scale_shift.resize(4ULL * shape.video.dim);
  d.v_gate.resize(shape.video.dim);
  return d;
}

}  // namespace

ZT_TEST(ltx25_held, video_tokens_in_runs_of_their_own_timestep_are_modulated_and_gated_run_by_run) {
  // The video stream's tokens may fall into runs that follow different timesteps (image conditioning: a held first latent frame is a run of its own, at
  // timestep 0). The block takes the stream's main AdaLN and its two cross AdaLN outputs once for each run; every run's rows are modulated and gated by
  // that run's own vectors, in both directions, and the audio stream (whose keys and values the video queries read, and whose queries read the video's
  // modulated rows) sees the mixture. The result is the float64 cross phase with the vectors chosen row by row.
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 37, false), audio_weights(shape.audio, 38, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 39);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);

  const JointData plain = make_joint(shape, 7, 5, 3, 4, 41);
  Result<JointBlockResult> one_run = block.value().run(plain.view(), true);
  ZT_REQUIRE_OK(one_run);
  const std::vector<std::vector<std::uint32_t>> cuts = {{2, 5}, {1, 6}, {6, 1}, {3, 2, 2}, {1, 1, 1, 1, 3}, {7}};
  for (const std::vector<std::uint32_t>& cut : cuts) {
    const JointData data = with_video_runs(shape, plain, cut, 43 + cut.size());
    Result<JointBlockResult> run = block.value().run(data.view(), true);
    ZT_REQUIRE_OK(run);
    const JointBlockResult& result = run.value();
    ZT_CHECK(stage_names(result.video_stages) == expected_stages(CrossDirection::AudioToVideo));
    ZT_CHECK(stage_names(result.audio_stages) == expected_stages(CrossDirection::VideoToAudio));
    const Vec video_x2 = widen(stage_of(result.video_stages, "x2")), audio_x2 = widen(stage_of(result.audio_stages, "x2"));
    const CrossRef ref = cross_phase_ref(cross_weights, shape, data, video_x2, audio_x2);
    std::string label;
    for (const std::uint32_t rows : cut) label += (label.empty() ? "" : "+") + std::to_string(rows);
    label = "runs " + label;
    const double worst = judge_cross_phase(result, ref, label);
    std::printf("  %-18s the cross phase against the float64 reference, worst stage relative L2 error %.3e\n", label.c_str(), worst);

    // the runs are not a relabelling: the pass with every run given the first run's vectors is a different pass (unless there is one run)
    if (cut.size() > 1) {
      Result<JointBlockResult> repeated = block.value().run(with_runs_repeating_the_first(shape, data).view(), true);
      ZT_REQUIRE_OK(repeated);
      ZT_CHECK(rel_l2(stage_of(result.video_stages, "x3"), widen(stage_of(repeated.value().video_stages, "x3"))) > 1e-3);
      ZT_CHECK(rel_l2(stage_of(result.audio_stages, "x3"), widen(stage_of(repeated.value().audio_stages, "x3"))) > 1e-3);
    }
  }

  // the runs only relabel when they all follow the same conditioning: that pass is the single-run pass bit for bit, however the tokens are cut
  for (const std::vector<std::uint32_t>& cut : std::vector<std::vector<std::uint32_t>>{{3, 2, 2}, {1, 6}, {6, 1}, {2, 5}, {1, 1, 1, 1, 1, 1, 1}}) {
    const JointData repeated = with_runs_repeating_the_first(shape, with_video_runs(shape, plain, cut, 47));
    Result<JointBlockResult> cut_run = block.value().run(repeated.view(), false);
    ZT_REQUIRE_OK(cut_run);
    Result<JointBlockResult> alone = block.value().run(as_single_run_of_the_first(shape, repeated).view(), false);
    ZT_REQUIRE_OK(alone);
    ZT_CHECK(same_bits(cut_run.value().video, alone.value().video));
    ZT_CHECK(same_bits(cut_run.value().audio, alone.value().audio));
  }
}

ZT_TEST(ltx25_held, a_joint_block_says_why_when_the_runs_of_a_stream_do_not_fit_its_inputs) {
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 51, false), audio_weights(shape.audio, 52, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 53);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);
  const JointData plain = make_joint(shape, 7, 5, 3, 4, 55);
  const JointData runs = with_video_runs(shape, plain, {2, 5}, 57);
  ZT_REQUIRE_OK(block.value().run(runs.view(), false));

  // the cross vectors of one run for a stream cut into two: the sizes name the stream and the input
  {
    JointData bad = runs;
    bad.v_scale_shift.resize(4ULL * shape.video.dim);
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::InvalidArgument, "'scale_shift'");
    bad = runs;
    bad.v_gate.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::InvalidArgument, "'gate'");
    bad = runs;
    bad.video.mod.resize(9ULL * shape.video.dim);
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::InvalidArgument, "video stream");
  }
  // runs that do not add up to the tokens, an empty run, and more runs than the block takes
  {
    JointData bad = runs;
    bad.video.runs = {2, 4};
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::InvalidArgument, "add up");
    bad.video.runs = {0, 2, 5};
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::InvalidArgument, "no tokens");
    const std::vector<std::uint32_t> many(kMaxModulationRuns + 1, 1);
    bad = with_video_runs(shape, make_joint(shape, kMaxModulationRuns + 1, 5, 3, 4, 59), many, 61);
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::Unsupported, "at most");
  }
  // the audio stream is one run: two are refused, naming the stream
  {
    JointData bad = plain;
    Lcg rng(63);
    bad.audio.runs = {2, 3};
    bad.audio.mod = random_floats(rng, 2ULL * 9 * shape.audio.dim, 0.4);
    ZT_CHECK_ERR_MSG(block.value().run(bad.view(), false), Errc::Unsupported, "audio stream");
  }
  // none of it left the block unable to run the good pass
  ZT_REQUIRE_OK(block.value().run(runs.view(), false));
}

ZT_TEST(ltx25_joint, a_closed_cross_gate_leaves_each_stream_as_the_single_stream_block_made_it) {
  // With both gates closed (the table's gate row plus the conditioning is exactly zero) the cross phase adds nothing, and each stream
  // must come out bit for bit as the single-stream block, run on its own with the same weights and inputs, makes it: the joint block
  // runs the same operations in the same order, the cross attention between them changes the streams only through its gate.
  const JointShape shape = small_shape();
  for (const DType act : {DType::F32, DType::BF16}) {
    RandomBlock video_weights(shape.video, 27, false), audio_weights(shape.audio, 28, true);
    RandomCross cross_weights(shape.video, shape.audio, shape.cross, 29);
    host::Context ctx = plugin_context();
    Result<Ltx25JointBlock> joint = make_block(ctx, shape, act, video_weights, audio_weights, cross_weights);
    ZT_REQUIRE_OK(joint);
    Result<Ltx25Block> video_block = Ltx25Block::create(ctx, shape.video, act, video_weights);
    ZT_REQUIRE_OK(video_block);
    Result<Ltx25Block> audio_block = Ltx25Block::create(ctx, shape.audio, act, audio_weights);
    ZT_REQUIRE_OK(audio_block);

    JointData data = make_joint(shape, 6, 5, 3, 4, 31);
    const std::vector<float>& video_table = cross_weights.table_of(Stream::Video);
    const std::vector<float>& audio_table = cross_weights.table_of(Stream::Audio);
    for (std::size_t i = 0; i < data.v_gate.size(); ++i) data.v_gate[i] = -video_table[4 * shape.video.dim + i];
    for (std::size_t i = 0; i < data.a_gate.size(); ++i) data.a_gate[i] = -audio_table[4 * shape.audio.dim + i];

    Result<JointBlockResult> closed = joint.value().run(data.view(), false);
    ZT_REQUIRE_OK(closed);
    Result<BlockResult> video_alone = video_block.value().run(data.video.view(), false);
    ZT_REQUIRE_OK(video_alone);
    Result<BlockResult> audio_alone = audio_block.value().run(data.audio.view(), false);
    ZT_REQUIRE_OK(audio_alone);
    ZT_CHECK(same_bits(closed.value().video, video_alone.value().x));
    ZT_CHECK(same_bits(closed.value().audio, audio_alone.value().x));

    // and with the gates open the streams are not the single-stream blocks' (the closed gate was the only reason they were)
    JointData open = data;
    open.v_gate = make_joint(shape, 6, 5, 3, 4, 33).v_gate;
    open.a_gate = make_joint(shape, 6, 5, 3, 4, 33).a_gate;
    Result<JointBlockResult> opened = joint.value().run(open.view(), false);
    ZT_REQUIRE_OK(opened);
    ZT_CHECK(rel_l2(opened.value().video, widen(video_alone.value().x)) > 1e-3);
    ZT_CHECK(rel_l2(opened.value().audio, widen(audio_alone.value().x)) > 1e-3);
    std::printf("  %s: a closed cross gate is the single-stream block bit for bit (video %zu values, audio %zu)\n", act == DType::F32 ? "float32" : "bfloat16",
                closed.value().video.size(), closed.value().audio.size());
  }
}

ZT_TEST(ltx25_joint, each_stream_is_modulated_by_its_own_conditioning_and_gated_by_its_own_gate) {
  // Perturb one stream's cross conditioning and see exactly what moves: the other stream's modulated norms of the same direction
  // are untouched (they come from the other stream's own vectors), and the other stream's update moves only through the attention
  // that reads this stream.
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 37, false), audio_weights(shape.audio, 38, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 39);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);

  const JointData base = make_joint(shape, 5, 4, 3, 2, 41);
  Result<JointBlockResult> reference = block.value().run(base.view(), true);
  ZT_REQUIRE_OK(reference);

  const auto moved = [](const std::vector<float>& a, const std::vector<float>& b) { return !same_bits(a, b); };

  // the audio stream's scale/shift rows: the audio's modulated norms change, the video's do not; both streams' updates change
  {
    JointData d = base;
    for (float& v : d.a_scale_shift) v += 0.25F;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "ca_in_v2a"), stage_of(reference.value().audio_stages, "ca_in_v2a")));
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "ca_in_a2v"), stage_of(reference.value().audio_stages, "ca_in_a2v")));
    ZT_CHECK(!moved(stage_of(run.value().video_stages, "ca_in_v2a"), stage_of(reference.value().video_stages, "ca_in_v2a")));
    ZT_CHECK(!moved(stage_of(run.value().video_stages, "ca_in_a2v"), stage_of(reference.value().video_stages, "ca_in_a2v")));
    ZT_CHECK(moved(stage_of(run.value().video_stages, "a_a2v"), stage_of(reference.value().video_stages, "a_a2v")));
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "a_v2a"), stage_of(reference.value().audio_stages, "a_v2a")));
  }
  // the video stream's scale/shift rows: the mirror image
  {
    JointData d = base;
    for (float& v : d.v_scale_shift) v += 0.25F;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(moved(stage_of(run.value().video_stages, "ca_in_v2a"), stage_of(reference.value().video_stages, "ca_in_v2a")));
    ZT_CHECK(moved(stage_of(run.value().video_stages, "ca_in_a2v"), stage_of(reference.value().video_stages, "ca_in_a2v")));
    ZT_CHECK(!moved(stage_of(run.value().audio_stages, "ca_in_v2a"), stage_of(reference.value().audio_stages, "ca_in_v2a")));
    ZT_CHECK(!moved(stage_of(run.value().audio_stages, "ca_in_a2v"), stage_of(reference.value().audio_stages, "ca_in_a2v")));
  }
  // the video stream's gate scales the a2v update of the video and nothing else: the audio's attention output is untouched and the
  // audio after the cross phase too (its own gate is the audio's), while the video after the cross phase moves
  {
    JointData d = base;
    for (float& v : d.v_gate) v += 0.5F;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(!moved(stage_of(run.value().audio_stages, "a_v2a"), stage_of(reference.value().audio_stages, "a_v2a")));
    ZT_CHECK(!moved(stage_of(run.value().audio_stages, "x3"), stage_of(reference.value().audio_stages, "x3")));
    ZT_CHECK(!moved(stage_of(run.value().video_stages, "a_a2v"), stage_of(reference.value().video_stages, "a_a2v")));
    ZT_CHECK(moved(stage_of(run.value().video_stages, "x3"), stage_of(reference.value().video_stages, "x3")));
  }
  // the audio stream's gate: the mirror image
  {
    JointData d = base;
    for (float& v : d.a_gate) v += 0.5F;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(!moved(stage_of(run.value().video_stages, "x3"), stage_of(reference.value().video_stages, "x3")));
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "x3"), stage_of(reference.value().audio_stages, "x3")));
  }
  // the cross position tables: the video's tables move the a2v queries and the v2a keys, so both attentions change; the audio's
  // tables the same, from the other side
  {
    JointData d = base;
    d.v_cos = make_joint(shape, 5, 4, 3, 2, 43).v_cos;
    d.v_sin = make_joint(shape, 5, 4, 3, 2, 43).v_sin;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(moved(stage_of(run.value().video_stages, "a_a2v"), stage_of(reference.value().video_stages, "a_a2v")));
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "a_v2a"), stage_of(reference.value().audio_stages, "a_v2a")));
  }
  {
    JointData d = base;
    d.a_cos = make_joint(shape, 5, 4, 3, 2, 45).a_cos;
    d.a_sin = make_joint(shape, 5, 4, 3, 2, 45).a_sin;
    Result<JointBlockResult> run = block.value().run(d.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(moved(stage_of(run.value().video_stages, "a_a2v"), stage_of(reference.value().video_stages, "a_a2v")));
    ZT_CHECK(moved(stage_of(run.value().audio_stages, "a_v2a"), stage_of(reference.value().audio_stages, "a_v2a")));
  }
}

ZT_TEST(ltx25_joint, bf16_activations_stay_close_and_are_really_bf16) {
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 47, false), audio_weights(shape.audio, 48, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 49);
  host::Context ctx = plugin_context();
  Result<Ltx25JointBlock> f32_block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(f32_block);
  Result<Ltx25JointBlock> bf16_block = make_block(ctx, shape, DType::BF16, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(bf16_block);
  ZT_CHECK(bf16_block.value().activation() == DType::BF16);

  const JointData data = make_joint(shape, 6, 5, 3, 4, 51);
  Result<JointBlockResult> f32_run = f32_block.value().run(data.view(), false);
  ZT_REQUIRE_OK(f32_run);
  Result<JointBlockResult> bf16_run = bf16_block.value().run(data.view(), true);
  ZT_REQUIRE_OK(bf16_run);

  const double video_error = rel_l2(bf16_run.value().video, widen(f32_run.value().video));
  const double audio_error = rel_l2(bf16_run.value().audio, widen(f32_run.value().audio));
  std::printf("  bfloat16 joint block against float32: relative L2 error video %.3e, audio %.3e\n", video_error, audio_error);
  ZT_CHECK(video_error <= 6e-2 && audio_error <= 6e-2);  // a rounded stream and rounded matrices, thirty operations deep
  ZT_CHECK(video_error > 1e-4 && audio_error > 1e-4);    // the bf16 path rounds: it is not the float32 one
  // every value of a bf16 stage is exactly representable in bf16 (the gate logits are float32 by design)
  for (const std::vector<BlockStage>* stages : {&bf16_run.value().video_stages, &bf16_run.value().audio_stages}) {
    for (const BlockStage& stage : *stages) {
      if (stage.name.rfind("gate_logits", 0) == 0) continue;
      for (const float v : stage.values) {
        if (bf16_to_f32(f32_to_bf16(v)) != v) {
          zt::record_failure(__FILE__, __LINE__, "stage " + stage.name + " holds a value that is not a bfloat16");
          break;
        }
      }
    }
  }
}

ZT_TEST(ltx25_joint, a_joint_block_that_cannot_be_built_or_run_says_why) {
  const JointShape shape = small_shape();
  RandomBlock video_weights(shape.video, 57, false), audio_weights(shape.audio, 58, true);
  RandomCross cross_weights(shape.video, shape.audio, shape.cross, 59);
  host::Context ctx = plugin_context();

  // dimensions and types
  ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, DType::F16, video_weights, audio_weights, cross_weights),
                   Errc::Unsupported, "F16");
  {
    CrossDims c = shape.cross;
    c.heads = 0;
    ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, shape.video, shape.audio, c, DType::F32, video_weights, audio_weights, cross_weights), Errc::InvalidArgument,
                     "at least one head");
  }
  {
    CrossDims c = shape.cross;
    c.head_dim = 7;
    ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, shape.video, shape.audio, c, DType::F32, video_weights, audio_weights, cross_weights), Errc::InvalidArgument,
                     "head_dim");
  }
  {
    CrossDims c = shape.cross;
    c.norm_eps = -1.0F;
    ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, shape.video, shape.audio, c, DType::F32, video_weights, audio_weights, cross_weights), Errc::InvalidArgument,
                     "norm_eps");
  }
  {
    // a stream's own block shape that the single-stream block refuses is refused with the stream named
    BlockDims v = shape.video;
    v.context_dim = 24;
    ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, v, shape.audio, shape.cross, DType::F32, video_weights, audio_weights, cross_weights), Errc::Unsupported,
                     "video stream");
  }
  {
    BlockDims a = shape.audio;
    a.heads = 0;
    ZT_CHECK_ERR_MSG(Ltx25JointBlock::create(ctx, shape.video, a, shape.cross, DType::F32, video_weights, audio_weights, cross_weights), Errc::InvalidArgument,
                     "audio stream");
  }

  // weights that do not fit, each naming its layer, vector or table
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 61);
    w.edit_direction = CrossDirection::AudioToVideo;
    w.edit_slot = CrossLinearSlot::Query;
    w.edit_linear = [](LinearWeights& l) { l.out_features += 1; };
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "audio_to_video_attn.to_q");
  }
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 62);
    w.edit_direction = CrossDirection::VideoToAudio;
    w.edit_slot = CrossLinearSlot::Key;
    w.edit_linear = [](LinearWeights& l) { l.weight.pop_back(); };
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "video_to_audio_attn.to_k");
  }
  {
    // the key side of a2v reads the AUDIO stream: a key layer shaped for the video stream's width is refused
    RandomCross w(shape.video, shape.audio, shape.cross, 63);
    w.edit_direction = CrossDirection::AudioToVideo;
    w.edit_slot = CrossLinearSlot::Value;
    w.edit_linear = [](LinearWeights& l) {
      l.in_features = 48;
      l.weight.assign(static_cast<std::size_t>(l.out_features) * 48, 0.0F);
    };
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "audio_to_video_attn.to_v");
  }
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 64);
    w.edit_direction = CrossDirection::AudioToVideo;
    w.edit_slot = CrossLinearSlot::Gate;
    w.edit_linear = [](LinearWeights& l) { l.bias.pop_back(); };
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "to_gate_logits");
  }
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 65);
    w.edit_direction = CrossDirection::VideoToAudio;
    w.edit_vector_slot = CrossVectorSlot::KeyNorm;
    w.edit_vector = [](std::vector<float>& v) { v.pop_back(); };
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "video_to_audio_attn.k_norm.weight");
  }
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 66);
    w.edit_table_stream = Stream::Video;
    w.edit_table = [](std::vector<float>& t) { t.resize(4 * 48); };  // the gate row is missing
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::InvalidArgument, "scale_shift_table_a2v_ca_video");
  }
  {
    RandomCross w(shape.video, shape.audio, shape.cross, 67);
    w.fail_table = true;
    ZT_CHECK_ERR_MSG(make_block(ctx, shape, DType::F32, video_weights, audio_weights, w), Errc::NotFound, "scale_shift_table_a2v_ca_video");
  }

  // inputs
  Result<Ltx25JointBlock> block = make_block(ctx, shape, DType::F32, video_weights, audio_weights, cross_weights);
  ZT_REQUIRE_OK(block);
  const JointData good = make_joint(shape, 4, 3, 2, 2, 71);
  ZT_REQUIRE_OK(block.value().run(good.view(), false));
  {
    JointData in = good;
    in.video.x.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "video stream");
    in = good;
    in.audio.mod.push_back(0.0F);
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "audio stream");
  }
  {
    JointData in = good;
    in.v_gate.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "video stream's cross input 'gate'");
    in = good;
    in.a_scale_shift.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "audio stream's cross input 'scale_shift'");
    in = good;
    in.v_cos.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'cos'");
    in = good;
    in.a_sin.push_back(0.0F);
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'sin'");
  }
  {
    // the cross tables follow the stream's token count: tables for another count are refused
    JointData in = good;
    const JointData other = make_joint(shape, 5, 3, 2, 2, 73);
    in.v_cos = other.v_cos;
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'cos'");
  }
  {
    // the audio stream's tokens are one run: more than one run with its own timestep is not run jointly, and says so
    // (the video stream's runs are judged by a_joint_block_says_why_when_the_runs_of_a_stream_do_not_fit_its_inputs)
    const std::uint32_t runs[] = {2, 2};
    JointData in = good;
    JointBlockInputs view = in.view();
    view.audio.run_rows = runs;
    ZT_CHECK_ERR_MSG(block.value().run(view, false), Errc::Unsupported, "one run of tokens for the audio stream");
  }
  // a refused run leaves the block as it was
  Result<JointBlockResult> before = block.value().run(good.view(), false);
  ZT_REQUIRE_OK(before);
  Result<JointBlockResult> after = block.value().run(good.view(), false);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(same_bits(before.value().video, after.value().video));
}

// ============================================================================================================ the model

namespace {

constexpr std::uint32_t kLayers = 2;

ModelDims small_video_model(const JointShape& s) {
  ModelDims m;
  m.block = s.video;
  m.layers = kLayers;
  m.in_channels = 6;
  m.out_channels = 5;
  m.timestep_channels = 16;
  m.timestep_scale = 1000.0F;
  m.rope_theta = 10000.0;
  m.rope_max_pos = {20, 2048, 2048};
  m.rope_middle_grid = true;
  m.rope_axes = 3;
  return m;
}

ModelDims small_audio_model(const JointShape& s) {
  ModelDims m;
  m.block = s.audio;
  m.layers = kLayers;
  m.in_channels = 4;
  m.out_channels = 3;
  m.timestep_channels = 16;
  m.timestep_scale = 1000.0F;
  m.rope_theta = 10000.0;
  m.rope_max_pos = {20, 0, 0};
  m.rope_middle_grid = true;
  m.rope_axes = 1;
  return m;
}

JointDims small_joint() {
  const JointShape s = small_shape();
  JointDims d;
  d.video = small_video_model(s);
  d.audio = small_audio_model(s);
  d.cross = s.cross;
  d.cross_gate_timestep_scale = 500.0F;  // not the main heads' 1000: a gate head fed the wrong multiplier is seen
  d.cross_max_pos = 12;                  // not the streams' 20
  return d;
}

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

LinearWeights random_dense(Lcg& rng, Shape s, double scale) {
  LinearWeights w;
  w.out_features = s.out;
  w.in_features = s.in;
  w.rotation_group = 0;
  w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, scale / std::sqrt(static_cast<double>(s.in)));
  w.bias = random_floats(rng, s.out, 0.1);
  return w;
}

// One stream's model weights: the head layers, the output table, and a block per index (the same weights for the same index).
class RandomStream final : public ModelWeightSource {
 public:
  // `int8`: the blocks' layers that rotate are stored as int8 rows (Int8Block), so a reload can decode them on the device.
  RandomStream(const ModelDims& m, std::uint64_t seed, bool ff_bias, bool int8 = false, const RowStyle& style = {})
      : dims_(m), seed_(seed), ff_bias_(ff_bias), int8_(int8), style_(style) {
    Lcg rng(seed ^ 0x5eedULL);
    for (std::size_t i = 0; i < kHeadLinearCount; ++i) head_[i] = random_dense(rng, head_shape(static_cast<HeadLinear>(i), m), 1.2);
    table_ = random_floats(rng, 2ULL * m.block.dim, 0.3);
  }
  Result<LinearWeights> head_linear(HeadLinear slot) override { return head_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> output_table() override { return table_; }
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override {
    requested.push_back(index);
    if (index == fail_block) {
      const Errc code = fail_code;
      if (fail_once) fail_block = 0xFFFFFFFFU;
      return make_error(code, "synthetic block failure");
    }
    if (int8_) return std::unique_ptr<BlockWeightSource>(std::make_unique<Int8Block>(dims_.block, seed_ * 1009 + index, ff_bias_, style_));
    return std::unique_ptr<BlockWeightSource>(std::make_unique<RandomBlock>(dims_.block, seed_ * 1009 + index, ff_bias_, style_));
  }
  std::vector<std::uint32_t> requested;
  std::uint32_t fail_block{0xFFFFFFFFU};
  Errc fail_code{Errc::Io};  // what the failure of block `fail_block` is
  bool fail_once{false};     // it fails the first time the block is asked for, and the block reads after that

 private:
  ModelDims dims_;
  std::uint64_t seed_;
  bool ff_bias_;
  bool int8_;
  RowStyle style_;
  std::array<LinearWeights, kHeadLinearCount> head_;
  std::vector<float> table_;
};

// The whole joint model's weights.
class RandomJoint final : public JointModelWeightSource {
 public:
  RandomJoint(const JointDims& d, std::uint64_t seed, bool int8 = false, const RowStyle& style = {})
      : dims_(d), seed_(seed), int8_(int8), style_(style), video_(d.video, seed ^ 0x11, false, int8, style), audio_(d.audio, seed ^ 0x22, true, int8, style) {
    Lcg rng(seed ^ 0xc055ULL);
    for (std::size_t i = 0; i < kCrossHeadLinearCount; ++i) {
      cross_head_[0][i] = random_dense(rng, cross_head_shape(static_cast<CrossHeadLinear>(i), d.video), 1.2);
      cross_head_[1][i] = random_dense(rng, cross_head_shape(static_cast<CrossHeadLinear>(i), d.audio), 1.2);
    }
  }
  ModelWeightSource& stream(Stream which) override { return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : audio_; }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override {
    LinearWeights w = cross_head_[which == Stream::Video ? 0 : 1][static_cast<std::size_t>(slot)];
    if (edit_head && edit_stream == which && edit_slot == slot) edit_head(w);
    return w;
  }
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override {
    requested_cross.push_back(index);
    hinted_at_request.push_back(hinted.size());
    if (index == fail_cross) return make_error(Errc::Io, "synthetic cross block failure");
    if (int8_) return std::unique_ptr<CrossWeightSource>(std::make_unique<Int8Cross>(dims_.video.block, dims_.audio.block, dims_.cross, cross_seed(index), style_));
    return std::unique_ptr<CrossWeightSource>(std::make_unique<RandomCross>(dims_.video.block, dims_.audio.block, dims_.cross, cross_seed(index), style_));
  }

  std::uint64_t cross_seed(std::uint32_t index) const { return seed_ * 7919 + index; }
  const LinearWeights& cross_head(Stream which, CrossHeadLinear slot) const { return cross_head_[which == Stream::Video ? 0 : 1][static_cast<std::size_t>(slot)]; }
  RandomStream& video() { return video_; }
  RandomStream& audio() { return audio_; }
  std::uint64_t video_seed() const { return seed_ ^ 0x11; }
  std::uint64_t audio_seed() const { return seed_ ^ 0x22; }

  Stream edit_stream{Stream::Video};
  CrossHeadLinear edit_slot{CrossHeadLinear::ScaleShiftEmbed1};
  void (*edit_head)(LinearWeights&){nullptr};
  std::uint32_t fail_cross{0xFFFFFFFFU};
  std::vector<std::uint32_t> requested_cross;
  // The blocks the model said it would want, in the order it said so, and how many it had said when each block's cross weights were asked for.
  void will_need_block(std::uint32_t index) override { hinted.push_back(index); }
  std::vector<std::uint32_t> hinted;
  std::vector<std::size_t> hinted_at_request;

 private:
  JointDims dims_;
  std::uint64_t seed_;
  bool int8_;
  RowStyle style_;
  RandomStream video_;
  RandomStream audio_;
  std::array<std::array<LinearWeights, kCrossHeadLinearCount>, 2> cross_head_;
};

struct ModelData {
  std::uint32_t video_tokens{0}, audio_tokens{0}, video_context{0}, audio_context{0};
  float video_sigma{0.0F}, audio_sigma{0.0F};
  std::vector<float> video_latent, video_positions, video_context_values, audio_latent, audio_positions, audio_context_values;
  std::vector<float> video_token_scale;  // ModelInputs::token_scale of the video stream: empty is every token at the stream's sigma

  JointInputs view() const {
    JointInputs in;
    in.video = ModelInputs{video_tokens, video_context, video_sigma, video_latent, video_positions, video_context_values, video_token_scale};
    in.audio = ModelInputs{audio_tokens, audio_context, audio_sigma, audio_latent, audio_positions, audio_context_values, {}};
    return in;
  }
};

// The audio stream's positions as the engine's patchifier forms them, [1, tokens, 2].
std::vector<float> audio_positions(std::uint32_t tokens) {
  std::vector<float> out(static_cast<std::size_t>(tokens) * 2);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    const std::int64_t start = std::max<std::int64_t>(0, 4LL * i - 3), end = 4LL * i + 1;
    out[2ULL * i] = static_cast<float>(start) * 160.0F / 16000.0F;
    out[2ULL * i + 1] = static_cast<float>(end) * 160.0F / 16000.0F;
  }
  return out;
}

ModelData make_model_data(const JointDims& d, float video_sigma, float audio_sigma, std::uint64_t seed, std::uint32_t frames = 2,
                          std::uint32_t audio_token_count = 5) {
  Lcg rng(seed);
  ModelData m;
  const std::uint32_t rows = 2, cols = 2;
  m.video_tokens = frames * rows * cols;
  m.audio_tokens = audio_token_count;
  m.video_context = 3;
  m.audio_context = 4;
  m.video_sigma = video_sigma;
  m.audio_sigma = audio_sigma;
  m.video_latent = random_floats(rng, static_cast<std::size_t>(m.video_tokens) * d.video.in_channels, 1.5);
  m.audio_latent = random_floats(rng, static_cast<std::size_t>(m.audio_tokens) * d.audio.in_channels, 1.5);
  m.video_context_values = random_floats(rng, static_cast<std::size_t>(m.video_context) * d.video.block.context_dim, 1.5);
  m.audio_context_values = random_floats(rng, static_cast<std::size_t>(m.audio_context) * d.audio.block.context_dim, 1.5);
  m.video_positions.resize(3ULL * m.video_tokens * 2);
  std::uint32_t t = 0;
  for (std::uint32_t f = 0; f < frames; ++f) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t c = 0; c < cols; ++c, ++t) {
        const float coordinate[3] = {static_cast<float>(f) * 8.0F, static_cast<float>(r) * 32.0F, static_cast<float>(c) * 32.0F};
        const float extent[3] = {8.0F, 32.0F, 32.0F};
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
          m.video_positions[(static_cast<std::size_t>(axis) * m.video_tokens + t) * 2] = coordinate[axis];
          m.video_positions[(static_cast<std::size_t>(axis) * m.video_tokens + t) * 2 + 1] = coordinate[axis] + extent[axis];
        }
      }
    }
  }
  m.audio_positions = audio_positions(m.audio_tokens);
  return m;
}

const std::vector<float>& model_stage(const JointResult& r, const std::string& name) {
  for (const ModelStage& s : r.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the joint model reported no stage '" + name + "'");
}

// The golden's stage names and order for `layers` blocks: each stream's conditioning, the cross conditioning, the eight stages of every
// block, and the heads.
std::vector<std::string> expected_model_stages(std::uint32_t layers) {
  std::vector<std::string> names;
  for (const char* prefix : {"v_", "a_"}) {
    for (const char* n : {"x0", "t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod", "cos", "sin", "cs_proj", "cs_h1", "cs_emb", "cs_mod", "cg_proj",
                          "cg_h1", "cg_emb", "cg_mod", "cross_cos", "cross_sin"}) {
      names.push_back(std::string(prefix) + n);
    }
  }
  for (std::uint32_t i = 0; i < layers; ++i) {
    for (const char* n : {"v_pre_cross", "a_pre_cross", "a2v_out", "v2a_out", "v_post_cross", "a_post_cross", "v_block", "a_block"}) names.push_back(strf("%s%02u", n, i));
  }
  for (const char* prefix : {"v_", "a_"}) {
    for (const char* n : {"out_shift", "out_scale", "out_norm", "velocity"}) names.push_back(std::string(prefix) + n);
  }
  return names;
}

// cos of timestep * f_i, then sin, f_i = exp(-ln(10000) * i / half).
Vec sinusoid64(double timestep, std::uint32_t width) {
  const std::uint32_t half = width / 2;
  Vec out(width);
  for (std::uint32_t i = 0; i < half; ++i) {
    const double f = std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
    out[i] = std::cos(timestep * f);
    out[half + i] = std::sin(timestep * f);
  }
  return out;
}

Vec silu64(const Vec& x) {
  Vec y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] / (1.0 + std::exp(-x[i]));
  return y;
}

// The split RoPE tables from their definition, indexed by the flat entry u of a token's axes * frequencies angles.
struct Rope64 {
  Vec cos, sin;
};

Rope64 rope64(const RopeSpec& s, std::span<const float> positions, std::uint32_t tokens) {
  const std::uint32_t axes = s.axes;
  const std::uint32_t total = s.dim / 2, frequencies = s.dim / (2 * axes), pad = total - axes * frequencies, per_head = total / s.heads;
  Rope64 out;
  out.cos.assign(static_cast<std::size_t>(s.heads) * tokens * per_head, 1.0);
  out.sin.assign(out.cos.size(), 0.0);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t p = pad; p < total; ++p) {
      const std::uint32_t u = p - pad, j = u / axes, axis = u % axes;
      const double lo = positions[(static_cast<std::size_t>(axis) * tokens + t) * 2];
      const double hi = positions[(static_cast<std::size_t>(axis) * tokens + t) * 2 + 1];
      const double where = s.middle_grid ? 0.5 * (lo + hi) : lo;
      const double fraction = where / static_cast<double>(s.max_pos[axis]);
      const double point = frequencies > 1 ? static_cast<double>(j) / static_cast<double>(frequencies - 1) : 0.0;
      const double frequency = std::pow(s.theta, point) * 3.141592653589793 / 2.0;
      const double angle = frequency * (2.0 * fraction - 1.0);
      const std::size_t at = (static_cast<std::size_t>(p / per_head) * tokens + t) * per_head + p % per_head;
      out.cos[at] = std::cos(angle);
      out.sin[at] = std::sin(angle);
    }
  }
  return out;
}

}  // namespace

ZT_TEST(ltx25_joint, the_cross_conditioning_follows_each_streams_own_noise_level_and_its_time_axis) {
  const JointDims dims = small_joint();
  RandomJoint weights(dims, 81);
  host::Context ctx = plugin_context();
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(model);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 83);
  Result<JointResult> run = model.value().run(data.view(), true);
  ZT_REQUIRE_OK(run);
  const JointResult& result = run.value();

  // the stages, in the golden's order and under its names
  std::vector<std::string> got;
  for (const ModelStage& s : result.stages) got.push_back(s.name);
  ZT_CHECK(got == expected_model_stages(kLayers));

  // each stream's two cross AdaLN heads against float64: a sinusoid of the stream's own sigma times the head's multiplier, two layers
  // with a SiLU between, a modulation layer after another SiLU
  struct StreamCase {
    const char* prefix;
    Stream stream;
    float sigma;
    const ModelDims* model;
  };
  const StreamCase cases[] = {{"v_", Stream::Video, data.video_sigma, &dims.video}, {"a_", Stream::Audio, data.audio_sigma, &dims.audio}};
  for (const StreamCase& c : cases) {
    const struct {
      const char* proj;
      const char* h1;
      const char* emb;
      const char* mod;
      CrossHeadLinear first, second, third;
      float multiplier;
    } heads[] = {
        {"cs_proj", "cs_h1", "cs_emb", "cs_mod", CrossHeadLinear::ScaleShiftEmbed1, CrossHeadLinear::ScaleShiftEmbed2, CrossHeadLinear::ScaleShiftModulation,
         c.model->timestep_scale},
        {"cg_proj", "cg_h1", "cg_emb", "cg_mod", CrossHeadLinear::GateEmbed1, CrossHeadLinear::GateEmbed2, CrossHeadLinear::GateModulation, dims.cross_gate_timestep_scale},
    };
    for (const auto& head : heads) {
      const std::string base = c.prefix;
      const double timestep = static_cast<double>(c.sigma * head.multiplier);
      const Vec proj = sinusoid64(timestep, c.model->timestep_channels);
      ZT_CHECK(max_abs_diff(model_stage(result, base + head.proj), proj) <= 1e-5);
      const Vec h1 = linear_ref(proj, 1, weights.cross_head(c.stream, head.first));
      ZT_CHECK(rel_l2(model_stage(result, base + head.h1), h1) <= kF32Bound);
      const Vec emb = linear_ref(silu64(h1), 1, weights.cross_head(c.stream, head.second));
      ZT_CHECK(rel_l2(model_stage(result, base + head.emb), emb) <= kF32Bound);
      const Vec mod = linear_ref(silu64(emb), 1, weights.cross_head(c.stream, head.third));
      ZT_CHECK(rel_l2(model_stage(result, base + head.mod), mod) <= kF32Bound);
    }
    // the gate head's sinusoid is the other multiplier's: it is not the main heads' (a wrong multiplier would be one of these)
    const Vec wrong = sinusoid64(static_cast<double>(c.sigma * c.model->timestep_scale), c.model->timestep_channels);
    ZT_CHECK(max_abs_diff(model_stage(result, std::string(c.prefix) + "cg_proj"), wrong) > 1e-2);
  }

  // The cross position tables: one axis, the time axis of the stream's positions (the first [tokens, 2] values of the video's
  // axis-major positions), bounds averaged, the cross extent, the cross width and heads. They are the tables split_rope_tables
  // makes for that spec bit for bit, and they follow the definition to within the format's own limit: the grid reaches angles of
  // 1.6e4 radians, and float32 moves cos and sin by up to 1e-3 there (the single-stream tables are held to the same limit in
  // ltx25_model_test; on the real checkpoint the golden test measures them against the engine's own).
  RopeSpec spec;
  spec.dim = dims.cross.inner();
  spec.heads = dims.cross.heads;
  spec.theta = dims.video.rope_theta;
  spec.max_pos = {dims.cross_max_pos, 0, 0};
  spec.middle_grid = true;
  spec.axes = 1;
  const std::span<const float> video_time = std::span<const float>(data.video_positions).subspan(0, data.video_tokens * 2ULL);
  const std::span<const float> audio_time = data.audio_positions;
  const Result<RopeTables> video_tables = split_rope_tables(spec, video_time, data.video_tokens);
  const Result<RopeTables> audio_tables = split_rope_tables(spec, audio_time, data.audio_tokens);
  ZT_REQUIRE_OK(video_tables);
  ZT_REQUIRE_OK(audio_tables);
  ZT_CHECK(same_bits(model_stage(result, "v_cross_cos"), video_tables.value().cos));
  ZT_CHECK(same_bits(model_stage(result, "v_cross_sin"), video_tables.value().sin));
  ZT_CHECK(same_bits(model_stage(result, "a_cross_cos"), audio_tables.value().cos));
  ZT_CHECK(same_bits(model_stage(result, "a_cross_sin"), audio_tables.value().sin));
  const Rope64 video_rope = rope64(spec, video_time, data.video_tokens);
  const Rope64 audio_rope = rope64(spec, audio_time, data.audio_tokens);
  ZT_CHECK_EQ(model_stage(result, "v_cross_cos").size(), video_rope.cos.size());
  ZT_CHECK_EQ(model_stage(result, "a_cross_cos").size(), audio_rope.cos.size());
  ZT_CHECK(max_abs_diff(model_stage(result, "v_cross_cos"), video_rope.cos) < 2e-3);
  ZT_CHECK(max_abs_diff(model_stage(result, "v_cross_sin"), video_rope.sin) < 2e-3);
  ZT_CHECK(max_abs_diff(model_stage(result, "a_cross_cos"), audio_rope.cos) < 2e-3);
  ZT_CHECK(max_abs_diff(model_stage(result, "a_cross_sin"), audio_rope.sin) < 2e-3);
  // and they are not the tables of any wrong choice: the streams' own extent, another position axis, the self-attention tables
  {
    RopeSpec wrong = spec;
    wrong.max_pos = {dims.video.rope_max_pos[0], 0, 0};
    const Result<RopeTables> extent = split_rope_tables(wrong, video_time, data.video_tokens);
    ZT_REQUIRE_OK(extent);
    ZT_CHECK(max_abs_diff(model_stage(result, "v_cross_cos"), widen(extent.value().cos)) > 1e-2);
    const std::span<const float> width_axis = std::span<const float>(data.video_positions).subspan(2ULL * 2 * data.video_tokens, data.video_tokens * 2ULL);
    const Result<RopeTables> other_axis = split_rope_tables(spec, width_axis, data.video_tokens);
    ZT_REQUIRE_OK(other_axis);
    ZT_CHECK(max_abs_diff(model_stage(result, "v_cross_cos"), widen(other_axis.value().cos)) > 1e-2);
    ZT_CHECK(model_stage(result, "v_cross_cos").size() != model_stage(result, "v_cos").size());
  }
}

ZT_TEST(ltx25_joint, the_model_runs_the_blocks_in_order_and_hands_each_the_streams_own_conditioning) {
  const JointDims dims = small_joint();
  RandomJoint weights(dims, 91);
  host::Context ctx = plugin_context();
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(model);
  const ModelData data = make_model_data(dims, 0.8F, 0.35F, 93);
  Result<JointResult> run = model.value().run(data.view(), true);
  ZT_REQUIRE_OK(run);
  const JointResult& result = run.value();

  // every block was asked for once, in order, from each source
  ZT_CHECK(weights.video().requested == (std::vector<std::uint32_t>{0, 1}));
  ZT_CHECK(weights.audio().requested == (std::vector<std::uint32_t>{0, 1}));
  ZT_CHECK(weights.requested_cross == (std::vector<std::uint32_t>{0, 1}));

  // the blocks composed by hand from the conditioning the model reports, with the same weights: the streams after each block are the
  // model's, bit for bit
  std::vector<float> video_x = model_stage(result, "v_x0"), audio_x = model_stage(result, "a_x0");
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    RandomBlock video_weights(dims.video.block, weights.video_seed() * 1009 + i, false);
    RandomBlock audio_weights(dims.audio.block, weights.audio_seed() * 1009 + i, true);
    RandomCross cross_weights(dims.video.block, dims.audio.block, dims.cross, weights.cross_seed(i));
    Result<Ltx25JointBlock> block = Ltx25JointBlock::create(ctx, dims.video.block, dims.audio.block, dims.cross, DType::F32, video_weights, audio_weights, cross_weights);
    ZT_REQUIRE_OK(block);
    JointBlockInputs in;
    in.video = BlockInputs{data.video_tokens, data.video_context, video_x, data.video_context_values, model_stage(result, "v_mod"),
                           model_stage(result, "v_prompt_mod"), model_stage(result, "v_cos"), model_stage(result, "v_sin"), {}};
    in.audio = BlockInputs{data.audio_tokens, data.audio_context, audio_x, data.audio_context_values, model_stage(result, "a_mod"),
                           model_stage(result, "a_prompt_mod"), model_stage(result, "a_cos"), model_stage(result, "a_sin"), {}};
    in.video_cross = {model_stage(result, "v_cs_mod"), model_stage(result, "v_cg_mod"), model_stage(result, "v_cross_cos"), model_stage(result, "v_cross_sin")};
    in.audio_cross = {model_stage(result, "a_cs_mod"), model_stage(result, "a_cg_mod"), model_stage(result, "a_cross_cos"), model_stage(result, "a_cross_sin")};
    Result<JointBlockResult> ran = block.value().run(in, true);
    ZT_REQUIRE_OK(ran);
    ZT_CHECK(same_bits(stage_of(ran.value().video_stages, "x2"), model_stage(result, strf("v_pre_cross%02u", i))));
    ZT_CHECK(same_bits(stage_of(ran.value().audio_stages, "x2"), model_stage(result, strf("a_pre_cross%02u", i))));
    ZT_CHECK(same_bits(stage_of(ran.value().video_stages, "a_a2v"), model_stage(result, strf("a2v_out%02u", i))));
    ZT_CHECK(same_bits(stage_of(ran.value().audio_stages, "a_v2a"), model_stage(result, strf("v2a_out%02u", i))));
    ZT_CHECK(same_bits(stage_of(ran.value().video_stages, "x3"), model_stage(result, strf("v_post_cross%02u", i))));
    ZT_CHECK(same_bits(stage_of(ran.value().audio_stages, "x3"), model_stage(result, strf("a_post_cross%02u", i))));
    ZT_CHECK(same_bits(ran.value().video, model_stage(result, strf("v_block%02u", i))));
    ZT_CHECK(same_bits(ran.value().audio, model_stage(result, strf("a_block%02u", i))));
    video_x = ran.value().video;
    audio_x = ran.value().audio;
  }

  // each stream's head, given the stream after the last block and the stream's own embedded timestep
  RandomStream& video_source = weights.video();
  RandomStream& audio_source = weights.audio();
  Result<Ltx25Model> video_model = Ltx25Model::create(ctx, dims.video, DType::F32, video_source);
  ZT_REQUIRE_OK(video_model);
  Result<Ltx25Model> audio_model = Ltx25Model::create(ctx, dims.audio, DType::F32, audio_source);
  ZT_REQUIRE_OK(audio_model);
  Result<HeadResult> video_head = video_model.value().output_head(video_x, model_stage(result, "v_t_emb"), data.video_tokens);
  ZT_REQUIRE_OK(video_head);
  Result<HeadResult> audio_head = audio_model.value().output_head(audio_x, model_stage(result, "a_t_emb"), data.audio_tokens);
  ZT_REQUIRE_OK(audio_head);
  ZT_CHECK(same_bits(video_head.value().velocity, model_stage(result, "v_velocity")));
  ZT_CHECK(same_bits(audio_head.value().velocity, model_stage(result, "a_velocity")));
  ZT_CHECK(same_bits(video_head.value().normed, model_stage(result, "v_out_norm")));
  ZT_CHECK(same_bits(audio_head.value().shift, model_stage(result, "a_out_shift")));
  ZT_CHECK(same_bits(result.video_velocity, model_stage(result, "v_velocity")));
  ZT_CHECK(same_bits(result.audio_velocity, model_stage(result, "a_velocity")));
  ZT_CHECK_EQ(result.video_velocity.size(), static_cast<std::size_t>(data.video_tokens) * dims.video.out_channels);
  ZT_CHECK_EQ(result.audio_velocity.size(), static_cast<std::size_t>(data.audio_tokens) * dims.audio.out_channels);

  // a run without capture is the same run
  Result<JointResult> plain = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(plain);
  ZT_CHECK(plain.value().stages.empty());
  ZT_CHECK(same_bits(plain.value().video_velocity, result.video_velocity));
  ZT_CHECK(same_bits(plain.value().audio_velocity, result.audio_velocity));
}

ZT_TEST(ltx25_joint, a_swapped_noise_level_cannot_hide) {
  // Each stream's conditioning follows its OWN noise level. Move only the audio's sigma: the video stream's own conditioning (main,
  // prompt, cross scale/shift, cross gate) is bit for bit unchanged, the audio's moves, and the video's blocks still change (the audio
  // is what they attend to). A video head fed the audio's sigma, or the reverse, would show here.
  const JointDims dims = small_joint();
  RandomJoint weights(dims, 101);
  host::Context ctx = plugin_context();
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(model);
  const ModelData base = make_model_data(dims, 0.9F, 0.6F, 103);
  ModelData audio_moved = base;
  audio_moved.audio_sigma = 0.3F;
  ModelData video_moved = base;
  video_moved.video_sigma = 0.5F;

  Result<JointResult> r0 = model.value().run(base.view(), true);
  Result<JointResult> r1 = model.value().run(audio_moved.view(), true);
  Result<JointResult> r2 = model.value().run(video_moved.view(), true);
  ZT_REQUIRE_OK(r0);
  ZT_REQUIRE_OK(r1);
  ZT_REQUIRE_OK(r2);

  for (const char* name : {"v_t_proj", "v_t_emb", "v_mod", "v_prompt_mod", "v_cs_proj", "v_cs_mod", "v_cg_proj", "v_cg_mod", "v_cross_cos", "v_cos"}) {
    ZT_CHECK(same_bits(model_stage(r1.value(), name), model_stage(r0.value(), name)));
  }
  for (const char* name : {"a_t_proj", "a_t_emb", "a_mod", "a_prompt_mod", "a_cs_proj", "a_cs_mod", "a_cg_proj", "a_cg_mod"}) {
    ZT_CHECK(!same_bits(model_stage(r1.value(), name), model_stage(r0.value(), name)));
  }
  ZT_CHECK(same_bits(model_stage(r1.value(), "a_cross_cos"), model_stage(r0.value(), "a_cross_cos")));
  ZT_CHECK(!same_bits(model_stage(r1.value(), "v_block00"), model_stage(r0.value(), "v_block00")));
  ZT_CHECK(!same_bits(r1.value().video_velocity, r0.value().video_velocity));

  for (const char* name : {"a_t_proj", "a_t_emb", "a_mod", "a_cs_mod", "a_cg_mod"}) {
    ZT_CHECK(same_bits(model_stage(r2.value(), name), model_stage(r0.value(), name)));
  }
  for (const char* name : {"v_t_proj", "v_t_emb", "v_mod", "v_cs_mod", "v_cg_mod"}) {
    ZT_CHECK(!same_bits(model_stage(r2.value(), name), model_stage(r0.value(), name)));
  }
  ZT_CHECK(!same_bits(r2.value().audio_velocity, r0.value().audio_velocity));
}

ZT_TEST(ltx25_held, held_video_tokens_follow_their_own_timestep_in_every_conditioning_and_the_pass_runs) {
  // Image conditioning holds the first latent frame at a clean latent: those tokens' share of the noise level is 0 and the rest's is 1. The model forms the
  // video stream's main AdaLN and both cross AdaLN heads once for each run of tokens with an equal share, at (share * sigma) * the head's multiplier, and
  // the pass runs. A pass whose tokens all have share 1 is the pass with no token scale, bit for bit; the audio stream's conditioning does not move.
  const JointDims dims = small_joint();
  RandomJoint weights(dims, 91);
  host::Context ctx = plugin_context();
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(model);
  const ModelData plain = make_model_data(dims, 0.9F, 0.6F, 93, 3);  // 3 latent frames of 2 x 2 tokens
  const std::uint32_t frame_tokens = 4;
  ZT_REQUIRE_EQ(plain.video_tokens, 3U * frame_tokens);
  Result<JointResult> base = model.value().run(plain.view(), true);
  ZT_REQUIRE_OK(base);

  // every token at share 1 is the pass without a token scale
  {
    ModelData ones = plain;
    ones.video_token_scale.assign(plain.video_tokens, 1.0F);
    Result<JointResult> run = model.value().run(ones.view(), true);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(same_bits(run.value().video_velocity, base.value().video_velocity));
    ZT_CHECK(same_bits(run.value().audio_velocity, base.value().audio_velocity));
    ZT_CHECK(same_bits(model_stage(run.value(), "v_cs_mod"), model_stage(base.value(), "v_cs_mod")));
  }

  // the float64 chain of a cross head (two layers with a SiLU between, a modulation layer after another SiLU) at one timestep
  const auto head_chain = [&](Stream stream, CrossHeadLinear first, CrossHeadLinear second, CrossHeadLinear third, double timestep, std::uint32_t channels) {
    const Vec projection = sinusoid64(timestep, channels);
    const Vec h1 = linear_ref(projection, 1, weights.cross_head(stream, first));
    const Vec emb = linear_ref(silu64(h1), 1, weights.cross_head(stream, second));
    return linear_ref(silu64(emb), 1, weights.cross_head(stream, third));
  };
  const std::size_t width = dims.video.block.dim;
  for (const float held_share : {0.0F, 0.3F}) {
    ModelData held = plain;
    held.video_token_scale.assign(plain.video_tokens, 1.0F);
    std::fill_n(held.video_token_scale.begin(), frame_tokens, held_share);
    Result<JointResult> run = model.value().run(held.view(), true);
    ZT_REQUIRE_OK(run);
    const JointResult& result = run.value();

    // two runs: the held frame and the rest. The cross conditioning is formed for each, at that run's own timestep, as the main AdaLN is
    const std::vector<float> scale_shift = model_stage(result, "v_cs_mod");
    const std::vector<float> gate = model_stage(result, "v_cg_mod");
    ZT_REQUIRE_EQ(scale_shift.size(), 2 * 4 * width);
    ZT_REQUIRE_EQ(gate.size(), 2 * width);
    ZT_REQUIRE_EQ(model_stage(result, "v_mod").size(), 2 * 9 * width);
    const float shares[2] = {held_share, 1.0F};
    for (std::size_t r = 0; r < 2; ++r) {
      const double scale_shift_timestep = static_cast<double>((shares[r] * plain.video_sigma) * dims.video.timestep_scale);
      const double gate_timestep = static_cast<double>((shares[r] * plain.video_sigma) * dims.cross_gate_timestep_scale);
      const Vec want_scale_shift = head_chain(Stream::Video, CrossHeadLinear::ScaleShiftEmbed1, CrossHeadLinear::ScaleShiftEmbed2,
                                              CrossHeadLinear::ScaleShiftModulation, scale_shift_timestep, dims.video.timestep_channels);
      const Vec want_gate = head_chain(Stream::Video, CrossHeadLinear::GateEmbed1, CrossHeadLinear::GateEmbed2, CrossHeadLinear::GateModulation, gate_timestep,
                                       dims.video.timestep_channels);
      const double scale_shift_error = rel_l2(std::span<const float>(scale_shift).subspan(r * 4 * width, 4 * width), want_scale_shift);
      const double gate_error = rel_l2(std::span<const float>(gate).subspan(r * width, width), want_gate);
      std::printf("  share %.1f, run %zu: cross scale/shift head error %.3e, gate head error %.3e against float64\n", held_share, r, scale_shift_error, gate_error);
      ZT_CHECK(scale_shift_error <= kF32Bound);
      ZT_CHECK(gate_error <= kF32Bound);
    }
    // the free run follows the pass's own sigma: its conditioning is the unconditioned pass's. The cross heads are one row at a time for each run, so
    // bit for bit; the main AdaLN is one batch with a row for each run, and a device's matrix product need not round a row of two as it rounds a row
    // alone (the mock does, the card's does not): there it is the same to the float32 rounding
    ZT_CHECK(same_bits(std::span<const float>(scale_shift).subspan(4 * width, 4 * width), model_stage(base.value(), "v_cs_mod")));
    ZT_CHECK(same_bits(std::span<const float>(gate).subspan(width, width), model_stage(base.value(), "v_cg_mod")));
    ZT_CHECK(rel_l2(std::span<const float>(model_stage(result, "v_mod")).subspan(9 * width, 9 * width), widen(model_stage(base.value(), "v_mod"))) <=
             kF32Bound);
    // the held run's is not (a head that ignored the share would pass the checks above for the free run alone)
    ZT_CHECK(!same_bits(std::span<const float>(scale_shift).subspan(0, 4 * width), model_stage(base.value(), "v_cs_mod")));
    ZT_CHECK(!same_bits(std::span<const float>(gate).subspan(0, width), model_stage(base.value(), "v_cg_mod")));
    // the audio stream's conditioning is not the video's to change
    ZT_CHECK(same_bits(model_stage(result, "a_cs_mod"), model_stage(base.value(), "a_cs_mod")));
    ZT_CHECK(same_bits(model_stage(result, "a_cg_mod"), model_stage(base.value(), "a_cg_mod")));
    ZT_CHECK(same_bits(model_stage(result, "a_mod"), model_stage(base.value(), "a_mod")));

    // the pass ran: both velocities have their shapes, are finite, and are not the unconditioned pass's (the held frame changed the video, and the audio
    // reads the video through the cross attention)
    ZT_CHECK_EQ(result.video_velocity.size(), base.value().video_velocity.size());
    ZT_CHECK_EQ(result.audio_velocity.size(), base.value().audio_velocity.size());
    for (const float v : result.video_velocity) ZT_CHECK(std::isfinite(v));
    for (const float v : result.audio_velocity) ZT_CHECK(std::isfinite(v));
    ZT_CHECK(rel_l2(result.video_velocity, widen(base.value().video_velocity)) > 1e-3);
    ZT_CHECK(!same_bits(result.audio_velocity, base.value().audio_velocity));

    // and the same pass again gives the same bits (the runs leave nothing behind in the model's block)
    Result<JointResult> again = model.value().run(held.view(), false);
    ZT_REQUIRE_OK(again);
    ZT_CHECK(same_bits(again.value().video_velocity, result.video_velocity));
    ZT_CHECK(same_bits(again.value().audio_velocity, result.audio_velocity));
  }

  // a pass that goes back to no token scale after a held one is the first pass's bits: the block's buffers were made for runs and are made again for none
  Result<JointResult> back = model.value().run(plain.view(), false);
  ZT_REQUIRE_OK(back);
  ZT_CHECK(same_bits(back.value().video_velocity, base.value().video_velocity));
  ZT_CHECK(same_bits(back.value().audio_velocity, base.value().audio_velocity));

  // more distinct stretches than the model takes are refused by name, not approximated
  {
    const ModelData wide = make_model_data(dims, 0.9F, 0.6F, 95, 5);  // 20 video tokens
    ModelData alternating = wide;
    alternating.video_token_scale.resize(wide.video_tokens);
    for (std::size_t t = 0; t < alternating.video_token_scale.size(); ++t) alternating.video_token_scale[t] = (t % 2 == 0) ? 0.0F : 1.0F;
    ZT_CHECK_ERR_MSG(model.value().run(alternating.view(), false), Errc::Unsupported, "more than");
  }
}

ZT_TEST(ltx25_joint, a_model_that_cannot_be_built_or_run_says_why) {
  const JointDims dims = small_joint();
  host::Context ctx = plugin_context();

  // dimensions and types
  {
    RandomJoint weights(dims, 111);
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, dims, DType::F16, weights), Errc::Unsupported, "F16");
    JointDims d = dims;
    d.audio.layers = 3;
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "same number of blocks");
    d = dims;
    d.cross.heads = 0;
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "cross attention");
    d = dims;
    d.cross_max_pos = 0;
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "cross_max_pos");
    d = dims;
    d.cross_gate_timestep_scale = std::nanf("");
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "cross_gate_timestep_scale");
    d = dims;
    d.audio.rope_theta = 5000.0;
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, d, DType::F32, weights), Errc::Unsupported, "theta");
  }
  // a cross head layer that does not fit, naming itself
  {
    RandomJoint weights(dims, 112);
    weights.edit_stream = Stream::Audio;
    weights.edit_slot = CrossHeadLinear::ScaleShiftModulation;
    weights.edit_head = [](LinearWeights& w) { w.out_features += 1; };
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, dims, DType::F32, weights), Errc::InvalidArgument, "av_ca_audio_scale_shift_adaln_single.linear");
  }
  {
    RandomJoint weights(dims, 113);
    weights.edit_stream = Stream::Video;
    weights.edit_slot = CrossHeadLinear::GateEmbed2;
    weights.edit_head = [](LinearWeights& w) { w.bias.pop_back(); };
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, dims, DType::F32, weights), Errc::InvalidArgument, "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2");
  }
  {
    RandomJoint weights(dims, 114);
    weights.edit_stream = Stream::Video;
    weights.edit_slot = CrossHeadLinear::ScaleShiftEmbed1;
    weights.edit_head = [](LinearWeights& w) { w.rotation_group = 16; };
    ZT_CHECK_ERR_MSG(Ltx25JointModel::create(ctx, dims, DType::F32, weights), Errc::Unsupported, "ConvRot");
  }

  // inputs and sources at run time
  RandomJoint weights(dims, 115);
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(model);
  const ModelData good = make_model_data(dims, 0.9F, 0.6F, 117);
  ZT_REQUIRE_OK(model.value().run(good.view(), false));
  {
    // the video stream takes a token scale (see the tests of held tokens below); the audio stream is one run, and a token scale on it is refused
    JointInputs in = good.view();
    const std::vector<float> audio_scales(good.audio_tokens, 0.5F);
    in.audio.token_scale = audio_scales;
    ZT_CHECK_ERR_MSG(model.value().run(in, false), Errc::Unsupported, "audio stream");
    ZT_CHECK_ERR_MSG(model.value().run(in, false), Errc::Unsupported, "token_scale");
    // a video token scale that is not [tokens] or not finite is refused by the stream's own start, naming the stream
    in = good.view();
    const std::vector<float> short_scales(good.video_tokens - 1, 1.0F);
    in.video.token_scale = short_scales;
    ZT_CHECK_ERR_MSG(model.value().run(in, false), Errc::InvalidArgument, "video stream");
    std::vector<float> not_finite(good.video_tokens, 1.0F);
    not_finite[1] = std::nanf("");
    in.video.token_scale = not_finite;
    ZT_CHECK_ERR_MSG(model.value().run(in, false), Errc::InvalidArgument, "not finite");
  }
  {
    ModelData bad = good;
    bad.video_latent.pop_back();
    ZT_CHECK_ERR_MSG(model.value().run(bad.view(), false), Errc::InvalidArgument, "video stream");
    bad = good;
    bad.audio_positions.pop_back();
    ZT_CHECK_ERR_MSG(model.value().run(bad.view(), false), Errc::InvalidArgument, "audio stream");
    bad = good;
    bad.audio_context = 0;
    bad.audio_context_values.clear();
    ZT_CHECK_ERR_MSG(model.value().run(bad.view(), false), Errc::InvalidArgument, "audio stream");
  }
  {
    // a block's weights that cannot be read stop the run, naming the block
    RandomJoint failing(dims, 119);
    failing.video().fail_block = 1;
    Result<Ltx25JointModel> failing_model = Ltx25JointModel::create(ctx, dims, DType::F32, failing);
    ZT_REQUIRE_OK(failing_model);
    ZT_CHECK_ERR_MSG(failing_model.value().run(good.view(), false), Errc::Io, "block 1");
    RandomJoint failing_cross(dims, 121);
    failing_cross.fail_cross = 0;
    Result<Ltx25JointModel> cross_model = Ltx25JointModel::create(ctx, dims, DType::F32, failing_cross);
    ZT_REQUIRE_OK(cross_model);
    ZT_CHECK_ERR_MSG(cross_model.value().run(good.view(), false), Errc::Io, "block 0");
  }
}

// Z-351: a model's create asks the job's cancel before every layer it reads, and a yes ends it where it was asked. The create is the head's eight layers of each
// stream and the six cross AdaLN head layers of each, all of them read and uploaded in turn, and it was one stretch of a job with no ask in it (6.8 s on a cold
// load). A create that is never told yes asks exactly once before each layer, every ask named for the joint model's load; a yes at the k-th ask ends it with the
// cancel at that ask, for every k, and nothing is asked after it; a create with no cancel to ask makes the model it always made.
ZT_TEST(ltx25_joint, creating_the_model_asks_before_every_layer_and_a_yes_ends_it_where_it_was_asked) {
  const JointDims dims = small_joint();
  host::Context ctx = plugin_context();
  const std::uint32_t layers = static_cast<std::uint32_t>(2 * kHeadLinearCount + 2 * kCrossHeadLinearCount);
  // Z-487: the create also asks once at its entry, and once between the block pages it makes ready (BlockOptions::prefault_blocks, 8 by
  // default, never more than the model's blocks).
  const std::uint32_t hints = std::min<std::uint32_t>(dims.video.layers, BlockOptions{}.prefault_blocks);
  const std::uint32_t asks = 1 + hints + layers;

  {
    RandomJoint weights(dims, 351);
    std::uint32_t asked = 0;
    std::vector<std::string> places;
    const JointCancelFn never = [&] {
      ++asked;
      places.emplace_back(host::current_poll_site != nullptr ? host::current_poll_site : "");
      return false;
    };
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights, {}, &never);
    ZT_REQUIRE_OK(model);
    ZT_CHECK_EQ(asked, asks);
    std::uint32_t hints_named = 0;
    for (const std::string& place : places) {
      if (place == "while the joint model's weights load (the block pages are made ready)") ++hints_named;
      else ZT_CHECK_EQ(place, std::string("while the joint model's weights load"));
    }
    ZT_CHECK_EQ(hints_named, hints);  // one per hint, and the rest are the per-layer asks
  }
  for (std::uint32_t k = 1; k <= asks; ++k) {
    RandomJoint weights(dims, 351);
    std::uint32_t asked = 0;
    const JointCancelFn yes_at_k = [&asked, k] { return ++asked == k; };
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights, {}, &yes_at_k);
    ZT_CHECK_ERR_MSG(model, Errc::Cancelled, "while the joint model's weights load");
    ZT_CHECK_EQ(asked, k);  // nothing was asked after the yes
  }
  {
    // no cancel to ask: the same model, the same bytes
    RandomJoint a(dims, 352), b(dims, 352);
    const JointCancelFn never = [] { return false; };
    Result<Ltx25JointModel> asked_model = Ltx25JointModel::create(ctx, dims, DType::F32, a, {}, &never);
    Result<Ltx25JointModel> bare_model = Ltx25JointModel::create(ctx, dims, DType::F32, b);
    ZT_REQUIRE_OK(asked_model);
    ZT_REQUIRE_OK(bare_model);
    ZT_CHECK_EQ(asked_model.value().bank_blocks(), bare_model.value().bank_blocks());
  }
}

// ======================================================================================== the committed golden summary

ZT_TEST(ltx25_joint, the_committed_golden_summary_agrees_with_the_default_dimensions_and_the_stage_names) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_joint_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value& root = parsed.value();
  const json::Value* schema = root.find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string("zethus.native.ltx_joint_golden/1"));

  const json::Value* reference = root.find("reference");
  ZT_REQUIRE(reference != nullptr);
  const json::Value* parameters = reference->find("parameters");
  ZT_REQUIRE(parameters != nullptr);
  const auto number = [&](const char* key) {
    const json::Value* v = parameters->find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("the summary has no number '") + key + "'");
    return v->as_number().f64;
  };
  const JointDims dims;  // the 22B model's two streams and its cross attention, as the runner defaults them
  ZT_CHECK_EQ(number("layers"), static_cast<double>(dims.video.layers));
  ZT_CHECK_EQ(number("layers"), static_cast<double>(dims.audio.layers));
  ZT_CHECK_EQ(number("video_dim"), static_cast<double>(dims.video.block.dim));
  ZT_CHECK_EQ(number("audio_dim"), static_cast<double>(dims.audio.block.dim));
  ZT_CHECK_EQ(number("heads"), static_cast<double>(dims.video.block.heads));
  ZT_CHECK_EQ(number("heads"), static_cast<double>(dims.audio.block.heads));
  ZT_CHECK_EQ(number("video_head_dim"), static_cast<double>(dims.video.block.head_dim));
  ZT_CHECK_EQ(number("audio_head_dim"), static_cast<double>(dims.audio.block.head_dim));
  ZT_CHECK_EQ(number("video_ffn_dim"), static_cast<double>(dims.video.block.ff_dim));
  ZT_CHECK_EQ(number("audio_ffn_dim"), static_cast<double>(dims.audio.block.ff_dim));
  ZT_CHECK_EQ(number("in_channels"), static_cast<double>(dims.video.in_channels));
  ZT_CHECK_EQ(number("out_channels"), static_cast<double>(dims.video.out_channels));
  ZT_CHECK_EQ(number("audio_in_channels"), static_cast<double>(dims.audio.in_channels));
  ZT_CHECK_EQ(number("audio_out_channels"), static_cast<double>(dims.audio.out_channels));
  ZT_CHECK_EQ(number("cross_dim"), static_cast<double>(dims.cross.inner()));
  ZT_CHECK_EQ(number("cross_heads"), static_cast<double>(dims.cross.heads));
  ZT_CHECK_EQ(number("cross_head_dim"), static_cast<double>(dims.cross.head_dim));
  ZT_CHECK_EQ(number("timestep_scale_multiplier"), static_cast<double>(dims.video.timestep_scale));
  ZT_CHECK_EQ(number("av_ca_timestep_scale_multiplier"), static_cast<double>(dims.cross_gate_timestep_scale));
  ZT_CHECK_EQ(number("positional_embedding_theta"), dims.video.rope_theta);
  ZT_CHECK_NEAR(number("norm_eps"), static_cast<double>(dims.video.block.norm_eps), 1e-12);
  const json::Value* cross_max_pos = parameters->find("cross_max_pos");
  ZT_REQUIRE(cross_max_pos != nullptr && cross_max_pos->is_array());
  ZT_REQUIRE_EQ(cross_max_pos->as_array().size(), static_cast<std::size_t>(1));
  ZT_CHECK_EQ(cross_max_pos->as_array()[0].as_number().f64, static_cast<double>(dims.cross_max_pos));
  const json::Value* video_max_pos = parameters->find("video_max_pos");
  ZT_REQUIRE(video_max_pos != nullptr && video_max_pos->is_array());
  ZT_REQUIRE_EQ(video_max_pos->as_array().size(), static_cast<std::size_t>(dims.video.rope_axes));
  for (std::size_t i = 0; i < dims.video.rope_axes; ++i) ZT_CHECK_EQ(video_max_pos->as_array()[i].as_number().f64, static_cast<double>(dims.video.rope_max_pos[i]));
  const json::Value* audio_max_pos = parameters->find("audio_max_pos");
  ZT_REQUIRE(audio_max_pos != nullptr && audio_max_pos->is_array());
  ZT_REQUIRE_EQ(audio_max_pos->as_array().size(), static_cast<std::size_t>(dims.audio.rope_axes));
  ZT_CHECK_EQ(audio_max_pos->as_array()[0].as_number().f64, static_cast<double>(dims.audio.rope_max_pos[0]));
  const json::Value* middle = parameters->find("use_middle_indices_grid");
  ZT_REQUIRE(middle != nullptr && middle->is_bool());
  ZT_CHECK_EQ(middle->as_bool(), dims.video.rope_middle_grid);

  // the stages, in the runner's order and under its names
  const json::Value* goldens = root.find("golden");
  ZT_REQUIRE(goldens != nullptr);
  const json::Value* entry = goldens->find("ltx25_joint_v64_a67_s32");
  ZT_REQUIRE(entry != nullptr);
  const json::Value* order = entry->find("stage_order");
  ZT_REQUIRE(order != nullptr && order->is_array());
  const std::vector<std::string> want = expected_model_stages(dims.video.layers);
  ZT_REQUIRE_EQ(order->as_array().size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_REQUIRE(order->as_array()[i].is_string());
    ZT_CHECK_EQ(order->as_array()[i].as_string(), want[i]);
  }
  // and the engine's own bfloat16 noise figure exists for every stage except the eight position tables (formed in float32 in every
  // run: there is no bfloat16 version of them to compare)
  const json::Value* noise = entry->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr);
  const std::vector<std::string> tables = {"v_cos", "v_sin", "v_cross_cos", "v_cross_sin", "a_cos", "a_sin", "a_cross_cos", "a_cross_sin"};
  for (const std::string& name : want) {
    const bool is_table = std::find(tables.begin(), tables.end(), name) != tables.end();
    const json::Value* figure = noise->find(name);
    if (is_table) {
      if (figure != nullptr) zt::record_failure(__FILE__, __LINE__, "a noise figure for the float32 table " + name);
      continue;
    }
    if (figure == nullptr || figure->find("rel_l2") == nullptr) zt::record_failure(__FILE__, __LINE__, "no bfloat16 noise figure for stage " + name);
  }
}

// ====================================================================================== the checkpoint sources

namespace {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_bf16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}

std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(), shape.c_str(),
                   static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file(8);
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF);
  file.insert(file.end(), header.begin(), header.end());
  for (const TensorSpec& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  const std::filesystem::path path = zt::scratch_dir() / file_name;
  zt::write_file(path, file);
  return path;
}

}  // namespace

ZT_TEST(ltx25_joint, the_checkpoint_sources_read_the_cross_keys) {
  // The names are the checkpoint's own; this is the one place they are spelled out a second time.
  ZT_CHECK_EQ(std::string(cross_module_name(CrossDirection::AudioToVideo)), std::string("audio_to_video_attn"));
  ZT_CHECK_EQ(std::string(cross_module_name(CrossDirection::VideoToAudio)), std::string("video_to_audio_attn"));
  ZT_CHECK_EQ(std::string(cross_direction_name(CrossDirection::AudioToVideo)), std::string("a2v"));
  ZT_CHECK_EQ(std::string(cross_direction_name(CrossDirection::VideoToAudio)), std::string("v2a"));
  const char* const linear_names[kCrossLinearSlotCount] = {"to_q", "to_k", "to_v", "to_out.0", "to_gate_logits"};
  for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) ZT_CHECK_EQ(std::string(cross_linear_slot_name(static_cast<CrossLinearSlot>(i))), std::string(linear_names[i]));
  ZT_CHECK_EQ(std::string(cross_vector_slot_name(CrossVectorSlot::QueryNorm)), std::string("q_norm.weight"));
  ZT_CHECK_EQ(std::string(cross_vector_slot_name(CrossVectorSlot::KeyNorm)), std::string("k_norm.weight"));
  ZT_CHECK_EQ(std::string(cross_table_name(Stream::Video)), std::string("scale_shift_table_a2v_ca_video"));
  ZT_CHECK_EQ(std::string(cross_table_name(Stream::Audio)), std::string("scale_shift_table_a2v_ca_audio"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Video, CrossHeadLinear::ScaleShiftEmbed1), std::string("av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Video, CrossHeadLinear::ScaleShiftEmbed2), std::string("av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Video, CrossHeadLinear::ScaleShiftModulation), std::string("av_ca_video_scale_shift_adaln_single.linear"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Video, CrossHeadLinear::GateEmbed1), std::string("av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Video, CrossHeadLinear::GateModulation), std::string("av_ca_a2v_gate_adaln_single.linear"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Audio, CrossHeadLinear::ScaleShiftEmbed2), std::string("av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Audio, CrossHeadLinear::ScaleShiftModulation), std::string("av_ca_audio_scale_shift_adaln_single.linear"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Audio, CrossHeadLinear::GateEmbed2), std::string("av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2"));
  ZT_CHECK_EQ(cross_head_linear_name(Stream::Audio, CrossHeadLinear::GateModulation), std::string("av_ca_v2a_gate_adaln_single.linear"));

  // a file with a few of the layers, in the checkpoint's types: BF16 layers and norms, F32 tables
  const std::string prefix = "model.diffusion_model.";
  const std::string block = prefix + "transformer_blocks.1.";
  const std::vector<TensorSpec> tensors = {
      {block + "audio_to_video_attn.to_gate_logits.weight", "BF16", {2, 3}, bf16_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F})},
      {block + "audio_to_video_attn.to_gate_logits.bias", "BF16", {2}, bf16_bytes({0.5F, -0.5F})},
      {block + "video_to_audio_attn.q_norm.weight", "BF16", {4}, bf16_bytes({0.5F, 1.5F, 2.5F, 3.5F})},
      {block + "scale_shift_table_a2v_ca_video", "F32", {5, 2}, f32_bytes({1, 2, 3, 4, 5, 6, 7, 8, 9, 10})},
      {block + "scale_shift_table_a2v_ca_audio", "F32", {5, 1}, f32_bytes({-1, -2, -3, -4, -5})},
      {prefix + "av_ca_video_scale_shift_adaln_single.linear.weight", "BF16", {3, 2}, bf16_bytes({1, 0, 0, 1, 1, 1})},
      {prefix + "av_ca_video_scale_shift_adaln_single.linear.bias", "BF16", {3}, bf16_bytes({0.25F, 0.5F, 0.75F})},
      {prefix + "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.weight", "BF16", {2, 2}, bf16_bytes({2, 0, 0, 2})},
      {prefix + "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.bias", "BF16", {2}, bf16_bytes({1, 2})},
      {prefix + "audio_patchify_proj.weight", "BF16", {2, 2}, bf16_bytes({3, 0, 0, 3})},
      {prefix + "audio_patchify_proj.bias", "BF16", {2}, bf16_bytes({0.5F, 0.5F})},
  };
  const std::filesystem::path path = write_safetensors("joint_source.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  CheckpointCrossSource cross(file.value(), 1);
  Result<LinearWeights> gate = cross.linear(CrossDirection::AudioToVideo, CrossLinearSlot::Gate);
  ZT_REQUIRE_OK(gate);
  ZT_CHECK_EQ(gate.value().out_features, 2U);
  ZT_CHECK_EQ(gate.value().in_features, 3U);
  ZT_CHECK_EQ(gate.value().rotation_group, 0U);
  ZT_CHECK_EQ(gate.value().weight[5], 6.0F);
  ZT_CHECK_EQ(gate.value().bias[1], -0.5F);
  Result<std::vector<float>> norm = cross.vector(CrossDirection::VideoToAudio, CrossVectorSlot::QueryNorm);
  ZT_REQUIRE_OK(norm);
  ZT_REQUIRE_EQ(norm.value().size(), 4U);
  ZT_CHECK_EQ(norm.value()[2], 2.5F);
  Result<std::vector<float>> video_table = cross.table(Stream::Video);
  ZT_REQUIRE_OK(video_table);
  ZT_REQUIRE_EQ(video_table.value().size(), 10U);
  ZT_CHECK_EQ(video_table.value()[9], 10.0F);
  Result<std::vector<float>> audio_table = cross.table(Stream::Audio);
  ZT_REQUIRE_OK(audio_table);
  ZT_CHECK_EQ(audio_table.value()[4], -5.0F);
  // the other direction's layer and another block's are not in the file, and the message names the key
  ZT_CHECK_ERR_MSG(cross.linear(CrossDirection::VideoToAudio, CrossLinearSlot::Gate), Errc::NotFound, "video_to_audio_attn.to_gate_logits.weight");
  CheckpointCrossSource other(file.value(), 2);
  ZT_CHECK_ERR_MSG(other.table(Stream::Video), Errc::NotFound, "transformer_blocks.2.scale_shift_table_a2v_ca_video");

  CheckpointJointSource joint(file.value());
  Result<LinearWeights> head = joint.cross_head_linear(Stream::Video, CrossHeadLinear::ScaleShiftModulation);
  ZT_REQUIRE_OK(head);
  ZT_CHECK_EQ(head.value().out_features, 3U);
  ZT_CHECK_EQ(head.value().bias[2], 0.75F);
  Result<LinearWeights> audio_head = joint.cross_head_linear(Stream::Audio, CrossHeadLinear::GateEmbed2);
  ZT_REQUIRE_OK(audio_head);
  ZT_CHECK_EQ(audio_head.value().weight[3], 2.0F);
  ZT_CHECK_EQ(audio_head.value().bias[1], 2.0F);
  ZT_CHECK_ERR_MSG(joint.cross_head_linear(Stream::Audio, CrossHeadLinear::ScaleShiftModulation), Errc::NotFound, "av_ca_audio_scale_shift_adaln_single.linear.weight");
  // the audio stream's own layers carry the "audio_" names, the video stream's do not
  Result<LinearWeights> audio_patchify = joint.stream(Stream::Audio).head_linear(HeadLinear::Patchify);
  ZT_REQUIRE_OK(audio_patchify);
  ZT_CHECK_EQ(audio_patchify.value().weight[0], 3.0F);
  ZT_CHECK_ERR_MSG(joint.stream(Stream::Video).head_linear(HeadLinear::Patchify), Errc::NotFound, "patchify_proj.weight");
  Result<std::unique_ptr<CrossWeightSource>> block_source = joint.cross_block(1);
  ZT_REQUIRE_OK(block_source);
  ZT_REQUIRE_OK(block_source.value()->table(Stream::Video));
}

// ====================================================================================================== reloading in place

namespace {

// An environment variable for the length of a scope; an empty value removes it.
class EnvVariable {
 public:
  EnvVariable(const char* name, const std::string& value) : name_(name) { set(value); }
  ~EnvVariable() { set(""); }
  EnvVariable(const EnvVariable&) = delete;
  EnvVariable& operator=(const EnvVariable&) = delete;

 private:
  void set(const std::string& value) const {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

JointBlockResult run_joint(Ltx25JointBlock& block, const JointData& data) {
  Result<JointBlockResult> r = block.run(data.view(), false);
  ZT_REQUIRE_OK(r);
  return std::move(r).value();
}

bool same_output(const JointBlockResult& a, const JointBlockResult& b) { return same_bits(a.video, b.video) && same_bits(a.audio, b.audio); }

// The linear layers of one block: twelve in each stream and five in each direction of the cross attention. Of them 28 rotate (and are int8 in
// an Int8Block / Int8Cross) and the six gates do not.
constexpr std::uint64_t kBlockLayers = 2 * kLinearSlotCount + 2 * kCrossLinearSlotCount;
constexpr std::uint64_t kBlockInt8Layers = kBlockLayers - 6;

bool decoded_as(const WeightDecodeCounts& counts, std::uint64_t device_layers, std::uint64_t host_layers) {
  return counts.device_layers == device_layers && counts.host_layers == host_layers;
}

}  // namespace

ZT_TEST(ltx25_joint, a_reloaded_block_is_the_block_made_from_the_other_weights_and_refuses_what_does_not_fit) {
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 91);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = plugin_context();
    RandomBlock va(shape.video, 11, false), aa(shape.audio, 12, true), vb(shape.video, 21, false), ab(shape.audio, 22, true);
    RandomCross ca(shape.video, shape.audio, shape.cross, 13), cb(shape.video, shape.audio, shape.cross, 23);

    Result<Ltx25JointBlock> fresh_a = make_block(ctx, shape, act, va, aa, ca);
    Result<Ltx25JointBlock> fresh_b = make_block(ctx, shape, act, vb, ab, cb);
    ZT_REQUIRE_OK(fresh_a);
    ZT_REQUIRE_OK(fresh_b);
    const JointBlockResult out_a = run_joint(fresh_a.value(), data), out_b = run_joint(fresh_b.value(), data);
    ZT_CHECK(!same_output(out_a, out_b));

    // a block made from a, reloaded with b, is the block made from b, bit for bit; and back
    Result<Ltx25JointBlock> block = make_block(ctx, shape, act, va, aa, ca);
    ZT_REQUIRE_OK(block);
    ZT_CHECK(same_output(run_joint(block.value(), data), out_a));
    ZT_REQUIRE_OK(block.value().reload(vb, ab, cb));
    ZT_CHECK(same_output(run_joint(block.value(), data), out_b));
    ZT_REQUIRE_OK(block.value().reload(va, aa, ca));
    ZT_CHECK(same_output(run_joint(block.value(), data), out_a));
    // sources that hold decoded values only are decoded on the host, every layer
    ZT_CHECK(decoded_as(block.value().weight_decode_counts(), 0, 2 * kBlockLayers));

    // a layer of another shape in either stream or the cross attention, a norm of another width, a table that is missing: refused by name
    {
      BlockDims wider = shape.video;
      wider.ff_dim += 4;
      RandomBlock wide_video(wider, 24, false);
      ZT_CHECK_ERR_MSG(block.value().reload(wide_video, ab, cb), Errc::InvalidArgument, "ff.net.0.proj");
      ZT_CHECK_ERR_MSG(block.value().reload(wide_video, ab, cb), Errc::InvalidArgument, "video stream");
      BlockDims audio_wider = shape.audio;
      audio_wider.ff_dim += 4;
      RandomBlock wide_audio(audio_wider, 25, true);
      ZT_CHECK_ERR_MSG(block.value().reload(vb, wide_audio, cb), Errc::InvalidArgument, "ff.net.0.proj");
      ZT_CHECK_ERR_MSG(block.value().reload(vb, wide_audio, cb), Errc::InvalidArgument, "audio stream");
    }
    {
      RandomCross wide(shape.video, shape.audio, shape.cross, 26);
      wide.edit_direction = CrossDirection::VideoToAudio;
      wide.edit_slot = CrossLinearSlot::Key;
      wide.edit_linear = [](LinearWeights& w) {
        w.out_features += 1;
        w.weight.resize(static_cast<std::size_t>(w.out_features) * w.in_features);
        w.bias.resize(w.out_features);
      };
      ZT_CHECK_ERR_MSG(block.value().reload(vb, ab, wide), Errc::InvalidArgument, "video_to_audio_attn.to_k");
      RandomCross short_norm(shape.video, shape.audio, shape.cross, 27);
      short_norm.edit_direction = CrossDirection::AudioToVideo;
      short_norm.edit_vector_slot = CrossVectorSlot::KeyNorm;
      short_norm.edit_vector = [](std::vector<float>& v) { v.pop_back(); };
      ZT_CHECK_ERR_MSG(block.value().reload(vb, ab, short_norm), Errc::InvalidArgument, "audio_to_video_attn.k_norm.weight");
      RandomCross no_table(shape.video, shape.audio, shape.cross, 28);
      no_table.fail_table = true;
      ZT_CHECK_ERR_MSG(block.value().reload(vb, ab, no_table), Errc::NotFound, "synthetic missing table");
    }
    // a stop request is honoured between the parts of the reload
    {
      const JointCancelFn stop = [] { return true; };
      ZT_CHECK_ERR(block.value().reload(vb, ab, cb, &stop), Errc::Cancelled);
    }
    // after a refusal part of the new weights may be in place: the block does not run on the mix of two blocks (it says so, by name, every time it is
    // asked), and a reload from good weights makes it whole again
    ZT_CHECK_ERR_MSG(block.value().run(data.view(), false), Errc::Internal, "half replaced");
    ZT_CHECK_ERR_MSG(block.value().run(data.view(), false), Errc::Internal, "has not been reloaded since");
    ZT_REQUIRE_OK(block.value().reload(vb, ab, cb));
    ZT_CHECK(same_output(run_joint(block.value(), data), out_b));
    ZT_REQUIRE_OK(block.value().reload(va, aa, ca));
    ZT_CHECK(same_output(run_joint(block.value(), data), out_a));

    // a stop request after the first part leaves a block whose video stream is b's and whose audio stream is a's: it refuses to run, and either a
    // reload or the activation of a whole prefetched set (the streaming forward's own way back) makes it the block of those weights, bit for bit
    {
      Result<Ltx25JointBlock> half = make_block(ctx, shape, act, va, aa, ca);
      ZT_REQUIRE_OK(half);
      ZT_CHECK(same_output(run_joint(half.value(), data), out_a));
      int asked = 0;
      const JointCancelFn after_the_first_part = [&] { return ++asked == 2; };
      ZT_CHECK_ERR(half.value().reload(vb, ab, cb, &after_the_first_part), Errc::Cancelled);
      ZT_CHECK_ERR_MSG(half.value().run(data.view(), false), Errc::Internal, "half replaced");
      ZT_REQUIRE_OK(half.value().reload(vb, ab, cb));
      ZT_CHECK(same_output(run_joint(half.value(), data), out_b));

      ZT_REQUIRE_OK(half.value().reload(va, aa, ca));
      asked = 0;
      ZT_CHECK_ERR(half.value().reload(vb, ab, cb, &after_the_first_part), Errc::Cancelled);
      ZT_CHECK_ERR_MSG(half.value().run(data.view(), false), Errc::Internal, "half replaced");
      if (half.value().can_prefetch()) {
        ZT_REQUIRE_OK(half.value().prefetch(va, aa, ca, 0));
        ZT_REQUIRE_OK(half.value().activate_prefetched());
        ZT_CHECK(same_output(run_joint(half.value(), data), out_a));
      }
    }
  }
}

ZT_TEST(ltx25_joint, a_reload_decoded_on_the_device_is_the_one_decoded_on_the_host_bit_for_bit) {
  using Decode = BlockOptions::WeightDecode;
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 93);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = plugin_context();
    Int8Block va(shape.video, 31, false), aa(shape.audio, 32, true), vb(shape.video, 41, false), ab(shape.audio, 42, true);
    Int8Cross ca(shape.video, shape.audio, shape.cross, 33), cb(shape.video, shape.audio, shape.cross, 43);
    const auto make = [&](Int8Block& v, Int8Block& a, Int8Cross& c, Decode decode) {
      BlockOptions options;
      options.weight_decode = decode;
      return Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, act, v, a, c, options);
    };

    // the blocks made from a and from b (create decodes on the host): what the reloads below have to become
    Result<Ltx25JointBlock> fresh_a = make(va, aa, ca, Decode::Host);
    Result<Ltx25JointBlock> fresh_b = make(vb, ab, cb, Decode::Host);
    ZT_REQUIRE_OK(fresh_a);
    ZT_REQUIRE_OK(fresh_b);
    const JointBlockResult out_a = run_joint(fresh_a.value(), data), out_b = run_joint(fresh_b.value(), data);
    ZT_CHECK(!same_output(out_a, out_b));

    Result<Ltx25JointBlock> on_device = make(va, aa, ca, Decode::Auto);
    Result<Ltx25JointBlock> on_host = make(va, aa, ca, Decode::Host);
    ZT_REQUIRE_OK(on_device);
    ZT_REQUIRE_OK(on_host);
    ZT_CHECK(same_output(run_joint(on_device.value(), data), out_a));
    ZT_CHECK(decoded_as(on_device.value().weight_decode_counts(), 0, 0));  // the counts are of reloads

    ZT_REQUIRE_OK(on_device.value().reload(vb, ab, cb));
    ZT_REQUIRE_OK(on_host.value().reload(vb, ab, cb));
    // the bytes the device forms are the bytes the host forms, so the block computes the same bits
    ZT_CHECK(same_output(run_joint(on_device.value(), data), out_b));
    ZT_CHECK(same_output(run_joint(on_host.value(), data), out_b));
    ZT_CHECK(decoded_as(on_device.value().weight_decode_counts(), kBlockInt8Layers, kBlockLayers - kBlockInt8Layers));  // the gates are floats
    ZT_CHECK(decoded_as(on_host.value().weight_decode_counts(), 0, kBlockLayers));

    // back and forth: the scratch the first reload grew serves the later ones
    ZT_REQUIRE_OK(on_device.value().reload(va, aa, ca));
    ZT_CHECK(same_output(run_joint(on_device.value(), data), out_a));
    ZT_REQUIRE_OK(on_device.value().reload(vb, ab, cb));
    ZT_CHECK(same_output(run_joint(on_device.value(), data), out_b));
    ZT_CHECK(decoded_as(on_device.value().weight_decode_counts(), 3 * kBlockInt8Layers, 3 * (kBlockLayers - kBlockInt8Layers)));

    // asking for the device where a layer is stored as floats is an error that names the layer and the switch, not a quiet fall back
    Result<Ltx25JointBlock> strict = make(va, aa, ca, Decode::Device);
    ZT_REQUIRE_OK(strict);
    ZT_CHECK_ERR_MSG(strict.value().reload(vb, ab, cb), Errc::Unsupported, "attn1.to_gate_logits");
    ZT_CHECK_ERR_MSG(strict.value().reload(vb, ab, cb), Errc::Unsupported, "ZETHUS_WEIGHT_DECODE=device");

    // the diagnostic variable moves the Auto choice and nothing else
    {
      const WeightDecodeCounts before = on_device.value().weight_decode_counts();
      EnvVariable variable("ZETHUS_WEIGHT_DECODE", "host");
      ZT_REQUIRE_OK(on_device.value().reload(va, aa, ca));
      ZT_CHECK(same_output(run_joint(on_device.value(), data), out_a));
      ZT_CHECK(decoded_as(on_device.value().weight_decode_counts(), before.device_layers, before.host_layers + kBlockLayers));
      EnvVariable forced("ZETHUS_WEIGHT_DECODE", "device");
      ZT_REQUIRE_OK(on_host.value().reload(va, aa, ca));  // an option that is not Auto wins over the variable
      ZT_CHECK(decoded_as(on_host.value().weight_decode_counts(), 0, 2 * kBlockLayers));
    }

    // rows that cannot be read are the source's error to report, named by the layer and not hidden behind the host decode; rows of another
    // shape, with scales missing, or a layer that gains a bias, are refused by the layer's name
    {
      Int8Block damaged(shape.video, 51, false);
      damaged.edit = [](LinearSlot slot, QuantizedLinear&) -> Status {
        if (slot == LinearSlot::Attn1Q) return make_error(Errc::Corrupt, "the rows are damaged");
        return {};
      };
      ZT_CHECK_ERR_MSG(on_device.value().reload(damaged, ab, cb), Errc::Corrupt, "attn1.to_q");
      ZT_CHECK_ERR_MSG(on_device.value().reload(damaged, ab, cb), Errc::Corrupt, "the rows are damaged");
      damaged.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
        if (slot == LinearSlot::Attn2K) w.out_features += 1;
        return {};
      };
      ZT_CHECK_ERR_MSG(on_device.value().reload(damaged, ab, cb), Errc::InvalidArgument, "attn2.to_k");
      damaged.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
        if (slot == LinearSlot::Attn2Out) w.scale.pop_back();
        return {};
      };
      ZT_CHECK_ERR_MSG(on_device.value().reload(damaged, ab, cb), Errc::InvalidArgument, "attn2.to_out.0");
      damaged.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
        if (slot == LinearSlot::FfIn) w.bias.assign(w.out_features, 0.5F);
        return {};
      };
      ZT_CHECK_ERR_MSG(on_device.value().reload(damaged, ab, cb), Errc::InvalidArgument, "has a bias");
    }

    // after a refusal part of the new weights may be in place; a reload from good weights makes the block whole again
    ZT_REQUIRE_OK(on_device.value().reload(vb, ab, cb));
    ZT_CHECK(same_output(run_joint(on_device.value(), data), out_b));
  }
}

ZT_TEST(ltx25_joint, the_model_streams_its_blocks_through_one_resident_block_and_the_velocities_are_the_references) {
  const JointDims dims = small_joint();
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 103);
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      RandomJoint weights(dims, 101, int8);
      host::Context ctx = plugin_context();

      // the reference: every block made new, as the engine did before (which the variable asks for)
      JointResult reference;
      {
        EnvVariable variable("ZETHUS_LTX_STREAM", "recreate");
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights);
        ZT_REQUIRE_OK(model);
        Result<JointResult> run = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(run);
        reference = std::move(run).value();
        ZT_CHECK(decoded_as(model.value().weight_decode_counts(), 0, 0));  // nothing is kept to reload
      }

      // the default: one block, made for the first index and reloaded for each of the others and for the next run
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights);
      ZT_REQUIRE_OK(model);
      Result<JointResult> first = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(first);
      ZT_CHECK(same_bits(first.value().video_velocity, reference.video_velocity));
      ZT_CHECK(same_bits(first.value().audio_velocity, reference.audio_velocity));
      const std::uint64_t int8_layers = int8 ? kBlockInt8Layers : 0, other_layers = kBlockLayers - int8_layers;
      ZT_CHECK(decoded_as(model.value().weight_decode_counts(), (kLayers - 1) * int8_layers, (kLayers - 1) * other_layers));
      Result<JointResult> second = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(second);
      ZT_CHECK(same_bits(second.value().video_velocity, reference.video_velocity));
      ZT_CHECK(same_bits(second.value().audio_velocity, reference.audio_velocity));
      ZT_CHECK(decoded_as(model.value().weight_decode_counts(), (2 * kLayers - 1) * int8_layers, (2 * kLayers - 1) * other_layers));

      // the option wins over the variable, and "recreate" is the old path for good
      BlockOptions recreate;
      recreate.residency = BlockOptions::Residency::Recreate;
      Result<Ltx25JointModel> remade = Ltx25JointModel::create(ctx, dims, act, weights, recreate);
      ZT_REQUIRE_OK(remade);
      EnvVariable variable("ZETHUS_LTX_STREAM", "resident");
      Result<JointResult> third = remade.value().run(data.view(), false);
      ZT_REQUIRE_OK(third);
      ZT_CHECK(same_bits(third.value().video_velocity, reference.video_velocity));
      ZT_CHECK(decoded_as(remade.value().weight_decode_counts(), 0, 0));
    }
  }
}

// ================================================================================================ streaming the blocks ahead

// The weights of block i + 1 are queued to the device while block i is computed (the copy stream, the marks and the fences of ABI 1.10, which the mock
// backend holds to the same ordering rules as a device: a copy that could overtake the work that reads what it replaces, or work that reads what a copy
// writes before a fence has covered it, is an error), and the two streams stay on the device from one block to the next. Every weight is the same
// bytes and every operation the same, so the velocities are the same bits as the reload path's.
ZT_TEST(ltx25_joint, the_blocks_streamed_ahead_give_the_velocities_of_the_reloaded_blocks_bit_for_bit) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 5;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 121);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 123, 3, 7);  // another size of sequence: the scratch buffers are made again
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 119, int8);

      // the reference: every block's weights written into the resident block before it runs
      JointResult want, want_other;
      {
        const EnvVariable off("ZETHUS_LTX_PIPELINE", "off");
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights);
        ZT_REQUIRE_OK(model);
        Result<JointResult> a = model.value().run(data.view(), false);
        Result<JointResult> b = model.value().run(other.view(), false);
        ZT_REQUIRE_OK(a);
        ZT_REQUIRE_OK(b);
        ZT_CHECK_EQ(a.value().blocks_streamed_ahead, std::uint32_t{0});
        ZT_CHECK_EQ(b.value().blocks_streamed_ahead, std::uint32_t{0});
        want = std::move(a).value();
        want_other = std::move(b).value();
      }
      ZT_CHECK(want.video_velocity.size() != want_other.video_velocity.size());

      // the default: block 0 makes the model's block (the way every forward made it before), the others stream; then every block does
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights);
      ZT_REQUIRE_OK(model);
      weights.video().requested.clear();
      weights.audio().requested.clear();
      weights.requested_cross.clear();
      const std::uint64_t int8_layers = int8 ? kBlockInt8Layers : 0, other_layers = kBlockLayers - int8_layers;
      const struct {
        const ModelData* in;
        const JointResult* expected;
        std::uint32_t streamed;
      } passes[] = {{&data, &want, blocks - 1}, {&data, &want, blocks}, {&other, &want_other, blocks}, {&data, &want, blocks}, {&other, &want_other, blocks}};
      std::uint64_t forward = 0;
      for (const auto& pass : passes) {
        Result<JointResult> run = model.value().run(pass.in->view(), false);
        ZT_REQUIRE_OK(run);
        ++forward;
        ZT_CHECK_EQ(run.value().blocks_streamed_ahead, pass.streamed);
        ZT_CHECK(same_bits(run.value().video_velocity, pass.expected->video_velocity));
        ZT_CHECK(same_bits(run.value().audio_velocity, pass.expected->audio_velocity));
        // the layers are decoded as the reloads decode them: int8 rows on the device, floats and decoded values as they are
        const std::uint64_t activated = forward * blocks - 1;
        ZT_CHECK(decoded_as(model.value().weight_decode_counts(), activated * int8_layers, activated * other_layers));
      }
      // each block's weights are read once per forward, in order, whichever way the forward goes about it
      std::vector<std::uint32_t> in_order;
      for (std::uint64_t f = 0; f < forward; ++f) {
        for (std::uint32_t i = 0; i < blocks; ++i) in_order.push_back(i);
      }
      ZT_CHECK(weights.video().requested == in_order);
      ZT_CHECK(weights.audio().requested == in_order);
      ZT_CHECK(weights.requested_cross == in_order);

      // a run that captures the stages reads each block between its parts and does not stream; it is the reference's own run
      Result<JointResult> captured = model.value().run(data.view(), true);
      ZT_REQUIRE_OK(captured);
      ZT_CHECK_EQ(captured.value().blocks_streamed_ahead, std::uint32_t{0});
      ZT_CHECK(same_bits(captured.value().video_velocity, want.video_velocity));
      // and the model streams again after it
      Result<JointResult> after = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(after);
      ZT_CHECK_EQ(after.value().blocks_streamed_ahead, blocks);
      ZT_CHECK(same_bits(after.value().video_velocity, want.video_velocity));
    }
  }
}

// Whether a forward streams is the option's to say, then the diagnostic variable's; the velocities do not depend on it.
ZT_TEST(ltx25_joint, the_option_decides_whether_the_blocks_stream_ahead_and_wins_over_the_variable) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 3;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 125);
  RandomJoint weights(dims, 127, true);
  host::Context ctx = plugin_context();
  const std::uint32_t blocks = dims.video.layers;

  const auto run_with = [&](BlockOptions::StreamAhead choice, const char* variable) {
    BlockOptions options;
    options.stream_ahead = choice;
    const EnvVariable env("ZETHUS_LTX_PIPELINE", variable);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, options);
    ZT_REQUIRE_OK(model);
    Result<JointResult> first = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(first);
    Result<JointResult> second = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(second);
    ZT_CHECK(same_bits(first.value().video_velocity, second.value().video_velocity));
    return std::make_pair(std::move(first).value(), std::move(second).value());
  };
  using Choice = BlockOptions::StreamAhead;
  const auto reference = run_with(Choice::Off, "");
  ZT_CHECK_EQ(reference.first.blocks_streamed_ahead, std::uint32_t{0});
  ZT_CHECK_EQ(reference.second.blocks_streamed_ahead, std::uint32_t{0});

  const auto automatic = run_with(Choice::Auto, "");
  ZT_CHECK_EQ(automatic.first.blocks_streamed_ahead, blocks - 1);
  ZT_CHECK_EQ(automatic.second.blocks_streamed_ahead, blocks);
  ZT_CHECK(same_bits(automatic.second.video_velocity, reference.second.video_velocity));
  ZT_CHECK(same_bits(automatic.second.audio_velocity, reference.second.audio_velocity));

  // the variable moves Auto and only Auto
  const auto variable_off = run_with(Choice::Auto, "off");
  ZT_CHECK_EQ(variable_off.second.blocks_streamed_ahead, std::uint32_t{0});
  ZT_CHECK(same_bits(variable_off.second.video_velocity, reference.second.video_velocity));
  const auto variable_zero = run_with(Choice::Auto, "0");
  ZT_CHECK_EQ(variable_zero.second.blocks_streamed_ahead, std::uint32_t{0});
  const auto variable_on = run_with(Choice::Auto, "on");
  ZT_CHECK_EQ(variable_on.second.blocks_streamed_ahead, blocks);
  const auto option_off = run_with(Choice::Off, "on");
  ZT_CHECK_EQ(option_off.second.blocks_streamed_ahead, std::uint32_t{0});
  const auto option_on = run_with(Choice::On, "off");
  ZT_CHECK_EQ(option_on.first.blocks_streamed_ahead, blocks - 1);
  ZT_CHECK_EQ(option_on.second.blocks_streamed_ahead, blocks);
  ZT_CHECK(same_bits(option_on.second.audio_velocity, reference.second.audio_velocity));

  // a model that keeps no block has nothing to stream into: it is the reference path whatever is asked
  BlockOptions recreate;
  recreate.residency = BlockOptions::Residency::Recreate;
  recreate.stream_ahead = Choice::On;
  Result<Ltx25JointModel> remade = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, recreate);
  ZT_REQUIRE_OK(remade);
  Result<JointResult> remade_run = remade.value().run(data.view(), false);
  ZT_REQUIRE_OK(remade_run);
  ZT_CHECK_EQ(remade_run.value().blocks_streamed_ahead, std::uint32_t{0});
  ZT_CHECK(same_bits(remade_run.value().video_velocity, reference.second.video_velocity));
}

// A forward that is cancelled, or whose weights cannot be read, at any point leaves a model that runs the next forward to the reference's bits:
// what was queued is waited for before the error comes back, the weights that were on their way are written again, and the streams that were on
// the device are not taken for the next forward's.
ZT_TEST(ltx25_joint, a_forward_streamed_ahead_that_stops_or_fails_leaves_a_model_that_runs_the_next_one) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 133);
  const std::uint32_t blocks = dims.video.layers;
  for (const bool int8 : {false, true}) {
    host::Context ctx = plugin_context();
    RandomJoint weights(dims, 131, int8);
    JointResult want;
    {
      const EnvVariable off("ZETHUS_LTX_PIPELINE", "off");
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
      ZT_REQUIRE_OK(model);
      Result<JointResult> run = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(run);
      want = std::move(run).value();
    }

    // how many times a forward asks whether to stop
    std::uint64_t polls = 0;
    {
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
      ZT_REQUIRE_OK(model);
      const JointCancelFn count = [&] {
        ++polls;
        return false;
      };
      Result<JointResult> run = model.value().run(data.view(), false, &count);
      ZT_REQUIRE_OK(run);
      ZT_REQUIRE_OK(model.value().run(data.view(), false, &count));  // the second forward streams every block
    }
    ZT_CHECK(polls > 4ULL * blocks);

    // stopped at every one of the polls: of a model that has no block yet (the first forward), then of one that has
    for (const bool made : {false, true}) {
      for (std::uint64_t stop_at = 1; stop_at <= polls / 2 + 2; ++stop_at) {
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
        ZT_REQUIRE_OK(model);
        if (made) ZT_REQUIRE_OK(model.value().run(data.view(), false));
        std::uint64_t asked = 0;
        const JointCancelFn stop = [&] { return ++asked == stop_at; };
        Result<JointResult> stopped = model.value().run(data.view(), false, &stop);
        if (stopped.ok()) {
          ZT_CHECK(asked < stop_at);  // the forward asked fewer times than the poll it was to stop at
        } else {
          ZT_CHECK_ERR(stopped, Errc::Cancelled);
        }
        Result<JointResult> next = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(next);
        ZT_CHECK(same_bits(next.value().video_velocity, want.video_velocity));
        ZT_CHECK(same_bits(next.value().audio_velocity, want.audio_velocity));
        // every block but the one that made the model's block, which a forward stopped before it had one makes now
        ZT_CHECK(next.value().blocks_streamed_ahead == blocks || next.value().blocks_streamed_ahead == blocks - 1);
      }
    }

    // a block whose weights cannot be read: its video layers (read while the block before it computes), its cross layers, the first block
    for (const std::uint32_t failing : {0U, 2U, blocks - 1}) {
      for (const bool cross : {false, true}) {
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
        ZT_REQUIRE_OK(model);
        ZT_REQUIRE_OK(model.value().run(data.view(), false));
        (cross ? weights.fail_cross : weights.video().fail_block) = failing;
        Result<JointResult> failed = model.value().run(data.view(), false);
        (cross ? weights.fail_cross : weights.video().fail_block) = 0xFFFFFFFFU;
        ZT_CHECK_ERR_MSG(failed, Errc::Io, cross ? "synthetic cross block failure" : "synthetic block failure");
        ZT_CHECK_ERR_MSG(failed, Errc::Io, strf("block %u", failing));
        Result<JointResult> next = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(next);
        ZT_CHECK(same_bits(next.value().video_velocity, want.video_velocity));
        ZT_CHECK(same_bits(next.value().audio_velocity, want.audio_velocity));
        ZT_CHECK_EQ(next.value().blocks_streamed_ahead, blocks);
      }
    }
  }
}

// ================================================================================================== the run-ahead bound

// A forward that has a cancel to ask is drained every few blocks (BlockOptions::run_ahead_ms, run_ahead.hpp), so the poll at the top of a block reads the flag with
// one window of the device's work ahead of it and not the rest of the pass. A drain changes nothing the device computes: the velocities are the same bits with the
// bound, without it, and in a forward that has nothing to ask (which is not drained at all). The mock runs every call at once, so a block costs it microseconds and
// the target that makes a window of one block here is a nanosecond; what the bound does for a device that takes a block's time is run_ahead_test's, against a
// simulated one, and the lease's.
ZT_TEST(ltx25_joint, a_forward_with_a_cancel_to_ask_is_drained_by_the_run_ahead_bound_and_computes_the_same_bits) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 6;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 151);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 153, true);
  const JointCancelFn never = [] { return false; };
  constexpr double kNanosecond = 1e-6;  // in milliseconds: a window of one block on any device

  struct Ran {
    JointResult first, second;
    RunAheadTotals totals;
  };
  const auto run_with = [&](double run_ahead_ms, const char* variable, const JointCancelFn* cancel) {
    BlockOptions options;
    options.run_ahead_ms = run_ahead_ms;
    const EnvVariable env("ZETHUS_LTX_RUN_AHEAD_MS", variable);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, options);
    ZT_REQUIRE_OK(model);
    Result<JointResult> first = model.value().run(data.view(), false, cancel);  // block 0 makes the model's block, the rest stream
    ZT_REQUIRE_OK(first);
    Result<JointResult> second = model.value().run(data.view(), false, cancel);  // every block streams
    ZT_REQUIRE_OK(second);
    return Ran{std::move(first).value(), std::move(second).value(), model.value().run_ahead_totals()};
  };

  // the bound off: nothing is drained and nothing is counted
  const Ran off = run_with(0.0, "", &never);
  ZT_CHECK_EQ(off.first.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(off.second.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(off.second.run_ahead_longest_window_ms, 0.0);
  ZT_CHECK_EQ(off.totals.passes, std::uint64_t{0});
  const JointResult& want = off.second;
  ZT_CHECK_EQ(off.second.blocks_streamed_ahead, blocks);  // the forwards streamed: it is the streaming pass that is paced

  // a window of one block: every block but the last is waited for, in each of the two forwards, and the velocities are the same bits
  const Ran every = run_with(kNanosecond, "", &never);
  ZT_CHECK_EQ(every.first.run_ahead_drains, blocks - 1);
  ZT_CHECK_EQ(every.second.run_ahead_drains, blocks - 1);
  ZT_CHECK_EQ(every.totals.passes, std::uint64_t{2});
  ZT_CHECK_EQ(every.totals.drains, std::uint64_t{2} * (blocks - 1));
  ZT_CHECK(every.second.run_ahead_longest_window_ms > 0.0);
  ZT_CHECK(every.second.run_ahead_wait_seconds >= 0.0);
  ZT_CHECK(every.totals.longest_window_ms >= every.second.run_ahead_longest_window_ms);
  ZT_CHECK(same_bits(every.first.video_velocity, want.video_velocity));
  ZT_CHECK(same_bits(every.first.audio_velocity, want.audio_velocity));
  ZT_CHECK(same_bits(every.second.video_velocity, want.video_velocity));
  ZT_CHECK(same_bits(every.second.audio_velocity, want.audio_velocity));

  // the default (30 ms): the first block of a shape teaches its cost, so the first forward is drained at least once, and never after its last block
  const Ran automatic = run_with(-1.0, "", &never);
  ZT_CHECK(automatic.first.run_ahead_drains >= 1 && automatic.first.run_ahead_drains <= blocks - 1);
  ZT_CHECK(automatic.second.run_ahead_drains <= blocks - 1);
  ZT_CHECK_EQ(automatic.totals.passes, std::uint64_t{2});
  ZT_CHECK(same_bits(automatic.second.video_velocity, want.video_velocity));
  ZT_CHECK(same_bits(automatic.second.audio_velocity, want.audio_velocity));

  // no cancel to ask: nothing is read, so nothing is bounded, whatever the option says
  const Ran silent = run_with(kNanosecond, "", nullptr);
  ZT_CHECK_EQ(silent.first.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(silent.second.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(silent.totals.passes, std::uint64_t{0});
  ZT_CHECK(same_bits(silent.second.video_velocity, want.video_velocity));
  ZT_CHECK(same_bits(silent.second.audio_velocity, want.audio_velocity));

  // and a predicate with nothing in it is no cancel either
  const JointCancelFn empty;
  const Ran blank = run_with(kNanosecond, "", &empty);
  ZT_CHECK_EQ(blank.first.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(blank.second.run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(blank.totals.passes, std::uint64_t{0});
  ZT_CHECK(same_bits(blank.second.video_velocity, want.video_velocity));
  ZT_CHECK(same_bits(blank.second.audio_velocity, want.audio_velocity));

  // the option decides, then the diagnostic variable, and the variable moves only an Auto option
  ZT_CHECK_EQ(run_with(-1.0, "0", &never).second.run_ahead_drains, std::uint32_t{0});          // the variable turns the bound off
  ZT_CHECK_EQ(run_with(-1.0, "0.000001", &never).second.run_ahead_drains, blocks - 1);         // or sets its target
  ZT_CHECK_EQ(run_with(0.0, "0.000001", &never).second.run_ahead_drains, std::uint32_t{0});    // an option of 0 wins over it
  ZT_CHECK_EQ(run_with(kNanosecond, "0", &never).second.run_ahead_drains, blocks - 1);         // and so does an option's target
  // text that is not a number of milliseconds is no setting: Auto stays the default
  for (const char* text : {"banana", "-5", "30ms"}) {
    const Ran named = run_with(-1.0, text, &never);
    ZT_CHECK_EQ(named.totals.passes, std::uint64_t{2});
    ZT_CHECK(named.first.run_ahead_drains >= 1);
  }

  // a model that runs the reload path (it waits for every block itself) is not drained
  BlockOptions reload;
  reload.run_ahead_ms = kNanosecond;
  reload.stream_ahead = BlockOptions::StreamAhead::Off;
  Result<Ltx25JointModel> reloading = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, reload);
  ZT_REQUIRE_OK(reloading);
  Result<JointResult> reloaded = reloading.value().run(data.view(), false, &never);
  ZT_REQUIRE_OK(reloaded);
  ZT_CHECK_EQ(reloaded.value().blocks_streamed_ahead, std::uint32_t{0});
  ZT_CHECK_EQ(reloaded.value().run_ahead_drains, std::uint32_t{0});
  ZT_CHECK_EQ(reloading.value().run_ahead_totals().passes, std::uint64_t{0});
  ZT_CHECK(same_bits(reloaded.value().video_velocity, want.video_velocity));
}

// A forward that is stopped at any of its polls while the bound drains it after every block leaves a model that runs the next one to the same bits: the drain is
// returned from before the poll that stops it, and the pass's account is closed whichever way the pass ends.
ZT_TEST(ltx25_joint, a_forward_drained_after_every_block_that_is_stopped_leaves_a_model_that_runs_the_next_one) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 155);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 157, true);
  BlockOptions tight;
  tight.run_ahead_ms = 1e-6;  // a window of one block

  JointResult want;
  {
    BlockOptions plain;
    plain.run_ahead_ms = 0.0;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, plain);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    want = std::move(run).value();
  }

  // how many times a forward that makes the model's block asks
  std::uint64_t polls = 0;
  {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, tight);
    ZT_REQUIRE_OK(model);
    const JointCancelFn count = [&] {
      ++polls;
      return false;
    };
    ZT_REQUIRE_OK(model.value().run(data.view(), false, &count));
  }
  ZT_CHECK(polls > 4ULL * dims.video.layers);

  for (const bool made : {false, true}) {
    for (std::uint64_t stop_at = 1; stop_at <= polls + 1; ++stop_at) {
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, tight);
      ZT_REQUIRE_OK(model);
      if (made) ZT_REQUIRE_OK(model.value().run(data.view(), false));  // no cancel to ask: not drained, not counted
      std::uint64_t asked = 0;
      const JointCancelFn stop = [&] { return ++asked == stop_at; };
      Result<JointResult> stopped = model.value().run(data.view(), false, &stop);
      if (stopped.ok()) {
        ZT_CHECK(asked < stop_at);  // the forward asked fewer times than the poll it was to stop at
        ZT_CHECK_EQ(model.value().run_ahead_totals().passes, std::uint64_t{1});
      } else {
        ZT_CHECK_ERR(stopped, Errc::Cancelled);
        ZT_CHECK(model.value().run_ahead_totals().passes <= 1);
      }
      const RunAheadTotals after_the_stop = model.value().run_ahead_totals();
      Result<JointResult> next = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(next);
      ZT_CHECK(same_bits(next.value().video_velocity, want.video_velocity));
      ZT_CHECK(same_bits(next.value().audio_velocity, want.audio_velocity));
      // the forward after it asked nothing, so it was not drained and added nothing to the account
      ZT_CHECK_EQ(model.value().run_ahead_totals().passes, after_the_stop.passes);
      ZT_CHECK_EQ(model.value().run_ahead_totals().drains, after_the_stop.drains);
    }
  }
}

// The streaming forward needs one of the backend's two device decodes (the standby set is int8 rows, or the Q6_K blocks of a GGUF source) and room
// for that set. Without either operation an Auto model runs the pass the other way (the layers decoded on the host, as the reload path does it),
// and a pass that insisted on streaming is told why.
ZT_TEST(ltx25_joint, a_backend_without_the_device_decode_runs_the_forward_on_the_reload_path_unless_streaming_was_insisted_on) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 3;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 141);
  RandomJoint weights(dims, 143, true);
  JointResult want;
  {
    host::Context ctx = plugin_context();
    BlockOptions off;
    off.stream_ahead = BlockOptions::StreamAhead::Off;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, off);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    want = std::move(run).value();
  }

  // Both device decodes refused: a backend that predates ABI 1.15 has neither, and the int8 rows of this source and the Q6_K blocks of a GGUF one
  // are then both out of reach.
  const EnvVariable refused("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_DEQUANT_INT8)) + "," +
                                                          std::to_string(static_cast<int>(ZETHUS_OP_DEQUANT_Q6_K)));
  host::Context ctx = plugin_context();
  Result<Ltx25JointModel> automatic = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
  ZT_REQUIRE_OK(automatic);
  for (int pass = 0; pass < 2; ++pass) {
    Result<JointResult> run = automatic.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK_EQ(run.value().blocks_streamed_ahead, std::uint32_t{0});
    ZT_CHECK(same_bits(run.value().video_velocity, want.video_velocity));
    ZT_CHECK(same_bits(run.value().audio_velocity, want.audio_velocity));
  }
  ZT_CHECK_EQ(automatic.value().weight_decode_counts().device_layers, std::uint64_t{0});  // every layer was decoded on the host

  BlockOptions insist;
  insist.stream_ahead = BlockOptions::StreamAhead::On;
  Result<Ltx25JointModel> insisting = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, insist);
  ZT_REQUIRE_OK(insisting);
  Result<JointResult> refused_run = insisting.value().run(data.view(), false);
  ZT_CHECK_ERR_MSG(refused_run, Errc::Unsupported, "DEQUANT_INT8");
  ZT_CHECK_ERR_MSG(refused_run, Errc::Unsupported, "stream ahead");
}

// A joint model of widths where the standby set is megabytes, for a mock device told to have so many.
JointDims scaled_joint(std::uint32_t layers) {
  JointShape s = small_shape();
  s.video.dim = 512;
  s.video.heads = 8;
  s.video.head_dim = 64;
  s.video.ff_dim = 1024;
  s.video.context_dim = 512;
  s.audio.dim = 256;
  s.audio.heads = 4;
  s.audio.head_dim = 64;
  s.audio.ff_dim = 512;
  s.audio.context_dim = 256;
  s.cross.heads = 8;
  s.cross.head_dim = 32;
  JointDims d;
  d.video = small_video_model(s);
  d.audio = small_audio_model(s);
  d.cross = s.cross;
  d.cross_gate_timestep_scale = 500.0F;
  d.cross_max_pos = 12;
  d.video.layers = d.audio.layers = layers;
  return d;
}

// A device with room for the resident block and not for the standby set (the int8 rows of the next block, and the staging that carries them): an
// Auto model runs the pass on the reload path, to the same bits, and does not try again; a pass that insisted on streaming is told it is out of memory.
// The pretend device is the size this binary gave the mock before the plugin was loaded (kMockMegabytes, which the mock reads once): the reload
// path of `scaled_joint` runs in it with two megabytes to spare (it holds about 23), the standby set (four megabytes of int8 rows) does not fit beside it.
ZT_TEST(ltx25_joint, a_device_with_no_room_for_the_standby_weights_runs_the_forward_on_the_reload_path) {
  const JointDims dims = scaled_joint(3);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 145);
  RandomJoint weights(dims, 147, true);

  // what the reload path makes of the pass is the reference; that it runs at all is what the size of the device has to leave room for
  JointResult want;
  {
    host::Context ctx = plugin_context();
    BlockOptions off;
    off.stream_ahead = BlockOptions::StreamAhead::Off;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, off);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    want = std::move(run).value();
  }

  host::Context ctx = plugin_context();
  Result<host::DeviceInfo> device = ctx.info();
  ZT_REQUIRE_OK(device);
  std::printf("  the pretend device holds %.1f MB\n", static_cast<double>(device.value().total_memory_bytes) / (1 << 20));
  {
    Result<Ltx25JointModel> automatic = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(automatic);
    for (int pass = 0; pass < 3; ++pass) {  // the first finds no room and falls back; the others do not try
      Result<JointResult> run = automatic.value().run(data.view(), false);
      ZT_REQUIRE_OK(run);
      ZT_CHECK_EQ(run.value().blocks_streamed_ahead, std::uint32_t{0});
      ZT_CHECK(same_bits(run.value().video_velocity, want.video_velocity));
      ZT_CHECK(same_bits(run.value().audio_velocity, want.audio_velocity));
    }
    if (Result<host::DeviceInfo> now = ctx.info(); now.ok()) {
      std::printf("  with the model's block resident, %.1f MB are free\n", static_cast<double>(now.value().free_memory_bytes) / (1 << 20));
    }
  }

  // a model that insists on streaming, on a device the other model no longer holds anything of
  BlockOptions insist;
  insist.stream_ahead = BlockOptions::StreamAhead::On;
  Result<Ltx25JointModel> insisting = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, insist);
  ZT_REQUIRE_OK(insisting);
  ZT_CHECK_ERR(insisting.value().run(data.view(), false), Errc::OutOfMemory);
}

// A pass that runs out of room part way (the weights of a block the pass has yet to stream cannot be given room, here a source answering that it is
// out of memory the first time it is asked) starts over on the reload path, from its own inputs: the streams that were on the device are not taken
// for the new pass's, and none of it changes the velocities. A pass that insisted on streaming is told, and the model streams the next one.
ZT_TEST(ltx25_joint, a_pass_streamed_ahead_that_runs_out_of_room_part_way_starts_over_on_the_reload_path) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 151);
  const std::uint32_t blocks = dims.video.layers;
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 153, true);
  JointResult want;
  {
    const EnvVariable off("ZETHUS_LTX_PIPELINE", "off");
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    want = std::move(run).value();
  }
  const auto fail_once = [&](std::uint32_t block) {
    weights.video().fail_block = block;
    weights.video().fail_code = Errc::OutOfMemory;
    weights.video().fail_once = true;
  };
  const auto clear = [&] { weights.video().fail_block = 0xFFFFFFFFU; };

  // the weights of block `failing` are asked for while the block before runs: the first of them with the streams still on the host, the others
  // with the streams on the device
  for (std::uint32_t failing = 1; failing < blocks; ++failing) {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(model);
    ZT_REQUIRE_OK(model.value().run(data.view(), false));  // makes the model's block
    fail_once(failing);
    Result<JointResult> fell = model.value().run(data.view(), false);
    clear();
    ZT_REQUIRE_OK(fell);
    ZT_CHECK_EQ(fell.value().blocks_streamed_ahead, std::uint32_t{0});
    ZT_CHECK(same_bits(fell.value().video_velocity, want.video_velocity));
    ZT_CHECK(same_bits(fell.value().audio_velocity, want.audio_velocity));
    Result<JointResult> again = model.value().run(data.view(), false);  // the model does not try to stream again
    ZT_REQUIRE_OK(again);
    ZT_CHECK_EQ(again.value().blocks_streamed_ahead, std::uint32_t{0});
    ZT_CHECK(same_bits(again.value().video_velocity, want.video_velocity));
    ZT_CHECK(same_bits(again.value().audio_velocity, want.audio_velocity));
  }

  // the same, for a pass that insisted on streaming ahead (BlockOptions::stream_ahead): it is told, and the next pass streams
  BlockOptions insist;
  insist.stream_ahead = BlockOptions::StreamAhead::On;
  for (std::uint32_t failing = 1; failing < blocks; ++failing) {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, insist);
    ZT_REQUIRE_OK(model);
    ZT_REQUIRE_OK(model.value().run(data.view(), false));
    fail_once(failing);
    Result<JointResult> told = model.value().run(data.view(), false);
    clear();
    ZT_CHECK_ERR_MSG(told, Errc::OutOfMemory, "synthetic block failure");
    ZT_CHECK_ERR_MSG(told, Errc::OutOfMemory, strf("block %u", failing));
    Result<JointResult> next = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(next);
    ZT_CHECK_EQ(next.value().blocks_streamed_ahead, blocks);
    ZT_CHECK(same_bits(next.value().video_velocity, want.video_velocity));
    ZT_CHECK(same_bits(next.value().audio_velocity, want.audio_velocity));
  }
}

// ======================================================================================= the resident block bank (Z-188)

// With a budget the model keeps, on the device, the standby sets of the blocks it streams: the first pass stages each block as it always did and keeps
// it, and every later pass forms the blocks the bank holds from their sets (the int8 rows decoded on the device and the swaps of an activation) with no
// source read and no copy over the link. A slot is filled by the very prefetch the stream runs, so the layers receive the same bytes and the
// velocities are the streaming path's own bits.

// Options with a bank of `budget` bytes. `headroom` is the free memory the bank leaves alone: the default (8 GiB) is more than this binary's pretend device
// (a few megabytes) holds, which keeps every bank closed, so the tests that want one say how much.
BlockOptions bank_options(std::uint64_t budget, std::uint64_t headroom = 0) {
  BlockOptions options;
  options.resident_bank_bytes = budget;
  options.resident_bank_headroom_bytes = headroom;
  return options;
}

// A joint model whose standby set (the rows of one block) is about a megabyte, in the pretend device's few megabytes: the tests that make the bank
// a measurable part of the device's memory.
JointDims bank_joint(std::uint32_t layers) {
  JointShape s = small_shape();
  s.video.dim = 256;
  s.video.heads = 4;
  s.video.head_dim = 64;
  s.video.ff_dim = 512;
  s.video.context_dim = 256;
  s.audio.dim = 128;
  s.audio.heads = 2;
  s.audio.head_dim = 64;
  s.audio.ff_dim = 256;
  s.audio.context_dim = 128;
  s.cross.heads = 4;
  s.cross.head_dim = 32;
  JointDims d;
  d.video = small_video_model(s);
  d.audio = small_audio_model(s);
  d.cross = s.cross;
  d.cross_gate_timestep_scale = 500.0F;
  d.cross_max_pos = 12;
  d.video.layers = d.audio.layers = layers;
  return d;
}

// What a model that streams its blocks ahead and keeps no bank makes of two sequences: the references of the tests below.
struct StreamedReferences {
  JointResult first, second;
};

StreamedReferences streamed_references(host::Context& ctx, const JointDims& dims, DType act, JointModelWeightSource& weights, const ModelData& a,
                                       const ModelData& b) {
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights);
  ZT_REQUIRE_OK(model);
  Result<JointResult> x = model.value().run(a.view(), false);
  Result<JointResult> y = model.value().run(b.view(), false);
  ZT_REQUIRE_OK(x);
  ZT_REQUIRE_OK(y);
  ZT_CHECK_EQ(x.value().bank_blocks, std::uint32_t{0});
  ZT_CHECK_EQ(y.value().blocks_from_bank, std::uint32_t{0});
  return {std::move(x).value(), std::move(y).value()};
}

std::vector<std::uint32_t> blocks_from(std::uint32_t first, std::uint32_t count) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = first; i < count; ++i) out.push_back(i);
  return out;
}

ZT_TEST(ltx25_joint, a_resident_bank_gives_the_velocities_of_the_streamed_blocks_bit_for_bit_and_reads_the_blocks_it_holds_no_more) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 5;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 161);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 163, 3, 7);  // another size of sequence: the scratch buffers are made again
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 159, int8);
      const StreamedReferences want = streamed_references(ctx, dims, act, weights, data, other);

      // room for every block: the first pass keeps each block it streams, the passes after it form them from the card
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);
      weights.video().requested.clear();
      weights.audio().requested.clear();
      weights.requested_cross.clear();
      const std::uint64_t int8_layers = int8 ? kBlockInt8Layers : 0, other_layers = kBlockLayers - int8_layers;
      const struct {
        const ModelData* in;
        const JointResult* expected;
      } passes[] = {{&data, &want.first}, {&data, &want.first}, {&other, &want.second}, {&data, &want.first}, {&other, &want.second}};
      std::uint64_t forward = 0, bytes = 0;
      for (const auto& pass : passes) {
        Result<JointResult> run = model.value().run(pass.in->view(), false);
        ZT_REQUIRE_OK(run);
        ++forward;
        const JointResult& got = run.value();
        ZT_CHECK(same_bits(got.video_velocity, pass.expected->video_velocity));
        ZT_CHECK(same_bits(got.audio_velocity, pass.expected->audio_velocity));
        ZT_CHECK_EQ(got.bank_blocks, blocks);
        ZT_CHECK_EQ(got.blocks_from_bank, forward == 1 ? std::uint32_t{0} : blocks);
        ZT_CHECK_EQ(got.blocks_streamed_ahead, forward == 1 ? blocks - 1 : std::uint32_t{0});
        ZT_CHECK(got.bank_bytes > 0);
        if (forward == 1) bytes = got.bank_bytes;
        ZT_CHECK_EQ(got.bank_bytes, bytes);
        // every block is activated once in every pass, the first pass's block 0 too (it is staged into the bank and formed from it), and the layers are
        // formed as the reloads form them: int8 rows on the device, floats and decoded values as they are
        ZT_CHECK(decoded_as(model.value().weight_decode_counts(), forward * blocks * int8_layers, forward * blocks * other_layers));
      }
      ZT_CHECK_EQ(model.value().bank_blocks(), blocks);
      ZT_CHECK_EQ(model.value().bank_bytes(), bytes);
      // the sources: each block was read once and block 0 twice (the model's block was made from it, and the bank's first slot was staged from it);
      // the passes after the first read nothing
      std::vector<std::uint32_t> reads{0};
      for (const std::uint32_t i : blocks_from(0, blocks)) reads.push_back(i);
      ZT_CHECK(weights.video().requested == reads);
      ZT_CHECK(weights.audio().requested == reads);
      ZT_CHECK(weights.requested_cross == reads);

      // a run that captures the stages reloads each block into the model's block between its parts; the bank is as it was after it, and serves the next pass
      Result<JointResult> captured = model.value().run(data.view(), true);
      ZT_REQUIRE_OK(captured);
      ZT_CHECK_EQ(captured.value().blocks_from_bank, std::uint32_t{0});
      ZT_CHECK(same_bits(captured.value().video_velocity, want.first.video_velocity));
      ZT_CHECK_EQ(model.value().bank_blocks(), blocks);
      Result<JointResult> served = model.value().run(other.view(), false);
      ZT_REQUIRE_OK(served);
      ZT_CHECK_EQ(served.value().blocks_from_bank, blocks);
      ZT_CHECK(same_bits(served.value().video_velocity, want.second.video_velocity));
      ZT_CHECK(same_bits(served.value().audio_velocity, want.second.audio_velocity));

      // giving the bank back returns what it held to the card, and the model streams from then on as it did without a bank (the bank does not grow again)
      Result<host::DeviceInfo> held = ctx.info();
      ZT_REQUIRE_OK(held);
      model.value().release_bank();
      Result<host::DeviceInfo> given = ctx.info();
      ZT_REQUIRE_OK(given);
      std::printf("  the bank held %llu bytes; releasing it freed %llu\n", static_cast<unsigned long long>(bytes),
                  static_cast<unsigned long long>(given.value().free_memory_bytes - held.value().free_memory_bytes));
      ZT_CHECK(given.value().free_memory_bytes >= held.value().free_memory_bytes + bytes);
      ZT_CHECK_EQ(model.value().bank_blocks(), std::uint32_t{0});
      ZT_CHECK_EQ(model.value().bank_bytes(), std::uint64_t{0});
      for (int pass = 0; pass < 2; ++pass) {
        Result<JointResult> streamed = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(streamed);
        ZT_CHECK_EQ(streamed.value().bank_blocks, std::uint32_t{0});
        ZT_CHECK_EQ(streamed.value().blocks_from_bank, std::uint32_t{0});
        ZT_CHECK_EQ(streamed.value().blocks_streamed_ahead, blocks);
        ZT_CHECK(same_bits(streamed.value().video_velocity, want.first.video_velocity));
        ZT_CHECK(same_bits(streamed.value().audio_velocity, want.first.audio_velocity));
      }
    }
  }
}

// The budget is the bank's size: the blocks that fit it are kept and formed from the card, the blocks after them stream as they did, and a budget
// that holds not even one block keeps no bank (the first block says how large they all are).
ZT_TEST(ltx25_joint, the_budget_decides_how_many_blocks_the_resident_bank_holds_and_the_blocks_after_them_stream_as_before) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 5;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 165);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 167, 3, 7);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 169, true);
  const StreamedReferences want = streamed_references(ctx, dims, DType::BF16, weights, data, other);

  // the size of one slot: a bank with room for every block holds blocks of one size
  std::uint64_t slot = 0;
  {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 30));
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK_EQ(run.value().bank_blocks, blocks);
    ZT_CHECK_EQ(run.value().bank_bytes % blocks, std::uint64_t{0});
    slot = run.value().bank_bytes / blocks;
  }
  ZT_REQUIRE(slot > 0);
  std::printf("  one slot of the bank holds %llu bytes\n", static_cast<unsigned long long>(slot));

  struct Case {
    std::uint64_t budget;
    std::uint32_t held;
  };
  for (const Case& c : {Case{slot - 1, 0}, Case{slot, 1}, Case{2 * slot + slot / 2, 2}, Case{4 * slot + slot - 1, 4}, Case{5 * slot, 5}, Case{1ULL << 40, 5}}) {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(c.budget));
    ZT_REQUIRE_OK(model);
    for (int pass = 1; pass <= 4; ++pass) {
      const ModelData& in = pass == 3 ? other : data;
      const JointResult& expected = pass == 3 ? want.second : want.first;
      const std::size_t before_video = weights.video().requested.size(), before_cross = weights.requested_cross.size();
      Result<JointResult> run = model.value().run(in.view(), false);
      ZT_REQUIRE_OK(run);
      const JointResult& got = run.value();
      ZT_CHECK(same_bits(got.video_velocity, expected.video_velocity));
      ZT_CHECK(same_bits(got.audio_velocity, expected.audio_velocity));
      ZT_CHECK_EQ(got.bank_blocks, c.held);
      ZT_CHECK_EQ(got.bank_bytes, std::uint64_t{c.held} * slot);
      ZT_CHECK_EQ(got.blocks_from_bank, pass == 1 ? std::uint32_t{0} : c.held);
      ZT_CHECK_EQ(got.blocks_streamed_ahead, pass == 1 ? blocks - 1 : blocks - c.held);
      if (pass == 2) {
        // the blocks the bank holds are not read; the others are, once each and in order
        const std::vector<std::uint32_t> tail = blocks_from(c.held, blocks);
        ZT_CHECK(std::vector<std::uint32_t>(weights.video().requested.begin() + static_cast<std::ptrdiff_t>(before_video),
                                            weights.video().requested.end()) == tail);
        ZT_CHECK(std::vector<std::uint32_t>(weights.requested_cross.begin() + static_cast<std::ptrdiff_t>(before_cross), weights.requested_cross.end()) ==
                 tail);
      }
    }
  }

  // no bank without the streaming it is made of
  {
    BlockOptions options = bank_options(1ULL << 30);
    options.stream_ahead = BlockOptions::StreamAhead::Off;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, options);
    ZT_REQUIRE_OK(model);
    for (int pass = 0; pass < 2; ++pass) {
      Result<JointResult> run = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(run);
      ZT_CHECK_EQ(run.value().bank_blocks, std::uint32_t{0});
      ZT_CHECK_EQ(run.value().blocks_from_bank, std::uint32_t{0});
      ZT_CHECK_EQ(run.value().blocks_streamed_ahead, std::uint32_t{0});
      ZT_CHECK(same_bits(run.value().video_velocity, want.first.video_velocity));
    }
  }

  // and with the default headroom (more free memory than this device has) no bank either, and not a block staged for nothing
  {
    BlockOptions options;
    options.resident_bank_bytes = 1ULL << 30;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, options);
    ZT_REQUIRE_OK(model);
    weights.video().requested.clear();
    for (int pass = 1; pass <= 2; ++pass) {
      Result<JointResult> run = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(run);
      ZT_CHECK_EQ(run.value().bank_blocks, std::uint32_t{0});
      ZT_CHECK_EQ(run.value().blocks_streamed_ahead, pass == 1 ? blocks - 1 : blocks);
      ZT_CHECK(same_bits(run.value().video_velocity, want.first.video_velocity));
    }
    std::vector<std::uint32_t> twice = blocks_from(0, blocks);
    for (const std::uint32_t i : blocks_from(0, blocks)) twice.push_back(i);
    ZT_CHECK(weights.video().requested == twice);
  }
}

// What stops the bank before the budget does is the card's own free memory: a block joins the bank while the memory that is free is at least a block
// and the headroom, and the headroom is what keeps the rest of the job (the decodes that follow, the working buffers of a larger pass) its room.
ZT_TEST(ltx25_joint, the_free_memory_the_headroom_leaves_decides_how_many_blocks_the_resident_bank_holds) {
  const JointDims dims = bank_joint(8);
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 171);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 173, true);
  JointResult want;
  {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    want = std::move(run).value();
  }

  // the size of a slot, and the room that is left with every block in the bank
  std::uint64_t slot = 0, free_full = 0;
  {
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 40));
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK_EQ(run.value().bank_blocks, blocks);
    slot = run.value().bank_bytes / blocks;
    Result<host::DeviceInfo> info = ctx.info();
    ZT_REQUIRE_OK(info);
    free_full = info.value().free_memory_bytes;
  }
  std::printf("  one slot holds %.2f MB; %.2f MB are free with all %u blocks in the bank\n", static_cast<double>(slot) / (1 << 20),
              static_cast<double>(free_full) / (1 << 20), blocks);
  ZT_REQUIRE(slot > (1U << 18));  // the margins below are half a slot: far above the few bytes the allocator rounds sizes by

  // free memory before the slot that is next is S + headroom or more: a headroom of free_full + (blocks - k - 1) S + S / 2 lets slots 0 to k - 1 in
  for (std::uint32_t k = 1; k < blocks; ++k) {
    const std::uint64_t headroom = free_full + (blocks - k - 1ULL) * slot + slot / 2;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 40, headroom));
    ZT_REQUIRE_OK(model);
    for (int pass = 1; pass <= 2; ++pass) {
      Result<JointResult> run = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(run);
      ZT_CHECK_EQ(run.value().bank_blocks, k);
      ZT_CHECK_EQ(run.value().blocks_from_bank, pass == 1 ? std::uint32_t{0} : k);
      ZT_CHECK(same_bits(run.value().video_velocity, want.video_velocity));
      ZT_CHECK(same_bits(run.value().audio_velocity, want.audio_velocity));
    }
  }

  // a headroom beyond everything that is free: no bank, and block 0 is not even offered to one (it is read once)
  {
    Result<host::DeviceInfo> start = ctx.info();
    ZT_REQUIRE_OK(start);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 40, start.value().free_memory_bytes + 1));
    ZT_REQUIRE_OK(model);
    weights.video().requested.clear();
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK_EQ(run.value().bank_blocks, std::uint32_t{0});
    ZT_CHECK(weights.video().requested == blocks_from(0, blocks));
    ZT_CHECK(same_bits(run.value().video_velocity, want.video_velocity));
  }
}

// A bank is never what makes a pass fail. With no headroom it takes the card's memory block after block until a block does not fit, and the pass that
// was filling it goes on without it (nothing is left over for the stream's own standby set either: the bank is given up and the pass starts over).
ZT_TEST(ltx25_joint, a_bank_that_takes_the_devices_last_memory_is_given_up_and_the_pass_runs_on_without_it) {
  // layers enough that the bank cannot hold them: the pretend device's memory over a slot, and three more
  std::uint32_t layers = 0;
  {
    host::Context ctx = plugin_context();
    const JointDims probe = bank_joint(2);
    const ModelData data = make_model_data(probe, 0.9F, 0.6F, 175);
    RandomJoint weights(probe, 177, true);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, probe, DType::BF16, weights, bank_options(1ULL << 40));
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_REQUIRE(run.value().bank_blocks == 2 && run.value().bank_bytes > 0);
    Result<host::DeviceInfo> info = ctx.info();
    ZT_REQUIRE_OK(info);
    layers = static_cast<std::uint32_t>(info.value().total_memory_bytes / (run.value().bank_bytes / 2)) + 3;
  }
  const JointDims dims = bank_joint(layers);
  const std::uint32_t blocks = dims.video.layers;
  std::printf("  %u blocks of the pretend device's size\n", blocks);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 179);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 181, 3, 7);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 183, true);
  const StreamedReferences want = streamed_references(ctx, dims, DType::BF16, weights, data, other);

  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 40));
  ZT_REQUIRE_OK(model);
  for (int pass = 1; pass <= 3; ++pass) {
    Result<JointResult> run = model.value().run((pass == 2 ? other : data).view(), false);
    ZT_REQUIRE_OK(run);
    const JointResult& expected = pass == 2 ? want.second : want.first;
    ZT_CHECK(same_bits(run.value().video_velocity, expected.video_velocity));
    ZT_CHECK(same_bits(run.value().audio_velocity, expected.audio_velocity));
    ZT_CHECK_EQ(run.value().bank_blocks, std::uint32_t{0});
    ZT_CHECK_EQ(run.value().blocks_from_bank, std::uint32_t{0});
    ZT_CHECK_EQ(run.value().blocks_streamed_ahead, blocks);  // the pass that started over streamed every block, and the model streams on
    ZT_CHECK_EQ(model.value().bank_blocks(), std::uint32_t{0});
  }
}

// A bank that stands and a pass that needs buffers the card no longer has (a longer sequence: the working buffers are made again): the bank is given up
// to make room, the pass starts over without it and gives the same bits.
ZT_TEST(ltx25_joint, a_pass_that_needs_the_room_the_bank_holds_gives_the_bank_up_and_runs) {
  const JointDims dims = bank_joint(6);
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 185);
  const ModelData longer = make_model_data(dims, 0.4F, 0.7F, 187, 40, 40);  // 160 video tokens: working buffers of hundreds of kilobytes each
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 189, true);
  const StreamedReferences want = streamed_references(ctx, dims, DType::BF16, weights, data, longer);

  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 40));
  ZT_REQUIRE_OK(model);
  Result<JointResult> first = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(first);
  ZT_CHECK_EQ(first.value().bank_blocks, blocks);
  ZT_CHECK(same_bits(first.value().video_velocity, want.first.video_velocity));

  // all but 64 KB of what is left is taken by something else
  Result<host::DeviceInfo> info = ctx.info();
  ZT_REQUIRE_OK(info);
  ZT_REQUIRE(info.value().free_memory_bytes > (1U << 20));
  Result<host::Buffer> ballast = ctx.allocate(info.value().free_memory_bytes - 65536);
  ZT_REQUIRE_OK(ballast);

  Result<JointResult> second = model.value().run(longer.view(), false);
  ZT_REQUIRE_OK(second);
  ZT_CHECK(same_bits(second.value().video_velocity, want.second.video_velocity));
  ZT_CHECK(same_bits(second.value().audio_velocity, want.second.audio_velocity));
  ZT_CHECK_EQ(second.value().bank_blocks, std::uint32_t{0});
  ZT_CHECK_EQ(second.value().blocks_from_bank, std::uint32_t{0});
  ZT_CHECK_EQ(second.value().blocks_streamed_ahead, blocks);
  ZT_CHECK_EQ(model.value().bank_blocks(), std::uint32_t{0});
  // and the model streams the passes after it, the bank not coming back
  Result<JointResult> third = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(third);
  ZT_CHECK_EQ(third.value().bank_blocks, std::uint32_t{0});
  ZT_CHECK_EQ(third.value().blocks_streamed_ahead, blocks);
  ZT_CHECK(same_bits(third.value().video_velocity, want.first.video_velocity));
}

// A pass that stops (the poll answers yes) or fails (a source) while it is filling the bank leaves the slots that were filled whole; the next pass
// forms those blocks from the bank, goes on filling it from the block after them, and gives the same bits as a pass that was never stopped.
ZT_TEST(ltx25_joint, a_pass_stopped_or_failed_while_it_fills_the_bank_leaves_whole_slots_and_the_next_pass_goes_on) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 191);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 193, 3, 7);
  for (const bool int8 : {false, true}) {
    host::Context ctx = plugin_context();
    RandomJoint weights(dims, 195, int8);
    const StreamedReferences want = streamed_references(ctx, dims, DType::BF16, weights, data, other);

    // how many times a pass asks whether to stop, with the bank filling
    std::uint64_t polls = 0;
    {
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);
      const JointCancelFn count = [&] {
        ++polls;
        return false;
      };
      ZT_REQUIRE_OK(model.value().run(data.view(), false, &count));
    }
    ZT_CHECK(polls > blocks);

    // stopped at every one of the polls
    std::uint32_t most = 0, fewest = blocks;
    for (std::uint64_t stop_at = 1; stop_at <= polls; ++stop_at) {
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);
      std::uint64_t asked = 0;
      const JointCancelFn stop = [&] { return ++asked == stop_at; };
      Result<JointResult> stopped = model.value().run(data.view(), false, &stop);
      if (!stopped.ok()) ZT_CHECK_ERR(stopped, Errc::Cancelled);
      const std::uint32_t held = model.value().bank_blocks();
      ZT_CHECK(held <= blocks);
      most = std::max(most, held);
      fewest = std::min(fewest, held);
      Result<JointResult> next = model.value().run(other.view(), false);
      ZT_REQUIRE_OK(next);
      ZT_CHECK(same_bits(next.value().video_velocity, want.second.video_velocity));
      ZT_CHECK(same_bits(next.value().audio_velocity, want.second.audio_velocity));
      ZT_CHECK_EQ(next.value().blocks_from_bank, held);  // the slots the stopped pass left are served, and the ones after them are filled now
      ZT_CHECK_EQ(next.value().bank_blocks, blocks);
      Result<JointResult> served = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(served);
      ZT_CHECK(same_bits(served.value().video_velocity, want.first.video_velocity));
      ZT_CHECK_EQ(served.value().blocks_from_bank, blocks);
    }
    ZT_CHECK_EQ(fewest, std::uint32_t{0});  // stopped before the first slot
    ZT_CHECK(most >= blocks - 1);           // and with all but the last block's slot

    // a block whose weights cannot be read (its video layers, read while the block before it computes, or its cross layers), the first block and the last
    for (const std::uint32_t failing : {0U, 1U, 2U, blocks - 1}) {
      for (const bool cross : {false, true}) {
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 30));
        ZT_REQUIRE_OK(model);
        (cross ? weights.fail_cross : weights.video().fail_block) = failing;
        Result<JointResult> failed = model.value().run(data.view(), false);
        (cross ? weights.fail_cross : weights.video().fail_block) = 0xFFFFFFFFU;
        ZT_CHECK_ERR(failed, Errc::Io);
        ZT_CHECK(model.value().bank_blocks() <= failing);  // the blocks before the one that failed, at most
        const std::uint32_t held = model.value().bank_blocks();
        Result<JointResult> next = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(next);
        ZT_CHECK(same_bits(next.value().video_velocity, want.first.video_velocity));
        ZT_CHECK(same_bits(next.value().audio_velocity, want.first.audio_velocity));
        ZT_CHECK_EQ(next.value().blocks_from_bank, held);
        ZT_CHECK_EQ(next.value().bank_blocks, blocks);
      }
    }
  }
}

// The joint block's own streaming calls, one block with two sets of weights: the prefetch is the reload's weights, the activation is the moment they
// become the block's, and the block runs the weights it had until then.
ZT_TEST(ltx25_joint, a_prefetched_block_becomes_the_reloaded_block_at_its_activation_and_refuses_what_does_not_fit) {
  using Decode = BlockOptions::WeightDecode;
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 97);
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomBlock fa(shape.video, 61, false), fb(shape.video, 71, false), faa(shape.audio, 62, true), fab(shape.audio, 72, true);
      RandomCross fca(shape.video, shape.audio, shape.cross, 63), fcb(shape.video, shape.audio, shape.cross, 73);
      Int8Block ia(shape.video, 61, false), ib(shape.video, 71, false), iaa(shape.audio, 62, true), iab(shape.audio, 72, true);
      Int8Cross ica(shape.video, shape.audio, shape.cross, 63), icb(shape.video, shape.audio, shape.cross, 73);
      BlockWeightSource& va = int8 ? static_cast<BlockWeightSource&>(ia) : fa;
      BlockWeightSource& vb = int8 ? static_cast<BlockWeightSource&>(ib) : fb;
      BlockWeightSource& aa = int8 ? static_cast<BlockWeightSource&>(iaa) : faa;
      BlockWeightSource& ab = int8 ? static_cast<BlockWeightSource&>(iab) : fab;
      CrossWeightSource& ca = int8 ? static_cast<CrossWeightSource&>(ica) : fca;
      CrossWeightSource& cb = int8 ? static_cast<CrossWeightSource&>(icb) : fcb;
      const auto make = [&](BlockWeightSource& v, BlockWeightSource& a, CrossWeightSource& c, Decode decode) {
        BlockOptions options;
        options.weight_decode = decode;
        return Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, act, v, a, c, options);
      };

      Result<Ltx25JointBlock> fresh_a = make(va, aa, ca, Decode::Host);
      Result<Ltx25JointBlock> fresh_b = make(vb, ab, cb, Decode::Host);
      ZT_REQUIRE_OK(fresh_a);
      ZT_REQUIRE_OK(fresh_b);
      const JointBlockResult out_a = run_joint(fresh_a.value(), data), out_b = run_joint(fresh_b.value(), data);
      ZT_CHECK(!same_output(out_a, out_b));

      Result<Ltx25JointBlock> made = make(va, aa, ca, Decode::Auto);
      ZT_REQUIRE_OK(made);
      Ltx25JointBlock& block = made.value();
      ZT_CHECK(block.can_prefetch());
      ZT_CHECK(!block.has_prefetched());
      ZT_CHECK_ERR_MSG(block.activate_prefetched(), Errc::Internal, "none had been prefetched");

      // the block runs a's weights until b's are activated
      ZT_REQUIRE_OK(block.prefetch(vb, ab, cb, 0));
      ZT_CHECK(block.has_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(!block.has_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      ZT_CHECK_ERR_MSG(block.activate_prefetched(), Errc::Internal, "none had been prefetched");
      // the int8 layers were formed on the device, the others went up as they are
      const std::uint64_t int8_layers = int8 ? kBlockInt8Layers : 0;
      ZT_CHECK(decoded_as(block.weight_decode_counts(), int8_layers, kBlockLayers - int8_layers));

      // back to a, and b again, with the same standby set
      ZT_REQUIRE_OK(block.prefetch(va, aa, ca, 0));
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_REQUIRE_OK(block.prefetch(vb, ab, cb, 0));
      ZT_REQUIRE_OK(block.prefetch(vb, ab, cb, 0));  // twice: the standby set is written over, and one activation is enough
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      ZT_CHECK(decoded_as(block.weight_decode_counts(), 3 * int8_layers, 3 * (kBlockLayers - int8_layers)));

      // the host's decode, asked for, makes the same bits
      Result<Ltx25JointBlock> on_host = make(va, aa, ca, Decode::Host);
      ZT_REQUIRE_OK(on_host);
      ZT_REQUIRE_OK(on_host.value().prefetch(vb, ab, cb, 0));
      ZT_REQUIRE_OK(on_host.value().activate_prefetched());
      ZT_CHECK(same_output(run_joint(on_host.value(), data), out_b));
      ZT_CHECK(decoded_as(on_host.value().weight_decode_counts(), 0, kBlockLayers));

      // a layer of another shape in either stream or in the cross attention, a norm of another width, a table that is missing: refused by name, and
      // nothing is activated
      {
        BlockDims wider = shape.video;
        wider.ff_dim += 4;
        RandomBlock wide_video(wider, 74, false);
        ZT_CHECK_ERR_MSG(block.prefetch(wide_video, ab, cb, 0), Errc::InvalidArgument, "ff.net.0.proj");
        ZT_CHECK_ERR_MSG(block.prefetch(wide_video, ab, cb, 0), Errc::InvalidArgument, "video stream");
        ZT_CHECK(!block.has_prefetched());
        ZT_CHECK_ERR_MSG(block.activate_prefetched(), Errc::Internal, "none had been prefetched");
        RandomCross short_norm(shape.video, shape.audio, shape.cross, 75);
        short_norm.edit_direction = CrossDirection::AudioToVideo;
        short_norm.edit_vector_slot = CrossVectorSlot::KeyNorm;
        short_norm.edit_vector = [](std::vector<float>& v) { v.pop_back(); };
        ZT_CHECK_ERR_MSG(block.prefetch(vb, ab, short_norm, 0), Errc::InvalidArgument, "audio_to_video_attn.k_norm.weight");
        RandomCross no_table(shape.video, shape.audio, shape.cross, 76);
        no_table.fail_table = true;
        ZT_CHECK_ERR_MSG(block.prefetch(vb, ab, no_table, 0), Errc::NotFound, "synthetic missing table");
        ZT_CHECK(!block.has_prefetched());
        // rows of another shape or with their scales missing are refused by the layer's name, not decoded
        if (int8) {
          Int8Block damaged(shape.video, 77, false);
          damaged.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
            if (slot == LinearSlot::Attn2K) w.out_features += 1;
            return {};
          };
          ZT_CHECK_ERR_MSG(block.prefetch(damaged, ab, cb, 0), Errc::InvalidArgument, "attn2.to_k");
          damaged.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
            if (slot == LinearSlot::Attn2Out) w.scale.pop_back();
            return {};
          };
          ZT_CHECK_ERR_MSG(block.prefetch(damaged, ab, cb, 0), Errc::InvalidArgument, "attn2.to_out.0");
          damaged.edit = [](LinearSlot slot, QuantizedLinear&) -> Status {
            if (slot == LinearSlot::Attn1Q) return make_error(Errc::Corrupt, "the rows are damaged");
            return {};
          };
          ZT_CHECK_ERR_MSG(block.prefetch(damaged, ab, cb, 0), Errc::Corrupt, "attn1.to_q");
        }
      }
      // a stop request is honoured between the three parts
      {
        const JointCancelFn stop = [] { return true; };
        ZT_CHECK_ERR(block.prefetch(vb, ab, cb, 0, &stop), Errc::Cancelled);
        ZT_CHECK(!block.has_prefetched());
      }
      // the refusals left the weights the block runs alone, and a good prefetch after them is a whole one
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      ZT_REQUIRE_OK(block.prefetch(va, aa, ca, 0));
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
    }
  }
}

// The joint block's own bank calls: a slot is filled from a block's weights, kept apart from the block's own weights and from the stream's standby set,
// and formed into the block at its activation any number of times and in any order.
ZT_TEST(ltx25_joint, a_bank_slot_forms_the_block_any_number_of_times_and_leaves_the_streams_standby_set_alone) {
  using Decode = BlockOptions::WeightDecode;
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 97);
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomBlock fa(shape.video, 61, false), fb(shape.video, 71, false), faa(shape.audio, 62, true), fab(shape.audio, 72, true);
      RandomCross fca(shape.video, shape.audio, shape.cross, 63), fcb(shape.video, shape.audio, shape.cross, 73);
      Int8Block ia(shape.video, 61, false), ib(shape.video, 71, false), iaa(shape.audio, 62, true), iab(shape.audio, 72, true);
      Int8Cross ica(shape.video, shape.audio, shape.cross, 63), icb(shape.video, shape.audio, shape.cross, 73);
      BlockWeightSource& va = int8 ? static_cast<BlockWeightSource&>(ia) : fa;
      BlockWeightSource& vb = int8 ? static_cast<BlockWeightSource&>(ib) : fb;
      BlockWeightSource& aa = int8 ? static_cast<BlockWeightSource&>(iaa) : faa;
      BlockWeightSource& ab = int8 ? static_cast<BlockWeightSource&>(iab) : fab;
      CrossWeightSource& ca = int8 ? static_cast<CrossWeightSource&>(ica) : fca;
      CrossWeightSource& cb = int8 ? static_cast<CrossWeightSource&>(icb) : fcb;
      const auto make = [&](BlockWeightSource& v, BlockWeightSource& a, CrossWeightSource& c, Decode decode) {
        BlockOptions options;
        options.weight_decode = decode;
        return Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, act, v, a, c, options);
      };

      Result<Ltx25JointBlock> fresh_a = make(va, aa, ca, Decode::Host);
      Result<Ltx25JointBlock> fresh_b = make(vb, ab, cb, Decode::Host);
      ZT_REQUIRE_OK(fresh_a);
      ZT_REQUIRE_OK(fresh_b);
      const JointBlockResult out_a = run_joint(fresh_a.value(), data), out_b = run_joint(fresh_b.value(), data);
      ZT_CHECK(!same_output(out_a, out_b));

      Result<Ltx25JointBlock> made = make(va, aa, ca, Decode::Auto);
      ZT_REQUIRE_OK(made);
      Ltx25JointBlock& block = made.value();
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{0});
      ZT_CHECK_EQ(block.bank_bytes(), std::uint64_t{0});
      // the slots fill in order, and a slot that is not there cannot be formed
      ZT_CHECK_ERR_MSG(block.bank_activate(0), Errc::Internal, "the bank holds 0");
      ZT_CHECK_ERR_MSG(block.bank_prefetch(1, vb, ab, cb, 0), Errc::Internal, "fill in order");
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{0});

      // slot 0 from b's weights and slot 1 from a's: the block runs its own (a's) until a slot is activated
      ZT_REQUIRE_OK(block.bank_prefetch(0, vb, ab, cb, 0));
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{1});
      const std::uint64_t one = block.bank_bytes();
      ZT_CHECK(one > 0);
      ZT_REQUIRE_OK(block.bank_prefetch(1, va, aa, ca, 0));
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{2});
      ZT_CHECK_EQ(block.bank_bytes(), 2 * one);
      ZT_CHECK(!block.has_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_CHECK_ERR_MSG(block.bank_activate(2), Errc::Internal, "the bank holds 2");

      // each slot forms its block every time it is asked, in any order and twice in a row
      for (int round = 0; round < 3; ++round) {
        ZT_REQUIRE_OK(block.bank_activate(0));
        ZT_CHECK(same_output(run_joint(block, data), out_b));
        ZT_REQUIRE_OK(block.bank_activate(1));
        ZT_CHECK(same_output(run_joint(block, data), out_a));
        ZT_REQUIRE_OK(block.bank_activate(1));
        ZT_CHECK(same_output(run_joint(block, data), out_a));
      }
      // formed as the stream's prefetch forms its set: the int8 layers on the device, the others as they are
      const std::uint64_t int8_layers = int8 ? kBlockInt8Layers : 0;
      ZT_CHECK(decoded_as(block.weight_decode_counts(), 9 * int8_layers, 9 * (kBlockLayers - int8_layers)));

      // a slot lent to the block is the slot's again before another set is swapped in: the stream's set, prefetched and activated while a slot is lent,
      // forms the block it was staged from, and the slot is whole after it
      ZT_REQUIRE_OK(block.bank_activate(0));
      ZT_REQUIRE_OK(block.prefetch(va, aa, ca, 0));
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_REQUIRE_OK(block.bank_activate(0));
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      // a reload takes the lent slot back as well
      ZT_REQUIRE_OK(block.reload(va, aa, ca));
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_REQUIRE_OK(block.bank_activate(0));
      ZT_CHECK(same_output(run_joint(block, data), out_b));

      // a set prefetched for the stream waits through the filling of a slot, and is the one activated after it
      ZT_REQUIRE_OK(block.prefetch(va, aa, ca, 0));
      ZT_REQUIRE_OK(block.bank_prefetch(2, vb, ab, cb, 0));
      ZT_CHECK(block.has_prefetched());
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{3});
      ZT_REQUIRE_OK(block.bank_activate(2));
      ZT_CHECK(same_output(run_joint(block, data), out_b));

      // a layer of another shape is refused by name and no slot is made of it; a stop request leaves the bank as it was
      {
        BlockDims wider = shape.video;
        wider.ff_dim += 4;
        RandomBlock wide_video(wider, 74, false);
        ZT_CHECK_ERR_MSG(block.bank_prefetch(3, wide_video, ab, cb, 0), Errc::InvalidArgument, "ff.net.0.proj");
        ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{3});
        const JointCancelFn stop = [] { return true; };
        ZT_CHECK_ERR(block.bank_prefetch(3, vb, ab, cb, 0, &stop), Errc::Cancelled);
        ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{3});
        ZT_CHECK_EQ(block.bank_bytes(), 3 * one);
      }
      // the slots that were made before are what they were, and the slot that is asked for after the refusals is made
      ZT_REQUIRE_OK(block.bank_activate(1));
      ZT_CHECK(same_output(run_joint(block, data), out_a));
      ZT_REQUIRE_OK(block.bank_activate(0));
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      ZT_REQUIRE_OK(block.bank_prefetch(3, va, aa, ca, 0));
      ZT_REQUIRE_OK(block.bank_activate(3));
      ZT_CHECK(same_output(run_joint(block, data), out_a));

      // released: nothing is held, and the block takes weights again as it did without a bank
      block.bank_release();
      ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{0});
      ZT_CHECK_EQ(block.bank_bytes(), std::uint64_t{0});
      ZT_CHECK_ERR_MSG(block.bank_activate(0), Errc::Internal, "the bank holds 0");
      ZT_REQUIRE_OK(block.reload(vb, ab, cb));
      ZT_CHECK(same_output(run_joint(block, data), out_b));
      ZT_REQUIRE_OK(block.prefetch(va, aa, ca, 0));
      ZT_REQUIRE_OK(block.activate_prefetched());
      ZT_CHECK(same_output(run_joint(block, data), out_a));
    }
  }
}

// A layer that waits on the card as Q6_K blocks (a GGUF source's) is not one the bank keeps (the Q6_K layers have a residency of their own): a slot made
// from such a block is refused whole and by what it holds, the bank is as it was, and the block - the weights it runs, the stream's standby set and the next
// prefetch - is unharmed. The model reads the refusal as "no bank for this model" and streams on as it did without one.
ZT_TEST(ltx25_joint, a_layer_that_waits_as_q6_k_blocks_is_refused_by_the_bank_and_the_block_is_left_as_it_was) {
  JointShape shape = small_shape();
  // the rows of a Q6_K layer are blocks of 256 values: the video stream's widths are multiples of it
  shape.video.dim = 256;
  shape.video.heads = 4;
  shape.video.head_dim = 64;
  shape.video.ff_dim = 512;
  shape.video.context_dim = 256;
  const JointData data = make_joint(shape, 5, 3, 4, 2, 97);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = plugin_context();
    Q6kBlock video(shape.video, 61, false, LinearSlot::Attn1Q), other_video(shape.video, 71, false, LinearSlot::Attn1Q);
    RandomBlock audio(shape.audio, 62, true);
    RandomCross cross(shape.video, shape.audio, shape.cross, 63);
    const BlockOptions options;
    Result<Ltx25JointBlock> made = Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, act, video, audio, cross, options);
    ZT_REQUIRE_OK(made);
    Ltx25JointBlock& block = made.value();
    const JointBlockResult want = run_joint(block, data);

    // refused, and said what it was: nothing is kept and nothing is left in the slot's place
    ZT_CHECK_ERR_MSG(block.bank_prefetch(0, video, audio, cross, 0), Errc::Unsupported, "Q6_K");
    ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{0});
    ZT_CHECK_EQ(block.bank_bytes(), std::uint64_t{0});
    ZT_CHECK(!block.has_prefetched());
    ZT_CHECK_ERR_MSG(block.bank_activate(0), Errc::Internal, "the bank holds 0");
    // and again, with other weights: the refusal is not a state the block is left in
    ZT_CHECK_ERR_MSG(block.bank_prefetch(0, other_video, audio, cross, 0), Errc::Unsupported, "Q6_K");
    ZT_CHECK_EQ(block.bank_slots(), std::uint32_t{0});

    // the block runs what it ran, takes the stream's prefetch of other weights and runs those, and takes the first weights back
    ZT_CHECK(same_output(run_joint(block, data), want));
    const WeightDecodeCounts before = block.weight_decode_counts();
    ZT_REQUIRE_OK(block.prefetch(other_video, audio, cross, 0));
    ZT_REQUIRE_OK(block.activate_prefetched());
    // the Q6_K layer was formed on the device from its blocks, which is why the bank refused it; the other layers went up as they are
    ZT_CHECK_EQ(block.weight_decode_counts().device_layers - before.device_layers, std::uint64_t{1});
    ZT_CHECK_EQ(block.weight_decode_counts().host_layers - before.host_layers, kBlockLayers - 1);
    const JointBlockResult other = run_joint(block, data);
    ZT_CHECK(!same_output(other, want));
    ZT_REQUIRE_OK(block.prefetch(video, audio, cross, 0));
    ZT_REQUIRE_OK(block.activate_prefetched());
    ZT_CHECK(same_output(run_joint(block, data), want));
  }
}

// The Q6_K cache budget of a stage is the device's free memory less a reserve, and the mock's few megabytes leave none: the diagnostic variable gives the
// stages of a block a budget of their own. A stage settles its budget once, when its cache first fills (the first prefetch or reload of a Q6_K layer: a
// block's creation forms its first weights without the cache), so the variable has to stand until then, and the stage keeps what it settled after the
// variable goes. An empty value takes the variable out of the environment.
static void set_q6k_cache_mb(const char* value) {
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_Q6K_CACHE_MB", value);
#else
  if (*value == '\0') {
    (void)unsetenv("ZETHUS_Q6K_CACHE_MB");
  } else {
    (void)setenv("ZETHUS_Q6K_CACHE_MB", value, 1);
  }
#endif
}

// The variable named for as long as the scope lasts and out of the environment again when it ends, a requirement that leaves the test early included.
struct Q6kCacheMbScope {
  explicit Q6kCacheMbScope(const char* value) { set_q6k_cache_mb(value); }
  ~Q6kCacheMbScope() { set_q6k_cache_mb(""); }
  Q6kCacheMbScope(const Q6kCacheMbScope&) = delete;
  Q6kCacheMbScope& operator=(const Q6kCacheMbScope&) = delete;
};

// Z-268: the Q6_K caches are given back on request. A job's last forward is done and its decodes need the memory the caches' arenas hold; the weights the block
// runs are decoded into its own buffers, so a forward after the release is the forward before it, and the next reload stages the Q6_K layer into a cache that
// starts empty again and decodes the same bytes. A block with a set waiting is left alone (such a set may name an entry of a cache), and a second release
// of an empty cache is a no-op.
ZT_TEST(ltx25_joint, the_q6k_caches_are_given_back_on_request_and_the_block_fills_them_again_with_the_same_bytes) {
  JointShape shape = small_shape();
  // the rows of a Q6_K layer are blocks of 256 values: the video stream's widths are multiples of it
  shape.video.dim = 256;
  shape.video.heads = 4;
  shape.video.head_dim = 64;
  shape.video.ff_dim = 512;
  shape.video.context_dim = 256;
  const JointData data = make_joint(shape, 5, 3, 4, 2, 97);
  host::Context ctx = plugin_context();
  Q6kBlock video(shape.video, 61, false, LinearSlot::Attn1Q);
  RandomBlock audio(shape.audio, 62, true);
  RandomCross cross(shape.video, shape.audio, shape.cross, 63);
  const Q6kCacheMbScope cache_budget("8");  // it has to stand until the cache's first fill, which is the prefetch below
  Result<Ltx25JointBlock> made = Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, DType::F32, video, audio, cross, BlockOptions{});
  ZT_REQUIRE_OK(made);
  Ltx25JointBlock& block = made.value();
  const JointBlockResult want = run_joint(block, data);

  // a set that waits is not released from under: nothing is freed and the answer says so
  ZT_REQUIRE_OK(block.prefetch(video, audio, cross, 0));
  set_q6k_cache_mb("");  // the stage settled its budget when the cache filled just now, and keeps it through a release
  const std::uint64_t waiting = ctx.allocation_stats().live_buffers;
  ZT_CHECK(!block.release_q6k_cache());
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, waiting);
  ZT_REQUIRE_OK(block.activate_prefetched());

  // released: the video stage's cache is one arena (the Q6_K layer's blocks are far under it), and it is freed now
  const std::uint64_t held = ctx.allocation_stats().live_buffers;
  const std::uint64_t held_bytes = ctx.allocation_stats().live_bytes;
  ZT_CHECK(block.release_q6k_cache());
  const std::uint64_t released = ctx.allocation_stats().live_buffers;
  ZT_CHECK_EQ(held - released, std::uint64_t{1});
  ZT_CHECK(held_bytes > ctx.allocation_stats().live_bytes);
  ZT_CHECK(block.release_q6k_cache());  // an empty cache: nothing to free
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, released);

  // the block runs what it ran: its weights are its own
  ZT_CHECK(same_output(run_joint(block, data), want));

  // and the Q6_K layer's next staging fills the cache again, from nothing: the arena is back and the same bytes decode
  ZT_REQUIRE_OK(block.reload(video, audio, cross));
  // the arena itself (not a scratch buffer of the layer's size) is what is back: the same buffer count and the same bytes as before the release
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, held);
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, held_bytes);
  ZT_CHECK(same_output(run_joint(block, data), want));
}

// Z-320: the buffers a block's runs size by their tokens are given back on request. A job's last pass is done and the decodes need the memory they hold
// (several GB at the stage 2 of a long clip); the weights are not touched, so a run after the release is the run before it, in buffers made again of the
// same sizes. What the block holds after the release is what it held before its first run (the three stages' working buffers, the attention's, and what
// the stage ops keep for the largest call), a release of nothing frees nothing, and a release before any run is the same release.
ZT_TEST(ltx25_joint, a_blocks_scratch_is_given_back_on_request_and_the_next_run_makes_it_again_with_the_same_bits) {
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 105);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = plugin_context();
    RandomBlock video(shape.video, 91, false), audio(shape.audio, 92, true);
    RandomCross cross(shape.video, shape.audio, shape.cross, 93);
    Result<Ltx25JointBlock> made = make_block(ctx, shape, act, video, audio, cross);
    ZT_REQUIRE_OK(made);
    Ltx25JointBlock& block = made.value();
    const host::AllocationStats idle = ctx.allocation_stats();

    // before any run there is nothing to give back
    block.release_scratch();
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, idle.live_buffers);
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, idle.live_bytes);

    const JointBlockResult want = run_joint(block, data);
    const host::AllocationStats used = ctx.allocation_stats();
    ZT_CHECK(used.live_buffers > idle.live_buffers);
    ZT_CHECK(used.live_bytes > idle.live_bytes);

    // given back: every buffer the run made, and nothing else
    block.release_scratch();
    const host::AllocationStats released = ctx.allocation_stats();
    ZT_CHECK_EQ(released.live_buffers, idle.live_buffers);
    ZT_CHECK_EQ(released.live_bytes, idle.live_bytes);
    block.release_scratch();  // nothing left: nothing to free
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, released.live_buffers);

    // what the release took is what a run handed its streams, context and tables "from the device" would rely on (what an earlier run left there): such a
    // run is refused, as it is for a block that has run nothing since its buffers were made, and the block goes on from the host as it did
    JointBlockInputs from_device = data.view();
    from_device.video.x = {};
    from_device.audio.x = {};
    from_device.video.x_on_device = from_device.audio.x_on_device = true;
    from_device.video.context = {};
    from_device.audio.context = {};
    from_device.video.context_on_device = from_device.audio.context_on_device = true;
    from_device.video.cos = {};
    from_device.video.sin = {};
    from_device.audio.cos = {};
    from_device.audio.sin = {};
    from_device.video.tables_on_device = from_device.audio.tables_on_device = true;
    from_device.video_cross.cos = {};
    from_device.video_cross.sin = {};
    from_device.audio_cross.cos = {};
    from_device.audio_cross.sin = {};
    from_device.video_cross.tables_on_device = from_device.audio_cross.tables_on_device = true;
    ZT_CHECK_ERR_MSG(block.queue(from_device), Errc::Internal, "made for this run");

    // the block runs what it ran, in buffers made again: the same count and the same bytes as after the first run, and the same bits
    ZT_CHECK(same_output(run_joint(block, data), want));
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, used.live_buffers);
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, used.live_bytes);

    // and again, after a release in the middle of a sequence of runs
    block.release_scratch();
    ZT_CHECK(same_output(run_joint(block, data), want));
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, used.live_bytes);
  }
}

// Z-320, the model's: after the last pass the resident block's scratch goes with the bank (which the pipeline gives back first), and a pass that follows
// (of the size it had or of another) makes the buffers again and computes the same bits.
ZT_TEST(ltx25_joint, the_models_scratch_is_given_back_after_the_last_pass_and_a_later_pass_makes_it_again_with_the_same_bits) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 3;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 181);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 183, 3, 7);  // another size of sequence
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 179, int8);
      const StreamedReferences want = streamed_references(ctx, dims, act, weights, data, other);
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);

      Result<JointResult> first = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(first);
      ZT_CHECK(same_bits(first.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(first.value().audio_velocity, want.first.audio_velocity));

      // as the pipeline does it after its last pass: the bank, then the scratch
      model.value().release_bank();
      const host::AllocationStats held = ctx.allocation_stats();
      model.value().release_scratch();
      const host::AllocationStats given = ctx.allocation_stats();
      ZT_CHECK(given.live_buffers < held.live_buffers);
      ZT_CHECK(given.live_bytes < held.live_bytes);
      std::printf("  the model's scratch: %llu buffers, %llu bytes given back\n", static_cast<unsigned long long>(held.live_buffers - given.live_buffers),
                  static_cast<unsigned long long>(held.live_bytes - given.live_bytes));
      model.value().release_scratch();  // nothing left
      ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, given.live_buffers);

      // the passes after it, the same bits as the model's passes without a release. The bank is closed for good now, so these passes stream the blocks
      // through the block's standby set, which the first of them makes and keeps (weights, not scratch). The first size again, given back as the
      // pipeline does: what the model holds after it is the baseline of the rest.
      Result<JointResult> warm = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(warm);
      ZT_CHECK(same_bits(warm.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(warm.value().audio_velocity, want.first.audio_velocity));
      model.value().release_bank();
      model.value().release_scratch();
      const host::AllocationStats baseline = ctx.allocation_stats();

      // another size, the larger (the buffers are made for it), and given back: the model holds what it held after the smaller and not a byte more,
      // whatever pass it ran. A buffer a stage keeps for the largest call it has made (the quantized activation and its sums, the rotation scratch, the
      // adapters') would be there, at the size of the larger.
      Result<JointResult> second = model.value().run(other.view(), false);
      ZT_REQUIRE_OK(second);
      ZT_CHECK(same_bits(second.value().video_velocity, want.second.video_velocity));
      ZT_CHECK(same_bits(second.value().audio_velocity, want.second.audio_velocity));
      model.value().release_bank();
      model.value().release_scratch();
      ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
      ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);

      // and the first size again, after the larger one's release: made again at its own size
      Result<JointResult> third = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(third);
      ZT_CHECK(same_bits(third.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(third.value().audio_velocity, want.first.audio_velocity));
    }
  }
}

// A block's work queued and then waited for is the block's run; a run that takes its streams from the device (the block before's output, the context,
// the tables) is the run that was handed them again; the copies that bring the small per-block vectors up are ordered by the marks.
ZT_TEST(ltx25_joint, a_block_run_in_two_parts_and_fed_from_the_device_is_the_block_run_whole) {
  const JointShape shape = small_shape();
  const JointData data = make_joint(shape, 5, 3, 4, 2, 99);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = plugin_context();
    RandomBlock v1(shape.video, 81, false), a1(shape.audio, 82, true);
    RandomCross c1(shape.video, shape.audio, shape.cross, 83);
    Result<Ltx25JointBlock> whole = make_block(ctx, shape, act, v1, a1, c1);
    Result<Ltx25JointBlock> split = make_block(ctx, shape, act, v1, a1, c1);
    ZT_REQUIRE_OK(whole);
    ZT_REQUIRE_OK(split);

    // one block, whole and in two parts
    const JointBlockResult first = run_joint(whole.value(), data);
    ZT_REQUIRE_OK(split.value().queue(data.view()));
    Result<JointBlockResult> done = split.value().finish(true);
    ZT_REQUIRE_OK(done);
    ZT_CHECK(same_output(first, done.value()));

    // without the download: nothing comes back, and the next block takes the streams from the device
    JointData second = data;
    second.video.x = first.video;  // what the same block, run again, is given: its own output
    second.audio.x = first.audio;
    const JointBlockResult again = run_joint(whole.value(), second);
    ZT_REQUIRE_OK(split.value().queue(data.view()));
    Result<JointBlockResult> kept = split.value().finish(false);
    ZT_REQUIRE_OK(kept);
    ZT_CHECK(kept.value().video.empty() && kept.value().audio.empty());
    JointBlockInputs from_device = data.view();
    from_device.video.x = {};
    from_device.audio.x = {};
    from_device.video.x_on_device = from_device.audio.x_on_device = true;
    from_device.video.context = {};
    from_device.audio.context = {};
    from_device.video.context_on_device = from_device.audio.context_on_device = true;
    from_device.video.cos = {};
    from_device.video.sin = {};
    from_device.audio.cos = {};
    from_device.audio.sin = {};
    from_device.video.tables_on_device = from_device.audio.tables_on_device = true;
    from_device.video_cross.cos = {};
    from_device.video_cross.sin = {};
    from_device.audio_cross.cos = {};
    from_device.audio_cross.sin = {};
    from_device.video_cross.tables_on_device = from_device.audio_cross.tables_on_device = true;
    ZT_REQUIRE_OK(split.value().queue(from_device));
    Result<JointBlockResult> continued = split.value().finish(true);
    ZT_REQUIRE_OK(continued);
    ZT_CHECK(same_output(again, continued.value()));

    // with the small uploads queued on the copy stream behind the block before, the same bits
    JointBlockInputs queued = from_device;
    queued.video.async_uploads = queued.audio.async_uploads = true;
    {
      Result<std::uint64_t> mark = ctx.mark();
      ZT_REQUIRE_OK(mark);
      queued.video.uploads_after_mark = queued.audio.uploads_after_mark = mark.value();
    }
    ZT_REQUIRE_OK(split.value().queue(queued));
    Result<JointBlockResult> asynchronous = split.value().finish(true);
    ZT_REQUIRE_OK(asynchronous);
    // (a third run on from the device: the block's own output run twice more)
    JointData third = second;
    third.video.x = again.video;
    third.audio.x = again.audio;
    const JointBlockResult third_whole = run_joint(whole.value(), third);
    ZT_CHECK(same_output(third_whole, asynchronous.value()));

    // refused: the streams on the device of a block that has run nothing since its buffers were made, a run that takes some of the uploads
    // asynchronously in one stream and not the other
    Result<Ltx25JointBlock> fresh = make_block(ctx, shape, act, v1, a1, c1);
    ZT_REQUIRE_OK(fresh);
    ZT_CHECK_ERR_MSG(fresh.value().queue(from_device), Errc::Internal, "made for this run");
    ZT_REQUIRE_OK(fresh.value().queue(data.view()));
    ZT_REQUIRE_OK(fresh.value().finish(true));
    JointBlockInputs lopsided = from_device;
    lopsided.video.async_uploads = true;
    ZT_CHECK_ERR_MSG(fresh.value().queue(lopsided), Errc::InvalidArgument, "same asynchronous-upload setting");
  }
}

// The pages of a mapped checkpoint are made ready ahead of the reads: the model tells its source which blocks come, a window ahead of the block
// it loads and each block once, and what a forward computes does not depend on whether it did.
ZT_TEST(ltx25_joint, the_model_tells_its_source_which_blocks_come_a_window_ahead_and_each_once) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 5;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 107);
  host::Context ctx = plugin_context();
  const auto said = [](const std::vector<std::uint32_t>& got, std::vector<std::uint32_t> want) { return got == want; };

  JointResult reference;
  {  // a window of two: blocks [0, 2) when the model is made, then block i + 2 before block i is loaded
    RandomJoint weights(dims, 111);
    BlockOptions options;
    options.prefault_blocks = 2;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights, options);
    ZT_REQUIRE_OK(model);
    ZT_CHECK(said(weights.hinted, {0, 1}));
    Result<JointResult> first = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(first);
    ZT_CHECK(said(weights.hinted, {0, 1, 2, 3, 4}));
    ZT_CHECK((weights.hinted_at_request == std::vector<std::size_t>{3, 4, 5, 5, 5}));  // the window ahead of each block, then all there are
    // the pages stay mapped for the forwards after the first: nothing is said again
    Result<JointResult> second = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(second);
    ZT_CHECK(said(weights.hinted, {0, 1, 2, 3, 4}));
    ZT_CHECK(same_bits(second.value().video_velocity, first.value().video_velocity));
    reference = std::move(first).value();
  }
  {  // the default window covers a model this small when it is made
    RandomJoint weights(dims, 111);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
    ZT_REQUIRE_OK(model);
    ZT_CHECK(said(weights.hinted, {0, 1, 2, 3, 4}));
  }
  {  // no window: never, and the same velocities
    RandomJoint weights(dims, 111);
    BlockOptions options;
    options.prefault_blocks = 0;
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights, options);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(weights.hinted.empty());
    ZT_CHECK(same_bits(run.value().video_velocity, reference.video_velocity));
    ZT_CHECK(same_bits(run.value().audio_velocity, reference.audio_velocity));
  }
  {  // the diagnostic variable turns the hints off whatever the option says
    const EnvVariable off("ZETHUS_LTX_PREFAULT", "0");
    RandomJoint weights(dims, 111);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, weights);
    ZT_REQUIRE_OK(model);
    Result<JointResult> run = model.value().run(data.view(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(weights.hinted.empty());
    ZT_CHECK(same_bits(run.value().video_velocity, reference.video_velocity));
  }
}

// What a prefault is asked to read: the byte ranges of the tensors under a name prefix, in file order, joined where they touch, and nothing of
// a neighbour whose name only starts the same ("blocks.1." is not "blocks.10.").
ZT_TEST(ltx25_joint, the_ranges_of_a_blocks_tensors_are_the_blocks_and_only_the_blocks) {
  const auto floats = [](std::size_t count, float value) { return f32_bytes(std::vector<float>(count, value)); };
  // the file's order is not the model's: block 10 comes first, block 2 last, and an unrelated tensor sits inside block 1
  const std::vector<TensorSpec> tensors = {
      {"model.x.blocks.10.a", "F32", {100}, floats(100, 1.0F)}, {"model.x.blocks.10.b", "F32", {60}, floats(60, 2.0F)},
      {"model.x.blocks.1.a", "F32", {10}, floats(10, 3.0F)},    {"model.x.other", "F32", {7}, floats(7, 4.0F)},
      {"model.x.blocks.1.b", "F32", {20}, floats(20, 5.0F)},    {"model.x.blocks.2.a", "F32", {5}, floats(5, 6.0F)},
  };
  const std::filesystem::path path = write_safetensors("ranges.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const auto where = [&](const char* name) {
    const TensorInfo* info = file.value().index().find(name);
    ZT_REQUIRE(info != nullptr);
    return *info;
  };
  const auto total = [](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    std::uint64_t bytes = 0;
    for (const auto& range : ranges) bytes += range.second;
    return bytes;
  };

  // block 10's two tensors lie one after the other: one range
  const auto block10 = tensor_ranges(file.value(), "model.x.blocks.10.");
  ZT_CHECK_EQ(block10.size(), std::size_t{1});
  if (block10.size() == 1) {
    ZT_CHECK_EQ(block10[0].first, where("model.x.blocks.10.a").file_offset);
    ZT_CHECK_EQ(block10[0].second, std::uint64_t{160} * 4);
  }
  // block 1's are two ranges with the unrelated tensor between them, and nothing of block 10's 160 floats
  const auto block1 = tensor_ranges(file.value(), "model.x.blocks.1.");
  ZT_CHECK_EQ(block1.size(), std::size_t{2});
  ZT_CHECK_EQ(total(block1), std::uint64_t{30} * 4);
  if (block1.size() == 2) {
    ZT_CHECK_EQ(block1[0].first, where("model.x.blocks.1.a").file_offset);
    ZT_CHECK_EQ(block1[0].second, std::uint64_t{10} * 4);
    ZT_CHECK_EQ(block1[1].first, where("model.x.blocks.1.b").file_offset);
    ZT_CHECK_EQ(block1[1].second, std::uint64_t{20} * 4);
    ZT_CHECK_EQ(block1[1].first - (block1[0].first + block1[0].second), std::uint64_t{7} * 4);
  }
  ZT_CHECK_EQ(total(tensor_ranges(file.value(), "model.x.blocks.2.")), std::uint64_t{5} * 4);
  // every tensor of the file is one run, with the whole file's data in it
  const auto everything = tensor_ranges(file.value(), "model.x.");
  ZT_CHECK_EQ(everything.size(), std::size_t{1});
  ZT_CHECK_EQ(total(everything), std::uint64_t{202} * 4);
  ZT_CHECK(tensor_ranges(file.value(), "model.y.").empty());
  ZT_CHECK(tensor_ranges(file.value(), "model.x.blocks.3.").empty());
}

// ================================================================================ adapters at every layer of the model (Z-179 item 4)

// A low-rank adapter is a branch beside a layer: y = W x + factor * B (A x), computed from the layer's own input. The adapters of a job reach the
// model through weight sources that wrap the checkpoint's (AdaptedJointSource), by the layer's module name, and the blocks put them on the device
// beside the layers they belong to. What is judged here is the whole model on the mock plugin: each kind of layer that can carry an adapter (the
// heads, the cross heads, both streams' blocks, both directions of the cross attention) with the branch against the same model with the adapters
// merged into its weights in double, and every way the model holds its blocks (made anew, reloaded, streamed ahead) giving the same bits with
// them. The block on its own is ltx25_adapter_test.
namespace {

// A job's adapters by module name: float32 factors, random and small as a trainer leaves them.
class Adapters final : public AdapterProvider {
 public:
  void add(const std::string& module, Shape layer, std::uint32_t rank, double factor, std::uint64_t seed) {
    Lcg rng(seed);
    Entry entry;
    entry.rank = rank;
    entry.in = layer.in;
    entry.out = layer.out;
    entry.factor = factor;
    entry.a = random_floats(rng, static_cast<std::size_t>(rank) * layer.in, 1.0 / std::sqrt(static_cast<double>(layer.in)));
    entry.b = random_floats(rng, static_cast<std::size_t>(layer.out) * rank, 1.0 / std::sqrt(static_cast<double>(rank)));
    held_[module].push_back(std::move(entry));
    ++count_;
  }

  std::vector<LowRankFactors> layers(std::string_view module) const override {
    std::vector<LowRankFactors> out;
    const auto found = held_.find(module);
    if (found == held_.end()) return out;
    for (const Entry& entry : found->second) {
      LowRankFactors f;
      f.rank = entry.rank;
      f.in_features = entry.in;
      f.out_features = entry.out;
      f.storage = DType::F32;
      f.factor = entry.factor;
      f.a = std::as_bytes(std::span<const float>(entry.a));
      f.b = std::as_bytes(std::span<const float>(entry.b));
      out.push_back(f);
    }
    return out;
  }

  std::size_t count() const { return count_; }

 private:
  struct Entry {
    std::uint32_t rank{0};
    std::uint32_t in{0};
    std::uint32_t out{0};
    double factor{0.0};
    std::vector<float> a;
    std::vector<float> b;
  };
  std::map<std::string, std::vector<Entry>, std::less<>> held_;
  std::size_t count_{0};
};

// W + factor * B (A H) for each adapter of the layer, in double: a layer that rotates its input with H takes the rotated input, and the adapter
// reads the input as it came, so the merge puts the rotation into A.
LinearWeights merged_layer(LinearWeights w, const std::vector<LowRankFactors>& factors) {
  for (const LowRankFactors& f : factors) {
    ZT_REQUIRE_EQ(f.in_features, w.in_features);
    ZT_REQUIRE_EQ(f.out_features, w.out_features);
    ZT_REQUIRE(f.storage == DType::F32);
    const std::size_t in = f.in_features, out = f.out_features, rank = f.rank, group = w.rotation_group;
    std::vector<float> a(rank * in), b(out * rank);
    std::memcpy(a.data(), f.a.data(), f.a.size());
    std::memcpy(b.data(), f.b.data(), f.b.size());
    std::vector<double> rotated(a.begin(), a.end());
    if (group != 0) {
      for (std::size_t r = 0; r < rank; ++r) {
        for (std::size_t block = 0; block < in / group; ++block) {
          for (std::size_t j = 0; j < group; ++j) {
            double acc = 0.0;
            for (std::size_t i = 0; i < group; ++i) {
              acc += static_cast<double>(a[r * in + block * group + i]) * hadamard_entry(w.rotation_group, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
            }
            rotated[r * in + block * group + j] = acc;
          }
        }
      }
    }
    for (std::size_t n = 0; n < out; ++n) {
      for (std::size_t k = 0; k < in; ++k) {
        double acc = 0.0;
        for (std::size_t r = 0; r < rank; ++r) acc += static_cast<double>(b[n * rank + r]) * rotated[r * in + k];
        w.weight[n * in + k] = static_cast<float>(static_cast<double>(w.weight[n * in + k]) + f.factor * acc);
      }
    }
  }
  return w;
}

// The model's weights with the adapters merged into them and nothing beside the layers: the reference for the branches.
class MergedBlock final : public BlockWeightSource {
 public:
  MergedBlock(std::unique_ptr<BlockWeightSource> inner, const AdapterProvider& provider, std::uint32_t block, Stream stream)
      : inner_(std::move(inner)), provider_(provider), block_(block), stream_(stream) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    Result<LinearWeights> w = inner_->linear(slot);
    if (!w) return w;
    return merged_layer(std::move(w).value(), provider_.layers(block_layer_module(block_, stream_, slot)));
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return inner_->vector(slot); }

 private:
  std::unique_ptr<BlockWeightSource> inner_;
  const AdapterProvider& provider_;
  std::uint32_t block_;
  Stream stream_;
};

class MergedCross final : public CrossWeightSource {
 public:
  MergedCross(std::unique_ptr<CrossWeightSource> inner, const AdapterProvider& provider, std::uint32_t block)
      : inner_(std::move(inner)), provider_(provider), block_(block) {}
  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override {
    Result<LinearWeights> w = inner_->linear(direction, slot);
    if (!w) return w;
    return merged_layer(std::move(w).value(), provider_.layers(cross_layer_module(block_, direction, slot)));
  }
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override { return inner_->vector(direction, slot); }
  Result<std::vector<float>> table(Stream stream) override { return inner_->table(stream); }

 private:
  std::unique_ptr<CrossWeightSource> inner_;
  const AdapterProvider& provider_;
  std::uint32_t block_;
};

class MergedStream final : public ModelWeightSource {
 public:
  MergedStream(ModelWeightSource& inner, const AdapterProvider& provider, Stream stream) : inner_(inner), provider_(provider), stream_(stream) {}
  Result<LinearWeights> head_linear(HeadLinear slot) override {
    Result<LinearWeights> w = inner_.head_linear(slot);
    if (!w) return w;
    return merged_layer(std::move(w).value(), provider_.layers(head_layer_module(stream_, slot)));
  }
  Result<std::vector<float>> output_table() override { return inner_.output_table(); }
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override {
    Result<std::unique_ptr<BlockWeightSource>> inner = inner_.block(index);
    if (!inner) return std::move(inner).take_error();
    return std::unique_ptr<BlockWeightSource>(std::make_unique<MergedBlock>(std::move(inner).value(), provider_, index, stream_));
  }

 private:
  ModelWeightSource& inner_;
  const AdapterProvider& provider_;
  Stream stream_;
};

class MergedJoint final : public JointModelWeightSource {
 public:
  MergedJoint(JointModelWeightSource& inner, const AdapterProvider& provider)
      : inner_(inner), provider_(provider), video_(inner.stream(Stream::Video), provider, Stream::Video), audio_(inner.stream(Stream::Audio), provider, Stream::Audio) {}
  ModelWeightSource& stream(Stream which) override { return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : audio_; }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override {
    Result<LinearWeights> w = inner_.cross_head_linear(which, slot);
    if (!w) return w;
    return merged_layer(std::move(w).value(), provider_.layers(cross_head_linear_name(which, slot)));
  }
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override {
    Result<std::unique_ptr<CrossWeightSource>> inner = inner_.cross_block(index);
    if (!inner) return std::move(inner).take_error();
    return std::unique_ptr<CrossWeightSource>(std::make_unique<MergedCross>(std::move(inner).value(), provider_, index));
  }
  void will_need_block(std::uint32_t index) override { inner_.will_need_block(index); }

 private:
  JointModelWeightSource& inner_;
  const AdapterProvider& provider_;
  MergedStream video_;
  MergedStream audio_;
};

// The kinds of layer an adapter reaches, so that each is tried alone.
enum Site : unsigned {
  kHeadLayers = 1,
  kCrossHeadLayers = 2,
  kVideoBlockLayers = 4,
  kAudioBlockLayers = 8,
  kAudioToVideoLayers = 16,
  kVideoToAudioLayers = 32,
};
constexpr unsigned kEverySite = 63;

// Adapters on the layers of the chosen kinds, every block's own (the names carry the block's index, so that a block that ran with another block's
// adapters would give another answer): a few heads, cross heads and block layers each, ranks 2 and 3, and two on one layer where it can be told.
void populate(Adapters& adapters, const JointDims& dims, unsigned sites, std::uint64_t seed) {
  std::uint64_t next = seed;
  const auto video_dims = [&](Stream stream) -> const ModelDims& { return stream == Stream::Video ? dims.video : dims.audio; };
  for (const Stream stream : {Stream::Video, Stream::Audio}) {
    if ((sites & kHeadLayers) != 0) {
      for (const HeadLinear slot : {HeadLinear::Patchify, HeadLinear::TimeEmbed1, HeadLinear::TimeModulation, HeadLinear::PromptEmbed2, HeadLinear::ProjOut}) {
        adapters.add(head_layer_module(stream, slot), head_shape(slot, video_dims(stream)), 2, 0.6, ++next);
      }
    }
    if ((sites & kCrossHeadLayers) != 0) {
      for (const CrossHeadLinear slot : {CrossHeadLinear::ScaleShiftEmbed1, CrossHeadLinear::ScaleShiftModulation, CrossHeadLinear::GateEmbed2,
                                         CrossHeadLinear::GateModulation}) {
        adapters.add(cross_head_linear_name(stream, slot), cross_head_shape(slot, video_dims(stream)), 3, 0.5, ++next);
      }
    }
  }
  for (std::uint32_t block = 0; block < dims.video.layers; ++block) {
    for (const Stream stream : {Stream::Video, Stream::Audio}) {
      const unsigned bit = stream == Stream::Video ? kVideoBlockLayers : kAudioBlockLayers;
      if ((sites & bit) == 0) continue;
      const BlockDims& shape = video_dims(stream).block;
      for (const LinearSlot slot : {LinearSlot::Attn1Q, LinearSlot::Attn1Out, LinearSlot::Attn2V, LinearSlot::FfIn, LinearSlot::FfOut, LinearSlot::Attn1Gate}) {
        adapters.add(block_layer_module(block, stream, slot), block_shape(slot, shape), 2, 0.5, ++next);
      }
      adapters.add(block_layer_module(block, stream, LinearSlot::Attn1Q), block_shape(LinearSlot::Attn1Q, shape), 3, -0.4, ++next);
    }
    for (const CrossDirection direction : {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio}) {
      const bool a2v = direction == CrossDirection::AudioToVideo;
      if ((sites & (a2v ? kAudioToVideoLayers : kVideoToAudioLayers)) == 0) continue;
      const std::uint32_t query_width = a2v ? dims.video.block.dim : dims.audio.block.dim;
      const std::uint32_t key_width = a2v ? dims.audio.block.dim : dims.video.block.dim;
      for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
        const auto slot = static_cast<CrossLinearSlot>(i);
        adapters.add(cross_layer_module(block, direction, slot), cross_shape_of(slot, dims.cross, query_width, key_width), 2, 0.5, ++next);
      }
    }
  }
}

JointResult run_model(host::Context& ctx, const JointDims& dims, DType act, JointModelWeightSource& source, const ModelData& data,
                      BlockOptions options = {}) {
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, source, options);
  ZT_REQUIRE_OK(model);
  Result<JointResult> run = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(run);
  return std::move(run).value();
}

}  // namespace

ZT_TEST(ltx25_joint, a_model_with_adapters_on_each_kind_of_layer_is_the_model_with_them_merged) {
  const JointDims dims = small_joint();
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 131);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 129);
  const JointResult plain = run_model(ctx, dims, DType::F32, weights, data);

  struct Case {
    const char* name;
    unsigned sites;
  };
  for (const Case& c : {Case{"the heads", kHeadLayers}, Case{"the cross heads", kCrossHeadLayers}, Case{"the video blocks", kVideoBlockLayers},
                        Case{"the audio blocks", kAudioBlockLayers}, Case{"the audio-to-video attention", kAudioToVideoLayers},
                        Case{"the video-to-audio attention", kVideoToAudioLayers}, Case{"every kind at once", kEverySite}}) {
    Adapters adapters;
    populate(adapters, dims, c.sites, 1000 + c.sites);
    ZT_REQUIRE(adapters.count() > 0);
    AdaptedJointSource adapted(weights, adapters);
    MergedJoint merged(weights, adapters);
    const JointResult branched = run_model(ctx, dims, DType::F32, adapted, data);
    const JointResult reference = run_model(ctx, dims, DType::F32, merged, data);

    const double video_error = rel_l2(branched.video_velocity, widen(reference.video_velocity));
    const double audio_error = rel_l2(branched.audio_velocity, widen(reference.audio_velocity));
    const double video_effect = rel_l2(plain.video_velocity, widen(reference.video_velocity));
    const double audio_effect = rel_l2(plain.audio_velocity, widen(reference.audio_velocity));
    std::printf("  %s (%zu adapters): branch against merged, video %.2e audio %.2e; the adapters move the velocities by %.2e and %.2e\n", c.name,
                adapters.count(), video_error, audio_error, video_effect, audio_effect);
    // the adapters are seen: at least one stream's velocity moves a good deal (a layer whose adapter was never applied would leave this at 0) ...
    ZT_CHECK(std::max(video_effect, audio_effect) > 1e-3);
    // ... and the branch is the merged layer up to float32 rounding, in both streams
    ZT_CHECK(video_error < 2e-5);
    ZT_CHECK(audio_error < 2e-5);
    ZT_CHECK(video_error < std::max(video_effect, 1e-2) * 2e-3);
    ZT_CHECK(audio_error < std::max(audio_effect, 1e-2) * 2e-3);
  }
}

ZT_TEST(ltx25_joint, adapters_ride_through_every_way_the_model_holds_its_blocks_and_give_the_same_bits) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 141);
  const ModelData other = make_model_data(dims, 0.5F, 0.8F, 143, 3, 7);  // another size of sequence
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 139, int8);
      Adapters adapters;
      populate(adapters, dims, kEverySite, 2000);
      AdaptedJointSource adapted(weights, adapters);
      const JointResult plain = run_model(ctx, dims, act, weights, data);

      // every block made anew
      JointResult recreated, recreated_other;
      {
        BlockOptions options;
        options.residency = BlockOptions::Residency::Recreate;
        recreated = run_model(ctx, dims, act, adapted, data, options);
        recreated_other = run_model(ctx, dims, act, adapted, other, options);
      }
      ZT_CHECK(!same_bits(recreated.video_velocity, plain.video_velocity));  // the adapters moved it
      ZT_CHECK(!same_bits(recreated.audio_velocity, plain.audio_velocity));

      // one resident block, every other block's weights (and adapters) written into it before it runs
      {
        BlockOptions options;
        options.residency = BlockOptions::Residency::Resident;
        options.stream_ahead = BlockOptions::StreamAhead::Off;
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, adapted, options);
        ZT_REQUIRE_OK(model);
        for (int pass = 0; pass < 2; ++pass) {  // and the next forward on the same model: nothing of the last is left behind
          for (const auto& [in, want] : {std::pair<const ModelData*, const JointResult*>{&data, &recreated}, {&other, &recreated_other}}) {
            Result<JointResult> run = model.value().run(in->view(), false);
            ZT_REQUIRE_OK(run);
            ZT_CHECK_EQ(run.value().blocks_streamed_ahead, std::uint32_t{0});
            ZT_CHECK(same_bits(run.value().video_velocity, want->video_velocity));
            ZT_CHECK(same_bits(run.value().audio_velocity, want->audio_velocity));
          }
        }
      }

      // the next block's weights, and adapters, queued to the device while this block computes, and the blocks' two sets swapped at each activation
      {
        BlockOptions options;
        options.residency = BlockOptions::Residency::Resident;
        options.stream_ahead = BlockOptions::StreamAhead::On;
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, adapted, options);
        ZT_REQUIRE_OK(model);
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto& [in, want] : {std::pair<const ModelData*, const JointResult*>{&data, &recreated}, {&other, &recreated_other}}) {
            Result<JointResult> run = model.value().run(in->view(), false);
            ZT_REQUIRE_OK(run);
            ZT_CHECK(run.value().blocks_streamed_ahead > 0);
            ZT_CHECK(same_bits(run.value().video_velocity, want->video_velocity));
            ZT_CHECK(same_bits(run.value().audio_velocity, want->audio_velocity));
          }
        }
      }
    }
  }
}

// The factors of the adapters ride in the bank's slots with the weights they belong to: the bank of an adapted model gives the streamed model's bits, and
// each slot is the larger by its block's factors (what a pass over the link used to carry every time).
ZT_TEST(ltx25_joint, adapters_ride_in_the_resident_banks_slots_and_give_the_same_bits) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 197);
  const ModelData other = make_model_data(dims, 0.5F, 0.8F, 199, 3, 7);  // another size of sequence
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 201, int8);
      Adapters adapters;
      populate(adapters, dims, kEverySite, 3000);
      AdaptedJointSource adapted(weights, adapters);

      // the references: the adapted blocks streamed ahead and no bank, and the size of the slots of a bank without adapters
      const StreamedReferences want = streamed_references(ctx, dims, act, adapted, data, other);
      std::uint64_t plain_bytes = 0;
      {
        Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights, bank_options(1ULL << 30));
        ZT_REQUIRE_OK(model);
        Result<JointResult> run = model.value().run(data.view(), false);
        ZT_REQUIRE_OK(run);
        ZT_CHECK_EQ(run.value().bank_blocks, blocks);
        plain_bytes = run.value().bank_bytes;
        ZT_CHECK(!same_bits(run.value().video_velocity, want.first.video_velocity));  // the adapters move the velocities
      }

      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, adapted, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);
      for (int pass = 1; pass <= 4; ++pass) {
        const bool second = pass % 2 == 0;
        Result<JointResult> run = model.value().run((second ? other : data).view(), false);
        ZT_REQUIRE_OK(run);
        const JointResult& expected = second ? want.second : want.first;
        ZT_CHECK(same_bits(run.value().video_velocity, expected.video_velocity));
        ZT_CHECK(same_bits(run.value().audio_velocity, expected.audio_velocity));
        ZT_CHECK_EQ(run.value().bank_blocks, blocks);
        ZT_CHECK_EQ(run.value().blocks_from_bank, pass == 1 ? std::uint32_t{0} : blocks);
        ZT_CHECK(run.value().bank_bytes > plain_bytes);
      }
    }
  }
}

// The adapters' temporary is a stage's scratch too: a model that serves a LoRA makes one for the low-rank branch of every adapted site, as large as the
// largest call it has served, and the release that follows the last pass gives it back with the rest. The sequence of the test above on an adapted model:
// what the model holds after a larger pass and its release is what it held after the smaller one, not a byte more, and a later pass makes it again.
ZT_TEST(ltx25_joint, an_adapted_models_branch_scratch_is_given_back_with_the_rest_and_a_later_pass_makes_it_again_with_the_same_bits) {
  JointDims dims = small_joint();
  dims.video.layers = dims.audio.layers = 4;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 197);
  const ModelData other = make_model_data(dims, 0.5F, 0.8F, 199, 3, 7);  // another size of sequence
  for (const bool int8 : {false, true}) {
    for (DType act : {DType::F32, DType::BF16}) {
      host::Context ctx = plugin_context();
      RandomJoint weights(dims, 201, int8);
      Adapters adapters;
      populate(adapters, dims, kEverySite, 3000);
      AdaptedJointSource adapted(weights, adapters);
      const StreamedReferences want = streamed_references(ctx, dims, act, adapted, data, other);
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, adapted, bank_options(1ULL << 30));
      ZT_REQUIRE_OK(model);

      Result<JointResult> first = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(first);
      ZT_CHECK(same_bits(first.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(first.value().audio_velocity, want.first.audio_velocity));

      // as the pipeline does it after its last pass: the bank, then the scratch
      model.value().release_bank();
      const host::AllocationStats held = ctx.allocation_stats();
      model.value().release_scratch();
      const host::AllocationStats given = ctx.allocation_stats();
      ZT_CHECK(given.live_buffers < held.live_buffers);
      ZT_CHECK(given.live_bytes < held.live_bytes);

      // the bank is closed for good, so the passes after it stream through the block's standby set (weights and the adapters' slots), which the first of
      // them makes and keeps. The smaller size again, given back, is the baseline.
      Result<JointResult> warm = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(warm);
      ZT_CHECK(same_bits(warm.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(warm.value().audio_velocity, want.first.audio_velocity));
      model.value().release_bank();
      model.value().release_scratch();
      const host::AllocationStats baseline = ctx.allocation_stats();

      // the larger size, given back: the model holds what it held after the smaller and not a byte more. The adapters' temporary, made for the larger
      // call and kept, would be there.
      Result<JointResult> second = model.value().run(other.view(), false);
      ZT_REQUIRE_OK(second);
      ZT_CHECK(same_bits(second.value().video_velocity, want.second.video_velocity));
      ZT_CHECK(same_bits(second.value().audio_velocity, want.second.audio_velocity));
      model.value().release_bank();
      model.value().release_scratch();
      ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
      ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);

      Result<JointResult> third = model.value().run(data.view(), false);
      ZT_REQUIRE_OK(third);
      ZT_CHECK(same_bits(third.value().video_velocity, want.first.video_velocity));
      ZT_CHECK(same_bits(third.value().audio_velocity, want.first.audio_velocity));
    }
  }
}

ZT_TEST(ltx25_joint, a_model_whose_adapters_are_refused_says_which_layer_and_which_adapter) {
  const JointDims dims = small_joint();
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 151);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 153);
  const auto refused = [&](Adapters& adapters, const char* layer) {
    AdaptedJointSource adapted(weights, adapters);
    for (const BlockOptions::StreamAhead ahead : {BlockOptions::StreamAhead::Off, BlockOptions::StreamAhead::On}) {
      BlockOptions options;
      options.stream_ahead = ahead;
      Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, adapted, options);
      // a layer of the heads or of the first block is refused when the model is made; a later block's when the forward gets to it
      std::string message;
      if (!model) {
        message = model.error().message;
      } else {
        Result<JointResult> run = model.value().run(data.view(), false);
        ZT_REQUIRE(!run);
        message = run.error().message;
      }
      if (message.find(layer) == std::string::npos || message.find("adapter 1") == std::string::npos) {
        zt::record_failure(__FILE__, __LINE__, strf("expected '%s' and 'adapter 1' in: %s", layer, message.c_str()));
      }
    }
  };
  {  // a head layer given the factors of another layer's shape
    Adapters adapters;
    adapters.add(head_layer_module(Stream::Video, HeadLinear::Patchify), head_shape(HeadLinear::ProjOut, dims.video), 2, 1.0, 1);
    refused(adapters, "patchify_proj");
  }
  {  // a cross head
    Adapters adapters;
    adapters.add(cross_head_linear_name(Stream::Audio, CrossHeadLinear::GateModulation), cross_head_shape(CrossHeadLinear::ScaleShiftModulation, dims.audio), 2, 1.0, 2);
    refused(adapters, "av_ca_v2a_gate_adaln_single.linear");
  }
  {  // the cross attention of the last block
    Adapters adapters;
    adapters.add(cross_layer_module(kLayers - 1, CrossDirection::VideoToAudio, CrossLinearSlot::Key),
                 cross_shape_of(CrossLinearSlot::Out, dims.cross, dims.audio.block.dim, dims.video.block.dim), 2, 1.0, 3);
    refused(adapters, "video_to_audio_attn.to_k");
  }
  {  // a layer of the last block's audio stream
    Adapters adapters;
    adapters.add(block_layer_module(kLayers - 1, Stream::Audio, LinearSlot::FfIn), block_shape(LinearSlot::FfOut, dims.audio.block), 2, 1.0, 4);
    refused(adapters, "ff.net.0.proj");
  }
}

// ---- Z-488 leg 2: a block's reload asks the cancel INSIDE its own reads, not only between its parts.
//
// The seam: `Ltx25JointBlock::prefetch` -> `Impl::reload(video, audio, cross, cancel)` writes one block's layers into the block's standby
// buffers. At d019eaf6 it asked at three places only - before the video stream's reload, after it, and after the audio stream's - and the
// reads between them are the long call: Cursor's full cold-load gauge read 1,521.2 ms in the first block's read. The reads go through
// ltx25_weights.cpp, which asks `detail::ask_decode()` between slices, and that ask does NOTHING unless a scope is installed on the thread
// (ScopedDecodeCancel, which the two model creates install and a reload did not).
//
// The source here is a spy over a RandomBlock that makes the same ask a real decoder makes. So the count below is the ask the reads make
// when a scope is in force, and zero when it is not - which is what makes this a test of the reload's seam rather than of its source, and
// why the in-memory sources alone (whose linear_quantized never enters ltx25_weights.cpp) could not reach it.
//
// What it cannot see: that the slices are short enough for the 250 ms law (that needs a gauge on a card), the Q6_K path, and the cost of
// the scope itself.
class AskingBlock final : public BlockWeightSource {
 public:
  explicit AskingBlock(BlockWeightSource& inner) : inner_(inner) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    if (Status s = detail::ask_decode(); !s.ok()) return std::move(s).take_error();
    return inner_.linear(slot);
  }
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override {
    if (Status s = detail::ask_decode(); !s.ok()) return std::move(s).take_error();
    return inner_.linear_encoded(slot, storage);
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return inner_.vector(slot); }

 private:
  BlockWeightSource& inner_;
};

ZT_TEST(ltx25_joint, a_blocks_reload_asks_the_cancel_inside_its_reads_and_not_only_between_its_parts) {
  const JointShape shape = small_shape();
  host::Context ctx = plugin_context();
  RandomBlock va(shape.video, 61, false), vb(shape.video, 71, false);
  RandomBlock aa(shape.audio, 62, true), ab(shape.audio, 72, true);
  RandomCross ca(shape.video, shape.audio, shape.cross, 63), cb(shape.video, shape.audio, shape.cross, 73);
  AskingBlock reading_vb(vb), reading_ab(ab);
  constexpr std::string_view kInside = "a block's reload, inside its reads";
  const auto site_now = []() {
    return host::current_poll_site != nullptr ? std::string_view(host::current_poll_site) : std::string_view();
  };

  // Never told yes: the asks at the part boundaries and the asks inside the reads are counted apart, by exact site name.
  {
    Result<Ltx25JointBlock> made = Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, DType::F32, va, aa, ca);
    ZT_REQUIRE_OK(made);
    std::uint32_t inside = 0, boundaries = 0;
    const std::function<bool()> count = [&inside, &boundaries, &site_now]() {
      const std::string_view site = site_now();
      if (site == kInside) {
        ++inside;
      } else if (site == "a block's reload") {
        ++boundaries;
      }
      return false;
    };
    ZT_REQUIRE_OK(made.value().reload(reading_vb, reading_ab, cb, &count));
    ZT_CHECK_EQ(boundaries, 3u);  // the asks the reload made before this change, and still makes, at its three part boundaries
    if (inside == 0) std::printf("the reload made %u ask(s) at its parts and none inside its reads\n", boundaries);
    ZT_CHECK(inside > 0);  // the reads asked: the scope is in force, and every slice is a place a cancel is read
  }

  // And a yes inside the reads ends the reload as cancelled, although every boundary ask is answered no: the form a job actually meets - a
  // cancel that arrives while a block is streaming in used to wait for the block's three parts to end.
  {
    Result<Ltx25JointBlock> again = Ltx25JointBlock::create(ctx, shape.video, shape.audio, shape.cross, DType::F32, va, aa, ca);
    ZT_REQUIRE_OK(again);
    const std::function<bool()> yes_inside = [&site_now]() { return site_now() == kInside; };
    ZT_CHECK_ERR(again.value().reload(reading_vb, reading_ab, cb, &yes_inside), Errc::Cancelled);
  }
}

// ============================================================================================ W8A8 for the LTX stages
//
// The int8 ConvRot layers of the video and audio blocks and of the cross attention run W8A8 when asked (BlockOptions::int8_linear, or the diagnostic
// variable ZETHUS_LTX_LINEAR): the checkpoint's int8 rows stay on the device as they are and nothing is decoded; the activation is rotated and quantized
// per row, the product is an int8 GEMM into int32 sums, and the dequantization (the row's scale times the activation's) is followed by the bias. The
// reference path (W8A16) decodes the rows to bfloat16 and rotates by GEMM. The two differ by the rounding of the activations to int8 and by the bias's
// second rounding, and by nothing else; every way of holding a block (reloaded, streamed ahead, kept in the bank) must give the same bits within W8A8.

namespace {

// The rotated layers' input widths (the stream widths, the inner widths, the feed-forward widths) are multiples of 256, the group the W8A8 operations are
// for, as small as that allows; the two streams differ in heads and head size, as the real ones do. The rows decode to weights of gain one, so a forward
// of several blocks stays in range.
const RowStyle kW8A8Style{256, true};

JointDims w8a8_joint(std::uint32_t layers) {
  JointShape s = small_shape();
  s.video.dim = 256;
  s.video.heads = 4;
  s.video.head_dim = 64;
  s.video.ff_dim = 512;
  s.video.context_dim = 256;
  s.audio.dim = 256;
  s.audio.heads = 2;
  s.audio.head_dim = 128;
  s.audio.ff_dim = 512;
  s.audio.context_dim = 256;
  s.cross.heads = 4;
  s.cross.head_dim = 64;
  JointDims d;
  d.video = small_video_model(s);
  d.audio = small_audio_model(s);
  d.cross = s.cross;
  d.cross_gate_timestep_scale = 500.0F;
  d.cross_max_pos = 12;
  d.video.layers = d.audio.layers = layers;
  return d;
}

BlockOptions linear_options(BlockOptions::Int8Linear mode) {
  BlockOptions options;
  options.int8_linear = mode;
  return options;
}

BlockOptions w8a8_options() { return linear_options(BlockOptions::Int8Linear::W8A8); }
BlockOptions w8a16_options() { return linear_options(BlockOptions::Int8Linear::W8A16); }

JointResult run_model(host::Context& ctx, const JointDims& dims, DType act, JointModelWeightSource& weights, const BlockOptions& options, const ModelData& data) {
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, act, weights, options);
  ZT_REQUIRE_OK(model);
  Result<JointResult> run = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(run);
  return std::move(run).value();
}

}  // namespace

// What W8A8 costs in numbers, per stream block: the relative L2 distance of its output from the W8A16 block's, which has no activation rounding. Per-row
// quantization of a rotated (so near-Gaussian) row has a noise of about 0.6 percent of the row's rms, a block has six such layers in a row and a softmax
// between them.
ZT_TEST(ltx25_w8a8, a_w8a8_block_is_the_w8a16_block_within_the_activation_rounding_and_holds_the_rows_not_the_decoded_weights) {
  const JointDims dims = w8a8_joint(1);
  for (std::uint64_t which = 0; which < 2; ++which) {
    const BlockDims& d = which == 0 ? dims.video.block : dims.audio.block;
    Lcg rng(41 + which);
    const StreamData in = make_stream(d, 12, 5, rng);
    Int8Block weights(d, 43 + which, which == 1, kW8A8Style);

    host::Context reference_ctx = plugin_context();
    Result<Ltx25Block> reference = Ltx25Block::create(reference_ctx, d, DType::BF16, weights, w8a16_options());
    ZT_REQUIRE_OK(reference);
    const std::uint64_t reference_bytes = reference_ctx.allocation_stats().live_bytes;
    Result<BlockResult> want = reference.value().run(in.view(), false);
    ZT_REQUIRE_OK(want);

    host::Context ctx = plugin_context();
    Result<Ltx25Block> block = Ltx25Block::create(ctx, d, DType::BF16, weights, w8a8_options());
    ZT_REQUIRE_OK(block);
    const std::uint64_t w8a8_bytes = ctx.allocation_stats().live_bytes;
    Result<BlockResult> got = block.value().run(in.view(), false);
    ZT_REQUIRE_OK(got);

    const double rel = rel_l2(got.value().x, widen(want.value().x));
    std::printf("  %s block: W8A8 vs W8A16 rel L2 %.3e; weights on the device %llu vs %llu bytes\n", which == 0 ? "video" : "audio", rel,
                static_cast<unsigned long long>(w8a8_bytes), static_cast<unsigned long long>(reference_bytes));
    ZT_CHECK(rel > 1e-4);  // a different computation: the activations really were rounded to int8
    ZT_CHECK(rel < 4e-2);
    // the rows as stored, not the decoded weights: a little over half of the bytes (the rotation matrix and the small vectors are the same)
    ZT_CHECK(w8a8_bytes * 10 < reference_bytes * 7);

    // the same block again: the same bits
    Result<BlockResult> again = block.value().run(in.view(), false);
    ZT_REQUIRE_OK(again);
    ZT_CHECK(same_bits(again.value().x, got.value().x));
  }
}

// What the stages count of the layers they hold (stage_layer_counts, which the job's result carries as ltx_layers): the form of each of a block's twelve linears, so that a
// receipt can say which numerics its clip was made in.
ZT_TEST(ltx25_w8a8, the_stages_count_the_layers_they_hold_by_the_form_they_hold_them_in) {
  const JointDims dims = w8a8_joint(1);
  const BlockDims& d = dims.video.block;
  Int8Block rows(d, 61, false, kW8A8Style);
  const auto counted = [&](DType activation, const BlockOptions& options, const char* architecture) {
    const EnvVariable arch("ZETHUS_MOCK_ARCHITECTURE", architecture);
    host::Context ctx = mock_backend_context();
    const StageLayerCounts before = stage_layer_counts();
    Result<Ltx25Block> block = Ltx25Block::create(ctx, d, activation, rows, options);
    ZT_REQUIRE_OK(block);
    const StageLayerCounts after = stage_layer_counts();
    return StageLayerCounts{after.int8_rows - before.int8_rows, after.decoded - before.decoded};
  };
  const auto is = [](const StageLayerCounts& got, std::uint64_t int8_rows, std::uint64_t decoded) { return got.int8_rows == int8_rows && got.decoded == decoded; };
  // A block has twelve linears; the ten that the checkpoint stores as rotated int8 rows are the ones a W8A8 stage holds as rows (the two it stores as floats, the
  // heads' gate logits, are held decoded whatever the stage does).
  constexpr std::uint64_t kLinearLayers = kLinearSlotCount;
  constexpr std::uint64_t kRows = 10;
  ZT_CHECK(is(counted(DType::BF16, w8a16_options(), ""), 0, kLinearLayers));
  ZT_CHECK(is(counted(DType::BF16, w8a8_options(), ""), kRows, kLinearLayers - kRows));
  ZT_CHECK(is(counted(DType::BF16, BlockOptions{}, ""), 0, kLinearLayers));                      // Auto on the host reference: the decoded layers
  ZT_CHECK(is(counted(DType::BF16, BlockOptions{}, "sm_120"), kRows, kLinearLayers - kRows));    // Auto on an NVIDIA architecture: the rows
  ZT_CHECK(is(counted(DType::BF16, BlockOptions{}, "gfx1201"), kRows, kLinearLayers - kRows));  // Auto on the Radeon RX 9070 XT (M1-022): the rows too
  ZT_CHECK(is(counted(DType::BF16, BlockOptions{}, "gfx1100"), 0, kLinearLayers));               // the 7900 XTX keeps the decoded layers it was qualified with
  ZT_CHECK(is(counted(DType::F32, BlockOptions{}, "sm_120"), 0, kLinearLayers));                 // Auto that cannot be W8A8: the decoded layers, quietly
  ZT_CHECK(is(counted(DType::F32, BlockOptions{}, "gfx1201"), 0, kLinearLayers));                // and on the 9070 XT as well
  {
    const EnvVariable named("ZETHUS_LTX_LINEAR", "w8a16");
    ZT_CHECK(is(counted(DType::BF16, BlockOptions{}, "sm_120"), 0, kLinearLayers));
  }
  // a refused creation counts nothing it did not put on the device (the explicit W8A8 on a backend without the operations is an error before any layer is uploaded)
  {
    const EnvVariable arch("ZETHUS_MOCK_ARCHITECTURE", "sm_120");
    const EnvVariable refused("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_ROTATE_QUANT_INT8)));
    host::Context ctx = mock_backend_context();
    const StageLayerCounts before = stage_layer_counts();
    ZT_CHECK(!Ltx25Block::create(ctx, d, DType::BF16, rows, w8a8_options()).ok());
    const StageLayerCounts after = stage_layer_counts();
    ZT_CHECK(is(StageLayerCounts{after.int8_rows - before.int8_rows, after.decoded - before.decoded}, 0, 0));
  }
}

ZT_TEST(ltx25_w8a8, a_w8a8_forward_is_the_w8a16_forward_within_the_activation_rounding) {
  const JointDims dims = w8a8_joint(3);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 171);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 169, true, kW8A8Style);
  const JointResult want = run_model(ctx, dims, DType::BF16, weights, w8a16_options(), data);
  const JointResult got = run_model(ctx, dims, DType::BF16, weights, w8a8_options(), data);
  const double video = rel_l2(got.video_velocity, widen(want.video_velocity));
  const double audio = rel_l2(got.audio_velocity, widen(want.audio_velocity));
  std::printf("  3-block forward: W8A8 vs W8A16 rel L2 video %.3e audio %.3e\n", video, audio);
  ZT_CHECK(video > 1e-4);
  ZT_CHECK(audio > 1e-4);
  ZT_CHECK(video < 8e-2);
  ZT_CHECK(audio < 8e-2);
}

// Which linear the stages run is the option's to say, then the variable's; the default is the reference path. The variable is the option's stand-in.
ZT_TEST(ltx25_w8a8, the_option_decides_whether_the_stages_run_w8a8_and_wins_over_the_variable) {
  const JointDims dims = w8a8_joint(2);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 173);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 175, true, kW8A8Style);
  const auto run = [&](BlockOptions::Int8Linear mode, const char* variable) {
    const EnvVariable env("ZETHUS_LTX_LINEAR", variable);  // "" removes it
    return run_model(ctx, dims, DType::BF16, weights, linear_options(mode), data);
  };
  using Mode = BlockOptions::Int8Linear;
  const JointResult reference = run(Mode::W8A16, "");
  const JointResult w8a8 = run(Mode::W8A8, "");
  ZT_CHECK(!same_bits(w8a8.video_velocity, reference.video_velocity));
  ZT_CHECK(!same_bits(w8a8.audio_velocity, reference.audio_velocity));
  const auto same = [](const JointResult& a, const JointResult& b) {
    return same_bits(a.video_velocity, b.video_velocity) && same_bits(a.audio_velocity, b.audio_velocity);
  };
  // Auto is W8A8 on an NVIDIA device or a Radeon RX 9070 XT (the CUDA and HIP builds of this file run on one) and the reference path everywhere else (the mock's architecture is "host"): the
  // numerics another backend was qualified with
  const Result<host::DeviceInfo> info = ctx.info();
  ZT_REQUIRE_OK(info);
  const JointResult& automatic = architecture_takes_w8a8_by_default(info.value().architecture) ? w8a8 : reference;
  std::printf("  device architecture '%s': Auto is %s\n", info.value().architecture.c_str(), &automatic == &w8a8 ? "W8A8" : "W8A16");
  ZT_CHECK(same(run(Mode::Auto, ""), automatic));
  ZT_CHECK(same(run(Mode::Auto, "w8a16"), reference));
  ZT_CHECK(same(run(Mode::Auto, "something else"), automatic));
  ZT_CHECK(same(run(Mode::Auto, "w8a8"), w8a8));
  ZT_CHECK(same(run(Mode::W8A16, "w8a8"), reference));  // the option wins
  ZT_CHECK(same(run(Mode::W8A8, "w8a16"), w8a8));
}

// The question an Auto choice asks of the device: an NVIDIA architecture (sm_<major><minor>, which the CUDA plugin reports) and the Radeon RX 9070 XT (the HIP
// plugin's gfx1201, since M1-021 and M1-022) take the fast form and nothing else does (the 7900 XTX's gfx1100 and the other gfx names, the host reference's
// "host", an empty name, a name that only contains the prefix, a gfx1201 with anything after it).
ZT_TEST(ltx25_w8a8, auto_takes_w8a8_on_an_nvidia_architecture_and_the_9070_xt_and_on_no_other) {
  for (const char* fast : {"sm_120", "sm_100", "sm_90a", "sm_89", "sm_75", "gfx1201"}) {
    ZT_CHECK(architecture_takes_w8a8_by_default(fast));
    ZT_CHECK(architecture_takes_fast_ltx_by_default(fast));  // the attention's Auto asks the same question: both choices were judged together
  }
  for (const char* other : {"gfx1100", "gfx1200", "gfx1030", "gfx942", "gfx1201:xnack-", "gfx12011", " gfx1201", "host", "mock", "", "sm", "sm120", "xsm_120", " sm_120"}) {
    ZT_CHECK(!architecture_takes_w8a8_by_default(other));
    ZT_CHECK(!architecture_takes_fast_ltx_by_default(other));
  }
  // the reference host backend this file runs on by default is one of the others (the binaries that run on a card report that card's architecture, and the
  // cases above hold the choice for every name)
#if !defined(ZETHUS_JOINT_TEST_CUDA) && !defined(ZETHUS_JOINT_TEST_HIP)
  host::Context ctx = plugin_context();
  const Result<host::DeviceInfo> info = ctx.info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK(!architecture_takes_w8a8_by_default(info.value().architecture));
#endif
}

// The wiring of that choice, on the mock told what architecture to report: a device that reports an NVIDIA one or gfx1201 gets W8A8 from Auto, any other gets the reference
// path, a name for either form (the option, the variable) wins over Auto, W8A8 asked for is W8A8 on any device, and an Auto that picked W8A8 gives it up quietly
// where the stage cannot run it (float32 activations, a backend without the int8 operations) where W8A8 asked for is an error that says why.
ZT_TEST(ltx25_w8a8, an_nvidia_architecture_makes_auto_w8a8_and_a_stage_that_cannot_run_it_takes_the_reference_quietly) {
  const JointDims dims = w8a8_joint(2);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 173);
  RandomJoint weights(dims, 175, true, kW8A8Style);
  using Mode = BlockOptions::Int8Linear;
  // The attention is pinned to the dense form: an NVIDIA architecture or gfx1201 also makes Auto take the fused attention (a choice of its own, which changes the bits), and
  // this test is about the linears.
  const auto run = [&](Mode mode, const char* architecture, const char* variable) {
    const EnvVariable arch("ZETHUS_MOCK_ARCHITECTURE", architecture);  // "" removes it: the mock's own "host"
    const EnvVariable env("ZETHUS_LTX_LINEAR", variable);
    BlockOptions options = linear_options(mode);
    options.attention_kernel = BlockOptions::AttentionKernel::Dense;
    host::Context ctx = mock_backend_context();
    return run_model(ctx, dims, DType::BF16, weights, options, data);
  };
  const auto same = [](const JointResult& a, const JointResult& b) {
    return same_bits(a.video_velocity, b.video_velocity) && same_bits(a.audio_velocity, b.audio_velocity);
  };
  const JointResult reference = run(Mode::W8A16, "", "");
  const JointResult w8a8 = run(Mode::W8A8, "", "");
  ZT_CHECK(!same(w8a8, reference));
  ZT_CHECK(same(run(Mode::Auto, "sm_120", ""), w8a8));
  ZT_CHECK(same(run(Mode::Auto, "sm_90a", ""), w8a8));
  ZT_CHECK(same(run(Mode::Auto, "gfx1201", ""), w8a8));            // the Radeon RX 9070 XT takes W8A8 from Auto as well (M1-022)
  ZT_CHECK(same(run(Mode::Auto, "gfx1201", "w8a16"), reference));   // and the variable withdraws it there too
  ZT_CHECK(same(run(Mode::Auto, "gfx1100", ""), reference));        // the 7900 XTX is untouched
  ZT_CHECK(same(run(Mode::Auto, "gfx942", ""), reference));
  ZT_CHECK(same(run(Mode::Auto, "", ""), reference));
  ZT_CHECK(same(run(Mode::Auto, "sm_120", "w8a16"), reference));   // the variable names a form: it wins over Auto
  ZT_CHECK(same(run(Mode::Auto, "sm_120", "something else"), w8a8));
  ZT_CHECK(same(run(Mode::W8A16, "sm_120", ""), reference));       // so does the option
  ZT_CHECK(same(run(Mode::W8A16, "sm_120", "w8a8"), reference));
  ZT_CHECK(same(run(Mode::W8A8, "gfx1100", ""), w8a8));            // and W8A8 asked for is W8A8 on any device
  ZT_CHECK(same(run(Mode::W8A8, "sm_120", "w8a16"), w8a8));

  const BlockDims& d = dims.video.block;
  Int8Block rows(d, 51, false, kW8A8Style);
  {  // float32 activations cannot run W8A8: Auto on an NVIDIA device takes the reference without a word; W8A8 asked for says why
    const EnvVariable arch("ZETHUS_MOCK_ARCHITECTURE", "sm_120");
    host::Context ctx = mock_backend_context();
    Result<Ltx25Block> quiet = Ltx25Block::create(ctx, d, DType::F32, rows);
    ZT_CHECK(quiet.ok());
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, rows, w8a8_options()), Errc::Unsupported, "bfloat16");
    RandomJoint joint(dims, 53, true, kW8A8Style);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, joint);
    ZT_REQUIRE_OK(model);
    ZT_CHECK(model.value().run(make_model_data(dims, 0.9F, 0.6F, 57).view(), false).ok());
  }
  {  // a backend without the int8 operations: the same two answers
    const EnvVariable arch("ZETHUS_MOCK_ARCHITECTURE", "sm_120");
    const EnvVariable refused("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_ROTATE_QUANT_INT8)));
    host::Context ctx = mock_backend_context();
    Result<Ltx25Block> quiet = Ltx25Block::create(ctx, d, DType::BF16, rows);
    ZT_CHECK(quiet.ok());
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::BF16, rows, w8a8_options()), Errc::Unsupported, "ROTATE_QUANT_INT8");
  }
}

ZT_TEST(ltx25_w8a8, a_stage_that_cannot_run_w8a8_or_loses_its_rows_says_why) {
  const JointDims dims = w8a8_joint(2);
  const BlockDims& d = dims.video.block;
  host::Context ctx = plugin_context();
  Int8Block weights(d, 51, false, kW8A8Style);

  // asked for where it cannot be done: the W8A8 operations are for bfloat16 activations
  ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, weights, w8a8_options()), Errc::Unsupported, "bfloat16");
  {
    const EnvVariable env("ZETHUS_LTX_LINEAR", "w8a8");
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, weights), Errc::Unsupported, "W8A8");
  }
  {  // and through the model, whose blocks are made by its first pass (the cross attention decides for itself, as the two streams' blocks do)
    RandomJoint joint(dims, 53, true, kW8A8Style);
    const ModelData data = make_model_data(dims, 0.9F, 0.6F, 57);
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::F32, joint, w8a8_options());
    ZT_REQUIRE_OK(model);
    ZT_CHECK_ERR_MSG(model.value().run(data.view(), false), Errc::Unsupported, "W8A8");
  }

  // a block made W8A8 is reloaded from rows: a source with none for a layer that was made from rows is refused by the layer's name, whatever the
  // decode setting says, and the error is the source's own
  Result<Ltx25Block> block = Ltx25Block::create(ctx, d, DType::BF16, weights, w8a8_options());
  ZT_REQUIRE_OK(block);
  Int8Block other(d, 52, false, kW8A8Style);
  ZT_REQUIRE_OK(block.value().reload(other));
  other.edit = [](LinearSlot slot, QuantizedLinear&) -> Status {
    if (slot == LinearSlot::Attn1Q) return make_error(Errc::Corrupt, "the rows are damaged");
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::Corrupt, "attn1.to_q");
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::Corrupt, "the rows are damaged");
  {
    const EnvVariable host_decode("ZETHUS_WEIGHT_DECODE", "host");
    ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::Corrupt, "the rows are damaged");  // W8A8 layers are not decoded, on the host or anywhere
  }
  other.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Attn2K) w.out_features += 1;
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::InvalidArgument, "attn2.to_k");
  other.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Attn2Out) w.scale.pop_back();
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::InvalidArgument, "attn2.to_out.0");
  other.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::FfIn) w.bias.assign(w.out_features, 0.5F);
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::InvalidArgument, "has a bias");
  other.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Attn1K) w.bias.clear();
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::InvalidArgument, "has no bias");
  other.edit = [](LinearSlot slot, QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Attn1V) w.rotation_group = 16;
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(other), Errc::Unsupported, "ConvRot group");

  // after the refusals a reload from good rows makes the block whole again, and it runs what a block made from them runs
  Lcg rng(55);
  const StreamData in = make_stream(d, 6, 3, rng);
  other.edit = nullptr;
  ZT_REQUIRE_OK(block.value().reload(other));
  Result<Ltx25Block> fresh = Ltx25Block::create(ctx, d, DType::BF16, other, w8a8_options());
  ZT_REQUIRE_OK(fresh);
  Result<BlockResult> a = block.value().run(in.view(), false);
  Result<BlockResult> b = fresh.value().run(in.view(), false);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(same_bits(a.value().x, b.value().x));
}

// A W8A8 block waits as its int8 rows and their scales and is swapped in, with nothing decoded: whichever way the model holds its blocks (reloaded into the
// resident one, streamed ahead through its standby set, kept whole in the bank) the velocities are the same bits, over sequences of two sizes (the scratch
// of the int8 products is made again for the larger).
ZT_TEST(ltx25_w8a8, w8a8_blocks_streamed_ahead_or_kept_in_the_bank_give_the_velocities_of_the_reloaded_blocks_bit_for_bit) {
  const EnvVariable w8a8("ZETHUS_LTX_LINEAR", "w8a8");
  const JointDims dims = w8a8_joint(5);
  const std::uint32_t blocks = dims.video.layers;
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 191);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 193, 3, 7);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 189, true, kW8A8Style);

  // the reference: every block's rows written into the resident block before it runs
  JointResult want, want_other;
  {
    const EnvVariable off("ZETHUS_LTX_PIPELINE", "off");
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(model);
    Result<JointResult> a = model.value().run(data.view(), false);
    Result<JointResult> b = model.value().run(other.view(), false);
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(b);
    ZT_CHECK_EQ(a.value().blocks_streamed_ahead, std::uint32_t{0});
    ZT_CHECK_EQ(b.value().blocks_streamed_ahead, std::uint32_t{0});
    want = std::move(a).value();
    want_other = std::move(b).value();
  }
  ZT_CHECK(want.video_velocity.size() != want_other.video_velocity.size());

  // the layers are formed as the reloads form them: the rows of the 28 layers that rotate go to the device, the six gates are floats
  const struct {
    const ModelData* in;
    const JointResult* expected;
  } passes[] = {{&data, &want}, {&data, &want}, {&other, &want_other}, {&data, &want}, {&other, &want_other}};

  {  // streamed ahead (the default): block 0 makes the model's block, the others stream
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
    ZT_REQUIRE_OK(model);
    std::uint64_t forward = 0;
    for (const auto& pass : passes) {
      Result<JointResult> run = model.value().run(pass.in->view(), false);
      ZT_REQUIRE_OK(run);
      ++forward;
      ZT_CHECK_EQ(run.value().blocks_streamed_ahead, forward == 1 ? blocks - 1 : blocks);
      ZT_CHECK(same_bits(run.value().video_velocity, pass.expected->video_velocity));
      ZT_CHECK(same_bits(run.value().audio_velocity, pass.expected->audio_velocity));
      const std::uint64_t activated = forward * blocks - 1;
      ZT_CHECK(decoded_as(model.value().weight_decode_counts(), activated * kBlockInt8Layers, activated * (kBlockLayers - kBlockInt8Layers)));
    }
  }
  {  // kept in the bank: the first pass fills it, the passes after it form every block from the card
    Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights, bank_options(1ULL << 30));
    ZT_REQUIRE_OK(model);
    std::uint64_t forward = 0, bytes = 0;
    for (const auto& pass : passes) {
      Result<JointResult> run = model.value().run(pass.in->view(), false);
      ZT_REQUIRE_OK(run);
      ++forward;
      const JointResult& got = run.value();
      ZT_CHECK(same_bits(got.video_velocity, pass.expected->video_velocity));
      ZT_CHECK(same_bits(got.audio_velocity, pass.expected->audio_velocity));
      ZT_CHECK_EQ(got.bank_blocks, blocks);
      ZT_CHECK_EQ(got.blocks_from_bank, forward == 1 ? std::uint32_t{0} : blocks);
      ZT_CHECK(got.bank_bytes > 0);
      if (forward == 1) bytes = got.bank_bytes;
      ZT_CHECK_EQ(got.bank_bytes, bytes);
      ZT_CHECK(decoded_as(model.value().weight_decode_counts(), forward * blocks * kBlockInt8Layers, forward * blocks * (kBlockLayers - kBlockInt8Layers)));
    }
    // a bank slot holds the rows and the scales (about two megabytes a block here), not decoded weights
    ZT_CHECK(bytes / blocks < 3'000'000);
    std::printf("  the W8A8 bank held %u blocks in %llu bytes\n", blocks, static_cast<unsigned long long>(bytes));
  }
}

// Z-320 for W8A8: the quantized activation, its row scales and the int32 sums are scratch like the rest, given back on request and made again by the
// next pass at the size it needs, with nothing kept at the largest size that was run.
ZT_TEST(ltx25_w8a8, the_w8a8_scratch_is_given_back_on_request_and_a_later_pass_makes_it_again_with_the_same_bits) {
  const EnvVariable w8a8("ZETHUS_LTX_LINEAR", "w8a8");
  JointDims dims = w8a8_joint(3);
  const ModelData data = make_model_data(dims, 0.9F, 0.6F, 201);
  const ModelData other = make_model_data(dims, 0.4F, 0.7F, 203, 3, 7);
  host::Context ctx = plugin_context();
  RandomJoint weights(dims, 199, true, kW8A8Style);
  const StreamedReferences want = streamed_references(ctx, dims, DType::BF16, weights, data, other);
  Result<Ltx25JointModel> model = Ltx25JointModel::create(ctx, dims, DType::BF16, weights);
  ZT_REQUIRE_OK(model);

  Result<JointResult> first = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(first);
  ZT_CHECK(same_bits(first.value().video_velocity, want.first.video_velocity));
  const host::AllocationStats held = ctx.allocation_stats();
  model.value().release_scratch();
  const host::AllocationStats given = ctx.allocation_stats();
  ZT_CHECK(given.live_buffers < held.live_buffers);
  ZT_CHECK(given.live_bytes < held.live_bytes);

  Result<JointResult> warm = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(warm);
  ZT_CHECK(same_bits(warm.value().video_velocity, want.first.video_velocity));
  ZT_CHECK(same_bits(warm.value().audio_velocity, want.first.audio_velocity));
  model.value().release_scratch();
  const host::AllocationStats baseline = ctx.allocation_stats();

  // the larger sequence, then given back: what the model holds is what it held after the smaller, not a byte more
  Result<JointResult> second = model.value().run(other.view(), false);
  ZT_REQUIRE_OK(second);
  ZT_CHECK(same_bits(second.value().video_velocity, want.second.video_velocity));
  ZT_CHECK(same_bits(second.value().audio_velocity, want.second.audio_velocity));
  model.value().release_scratch();
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);

  Result<JointResult> third = model.value().run(data.view(), false);
  ZT_REQUIRE_OK(third);
  ZT_CHECK(same_bits(third.value().video_velocity, want.first.video_velocity));
  ZT_CHECK(same_bits(third.value().audio_velocity, want.first.audio_velocity));
}
