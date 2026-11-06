// What the tests of the convolutional decoders share: a seeded generator, a float64 distance, the mock plugin's context, and a
// safetensors writer for the synthetic checkpoints they decode from. Test code only.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_vae_weights.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace zethus::ltx25::vae_test {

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

inline std::vector<float> random_floats(Lcg& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.next() * scale);
  return out;
}

using Vec = std::vector<double>;

inline Vec widen(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

inline host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// ||got - want|| / ||want|| (the absolute norm when want is all zeros).
inline double rel_l2(const std::vector<float>& got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

inline bool identical(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// ---------------------------------------------------------------------------------------- a cancel, and the create path's contract (Z-267, B3)

// The block the loaders read and copy in when ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS says nothing (ltx25_weight_load.hpp: 4 Mi elements), written out here so that a
// change of it is a change of what these tests expect and is seen.
inline constexpr std::uint64_t kWeightBlockElementsInForce = std::uint64_t{4} * 1024 * 1024;

// A cancel predicate that says no, and says yes at one ask (1 is the first; 0 is never): how many times it was asked, and from which place.
struct Asker {
  std::uint32_t asked{0};
  std::uint32_t yes_at{0};
  std::vector<std::string> sites;
  std::function<bool()> predicate() {
    return [this] {
      ++asked;
      sites.emplace_back(host::current_poll_site);
      return yes_at != 0 && asked == yes_at;
    };
  }
};

// An environment variable for the length of a scope (an empty value removes it).
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) { set(value); }
  ~ScopedEnv() { set(""); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set(const std::string& value) {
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

// The asks a create makes for one convolution of [out, in, taps] with a bias at a block of `block` elements (ltx25_weight_load.hpp), counted here from the
// definition and not from the code that makes them: one before it, then one between each two blocks of its read and permute (whole rows of in * taps
// elements, and a row is never cut), of the copy of its weight (out * in * taps elements) and of the copy of its bias (out elements).
inline std::uint32_t conv_load_asks(std::uint64_t out, std::uint64_t in, std::uint64_t taps, std::uint64_t block) {
  const auto blocks = [](std::uint64_t n, std::uint64_t per) { return (n + per - 1) / per; };
  const std::uint64_t row = std::max<std::uint64_t>(in * taps, 1);
  const std::uint64_t rows_a_block = std::max<std::uint64_t>(block / row, 1);
  return static_cast<std::uint32_t>(1 + (blocks(out, rows_a_block) - 1) + (blocks(out * in * taps, block) - 1) + (blocks(out, block) - 1));
}

// The same for a convolution a decoder uploads from the stored bytes (ltx25_weight_load.hpp: upload_permuted_conv), where the permute, the conversion and the
// copy of the weight are one pass over blocks of whole rows (rows of in * taps elements, a row is never cut): one ask before it, one between each two
// blocks of that pass, and one between each two blocks of the copy of its bias (out elements).
inline std::uint32_t stored_conv_load_asks(std::uint64_t out, std::uint64_t in, std::uint64_t taps, std::uint64_t block) {
  const auto blocks = [](std::uint64_t n, std::uint64_t per) { return (n + per - 1) / per; };
  const std::uint64_t row = std::max<std::uint64_t>(in * taps, 1);
  const std::uint64_t rows_a_block = std::max<std::uint64_t>(block / row, 1);
  return static_cast<std::uint32_t>(1 + (blocks(out, rows_a_block) - 1) + (blocks(out, block) - 1));
}

// A weight source that gives what another gives, except its stored bytes: the decoders read each convolution to float32 and make the device's weights
// from that, as they did before a source could offer its tensors as they are stored. What `inner` makes of a decoder it makes of one made through this, to the bit.
class ReadsToFloat final : public VaeWeightSource {
 public:
  explicit ReadsToFloat(VaeWeightSource& inner) : inner_(inner) {}
  Result<ConvWeights> conv(const std::string& stem) override { return inner_.conv(stem); }
  Result<ConvWeights> conv_polled(const std::string& stem, const std::function<bool()>* cancel, const char* site) override {
    return inner_.conv_polled(stem, cancel, site);
  }
  Result<std::vector<float>> statistic(VaeStatistic which) override { return inner_.statistic(which); }

 private:
  VaeWeightSource& inner_;
};

// The asks of one more copy to the device of `elements` values (no ask before it): one between each two blocks.
inline std::uint32_t copy_load_asks(std::uint64_t elements, std::uint64_t block) { return static_cast<std::uint32_t>((elements + block - 1) / block - 1); }

// What the create of every convolutional component (the video decoder, the audio decoder, the vocoder, the upscaler) must do with the cancel it is given,
// whatever the component is. `create(cancel)` makes the component with that cancel (a null pointer: none) and `outputs(component)` runs it on one fixed input and
// gives what comes out. For the block the loaders read and copy in as it is, and as blocks of a few elements (ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS), which cut
// every tensor of the tiny components many times over:
//   - asked and never told to stop, the create asks exactly `expected_asks(block)` times (the argument is the block in force, in elements), always from
//     `site`, and makes the component it makes with no cancel, to the bit (the outputs are the outputs). An ask dropped anywhere in a loader, or one
//     made twice, is a different count at some block: the tiny components have a few hundred asks, so every call site has its share;
//   - a yes at any ask ends it with Errc::Cancelled that says `site`, with no ask after the yes and nothing left on the device;
//   - the create that follows a cancelled one, with no cancel, is the component again, to the bit.
// `ctx` is the context the component's buffers are on, which nothing else may be using while this runs. `blocks` are the values of
// ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS the sweep is made at ("": the block in force); a component whose tensors are smaller than the smallest of them has asks
// the sweep does not reach, and adds a block smaller than they are.
template <class Create, class Outputs>
void check_create_cancel(host::Context& ctx, const char* site, const std::function<std::uint32_t(std::uint64_t)>& expected_asks, Create&& create,
                         Outputs&& outputs, std::initializer_list<const char*> blocks = {"", "4099", "97", "7"}) {
  const std::uint64_t baseline = ctx.allocation_stats().live_buffers;
  std::vector<float> want;
  {
    auto made = create(nullptr);
    ZT_REQUIRE_OK(made);
    want = outputs(made.value());
    ZT_REQUIRE(!want.empty());
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline);  // a component gives back all it holds when it goes
  std::uint32_t whole_asks = 0;
  std::uint32_t last_asks = 0;
  for (const char* block : blocks) {  // "": the block in force
    const ScopedEnv env("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", block);
    Asker never;
    const std::function<bool()> says_no = never.predicate();
    {
      auto made = create(&says_no);
      ZT_REQUIRE_OK(made);
      ZT_CHECK(identical(outputs(made.value()), want));
    }
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline);
    const std::uint64_t in_force = *block == '\0' ? kWeightBlockElementsInForce : std::stoull(block);
    ZT_CHECK_EQ(never.asked, expected_asks(in_force));
    for (const std::string& where : never.sites) ZT_CHECK_EQ(where, std::string(site));
    if (*block == '\0') whole_asks = never.asked;
    ZT_CHECK(never.asked >= last_asks);  // a smaller block never asks less
    last_asks = never.asked;

    // a yes at an ask: the first three, the middle, the last two, and a spread of the ones between
    const std::uint32_t total = never.asked;
    std::vector<std::uint32_t> ks{1U, 2U, 3U, total / 2, total - 1, total};
    const std::uint32_t every = std::max<std::uint32_t>(1U, total / 30U);
    for (std::uint32_t k = 4; k < total; k += every) ks.push_back(k);
    for (const std::uint32_t k : ks) {
      if (k == 0 || k > total) continue;
      Asker yes;
      yes.yes_at = k;
      const std::function<bool()> says_yes = yes.predicate();
      auto cancelled = create(&says_yes);
      ZT_CHECK(!cancelled.ok());
      if (!cancelled.ok()) {
        ZT_CHECK(cancelled.error().code == Errc::Cancelled);
        // the ask's own words, with nothing before them: which tensor was being loaded is not what the job says it was cancelled at
        ZT_CHECK_EQ(cancelled.error().message, std::string("the job was cancelled ") + site);
      }
      ZT_CHECK_EQ(yes.asked, k);  // nothing was asked after the yes: nothing was read, permuted or copied after it
      for (const std::string& where : yes.sites) ZT_CHECK_EQ(where, std::string(site));
    }
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline);  // every cancelled create gave back what it had copied
    {
      auto again = create(nullptr);
      ZT_REQUIRE_OK(again);
      ZT_CHECK(identical(outputs(again.value()), want));
    }
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline);
  }
  ZT_CHECK(last_asks > whole_asks);  // and the smallest block cuts what the block in force read in one piece
}

// ------------------------------------------------------------------------------- a create that runs out of device memory (Z-267, B3)

// The pretend device the walk below makes: a mebibyte (ZETHUS_MOCK_MEMORY_MB, which the mock reads as it makes each context).
inline constexpr std::uint64_t kWalkDeviceBytes = std::uint64_t{1} << 20;

// The number that follows `marker` in `text` (the mock's words for a full device: "the mock device has N bytes free; M were requested").
inline bool number_after(const std::string& text, const char* marker, std::uint64_t& out) {
  const std::size_t at = text.find(marker);
  if (at == std::string::npos) return false;
  const char* from = text.c_str() + at + std::strlen(marker);
  char* end = nullptr;
  const unsigned long long value = std::strtoull(from, &end, 10);
  if (end == from) return false;
  out = value;
  return true;
}

// A create on a device that has room for `room` more bytes fails at the first allocation that does not fit, in the mock's words for it; with the room grown by
// what that allocation lacked, the next probe fails at the allocation after it. Walking the room up from nothing therefore fails every allocation the create
// makes, once, in the order it makes them, and the probe with room for all of them makes the component. `create(ctx)` makes the component on a context and
// returns its Result. What every failure owes is checked here (Errc::OutOfMemory, the mock's words in the message, everything the create had made given back,
// the device holding the buffer that left the room and nothing else); what the message says in front of the mock's words is the caller's to check, from the
// messages this returns, in the order of the allocations.
template <class Create>
std::vector<std::string> walk_create_out_of_memory(Create&& create) {
  std::vector<std::string> failures;
  std::uint64_t room = 0;
  bool made = false;
  for (std::size_t probe = 0; probe < 512 && !made; ++probe) {
    const ScopedEnv small("ZETHUS_MOCK_MEMORY_MB", "1");
    host::Context ctx = mock_context();
    ZT_REQUIRE(room < kWalkDeviceBytes);
    Result<host::Buffer> filler = ctx.allocate(kWalkDeviceBytes - room);  // the rest of the device is taken
    ZT_REQUIRE_OK(filler);
    auto result = create(ctx);
    if (result.ok()) {
      made = true;
      break;
    }
    const Error& error = result.error();
    ZT_CHECK(error.code == Errc::OutOfMemory);
    std::uint64_t free_then = 0, requested = 0;
    const bool said = number_after(error.message, "the mock device has ", free_then) && number_after(error.message, " bytes free; ", requested);
    ZT_CHECK(said);
    ZT_CHECK(!said || requested > free_then);
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{1});  // the filler, and nothing the create made and did not give back
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, kWalkDeviceBytes - room);
    failures.push_back(error.message);
    if (!said) break;
    room += requested - free_then;
  }
  ZT_CHECK(made);
  return failures;
}

// ----------------------------------------------------------------------------------------------- a safetensors file

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

inline std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

inline std::vector<std::uint8_t> half_bytes(const std::vector<float>& v, bool bfloat) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = bfloat ? f32_to_bf16(v[i]) : f32_to_f16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}
inline std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& v) { return half_bytes(v, true); }
inline std::vector<std::uint8_t> f16_bytes(const std::vector<float>& v) { return half_bytes(v, false); }

inline std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(),
                   shape.c_str(), static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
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

// ------------------------------------------------------------------------------------------ a gate on the context (Z-267, B3)
// What a convolutional component's operations are asked and told when a gate (host::OpGate, backend_host.hpp) sits on the context, and what they are cut
// into: one place for the tests of the video decoder, the audio decoder, the vocoder and the upscaler, which all run on nothing but Context::op.

// The output extents of a convolution, from its descriptor alone (dilation 1, as every decoder's convolution has; the stride is the descriptor's, 1 for every
// convolution but the video encoder's unshuffles).
inline std::array<std::int64_t, 3> conv_output(const zethus_op_desc& d) {
  std::array<std::int64_t, 3> out{};
  for (std::size_t a = 0; a < 3; ++a) {
    const std::int64_t stride = d.stride[a] == 0 ? 1 : d.stride[a];
    out[a] = (std::int64_t{d.extent[a]} + d.pad_before[a] + d.pad_after[a] - d.kernel[a]) / stride + 1;
  }
  return out;
}

// Whether the kit leaves a convolution whole whatever is asked of it (cut_conv): a strided call or one with groups (the video encoder's unshuffles), whose piece
// boundaries are not the stride-1 arithmetic.
inline bool left_whole(const zethus_op_desc& d) {
  if (d.groups > 1) return true;
  for (std::size_t a = 0; a < 3; ++a) {
    if (d.stride[a] > 1) return true;
  }
  return false;
}

// The axis a convolution is cut along: the first whose output is longer than one (the frames of a video, else its rows, else its columns).
inline std::size_t leading_axis(const zethus_op_desc& d) {
  const std::array<std::int64_t, 3> out = conv_output(d);
  for (std::size_t a = 0; a < 3; ++a) {
    if (out[a] > 1) return a;
  }
  return 0;
}

// How many pieces a convolution of this descriptor is cut into when `n` are wanted, worked out here from its geometry and nothing else: along the leading
// axis, when every axis before that one has extent one in the input (a piece of any other axis is not a contiguous range of the buffer, so the convolution
// stays whole), and never into more pieces than the output has rows along it.
inline std::uint32_t pieces_expected(const zethus_op_desc& d, std::uint32_t n) {
  if (left_whole(d)) return 1;
  const std::array<std::int64_t, 3> out = conv_output(d);
  const std::size_t axis = leading_axis(d);
  if (out[axis] <= 1) return 1;
  for (std::size_t b = 0; b < axis; ++b) {
    if (d.extent[b] != 1) return 1;
  }
  const std::int64_t count = std::min<std::int64_t>(n, out[axis]);
  if (count < 2) return 1;
  // a piece whose taps reach no row of the input (a pad longer than the kernel reaches, with the piece at the end where the pad is) is not a piece the kit makes:
  // it leaves the whole convolution whole
  for (std::int64_t i = 0; i < count; ++i) {
    const std::int64_t begin = out[axis] * i / count;
    const std::int64_t end = out[axis] * (i + 1) / count;
    const std::int64_t first = begin - static_cast<std::int64_t>(d.pad_before[axis]);
    const std::int64_t past = end - static_cast<std::int64_t>(d.pad_before[axis]) + static_cast<std::int64_t>(d.kernel[axis]) - 1;
    if (std::min<std::int64_t>(past, d.extent[axis]) <= std::max<std::int64_t>(first, 0)) return 1;
  }
  return static_cast<std::uint32_t>(count);
}

// A gate that asks for every convolution to be cut into `slices` pieces and writes down what passes through it: how many operations it was asked and told
// about, and the descriptor of every convolution. From the `refuse_from`-th operation on (0: never) it refuses them.
class SliceGate final : public host::OpGate {
 public:
  explicit SliceGate(std::uint32_t slices) : slices_(slices) {}

  Status before_op(const zethus_op_desc&) override {
    ++asked;
    if (refuse_from != 0 && asked >= refuse_from) return make_error(Errc::Cancelled, "refused by the test gate");
    return {};
  }
  Status after_op(const zethus_op_desc& d) override {
    ++told;
    if (d.kind == ZETHUS_OP_CONV || d.kind == ZETHUS_OP_CONV_TRANSPOSE) {
      convs.push_back(d);
      conv_weight += host::op_weight(d);
    }
    return {};
  }
  std::uint32_t slices_wanted(const zethus_op_desc& d) const override { return d.kind == ZETHUS_OP_CONV ? slices_ : 1U; }

  std::uint32_t asked{0};
  std::uint32_t told{0};
  std::uint32_t refuse_from{0};
  std::vector<zethus_op_desc> convs;  // the convolutions and transposed convolutions, in order
  double conv_weight{0.0};            // what they weigh (host::op_weight), summed

 private:
  std::uint32_t slices_;
};

// The convolutions of a cut run are the pieces the geometry says, in order, and the pieces of one are that convolution: the same channels, kernel, flags and
// extents on the axes that are not cut, and output rows that add up to the whole's. `whole` holds only convolutions (SliceGate::convs of an uncut run is
// that plus the transposed ones, which are never cut: pass them through `cut_convs_only`).
inline void check_pieces(const std::vector<zethus_op_desc>& whole, const std::vector<zethus_op_desc>& cut, std::uint32_t slices) {
  std::size_t at = 0;
  for (const zethus_op_desc& d : whole) {
    const std::uint32_t count = d.kind == ZETHUS_OP_CONV ? pieces_expected(d, slices) : 1U;
    if (at + count > cut.size()) {
      zt::record_failure(__FILE__, __LINE__, strf("the cut run made %zu convolutions, fewer than its geometry asks for", cut.size()));
      return;
    }
    const std::size_t axis = leading_axis(d);
    std::int64_t rows = 0;
    for (std::uint32_t p = 0; p < count; ++p) {
      const zethus_op_desc& piece = cut[at + p];
      ZT_CHECK_EQ(static_cast<int>(piece.kind), static_cast<int>(d.kind));
      ZT_CHECK_EQ(piece.channels_in, d.channels_in);
      ZT_CHECK_EQ(piece.channels_out, d.channels_out);
      ZT_CHECK_EQ(piece.flags, d.flags);
      ZT_CHECK_EQ(piece.dtype, d.dtype);
      ZT_CHECK_EQ(piece.aux_dtype, d.aux_dtype);
      ZT_CHECK_EQ(piece.groups, d.groups);
      for (std::size_t a = 0; a < 3; ++a) {
        ZT_CHECK_EQ(piece.kernel[a], d.kernel[a]);
        ZT_CHECK_EQ(piece.stride[a], d.stride[a]);
        ZT_CHECK_EQ(piece.dilation[a], d.dilation[a]);
        if (a != axis || count == 1) {
          ZT_CHECK_EQ(piece.extent[a], d.extent[a]);
          ZT_CHECK_EQ(piece.pad_before[a], d.pad_before[a]);
          ZT_CHECK_EQ(piece.pad_after[a], d.pad_after[a]);
        }
      }
      rows += conv_output(piece)[axis];
    }
    if (d.kind == ZETHUS_OP_CONV) ZT_CHECK_EQ(rows, conv_output(d)[axis]);
    at += count;
  }
  ZT_CHECK_EQ(at, cut.size());
}

// The step a component's error message says it was in (every decoder prefixes the error of a step with "<who>, step N '<name>' (<kind>): "); -1 when there
// is none.
inline std::size_t step_of(const std::string& message) {
  const std::size_t at = message.find(", step ");
  std::size_t step = static_cast<std::size_t>(-1);
  if (at == std::string::npos || std::sscanf(message.c_str() + at, ", step %zu", &step) != 1) return static_cast<std::size_t>(-1);
  return step;
}

}  // namespace zethus::ltx25::vae_test
