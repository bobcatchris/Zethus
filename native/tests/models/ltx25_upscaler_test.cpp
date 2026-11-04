// The LTX 2.5 latent upscalers (spatial and temporal) with no checkpoint: small upscalers with synthetic weights through
// the mock backend plugin, checked against a float64 implementation written in this file that shares no code with the one
// under test. It follows the engine's definitions (ltx_core/model/upsampler/model.py, res_block.py, pixel_shuffle.py):
// 3x3x3 convolutions with one zero of padding, GroupNorm over 32 groups (here 2) with its affine and eps 1e-5, SiLU after
// the first norm of a block and after the residual add of the second, the per-frame 2D upsampling convolution and
// PixelShuffleND(2) of the spatial model, the 3D upsampling convolution and PixelShuffleND(1) with the first frame
// dropped of the temporal one. The same graphs against the real checkpoints and the engine's golden tensors are
// ltx25_upscaler_golden_test.
//
// What is checked: the family dimensions and the output grids; both upscalers in float32 and the spatial one in
// bfloat16 against the reference; reuse over grids; the checkpoint reader on a file written in the test (unprefixed
// keys, a bfloat16 tensor among float32 ones); the refusals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/ltx25_upscaler.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

// Small but faithful: 4 latent channels, 8 mid channels, 2 norm groups, 2 blocks per stage.
LatentUpscalerDims tiny_dims(bool spatial) {
  LatentUpscalerDims d;
  d.in_channels = 4;
  d.mid_channels = 8;
  d.blocks_per_stage = 2;
  d.norm_groups = 2;
  d.spatial = spatial;
  d.temporal = !spatial;
  return d;
}

// --------------------------------------------------------------------------------------------- the synthetic weights

class SynthSource final : public UpscalerWeightSource {
 public:
  std::map<std::string, std::vector<float>> store;

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    const auto found = store.find(name);
    if (found == store.end()) return make_error(Errc::NotFound, "no synthetic tensor '" + name + "'");
    std::uint64_t expect = 1;
    for (const std::uint64_t d : shape) expect *= d;
    if (found->second.size() != expect) {
      return make_error(Errc::InvalidArgument, strf("synthetic tensor '%s' has %zu values, %llu asked", name.c_str(), found->second.size(),
                                                   static_cast<unsigned long long>(expect)));
    }
    return found->second;
  }
};

void put(SynthSource& s, Lcg& rng, const std::string& name, std::size_t n, double scale) { s.store[name] = random_floats(rng, n, scale); }

// A source that remembers what it was asked for, and answers from another.
class RecordingSource final : public UpscalerWeightSource {
 public:
  struct Request {
    std::string name;
    std::vector<std::uint64_t> shape;
  };
  explicit RecordingSource(UpscalerWeightSource& inner) : inner_(inner) {}
  std::vector<Request> requests;

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    requests.push_back({name, std::vector<std::uint64_t>(shape.begin(), shape.end())});
    return inner_.tensor(name, shape);
  }

 private:
  UpscalerWeightSource& inner_;
};

void put_block(SynthSource& s, Lcg& rng, const std::string& stem, std::uint32_t mid) {
  put(s, rng, stem + ".conv1.weight", std::size_t{mid} * mid * 27, 0.15);
  put(s, rng, stem + ".conv1.bias", mid, 0.1);
  put(s, rng, stem + ".norm1.weight", mid, 0.3);
  put(s, rng, stem + ".norm1.bias", mid, 0.1);
  put(s, rng, stem + ".conv2.weight", std::size_t{mid} * mid * 27, 0.15);
  put(s, rng, stem + ".conv2.bias", mid, 0.1);
  put(s, rng, stem + ".norm2.weight", mid, 0.3);
  put(s, rng, stem + ".norm2.bias", mid, 0.1);
}

SynthSource make_source(const LatentUpscalerDims& d) {
  SynthSource s;
  Lcg rng(9182);
  const std::uint32_t mid = d.mid_channels, in = d.in_channels;
  put(s, rng, "initial_conv.weight", std::size_t{mid} * in * 27, 0.2);
  put(s, rng, "initial_conv.bias", mid, 0.1);
  put(s, rng, "initial_norm.weight", mid, 0.3);
  put(s, rng, "initial_norm.bias", mid, 0.1);
  for (std::uint32_t i = 0; i < d.blocks_per_stage; ++i) {
    put_block(s, rng, "res_blocks." + std::to_string(i), mid);
    put_block(s, rng, "post_upsample_res_blocks." + std::to_string(i), mid);
  }
  if (d.spatial) {
    put(s, rng, "upsampler.0.weight", std::size_t{4} * mid * mid * 9, 0.15);
    put(s, rng, "upsampler.0.bias", 4 * mid, 0.1);
  } else {
    put(s, rng, "upsampler.0.weight", std::size_t{2} * mid * mid * 27, 0.15);
    put(s, rng, "upsampler.0.bias", 2 * mid, 0.1);
  }
  put(s, rng, "final_conv.weight", std::size_t{in} * mid * 27, 0.2);
  put(s, rng, "final_conv.bias", in, 0.1);
  return s;
}

// ------------------------------------------------------------------------------------------------ the reference, f64

// [frames][height][width][channels], channels last.
struct Grid3 {
  UpscalerGrid g{};
  std::uint32_t ch{0};
  Vec v;
  Grid3() = default;
  Grid3(UpscalerGrid grid, std::uint32_t c) : g(grid), ch(c), v(std::size_t{grid.frames} * grid.height * grid.width * c, 0.0) {}
  std::size_t at(std::uint32_t f, std::uint32_t h, std::uint32_t w, std::uint32_t c) const {
    return ((std::size_t{f} * g.height + h) * g.width + w) * ch + c;
  }
};

// A copy on purpose: callers hold one tensor while asking for the next.
Vec W(const SynthSource& s, const std::string& name) {
  const auto found = s.store.find(name);
  ZT_REQUIRE(found != s.store.end());
  return widen(found->second);
}

// Zero-padded convolution, weight [out][in][k0][k1][k2] as stored, kernel (k0, k1, k2) with its own pads.
Grid3 conv_ref(const Grid3& x, const Vec& w, const Vec& b, std::uint32_t out, std::array<std::uint32_t, 3> kernel,
               std::array<std::uint32_t, 3> pad) {
  Grid3 y(x.g, out);
  const std::array<std::uint32_t, 3> ext{x.g.frames, x.g.height, x.g.width};
  for (std::uint32_t f = 0; f < ext[0]; ++f) {
    for (std::uint32_t h = 0; h < ext[1]; ++h) {
      for (std::uint32_t ww = 0; ww < ext[2]; ++ww) {
        for (std::uint32_t co = 0; co < out; ++co) {
          double acc = b[co];
          for (std::uint32_t ci = 0; ci < x.ch; ++ci) {
            for (std::uint32_t a = 0; a < kernel[0]; ++a) {
              const long sf = static_cast<long>(f + a) - static_cast<long>(pad[0]);
              if (sf < 0 || sf >= static_cast<long>(ext[0])) continue;
              for (std::uint32_t bb = 0; bb < kernel[1]; ++bb) {
                const long sh = static_cast<long>(h + bb) - static_cast<long>(pad[1]);
                if (sh < 0 || sh >= static_cast<long>(ext[1])) continue;
                for (std::uint32_t c = 0; c < kernel[2]; ++c) {
                  const long sw = static_cast<long>(ww + c) - static_cast<long>(pad[2]);
                  if (sw < 0 || sw >= static_cast<long>(ext[2])) continue;
                  const std::size_t wi = ((std::size_t{co} * x.ch + ci) * kernel[0] + a) * kernel[1] * kernel[2] + bb * kernel[2] + c;
                  acc += w[wi] * x.v[x.at(static_cast<std::uint32_t>(sf), static_cast<std::uint32_t>(sh), static_cast<std::uint32_t>(sw), ci)];
                }
              }
            }
          }
          y.v[y.at(f, h, ww, co)] = acc;
        }
      }
    }
  }
  return y;
}

Grid3 group_norm_ref(const Grid3& x, const Vec& gamma, const Vec& beta, std::uint32_t groups, bool silu) {
  Grid3 y = x;
  const std::size_t positions = std::size_t{x.g.frames} * x.g.height * x.g.width;
  const std::uint32_t per_group = x.ch / groups;
  for (std::uint32_t g = 0; g < groups; ++g) {
    double sum = 0.0, squares = 0.0;
    for (std::size_t p = 0; p < positions; ++p) {
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const double value = x.v[p * x.ch + g * per_group + c];
        sum += value;
        squares += value * value;
      }
    }
    const double n = static_cast<double>(positions * per_group);
    const double mean = sum / n;
    const double var = std::max(squares / n - mean * mean, 0.0);
    const double inv = 1.0 / std::sqrt(var + 1e-5);
    for (std::size_t p = 0; p < positions; ++p) {
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const std::uint32_t channel = g * per_group + c;
        double value = (x.v[p * x.ch + channel] - mean) * inv * gamma[channel] + beta[channel];
        if (silu) value = value / (1.0 + std::exp(-value));
        y.v[p * x.ch + channel] = value;
      }
    }
  }
  return y;
}

Grid3 block_ref(const Grid3& x, const SynthSource& s, const std::string& stem, const LatentUpscalerDims& d) {
  Grid3 h = conv_ref(x, W(s, stem + ".conv1.weight"), W(s, stem + ".conv1.bias"), d.mid_channels, {3, 3, 3}, {1, 1, 1});
  h = group_norm_ref(h, W(s, stem + ".norm1.weight"), W(s, stem + ".norm1.bias"), d.norm_groups, true);
  h = conv_ref(h, W(s, stem + ".conv2.weight"), W(s, stem + ".conv2.bias"), d.mid_channels, {3, 3, 3}, {1, 1, 1});
  h = group_norm_ref(h, W(s, stem + ".norm2.weight"), W(s, stem + ".norm2.bias"), d.norm_groups, false);
  for (std::size_t i = 0; i < h.v.size(); ++i) {
    double value = h.v[i] + x.v[i];
    h.v[i] = value / (1.0 + std::exp(-value));
  }
  return h;
}

Grid3 upscaler_ref(const std::vector<float>& latent, UpscalerGrid grid, const SynthSource& s, const LatentUpscalerDims& d) {
  Grid3 x(grid, d.in_channels);
  x.v = widen(latent);
  x = conv_ref(x, W(s, "initial_conv.weight"), W(s, "initial_conv.bias"), d.mid_channels, {3, 3, 3}, {1, 1, 1});
  x = group_norm_ref(x, W(s, "initial_norm.weight"), W(s, "initial_norm.bias"), d.norm_groups, true);
  for (std::uint32_t i = 0; i < d.blocks_per_stage; ++i) x = block_ref(x, s, "res_blocks." + std::to_string(i), d);
  if (d.spatial) {
    x = conv_ref(x, W(s, "upsampler.0.weight"), W(s, "upsampler.0.bias"), 4 * d.mid_channels, {1, 3, 3}, {0, 1, 1});
    Grid3 y({grid.frames, 2 * grid.height, 2 * grid.width}, d.mid_channels);
    for (std::uint32_t f = 0; f < grid.frames; ++f) {
      for (std::uint32_t h = 0; h < 2 * grid.height; ++h) {
        for (std::uint32_t w = 0; w < 2 * grid.width; ++w) {
          for (std::uint32_t c = 0; c < d.mid_channels; ++c) {
            // channel (c * 2 + h % 2) * 2 + w % 2 of the shuffle's input
            y.v[y.at(f, h, w, c)] = x.v[x.at(f, h / 2, w / 2, (c * 2 + h % 2) * 2 + w % 2)];
          }
        }
      }
    }
    x = y;
  } else {
    x = conv_ref(x, W(s, "upsampler.0.weight"), W(s, "upsampler.0.bias"), 2 * d.mid_channels, {3, 3, 3}, {1, 1, 1});
    Grid3 y({2 * grid.frames - 1, grid.height, grid.width}, d.mid_channels);
    for (std::uint32_t f = 0; f < y.g.frames; ++f) {
      for (std::uint32_t h = 0; h < grid.height; ++h) {
        for (std::uint32_t w = 0; w < grid.width; ++w) {
          for (std::uint32_t c = 0; c < d.mid_channels; ++c) {
            // frame (f + 1) of the shuffled tensor, channel c * 2 + (f + 1) % 2 of the convolution's output
            const std::uint32_t sf = f + 1;
            y.v[y.at(f, h, w, c)] = x.v[x.at(sf / 2, h, w, c * 2 + sf % 2)];
          }
        }
      }
    }
    x = y;
  }
  const UpscalerGrid out_grid = x.g;
  for (std::uint32_t i = 0; i < d.blocks_per_stage; ++i) x = block_ref(x, s, "post_upsample_res_blocks." + std::to_string(i), d);
  ZT_REQUIRE(x.g == out_grid);
  x = conv_ref(x, W(s, "final_conv.weight"), W(s, "final_conv.bias"), d.in_channels, {3, 3, 3}, {1, 1, 1});
  return x;
}

std::vector<float> make_latent(UpscalerGrid grid, std::uint32_t channels, std::uint64_t seed) {
  Lcg rng(seed);
  return random_floats(rng, std::size_t{grid.frames} * grid.height * grid.width * channels, 0.7);
}

void check_against_ref(host::Context& ctx, const LatentUpscalerDims& dims, DType activation, double bound, const char* label) {
  SynthSource source = make_source(dims);
  Result<LatentUpscaler> upscaler = LatentUpscaler::create(ctx, dims, activation, source);
  ZT_REQUIRE_OK(upscaler);
  const UpscalerGrid grid{3, 4, 5};
  const std::vector<float> latent = make_latent(grid, dims.in_channels, 5150);
  Result<std::vector<float>> run = upscaler.value().run(latent, grid);
  ZT_REQUIRE_OK(run);
  const Grid3 ref = upscaler_ref(latent, grid, source, dims);
  ZT_REQUIRE(dims.output_grid(grid) == ref.g);
  const double err = rel_l2(run.value(), ref.v);
  std::printf("%s: rel_l2 %.3e (bound %.1e)\n", label, err, bound);
  ZT_CHECK(err <= bound);
}

}  // namespace

ZT_TEST(ltx25_upscaler, the_family_dimensions_are_the_engines) {
  const LatentUpscalerDims spatial = ltx25_spatial_upscaler_dims();
  ZT_CHECK_EQ(spatial.in_channels, 128U);
  ZT_CHECK_EQ(spatial.mid_channels, 1024U);
  ZT_CHECK_EQ(spatial.blocks_per_stage, 4U);
  ZT_CHECK_EQ(spatial.norm_groups, 32U);
  ZT_CHECK(spatial.spatial && !spatial.temporal);
  ZT_CHECK((spatial.output_grid({3, 4, 5}) == UpscalerGrid{3, 8, 10}));
  const LatentUpscalerDims temporal = ltx25_temporal_upscaler_dims();
  ZT_CHECK_EQ(temporal.mid_channels, 512U);
  ZT_CHECK(!temporal.spatial && temporal.temporal);
  ZT_CHECK((temporal.output_grid({3, 4, 5}) == UpscalerGrid{5, 4, 5}));
  ZT_CHECK((temporal.output_grid({2, 1, 1}) == UpscalerGrid{3, 1, 1}));
}

ZT_TEST(ltx25_upscaler, the_spatial_upscaler_matches_a_float64_reference_in_float32) {
  host::Context ctx = mock_context();
  check_against_ref(ctx, tiny_dims(true), DType::F32, 1e-4, "spatial f32");
}

ZT_TEST(ltx25_upscaler, the_temporal_upscaler_matches_a_float64_reference_in_float32) {
  host::Context ctx = mock_context();
  check_against_ref(ctx, tiny_dims(false), DType::F32, 1e-4, "temporal f32");
}

ZT_TEST(ltx25_upscaler, the_spatial_upscaler_in_bfloat16_stays_close_to_the_reference) {
  host::Context ctx = mock_context();
  check_against_ref(ctx, tiny_dims(true), DType::BF16, 3e-2, "spatial bf16");
}

ZT_TEST(ltx25_upscaler, grids_of_other_sizes_run_against_the_reference_too) {
  host::Context ctx = mock_context();
  const LatentUpscalerDims dims = tiny_dims(true);
  SynthSource source = make_source(dims);
  Result<LatentUpscaler> upscaler = LatentUpscaler::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(upscaler);
  for (const UpscalerGrid grid : {UpscalerGrid{2, 3, 3}, UpscalerGrid{4, 5, 2}, UpscalerGrid{1, 2, 7}}) {
    const std::vector<float> latent = make_latent(grid, dims.in_channels, 60 + grid.height);
    Result<std::vector<float>> run = upscaler.value().run(latent, grid);
    ZT_REQUIRE_OK(run);
    const Grid3 ref = upscaler_ref(latent, grid, source, dims);
    ZT_CHECK(rel_l2(run.value(), ref.v) <= 1e-4);
  }
}

namespace {

// The checkpoint file of a synthetic source, written as the real ones are stored: unprefixed keys, one weight in bfloat16, one bias in float16 and everything
// else in float32.
std::filesystem::path write_synth_checkpoint(const LatentUpscalerDims& dims, const SynthSource& source, const std::string& file_name) {
  std::vector<TensorSpec> tensors;
  const auto add = [&](const std::string& name, std::vector<std::uint64_t> shape) {
    const std::vector<float>& values = source.store.at(name);
    TensorSpec t;
    t.name = name;
    t.shape = std::move(shape);
    if (name.ends_with("initial_conv.weight")) {
      t.dtype = "BF16";
      t.bytes = bf16_bytes(values);
    } else if (name.ends_with("final_conv.bias")) {
      t.dtype = "F16";
      t.bytes = f16_bytes(values);
    } else {
      t.dtype = "F32";
      t.bytes = f32_bytes(values);
    }
    tensors.push_back(std::move(t));
  };
  const std::uint32_t mid = dims.mid_channels, in = dims.in_channels;
  add("initial_conv.weight", {mid, in, 3, 3, 3});
  add("initial_conv.bias", {mid});
  add("initial_norm.weight", {mid});
  add("initial_norm.bias", {mid});
  for (std::uint32_t i = 0; i < dims.blocks_per_stage; ++i) {
    for (const char* prefix : {"res_blocks", "post_upsample_res_blocks"}) {
      const std::string stem = std::string(prefix) + "." + std::to_string(i);
      add(stem + ".conv1.weight", {mid, mid, 3, 3, 3});
      add(stem + ".conv1.bias", {mid});
      add(stem + ".norm1.weight", {mid});
      add(stem + ".norm1.bias", {mid});
      add(stem + ".conv2.weight", {mid, mid, 3, 3, 3});
      add(stem + ".conv2.bias", {mid});
      add(stem + ".norm2.weight", {mid});
      add(stem + ".norm2.bias", {mid});
    }
  }
  if (dims.spatial) {  // the per-frame 2D convolution of the spatial model: a weight of rank four
    add("upsampler.0.weight", {4ull * mid, mid, 3, 3});
    add("upsampler.0.bias", {4 * mid});
  } else {
    add("upsampler.0.weight", {2ull * mid, mid, 3, 3, 3});
    add("upsampler.0.bias", {2 * mid});
  }
  add("final_conv.weight", {in, mid, 3, 3, 3});
  add("final_conv.bias", {in});

  return write_safetensors(file_name, tensors);
}

// A source that gives what another gives, except its stored bytes: the upscaler reads every tensor to float32 and makes the device's weights from that, as it
// did before a source could offer its tensors as they are stored.
class UpscalerReadsToFloat final : public UpscalerWeightSource {
 public:
  explicit UpscalerReadsToFloat(UpscalerWeightSource& inner) : inner_(inner) {}
  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override { return inner_.tensor(name, shape); }

 private:
  UpscalerWeightSource& inner_;
};

}  // namespace

ZT_TEST(ltx25_upscaler, the_checkpoint_reader_reads_unprefixed_keys_of_every_float_type) {
  const LatentUpscalerDims dims = tiny_dims(false);
  SynthSource source = make_source(dims);
  const std::filesystem::path path = write_synth_checkpoint(dims, source, "ltx25_upscaler_synth.safetensors");
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointUpscalerSource from_file(file.value());
  host::Context ctx = mock_context();
  Result<LatentUpscaler> upscaler = LatentUpscaler::create(ctx, dims, DType::F32, from_file);
  ZT_REQUIRE_OK(upscaler);
  const UpscalerGrid grid{3, 3, 4};
  const std::vector<float> latent = make_latent(grid, dims.in_channels, 97);
  Result<std::vector<float>> run = upscaler.value().run(latent, grid);
  ZT_REQUIRE_OK(run);
  Result<LatentUpscaler> upscaler2 = LatentUpscaler::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(upscaler2);
  Result<std::vector<float>> run2 = upscaler2.value().run(latent, grid);
  ZT_REQUIRE_OK(run2);
  ZT_CHECK(rel_l2(run.value(), widen(run2.value())) <= 2e-3);  // two tensors detoured through half precision
}

ZT_TEST(ltx25_upscaler, refusals) {
  host::Context ctx = mock_context();
  const LatentUpscalerDims dims = tiny_dims(true);
  SynthSource source = make_source(dims);
  {
    LatentUpscalerDims bad = dims;
    bad.temporal = true;  // both
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, bad, DType::F32, source);
    ZT_CHECK(!u.ok());
  }
  {
    LatentUpscalerDims bad = dims;
    bad.spatial = false;  // neither
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, bad, DType::F32, source);
    ZT_CHECK(!u.ok());
  }
  {
    LatentUpscalerDims bad = dims;
    bad.norm_groups = 3;  // 8 % 3 != 0
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, bad, DType::F32, source);
    ZT_CHECK(!u.ok());
  }
  {
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, dims, DType::F16, source);
    ZT_CHECK(!u.ok());
  }
  {
    SynthSource empty;
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, dims, DType::F32, empty);
    ZT_CHECK(!u.ok());
    if (!u.ok()) ZT_CHECK(u.error().message.find("initial_conv") != std::string::npos);
  }
  {
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, dims, DType::F32, source);
    ZT_REQUIRE_OK(u);
    const std::vector<float> latent = make_latent({3, 4, 5}, dims.in_channels, 5);
    Result<std::vector<float>> short_latent = u.value().run(std::span<const float>(latent.data(), latent.size() - 1), {3, 4, 5});
    ZT_CHECK(!short_latent.ok());
    Result<std::vector<float>> empty_grid = u.value().run(latent, {0, 4, 5});
    ZT_CHECK(!empty_grid.ok());
  }
  {
    const LatentUpscalerDims temporal = tiny_dims(false);
    SynthSource tsource = make_source(temporal);
    Result<LatentUpscaler> u = LatentUpscaler::create(ctx, temporal, DType::F32, tsource);
    ZT_REQUIRE_OK(u);
    const std::vector<float> latent = make_latent({1, 3, 3}, temporal.in_channels, 5);
    Result<std::vector<float>> one_frame = u.value().run(latent, {1, 3, 3});
    ZT_CHECK(!one_frame.ok());
  }
}

// ================================================================================================= the op gate (Z-267, B3)
// The upscaler asks before every operation it queues when it is given a cancel (host::PacedOps), a yes ends the run with Errc::Cancelled with nothing queued
// after it, and the upscaler runs as before afterwards; with no cancel it is not paced and leaves alone any gate the context already holds. The video
// decoder's tests hold the same of its decode (ltx25_video_vae_test), with the cutting of its convolutions on top.

namespace {

struct GateRig {
  LatentUpscalerDims dims;
  SynthSource source;
  host::Context ctx = mock_context();
  std::optional<LatentUpscaler> upscaler;

  GateRig(bool spatial, DType act) : dims(tiny_dims(spatial)), source(make_source(dims)) {
    Result<LatentUpscaler> created = LatentUpscaler::create(ctx, dims, act, source);
    ZT_REQUIRE_OK(created);
    upscaler.emplace(std::move(created).value());
  }
};

constexpr UpscalerGrid kGateGrid{3, 4, 5};

}  // namespace

ZT_TEST(ltx25_upscaler, a_cancel_asked_before_every_operation_ends_the_run_and_the_upscaler_goes_on_working) {
  for (const bool spatial : {true, false}) {
    GateRig rig(spatial, DType::F32);
    const std::vector<float> latent = make_latent(kGateGrid, rig.dims.in_channels, 400);

    // how many operations a run makes
    SliceGate census(1);
    rig.ctx.set_op_gate(&census);
    Result<std::vector<float>> clean = rig.upscaler->run(latent, kGateGrid);
    rig.ctx.set_op_gate(nullptr);
    ZT_REQUIRE_OK(clean);
    const std::uint32_t total = census.told;
    ZT_REQUIRE(total > 20U);

    // never cancelled: one ask per operation from the place the run names, the latent what it was, and the gate that was on the context put back
    SliceGate outer(1);
    rig.ctx.set_op_gate(&outer);
    std::uint32_t asks = 0;
    std::string site;
    const std::function<bool()> never = [&] {
      ++asks;
      site = host::current_poll_site;
      return false;
    };
    Result<std::vector<float>> run = rig.upscaler->run(latent, kGateGrid, &never, 0.0);
    ZT_REQUIRE_OK(run);
    ZT_CHECK_EQ(asks, total);
    ZT_CHECK_EQ(site, "inside the latent upscaler");
    ZT_CHECK(identical(run.value(), clean.value()));
    ZT_CHECK(rig.ctx.op_gate() == &outer);
    ZT_CHECK_EQ(outer.told, 0U);

    // a yes at the k-th ask: Cancelled, no ask after it, and the upscaler runs as before
    for (const std::uint32_t k : {1U, 2U, total / 2, total - 1, total}) {
      std::uint32_t asked = 0;
      const std::function<bool()> yes_at_k = [&asked, k] { return ++asked == k; };
      Result<std::vector<float>> cancelled = rig.upscaler->run(latent, kGateGrid, &yes_at_k, 0.0);
      ZT_CHECK_ERR_MSG(cancelled, Errc::Cancelled, "the job was cancelled inside the latent upscaler");
      ZT_CHECK_EQ(asked, k);
      ZT_CHECK(rig.ctx.op_gate() == &outer);
      ZT_CHECK_EQ(std::string(host::current_poll_site), "inside the latent upscaler");
      rig.ctx.set_op_gate(nullptr);
      Result<std::vector<float>> after = rig.upscaler->run(latent, kGateGrid);
      ZT_REQUIRE_OK(after);
      ZT_CHECK(identical(after.value(), clean.value()));
      rig.ctx.set_op_gate(&outer);
    }
    rig.ctx.set_op_gate(nullptr);
  }
}

ZT_TEST(ltx25_upscaler, a_run_ahead_bound_no_operation_fits_in_drains_the_device_after_every_operation_and_changes_no_value) {
  GateRig rig(true, DType::F32);
  const std::vector<float> latent = make_latent(kGateGrid, rig.dims.in_channels, 410);
  SliceGate census(1);  // how many operations a run makes
  rig.ctx.set_op_gate(&census);
  Result<std::vector<float>> clean = rig.upscaler->run(latent, kGateGrid);
  rig.ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(clean);
  const std::uint32_t operations = census.told;
  ZT_REQUIRE(operations > 20U);

  // The upscaler's convolutions are whole operations (its kit does not cut them), so the bound shows in one place only: the waits for the device. A run
  // makes of its own (the read-back waits inside the download) are the same in every run below; under a bound no operation fits in the pacer adds one
  // after every operation, so that a cancel is read within one of them. A bound of 0 turns the pacing off, and a run with no cancel to ask is not paced
  // whatever the bound says.
  const std::function<bool()> never = [] { return false; };
  const auto waits = [&](const std::function<bool()>* cancel, double bound_ms) -> std::uint64_t {
    const std::uint64_t before = rig.ctx.synchronize_count();
    Result<std::vector<float>> run = rig.upscaler->run(latent, kGateGrid, cancel, bound_ms);
    ZT_CHECK(run.ok());
    if (run.ok()) ZT_CHECK(identical(run.value(), clean.value()));  // pacing changes no value
    ZT_CHECK(rig.ctx.op_gate() == nullptr);                          // and leaves no gate behind
    return rig.ctx.synchronize_count() - before;
  };
  const std::uint64_t own = waits(nullptr, 0.0);
  const std::uint64_t unbounded = waits(&never, 0.0);
  const std::uint64_t unasked = waits(nullptr, 1e-6);
  const std::uint64_t bounded = waits(&never, 1e-6);
  ZT_CHECK_EQ(unbounded, own);
  ZT_CHECK_EQ(unasked, own);
  ZT_CHECK_EQ(bounded, own + operations);
}

ZT_TEST(ltx25_upscaler, a_run_with_no_cancel_is_not_paced_and_leaves_the_gate_on_the_context_alone) {
  GateRig rig(true, DType::F32);
  const std::vector<float> latent = make_latent(kGateGrid, rig.dims.in_channels, 420);
  const std::function<bool()> empty;  // a predicate with nothing in it is no cancel either
  for (const std::function<bool()>* cancel : {static_cast<const std::function<bool()>*>(nullptr), &empty}) {
    SliceGate mine(1);
    rig.ctx.set_op_gate(&mine);
    Result<std::vector<float>> run = rig.upscaler->run(latent, kGateGrid, cancel, 5.0);  // with nothing to ask there is no bound, whatever this says
    rig.ctx.set_op_gate(nullptr);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(mine.told > 20U);  // the gate that was there saw every operation, so the run installed none of its own
    ZT_CHECK_EQ(mine.asked, mine.told);
  }
}

// ================================================================================================= the create path (Z-267, B3)
// The upscaler's create reads, permutes and copies 950 MB of weights on the real checkpoint (4.4 to 5.1 s before the blocks, 1.4 to 1.5 s after), asking its
// cancel before each convolution and normalisation and between the blocks of rows inside a tensor (ltx25_weight_load.hpp), from "while the latent
// upscaler's weights load". What every create owes its cancel is checked in check_create_cancel (ltx25_vae_test_util.hpp).

ZT_TEST(ltx25_upscaler, a_create_given_a_cancel_asks_before_what_it_loads_and_a_yes_ends_it_with_nothing_kept) {
  for (const bool spatial : {true, false}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const LatentUpscalerDims dims = tiny_dims(spatial);
      SynthSource source = make_source(dims);
      host::Context ctx = mock_context();
      const std::vector<float> latent = make_latent(kGateGrid, dims.in_channels, 410);
      // Every convolution the upscaler loads is one of [out, in, taps...] with a bias, loaded as a whole by one call (the normalisations are two vectors the
      // create keeps on the host): one ask before each, and between the blocks of its permute, of the copy of its weight and of the copy of its bias. The
      // convolutions are what the upscaler asked its source for with a weight of three axes or more, in the order it loads them.
      struct Conv {
        std::uint64_t out, in, taps;
      };
      std::vector<Conv> convs;
      {
        RecordingSource recorder(source);
        Result<LatentUpscaler> once = LatentUpscaler::create(ctx, dims, act, recorder);
        ZT_REQUIRE_OK(once);
        for (const RecordingSource::Request& r : recorder.requests) {
          if (!r.name.ends_with(".weight") || r.shape.size() < 3) continue;
          std::uint64_t taps = 1;
          for (std::size_t a = 2; a < r.shape.size(); ++a) taps *= r.shape[a];
          convs.push_back({r.shape[0], r.shape[1], taps});
        }
      }
      ZT_REQUIRE(convs.size() >= 4U);
      const std::function<std::uint32_t(std::uint64_t)> expected = [&convs](std::uint64_t block) {
        std::uint32_t asks = 0;
        for (const Conv& c : convs) asks += conv_load_asks(c.out, c.in, c.taps, block);
        return asks;
      };
      check_create_cancel(
          ctx, "while the latent upscaler's weights load", expected,
          [&](const std::function<bool()>* cancel) { return LatentUpscaler::create(ctx, dims, act, source, cancel); },
          [&](LatentUpscaler& upscaler) {
            Result<std::vector<float>> run = upscaler.run(latent, kGateGrid);
            ZT_CHECK_OK(run);
            return run.ok() ? run.value() : std::vector<float>{};
          });
    }
  }
}

// The device's weights made from the checkpoint's stored bytes (CheckpointUpscalerSource::stored) are the weights made from the float32 reads, bit for bit: a
// file with a bfloat16 weight, a float16 bias and float32 for the rest, both upscalers, both activation types, the same run on both.
ZT_TEST(ltx25_upscaler, an_upscaler_made_from_the_stored_bytes_is_the_one_made_from_the_float32_reads_to_the_bit) {
  for (const bool spatial : {true, false}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const LatentUpscalerDims dims = tiny_dims(spatial);
      SynthSource source = make_source(dims);
      Result<SafetensorsFile> file = SafetensorsFile::open(write_synth_checkpoint(
          dims, source, std::string("ltx25_upscaler_stored_") + (spatial ? "spatial_" : "temporal_") + dtype_name(act) + ".safetensors"));
      ZT_REQUIRE_OK(file);
      CheckpointUpscalerSource checkpoint(file.value());
      UpscalerReadsToFloat to_float(checkpoint);
      host::Context ctx = mock_context();
      Result<LatentUpscaler> from_stored = LatentUpscaler::create(ctx, dims, act, checkpoint);
      Result<LatentUpscaler> from_floats = LatentUpscaler::create(ctx, dims, act, to_float);
      ZT_REQUIRE_OK(from_stored);
      ZT_REQUIRE_OK(from_floats);
      const UpscalerGrid grid{3, 4, 5};
      const std::vector<float> latent = make_latent(grid, dims.in_channels, 98);
      Result<std::vector<float>> a = from_stored.value().run(latent, grid);
      Result<std::vector<float>> b = from_floats.value().run(latent, grid);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      ZT_CHECK(identical(a.value(), b.value()));
    }
  }
}

// The same create asks as many times as the definition says when it makes the weights from the stored bytes: one before each convolution and between the blocks of
// the one pass that permutes, rounds and copies its weight, and of the copy of its bias; and a yes at any ask ends it with nothing kept.
ZT_TEST(ltx25_upscaler, a_create_from_the_stored_bytes_asks_between_the_blocks_of_one_pass_and_a_yes_ends_it_with_nothing_kept) {
  for (const bool spatial : {true, false}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const LatentUpscalerDims dims = tiny_dims(spatial);
      SynthSource source = make_source(dims);
      Result<SafetensorsFile> file = SafetensorsFile::open(write_synth_checkpoint(
          dims, source, std::string("ltx25_upscaler_stored_cancel_") + (spatial ? "spatial_" : "temporal_") + dtype_name(act) + ".safetensors"));
      ZT_REQUIRE_OK(file);
      CheckpointUpscalerSource checkpoint(file.value());
      host::Context ctx = mock_context();
      const std::vector<float> latent = make_latent(kGateGrid, dims.in_channels, 411);
      struct Conv {
        std::uint64_t out, in, taps;
      };
      std::vector<Conv> convs;
      {
        RecordingSource recorder(source);
        Result<LatentUpscaler> once = LatentUpscaler::create(ctx, dims, act, recorder);
        ZT_REQUIRE_OK(once);
        for (const RecordingSource::Request& r : recorder.requests) {
          if (!r.name.ends_with(".weight") || r.shape.size() < 3) continue;
          std::uint64_t taps = 1;
          for (std::size_t a = 2; a < r.shape.size(); ++a) taps *= r.shape[a];
          convs.push_back({r.shape[0], r.shape[1], taps});
        }
      }
      ZT_REQUIRE(convs.size() >= 4U);
      const std::function<std::uint32_t(std::uint64_t)> expected = [&convs](std::uint64_t block) {
        std::uint32_t asks = 0;
        for (const Conv& c : convs) asks += stored_conv_load_asks(c.out, c.in, c.taps, block);
        return asks;
      };
      check_create_cancel(
          ctx, "while the latent upscaler's weights load", expected,
          [&](const std::function<bool()>* cancel) { return LatentUpscaler::create(ctx, dims, act, checkpoint, cancel); },
          [&](LatentUpscaler& upscaler) {
            Result<std::vector<float>> run = upscaler.run(latent, kGateGrid);
            ZT_CHECK_OK(run);
            return run.ok() ? run.value() : std::vector<float>{};
          });
    }
  }
}
