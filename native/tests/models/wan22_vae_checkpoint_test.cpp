#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/models/wan22_vae_checkpoint.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
using fixtures::Tensor;

namespace {

std::size_t elements(const Tensor& t) {
  std::size_t n = 1;
  for (auto d : t.shape) n *= static_cast<std::size_t>(d);
  return n;
}

void store(Tensor& t, std::size_t i, float value) {
  std::memcpy(t.data.data() + i * sizeof(float), &value, sizeof(value));
}

// Independent synthetic oracle. It does NOT call the loader's schema or helpers.
// Explicit sequential indices for BOTH residual counts catch incorrect strides.
// Every element varies, including temporal/spatial axes and the final element.
struct Synthetic {
  bool payload{true};
  std::vector<Tensor> tensors;
  std::vector<std::string> forbidden;
  wan::VaeWeights expected;

  std::vector<float> scalar(const std::string& name, std::vector<std::uint64_t> shape) {
    Tensor t{name, DType::F32, std::move(shape), {}};
    std::vector<float> values;
    if (payload) {
      values.resize(elements(t));
      t.data.resize(values.size() * sizeof(float));
      const auto seed = tensors.size() + 1;
      for (std::size_t i = 0; i < values.size(); ++i) {
        const auto integer = static_cast<int>((seed * 100003 + i * 17) % 1000003) - 500001;
        values[i] = static_cast<float>(integer) * (1.0f / 16777216.0f);
        store(t, i, values[i]);
      }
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
    else forbidden.push_back(stem + ".shortcut");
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
    auto& w = expected.encoder;
    w.input = conv("encoder.conv1", c.dim, 3, {3, 3, 3});
    const std::vector<std::vector<int>> ids = c.num_res_blocks == 2
        ? std::vector<std::vector<int>>{{0, 1}, {3, 4}, {6, 7}, {9, 10}}
        : std::vector<std::vector<int>>{{0}, {2}, {4}, {6}};
    const std::array<int, 3> sample = c.num_res_blocks == 2 ? std::array<int, 3>{2, 5, 8}
                                                         : std::array<int, 3>{1, 3, 5};
    const std::array<std::size_t, 4> inputs{c.dim, c.dim, 2 * c.dim, 4 * c.dim};
    const std::array<std::size_t, 4> outputs{c.dim, 2 * c.dim, 4 * c.dim, 4 * c.dim};
    for (std::size_t s = 0; s < 4; ++s) {
      for (std::size_t r = 0; r < ids[s].size(); ++r) {
        w.stages[s].residuals.push_back(residual("encoder.downsamples." + std::to_string(ids[s][r]),
                                                r == 0 ? inputs[s] : outputs[s], outputs[s]));
      }
      if (s == 3) continue;
      const auto stem = "encoder.downsamples." + std::to_string(sample[s]);
      auto& res = w.stages[s].resample;
      res.mode = s == 0 ? wan::VaeResampleMode::Down2d : wan::VaeResampleMode::Down3d;
      res.spatial = conv(stem + ".resample.1", outputs[s], outputs[s], {1, 3, 3}, true);
      if (s != 0) res.temporal = conv(stem + ".time_conv", outputs[s], outputs[s], {3, 1, 1});
      else forbidden.push_back(stem + ".time_conv");
    }
    const auto unused = c.num_res_blocks == 2 ? "encoder.downsamples.11" : "encoder.downsamples.7";
    forbidden.push_back(std::string(unused) + ".resample.1");
    forbidden.push_back(std::string(unused) + ".time_conv");
    w.middle = middle("encoder.middle", 4 * c.dim);
    w.head_norm = norm("encoder.head.0", 4 * c.dim);
    w.head = conv("encoder.head.2", 2 * c.z_dim, 4 * c.dim, {3, 3, 3});
    w.posterior = conv("conv1", 2 * c.z_dim, 2 * c.z_dim, {1, 1, 1});
  }

  void decoder(const wan::VaeConfig& c) {
    auto& w = expected.decoder;
    w.latent = conv("conv2", c.z_dim, c.z_dim, {1, 1, 1});
    w.input = conv("decoder.conv1", 4 * c.dim, c.z_dim, {3, 3, 3});
    w.middle = middle("decoder.middle", 4 * c.dim);
    const std::vector<std::vector<int>> ids = c.num_res_blocks == 2
        ? std::vector<std::vector<int>>{{0, 1, 2}, {4, 5, 6}, {8, 9, 10}, {12, 13, 14}}
        : std::vector<std::vector<int>>{{0, 1}, {3, 4}, {6, 7}, {9, 10}};
    const std::array<int, 3> sample = c.num_res_blocks == 2 ? std::array<int, 3>{3, 7, 11}
                                                         : std::array<int, 3>{2, 5, 8};
    const std::array<std::size_t, 4> inputs{4 * c.dim, 2 * c.dim, 2 * c.dim, c.dim};
    const std::array<std::size_t, 4> outputs{4 * c.dim, 4 * c.dim, 2 * c.dim, c.dim};
    for (std::size_t s = 0; s < 4; ++s) {
      for (std::size_t r = 0; r < ids[s].size(); ++r) {
        w.stages[s].residuals.push_back(residual("decoder.upsamples." + std::to_string(ids[s][r]),
                                                r == 0 ? inputs[s] : outputs[s], outputs[s]));
      }
      if (s == 3) continue;
      const auto stem = "decoder.upsamples." + std::to_string(sample[s]);
      auto& res = w.stages[s].resample;
      res.mode = s == 2 ? wan::VaeResampleMode::Up2d : wan::VaeResampleMode::Up3d;
      res.spatial = conv(stem + ".resample.1", outputs[s] / 2, outputs[s], {1, 3, 3}, true);
      if (s != 2) res.temporal = conv(stem + ".time_conv", 2 * outputs[s], outputs[s], {3, 1, 1});
      else forbidden.push_back(stem + ".time_conv");
    }
    const auto unused = c.num_res_blocks == 2 ? "decoder.upsamples.15" : "decoder.upsamples.11";
    forbidden.push_back(std::string(unused) + ".resample.1");
    forbidden.push_back(std::string(unused) + ".time_conv");
    w.head_norm = norm("decoder.head.0", c.dim);
    w.head = conv("decoder.head.2", 3, c.dim, {3, 3, 3});
  }
};

Synthetic half(bool decoder, const wan::VaeConfig& c, bool payload = true) {
  Synthetic result;
  result.payload = payload;
  if (decoder) result.decoder(c);
  else result.encoder(c);
  return result;
}

// Build only the header with a logical (possibly huge) data extent, not data.
SafetensorsIndex header_index(const std::vector<Tensor>& tensors) {
  std::string json = "{";
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    if (offset != 0) json += ",";
    const auto bytes = elements(t) * dtype_size(t.dtype);
    json += "\"" + t.name + "\":{\"dtype\":\"" + dtype_name(t.dtype) + "\",\"shape\":[" +
            fixtures::dims_text(t.shape) + "],\"data_offsets\":[" + std::to_string(offset) + "," +
            std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  json += "}";
  auto prefix = fixtures::assemble(json, {});
  auto index = parse_safetensors_header(fixtures::as_bytes(prefix), prefix.size() + offset);
  ZT_REQUIRE_OK(index);
  return std::move(index).value();
}

SafetensorsFile open_set(const std::vector<Tensor>& tensors, bool unaligned = false) {
  static unsigned serial = 0;
  const auto path = zt::scratch_dir() / ("wan22_vae_checkpoint_" + std::to_string(++serial) + ".safetensors");
  auto json = fixtures::header_json(tensors);
  if (unaligned) while (json.size() % 4 != 1) json.push_back(' ');
  const auto bytes = fixtures::assemble(json, fixtures::concat_data(tensors), !unaligned);
  zt::write_file(path, bytes);
  auto file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  return std::move(file).value();
}

void equal_values(const std::vector<float>& actual, const std::vector<float>& expected) {
  ZT_REQUIRE_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) ZT_CHECK_EQ(actual[i], expected[i]);
}

void equal_conv(const wan::VaeConvWeights& a, const wan::VaeConvWeights& b) {
  ZT_CHECK_EQ(a.in_channels, b.in_channels);
  ZT_CHECK_EQ(a.out_channels, b.out_channels);
  for (std::size_t k = 0; k < 3; ++k) ZT_CHECK_EQ(a.kernel[k], b.kernel[k]);
  equal_values(a.weight, b.weight);
  equal_values(a.bias, b.bias);
}

void equal_residual(const wan::VaeResidualWeights& a, const wan::VaeResidualWeights& b) {
  equal_values(a.norm1.gamma, b.norm1.gamma);
  equal_values(a.norm2.gamma, b.norm2.gamma);
  equal_conv(a.conv1, b.conv1);
  equal_conv(a.conv2, b.conv2);
  equal_conv(a.shortcut, b.shortcut);
}

void equal_middle(const wan::VaeMiddleWeights& a, const wan::VaeMiddleWeights& b) {
  equal_residual(a.first, b.first);
  equal_values(a.attention.norm.gamma, b.attention.norm.gamma);
  equal_conv(a.attention.qkv, b.attention.qkv);
  equal_conv(a.attention.projection, b.attention.projection);
  equal_residual(a.second, b.second);
}

void equal_stages(const std::array<wan::VaeStageWeights, 4>& a, const std::array<wan::VaeStageWeights, 4>& b) {
  for (std::size_t s = 0; s < 4; ++s) {
    ZT_REQUIRE_EQ(a[s].residuals.size(), b[s].residuals.size());
    for (std::size_t r = 0; r < a[s].residuals.size(); ++r) equal_residual(a[s].residuals[r], b[s].residuals[r]);
    ZT_CHECK_EQ(a[s].resample.mode, b[s].resample.mode);
    equal_conv(a[s].resample.spatial, b[s].resample.spatial);
    equal_conv(a[s].resample.temporal, b[s].resample.temporal);
  }
}

void equal_encoder(const wan::VaeEncoderWeights& a, const wan::VaeEncoderWeights& b) {
  equal_conv(a.input, b.input);
  equal_stages(a.stages, b.stages);
  equal_middle(a.middle, b.middle);
  equal_values(a.head_norm.gamma, b.head_norm.gamma);
  equal_conv(a.head, b.head);
  equal_conv(a.posterior, b.posterior);
}

void equal_decoder(const wan::VaeDecoderWeights& a, const wan::VaeDecoderWeights& b) {
  equal_conv(a.latent, b.latent);
  equal_conv(a.input, b.input);
  equal_middle(a.middle, b.middle);
  equal_stages(a.stages, b.stages);
  equal_values(a.head_norm.gamma, b.head_norm.gamma);
  equal_conv(a.head, b.head);
}

Status validate(bool decoder, const SafetensorsIndex& index, const wan::VaeConfig& config,
                const std::function<bool()>& cancel = {}) {
  return decoder ? wan::validate_vae_decoder_checkpoint(index, config, cancel)
                 : wan::validate_vae_encoder_checkpoint(index, config, cancel);
}

Status load(bool decoder, const SafetensorsFile& file, const wan::VaeConfig& config,
            const std::function<bool()>& cancel = {}) {
  if (decoder) {
    auto weights = wan::load_vae_decoder_weights(file, config, cancel);
    if (!weights) return std::move(weights).take_error();
  } else {
    auto weights = wan::load_vae_encoder_weights(file, config, cancel);
    if (!weights) return std::move(weights).take_error();
  }
  return {};
}

}  // namespace

ZT_TEST(wan22_vae_checkpoint, every_encoder_scalar_and_geometry_matches_independent_unaligned_fixtures) {
  for (const auto config : {wan::VaeConfig{2, 1, 1}, wan::VaeConfig{4, 3, 2}}) {
    auto synthetic = half(false, config);
    std::reverse(synthetic.tensors.begin(), synthetic.tensors.end());
    auto file = open_set(synthetic.tensors, true);
    for (const auto& t : file.index().tensors) ZT_CHECK(!file.index().is_naturally_aligned(t));
    auto weights = wan::load_vae_encoder_weights(file, config);
    ZT_REQUIRE_OK(weights);
    ZT_REQUIRE_OK(wan::vae_validate_encoder(*weights, config));
    file.close();
    equal_encoder(*weights, synthetic.expected.encoder);
  }
}

ZT_TEST(wan22_vae_checkpoint, every_decoder_scalar_and_geometry_matches_independent_unaligned_fixtures) {
  for (const auto config : {wan::VaeConfig{2, 1, 1}, wan::VaeConfig{4, 3, 2}}) {
    auto synthetic = half(true, config);
    std::reverse(synthetic.tensors.begin(), synthetic.tensors.end());
    auto file = open_set(synthetic.tensors, true);
    for (const auto& t : file.index().tensors) ZT_CHECK(!file.index().is_naturally_aligned(t));
    auto weights = wan::load_vae_decoder_weights(file, config);
    ZT_REQUIRE_OK(weights);
    ZT_REQUIRE_OK(wan::vae_validate_decoder(*weights, config));
    file.close();
    equal_decoder(*weights, synthetic.expected.decoder);
  }
}

ZT_TEST(wan22_vae_checkpoint, combined_owning_weights_and_reduced_host_encode_decode_match_synthetic_oracle) {
  const wan::VaeConfig config{2, 1, 1};
  Synthetic synthetic;
  synthetic.encoder(config);
  synthetic.decoder(config);
  auto file = open_set(synthetic.tensors);
  auto weights = wan::load_vae_weights(file, config);
  auto second = wan::load_vae_weights(file, config);
  ZT_REQUIRE_OK(weights);
  ZT_REQUIRE_OK(second);
  file.close();
  equal_encoder(weights->encoder, synthetic.expected.encoder);
  equal_decoder(weights->decoder, synthetic.expected.decoder);
  const wan::VaeScale scale{{0}, {1}};
  wan::VaeTensor rgb{{3, 5, 8, 8}, std::vector<float>(3 * 5 * 8 * 8, 0.2f)};
  auto encoded = wan::vae_encode(rgb, weights->encoder, config, scale);
  auto expected = wan::vae_encode(rgb, synthetic.expected.encoder, config, scale);
  ZT_REQUIRE_OK(encoded);
  ZT_REQUIRE_OK(expected);
  equal_values(encoded->values, expected->values);
  auto decoded = wan::vae_decode(*encoded, weights->decoder, config, scale);
  auto reference = wan::vae_decode(*expected, synthetic.expected.decoder, config, scale);
  ZT_REQUIRE_OK(decoded);
  ZT_REQUIRE_OK(reference);
  ZT_CHECK(decoded->shape == rgb.shape);
  equal_values(decoded->values, reference->values);
  weights->encoder.input.weight[0] += 1;
  weights->decoder.head.bias[0] += 1;
  ZT_CHECK_EQ(second->encoder.input.weight[0], synthetic.expected.encoder.input.weight[0]);
  ZT_CHECK_EQ(second->decoder.head.bias[0], synthetic.expected.decoder.head.bias[0]);
}

ZT_TEST(wan22_vae_checkpoint, every_missing_dtype_rank_dimension_and_inconsistent_size_is_named) {
  const wan::VaeConfig config{2, 1, 2};
  for (bool decoder : {false, true}) {
    const auto original = header_index(half(decoder, config, false).tensors);
    ZT_REQUIRE_OK(validate(decoder, original, config));
    for (std::size_t i = 0; i < original.tensors.size(); ++i) {
      const auto& name = original.tensors[i].name;
      auto index = original;
      index.by_name.erase(name);
      ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::NotFound, name);
      for (auto dtype : {DType::F16, DType::BF16, DType::I32}) {
        index = original;
        index.tensors[i].dtype = dtype;
        ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::Unsupported, name);
      }
      index = original;
      ++index.tensors[i].rank;
      index.tensors[i].dims[original.tensors[i].rank] = 1;
      ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::InvalidArgument, name);
      index = original;
      ++index.tensors[i].dims[0];
      ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::InvalidArgument, name);
      index = original;
      ++index.tensors[i].element_count;
      ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::Corrupt, name);
      index = original;
      ++index.tensors[i].nbytes;
      ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::Corrupt, name);
    }
    auto transposed = original;
    const std::string name = decoder ? "decoder.conv1.weight" : "encoder.conv1.weight";
    auto& info = transposed.tensors[transposed.by_name.at(name)];
    std::swap(info.dims[0], info.dims[1]);  // same rank/count but wrong axis layout
    ZT_CHECK_ERR_MSG(validate(decoder, transposed, config), Errc::InvalidArgument, name);
  }
}

ZT_TEST(wan22_vae_checkpoint, late_metadata_error_on_closed_file_proves_entire_scope_preflight) {
  const wan::VaeConfig config{2, 1, 2};
  for (bool decoder : {false, true}) {
    auto synthetic = half(decoder, config);
    const auto name = synthetic.tensors.back().name;  // posterior bias / final decoder head bias
    synthetic.tensors.back().shape.push_back(1);     // same count, wrong rank
    auto file = open_set(synthetic.tensors);
    file.close();
    ZT_CHECK_ERR_MSG(load(decoder, file, config), Errc::InvalidArgument, name);
  }
  Synthetic both;
  both.encoder(config);
  both.decoder(config);
  both.tensors.back().shape.push_back(1);
  auto file = open_set(both.tensors);
  file.close();
  ZT_CHECK_ERR_MSG(wan::load_vae_weights(file, config), Errc::InvalidArgument, "decoder.head.2.bias");
  // Missing the last required tensor also wins over a closed mapping.
  both.tensors.pop_back();
  auto missing = open_set(both.tensors);
  missing.close();
  ZT_CHECK_ERR_MSG(wan::load_vae_weights(missing, config), Errc::NotFound, "decoder.head.2.bias");
}

ZT_TEST(wan22_vae_checkpoint, config_caps_precede_lookup_payload_and_large_allocation) {
  const wan::VaeConfig good{2, 1, 1};
  auto file = open_set({});
  file.close();
  std::vector<wan::VaeConfig> invalid;
  for (std::size_t value : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{97},
                            std::size_t{98}, std::numeric_limits<std::size_t>::max()}) {
    auto c = good;
    c.dim = value;
    invalid.push_back(c);
  }
  for (std::size_t value : {std::size_t{0}, std::size_t{17}, std::numeric_limits<std::size_t>::max()}) {
    auto c = good;
    c.z_dim = value;
    invalid.push_back(c);
  }
  for (std::size_t value : {std::size_t{0}, std::size_t{3}, std::numeric_limits<std::size_t>::max()}) {
    auto c = good;
    c.num_res_blocks = value;
    invalid.push_back(c);
  }
  for (const auto& c : invalid) {
    for (bool decoder : {false, true}) {
      ZT_CHECK_ERR_MSG(validate(decoder, file.index(), c), Errc::InvalidArgument, "VaeConfig");
      ZT_CHECK_ERR_MSG(load(decoder, file, c), Errc::InvalidArgument, "VaeConfig");
    }
    ZT_CHECK_ERR_MSG(wan::load_vae_weights(file, c), Errc::InvalidArgument, "VaeConfig");
  }
  // Maximum supported topology: header only, never a full host model.
  for (bool decoder : {false, true}) {
    const auto index = header_index(half(decoder, wan::VaeConfig{}, false).tensors);
    ZT_REQUIRE_OK(validate(decoder, index, wan::VaeConfig{}));
  }
}

ZT_TEST(wan22_vae_checkpoint, every_forbidden_shortcut_temporal_and_final_resampler_is_refused) {
  for (const auto config : {wan::VaeConfig{2, 1, 1}, wan::VaeConfig{2, 1, 2}}) {
    for (bool decoder : {false, true}) {
      const auto synthetic = half(decoder, config, false);
      for (const auto& stem : synthetic.forbidden) {
        for (const char* suffix : {".weight", ".bias"}) {
          auto tensors = synthetic.tensors;
          const auto name = stem + suffix;
          tensors.push_back({name, DType::U8, {1}, {}});
          const auto index = header_index(tensors);
          ZT_CHECK_ERR_MSG(validate(decoder, index, config), Errc::Unsupported, name);
        }
      }
    }
  }
}

ZT_TEST(wan22_vae_checkpoint, nonfinite_last_element_of_every_binding_is_rejected) {
  const wan::VaeConfig config{2, 1, 2};
  for (bool decoder : {false, true}) {
    const auto synthetic = half(decoder, config);
    for (std::size_t i = 0; i < synthetic.tensors.size(); ++i) {
      for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        auto tensors = synthetic.tensors;
        store(tensors[i], elements(tensors[i]) - 1, bad);
        auto file = open_set(tensors, true);
        ZT_REQUIRE_OK(validate(decoder, file.index(), config));  // header is valid, payload is not
        ZT_CHECK_ERR_MSG(load(decoder, file, config), Errc::Corrupt, tensors[i].name);
        file.close();
      }
    }
  }
}

ZT_TEST(wan22_vae_checkpoint, single_half_ignores_foreign_wrong_metadata_nonfinite_and_forbidden_tensors) {
  const wan::VaeConfig config{2, 1, 2};
  for (bool decoder : {false, true}) {
    const auto requested = half(decoder, config);
    const auto foreign = half(!decoder, config);
    for (bool bad_metadata : {false, true}) {
      auto tensors = requested.tensors;
      for (auto t : foreign.tensors) {
        if (bad_metadata) t = {t.name, DType::U8, {1}, {0}};
        else store(t, elements(t) - 1, std::numeric_limits<float>::quiet_NaN());
        tensors.push_back(std::move(t));
      }
      for (const auto& stem : foreign.forbidden) tensors.push_back({stem + ".weight", DType::U8, {1}, {0}});
      std::reverse(tensors.begin(), tensors.end());
      auto file = open_set(tensors);
      ZT_REQUIRE_OK(validate(decoder, file.index(), config));
      if (decoder) {
        auto weights = wan::load_vae_decoder_weights(file, config);
        ZT_REQUIRE_OK(weights);
        equal_decoder(*weights, requested.expected.decoder);
      } else {
        auto weights = wan::load_vae_encoder_weights(file, config);
        ZT_REQUIRE_OK(weights);
        equal_encoder(*weights, requested.expected.encoder);
      }
    }
  }
}

ZT_TEST(wan22_vae_checkpoint, cancellation_at_every_metadata_and_payload_poll_and_immediate_recovery) {
  const wan::VaeConfig config{2, 1, 1};
  for (bool decoder : {false, true}) {
    const auto synthetic = half(decoder, config);
    auto file = open_set(synthetic.tensors);
    for (bool metadata : {true, false}) {
      std::size_t total = 0;
      const auto run = [&](const std::function<bool()>& cancel) {
        return metadata ? validate(decoder, file.index(), config, cancel) : load(decoder, file, config, cancel);
      };
      ZT_REQUIRE_OK(run([&] { ++total; return false; }));
      ZT_CHECK(total > synthetic.tensors.size());
      for (std::size_t stop = 1; stop <= total; ++stop) {
        std::size_t asked = 0;
        ZT_CHECK_ERR(run([&] { return ++asked == stop; }), Errc::Cancelled);
        ZT_CHECK_EQ(asked, stop);
        ZT_REQUIRE_OK(run({}));  // each individual cancellation is recoverable
      }
    }
    // Recovery also retains every scalar, not merely a successful status.
    if (decoder) {
      auto weights = wan::load_vae_decoder_weights(file, config);
      ZT_REQUIRE_OK(weights);
      equal_decoder(*weights, synthetic.expected.decoder);
    } else {
      auto weights = wan::load_vae_encoder_weights(file, config);
      ZT_REQUIRE_OK(weights);
      equal_encoder(*weights, synthetic.expected.encoder);
    }
    file.close();
    ZT_CHECK_ERR(load(decoder, file, config, [] { return true; }), Errc::Cancelled);
  }
  Synthetic both;
  both.encoder(config);
  both.decoder(config);
  auto file = open_set(both.tensors);
  std::size_t total = 0;
  ZT_REQUIRE_OK(wan::load_vae_weights(file, config, [&] { ++total; return false; }));
  for (std::size_t stop = 1; stop <= total; ++stop) {
    std::size_t asked = 0;
    ZT_CHECK_ERR(wan::load_vae_weights(file, config, [&] { return ++asked == stop; }), Errc::Cancelled);
    ZT_CHECK_EQ(asked, stop);
    ZT_REQUIRE_OK(wan::load_vae_weights(file, config));
  }
}

ZT_TEST(wan22_vae_checkpoint, cancellation_between_conversion_chunks_precedes_nonfinite_tail_and_recovers) {
  const wan::VaeConfig config{26, 1, 2};
  auto synthetic = half(false, config);
  // First weight above 1 MiB: [104,104,3,3,3], 292032 F32 elements.
  const std::string name = "encoder.downsamples.6.residual.6.weight";
  const auto it = std::find_if(synthetic.tensors.begin(), synthetic.tensors.end(),
                             [&](const Tensor& t) { return t.name == name; });
  ZT_REQUIRE(it != synthetic.tensors.end());
  const auto preceding = static_cast<std::size_t>(it - synthetic.tensors.begin());
  ZT_REQUIRE_EQ(elements(*it), 292032u);
  for (std::size_t i = 0; i < preceding; ++i) ZT_REQUIRE(synthetic.tensors[i].data.size() <= (1u << 20));
  store(*it, elements(*it) - 1, std::numeric_limits<float>::infinity());
  auto file = open_set(synthetic.tensors, true);
  std::size_t metadata_polls = 0;
  ZT_REQUIRE_OK(wan::validate_vae_encoder_checkpoint(file.index(), config, [&] { ++metadata_polls; return false; }));
  const auto second_chunk = metadata_polls + preceding * 2 + 3;
  std::size_t asked = 0;
  ZT_CHECK_ERR_MSG(wan::load_vae_encoder_weights(file, config, [&] { return ++asked == second_chunk; }),
                   Errc::Cancelled, name);
  ZT_CHECK_EQ(asked, second_chunk);
  ZT_CHECK_ERR_MSG(wan::load_vae_encoder_weights(file, config), Errc::Corrupt, name);
  file.close();
  store(*it, elements(*it) - 1, synthetic.expected.encoder.stages[2].residuals[0].conv2.weight.back());
  auto recovered = open_set(synthetic.tensors, true);
  auto weights = wan::load_vae_encoder_weights(recovered, config);
  ZT_REQUIRE_OK(weights);
  equal_encoder(*weights, synthetic.expected.encoder);
}

ZT_TEST(wan22_vae_checkpoint, closed_valid_mapping_reports_exact_first_requested_tensor) {
  const wan::VaeConfig config{2, 1, 2};
  for (bool decoder : {false, true}) {
    auto file = open_set(half(decoder, config).tensors);
    file.close();
    ZT_REQUIRE_OK(validate(decoder, file.index(), config));
    ZT_CHECK_ERR_MSG(load(decoder, file, config), Errc::Internal, decoder ? "conv2.weight" : "encoder.conv1.weight");
  }
}

ZT_TEST(wan22_vae_checkpoint, production_194_f32_tensors_header_only_matches_entire_independent_schema) {
  const char* override_path = std::getenv("ZETHUS_WAN22_VAE_HEADER_CHECKPOINT");
  const std::filesystem::path path = override_path ? override_path : "S:/Zethus/ckpts/Wan2.1_VAE.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("Wan2.1 VAE checkpoint absent; header-only production check unavailable");
  std::ifstream input(path, std::ios::binary);
  ZT_REQUIRE(input.good());
  std::vector<std::byte> prefix(8);
  input.read(reinterpret_cast<char*>(prefix.data()), 8);
  ZT_REQUIRE(input.good());
  std::uint64_t length = 0;
  for (std::size_t i = 0; i < 8; ++i) length |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(prefix[i])) << (8 * i);
  constexpr std::uint64_t max_header = 1u << 20;
  ZT_REQUIRE(length > 0 && length <= max_header);
  prefix.resize(8 + static_cast<std::size_t>(length));
  input.read(reinterpret_cast<char*>(prefix.data() + 8), static_cast<std::streamsize>(length));
  ZT_REQUIRE(input.good());
  input.close();  // no mapping or payload read; prefix is at most 1 MiB + 8 bytes
  SafetensorsLimits limits;
  limits.max_header_bytes = max_header;
  limits.max_tensors = 256;
  auto index = parse_safetensors_header(prefix, std::filesystem::file_size(path), limits);
  ZT_REQUIRE_OK(index);
  ZT_REQUIRE_EQ(index->tensors.size(), 194u);
  ZT_REQUIRE_OK(wan::validate_vae_encoder_checkpoint(*index));
  ZT_REQUIRE_OK(wan::validate_vae_decoder_checkpoint(*index));
  Synthetic schema;
  schema.payload = false;
  schema.encoder(wan::VaeConfig{});
  schema.decoder(wan::VaeConfig{});
  ZT_REQUIRE_EQ(schema.tensors.size(), 194u);
  for (const auto& t : schema.tensors) {
    const auto* info = index->find(t.name);
    ZT_REQUIRE(info != nullptr);
    ZT_CHECK_EQ(info->dtype, DType::F32);
    ZT_REQUIRE_EQ(info->rank, t.shape.size());
    for (std::size_t d = 0; d < t.shape.size(); ++d) ZT_CHECK_EQ(info->dims[d], t.shape[d]);
  }
}
