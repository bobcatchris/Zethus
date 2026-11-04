// The weights of the MiniMax H3 video VAE's ViT decoder (native/core/h3_video_vae_weights), on a synthetic checkpoint with the real one's names, types and
// layout at a size a test can hold: the fused qkv layer's rows regrouped head-interleaved to (q|k|v) in every form a block reads it (float32, as the
// checkpoint stores it, encoded), the other layers left as they are, the vectors and the modulation table, the embedder with the post_quant_conv and the
// latents' denormalization folded into it (against the three maps run one after another in double), and each way the file can be wrong. No checkpoint, no backend.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "zethus/core/h3_video_vae_weights.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::vae;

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
std::vector<std::uint8_t> f16_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_f16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}
std::vector<std::uint8_t> i8_bytes(const std::vector<int>& v) {
  std::vector<std::uint8_t> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v[i]));
  return out;
}
std::vector<std::uint8_t> text_bytes(const std::string& s) { return std::vector<std::uint8_t>(s.begin(), s.end()); }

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

// A block the size of a test: 2 heads of 8, a hidden stream of 16 and a feed-forward of 32 (every layer's input a multiple of the ConvRot group of 16).
VaeDims small_dims() {
  VaeDims d;
  d.hidden = 16;
  d.heads = 2;
  d.head_dim = 8;
  d.ffn = 32;
  d.layers = 2;
  d.rope_pairs = 4;
  return d;
}

constexpr const char* kRecord16 = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 16})";

// The value of the synthetic layer `seed` at row r, column c, its scale and its bias: all different per row, so a permuted row cannot pass for another.
int q_at(int seed, std::size_t r, std::size_t c) { return static_cast<int>((r * 5 + c * 3 + static_cast<std::size_t>(seed) * 7) % 23) - 11; }
float scale_at(int seed, std::size_t r) { return 0.01F * static_cast<float>(r + 1) + 0.001F * static_cast<float>(seed); }
float bias_at(int seed, std::size_t r) { return 0.5F * static_cast<float>(r) - static_cast<float>(seed); }

void add_layer(std::vector<TensorSpec>& out, const std::string& stem, int seed, std::size_t rows, std::size_t cols) {
  std::vector<int> q(rows * cols);
  std::vector<float> scale(rows), bias(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) q[r * cols + c] = q_at(seed, r, c);
    scale[r] = scale_at(seed, r);
    bias[r] = bias_at(seed, r);
  }
  out.push_back({stem + ".weight", "I8", {rows, cols}, i8_bytes(q)});
  out.push_back({stem + ".weight_scale", "F32", {rows, 1}, f32_bytes(scale)});
  out.push_back({stem + ".comfy_quant", "U8", {std::string(kRecord16).size()}, text_bytes(kRecord16)});
  out.push_back({stem + ".bias", "F32", {rows}, f32_bytes(bias)});
}

std::vector<float> ramp(std::size_t n, float first, float step) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = first + step * static_cast<float>(i);
  return v;
}

std::vector<TensorSpec> block_tensors(const VaeDims& d, std::uint32_t index, std::size_t qkv_rows) {
  const std::string p = "decoder.transformer_blocks." + std::to_string(index) + ".";
  std::vector<TensorSpec> t;
  add_layer(t, p + "attn.to_qkv", 1, qkv_rows, d.hidden);
  add_layer(t, p + "attn.to_out", 2, d.hidden, d.heads * d.head_dim);
  add_layer(t, p + "ff.w1", 3, 2 * d.ffn, d.hidden);
  add_layer(t, p + "ff.w2", 4, d.hidden, d.ffn);
  t.push_back({p + "norm1.weight", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.4F, 0.01F))});
  t.push_back({p + "norm2.weight", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.6F, -0.01F))});
  t.push_back({p + "scale1", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, -0.02F, 0.003F))});
  t.push_back({p + "scale2", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.01F, -0.002F))});
  return t;
}

SafetensorsFile open_file(const std::string& name, const std::vector<TensorSpec>& tensors) {
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(name, tensors));
  if (!file) zt::fatal(__FILE__, __LINE__, "cannot open the synthetic checkpoint: " + zt::error_text(file));
  return std::move(file).value();
}

// The row of the checkpoint (head-interleaved: head, q/k/v, channel) that row `r` of the regrouped layer (q/k/v, head, channel) must be.
std::size_t original_row(const VaeDims& d, std::size_t r) {
  const std::size_t part = r / (static_cast<std::size_t>(d.heads) * d.head_dim);
  const std::size_t head = (r / d.head_dim) % d.heads;
  const std::size_t channel = r % d.head_dim;
  return (head * 3 + part) * d.head_dim + channel;
}

ZT_TEST(h3_video_vae_weights, the_qkv_rows_are_regrouped_in_every_form_a_block_reads_them) {
  const VaeDims d = small_dims();
  const std::size_t rows = 3U * d.heads * d.head_dim;
  SafetensorsFile file = open_file("vae_block.safetensors", block_tensors(d, 0, rows));
  VaeBlockSource source(file, 0, d);
  ZT_CHECK_EQ(source.key_prefix(), std::string("decoder.transformer_blocks.0."));

  // as the checkpoint stores it: int8 rows, scales, bias
  Result<ltx25::QuantizedLinear> q = source.linear_quantized(LinearSlot::Qkv);
  ZT_REQUIRE_OK(q);
  ZT_REQUIRE_EQ(q.value().out_features, rows);
  ZT_REQUIRE_EQ(q.value().in_features, d.hidden);
  ZT_CHECK_EQ(q.value().rotation_group, 16U);
  ZT_REQUIRE_EQ(q.value().q.size(), rows * d.hidden);
  ZT_REQUIRE_EQ(q.value().bias.size(), rows);
  // as a float32 matrix
  Result<ltx25::LinearWeights> w = source.linear(LinearSlot::Qkv);
  ZT_REQUIRE_OK(w);
  ZT_REQUIRE_EQ(w.value().weight.size(), rows * d.hidden);
  // and encoded as the block would upload it (float32 here, so the bytes are the values)
  Result<ltx25::EncodedLinear> e = source.linear_encoded(LinearSlot::Qkv, DType::F32);
  ZT_REQUIRE_OK(e);
  ZT_REQUIRE_EQ(e.value().weight_bytes, rows * d.hidden * 4U);
  std::vector<float> encoded(rows * d.hidden);
  std::memcpy(encoded.data(), e.value().weight_data().data(), rows * d.hidden * 4U);

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t from = original_row(d, r);
    ZT_CHECK_EQ(q.value().scale[r], scale_at(1, from));
    ZT_CHECK_EQ(q.value().bias[r], bias_at(1, from));
    ZT_CHECK_EQ(w.value().bias[r], bias_at(1, from));
    ZT_CHECK_EQ(e.value().bias[r], bias_at(1, from));
    for (std::size_t c = 0; c < d.hidden; ++c) {
      ZT_CHECK_EQ(static_cast<int>(q.value().q[r * d.hidden + c]), q_at(1, from, c));
      // the float32 weight is the int8 value times its row's scale, rounded once
      const float want = static_cast<float>(q_at(1, from, c)) * scale_at(1, from);
      ZT_CHECK_EQ(w.value().weight[r * d.hidden + c], want);
      ZT_CHECK_EQ(encoded[r * d.hidden + c], want);
    }
  }
}

ZT_TEST(h3_video_vae_weights, the_other_layers_the_vectors_and_the_modulation_are_the_checkpoints) {
  const VaeDims d = small_dims();
  SafetensorsFile file = open_file("vae_block_plain.safetensors", block_tensors(d, 1, 3U * d.heads * d.head_dim));
  VaeBlockSource source(file, 1, d);
  const struct {
    LinearSlot slot;
    int seed;
    std::size_t rows, cols;
  } layers[] = {{LinearSlot::Out, 2, d.hidden, d.heads * d.head_dim}, {LinearSlot::Fc1, 3, 2U * d.ffn, d.hidden}, {LinearSlot::Fc2, 4, d.hidden, d.ffn}};
  for (const auto& layer : layers) {
    Result<ltx25::QuantizedLinear> q = source.linear_quantized(layer.slot);
    ZT_REQUIRE_OK(q);
    ZT_REQUIRE_EQ(q.value().q.size(), layer.rows * layer.cols);
    for (std::size_t r = 0; r < layer.rows; ++r) {
      ZT_CHECK_EQ(q.value().scale[r], scale_at(layer.seed, r));
      ZT_CHECK_EQ(q.value().bias[r], bias_at(layer.seed, r));
      for (std::size_t c = 0; c < layer.cols; ++c) ZT_CHECK_EQ(static_cast<int>(q.value().q[r * layer.cols + c]), q_at(layer.seed, r, c));
    }
    Result<ltx25::LinearWeights> w = source.linear(layer.slot);
    ZT_REQUIRE_OK(w);
    ZT_CHECK_EQ(w.value().weight.size(), layer.rows * layer.cols);
  }
  // the block's norm weights, and ones for the q and k norms the decoder has no weight for
  Result<std::vector<float>> n1 = source.vector(VectorSlot::Norm1);
  Result<std::vector<float>> n2 = source.vector(VectorSlot::Norm2);
  ZT_REQUIRE_OK(n1);
  ZT_REQUIRE_OK(n2);
  ZT_CHECK(n1.value() == ramp(d.hidden, 0.4F, 0.01F));
  ZT_CHECK(n2.value() == ramp(d.hidden, 0.6F, -0.01F));
  for (const VectorSlot slot : {VectorSlot::QNorm, VectorSlot::KNorm}) {
    Result<std::vector<float>> ones = source.vector(slot);
    ZT_REQUIRE_OK(ones);
    ZT_CHECK(ones.value() == std::vector<float>(d.head_dim, 1.0F));
  }
  // a block of this decoder has no AdaLN layer and no gate
  ZT_CHECK_ERR_MSG(source.linear(LinearSlot::Adaln), Errc::Unsupported, "no adaln_proj");
  ZT_CHECK_ERR(source.linear_quantized(LinearSlot::Gate), Errc::Unsupported);
  ZT_CHECK_ERR(source.linear_encoded(LinearSlot::Adaln, DType::F32), Errc::Unsupported);
  // modulation: one row of [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp], zeros but the two gates
  Result<std::vector<float>> m = source.modulation();
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE_EQ(m.value().size(), 6U * d.hidden);
  for (std::size_t chunk = 0; chunk < 6; ++chunk) {
    for (std::size_t i = 0; i < d.hidden; ++i) {
      const float want = chunk == 2 ? ramp(d.hidden, -0.02F, 0.003F)[i] : chunk == 5 ? ramp(d.hidden, 0.01F, -0.002F)[i] : 0.0F;
      ZT_CHECK_EQ(m.value()[chunk * d.hidden + i], want);
    }
  }
}

ZT_TEST(h3_video_vae_weights, a_block_that_is_not_the_size_the_dims_say_is_refused_by_name) {
  const VaeDims d = small_dims();
  SafetensorsFile file = open_file("vae_block_short.safetensors", block_tensors(d, 0, 3U * d.heads * d.head_dim - 8U));
  VaeBlockSource source(file, 0, d);
  ZT_CHECK_ERR_MSG(source.linear_quantized(LinearSlot::Qkv), Errc::Corrupt, "attn.to_qkv");
  ZT_CHECK_ERR(source.linear(LinearSlot::Qkv), Errc::Corrupt);
  ZT_CHECK_ERR(source.linear_encoded(LinearSlot::Qkv, DType::F32), Errc::Corrupt);
  VaeBlockSource missing(file, 5, d);  // no such block in the file
  ZT_CHECK(!missing.linear(LinearSlot::Out).ok());
  ZT_CHECK(!missing.modulation().ok());
}

// ------------------------------------------------------------------------------------------------------------------ the edges

std::vector<TensorSpec> edge_tensors(const VaeDims& d) {
  std::vector<float> embed_w(static_cast<std::size_t>(d.hidden) * 24), post_w(24 * 24);
  for (std::size_t i = 0; i < embed_w.size(); ++i) embed_w[i] = 0.05F * static_cast<float>((i * 7) % 13) - 0.3F;
  for (std::size_t i = 0; i < post_w.size(); ++i) post_w[i] = 0.25F * static_cast<float>((i * 5) % 9) - 1.0F;  // exact in float16
  std::vector<float> mean(24), stdev(24);
  for (std::size_t i = 0; i < 24; ++i) {
    mean[i] = 0.1F * static_cast<float>(i) - 1.0F;
    stdev[i] = 0.5F + 0.125F * static_cast<float>(i % 7);
  }
  return {
      {"decoder.x_embedder.weight", "F32", {d.hidden, 24}, f32_bytes(embed_w)},
      {"decoder.x_embedder.bias", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.2F, 0.05F))},
      {"post_quant_conv.weight", "F16", {24, 24, 1, 1, 1}, f16_bytes(post_w)},
      {"post_quant_conv.bias", "F32", {24}, f32_bytes(ramp(24, -0.5F, 0.0625F))},
      {"latents_mean", "F32", {24}, f32_bytes(mean)},
      {"latents_std", "F32", {24}, f32_bytes(stdev)},
      {"decoder.register_tokens", "F32", {1, 4, d.hidden}, f32_bytes(ramp(4U * d.hidden, -0.1F, 0.002F))},
      {"decoder.norm_out.weight", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.9F, 0.01F))},
      {"decoder.norm_out.bias", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, -0.05F, 0.004F))},
      {"decoder.proj_out.weight", "F32", {d.patch_values(), d.hidden}, f32_bytes(ramp(static_cast<std::size_t>(d.patch_values()) * d.hidden, -1.0F, 0.0001F))},
      {"decoder.proj_out.bias", "F32", {d.patch_values()}, f32_bytes(ramp(d.patch_values(), 0.0F, 0.001F))},
  };
}

ZT_TEST(h3_video_vae_weights, the_embedder_folds_the_denormalization_and_the_post_quant_conv_exactly) {
  const VaeDims d = small_dims();
  const std::vector<TensorSpec> tensors = edge_tensors(d);
  SafetensorsFile file = open_file("vae_edges.safetensors", tensors);
  Result<VaeEdgeWeights> edges = read_edge_weights(file, d);
  ZT_REQUIRE_OK(edges);
  const VaeEdgeWeights& w = edges.value();
  ZT_REQUIRE_EQ(w.hidden, d.hidden);
  ZT_REQUIRE_EQ(w.embed_weight.size(), static_cast<std::size_t>(d.hidden) * 24U);
  ZT_REQUIRE_EQ(w.embed_bias.size(), static_cast<std::size_t>(d.hidden));

  // the three maps one after another in double, from the values as the file stores them
  const auto floats_of = [&](const char* name) {
    Result<std::vector<float>> v = ltx25::read_vector(file, name);
    ZT_REQUIRE_OK(v);
    return std::move(v).value();
  };
  const std::vector<float> embed_w = floats_of("decoder.x_embedder.weight"), embed_b = floats_of("decoder.x_embedder.bias"), post_w = floats_of("post_quant_conv.weight"),
                           post_b = floats_of("post_quant_conv.bias"), mean = floats_of("latents_mean"), stdev = floats_of("latents_std");
  for (int trial = 0; trial < 4; ++trial) {
    std::vector<double> z(24);
    for (std::size_t c = 0; c < 24; ++c) z[c] = std::sin(static_cast<double>(c * (static_cast<std::size_t>(trial) + 2U))) * 1.5;
    std::vector<double> denorm(24), conv(24);
    for (std::size_t c = 0; c < 24; ++c) denorm[c] = z[c] * static_cast<double>(stdev[c]) + static_cast<double>(mean[c]);
    for (std::size_t k = 0; k < 24; ++k) {
      conv[k] = static_cast<double>(post_b[k]);
      for (std::size_t c = 0; c < 24; ++c) conv[k] += static_cast<double>(post_w[k * 24 + c]) * denorm[c];
    }
    for (std::size_t o = 0; o < d.hidden; ++o) {
      double want = static_cast<double>(embed_b[o]), got = static_cast<double>(w.embed_bias[o]);
      for (std::size_t k = 0; k < 24; ++k) want += static_cast<double>(embed_w[o * 24 + k]) * conv[k];
      for (std::size_t c = 0; c < 24; ++c) got += static_cast<double>(w.embed_weight[o * 24 + c]) * z[c];
      ZT_CHECK_NEAR(got, want, 1e-5 * std::max(1.0, std::fabs(want)));
    }
  }
  // the rest is read as stored
  ZT_CHECK(w.registers == ramp(4U * d.hidden, -0.1F, 0.002F));
  ZT_CHECK(w.norm_weight == ramp(d.hidden, 0.9F, 0.01F));
  ZT_CHECK(w.norm_bias == ramp(d.hidden, -0.05F, 0.004F));
  ZT_CHECK_EQ(w.proj_weight.size(), static_cast<std::size_t>(d.patch_values()) * d.hidden);
  ZT_CHECK_EQ(w.proj_bias.size(), static_cast<std::size_t>(d.patch_values()));
  ZT_CHECK(w.latents_mean == mean);
  ZT_CHECK(w.latents_std == stdev);
}

ZT_TEST(h3_video_vae_weights, an_edge_tensor_of_the_wrong_size_is_refused_by_name) {
  const VaeDims d = small_dims();
  std::vector<TensorSpec> tensors = edge_tensors(d);
  for (TensorSpec& t : tensors) {
    if (t.name == "decoder.register_tokens") {
      t.shape = {1, 3, d.hidden};
      t.bytes = f32_bytes(ramp(3U * d.hidden, 0.0F, 0.1F));
    }
  }
  SafetensorsFile file = open_file("vae_edges_bad.safetensors", tensors);
  ZT_CHECK_ERR_MSG(read_edge_weights(file, d), Errc::Corrupt, "decoder.register_tokens");
  std::vector<TensorSpec> without = edge_tensors(d);
  without.erase(std::remove_if(without.begin(), without.end(), [](const TensorSpec& t) { return t.name == "post_quant_conv.bias"; }), without.end());
  SafetensorsFile missing = open_file("vae_edges_missing.safetensors", without);
  ZT_CHECK(!read_edge_weights(missing, d).ok());
}

}  // namespace
