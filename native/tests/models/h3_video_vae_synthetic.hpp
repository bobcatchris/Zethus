// A synthetic checkpoint of the MiniMax H3 video VAE's decoder at the size a test can hold, with the real one's tensor names, types and layout: what the
// weights test (h3_video_vae_weights_test.cpp) reads back and what the decoder test (h3_video_vae_decoder_test.cpp) runs against its float64 definition.
//
// A decoder block of the checkpoint is four int8 ConvRot layers with a bias (attn.to_qkv, attn.to_out, ff.w1, ff.w2, each with its weight_scale and its
// comfy_quant record) and the vectors norm1.weight, norm2.weight, scale1 and scale2; its to_qkv rows are stored head by head (head, q/k/v, channel). Every
// value of a layer is a function of (seed, row, column), different per row, so a permuted row cannot pass for another. Two styles: Patterned has values
// with large biases that tell the rows apart (for the tests that read tensors back), Gentle keeps the network a model call can run through without its
// attention saturating (for the tests that compare a decode).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "zethus/core/h3_video_vae_weights.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace zethus::h3::vae::synth {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

inline std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}
inline std::vector<std::uint8_t> f16_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_f16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}
inline std::vector<std::uint8_t> i8_bytes(const std::vector<int>& v) {
  std::vector<std::uint8_t> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v[i]));
  return out;
}
inline std::vector<std::uint8_t> text_bytes(const std::string& s) { return std::vector<std::uint8_t>(s.begin(), s.end()); }

inline std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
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
inline VaeDims small_dims() {
  VaeDims d;
  d.hidden = 16;
  d.heads = 2;
  d.head_dim = 8;
  d.ffn = 32;
  d.layers = 2;
  d.rope_pairs = 4;
  return d;
}

inline constexpr const char* kRecord16 = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 16})";

enum class Style : std::uint8_t { Patterned, Gentle };

// The value of the synthetic layer `seed` at row r, column c, its scale and its bias.
inline int q_at(int seed, std::size_t r, std::size_t c, Style style = Style::Patterned) {
  if (style == Style::Gentle) return static_cast<int>((r * 5 + c * 3 + static_cast<std::size_t>(seed) * 7) % 7) - 3;
  return static_cast<int>((r * 5 + c * 3 + static_cast<std::size_t>(seed) * 7) % 23) - 11;
}
inline float scale_at(int seed, std::size_t r, Style style = Style::Patterned) {
  if (style == Style::Gentle) return 0.02F + 0.003F * static_cast<float>((r + static_cast<std::size_t>(seed)) % 5);
  return 0.01F * static_cast<float>(r + 1) + 0.001F * static_cast<float>(seed);
}
inline float bias_at(int seed, std::size_t r, Style style = Style::Patterned) {
  if (style == Style::Gentle) return 0.05F * std::sin(static_cast<float>(r) + static_cast<float>(seed));
  return 0.5F * static_cast<float>(r) - static_cast<float>(seed);
}

inline void add_layer(std::vector<TensorSpec>& out, const std::string& stem, int seed, std::size_t rows, std::size_t cols, Style style = Style::Patterned) {
  std::vector<int> q(rows * cols);
  std::vector<float> scale(rows), bias(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) q[r * cols + c] = q_at(seed, r, c, style);
    scale[r] = scale_at(seed, r, style);
    bias[r] = bias_at(seed, r, style);
  }
  out.push_back({stem + ".weight", "I8", {rows, cols}, i8_bytes(q)});
  out.push_back({stem + ".weight_scale", "F32", {rows, 1}, f32_bytes(scale)});
  out.push_back({stem + ".comfy_quant", "U8", {std::string(kRecord16).size()}, text_bytes(kRecord16)});
  out.push_back({stem + ".bias", "F32", {rows}, f32_bytes(bias)});
}

inline std::vector<float> ramp(std::size_t n, float first, float step) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = first + step * static_cast<float>(i);
  return v;
}

// The vectors of block `index`; the Gentle style keeps the two gates small and the two norms near one.
inline std::vector<float> norm1_of(const VaeDims& d) { return ramp(d.hidden, 0.4F, 0.01F); }
inline std::vector<float> norm2_of(const VaeDims& d) { return ramp(d.hidden, 0.6F, -0.01F); }
inline std::vector<float> scale1_of(const VaeDims& d, std::uint32_t index, Style style) {
  return style == Style::Gentle ? ramp(d.hidden, 0.15F + 0.02F * static_cast<float>(index), 0.004F) : ramp(d.hidden, -0.02F, 0.003F);
}
inline std::vector<float> scale2_of(const VaeDims& d, std::uint32_t index, Style style) {
  return style == Style::Gentle ? ramp(d.hidden, 0.2F - 0.03F * static_cast<float>(index), -0.003F) : ramp(d.hidden, 0.01F, -0.002F);
}

inline std::vector<TensorSpec> block_tensors(const VaeDims& d, std::uint32_t index, std::size_t qkv_rows, Style style = Style::Patterned) {
  const std::string p = "decoder.transformer_blocks." + std::to_string(index) + ".";
  std::vector<TensorSpec> t;
  const int base = style == Style::Gentle ? 10 * static_cast<int>(index) : 0;  // Gentle: a block differs from the next
  add_layer(t, p + "attn.to_qkv", base + 1, qkv_rows, d.hidden, style);
  add_layer(t, p + "attn.to_out", base + 2, d.hidden, d.heads * d.head_dim, style);
  add_layer(t, p + "ff.w1", base + 3, 2 * d.ffn, d.hidden, style);
  add_layer(t, p + "ff.w2", base + 4, d.hidden, d.ffn, style);
  t.push_back({p + "norm1.weight", "F32", {d.hidden}, f32_bytes(norm1_of(d))});
  t.push_back({p + "norm2.weight", "F32", {d.hidden}, f32_bytes(norm2_of(d))});
  t.push_back({p + "scale1", "F32", {d.hidden}, f32_bytes(scale1_of(d, index, style))});
  t.push_back({p + "scale2", "F32", {d.hidden}, f32_bytes(scale2_of(d, index, style))});
  return t;
}

inline SafetensorsFile open_file(const std::string& name, const std::vector<TensorSpec>& tensors) {
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(name, tensors));
  if (!file) zt::fatal(__FILE__, __LINE__, "cannot open the synthetic checkpoint: " + zt::error_text(file));
  return std::move(file).value();
}

// The row of the checkpoint (head-interleaved: head, q/k/v, channel) that row `r` of the regrouped layer (q/k/v, head, channel) must be.
inline std::size_t original_row(const VaeDims& d, std::size_t r) {
  const std::size_t part = r / (static_cast<std::size_t>(d.heads) * d.head_dim);
  const std::size_t head = (r / d.head_dim) % d.heads;
  const std::size_t channel = r % d.head_dim;
  return (head * 3 + part) * d.head_dim + channel;
}

// The decoder outside its blocks.
inline std::vector<float> embed_weight_of(const VaeDims& d, Style style) {
  std::vector<float> w(static_cast<std::size_t>(d.hidden) * 24);
  for (std::size_t i = 0; i < w.size(); ++i) {
    w[i] = style == Style::Gentle ? 0.12F * static_cast<float>((i * 7) % 13) - 0.7F : 0.05F * static_cast<float>((i * 7) % 13) - 0.3F;
  }
  return w;
}
inline std::vector<float> post_weight_of(Style style) {
  std::vector<float> w(24 * 24);
  for (std::size_t i = 0; i < w.size(); ++i) {
    // exact in float16 (a multiple of a quarter, within +-2)
    w[i] = style == Style::Gentle ? (i % 25 == 0 ? 1.0F : 0.0625F * static_cast<float>((i * 5) % 9) - 0.25F) : 0.25F * static_cast<float>((i * 5) % 9) - 1.0F;
  }
  return w;
}
inline std::vector<float> latents_mean_of() {
  std::vector<float> m(24);
  for (std::size_t i = 0; i < 24; ++i) m[i] = 0.1F * static_cast<float>(i) - 1.0F;
  return m;
}
inline std::vector<float> latents_std_of() {
  std::vector<float> s(24);
  for (std::size_t i = 0; i < 24; ++i) s[i] = 0.5F + 0.125F * static_cast<float>(i % 7);
  return s;
}
inline std::vector<float> proj_weight_of(const VaeDims& d, Style style) {
  const std::size_t n = static_cast<std::size_t>(d.patch_values()) * d.hidden;
  if (style == Style::Patterned) return ramp(n, -1.0F, 0.0001F);
  std::vector<float> w(n);
  for (std::size_t i = 0; i < n; ++i) w[i] = 0.25F * std::sin(0.37F * static_cast<float>(i % 211) + 0.001F * static_cast<float>(i / 211));
  return w;
}

// The register tokens: small for the tests that read the tensors back, as large as the voxel tokens for the ones that decode (the extra tokens take part in
// every attention, and a decode that cannot tell them apart from each other tests nothing about them).
inline std::vector<float> registers_of(const VaeDims& d, Style style) {
  return style == Style::Gentle ? ramp(4U * d.hidden, -4.0F, 0.016F) : ramp(4U * d.hidden, -0.1F, 0.002F);
}

inline std::vector<TensorSpec> edge_tensors(const VaeDims& d, Style style = Style::Patterned) {
  return {
      {"decoder.x_embedder.weight", "F32", {d.hidden, 24}, f32_bytes(embed_weight_of(d, style))},
      {"decoder.x_embedder.bias", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.2F, 0.05F))},
      {"post_quant_conv.weight", "F16", {24, 24, 1, 1, 1}, f16_bytes(post_weight_of(style))},
      {"post_quant_conv.bias", "F32", {24}, f32_bytes(ramp(24, -0.5F, 0.0625F))},
      {"latents_mean", "F32", {24}, f32_bytes(latents_mean_of())},
      {"latents_std", "F32", {24}, f32_bytes(latents_std_of())},
      {"decoder.register_tokens", "F32", {1, 4, d.hidden}, f32_bytes(registers_of(d, style))},
      {"decoder.norm_out.weight", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, 0.9F, 0.01F))},
      {"decoder.norm_out.bias", "F32", {d.hidden}, f32_bytes(ramp(d.hidden, -0.05F, 0.004F))},
      {"decoder.proj_out.weight", "F32", {d.patch_values(), d.hidden}, f32_bytes(proj_weight_of(d, style))},
      {"decoder.proj_out.bias", "F32", {d.patch_values()}, f32_bytes(ramp(d.patch_values(), 0.0F, 0.001F))},
  };
}

}  // namespace zethus::h3::vae::synth
