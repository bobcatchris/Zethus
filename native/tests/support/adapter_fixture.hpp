// What the adapter tests share: a miniature LTX 2.5 transformer file under a checkpoint root, and adapter files written with real factor bytes,
// so a test can open adapters against a family without a model or an adapter being on disk, and compare what it is handed with what was written.
//
// The transformer is a header of the shape the family's key rule reads (the wrapper prefix the real file has, int8 layers with their sidecars and
// bias, a norm, a parameter table) at the path the manifest gives it. Blocks 0 and 1 are the ones a model has; block 48 is one the production model
// does not (it has blocks 0 to 47), so an adapter that addresses it binds to the checkpoint and is still a layer the model cannot apply it to.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "zt_test.hpp"

namespace zt::adapter_fixture {

struct Tensor {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;  // empty: zeros of the right size
};

inline std::size_t element_bytes(const std::string& dtype) {
  if (dtype == "I64" || dtype == "U64" || dtype == "F64") return 8;
  if (dtype == "F32" || dtype == "I32") return 4;
  if (dtype == "BF16" || dtype == "F16") return 2;
  return 1;
}

// A safetensors file with the given tensors' bytes, written under the scratch directory (or wherever `path` is).
inline std::filesystem::path write_safetensors(const std::filesystem::path& path, std::vector<Tensor> tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  bool first = true;
  for (Tensor& t : tensors) {
    std::uint64_t count = 1;
    for (const std::uint64_t d : t.shape) count *= d;
    const std::uint64_t bytes = count * element_bytes(t.dtype);
    if (t.bytes.empty()) t.bytes.assign(static_cast<std::size_t>(bytes), 0);
    ZT_REQUIRE_EQ(static_cast<std::uint64_t>(t.bytes.size()), bytes);
    if (!first) header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';

  std::vector<std::uint8_t> file;
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file.push_back(static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF));
  file.insert(file.end(), header.begin(), header.end());
  for (const Tensor& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());

  std::filesystem::create_directories(path.parent_path());
  zt::write_file(path, std::span<const std::uint8_t>(file.data(), file.size()));
  return path;
}

// Values every float type here holds exactly (a multiple of 0.25 with a few bits), different for each matrix.
inline std::vector<float> matrix(std::size_t rows, std::size_t cols, int seed) {
  std::vector<float> out(rows * cols);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>((static_cast<int>(i) * 7 + seed) % 13 - 6) * 0.25F;
  return out;
}

inline std::vector<std::uint8_t> as_f32(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * 4);
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

inline std::vector<std::uint8_t> as_bf16(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &values[i], 4);
    bytes[2 * i] = static_cast<std::uint8_t>((bits >> 16) & 0xFF);
    bytes[2 * i + 1] = static_cast<std::uint8_t>((bits >> 24) & 0xFF);
  }
  return bytes;
}

inline Tensor f32(std::string name, std::vector<std::uint64_t> shape, int seed) {
  const std::vector<float> values = matrix(static_cast<std::size_t>(shape[0]), static_cast<std::size_t>(shape.size() > 1 ? shape[1] : 1), seed);
  return {std::move(name), "F32", std::move(shape), as_f32(values)};
}

inline Tensor bf16(std::string name, std::vector<std::uint64_t> shape, int seed) {
  const std::vector<float> values = matrix(static_cast<std::size_t>(shape[0]), static_cast<std::size_t>(shape.size() > 1 ? shape[1] : 1), seed);
  return {std::move(name), "BF16", std::move(shape), as_bf16(values)};
}

inline Tensor scalar_f32(std::string name, float value) {
  std::vector<std::uint8_t> bytes(4);
  std::memcpy(bytes.data(), &value, 4);
  return {std::move(name), "F32", {}, std::move(bytes)};
}

// What an LTX 2.5 transformer file holds, in miniature: attention layers of three blocks under the wrapper prefix the real file has, the int8
// layer's sidecars and bias, a norm and a parameter table. The layers are [8, 4] (to_q, to_k) and [4, 8] (to_out).
inline std::vector<Tensor> miniature_transformer() {
  std::vector<Tensor> tensors;
  for (const char* block : {"0", "1", "48"}) {
    const std::string p = std::string("model.diffusion_model.transformer_blocks.") + block + ".";
    tensors.push_back({p + "attn1.to_q.weight", "I8", {8, 4}, {}});
    tensors.push_back({p + "attn1.to_q.weight_scale", "F32", {8, 1}, {}});
    tensors.push_back({p + "attn1.to_q.comfy_quant", "U8", {4}, {}});
    tensors.push_back({p + "attn1.to_q.bias", "BF16", {8}, {}});
    tensors.push_back({p + "attn1.to_k.weight", "I8", {8, 4}, {}});
    tensors.push_back({p + "attn1.to_out.0.weight", "I8", {4, 8}, {}});
    tensors.push_back({p + "attn1.q_norm.weight", "BF16", {8}, {}});
  }
  tensors.push_back({"model.diffusion_model.scale_shift_table", "F32", {9, 8}, {}});
  return tensors;
}

// A checkpoint root that holds the miniature transformer where the family's manifest says it is, written once.
inline const std::filesystem::path& family_root() {
  static const std::filesystem::path root = [] {
    const std::filesystem::path made = zt::scratch_dir() / "adapter_fixture_root";
    write_safetensors(made / "ltx_video" / "ltx_2_5" / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors", miniature_transformer());
    return made;
  }();
  return root;
}

// The module names as an adapter file spells them (under the container prefix the files use).
inline constexpr const char* kQ = "diffusion_model.transformer_blocks.0.attn1.to_q";
inline constexpr const char* kOut = "diffusion_model.transformer_blocks.0.attn1.to_out.0";
inline constexpr const char* kBlock48Q = "diffusion_model.transformer_blocks.48.attn1.to_q";

inline std::filesystem::path adapters_dir() { return zt::scratch_dir() / "adapter_fixture_files"; }

// The adapter the tests share: to_q at rank 2 in float32 (no alpha), to_out at rank 3 in bfloat16 with an alpha of 6, and the text path's module,
// which the reference leaves out.
inline std::filesystem::path adapter_one() {
  return write_safetensors(adapters_dir() / "one.safetensors",
                           {f32(std::string(kQ) + ".lora_A.weight", {2, 4}, 1), f32(std::string(kQ) + ".lora_B.weight", {8, 2}, 2),
                            bf16(std::string(kOut) + ".lora_A.weight", {3, 8}, 3), bf16(std::string(kOut) + ".lora_B.weight", {4, 3}, 4),
                            scalar_f32(std::string(kOut) + ".alpha", 6.0F),
                            f32("diffusion_model.text_embedding_projection.aggregate_embed.lora_A.weight", {2, 4}, 5),
                            f32("diffusion_model.text_embedding_projection.aggregate_embed.lora_B.weight", {8, 2}, 6)});
}

// A second adapter on to_q alone, in the other spelling of the factors, rank 1.
inline std::filesystem::path adapter_two() {
  return write_safetensors(adapters_dir() / "two.safetensors",
                           {f32(std::string(kQ) + ".lora_down.weight", {1, 4}, 7), f32(std::string(kQ) + ".lora_up.weight", {8, 1}, 8)});
}

// An adapter whose one module is a layer the checkpoint has and the production model does not (block 48 of 48).
inline std::filesystem::path adapter_block_48() {
  return write_safetensors(adapters_dir() / "block_48.safetensors",
                           {f32(std::string(kBlock48Q) + ".lora_A.weight", {2, 4}, 1), f32(std::string(kBlock48Q) + ".lora_B.weight", {8, 2}, 2)});
}

}  // namespace zt::adapter_fixture
