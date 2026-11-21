#include "zethus/core/dit2d_weights.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
namespace {

// transformer.py's QwenImage21TransformerBlock is made with eps=1e-6 (its LayerNorms and its
// per-head RMSNorm alike); krea2_mmdit.py's RMSNorm defaults to eps=1e-5.
const BlockDims kQwen21{"qwen21", "transformer_blocks", 32, 4096, 32, 32, 128, 12288, 1e-6F};
const BlockDims kKrea{"krea", "blocks", 28, 6144, 48, 12, 128, 16384, 1e-5F};

struct Required {
  std::string_view module;
  std::uint64_t rows;
  std::uint64_t cols;
};

bool is_qwen(std::string_view family) noexcept {
  return family == "qwen21" || family == "qwen21_base" || family == "qwen21_turbo" || family == "qwen21_noctq";
}

bool is_krea(std::string_view family) noexcept {
  return family == "krea" || family == "krea_noct" || family == "krea2_turbo" || family == "krea2_raw";
}

std::vector<Required> qwen_required(const BlockDims& d) {
  return {
      {"attn.to_q.weight", d.hidden, d.hidden},
      {"attn.to_k.weight", d.hidden, d.hidden},
      {"attn.to_v.weight", d.hidden, d.hidden},
      {"attn.to_out.0.weight", d.hidden, d.hidden},
      {"img_mlp.gate_layer.weight", d.ffn, d.hidden},
      {"img_mlp.proj.weight", d.ffn, d.hidden},
      {"img_mlp.out.weight", d.hidden, d.ffn},
  };
}

std::vector<Required> krea_required(const BlockDims& d) {
  return {
      {"attn.wq.weight", d.hidden, d.hidden},
      {"attn.wk.weight", d.kv_heads * d.head_dim, d.hidden},
      {"attn.wv.weight", d.kv_heads * d.head_dim, d.hidden},
      {"attn.wo.weight", d.hidden, d.hidden},
      {"attn.gate.weight", d.hidden, d.hidden},
      {"mlp.gate.weight", d.ffn, d.hidden},
      {"mlp.up.weight", d.ffn, d.hidden},
      {"mlp.down.weight", d.hidden, d.ffn},
  };
}

bool shape_is(const TensorInfo& t, std::uint64_t rows, std::uint64_t cols) {
  return t.rank == 2 && t.dims[0] == rows && t.dims[1] == cols;
}

}  // namespace

const BlockDims* block_dims(std::string_view family) noexcept {
  if (is_qwen(family)) return &kQwen21;
  if (is_krea(family)) return &kKrea;
  return nullptr;
}

std::string block_tensor(std::string_view family, std::uint32_t block, std::string_view module) {
  const BlockDims* d = block_dims(family);
  if (d == nullptr) return {};
  return strf("%s.%u.%s", d->prefix.c_str(), block, std::string(module).c_str());
}

Result<void> validate_block_weights(const SafetensorsIndex& index, std::string_view family, std::uint32_t block) {
  const BlockDims* d = block_dims(family);
  if (d == nullptr) {
    return make_error(Errc::InvalidArgument,
                      std::string("dit2d: family '") + std::string(family) + "' has no native weight map");
  }
  return validate_block_weights(index, *d, block);
}

Result<void> validate_block_weights(const SafetensorsIndex& index, const BlockDims& d, std::uint32_t block) {
  if (block >= d.blocks) {
    return make_error(Errc::InvalidArgument,
                      strf("dit2d: block %u is outside the %u blocks of %s", block, d.blocks, d.family.c_str()));
  }

  const bool qwen = d.prefix == "transformer_blocks";
  const std::vector<Required> required = qwen ? qwen_required(d) : krea_required(d);
  for (const Required& want : required) {
    const std::string name = strf("%s.%u.%s", d.prefix.c_str(), block, std::string(want.module).c_str());
    // Two quantizer layouts are in the wild: comfy_quant writes <name> (I8) plus <name>_scale (F32),
    // and the quanto/Krea2 exports write <name>._data (I8) plus <name>._scale (BF16) and a pair of
    // scalar input/output scales. Accept either; both decode to the same int8 rows + row scales.
    const bool quanto = index.find(name + "._data") != nullptr;
    const std::string rows_name = quanto ? name + "._data" : name;
    const std::string scale_name = quanto ? name + "._scale" : name + "_scale";
    const TensorInfo* rows = index.find(rows_name);
    if (rows == nullptr) {
      return make_error(Errc::NotFound, strf("dit2d: %s is missing", rows_name.c_str()));
    }
    if (rows->dtype != DType::I8 || !shape_is(*rows, want.rows, want.cols)) {
      return make_error(Errc::InvalidArgument,
                        strf("dit2d: %s must be I8 [%llu, %llu], not %s", rows_name.c_str(),
                             static_cast<unsigned long long>(want.rows), static_cast<unsigned long long>(want.cols),
                             dtype_name(rows->dtype)));
    }
    const TensorInfo* scale = index.find(scale_name);
    if (scale == nullptr) {
      return make_error(Errc::NotFound, strf("dit2d: %s is missing", scale_name.c_str()));
    }
    const bool scale_ok = scale->element_count == want.rows &&
                          ((quanto && scale->dtype == DType::BF16) || (!quanto && scale->dtype == DType::F32));
    if (!scale_ok) {
      return make_error(Errc::InvalidArgument,
                        strf("dit2d: %s must be %s [%llu]", scale_name.c_str(), quanto ? "BF16" : "F32",
                             static_cast<unsigned long long>(want.rows)));
    }
  }
  return {};
}

}  // namespace zethus::core::dit2d
