// The adapters of a job, as the LTX 2.5 weight sources hand them to the blocks (Z-179).
//
// A weight source answers for the weights of one checkpoint; an adapter is not in the checkpoint. The sources here wrap the checkpoint's own
// (ltx25_weights.hpp, ltx25_joint.hpp, ltx25_model.hpp), pass every read of weights through untouched and answer the `adapters(...)` question of
// each layer from an AdapterProvider, by the layer's module name in the model: "transformer_blocks.12.attn1.to_q",
// "transformer_blocks.12.audio_to_video_attn.to_out.0", "patchify_proj", "audio_adaln_single.emb.timestep_embedder.linear_1". Those are the names the
// adapter binder (models/adapter_binding.hpp) resolves an adapter file's module names to, so a layer finds the adapters that address it by the one
// spelling the checkpoint uses. The blocks do the rest: they put each layer's factors on the device beside the layer and add the branch
// y += factor * B (A x) behind its product (ltx25_stage_ops.hpp), and a weight source that wraps nothing answers "none".
//
// The wrapping is per job and costs nothing when there is nothing to wrap: a job with no adapters runs on the unwrapped sources, and the blocks
// ask them for adapters and get an empty list.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// What holds the factors of a job's adapters. It answers by module name and cannot fail: whatever it holds was checked when it was made.
class AdapterProvider {
 public:
  virtual ~AdapterProvider() = default;
  // The factors of every adapter of the stack that addresses `module`, in stack order; nothing when none does. The views stay valid as long as the
  // provider.
  virtual std::vector<LowRankFactors> layers(std::string_view module) const = 0;
};

// The model's names for the layers an adapter can address.
//   block_layer_module:  "transformer_blocks.<block>.<stream's prefix><slot's name>"       ("transformer_blocks.3.audio_attn1.to_q")
//   cross_layer_module:  "transformer_blocks.<block>.<direction's module>.<slot's name>"   ("transformer_blocks.3.video_to_audio_attn.to_k")
//   head_layer_module:   "<stream's prefix><head layer's name>"                            ("audio_proj_out")
// The cross AdaLN heads' names are cross_head_linear_name (ltx25_joint.hpp).
std::string block_layer_module(std::uint32_t block, Stream stream, LinearSlot slot);
std::string cross_layer_module(std::uint32_t block, CrossDirection direction, CrossLinearSlot slot);
std::string head_layer_module(Stream stream, HeadLinear slot);

// Every module name the joint model of these dimensions can apply an adapter to, sorted: the layers of both streams' blocks, the cross attention's,
// the heads' and the cross heads'. An adapter that addresses a module outside this list is one the build cannot apply, and a job that carries it is
// refused rather than run with part of its adapter missing.
std::vector<std::string> adapter_module_names(const JointDims& dims);

// A block's weight source with the adapters of a job added (see the file comment).
class AdaptedBlockSource final : public BlockWeightSource {
 public:
  AdaptedBlockSource(std::unique_ptr<BlockWeightSource> inner, const AdapterProvider& provider, std::uint32_t block, Stream stream);

  Result<LinearWeights> linear(LinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(LinearSlot slot) override;
  Result<BlockQuantLinear> linear_blockquant(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;
  Result<std::vector<LowRankFactors>> adapters(LinearSlot slot) override;

 private:
  std::unique_ptr<BlockWeightSource> inner_;
  const AdapterProvider& provider_;
  std::uint32_t block_;
  Stream stream_;
};

// A block's cross attention weight source with the adapters of a job added.
class AdaptedCrossSource final : public CrossWeightSource {
 public:
  AdaptedCrossSource(std::unique_ptr<CrossWeightSource> inner, const AdapterProvider& provider, std::uint32_t block);

  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(CrossDirection direction, CrossLinearSlot slot) override;
  Result<BlockQuantLinear> linear_blockquant(CrossDirection direction, CrossLinearSlot slot) override;
  Result<std::vector<LowRankFactors>> adapters(CrossDirection direction, CrossLinearSlot slot) override;
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override;
  Result<std::vector<float>> table(Stream stream) override;

 private:
  std::unique_ptr<CrossWeightSource> inner_;
  const AdapterProvider& provider_;
  std::uint32_t block_;
};

// One stream's model weight source with the adapters of a job added: its head layers' and, through block(), its blocks'. `inner` and `provider`
// must outlive it and everything made from it.
class AdaptedModelSource final : public ModelWeightSource {
 public:
  AdaptedModelSource(ModelWeightSource& inner, const AdapterProvider& provider, Stream stream);

  Result<LinearWeights> head_linear(HeadLinear slot) override;
  Result<std::vector<LowRankFactors>> head_adapters(HeadLinear slot) override;
  Result<std::vector<float>> output_table() override;
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override;

 private:
  ModelWeightSource& inner_;
  const AdapterProvider& provider_;
  Stream stream_;
};

// The joint model's weight source with the adapters of a job added: both streams (their heads and blocks), the cross attentions and the cross
// heads. `inner` and `provider` must outlive it and everything made from it.
class AdaptedJointSource final : public JointModelWeightSource {
 public:
  AdaptedJointSource(JointModelWeightSource& inner, const AdapterProvider& provider);

  ModelWeightSource& stream(Stream which) override;
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override;
  Result<std::vector<LowRankFactors>> cross_head_adapters(Stream which, CrossHeadLinear slot) override;
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override;
  void will_need_block(std::uint32_t index) override;

 private:
  JointModelWeightSource& inner_;
  const AdapterProvider& provider_;
  AdaptedModelSource video_;
  AdaptedModelSource audio_;
};

}  // namespace zethus::ltx25
