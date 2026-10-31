#include "zethus/core/ltx25_adapters.hpp"

#include <algorithm>
#include <utility>

namespace zethus::ltx25 {

namespace {

constexpr CrossDirection kDirections[] = {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio};
constexpr Stream kStreams[] = {Stream::Video, Stream::Audio};

std::string block_stem(std::uint32_t block) { return "transformer_blocks." + std::to_string(block) + "."; }

// The factors that address `module`, as an Ok result: a provider cannot fail, so neither can the question.
Result<std::vector<LowRankFactors>> factors_of(const AdapterProvider& provider, const std::string& module) {
  return provider.layers(module);
}

}  // namespace

std::string block_layer_module(std::uint32_t block, Stream stream, LinearSlot slot) {
  return block_stem(block) + stream_prefix(stream) + linear_slot_name(slot);
}

std::string cross_layer_module(std::uint32_t block, CrossDirection direction, CrossLinearSlot slot) {
  return block_stem(block) + cross_module_name(direction) + "." + cross_linear_slot_name(slot);
}

std::string head_layer_module(Stream stream, HeadLinear slot) { return std::string(stream_prefix(stream)) + head_linear_name(slot); }

std::vector<std::string> adapter_module_names(const JointDims& dims) {
  std::vector<std::string> names;
  const std::uint32_t blocks = std::max(dims.video.layers, dims.audio.layers);
  names.reserve(static_cast<std::size_t>(blocks) * (2 * kLinearSlotCount + 2 * kCrossLinearSlotCount) + 2 * (kHeadLinearCount + kCrossHeadLinearCount));
  for (std::uint32_t block = 0; block < blocks; ++block) {
    for (const Stream stream : kStreams) {
      for (std::size_t i = 0; i < kLinearSlotCount; ++i) names.push_back(block_layer_module(block, stream, static_cast<LinearSlot>(i)));
    }
    for (const CrossDirection direction : kDirections) {
      for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
        names.push_back(cross_layer_module(block, direction, static_cast<CrossLinearSlot>(i)));
      }
    }
  }
  for (const Stream stream : kStreams) {
    for (std::size_t i = 0; i < kHeadLinearCount; ++i) names.push_back(head_layer_module(stream, static_cast<HeadLinear>(i)));
    for (std::size_t i = 0; i < kCrossHeadLinearCount; ++i) names.push_back(cross_head_linear_name(stream, static_cast<CrossHeadLinear>(i)));
  }
  std::sort(names.begin(), names.end());
  return names;
}

// ---------------------------------------------------------------------------------------------------- a block

AdaptedBlockSource::AdaptedBlockSource(std::unique_ptr<BlockWeightSource> inner, const AdapterProvider& provider, std::uint32_t block,
                                       Stream stream)
    : inner_(std::move(inner)), provider_(provider), block_(block), stream_(stream) {}

Result<LinearWeights> AdaptedBlockSource::linear(LinearSlot slot) { return inner_->linear(slot); }
Result<EncodedLinear> AdaptedBlockSource::linear_encoded(LinearSlot slot, DType storage) { return inner_->linear_encoded(slot, storage); }
Result<QuantizedLinear> AdaptedBlockSource::linear_quantized(LinearSlot slot) { return inner_->linear_quantized(slot); }
Result<BlockQuantLinear> AdaptedBlockSource::linear_blockquant(LinearSlot slot) { return inner_->linear_blockquant(slot); }
Result<std::vector<float>> AdaptedBlockSource::vector(VectorSlot slot) { return inner_->vector(slot); }

Result<std::vector<LowRankFactors>> AdaptedBlockSource::adapters(LinearSlot slot) {
  return factors_of(provider_, block_layer_module(block_, stream_, slot));
}

// ---------------------------------------------------------------------------------------------------- a block's cross attention

AdaptedCrossSource::AdaptedCrossSource(std::unique_ptr<CrossWeightSource> inner, const AdapterProvider& provider, std::uint32_t block)
    : inner_(std::move(inner)), provider_(provider), block_(block) {}

Result<LinearWeights> AdaptedCrossSource::linear(CrossDirection direction, CrossLinearSlot slot) { return inner_->linear(direction, slot); }
Result<EncodedLinear> AdaptedCrossSource::linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) {
  return inner_->linear_encoded(direction, slot, storage);
}
Result<QuantizedLinear> AdaptedCrossSource::linear_quantized(CrossDirection direction, CrossLinearSlot slot) {
  return inner_->linear_quantized(direction, slot);
}
Result<BlockQuantLinear> AdaptedCrossSource::linear_blockquant(CrossDirection direction, CrossLinearSlot slot) {
  return inner_->linear_blockquant(direction, slot);
}
Result<std::vector<float>> AdaptedCrossSource::vector(CrossDirection direction, CrossVectorSlot slot) { return inner_->vector(direction, slot); }
Result<std::vector<float>> AdaptedCrossSource::table(Stream stream) { return inner_->table(stream); }

Result<std::vector<LowRankFactors>> AdaptedCrossSource::adapters(CrossDirection direction, CrossLinearSlot slot) {
  return factors_of(provider_, cross_layer_module(block_, direction, slot));
}

// ---------------------------------------------------------------------------------------------------- one stream

AdaptedModelSource::AdaptedModelSource(ModelWeightSource& inner, const AdapterProvider& provider, Stream stream)
    : inner_(inner), provider_(provider), stream_(stream) {}

Result<LinearWeights> AdaptedModelSource::head_linear(HeadLinear slot) { return inner_.head_linear(slot); }
Result<std::vector<float>> AdaptedModelSource::output_table() { return inner_.output_table(); }

Result<std::vector<LowRankFactors>> AdaptedModelSource::head_adapters(HeadLinear slot) {
  return factors_of(provider_, head_layer_module(stream_, slot));
}

Result<std::unique_ptr<BlockWeightSource>> AdaptedModelSource::block(std::uint32_t index) {
  Result<std::unique_ptr<BlockWeightSource>> inner = inner_.block(index);
  if (!inner) return std::move(inner).take_error();
  return std::unique_ptr<BlockWeightSource>(std::make_unique<AdaptedBlockSource>(std::move(inner).value(), provider_, index, stream_));
}

// ---------------------------------------------------------------------------------------------------- the joint model

AdaptedJointSource::AdaptedJointSource(JointModelWeightSource& inner, const AdapterProvider& provider)
    : inner_(inner),
      provider_(provider),
      video_(inner.stream(Stream::Video), provider, Stream::Video),
      audio_(inner.stream(Stream::Audio), provider, Stream::Audio) {}

ModelWeightSource& AdaptedJointSource::stream(Stream which) { return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : audio_; }

Result<LinearWeights> AdaptedJointSource::cross_head_linear(Stream which, CrossHeadLinear slot) { return inner_.cross_head_linear(which, slot); }

Result<std::vector<LowRankFactors>> AdaptedJointSource::cross_head_adapters(Stream which, CrossHeadLinear slot) {
  return factors_of(provider_, cross_head_linear_name(which, slot));
}

Result<std::unique_ptr<CrossWeightSource>> AdaptedJointSource::cross_block(std::uint32_t index) {
  Result<std::unique_ptr<CrossWeightSource>> inner = inner_.cross_block(index);
  if (!inner) return std::move(inner).take_error();
  return std::unique_ptr<CrossWeightSource>(std::make_unique<AdaptedCrossSource>(std::move(inner).value(), provider_, index));
}

void AdaptedJointSource::will_need_block(std::uint32_t index) { inner_.will_need_block(index); }

}  // namespace zethus::ltx25
