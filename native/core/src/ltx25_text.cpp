#include "zethus/core/ltx25_text.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_parallel.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/ltx25_conditioning.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::kAux;
using detail::LinearDevice;

#define ZT_TRY_STAGE(stage, expr)                                                      \
  do {                                                                                 \
    ::zethus::Status zt_status = (expr);                                               \
    if (!zt_status.ok()) return stage_error((stage), std::move(zt_status).take_error()); \
  } while (false)

// A prompt longer than this is not one of the pipeline's (it feeds 1024 tokens); refusing it keeps the projection's [tokens, 188160]
// matrix, which is 770 MB per 1024 tokens in float32 on the host, from growing without a bound.
constexpr std::uint32_t kMaxPromptTokens = 4096;

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

LayerShape expected_shape(ConnectorLinear slot, const ConnectorDims& d) {
  switch (slot) {
    case ConnectorLinear::Q:
    case ConnectorLinear::K:
    case ConnectorLinear::V: return {d.inner(), d.dim};
    case ConnectorLinear::Out: return {d.dim, d.inner()};
    case ConnectorLinear::Gate: return {d.heads, d.dim};
    case ConnectorLinear::FfIn: return {d.ff_dim, d.dim};
    case ConnectorLinear::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

constexpr std::size_t index_of(ConnectorLinear s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(ConnectorVector s) noexcept { return static_cast<std::size_t>(s); }

Status check_activation(const char* what, DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("%s: activations of type %s are not supported (F32 or BF16)", what, dtype_name(activation)));
  }
  return {};
}

}  // namespace

// ================================================================================================= the feature projection

namespace {

// `scale` multiplies every value after the normalisation, as a second float32 product (the engine's rescale by sqrt(out / source)).
Result<NormalisedStates> normalise_with_scale(const ProjectionDims& dims, std::uint32_t tokens, std::span<const float> hidden,
                                              std::span<const std::uint8_t> mask, float scale) {
  if (dims.source_dim == 0 || dims.layers == 0) {
    return make_error(Errc::InvalidArgument, "text projection: the hidden state's width and the layer count must not be zero");
  }
  if (!(dims.eps >= 0.0F) || !std::isfinite(dims.eps)) {
    return make_error(Errc::InvalidArgument, "text projection: the epsilon must be finite and not negative");
  }
  if (tokens == 0) return make_error(Errc::InvalidArgument, "text projection: a prompt needs at least one token");
  const std::uint64_t flat = dims.flat();
  if (hidden.size() != static_cast<std::uint64_t>(tokens) * flat) {
    return make_error(Errc::InvalidArgument, strf("text projection: %zu hidden-state values for %u tokens, expected %llu (tokens x %u x %u)",
                                                  hidden.size(), tokens, static_cast<unsigned long long>(tokens * flat), dims.source_dim,
                                                  dims.layers));
  }
  if (mask.size() != tokens) {
    return make_error(Errc::InvalidArgument, strf("text projection: the mask has %zu entries for %u tokens", mask.size(), tokens));
  }

  NormalisedStates out;
  out.rows.assign(static_cast<std::size_t>(tokens) * flat, 0.0F);
  out.inv_rms.assign(static_cast<std::size_t>(tokens) * dims.layers, 0.0F);
  const double eps = static_cast<double>(dims.eps);
  // Every token is independent of the others and is computed by the same code in the same order, so tokens are dealt out across the cores:
  // the result does not depend on how many there are (the pass is memory-bound, a prompt of 1024 tokens is 770 MB of states).
  const auto normalise_tokens = [&](std::size_t first, std::size_t last) {
    std::vector<double> sums(dims.layers);
    for (std::size_t t = first; t < last; ++t) {
      const float* x = hidden.data() + t * flat;
      std::fill(sums.begin(), sums.end(), 0.0);
      for (std::uint32_t d = 0; d < dims.source_dim; ++d) {
        const float* row = x + static_cast<std::size_t>(d) * dims.layers;
        for (std::uint32_t l = 0; l < dims.layers; ++l) sums[l] += static_cast<double>(row[l]) * static_cast<double>(row[l]);
      }
      float* inv = out.inv_rms.data() + t * dims.layers;
      for (std::uint32_t l = 0; l < dims.layers; ++l) {
        inv[l] = static_cast<float>(1.0 / std::sqrt(sums[l] / static_cast<double>(dims.source_dim) + eps));
      }
      if (mask[t] == 0) continue;  // a padded token's row stays zero
      float* y = out.rows.data() + t * flat;
      for (std::uint32_t d = 0; d < dims.source_dim; ++d) {
        const std::size_t base = static_cast<std::size_t>(d) * dims.layers;
        for (std::uint32_t l = 0; l < dims.layers; ++l) y[base + l] = (x[base + l] * inv[l]) * scale;
      }
    }
  };
  detail::parallel_ranges(tokens, detail::worker_count(static_cast<std::uint64_t>(tokens) * flat), normalise_tokens);
  return out;
}

}  // namespace

Result<NormalisedStates> normalise_hidden_states(const ProjectionDims& dims, std::uint32_t tokens, std::span<const float> hidden,
                                                 std::span<const std::uint8_t> mask) {
  return normalise_with_scale(dims, tokens, hidden, mask, 1.0F);
}

namespace {

std::string projection_stem(Stream stream) { return std::string("text_embedding_projection.") + stream_name(stream) + "_aggregate_embed"; }

}  // namespace

Result<LinearWeights> read_projection_layer(const SafetensorsFile& file, Stream stream) { return read_linear(file, projection_stem(stream)); }

struct Ltx25TextProjection::Impl : detail::StageOps {
  ProjectionDims dims;
  std::optional<LinearDevice> layer;
  std::uint32_t scratch_tokens{0};
  std::optional<host::Buffer> x, y;  // [T, flat] and [T, out], the activation type

  Impl(host::Context& context, const ProjectionDims& d, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), 1, 1, d.eps, "LTX 2.5 text projection"), dims(d) {}

  Status ensure_scratch(std::uint32_t tokens) {
    if (x && scratch_tokens == tokens) return {};
    rotation.valid = false;
    x.reset();
    y.reset();
    Result<host::Buffer> input = ctx->allocate(std::max<std::uint64_t>(std::uint64_t{tokens} * dims.flat() * act_bytes(), 16));
    if (!input) return std::move(input).take_error();
    Result<host::Buffer> output = ctx->allocate(std::max<std::uint64_t>(std::uint64_t{tokens} * dims.out_dim * act_bytes(), 16));
    if (!output) return std::move(output).take_error();
    x.emplace(std::move(input).value());
    y.emplace(std::move(output).value());
    scratch_tokens = tokens;
    return {};
  }

  Result<ProjectionResult> run(std::uint32_t tokens, std::span<const float> hidden, std::span<const std::uint8_t> mask) {
    const auto started = std::chrono::steady_clock::now();
    if (tokens > kMaxPromptTokens) {
      return make_error(Errc::LimitExceeded, strf("LTX 2.5 text projection: %u tokens, the head takes at most %u", tokens, kMaxPromptTokens));
    }
    // sqrt(out / source) as the engine forms it: a Python double that the tensor library rounds to float32
    const float scale = static_cast<float>(std::sqrt(static_cast<double>(dims.out_dim) / static_cast<double>(dims.source_dim)));
    ProjectionResult result;
    {
      const auto normalising = std::chrono::steady_clock::now();
      Result<NormalisedStates> normalised = normalise_with_scale(dims, tokens, hidden, mask, scale);
      if (!normalised) return std::move(normalised).take_error();
      result.normalise_seconds = seconds_since(normalising);
      ZT_TRY_STAGE("scratch buffers", ensure_scratch(tokens));
      ZT_TRY_STAGE("upload the normalised states", upload_into(*x, act, normalised.value().rows));
    }  // the host copy of the matrix is gone before the product
    ZT_TRY_STAGE("projection", linear(*layer, *x, tokens, *y, act));
    ZT_TRY_STAGE("synchronize", ctx->synchronize());
    std::vector<std::byte> bytes(static_cast<std::size_t>(std::uint64_t{tokens} * dims.out_dim * act_bytes()));
    ZT_TRY_STAGE("download", ctx->download(*y, 0, bytes));
    result.features = detail::decode(act, bytes);
    result.seconds = seconds_since(started);
    return result;
  }
};

Ltx25TextProjection::Ltx25TextProjection(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25TextProjection::Ltx25TextProjection(Ltx25TextProjection&&) noexcept = default;
Ltx25TextProjection& Ltx25TextProjection::operator=(Ltx25TextProjection&&) noexcept = default;
Ltx25TextProjection::~Ltx25TextProjection() = default;

const ProjectionDims& Ltx25TextProjection::dims() const noexcept { return impl_->dims; }
DType Ltx25TextProjection::activation() const noexcept { return impl_->act; }

Result<ProjectionResult> Ltx25TextProjection::run(std::uint32_t tokens, std::span<const float> hidden, std::span<const std::uint8_t> mask) {
  return impl_->run(tokens, hidden, mask);
}

namespace {

// What a projection needs of its dimensions, its activation type and the layer's shape-independent properties, whichever way the layer was read.
Status check_projection(const ProjectionDims& dims, DType activation, std::uint32_t rotation_group, bool has_bias) {
  if (Status s = check_activation("LTX 2.5 text projection", activation); !s.ok()) return s;
  if (dims.source_dim == 0 || dims.layers == 0 || dims.out_dim == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 text projection: every dimension must be non-zero");
  }
  if (!(dims.eps >= 0.0F) || !std::isfinite(dims.eps)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 text projection: the epsilon must be finite and not negative");
  }
  if (rotation_group != 0) {
    return make_error(Errc::Unsupported, "LTX 2.5 text projection: the projection layer is a plain floating-point layer, a ConvRot layer is not read here");
  }
  if (!has_bias) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 text projection: the projection layer has a bias in the model, this one has none");
  }
  return {};
}

}  // namespace

Result<Ltx25TextProjection> Ltx25TextProjection::create(host::Context& context, const ProjectionDims& dims, DType activation,
                                                        const LinearWeights& layer, BlockOptions options) {
  if (Status s = check_projection(dims, activation, layer.rotation_group, !layer.bias.empty()); !s.ok()) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  Result<LinearDevice> device = impl->upload_layer("projection layer", layer, dims.out_dim, dims.flat());
  if (!device) return std::move(device).take_error();
  impl->layer.emplace(std::move(device).value());
  return Ltx25TextProjection(std::move(impl));
}

Result<Ltx25TextProjection> Ltx25TextProjection::create(host::Context& context, const ProjectionDims& dims, DType activation,
                                                        const SafetensorsFile& file, Stream stream, BlockOptions options) {
  // The activation type and the dimensions are judged before a layer of 1.5 GB is touched
  if (Status s = check_projection(dims, activation, 0, true); !s.ok()) return std::move(s).take_error();
  Result<EncodedLinear> layer = read_linear_encoded(file, projection_stem(stream), activation);
  if (!layer) return std::move(layer).take_error();
  if (Status s = check_projection(dims, activation, layer.value().rotation_group, !layer.value().bias.empty()); !s.ok()) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  Result<LinearDevice> device = impl->upload_encoded_layer("projection layer", layer.value(), dims.out_dim, dims.flat());
  if (!device) return std::move(device).take_error();
  impl->layer.emplace(std::move(device).value());
  return Ltx25TextProjection(std::move(impl));
}

// ======================================================================================================== the connector's inputs

Result<std::uint32_t> left_padding_length(std::span<const std::uint8_t> mask) {
  std::size_t padded = 0;
  while (padded < mask.size() && mask[padded] == 0) ++padded;
  for (std::size_t i = padded; i < mask.size(); ++i) {
    if (mask[i] == 0) {
      return make_error(Errc::InvalidArgument,
                        strf("connector mask: token %zu is padded after the real token at %zu; the register replacement is defined for a "
                             "left-padded prompt (padding first, then the real tokens)", i, padded));
    }
  }
  return static_cast<std::uint32_t>(padded);
}

Result<std::vector<float>> replace_padding_with_registers(std::uint32_t tokens, std::uint32_t dim, std::span<const float> features,
                                                          std::span<const std::uint8_t> mask, std::span<const float> registers) {
  if (tokens == 0 || dim == 0) return make_error(Errc::InvalidArgument, "connector registers: the token count and the width must not be zero");
  if (features.size() != static_cast<std::uint64_t>(tokens) * dim) {
    return make_error(Errc::InvalidArgument, strf("connector registers: %zu feature values for %u tokens of %u, expected %llu", features.size(),
                                                  tokens, dim, static_cast<unsigned long long>(std::uint64_t{tokens} * dim)));
  }
  if (mask.size() != tokens) {
    return make_error(Errc::InvalidArgument, strf("connector registers: the mask has %zu entries for %u tokens", mask.size(), tokens));
  }
  if (registers.empty() || registers.size() % dim != 0) {
    return make_error(Errc::InvalidArgument, strf("connector registers: %zu register values are not a whole number of rows of %u", registers.size(), dim));
  }
  const std::uint64_t count = registers.size() / dim;
  if (tokens % count != 0) {
    return make_error(Errc::InvalidArgument, strf("connector registers: the prompt length %u is not a multiple of the %llu registers", tokens,
                                                  static_cast<unsigned long long>(count)));
  }
  Result<std::uint32_t> padding = left_padding_length(mask);
  if (!padding) return std::move(padding).take_error();
  const std::uint32_t real = tokens - padding.value();

  std::vector<float> out(static_cast<std::size_t>(tokens) * dim);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    const float* from = i < real ? features.data() + static_cast<std::size_t>(padding.value() + i) * dim
                                 : registers.data() + static_cast<std::size_t>(i % count) * dim;
    std::copy(from, from + dim, out.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * dim));
  }
  return out;
}

// ==================================================================================================================== the connector

const char* connector_linear_name(ConnectorLinear slot) noexcept {
  switch (slot) {
    case ConnectorLinear::Q: return "attn1.to_q";
    case ConnectorLinear::K: return "attn1.to_k";
    case ConnectorLinear::V: return "attn1.to_v";
    case ConnectorLinear::Out: return "attn1.to_out.0";
    case ConnectorLinear::Gate: return "attn1.to_gate_logits";
    case ConnectorLinear::FfIn: return "ff.net.0.proj";
    case ConnectorLinear::FfOut: return "ff.net.2";
  }
  return "?";
}

const char* connector_vector_name(ConnectorVector slot) noexcept {
  switch (slot) {
    case ConnectorVector::QNorm: return "attn1.q_norm.weight";
    case ConnectorVector::KNorm: return "attn1.k_norm.weight";
  }
  return "?";
}

CheckpointConnectorSource::CheckpointConnectorSource(const SafetensorsFile& file, Stream stream)
    : file_(file), prefix_(std::string("model.diffusion_model.") + stream_name(stream) + "_embeddings_connector.") {}

Result<LinearWeights> CheckpointConnectorSource::linear(std::uint32_t block, ConnectorLinear slot) {
  return read_linear(file_, prefix_ + "transformer_1d_blocks." + std::to_string(block) + "." + connector_linear_name(slot));
}

Result<EncodedLinear> CheckpointConnectorSource::linear_encoded(std::uint32_t block, ConnectorLinear slot, DType storage) {
  return read_linear_encoded(file_, prefix_ + "transformer_1d_blocks." + std::to_string(block) + "." + connector_linear_name(slot), storage);
}

Result<QuantizedLinear> CheckpointConnectorSource::linear_quantized(std::uint32_t block, ConnectorLinear slot) {
  return read_linear_quantized(file_, prefix_ + "transformer_1d_blocks." + std::to_string(block) + "." + connector_linear_name(slot));
}

void CheckpointConnectorSource::will_need() {
  try {
    if (!prefaulter_made_) {
      prefaulter_made_ = true;
      prefaulter_ = make_prefaulter("ZETHUS_LTX_PREFAULT");
    }
    if (prefaulter_) prefault_tensors(*prefaulter_, file_, prefix_);
  } catch (...) {
    // a hint: the reader faults the pages in itself
  }
}

Result<EncodedLinear> ConnectorWeightSource::linear_encoded(std::uint32_t block, ConnectorLinear slot, DType storage) {
  Result<LinearWeights> layer = linear(block, slot);
  if (!layer) return std::move(layer).take_error();
  return encode_linear_weights(layer.value(), storage);
}

Result<QuantizedLinear> ConnectorWeightSource::linear_quantized(std::uint32_t, ConnectorLinear) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<std::vector<float>> CheckpointConnectorSource::vector(std::uint32_t block, ConnectorVector slot) {
  return read_vector(file_, prefix_ + "transformer_1d_blocks." + std::to_string(block) + "." + connector_vector_name(slot));
}

Result<std::vector<float>> CheckpointConnectorSource::registers() { return read_vector(file_, prefix_ + "learnable_registers"); }

namespace {

// One block's weights on the device, for the length of one block's run.
struct ConnectorBlockDevice {
  std::vector<LinearDevice> linears;  // by ConnectorLinear
  std::vector<host::Buffer> norms;    // by ConnectorVector, float32 [inner]
};

}  // namespace

struct Ltx25Connector::Impl : detail::StageOps {
  ConnectorDims dims;
  ConnectorWeightSource* weights{nullptr};
  std::vector<float> registers;  // [registers, dim]

  struct Scratch {
    std::uint32_t tokens{0};
    std::optional<host::Buffer> x, n, attn, h, f, cos, sin;
    AttentionScratch att;
  } scratch;
  std::optional<host::Buffer> zero_table;  // float32 [2, dim], zeros: rms_norm(x) * (1 + 0) + 0 is rms_norm(x)
  std::optional<host::Buffer> one_gate;    // float32 [dim], ones: x + a * 1 is x + a
  // The block every run streams through (BlockOptions::Residency::Resident): made from the first block of the first run, then given the weights of
  // each later block. Empty until then, and again when the connector runs the reference path.
  std::optional<ConnectorBlockDevice> resident;
  WeightDecodeCounts decoded;  // where the resident block's reloads were decoded

  Impl(host::Context& context, const ConnectorDims& d, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), d.heads, d.head_dim, d.norm_eps, "LTX 2.5 connector"), dims(d) {}

  // Whether blocks stay resident: the option, else the diagnostic environment variable (the joint model's: ZETHUS_LTX_STREAM), else yes (read at
  // every run, so a test can change it between two).
  bool resident_blocks() const {
    using Choice = BlockOptions::Residency;
    Choice choice = options.residency;
    if (choice == Choice::Auto) {
      if (const char* text = std::getenv("ZETHUS_LTX_STREAM"); text != nullptr) {
        const std::string_view named(text);
        if (named == "recreate") choice = Choice::Recreate;
        if (named == "resident") choice = Choice::Resident;
      }
    }
    return choice != Choice::Recreate;
  }

  Status ensure_scratch(std::uint32_t tokens) {
    if (scratch.x && scratch.tokens == tokens && zero_table && one_gate) return {};
    rotation.valid = false;
    Scratch fresh;
    fresh.tokens = tokens;
    const std::uint64_t a = act_bytes();
    const std::uint64_t T = tokens, D = dims.dim, H = dims.heads, d = dims.head_dim, FF = dims.ff_dim;
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {
        {&fresh.x, T * D * a},   {&fresh.n, T * D * a},  {&fresh.attn, T * D * a},          {&fresh.h, T * FF * a},
        {&fresh.f, T * D * a},   {&fresh.cos, H * T * (d / 2) * detail::kAuxBytes}, {&fresh.sin, H * T * (d / 2) * detail::kAuxBytes},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    if (Status s = ensure_attention(fresh.att, T, T); !s.ok()) return s;
    if (Status s = ensure_rot(std::max({T * D, T * dims.inner(), T * FF})); !s.ok()) return s;
    if (!zero_table) {
      Result<host::Buffer> zeros = upload_new(kAux, std::vector<float>(2 * static_cast<std::size_t>(D), 0.0F));
      if (!zeros) return std::move(zeros).take_error();
      zero_table.emplace(std::move(zeros).value());
    }
    if (!one_gate) {
      Result<host::Buffer> ones_row = upload_new(kAux, std::vector<float>(static_cast<std::size_t>(D), 1.0F));
      if (!ones_row) return std::move(ones_row).take_error();
      one_gate.emplace(std::move(ones_row).value());
    }
    scratch = std::move(fresh);
    return {};
  }

  // One block's layers and norm weights, read from the source one at a time, checked against the dimensions and uploaded. Each layer is read
  // stored in the activation type (the int8 ones decoded straight into it on every core) and goes up as it is: no float32 copy of the layer.
  Result<ConnectorBlockDevice> load_block(std::uint32_t index) {
    ConnectorBlockDevice block;
    block.linears.reserve(kConnectorLinearCount);
    for (std::size_t i = 0; i < kConnectorLinearCount; ++i) {
      const auto slot = static_cast<ConnectorLinear>(i);
      const std::string what = strf("block %u layer '%s'", index, connector_linear_name(slot));
      Result<EncodedLinear> layer = weights->linear_encoded(index, slot, act);
      if (!layer) {
        Error e = std::move(layer).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      const LayerShape want = expected_shape(slot, dims);
      Result<LinearDevice> device = upload_encoded_layer(what, layer.value(), want.out, want.in);
      if (!device) return std::move(device).take_error();
      block.linears.push_back(std::move(device).value());
    }  // the layer's host copy is gone here, before the next one is read
    for (const ConnectorVector slot : {ConnectorVector::QNorm, ConnectorVector::KNorm}) {
      const std::string what = strf("block %u vector '%s'", index, connector_vector_name(slot));
      Result<std::vector<float>> values = weights->vector(index, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != dims.inner()) {
        return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                      static_cast<unsigned long long>(values.value().size()), dims.inner()));
      }
      Result<host::Buffer> buffer = upload_new(kAux, values.value());
      if (!buffer) return std::move(buffer).take_error();
      block.norms.push_back(std::move(buffer).value());
    }
    for (const LinearDevice& layer : block.linears) {
      if (Status s = ensure_hadamard(layer.group); !s.ok()) return std::move(s).take_error();
    }
    return block;
  }

  // Writes block `index`'s weights over the resident block's: the int8 layers go up as the checkpoint stores them and are decoded on the device
  // (StageOps::reload_layer decides, and falls back to the host for a layer that is not int8), the norm weights are written over. The block keeps
  // its buffers, its shapes and the constant matrices the rotations use. A failure part way leaves weights that no run reads: the next
  // reload writes them all again.
  Status reload_block(ConnectorBlockDevice& block, std::uint32_t index) {
    rotation.valid = false;
    for (std::size_t i = 0; i < kConnectorLinearCount; ++i) {
      const auto slot = static_cast<ConnectorLinear>(i);
      const std::string what = strf("block %u layer '%s'", index, connector_linear_name(slot));
      const LayerShape want = expected_shape(slot, dims);
      const Status done = reload_layer(
          block.linears[i], what, want.out, want.in, [&] { return weights->linear_quantized(index, slot); },
          [&] { return weights->linear_encoded(index, slot, act); }, decoded);
      if (!done.ok()) return done;
    }
    for (const ConnectorVector slot : {ConnectorVector::QNorm, ConnectorVector::KNorm}) {
      const std::string what = strf("block %u vector '%s'", index, connector_vector_name(slot));
      Result<std::vector<float>> values = weights->vector(index, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != dims.inner()) {
        return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                      static_cast<unsigned long long>(values.value().size()), dims.inner()));
      }
      if (Status s = upload_into(block.norms[index_of(slot)], kAux, values.value()); !s.ok()) return s;
    }
    return {};
  }

  Status run_block(const ConnectorBlockDevice& block, std::uint32_t index, bool capture, std::vector<BlockStage>& stages) {
    Scratch& s = scratch;
    const std::uint64_t T = s.tokens, D = dims.dim, FF = dims.ff_dim;
    const auto stage_name = [&](const char* what) { return strf("b%u.%s", index, what); };

    ZT_TRY_STAGE("attention norm", modulate(*s.x, *s.n, 0, T, D, true, *zero_table, 0, 1));
    AttentionPlan plan;
    plan.q = &block.linears[index_of(ConnectorLinear::Q)];
    plan.k = &block.linears[index_of(ConnectorLinear::K)];
    plan.v = &block.linears[index_of(ConnectorLinear::V)];
    plan.out = &block.linears[index_of(ConnectorLinear::Out)];
    plan.gate = &block.linears[index_of(ConnectorLinear::Gate)];
    plan.q_norm = &block.norms[index_of(ConnectorVector::QNorm)];
    plan.k_norm = &block.norms[index_of(ConnectorVector::KNorm)];
    plan.q_cos = plan.k_cos = &*s.cos;
    plan.q_sin = plan.k_sin = &*s.sin;
    plan.tag = "";
    plan.q_input = plan.kv_input = &*s.n;
    plan.q_tokens = plan.key_tokens = T;
    plan.result = &*s.attn;
    ZT_TRY_STAGE("self-attention", attention(plan, s.att, nullptr));
    if (capture) ZT_TRY_STAGE("capture attention", take(stages, stage_name("attn"), *s.attn, T * D, act));
    ZT_TRY_STAGE("attention residual", gated_residual(*s.x, *s.attn, 0, T, D, *one_gate, 0));
    if (capture) ZT_TRY_STAGE("capture mid", take(stages, stage_name("mid"), *s.x, T * D, act));

    ZT_TRY_STAGE("feed-forward norm", modulate(*s.x, *s.n, 0, T, D, true, *zero_table, 0, 1));
    ZT_TRY_STAGE("feed-forward input layer", linear(block.linears[index_of(ConnectorLinear::FfIn)], *s.n, T, *s.h, act));
    ZT_TRY_STAGE("feed-forward activation", gelu(*s.h, T, FF));
    ZT_TRY_STAGE("feed-forward output layer", linear(block.linears[index_of(ConnectorLinear::FfOut)], *s.h, T, *s.f, act));
    if (capture) ZT_TRY_STAGE("capture feed-forward", take(stages, stage_name("ff"), *s.f, T * D, act));
    ZT_TRY_STAGE("feed-forward residual", gated_residual(*s.x, *s.f, 0, T, D, *one_gate, 0));
    if (capture) ZT_TRY_STAGE("capture out", take(stages, stage_name("out"), *s.x, T * D, act));
    return {};
  }

  Result<ConnectorResult> run(const ConnectorInputs& in, bool capture) {
    const auto started = std::chrono::steady_clock::now();
    const std::uint64_t T = in.tokens, D = dims.dim;
    if (in.tokens == 0 || in.tokens > kMaxPromptTokens) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 connector: %u tokens, the connector takes 1 to %u", in.tokens, kMaxPromptTokens));
    }
    if (in.forced_inputs != nullptr) {
      if (in.forced_inputs->size() != dims.layers) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 connector: %zu forced block inputs for %u blocks", in.forced_inputs->size(), dims.layers));
      }
      for (std::size_t i = 0; i < in.forced_inputs->size(); ++i) {
        if ((*in.forced_inputs)[i].size() != T * D) {
          return make_error(Errc::InvalidArgument, strf("LTX 2.5 connector: forced input %zu has %zu values, expected %llu", i,
                                                        (*in.forced_inputs)[i].size(), static_cast<unsigned long long>(T * D)));
        }
      }
    }
    Result<std::uint32_t> padding = left_padding_length(in.mask);  // also checks the mask is as long as the prompt, below
    if (!padding) return std::move(padding).take_error();
    Result<std::vector<float>> sequence = replace_padding_with_registers(in.tokens, dims.dim, in.features, in.mask, registers);
    if (!sequence) return std::move(sequence).take_error();

    // the RoPE tables of the position index: one axis, the token's position is its row number
    RopeSpec spec;
    spec.dim = dims.inner();
    spec.heads = dims.heads;
    spec.theta = dims.rope_theta;
    spec.max_pos = {dims.rope_max_pos, 0, 0};
    spec.middle_grid = false;
    spec.axes = 1;
    std::vector<float> positions(static_cast<std::size_t>(in.tokens) * 2);
    for (std::uint32_t t = 0; t < in.tokens; ++t) positions[2 * static_cast<std::size_t>(t)] = positions[2 * static_cast<std::size_t>(t) + 1] = static_cast<float>(t);
    Result<RopeTables> tables = split_rope_tables(spec, positions, in.tokens);
    if (!tables) return std::move(tables).take_error();

    ConnectorResult result;
    result.real_tokens = in.tokens - padding.value();
    ZT_TRY_STAGE("scratch buffers", ensure_scratch(in.tokens));
    Scratch& s = scratch;
    ZT_TRY_STAGE("upload the sequence", upload_into(*s.x, act, sequence.value()));
    ZT_TRY_STAGE("upload cos table", upload_into(*s.cos, kAux, tables.value().cos));
    ZT_TRY_STAGE("upload sin table", upload_into(*s.sin, kAux, tables.value().sin));
    rotation.valid = false;
    if (capture) ZT_TRY_STAGE("capture registered", take(result.stages, "registered", *s.x, T * D, act));

    // Resident (the default): one block, made from the first use and every later block's weights written into its buffers. Recreate: a block made
    // for each use and freed after its run.
    const bool keep_resident = resident_blocks();
    if (!keep_resident) resident.reset();  // a connector switched to the reference path gives its block back
    for (std::uint32_t i = 0; i < dims.layers; ++i) {
      const auto loading = std::chrono::steady_clock::now();
      std::optional<ConnectorBlockDevice> made;  // the Recreate path's block: freed when the iteration ends
      ConnectorBlockDevice* block = nullptr;
      if (keep_resident && resident) {
        if (Status st = reload_block(*resident, i); !st.ok()) return stage_error("block weights", std::move(st).take_error());
        block = &*resident;
      } else {
        Result<ConnectorBlockDevice> created = load_block(i);
        if (!created) return stage_error("block weights", std::move(created).take_error());
        std::optional<ConnectorBlockDevice>& home = keep_resident ? resident : made;
        home.emplace(std::move(created).value());
        block = &*home;
      }
      result.block_load_seconds += seconds_since(loading);
      const auto running = std::chrono::steady_clock::now();
      if (in.forced_inputs != nullptr) {
        ZT_TRY_STAGE("upload a forced input", upload_into(*s.x, act, (*in.forced_inputs)[i]));
        rotation.valid = false;
      }
      if (Status st = run_block(*block, i, capture, result.stages); !st.ok()) return std::move(st).take_error();
      ZT_TRY_STAGE("synchronize", ctx->synchronize());
      result.block_run_seconds += seconds_since(running);
    }  // the Recreate path's block is freed here, before the next block is read

    ZT_TRY_STAGE("output norm", modulate(*s.x, *s.n, 0, T, D, true, *zero_table, 0, 1));
    ZT_TRY_STAGE("synchronize", ctx->synchronize());
    std::vector<std::byte> bytes(static_cast<std::size_t>(T * D * act_bytes()));
    ZT_TRY_STAGE("download", ctx->download(*s.n, 0, bytes));
    result.out = detail::decode(act, bytes);
    if (capture) {
      result.stages.push_back({"final", result.out});
      result.stages.push_back({"cos", std::move(tables.value().cos)});
      result.stages.push_back({"sin", std::move(tables.value().sin)});
    }
    result.seconds = seconds_since(started);
    return result;
  }
};

Ltx25Connector::Ltx25Connector(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25Connector::Ltx25Connector(Ltx25Connector&&) noexcept = default;
Ltx25Connector& Ltx25Connector::operator=(Ltx25Connector&&) noexcept = default;
Ltx25Connector::~Ltx25Connector() = default;

const ConnectorDims& Ltx25Connector::dims() const noexcept { return impl_->dims; }
DType Ltx25Connector::activation() const noexcept { return impl_->act; }
WeightDecodeCounts Ltx25Connector::weight_decode_counts() const noexcept { return impl_->resident ? impl_->decoded : WeightDecodeCounts{}; }

Result<ConnectorResult> Ltx25Connector::run(const ConnectorInputs& inputs, bool capture_stages) { return impl_->run(inputs, capture_stages); }

Result<Ltx25Connector> Ltx25Connector::create(host::Context& context, const ConnectorDims& dims, DType activation, ConnectorWeightSource& weights,
                                              BlockOptions options) {
  if (Status s = check_activation("LTX 2.5 connector", activation); !s.ok()) return std::move(s).take_error();
  if (dims.dim == 0 || dims.heads == 0 || dims.head_dim == 0 || dims.ff_dim == 0 || dims.layers == 0 || dims.registers == 0 ||
      dims.rope_max_pos == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 connector: every dimension must be non-zero");
  }
  if (dims.head_dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 connector: head_dim %u must be even (split RoPE rotates halves)", dims.head_dim));
  }
  if (!(dims.norm_eps >= 0.0F) || !std::isfinite(dims.norm_eps)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 connector: norm_eps must be finite and not negative");
  }
  if (!(dims.rope_theta > 1.0) || !std::isfinite(dims.rope_theta)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 connector: the RoPE theta must be finite and above 1");
  }
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  impl->weights = &weights;
  Result<std::vector<float>> registers = weights.registers();
  if (!registers) {
    Error e = std::move(registers).take_error();
    e.message = "the learned registers: " + e.message;
    return e;
  }
  if (registers.value().size() != static_cast<std::uint64_t>(dims.registers) * dims.dim) {
    return make_error(Errc::InvalidArgument, strf("the learned registers hold %llu values, expected %u x %u",
                                                  static_cast<unsigned long long>(registers.value().size()), dims.registers, dims.dim));
  }
  impl->registers = std::move(registers).value();
  return Ltx25Connector(std::move(impl));
}

}  // namespace zethus::ltx25

#undef ZT_TRY_STAGE
