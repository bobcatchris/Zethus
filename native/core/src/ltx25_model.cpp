#include "zethus/core/ltx25_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

#include "ltx25_device.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::code;
using detail::decode;
using detail::encode;
using detail::kAux;
using host::BufferRef;

constexpr const char* kKeyPrefix = "model.diffusion_model.";

constexpr std::array<const char*, kHeadLinearCount> kHeadNames = {
    "patchify_proj",
    "adaln_single.emb.timestep_embedder.linear_1",
    "adaln_single.emb.timestep_embedder.linear_2",
    "adaln_single.linear",
    "prompt_adaln_single.emb.timestep_embedder.linear_1",
    "prompt_adaln_single.emb.timestep_embedder.linear_2",
    "prompt_adaln_single.linear",
    "proj_out",
};

constexpr std::size_t index_of(HeadLinear s) noexcept { return static_cast<std::size_t>(s); }

struct LayerShape {
  std::uint64_t out;
  std::uint64_t in;
};

LayerShape expected_shape(HeadLinear slot, const ModelDims& d) {
  const std::uint64_t dim = d.block.dim;
  switch (slot) {
    case HeadLinear::Patchify: return {dim, d.in_channels};
    case HeadLinear::TimeEmbed1:
    case HeadLinear::PromptEmbed1: return {dim, d.timestep_channels};
    case HeadLinear::TimeEmbed2:
    case HeadLinear::PromptEmbed2: return {dim, dim};
    case HeadLinear::TimeModulation: return {9 * dim, dim};
    case HeadLinear::PromptModulation: return {2 * dim, dim};
    case HeadLinear::ProjOut: return {d.out_channels, dim};
  }
  return {0, 0};
}

Error stage_error(const char* stage, Error e) {
  e.message = strf("LTX 2.5 model, %s: %s", stage, e.message.c_str());
  return e;
}

// x / (1 + exp(-x)), the way the engine's SiLU forms it, in float32.
void silu(std::vector<float>& values) {
  for (float& x : values) x = x / (1.0F + std::exp(-x));
}

// The runs a caller of the output head gives: tokens of each, in order, none empty, adding up to `tokens`, not more than the model takes.
Status check_run_rows(std::span<const std::uint32_t> run_rows, std::uint64_t tokens) {
  if (run_rows.size() > kMaxModulationRuns) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 model: %zu runs of tokens with their own timestep, the model takes at most %u",
                                              run_rows.size(), kMaxModulationRuns));
  }
  std::uint64_t sum = 0;
  for (std::size_t r = 0; r < run_rows.size(); ++r) {
    if (run_rows[r] == 0) return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: run %zu has no tokens", r));
    sum += run_rows[r];
  }
  if (sum != tokens) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: the runs add up to %llu tokens, the sequence has %llu",
                                                  static_cast<unsigned long long>(sum), static_cast<unsigned long long>(tokens)));
  }
  return {};
}

}  // namespace

Result<std::vector<TokenRun>> partition_token_scale(std::span<const float> token_scale, std::uint32_t tokens) {
  if (tokens == 0) return make_error(Errc::InvalidArgument, "LTX 2.5 model: a sequence needs at least one token");
  std::vector<TokenRun> runs;
  if (token_scale.empty()) {
    runs.push_back({0, tokens, 1.0F});
    return runs;
  }
  if (token_scale.size() != tokens) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: the timestep scales hold %zu values for %u tokens", token_scale.size(), tokens));
  }
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float value = token_scale[t];
    if (!std::isfinite(value)) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: the timestep scale of token %u is not finite", t));
    }
    if (!runs.empty() && value == runs.back().scale) {
      ++runs.back().tokens;
      continue;
    }
    if (runs.size() >= kMaxModulationRuns) {
      return make_error(Errc::Unsupported,
                        strf("LTX 2.5 model: the tokens' timestep scales form more than %u runs of consecutive equal values (run %zu would "
                             "start at token %u); the model takes at most %u runs and does not approximate a pass with more",
                             kMaxModulationRuns, runs.size() + 1, t, kMaxModulationRuns));
    }
    runs.push_back({t, 1, value});
  }
  return runs;
}

const char* head_linear_name(HeadLinear slot) noexcept {
  const std::size_t index = index_of(slot);
  return index < kHeadNames.size() ? kHeadNames[index] : "?";
}

// ===================================================================================== the checkpoint source

Result<LinearWeights> CheckpointModelSource::head_linear(HeadLinear slot) {
  return read_linear(file_, std::string(kKeyPrefix) + stream_prefix(stream_) + head_linear_name(slot));
}

Result<std::vector<float>> CheckpointModelSource::output_table() {
  return read_vector(file_, std::string(kKeyPrefix) + stream_prefix(stream_) + "scale_shift_table");
}

Result<std::unique_ptr<BlockWeightSource>> CheckpointModelSource::block(std::uint32_t index) {
  return std::unique_ptr<BlockWeightSource>(std::make_unique<CheckpointBlockSource>(file_, index, stream_));
}

// ================================================================================================== Impl

struct Ltx25Model::Impl {
  host::Context* ctx{nullptr};
  ModelDims dims;
  DType act{DType::F32};
  BlockOptions options;
  ModelWeightSource* source{nullptr};

  struct Dense {
    std::optional<host::Buffer> weight;  // [out, in], the activation type
    std::optional<host::Buffer> bias;    // [out], float32
    std::uint32_t out{0};
    std::uint32_t in{0};
  };
  std::vector<Dense> head;             // by HeadLinear
  std::vector<float> output_table;     // [2, dim], float32

  Result<host::Buffer> upload_new(DType type, std::span<const float> values) {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(values.size() * dtype_size(type), 16));
    if (!buffer) return std::move(buffer).take_error();
    const std::vector<std::byte> bytes = encode(type, values);
    if (Status s = ctx->upload(buffer.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
    return buffer;
  }

  // out[rows, layer.out] = input[rows, layer.in] . weight^T + bias, input and output through the host as float32.
  Result<std::vector<float>> run_dense(const Dense& layer, std::span<const float> input, std::uint64_t rows) {
    if (input.size() != rows * layer.in) {
      return make_error(Errc::Internal, strf("a layer of %u inputs was given %zu values for %llu rows", layer.in, input.size(),
                                             static_cast<unsigned long long>(rows)));
    }
    Result<host::Buffer> src = upload_new(act, input);
    if (!src) return std::move(src).take_error();
    const std::uint64_t out_bytes = rows * layer.out * dtype_size(act);
    Result<host::Buffer> dst = ctx->allocate(std::max<std::uint64_t>(out_bytes, 16));
    if (!dst) return std::move(dst).take_error();

    detail::GemmShape g;
    g.m = static_cast<std::int64_t>(rows);
    g.n = layer.out;
    g.k = layer.in;
    g.trans_b = true;
    g.a = g.b = g.c = act;
    g.lda = g.ldb = layer.in;
    g.ldc = layer.out;
    if (Status s = detail::run_gemm(*ctx, options.gemm_implementation, g, {&src.value(), 0}, {&*layer.weight, 0}, {&dst.value(), 0}); !s.ok()) {
      return std::move(s).take_error();
    }
    if (layer.bias) {
      zethus_op_desc d = detail::op_desc(ZETHUS_OP_BIAS_ADD, act, rows, layer.out);
      d.aux_dtype = code(kAux);
      const BufferRef refs[] = {{&dst.value(), 0}, {&dst.value(), 0}, {&*layer.bias, 0}};
      if (Status s = ctx->op(d, refs); !s.ok()) return std::move(s).take_error();
    }
    if (Status s = ctx->synchronize(); !s.ok()) return std::move(s).take_error();
    std::vector<std::byte> bytes(static_cast<std::size_t>(out_bytes));
    if (Status s = ctx->download(dst.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
    return decode(act, bytes);
  }

  Result<ModelResult> run(const ModelInputs& in, bool capture);
  Result<HeadResult> output_head(std::span<const float> stream, std::span<const float> embedded_timestep, std::uint64_t T,
                                 std::span<const std::uint32_t> run_rows);
};

// shift and scale from the table and the embedded timestep (of each run of tokens), a mean-centred norm without a learned affine,
// the modulation by the token's run, the output projection. The norm runs on the host in float32 (the plugin ABI's row norm is
// RMS or none), with float64 sums for the mean and the variance; the products and the projection go through the plugin like
// every other layer.
Result<HeadResult> Ltx25Model::Impl::output_head(std::span<const float> stream, std::span<const float> embedded_timestep, std::uint64_t T,
                                                 std::span<const std::uint32_t> run_rows) {
  const std::uint64_t D = dims.block.dim;
  if (T == 0 || stream.size() != T * D) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model, output head: a stream of %zu values is not %llu tokens of %llu",
                                                  stream.size(), static_cast<unsigned long long>(T), static_cast<unsigned long long>(D)));
  }
  // the tokens of each run: one run of all of them unless the caller cuts the sequence
  std::vector<std::uint64_t> rows;
  if (run_rows.empty()) {
    rows.push_back(T);
  } else {
    if (Status s = check_run_rows(run_rows, T); !s.ok()) return std::move(s).take_error();
    rows.assign(run_rows.begin(), run_rows.end());
  }
  const std::uint64_t runs = rows.size();
  if (embedded_timestep.size() != runs * D) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model, output head: the embedded timestep has %zu values, expected %llu (%llu run(s) of %llu)",
                                                  embedded_timestep.size(), static_cast<unsigned long long>(runs * D),
                                                  static_cast<unsigned long long>(runs), static_cast<unsigned long long>(D)));
  }
  HeadResult out;
  out.shift.resize(runs * D);
  out.scale.resize(runs * D);
  for (std::uint64_t r = 0; r < runs; ++r) {
    for (std::uint64_t i = 0; i < D; ++i) {
      out.shift[r * D + i] = output_table[i] + embedded_timestep[r * D + i];
      out.scale[r * D + i] = output_table[D + i] + embedded_timestep[r * D + i];
    }
  }
  out.normed.resize(T * D);
  const double eps = static_cast<double>(dims.block.norm_eps);
  std::uint64_t t = 0;
  for (std::uint64_t r = 0; r < runs; ++r) {
    const float* shift = out.shift.data() + r * D;
    const float* scale = out.scale.data() + r * D;
    for (std::uint64_t k = 0; k < rows[r]; ++k, ++t) {
      const float* row = stream.data() + t * D;
      double sum = 0.0;
      for (std::uint64_t i = 0; i < D; ++i) sum += static_cast<double>(row[i]);
      const double mean = sum / static_cast<double>(D);
      double squares = 0.0;
      for (std::uint64_t i = 0; i < D; ++i) {
        const double centred = static_cast<double>(row[i]) - mean;
        squares += centred * centred;
      }
      const float inverse = static_cast<float>(1.0 / std::sqrt(squares / static_cast<double>(D) + eps));
      float* out_row = out.normed.data() + t * D;
      for (std::uint64_t i = 0; i < D; ++i) {
        const float unit = (row[i] - static_cast<float>(mean)) * inverse;
        out_row[i] = unit * (1.0F + scale[i]) + shift[i];
      }
    }
  }
  Result<std::vector<float>> velocity = run_dense(head[index_of(HeadLinear::ProjOut)], out.normed, T);
  if (!velocity) return stage_error("output projection", std::move(velocity).take_error());
  out.velocity = std::move(velocity).value();
  return out;
}

Result<ModelResult> Ltx25Model::Impl::run(const ModelInputs& in, bool capture) {
  const auto started = std::chrono::steady_clock::now();
  const auto since = [](std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  };
  const std::uint64_t T = in.tokens, S = in.context_tokens;
  const std::uint64_t C = dims.block.context_dim;
  if (T == 0 || S == 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: a run needs at least one token and one context token (got %llu and %llu)",
                                                  static_cast<unsigned long long>(T), static_cast<unsigned long long>(S)));
  }
  auto size_error = [](const char* name, std::size_t have, std::uint64_t want) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: input '%s' has %llu values, expected %llu", name,
                                                  static_cast<unsigned long long>(have), static_cast<unsigned long long>(want)));
  };
  if (in.latent.size() != T * dims.in_channels) return size_error("latent", in.latent.size(), T * dims.in_channels);
  const std::uint64_t position_values = static_cast<std::uint64_t>(dims.rope_axes) * T * 2;
  if (in.positions.size() != position_values) return size_error("positions", in.positions.size(), position_values);
  if (in.context.size() != S * C) return size_error("context", in.context.size(), S * C);
  if (!std::isfinite(in.sigma)) return make_error(Errc::InvalidArgument, "LTX 2.5 model: sigma must be finite");

  ModelResult result;
  const auto keep = [&](const std::string& name, const std::vector<float>& values) {
    if (capture) result.stages.push_back({name, values});
  };

  // ---- the input projection
  Result<std::vector<float>> x0 = run_dense(head[index_of(HeadLinear::Patchify)], in.latent, T);
  if (!x0) return stage_error("input projection", std::move(x0).take_error());
  keep("x0", x0.value());

  // ---- the runs of tokens that share a timestep (one run unless token_scale cuts the sequence)
  Result<std::vector<TokenRun>> token_runs = partition_token_scale(in.token_scale, in.tokens);
  if (!token_runs) return std::move(token_runs).take_error();
  std::vector<std::uint32_t> run_rows;
  run_rows.reserve(token_runs.value().size());
  for (const TokenRun& run : token_runs.value()) run_rows.push_back(run.tokens);
  const std::uint64_t run_count = run_rows.size();

  // ---- the timestep conditioning: the main AdaLN follows each run's timestep, (scale * sigma) * timestep_scale in float32 as the
  // engine forms it (a scale of 1 is the pass's sigma); the prompt AdaLN follows the pass's sigma alone. Two AdaLN heads with their
  // own weights, each a sinusoid, two layers with a SiLU between, and a modulation layer after another SiLU.
  std::vector<float> projection;
  projection.reserve(run_count * dims.timestep_channels);
  for (const TokenRun& run : token_runs.value()) {
    Result<std::vector<float>> row = timestep_sinusoid((run.scale * in.sigma) * dims.timestep_scale, dims.timestep_channels);
    if (!row) return stage_error("timestep sinusoid", std::move(row).take_error());
    projection.insert(projection.end(), row.value().begin(), row.value().end());
  }
  keep("t_proj", projection);
  Result<std::vector<float>> prompt_projection = timestep_sinusoid(in.sigma * dims.timestep_scale, dims.timestep_channels);
  if (!prompt_projection) return stage_error("prompt timestep sinusoid", std::move(prompt_projection).take_error());

  struct Conditioning {
    std::vector<float> emb;
    std::vector<float> modulation;
  };
  const auto condition = [&](const std::vector<float>& sinusoid, std::uint64_t rows, HeadLinear first, HeadLinear second, HeadLinear third,
                             const char* h1_name, const char* emb_name, const char* mod_name, const char* what) -> Result<Conditioning> {
    Result<std::vector<float>> h1 = run_dense(head[index_of(first)], sinusoid, rows);
    if (!h1) return stage_error(what, std::move(h1).take_error());
    keep(h1_name, h1.value());
    silu(h1.value());
    Result<std::vector<float>> emb = run_dense(head[index_of(second)], h1.value(), rows);
    if (!emb) return stage_error(what, std::move(emb).take_error());
    keep(emb_name, emb.value());
    std::vector<float> activated = emb.value();
    silu(activated);
    Result<std::vector<float>> modulation = run_dense(head[index_of(third)], activated, rows);
    if (!modulation) return stage_error(what, std::move(modulation).take_error());
    keep(mod_name, modulation.value());
    return Conditioning{std::move(emb).value(), std::move(modulation).value()};
  };
  Result<Conditioning> main_cond = condition(projection, run_count, HeadLinear::TimeEmbed1, HeadLinear::TimeEmbed2, HeadLinear::TimeModulation,
                                             "t_h1", "t_emb", "mod", "timestep conditioning");
  if (!main_cond) return std::move(main_cond).take_error();
  Result<Conditioning> prompt_cond = condition(prompt_projection.value(), 1, HeadLinear::PromptEmbed1, HeadLinear::PromptEmbed2,
                                               HeadLinear::PromptModulation, "p_h1", "p_emb", "prompt_mod", "prompt conditioning");
  if (!prompt_cond) return std::move(prompt_cond).take_error();

  // ---- the position tables
  RopeSpec rope;
  rope.dim = dims.block.dim;
  rope.heads = dims.block.heads;
  rope.theta = dims.rope_theta;
  rope.max_pos = dims.rope_max_pos;
  rope.middle_grid = dims.rope_middle_grid;
  rope.axes = dims.rope_axes;
  Result<RopeTables> tables = split_rope_tables(rope, in.positions, in.tokens);
  if (!tables) return stage_error("position tables", std::move(tables).take_error());
  keep("cos", tables.value().cos);
  keep("sin", tables.value().sin);

  // ---- the blocks, one at a time
  std::vector<float> x = std::move(x0).value();
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    const std::string what = strf("block %u", i);
    const auto load_started = std::chrono::steady_clock::now();
    Result<std::unique_ptr<BlockWeightSource>> block_source = source->block(i);
    if (!block_source) return stage_error(what.c_str(), std::move(block_source).take_error());
    Result<Ltx25Block> block = Ltx25Block::create(*ctx, dims.block, act, *block_source.value(), options);
    if (!block) return stage_error(what.c_str(), std::move(block).take_error());
    result.block_load_seconds += since(load_started);

    const auto run_started = std::chrono::steady_clock::now();
    BlockInputs inputs;
    inputs.tokens = in.tokens;
    inputs.context_tokens = in.context_tokens;
    inputs.x = x;
    inputs.context = in.context;
    inputs.mod = main_cond.value().modulation;
    inputs.prompt_mod = prompt_cond.value().modulation;
    inputs.cos = tables.value().cos;
    inputs.sin = tables.value().sin;
    inputs.run_rows = run_rows;
    Result<BlockResult> ran = block.value().run(inputs, false);
    if (!ran) return stage_error(what.c_str(), std::move(ran).take_error());
    x = std::move(ran.value().x);
    result.block_run_seconds += since(run_started);
    keep(strf("x_block%02u", i), x);
  }

  // ---- the output head
  Result<HeadResult> finished = output_head(x, main_cond.value().emb, T, run_rows);
  if (!finished) return std::move(finished).take_error();
  keep("out_shift", finished.value().shift);
  keep("out_scale", finished.value().scale);
  keep("out_norm", finished.value().normed);
  keep("velocity", finished.value().velocity);
  result.velocity = std::move(finished.value().velocity);
  result.seconds = since(started);
  return result;
}

// ================================================================================================ public

Ltx25Model::Ltx25Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25Model::Ltx25Model(Ltx25Model&&) noexcept = default;
Ltx25Model& Ltx25Model::operator=(Ltx25Model&&) noexcept = default;
Ltx25Model::~Ltx25Model() = default;

const ModelDims& Ltx25Model::dims() const noexcept { return impl_->dims; }
DType Ltx25Model::activation() const noexcept { return impl_->act; }

Result<ModelResult> Ltx25Model::run(const ModelInputs& inputs, bool capture_stages) { return impl_->run(inputs, capture_stages); }

Result<HeadResult> Ltx25Model::output_head(std::span<const float> stream, std::span<const float> embedded_timestep, std::uint32_t tokens,
                                           std::span<const std::uint32_t> run_rows) {
  return impl_->output_head(stream, embedded_timestep, tokens, run_rows);
}

Result<Ltx25Model> Ltx25Model::create(host::Context& context, const ModelDims& dims, DType activation, ModelWeightSource& weights,
                                      BlockOptions options) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 model: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (dims.layers == 0) return make_error(Errc::InvalidArgument, "LTX 2.5 model: the model needs at least one block");
  if (dims.block.dim == 0 || dims.in_channels == 0 || dims.out_channels == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 model: the stream width and the channel counts must be non-zero");
  }
  if (dims.timestep_channels == 0 || dims.timestep_channels % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: timestep_channels %u must be even and not zero", dims.timestep_channels));
  }
  if (!std::isfinite(dims.timestep_scale)) return make_error(Errc::InvalidArgument, "LTX 2.5 model: timestep_scale must be finite");
  if (dims.rope_axes == 0 || dims.rope_axes > dims.rope_max_pos.size()) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 model: rope_axes %u must be 1 to %zu", dims.rope_axes, dims.rope_max_pos.size()));
  }
  if (dims.block.context_dim != dims.block.dim) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 model: the prompt AdaLN modulates the context with a table of the stream's width, "
                                              "so context_dim (%u) must equal dim (%u)", dims.block.context_dim, dims.block.dim));
  }

  auto impl = std::make_unique<Impl>();
  impl->ctx = &context;
  impl->dims = dims;
  impl->act = activation;
  impl->options = std::move(options);
  impl->source = &weights;

  // the head's layers, one at a time: decode, convert, upload, drop the host copy
  impl->head.resize(kHeadLinearCount);
  for (std::size_t i = 0; i < kHeadLinearCount; ++i) {
    const auto slot = static_cast<HeadLinear>(i);
    const std::string what = strf("layer '%s'", head_linear_name(slot));
    Result<LinearWeights> layer = weights.head_linear(slot);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    LinearWeights& w = layer.value();
    const LayerShape want = expected_shape(slot, dims);
    if (w.out_features != want.out || w.in_features != want.in) {
      return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the model's dimensions need [%llu, %llu]", what.c_str(), w.out_features,
                                                    w.in_features, static_cast<unsigned long long>(want.out),
                                                    static_cast<unsigned long long>(want.in)));
    }
    if (w.rotation_group != 0) {
      return make_error(Errc::Unsupported, strf("%s carries a ConvRot rotation; the model's head layers are plain floating-point layers", what.c_str()));
    }
    if (w.weight.size() != static_cast<std::uint64_t>(w.out_features) * w.in_features) {
      return make_error(Errc::InvalidArgument, strf("%s holds %llu weights, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(w.weight.size()),
                                                    static_cast<unsigned long long>(static_cast<std::uint64_t>(w.out_features) * w.in_features)));
    }
    if (w.bias.size() != w.out_features) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u (every head layer has a bias)", what.c_str(),
                                                    static_cast<unsigned long long>(w.bias.size()), w.out_features));
    }
    Result<host::Buffer> weight = impl->upload_new(activation, w.weight);
    if (!weight) {
      Error e = std::move(weight).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    Result<host::Buffer> bias = impl->upload_new(kAux, w.bias);
    if (!bias) {
      Error e = std::move(bias).take_error();
      e.message = what + " bias: " + e.message;
      return e;
    }
    Impl::Dense dense;
    dense.weight.emplace(std::move(weight).value());
    dense.bias.emplace(std::move(bias).value());
    dense.out = w.out_features;
    dense.in = w.in_features;
    impl->head[i] = std::move(dense);
  }

  Result<std::vector<float>> table = weights.output_table();
  if (!table) {
    Error e = std::move(table).take_error();
    e.message = "vector 'scale_shift_table': " + e.message;
    return e;
  }
  if (table.value().size() != 2ull * dims.block.dim) {
    return make_error(Errc::InvalidArgument, strf("vector 'scale_shift_table' has %llu values, expected %llu",
                                                  static_cast<unsigned long long>(table.value().size()),
                                                  static_cast<unsigned long long>(2ull * dims.block.dim)));
  }
  impl->output_table = std::move(table).value();
  return Ltx25Model(std::move(impl));
}

}  // namespace zethus::ltx25
