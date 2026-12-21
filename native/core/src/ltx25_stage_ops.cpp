#include "ltx25_stage_ops.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <string_view>
#include <utility>

#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/w4a8.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25::detail {

namespace {
// The layers put on the device by upload_stage_layer, by the form they were held in (stage_layer_counts, the public reading of them). A record, never an input.
std::atomic<std::uint64_t> g_stage_layers_int8_rows{0};
std::atomic<std::uint64_t> g_stage_layers_decoded{0};
}  // namespace

#define ZB_TRY(stage, expr)                                                         \
  do {                                                                              \
    ::zethus::Status zb_status = (expr);                                            \
    if (!zb_status.ok()) return stage_error((stage), std::move(zb_status).take_error()); \
  } while (false)

StageOps::StageOps(host::Context& context, DType activation, BlockOptions block_options, std::uint32_t head_count, std::uint32_t head_width,
                   float epsilon, const char* stage_label)
    : ctx(&context),
      act(activation),
      options(std::move(block_options)),
      heads(head_count),
      head_dim(head_width),
      norm_eps(epsilon),
      label(stage_label) {}

Error StageOps::stage_error(const char* stage, Error e) const {
  e.message = strf("%s, %s: %s", label, stage, e.message.c_str());
  return e;
}

Status StageOps::upload_into(const host::Buffer& dst, DType type, std::span<const float> values) {
  const std::vector<std::byte> bytes = encode(type, values);
  return ctx->upload(dst, 0, bytes);
}

Result<host::Buffer> StageOps::upload_new(DType type, std::span<const float> values) {
  Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(values.size() * dtype_size(type), 16));
  if (!buffer) return std::move(buffer).take_error();
  if (Status s = upload_into(buffer.value(), type, values); !s.ok()) return std::move(s).take_error();
  return buffer;
}

std::uint64_t StageOps::score_rows(std::uint64_t tokens, std::uint64_t key_tokens) const noexcept {
  const std::uint64_t per_row = static_cast<std::uint64_t>(heads) * key_tokens;
  const std::uint64_t fit = std::max<std::uint64_t>(options.score_budget_elements / std::max<std::uint64_t>(per_row, 1), 1);
  return std::min(fit, tokens);
}

Status StageOps::ensure_rot(std::uint64_t elements) {
  if (rot && rot_elements >= elements) return {};
  rotation.valid = false;
  Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(elements * act_bytes(), 16));
  if (!buffer) return std::move(buffer).take_error();
  rot.emplace(std::move(buffer).value());
  rot_elements = elements;
  return {};
}

Status StageOps::ensure_ones(std::uint64_t rows) {
  if (ones && ones_rows >= rows) return {};
  const std::vector<float> values(static_cast<std::size_t>(rows), 1.0F);
  Result<host::Buffer> buffer = upload_new(act, values);
  if (!buffer) return std::move(buffer).take_error();
  ones.emplace(std::move(buffer).value());
  ones_rows = rows;
  return {};
}

void StageOps::release_activation_scratch() {
  rotation.valid = false;  // the cache names a source and a rotated copy: both go, and the next call rotates again
  rot.reset();
  rot_elements = 0;
  ones.reset();
  ones_rows = 0;
  qact.reset();
  qscale.reset();
  acc.reset();
  acc2.reset();
  qact_bytes = qscale_bytes = acc_bytes = acc2_bytes = 0;
  fp4_x_codes.reset();
  fp4_x_scales.reset();
  fp4_alpha.reset();
  fp4_dense.reset();
  fp4_x_codes_bytes = fp4_x_scales_bytes = fp4_dense_bytes = 0;
  fp4_x_ok = false;
  branch_t.reset();
}

Status StageOps::ensure_hadamard(std::uint32_t group) {
  if (group == 0 || hadamard.count(group) != 0) return {};
  Result<std::vector<float>> matrix = regular_hadamard(group);
  if (!matrix) return std::move(matrix).take_error();
  Result<host::Buffer> buffer = upload_new(act, matrix.value());
  if (!buffer) return std::move(buffer).take_error();
  hadamard.emplace(group, std::move(buffer).value());
  return {};
}

Status StageOps::gemm(const GemmShape& g, const BufferRef& a, const BufferRef& b, const BufferRef& c) {
  return detail::run_gemm(*ctx, options.gemm_implementation, g, a, b, c);
}

Status StageOps::run_op(const zethus_op_desc& d, std::initializer_list<BufferRef> refs) {
  return ctx->op(d, std::span<const BufferRef>(refs.begin(), refs.size()));
}

zethus_op_desc StageOps::op_desc(zethus_op_kind kind, DType type, std::uint64_t rows, std::uint64_t cols) const {
  return detail::op_desc(kind, type, rows, cols);
}

Status StageOps::modulate(const host::Buffer& src, const host::Buffer& dst, std::uint64_t row0, std::uint64_t rows, std::uint64_t cols,
                          bool rms, const host::Buffer& vec, std::uint64_t scale_row, std::uint64_t shift_row) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
  d.flags = ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT;
  if (rms) d.flags |= ZETHUS_ROWNORM_RMS;
  d.aux_dtype = code(kAux);
  d.eps = rms ? static_cast<double>(norm_eps) : 0.0;
  const std::uint64_t at = row0 * cols * act_bytes();
  return run_op(d, {{&src, at}, {&dst, at}, {&vec, scale_row * cols * kAuxBytes}, {&vec, shift_row * cols * kAuxBytes}});
}

Status StageOps::rms_weighted(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols, const host::Buffer& weight) {
  zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
  d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
  d.aux_dtype = code(kAux);
  d.eps = static_cast<double>(norm_eps);
  return run_op(d, {{&x, 0}, {&x, 0}, {&weight, 0}});
}

Status StageOps::head_rope(const host::Buffer& x, const host::Buffer& weight, const host::Buffer& cos, const host::Buffer& sin, std::uint64_t tokens,
                           std::uint32_t pairs) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_HEAD_ROPE, act, tokens, pairs);
  d.flags = ZETHUS_HEAD_ROPE_NORM;
  d.aux_dtype = code(kAux);
  d.eps = static_cast<double>(norm_eps);
  d.heads = heads;
  d.head_dim = head_dim;
  return run_op(d, {{&x, 0}, {&x, 0}, {&weight, 0}, {&cos, 0}, {&sin, 0}});
}

Status StageOps::probe_head_rope(std::uint32_t pairs) {
  if (head_rope_support != HeadRopeSupport::Unknown) return {};
  head_rope_support = HeadRopeSupport::No;

  // One token over this stage's heads: the head's width and the rotated pairs are what a backend limits, the number of tokens is a loop.
  const auto make = [this](std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); };
  Result<host::Buffer> x = make(std::uint64_t{heads} * head_dim * act_bytes()), weight = make(std::uint64_t{head_dim} * kAuxBytes),
                       cos = make(std::uint64_t{pairs} * act_bytes()), sin = make(std::uint64_t{pairs} * act_bytes());
  for (const Result<host::Buffer>* buffer : {&x, &weight, &cos, &sin}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }
  if (head_rope(x.value(), weight.value(), cos.value(), sin.value(), 1, pairs).ok()) head_rope_support = HeadRopeSupport::Yes;
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Status StageOps::bias_add(const host::Buffer& x, DType type, std::uint64_t rows, std::uint64_t cols, const host::Buffer& bias) {
  zethus_op_desc d = op_desc(ZETHUS_OP_BIAS_ADD, type, rows, cols);
  d.aux_dtype = code(kAux);
  return run_op(d, {{&x, 0}, {&x, 0}, {&bias, 0}});
}

Status StageOps::gelu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols) {
  rotation.valid = false;
  const zethus_op_desc d = op_desc(ZETHUS_OP_GELU_TANH, act, rows, cols);
  return run_op(d, {{&x, 0}, {&x, 0}});
}

Status StageOps::heads_split(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, const host::Buffer* cos,
                             const host::Buffer* sin) {
  zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_SPLIT, act, tokens, 0);
  d.heads = heads;
  d.head_dim = head_dim;
  if (cos != nullptr && sin != nullptr) {
    d.flags = ZETHUS_HEADS_SPLIT_ROPE;
    d.aux_dtype = code(kAux);
    return run_op(d, {{&x, 0}, {&y, 0}, {cos, 0}, {sin, 0}});
  }
  return run_op(d, {{&x, 0}, {&y, 0}});
}

Status StageOps::heads_merge_gated(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, const host::Buffer& gate) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
  d.heads = heads;
  d.head_dim = head_dim;
  d.flags = ZETHUS_HEADS_MERGE_GATE;
  d.aux_dtype = code(kAux);
  d.scalar = 2.0;
  return run_op(d, {{&x, 0}, {&y, 0}, {&gate, 0}});
}

Status StageOps::gated_residual(const host::Buffer& x, const host::Buffer& a, std::uint64_t row0, std::uint64_t rows, std::uint64_t cols,
                                const host::Buffer& vec, std::uint64_t gate_row) {
  zethus_op_desc d = op_desc(ZETHUS_OP_GATED_RESIDUAL, act, rows, cols);
  d.aux_dtype = code(kAux);
  const std::uint64_t at = row0 * cols * act_bytes();
  return run_op(d, {{&x, at}, {&a, at}, {&vec, gate_row * cols * kAuxBytes}, {&x, at}});
}

Result<BufferRef> StageOps::input_for(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows) {
  if (layer.group == 0 && !layer.int8) return BufferRef{&src, 0};
  const std::uint64_t cols = layer.in;
  if (layer.int8) {
    // W8A8: rotate and quantize in one operation, once per source (the qkv and gate layers read the same normalised input)
    if (!(rotation.valid && rotation.quantized && rotation.source == &src && rotation.rows == rows && rotation.cols == cols &&
          rotation.group == layer.group)) {
      if (!qact || !qscale || qact_bytes < rows * cols || qscale_bytes < rows * kAuxBytes) {
        return make_error(Errc::Internal, strf("the quantization scratch holds %llu activations and %llu scales, the layer needs %llu and %llu",
                                               static_cast<unsigned long long>(qact_bytes), static_cast<unsigned long long>(qscale_bytes / kAuxBytes),
                                               static_cast<unsigned long long>(rows * cols), static_cast<unsigned long long>(rows)));
      }
      zethus_op_desc d = op_desc(ZETHUS_OP_ROTATE_QUANT_INT8, act, rows, cols);
      d.aux_dtype = code(kAux);
      d.scalar = static_cast<double>(layer.group);
      if (Status s = run_op(d, {{&src, 0}, {&*qact, 0}, {&*qscale, 0}}); !s.ok()) return std::move(s).take_error();
      rotation = {&src, rows, cols, layer.group, true, true};
    }
    return BufferRef{&*qact, 0};
  }
  if (!(rotation.valid && !rotation.quantized && rotation.source == &src && rotation.rows == rows && rotation.cols == cols &&
        rotation.group == layer.group)) {
    const auto found = hadamard.find(layer.group);
    if (found == hadamard.end()) return make_error(Errc::Internal, strf("no rotation matrix for ConvRot group %u", layer.group));
    if (!rot || rot_elements < rows * cols) {
      return make_error(Errc::Internal, strf("the rotation scratch holds %llu activations, the layer needs %llu",
                                             static_cast<unsigned long long>(rot_elements), static_cast<unsigned long long>(rows * cols)));
    }
    GemmShape g;
    g.m = static_cast<std::int64_t>(rows * cols / layer.group);
    g.n = layer.group;
    g.k = layer.group;
    g.a = g.b = g.c = act;
    g.lda = g.ldb = g.ldc = layer.group;
    if (Status s = gemm(g, {&src, 0}, {&found->second, 0}, {&*rot, 0}); !s.ok()) return std::move(s).take_error();
    rotation = {&src, rows, cols, layer.group, true};
  }
  return BufferRef{&*rot, 0};
}

Status StageOps::linear(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type) {
  if (Status s = linear_product(layer, src, rows, dst, dst_type); !s.ok()) return s;
  return add_branches(layer, src, rows, dst, dst_type);
}

Status StageOps::add_branches(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type) {
  return add_device_branches(*ctx, options.gemm_implementation, act, layer.branches, layer.in, layer.out, src, rows, dst, dst_type, branch_t);
}

Status StageOps::add_branches_written(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type,
                                      std::uint32_t parts) {
  return add_device_branches(*ctx, options.gemm_implementation, act, layer.branches, layer.in, layer.out, src, rows, dst, dst_type, branch_t, 0.0,
                             parts);
}

Status StageOps::refill_branches(LinearDevice& device, const std::string& what, std::span<const LowRankFactors> factors) {
  return fill_device_branches(*ctx, act, device.branches, what, device.out, device.in, factors, false, 0);
}

Status StageOps::prefetch_branches(LinearDevice& device, const std::string& what, std::span<const LowRankFactors> factors, std::uint64_t after_mark) {
  return fill_device_branches(*ctx, act, device.standby.branches, what, device.out, device.in, factors, true, after_mark);
}

Status StageOps::linear_product(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type) {
  // A layer kept as NVFP4 codes (it has no rotation and no bias): the 4-bit product, the activation read as it is
  if (layer.fp4.active) return fp4_product(layer, BufferRef{&src, 0}, rows, BufferRef{&dst, 0}, dst_type);
  Result<BufferRef> input = input_for(layer, src, rows);
  if (!input) return std::move(input).take_error();
  if (layer.int8) return int8_product(layer, input.value(), rows, 0, layer.out, {&dst, 0}, dst_type);
  GemmShape g;
  g.m = static_cast<std::int64_t>(rows);
  g.n = layer.out;
  g.k = layer.in;
  g.trans_b = true;
  g.a = g.b = act;
  g.c = dst_type;
  g.lda = g.ldb = layer.in;
  g.ldc = layer.out;
  if (layer.bias && dst_type == act && act != DType::F32) {
    // A narrow product with a bias: the bias is summed in before the one rounding, as the engine's fused product does it.
    if (!layer.bias_act) return make_error(Errc::Internal, "a biased layer of a narrow stage was uploaded without its bias in the activation type");
    if (Status s = ensure_ones(rows); !s.ok()) return s;
    return detail::run_biased_gemm(*ctx, options.gemm_implementation, g, input.value(), {&layer.weight, 0}, {&dst, 0}, *ones, *layer.bias_act);
  }
  if (Status s = gemm(g, input.value(), {&layer.weight, 0}, {&dst, 0}); !s.ok()) return s;
  if (layer.bias) return bias_add(dst, dst_type, rows, layer.out, *layer.bias);
  return {};
}

Result<LinearDevice> StageOps::upload_layer(const std::string& what, const LinearWeights& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  if (w.weight.size() != static_cast<std::uint64_t>(w.out_features) * w.in_features) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu weights, expected %llu", what.c_str(),
                                                  static_cast<unsigned long long>(w.weight.size()),
                                                  static_cast<unsigned long long>(static_cast<std::uint64_t>(w.out_features) * w.in_features)));
  }
  if (!w.bias.empty() && w.bias.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.bias.size()), w.out_features));
  }
  if (w.rotation_group != 0 && (w.in_features % w.rotation_group) != 0) {
    return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(),
                                                  w.in_features, w.rotation_group));
  }

  Result<host::Buffer> weight = upload_new(act, w.weight);
  if (!weight) {
    Error e = std::move(weight).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, w.out_features, w.in_features, w.rotation_group};
  if (Status s = attach_bias(device, what, w.bias); !s.ok()) return std::move(s).take_error();
  return device;
}

Status StageOps::attach_bias(LinearDevice& device, const std::string& what, const std::vector<float>& values) {
  if (values.empty()) return {};
  Result<host::Buffer> bias = upload_new(kAux, values);
  if (!bias) {
    Error e = std::move(bias).take_error();
    e.message = what + " bias: " + e.message;
    return e;
  }
  device.bias.emplace(std::move(bias).value());
  if (act != DType::F32) {
    // The same values in the activation type, for the products stored in it (the engine's biases are parameters of that type).
    Result<host::Buffer> narrow = upload_new(act, values);
    if (!narrow) {
      Error e = std::move(narrow).take_error();
      e.message = what + " bias: " + e.message;
      return e;
    }
    device.bias_act.emplace(std::move(narrow).value());
  }
  return {};
}

Status StageOps::check_encoded_layer(const std::string& what, const EncodedLinear& w, std::uint32_t want_out, std::uint32_t want_in) const {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  if (w.storage != act) {
    return make_error(Errc::InvalidArgument, strf("%s is stored as %s, the stage's weights are %s", what.c_str(), dtype_name(w.storage),
                                                  dtype_name(act)));
  }
  const std::uint64_t want_bytes = static_cast<std::uint64_t>(w.out_features) * w.in_features * dtype_size(act);
  if (w.weight_data().data() == nullptr || w.weight_data().size() != want_bytes || w.weight_bytes != want_bytes) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu weight bytes, expected %llu", what.c_str(),
                                                  static_cast<unsigned long long>(w.weight_bytes),
                                                  static_cast<unsigned long long>(want_bytes)));
  }
  if (!w.bias.empty() && w.bias.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.bias.size()), w.out_features));
  }
  if (w.rotation_group != 0 && (w.in_features % w.rotation_group) != 0) {
    return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(),
                                                  w.in_features, w.rotation_group));
  }
  return {};
}

Status StageOps::check_target(const LinearDevice& device, const std::string& what, std::uint32_t out, std::uint32_t in, std::uint32_t group,
                              bool has_bias) const {
  if (device.out != out || device.in != in || device.group != group) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u] with ConvRot group %u, the buffers it replaces hold [%u, %u] with group %u", what.c_str(),
                                                  out, in, group, device.out, device.in, device.group));
  }
  if (has_bias != device.bias.has_value()) {
    return make_error(Errc::InvalidArgument, strf("%s %s, the layer it replaces %s", what.c_str(), has_bias ? "has a bias" : "has no bias",
                                                  device.bias.has_value() ? "has one" : "has none"));
  }
  return {};
}

Status StageOps::refill_encoded_layer(LinearDevice& device, const std::string& what, const EncodedLinear& w, std::uint32_t want_out,
                                      std::uint32_t want_in) {
  if (Status s = check_encoded_layer(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, !w.bias.empty()); !s.ok()) return s;
  device.fp4.active = false;  // written another way: the layer's product reads `weight` (ABI 1.19)
  device.weight_cache.reset();  // the layer's rows are written into its own buffer from here on
  device.wscale_cache.reset();
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  if (Status s = ctx->upload(device.weight, 0, w.weight_data()); !s.ok()) return fail(std::move(s));
  if (device.bias) {
    if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
    if (device.bias_act) {
      if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
    }
  }
  return {};
}

// The checks a layer left as the checkpoint stores it passes before it goes to the device by either way: the shape the stage needs, the sizes,
// the bias, the ConvRot group.
static Status check_quantized_shape(const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in) {
  const std::uint64_t elements = static_cast<std::uint64_t>(w.out_features) * w.in_features;
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  if (w.q.size() != elements || w.scale.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu quantized weights and %llu scales, expected %llu and %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.q.size()),
                                                  static_cast<unsigned long long>(w.scale.size()),
                                                  static_cast<unsigned long long>(elements), w.out_features));
  }
  if (!w.bias.empty() && w.bias.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.bias.size()), w.out_features));
  }
  if (w.rotation_group != 0 && (w.in_features % w.rotation_group) != 0) {
    return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(),
                                                  w.in_features, w.rotation_group));
  }
  return {};
}

Status StageOps::refill_quantized_layer(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out,
                                        std::uint32_t want_in) {
  if (device_decode == DeviceDecode::No) {
    return make_error(Errc::Unsupported, "the backend has no DEQUANT_INT8 for this stage's activation type");
  }
  const std::uint64_t elements = static_cast<std::uint64_t>(w.out_features) * w.in_features;
  if (Status s = check_quantized_shape(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, !w.bias.empty()); !s.ok()) return s;
  device.fp4.active = false;  // written another way: the layer's product reads `weight` (ABI 1.19)
  device.weight_cache.reset();  // the layer's rows are written into its own buffer from here on
  device.wscale_cache.reset();
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };

  // The scratch holds the largest layer so far: a bigger layer replaces it (the old one stays until the new one exists).
  const std::uint64_t scale_bytes = static_cast<std::uint64_t>(w.out_features) * kAuxBytes;
  if (!dequant_q || dequant_q_bytes < elements) {
    Result<host::Buffer> grown = ctx->allocate(std::max<std::uint64_t>(elements, 16));
    if (!grown) return fail(Status(std::move(grown).take_error()));
    dequant_q.emplace(std::move(grown).value());
    dequant_q_bytes = elements;
  }
  if (!dequant_scale || dequant_scale_bytes < scale_bytes) {
    Result<host::Buffer> grown = ctx->allocate(std::max<std::uint64_t>(scale_bytes, 16));
    if (!grown) return fail(Status(std::move(grown).take_error()));
    dequant_scale.emplace(std::move(grown).value());
    dequant_scale_bytes = scale_bytes;
  }
  if (Status s = ctx->upload(*dequant_q, 0, std::as_bytes(w.q)); !s.ok()) return fail(std::move(s));
  if (Status s = ctx->upload(*dequant_scale, 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s));

  zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_INT8, act, w.out_features, w.in_features);
  d.aux_dtype = code(kAux);
  if (Status ran = run_op(d, {{&*dequant_q, 0}, {&*dequant_scale, 0}, {&device.weight, 0}}); !ran.ok()) {
    if (device_decode == DeviceDecode::Unknown && ran.error().code == Errc::Unsupported) device_decode = DeviceDecode::No;
    return fail(std::move(ran));
  }
  device_decode = DeviceDecode::Yes;

  if (device.bias) {
    if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
    if (device.bias_act) {
      if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
    }
  }
  return {};
}

// The checks a layer left as a GGUF file stores it passes before it goes to the device: the shape the stage needs, the block
// count, the bias. A GGUF layer has no rotation, so the group is 0.
static Status check_blockquant_shape(const std::string& what, const BlockQuantLinear& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(w.out_features) * (w.in_features / 256) * 210;
  if (w.in_features % 256 != 0 || w.blocks.size() != bytes) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu Q6_K block bytes for [%u, %u], expected %llu", what.c_str(),
                                                  static_cast<unsigned long long>(w.blocks.size()), w.out_features, w.in_features,
                                                  static_cast<unsigned long long>(bytes)));
  }
  if (!w.bias.empty() && w.bias.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.bias.size()), w.out_features));
  }
  return {};
}

std::optional<std::size_t> StageOps::q6k_cache_find(std::span<const std::byte> blocks) const {
  for (std::size_t i = 0; i < q6k_cache.size(); ++i) {
    if (q6k_cache[i].data == blocks.data() && q6k_cache[i].size == blocks.size()) return i;
  }
  return std::nullopt;
}

static bool q6k_stats_enabled();
static bool int8_rows_cache_enabled() {
  static const bool on = [] {
    const char* gate = std::getenv("ZETHUS_INT8_CACHE");  // diagnostic only: the resident cache's reads are not trusted
    return gate != nullptr && gate[0] == '1';
  }();
  return on;
}
static bool int8_scales_cache_enabled() {
  static const bool on = [] {
    const char* gate = std::getenv("ZETHUS_INT8_SCALES_CACHE");
    return gate == nullptr || *gate == 0 || gate[0] != '0';
  }();
  return on;
}
static bool w4a8_cache_enabled() {
  static const bool on = [] {
    const char* gate = std::getenv("ZETHUS_W4A8_CACHE");
    return gate == nullptr || *gate == 0 || gate[0] != '0';
  }();
  return on;
}

std::uint64_t StageOps::q6k_cache_budget_bytes() {
  if (!q6k_cache_budget) {
    // Settled once, when the cache first fills: what the device had free, less the reserve, unless the diagnostic
    // variable names a budget of its own. A backend that reports no memory leaves the cache off. The reserve is the
    // caller's own (BlockOptions::q6k_cache_reserve_bytes: the H3 pipeline computes the job's working set, streaming
    // standby included) when it named one; a stage nobody sized keeps the flat floor.
    std::uint64_t budget = 0;
    if (const char* text = std::getenv("ZETHUS_Q6K_CACHE_MB"); text != nullptr && *text != '\0') {
      budget = std::strtoull(text, nullptr, 10) << 20;
      q6k_cache_budget_named = true;
    } else if (options.q6k_cache_budget_bytes != 0) {
      // the job's own word (BlockOptions::q6k_cache_budget_bytes, from the gateway's resident_budget_mb): the cache
      // fills to exactly this, whatever the device reported free
      budget = options.q6k_cache_budget_bytes;
      q6k_cache_budget_named = true;
    } else if (Result<host::DeviceInfo> info = ctx->info(); info && info.value().free_memory_bytes > 0) {
      const std::uint64_t reserve =
          options.q6k_cache_reserve_bytes != 0 ? options.q6k_cache_reserve_bytes : 3ull << 30;  // the dense weight workspace, activations, standby and heads
      if (info.value().free_memory_bytes > reserve) budget = info.value().free_memory_bytes - reserve;
    }
    q6k_cache_budget = budget;
  }
  if (q6k_stats_enabled() && !q6k_budget_reported) {
    q6k_budget_reported = true;
    std::fprintf(stderr, "[q6k] %s: budget %llu MB (named %llu, env %d, options %llu, free-reserve)\n", label,
                 static_cast<unsigned long long>(*q6k_cache_budget >> 20), q6k_cache_budget_named ? 1ULL : 0ULL,
                 std::getenv("ZETHUS_Q6K_CACHE_MB") != nullptr ? 1 : 0,
                 static_cast<unsigned long long>(options.q6k_cache_budget_bytes >> 20));
  }
  return *q6k_cache_budget;
}

BufferRef StageOps::q6k_cache_ref(std::size_t index) const {
  const Q6kCacheEntry& entry = q6k_cache[index];
  return BufferRef{&q6k_slabs[entry.slab], entry.offset};
}

BufferRef StageOps::int8_rows_ref(const LinearDevice& layer) const {
  if (layer.weight_cache) return q6k_cache_ref(*layer.weight_cache);
  return BufferRef{&layer.weight, 0};
}

BufferRef StageOps::int8_wscale_ref(const LinearDevice& layer) const {
  if (layer.wscale_cache) return q6k_cache_ref(*layer.wscale_cache);
  return BufferRef{&*layer.wscale, 0};
}

// The packer's sizes (Z-299), read when the first entry is placed: the arena of a plan is kQ6kArenaDefaultBytes unless the diagnostic
// variable ZETHUS_Q6K_ARENA_MB names another (in MiB; 0 means no plan is ever used, so every arena is a kQ6kSlabBytes slab). The
// default is the size the free-cost bench measured as the cheapest to give back (see Z-299).
static constexpr std::uint64_t kQ6kArenaDefaultBytes = 1024ull << 20;

static Q6kPacker::Config q6k_packer_config() {
  Q6kPacker::Config config;
  config.floor_bytes = StageOps::kQ6kSlabBytes;
  config.arena_bytes = kQ6kArenaDefaultBytes;
  if (const char* text = std::getenv("ZETHUS_Q6K_ARENA_MB"); text != nullptr && *text != '\0') {
    config.arena_bytes = std::strtoull(text, nullptr, 10) << 20;
  }
  return config;
}

// ZETHUS_Q6K_ARENA_STATS=1 (the gate Z-277's ZETHUS_HIP_COPY_STATS=1 is): the stage says on stderr what its arenas cost, a line for each arena and one per
// stage after a forward, so that a session asks for it and every other run stays silent. Read once; additive, it reports and changes nothing.
static bool q6k_stats_enabled() {
  static const bool on = [] {
    const char* gate = std::getenv("ZETHUS_Q6K_ARENA_STATS");
    return gate != nullptr && *gate != '\0' && std::strcmp(gate, "0") != 0;
  }();
  return on;
}

static double q6k_mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

Result<std::pair<std::size_t, std::uint64_t>> StageOps::q6k_cache_place(std::uint64_t bytes) {
  if (!q6k_packer_ready) {
    q6k_packer.configure(q6k_packer_config());
    q6k_packer_ready = true;
  }
  if (const std::optional<Q6kPacker::Spot> spot = q6k_packer.place_open(bytes)) return std::pair{spot->arena, spot->offset};

  // No open arena has room: a new one, as large as the packer says but no larger than the budget has left to reserve, nor than the card's own ceiling
  // leaves (a card too small for the whole model: q6k_device_ceiling_bytes). A card with no room under that ceiling for the entry gives none, and the
  // entry is staged through the scratch. A card too full (or too broken up) for an arena this large gives a smaller one, halved down to the entry's own
  // size; any other refusal is the caller's.
  const std::uint64_t budget = q6k_cache_budget_bytes();
  const std::uint64_t reserved = q6k_packer.reserved_bytes();
  std::uint64_t room = budget > reserved ? budget - reserved : 0;
  // A budget named by ZETHUS_Q6K_CACHE_MB (settled with the budget, above) is the caller's own and stands as it is: the card's ceiling is part of the automatic budget.
  if (Result<host::DeviceInfo> info = ctx->info(); !q6k_cache_budget_named && info && info.value().total_memory_bytes > 0) {
    if (const std::optional<std::uint64_t> ceiling = q6k_device_ceiling_bytes(info.value().total_memory_bytes)) {
      const std::uint64_t in_use = info.value().total_memory_bytes > info.value().free_memory_bytes ? info.value().total_memory_bytes - info.value().free_memory_bytes : 0;
      const std::uint64_t device_room = *ceiling > in_use ? *ceiling - in_use : 0;
      if (device_room < bytes) return std::pair{kQ6kNoRoom, std::uint64_t{0}};
      room = std::min(room, device_room);
    }
  }
  const std::uint64_t asked = q6k_packer.next_arena_bytes(bytes, room);
  std::uint64_t size = asked;
  std::uint32_t halved = 0;    // the refusals on the way to this arena, each of which halved the ask (Z-299: what the window reads)
  std::uint64_t spent_ns = 0;  // the time this arena's asks took, the refused ones included
  for (;;) {
    const auto started = std::chrono::steady_clock::now();
    Result<host::Buffer> made = ctx->allocate(size);
    const auto took = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
    spent_ns += took;
    q6k_stats.allocate_ns += took;
    ++q6k_stats.asks;
    if (made) {
      q6k_slabs.push_back(std::move(made).value());
      const Q6kPacker::Spot spot = q6k_packer.open_arena(size, bytes);
      if (q6k_stats_enabled()) {
        std::fprintf(stderr,
                     "[q6k] arena label=\"%s\" inner=%u index=%zu asked_mb=%.1f got_mb=%.1f halvings=%u alloc_ms=%.3f reserved_mb=%.1f placed_mb=%.1f planned_mb=%.1f\n",
                     label, inner(), spot.arena, q6k_mib(asked), q6k_mib(size), halved, static_cast<double>(spent_ns) / 1e6, q6k_mib(q6k_packer.reserved_bytes()),
                     q6k_mib(q6k_packer.placed_bytes()), q6k_mib(q6k_packer.planned_bytes()));
        std::fflush(stderr);
      }
      return std::pair{spot.arena, spot.offset};
    }
    const std::uint64_t smaller = q6k_packer.retry_bytes(size, bytes);
    if (made.error().code != Errc::OutOfMemory || smaller >= size) {
      if (q6k_stats_enabled()) {
        std::fprintf(stderr, "[q6k] arena label=\"%s\" inner=%u refused asked_mb=%.1f last_mb=%.1f halvings=%u alloc_ms=%.3f reserved_mb=%.1f error_code=%d\n", label,
                     inner(), q6k_mib(asked), q6k_mib(size), halved, static_cast<double>(spent_ns) / 1e6, q6k_mib(q6k_packer.reserved_bytes()),
                     static_cast<int>(made.error().code));
        std::fflush(stderr);
      }
      return std::move(made).take_error();
    }
    ++halved;
    ++q6k_stats.halvings;
    size = smaller;
  }
}

std::optional<std::uint64_t> StageOps::q6k_device_ceiling_bytes(std::uint64_t total_bytes) const {
  constexpr std::uint64_t kGiB = 1ull << 30;
  if (total_bytes == 0 || total_bytes >= 20 * kGiB) return std::nullopt;
  // What the job's working set grows by after the cache has filled. The working set alone (no cache at all) peaked on the RTX 5070 Ti at 2.9 GB at 17 frames, 4.6 GB at
  // 65, 5.0 GB at 121; with this reserve the job peaked at 8.7 GB at 17 frames and 11.6 GB at 361 (19,136 stage-2 tokens; the board read 12.2 GB), under the card's
  // 13.4 GB cap.
  std::uint64_t growth = 5 * kGiB;  // kQ6kJobGrowth
  if (const char* text = std::getenv("ZETHUS_Q6K_JOB_GROWTH_MB"); text != nullptr && *text != '\0') growth = std::strtoull(text, nullptr, 10) << 20;
  const std::uint64_t cap = std::min(total_bytes > 2 * kGiB ? total_bytes - 2 * kGiB : 0, static_cast<std::uint64_t>(0.85 * static_cast<double>(total_bytes)));
  return cap > growth ? cap - growth : 0;
}

void StageOps::q6k_cache_project(std::uint32_t blocks) { q6k_packer.project(blocks); }

void StageOps::q6k_cache_report(const char* stage) {
  if (!q6k_stats_enabled() || q6k_cache.empty()) return;
  const std::uint64_t placed = q6k_packer.placed_bytes();
  if (placed == q6k_stats.reported_placed) return;
  q6k_stats.reported_placed = placed;
  std::fprintf(stderr,
               "[q6k] stage=\"%s\" label=\"%s\" inner=%u entries=%zu arenas=%zu arena_cfg_mb=%.0f reserved_mb=%.1f placed_mb=%.1f slack_mb=%.1f planned_mb=%.1f "
               "cache_used_mb=%.1f budget_mb=%.1f asks=%u halvings=%u alloc_ms=%.3f\n",
               stage, label, inner(), q6k_cache.size(), q6k_packer.arena_count(), q6k_mib(q6k_packer.config().arena_bytes), q6k_mib(q6k_packer.reserved_bytes()),
               q6k_mib(placed), q6k_mib(q6k_packer.slack_bytes()), q6k_mib(q6k_packer.planned_bytes()), q6k_mib(q6k_cache_used), q6k_mib(q6k_cache_budget_bytes()),
               q6k_stats.asks, q6k_stats.halvings, static_cast<double>(q6k_stats.allocate_ns) / 1e6);
  std::fflush(stderr);
}

void StageOps::q6k_cache_release() {
  q6k_cache.clear();
  q6k_slabs.clear();  // each arena is one buffer: its free is the device's, and the Z-299 packer made them few
  q6k_cache_used = 0;
  q6k_packer = Q6kPacker();
  q6k_packer_ready = false;  // the next placement configures it again, from the environment, as the first one did
  q6k_stats.reported_placed = ~std::uint64_t{0};
}

Result<BufferRef> StageOps::q6k_cache_stage(std::span<const std::byte> blocks) {
  if (const std::optional<std::size_t> hit = q6k_cache_find(blocks)) return q6k_cache_ref(*hit);
  const std::uint64_t budget = q6k_cache_budget_bytes();
  if (blocks.size() > budget - std::min(q6k_cache_used, budget)) return BufferRef{};
  Result<std::pair<std::size_t, std::uint64_t>> place = q6k_cache_place(blocks.size());
  if (!place) return std::move(place).take_error();
  const auto [slab, offset] = place.value();
  if (slab == kQ6kNoRoom) return BufferRef{};  // the card's own ceiling: staged through the scratch
  if (Status s = ctx->upload(q6k_slabs[slab], offset, blocks); !s.ok()) return std::move(s).take_error();
  q6k_cache.push_back(Q6kCacheEntry{blocks.data(), blocks.size(), slab, offset});
  q6k_cache_used += blocks.size();
  return q6k_cache_ref(q6k_cache.size() - 1);
}

Result<std::optional<std::size_t>> StageOps::q6k_cache_stage_index(std::span<const std::byte> blocks, bool allow_find) {
  if (allow_find) {
    if (const std::optional<std::size_t> hit = q6k_cache_find(blocks)) return hit;
  }
  const std::uint64_t budget = q6k_cache_budget_bytes();
  if (blocks.size() > budget - std::min(q6k_cache_used, budget)) return std::optional<std::size_t>{};
  Result<std::pair<std::size_t, std::uint64_t>> place = q6k_cache_place(blocks.size());
  if (!place) return std::move(place).take_error();
  const auto [slab, offset] = place.value();
  if (slab == kQ6kNoRoom) return std::optional<std::size_t>{};  // the card's own ceiling: staged through the scratch
  if (Status s = ctx->upload(q6k_slabs[slab], offset, blocks); !s.ok()) return std::move(s).take_error();
  q6k_cache.push_back(Q6kCacheEntry{blocks.data(), blocks.size(), slab, offset});
  q6k_cache_used += blocks.size();
  return std::optional<std::size_t>{q6k_cache.size() - 1};
}

Result<std::optional<std::size_t>> StageOps::q6k_cache_stage_async(std::span<const std::byte> blocks, std::uint64_t after_mark) {
  if (const std::optional<std::size_t> hit = q6k_cache_find(blocks)) return hit;
  const std::uint64_t budget = q6k_cache_budget_bytes();
  if (blocks.size() > budget - std::min(q6k_cache_used, budget)) return std::optional<std::size_t>{};
  Result<std::pair<std::size_t, std::uint64_t>> place = q6k_cache_place(blocks.size());
  if (!place) return std::move(place).take_error();
  const auto [slab, offset] = place.value();
  if (slab == kQ6kNoRoom) return std::optional<std::size_t>{};  // the card's own ceiling: staged through the scratch
  if (Status s = ctx->upload_async(q6k_slabs[slab], offset, blocks, after_mark); !s.ok()) return std::move(s).take_error();
  q6k_cache.push_back(Q6kCacheEntry{blocks.data(), blocks.size(), slab, offset});
  q6k_cache_used += blocks.size();
  return std::optional<std::size_t>{q6k_cache.size() - 1};
}

Status StageOps::refill_blockquant_layer(LinearDevice& device, const std::string& what, const BlockQuantLinear& w, std::uint32_t want_out,
                                         std::uint32_t want_in) {
  if (q6k_decode == DeviceDecode::No) {
    return make_error(Errc::Unsupported, "the backend has no DEQUANT_Q6_K for this stage's activation type");
  }
  if (Status s = check_blockquant_shape(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, 0, !w.bias.empty()); !s.ok()) return s;
  device.fp4.active = false;  // written another way: the layer's product reads `weight` (ABI 1.19)
  device.weight_cache.reset();  // the layer's rows are written into its own buffer from here on
  device.wscale_cache.reset();
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };

  // The blocks decode from the resident cache where they sit in it (or fit into it now); the rest ride in the same
  // scratch the int8 rows use, grown to the largest layer seen.
  Result<BufferRef> resident = q6k_cache_stage(w.blocks);
  if (!resident) return fail(Status(std::move(resident).take_error()));
  BufferRef staged = resident.value();
  if (staged.buffer == nullptr) {
    if (!dequant_q || dequant_q_bytes < w.blocks.size()) {
      Result<host::Buffer> grown = ctx->allocate(std::max<std::uint64_t>(w.blocks.size(), 16));
      if (!grown) return fail(Status(std::move(grown).take_error()));
      dequant_q.emplace(std::move(grown).value());
      dequant_q_bytes = w.blocks.size();
    }
    if (Status s = ctx->upload(*dequant_q, 0, w.blocks); !s.ok()) return fail(std::move(s));
    staged = BufferRef{&*dequant_q, 0};
  }

  const zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_Q6_K, act, w.out_features, w.in_features);
  if (Status ran = run_op(d, {staged, {&device.weight, 0}}); !ran.ok()) {
    if (q6k_decode == DeviceDecode::Unknown && ran.error().code == Errc::Unsupported) q6k_decode = DeviceDecode::No;
    return fail(std::move(ran));
  }
  q6k_decode = DeviceDecode::Yes;

  if (device.bias) {
    if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
    if (device.bias_act) {
      if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
    }
  }
  return {};
}

// The checks an NVFP4 layer passes before it goes to the device: the shape the stage needs, the byte counts of the codes and the block scales, the
// bias. An NVFP4 layer has no rotation, so the group is 0.
static Status check_nvfp4_shape(const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  const std::uint64_t packed_bytes = static_cast<std::uint64_t>(w.out_features) * (w.in_features / 2);
  const std::uint64_t scale_bytes = nvfp4::scale_storage_bytes(w.out_features, w.in_features);
  if (w.in_features % nvfp4::kGroup != 0 || w.packed.size() != packed_bytes || w.scales.size() != scale_bytes) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu packed bytes and %llu block-scale bytes for [%u, %u], expected %llu and %llu",
                                                  what.c_str(), static_cast<unsigned long long>(w.packed.size()),
                                                  static_cast<unsigned long long>(w.scales.size()), w.out_features, w.in_features,
                                                  static_cast<unsigned long long>(packed_bytes), static_cast<unsigned long long>(scale_bytes)));
  }
  if (!w.bias.empty() && w.bias.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.bias.size()), w.out_features));
  }
  return {};
}

Status StageOps::refill_nvfp4_layer(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out,
                                    std::uint32_t want_in, bool as_fp4) {
  if (as_fp4) return refill_nvfp4_fp4(device, what, w, want_out, want_in);
  if (nvfp4_decode == DeviceDecode::No) {
    return make_error(Errc::Unsupported, "the backend has no DEQUANT_NVFP4 for this stage's activation type");
  }
  if (Status s = check_nvfp4_shape(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, 0, !w.bias.empty()); !s.ok()) return s;
  device.fp4.active = false;  // written another way: the layer's product reads `weight` (ABI 1.19)
  device.weight_cache.reset();  // the layer's rows are written into its own buffer from here on
  device.wscale_cache.reset();
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };

  // The codes and the block scales decode from the resident cache where they sit in it (or fit into it now: the cache is the one the Q6_K path
  // introduced, with the same budget, the same ceiling for a card too small to hold the model beside a job's working set, and the same
  // ZETHUS_Q6K_CACHE_MB=0 to turn it off), so a layer that stays resident is not copied over the bus again at the next step. What does not fit goes
  // through the two scratches, which hold the largest layer so far (the int8 path's, shared: a byte is a byte): a bigger layer replaces them.
  const auto stage = [&](std::span<const std::byte> bytes, std::optional<host::Buffer>& scratch, std::uint64_t& scratch_bytes) -> Result<BufferRef> {
    Result<BufferRef> resident = w4a8_cache_enabled() ? q6k_cache_stage(bytes) : Result<BufferRef>(BufferRef{});
    if (!resident) return std::move(resident).take_error();
    if (resident.value().buffer != nullptr) return resident.value();
    if (!scratch || scratch_bytes < bytes.size()) {
      Result<host::Buffer> grown = ctx->allocate(std::max<std::uint64_t>(bytes.size(), 16));
      if (!grown) return std::move(grown).take_error();
      scratch.emplace(std::move(grown).value());
      scratch_bytes = bytes.size();
    }
    if (Status s = ctx->upload(*scratch, 0, bytes); !s.ok()) return std::move(s).take_error();
    return BufferRef{&*scratch, 0};
  };
  Result<BufferRef> codes = stage(std::as_bytes(w.packed), dequant_q, dequant_q_bytes);
  if (!codes) return fail(Status(std::move(codes).take_error()));
  Result<BufferRef> block_scales = stage(std::as_bytes(w.scales), dequant_scale, dequant_scale_bytes);
  if (!block_scales) return fail(Status(std::move(block_scales).take_error()));

  zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_NVFP4, act, w.out_features, w.in_features);
  d.scalar = static_cast<double>(w.tensor_scale);
  if (Status ran = run_op(d, {codes.value(), block_scales.value(), {&device.weight, 0}}); !ran.ok()) {
    if (nvfp4_decode == DeviceDecode::Unknown && ran.error().code == Errc::Unsupported) nvfp4_decode = DeviceDecode::No;
    return fail(std::move(ran));
  }
  nvfp4_decode = DeviceDecode::Yes;

  if (device.bias) {
    if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
    if (device.bias_act) {
      if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
    }
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------ W4A8 layers (ABI 1.20)

Status StageOps::check_w4a8_layer(const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in) const {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features, w.in_features, want_out, want_in));
  }
  const std::uint64_t packed_bytes = static_cast<std::uint64_t>(w.out_features) * (w.in_features / 2);
  const std::uint64_t scale_bytes = static_cast<std::uint64_t>(w.out_features) * (w.in_features / w4a8::kGroup);
  if (w.in_features % w4a8::kGroup != 0 || w.packed.size() != packed_bytes || w.scales.size() != scale_bytes) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu index bytes and %llu group-scale bytes for [%u, %u], expected %llu and %llu", what.c_str(),
                                                  static_cast<unsigned long long>(w.packed.size()), static_cast<unsigned long long>(w.scales.size()), w.out_features,
                                                  w.in_features, static_cast<unsigned long long>(packed_bytes), static_cast<unsigned long long>(scale_bytes)));
  }
  if (w.codebook.size() != w4a8::kCodebookSize || w.channel_scale.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu codebook entries and %llu row scales, expected %u and %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.codebook.size()), static_cast<unsigned long long>(w.channel_scale.size()),
                                                  w4a8::kCodebookSize, w.out_features));
  }
  if (!w.bias.empty()) {
    if (!int8_bias_allowed) {
      return make_error(Errc::Unsupported, strf("%s has a bias, and a W8A8 layer has none unless the block was made to add it (BlockOptions::int8_bias)", what.c_str()));
    }
    if (w.bias.size() != w.out_features) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(), static_cast<unsigned long long>(w.bias.size()), w.out_features));
    }
  }
  if (w.rotation_group != 0 && w.rotation_group != 256) {
    return make_error(Errc::Unsupported, strf("%s has ConvRot group %u, the W8A8 operations are identity (0) or 256", what.c_str(), w.rotation_group));
  }
  if (w.rotation_group == 256 && w.in_features % w.rotation_group != 0) {
    return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(), w.in_features, w.rotation_group));
  }
  return {};
}

Status StageOps::form_w4a8_rows(const W4a8Linear& w, const host::Buffer& rows) {
  if (w4a8_decode != DeviceDecode::No) {
    // The indices and the group scales decode from the resident cache where they sit in it (or fit into it now: the cache of the Q6_K and NVFP4 paths, with the same budget);
    // what does not fit goes through the two scratches, which hold the largest layer so far.
    const auto stage = [&](std::span<const std::byte> bytes, std::optional<host::Buffer>& scratch, std::uint64_t& scratch_bytes) -> Result<BufferRef> {
      Result<BufferRef> resident = q6k_cache_stage(bytes);
      if (!resident) return std::move(resident).take_error();
      if (resident.value().buffer != nullptr) return resident.value();
      if (!scratch || scratch_bytes < bytes.size()) {
        Result<host::Buffer> grown = ctx->allocate(std::max<std::uint64_t>(bytes.size(), 16));
        if (!grown) return std::move(grown).take_error();
        scratch.emplace(std::move(grown).value());
        scratch_bytes = bytes.size();
      }
      if (Status s = ctx->upload(*scratch, 0, bytes); !s.ok()) return std::move(s).take_error();
      return BufferRef{&*scratch, 0};
    };
    Result<BufferRef> codes = stage(std::as_bytes(w.packed), dequant_q, dequant_q_bytes);
    if (!codes) return Status(std::move(codes).take_error());
    Result<BufferRef> group_scales = stage(std::as_bytes(w.scales), dequant_scale, dequant_scale_bytes);
    if (!group_scales) return Status(std::move(group_scales).take_error());
    if (!w4a8_book) {
      Result<host::Buffer> made = ctx->allocate(std::max<std::uint64_t>(w4a8::kCodebookSize * kAuxBytes, 16));
      if (!made) return Status(std::move(made).take_error());
      w4a8_book.emplace(std::move(made).value());
    }
    if (Status s = ctx->upload(*w4a8_book, 0, std::as_bytes(std::span<const float>(w.codebook))); !s.ok()) return s;
    zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_W4A8, DType::I8, w.out_features, w.in_features);
    d.aux_dtype = code(kAux);
    Status ran = run_op(d, {codes.value(), group_scales.value(), {&*w4a8_book, 0}, {&rows, 0}});
    if (ran.ok()) {
      w4a8_decode = DeviceDecode::Yes;
      return {};
    }
    if (ran.error().code != Errc::Unsupported) return ran;
    // declined (nothing written): the host decode below forms the same bytes
    if (w4a8_decode == DeviceDecode::Unknown) w4a8_decode = DeviceDecode::No;
  }
  w4a8::Layer layer;
  layer.out_features = w.out_features;
  layer.in_features = w.in_features;
  layer.packed = w.packed;
  layer.scales = w.scales;
  layer.codebook = w.codebook;
  std::vector<std::int8_t> decoded(static_cast<std::size_t>(w.out_features) * w.in_features);
  if (Status s = w4a8::decode_rows(layer, 0, w.out_features, decoded.data()); !s.ok()) return s;
  return ctx->upload(rows, 0, std::as_bytes(std::span<const std::int8_t>(decoded)));
}

Result<LinearDevice> StageOps::upload_w4a8_layer(const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (Status s = check_w4a8_layer(what, w, want_out, want_in); !s.ok()) return std::move(s).take_error();
  const auto fail = [&what](Error e) {
    e.message = what + ": " + e.message;
    return e;
  };
  Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(static_cast<std::uint64_t>(w.out_features) * w.in_features, 16));
  if (!weight) return fail(std::move(weight).take_error());
  Result<host::Buffer> scales = ctx->allocate(std::max<std::uint64_t>(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, 16));
  if (!scales) return fail(std::move(scales).take_error());
  if (Status s = ctx->upload(scales.value(), 0, std::as_bytes(std::span<const float>(w.channel_scale))); !s.ok()) return fail(std::move(s).take_error());
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, w.out_features, w.in_features, w.rotation_group};
  device.wscale.emplace(std::move(scales).value());
  device.int8 = true;
  device.w4a8 = true;
  if (Status s = attach_bias(device, what, w.bias); !s.ok()) return std::move(s).take_error();
  if (Status s = form_w4a8_rows(w, device.weight); !s.ok()) return fail(std::move(s).take_error());
  return device;
}

Status StageOps::refill_w4a8_layer(LinearDevice& device, const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (Status s = check_w4a8_layer(what, w, want_out, want_in); !s.ok()) return s;
  device.weight_cache.reset();  // the rows are formed into the layer's own buffer from here on
  device.wscale_cache.reset();
  if (!device.int8 || !device.wscale || device.out != w.out_features || device.in != w.in_features || device.group != w.rotation_group) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u] with ConvRot group %u, the W8A8 buffers it replaces hold [%u, %u] with group %u%s", what.c_str(),
                                                  w.out_features, w.in_features, w.rotation_group, device.out, device.in, device.group,
                                                  device.int8 ? "" : " (the layer is not a W8A8 layer)"));
  }
  if (w.bias.empty() == device.bias.has_value()) {
    return make_error(Errc::InvalidArgument, strf("%s %s, the layer it replaces %s", what.c_str(), w.bias.empty() ? "has no bias" : "has a bias",
                                                  device.bias.has_value() ? "has one" : "has none"));
  }
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  if (Status s = ctx->upload(*device.wscale, 0, std::as_bytes(std::span<const float>(w.channel_scale))); !s.ok()) return fail(std::move(s));
  if (Status s = form_w4a8_rows(w, device.weight); !s.ok()) return fail(std::move(s));
  device.w4a8 = true;
  if (device.bias) {
    if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
    if (device.bias_act) {
      if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
    }
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------ the 4-bit product (ABI 1.19)

Status StageOps::probe_fp4() {
  if (fp4_support != Fp4Support::Unknown) return {};
  fp4_support = Fp4Support::No;
  if (act != DType::BF16 && act != DType::F32) return {};

  // A product of 16 x 64 x 16, the smallest shape the units take, on zeroed scratch (an all-zero activation and weight quantize and multiply to zeros, and
  // no scale byte is a NaN). What is asked is what the backend accepts; the conformance suites hold what it computes.
  constexpr std::uint64_t kRows = 16, kIn = 64, kOut = 16;
  const auto make = [this](std::uint64_t bytes) -> Result<host::Buffer> {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(bytes, 16));
    if (!buffer) return buffer;
    const std::vector<std::byte> zeros(static_cast<std::size_t>(std::max<std::uint64_t>(bytes, 16)));
    if (Status s = ctx->upload(buffer.value(), 0, zeros); !s.ok()) return std::move(s).take_error();
    return buffer;
  };
  Result<host::Buffer> x = make(kRows * kIn * act_bytes()), xq = make(kRows * kIn / 2), xs = make(fp4_scale_bytes(kRows, kIn)), alpha = make(16),
                       w = make(kOut * kIn / 2), ws = make(fp4_scale_bytes(kOut, kIn)), out = make(kRows * kOut * act_bytes());
  for (const Result<host::Buffer>* buffer : {&x, &xq, &xs, &alpha, &w, &ws, &out}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }
  zethus_op_desc quant = op_desc(ZETHUS_OP_QUANT_NVFP4, act, kRows, kIn);
  quant.scalar = 1.0;
  if (run_op(quant, {{&x.value(), 0}, {&xq.value(), 0}, {&xs.value(), 0}, {&alpha.value(), 0}}).ok()) {
    zethus_op_desc product = op_desc(ZETHUS_OP_GEMM_NVFP4, act, kRows, kIn);
    product.heads = static_cast<std::uint32_t>(kOut);
    if (run_op(product, {{&xq.value(), 0}, {&xs.value(), 0}, {&w.value(), 0}, {&ws.value(), 0}, {&alpha.value(), 0}, {&out.value(), 0}}).ok()) {
      fp4_support = Fp4Support::Yes;
    }
  }
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Status StageOps::ensure_fp4_act(std::uint64_t rows, std::uint64_t cols) {
  const std::uint64_t codes_need = std::max<std::uint64_t>(rows * cols / 2, 16);
  const std::uint64_t scales_need = std::max<std::uint64_t>(fp4_scale_bytes(rows, cols), 16);
  if (fp4_x_codes && fp4_x_scales && fp4_alpha && fp4_x_codes_bytes >= codes_need && fp4_x_scales_bytes >= scales_need) return {};
  // queued work may still read the buffers about to go (a run that keeps the residual stream on the device ends without a wait)
  if (fp4_x_codes || fp4_x_scales) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
  }
  fp4_x_ok = false;
  if (!fp4_x_codes || fp4_x_codes_bytes < codes_need) {
    Result<host::Buffer> buffer = ctx->allocate(codes_need);
    if (!buffer) return std::move(buffer).take_error();
    fp4_x_codes.emplace(std::move(buffer).value());
    fp4_x_codes_bytes = codes_need;
  }
  if (!fp4_x_scales || fp4_x_scales_bytes < scales_need) {
    Result<host::Buffer> buffer = ctx->allocate(scales_need);
    if (!buffer) return std::move(buffer).take_error();
    fp4_x_scales.emplace(std::move(buffer).value());
    fp4_x_scales_bytes = scales_need;
  }
  if (!fp4_alpha) {
    Result<host::Buffer> buffer = ctx->allocate(16);
    if (!buffer) return std::move(buffer).take_error();
    fp4_alpha.emplace(std::move(buffer).value());
  }
  return {};
}

Result<BufferRef> StageOps::fp4_bytes(const LinearDevice& layer, bool scales) const {
  const std::optional<std::size_t>& cached = scales ? layer.fp4.scales_cache : layer.fp4.codes_cache;
  const std::optional<host::Buffer>& own = scales ? layer.fp4.scales : layer.fp4.codes;
  if (cached) {
    if (*cached >= q6k_cache.size()) return make_error(Errc::Internal, strf("%s: an NVFP4 layer names a resident cache entry that is gone", label));
    return q6k_cache_ref(*cached);
  }
  if (own) return BufferRef{&*own, 0};
  return make_error(Errc::Internal, strf("%s: an NVFP4 layer is active and holds no %s", label, scales ? "block scales" : "codes"));
}

Status StageOps::fp4_quantize(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows) {
  if (!layer.fp4.active) return make_error(Errc::Internal, strf("%s: fp4_quantize was asked of a layer that is not kept as NVFP4 codes", label));
  if (Status s = ensure_fp4_act(rows, layer.in); !s.ok()) return s;
  zethus_op_desc d = op_desc(ZETHUS_OP_QUANT_NVFP4, act, rows, layer.in);
  d.scalar = layer.fp4.scalar;
  const Status ran = run_op(d, {input, {&*fp4_x_codes, 0}, {&*fp4_x_scales, 0}, {&*fp4_alpha, 0}});
  fp4_x_ok = ran.ok();
  // a shape the backend refuses sends the parts the other way (fp4_part); any other failure is the run's
  if (!ran.ok() && ran.error().code != Errc::Unsupported) return ran;
  return {};
}

Status StageOps::fp4_part(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0, std::uint64_t part_rows,
                          const BufferRef& dst, DType dst_type) {
  if (!layer.fp4.active) return make_error(Errc::Internal, strf("%s: fp4_part was asked of a layer that is not kept as NVFP4 codes", label));
  if (part_row0 + part_rows > layer.out || part_rows % 16 != 0 || (part_row0 != 0 && part_row0 % 128 != 0) || layer.in % 64 != 0) {
    return make_error(Errc::Internal, strf("%s: rows %llu to %llu of an NVFP4 layer of [%u, %u] are not a part the 4-bit product takes", label,
                                           static_cast<unsigned long long>(part_row0), static_cast<unsigned long long>(part_row0 + part_rows), layer.out,
                                           layer.in));
  }
  if (fp4_x_ok) {
    Result<BufferRef> codes = fp4_bytes(layer, false);
    if (!codes) return std::move(codes).take_error();
    Result<BufferRef> block_scales = fp4_bytes(layer, true);
    if (!block_scales) return std::move(block_scales).take_error();
    const std::uint64_t k = layer.in;
    zethus_op_desc d = op_desc(ZETHUS_OP_GEMM_NVFP4, dst_type, rows, k);
    d.heads = static_cast<std::uint32_t>(part_rows);
    const Status ran = run_op(d, {{&*fp4_x_codes, 0},
                                  {&*fp4_x_scales, 0},
                                  {codes.value().buffer, codes.value().offset_bytes + part_row0 * (k / 2)},
                                  {block_scales.value().buffer, block_scales.value().offset_bytes + (part_row0 / 128) * ((k + 63) / 64) * 512},
                                  {&*fp4_alpha, 0},
                                  {dst.buffer, dst.offset_bytes}});
    if (ran.ok() || ran.error().code != Errc::Unsupported) return ran;
  }
  return fp4_part_dense(layer, input, rows, part_row0, part_rows, dst, dst_type);
}

Status StageOps::fp4_part_dense(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0, std::uint64_t part_rows,
                                const BufferRef& dst, DType dst_type) {
  if (fp4_fallbacks++ == 0) {
    std::fprintf(stderr, "[nvfp4] %s: the backend refused the 4-bit product for a part of [%llu, %u] over %llu rows; those parts take DEQUANT_NVFP4 and the GEMM of the activation type\n",
                 label, static_cast<unsigned long long>(part_rows), layer.in, static_cast<unsigned long long>(rows));
    std::fflush(stderr);
  }
  Result<BufferRef> codes = fp4_bytes(layer, false);
  if (!codes) return std::move(codes).take_error();
  Result<BufferRef> block_scales = fp4_bytes(layer, true);
  if (!block_scales) return std::move(block_scales).take_error();
  const std::uint64_t k = layer.in;
  const std::uint64_t need = std::max<std::uint64_t>(part_rows * k * act_bytes(), 16);
  if (!fp4_dense || fp4_dense_bytes < need) {
    if (fp4_dense) {
      if (Status s = ctx->synchronize(); !s.ok()) return s;  // queued work may still read it
    }
    Result<host::Buffer> buffer = ctx->allocate(need);
    if (!buffer) return std::move(buffer).take_error();
    fp4_dense.emplace(std::move(buffer).value());
    fp4_dense_bytes = need;
  }
  zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_NVFP4, act, part_rows, k);
  d.scalar = layer.fp4.scalar;
  if (Status s = run_op(d, {{codes.value().buffer, codes.value().offset_bytes + part_row0 * (k / 2)},
                            {block_scales.value().buffer, block_scales.value().offset_bytes + (part_row0 / 128) * ((k + 63) / 64) * 512},
                            {&*fp4_dense, 0}});
      !s.ok()) {
    return s;
  }
  GemmShape g;
  g.m = static_cast<std::int64_t>(rows);
  g.n = static_cast<std::int64_t>(part_rows);
  g.k = static_cast<std::int64_t>(k);
  g.trans_b = true;
  g.a = g.b = act;
  g.c = dst_type;
  g.lda = g.ldb = static_cast<std::int64_t>(k);
  g.ldc = static_cast<std::int64_t>(part_rows);
  return gemm(g, input, {&*fp4_dense, 0}, dst);
}

Status StageOps::fp4_product(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, const BufferRef& dst, DType dst_type) {
  if (Status s = fp4_quantize(layer, input, rows); !s.ok()) return s;
  return fp4_part(layer, input, rows, 0, layer.out, dst, dst_type);
}

Status StageOps::refill_nvfp4_fp4(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out, std::uint32_t want_in) {
  if (fp4_support != Fp4Support::Yes) {
    return make_error(Errc::Unsupported, "the backend has no QUANT_NVFP4 and GEMM_NVFP4 for this stage's activation type");
  }
  if (!w.bias.empty() || device.bias) {
    return make_error(Errc::Unsupported, what + ": an NVFP4 layer with a bias is multiplied as a decoded weight; the 4-bit product has no place for it");
  }
  if (Status s = check_nvfp4_shape(what, w, want_out, want_in); !s.ok()) return s;
  if (!fp4_shape_ok(w.out_features, w.in_features, w.out_features)) {
    return make_error(Errc::Unsupported, strf("%s is [%u, %u], which the 4-bit product does not take (columns a multiple of 64, rows a multiple of 16)",
                                              what.c_str(), w.out_features, w.in_features));
  }
  if (Status s = check_target(device, what, w.out_features, w.in_features, 0, false); !s.ok()) return s;
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  // Each run of bytes lies in the resident cache where it is there (or fits in now: the cache the Q6_K path introduced, with its budget and its ceiling), so a
  // layer that stays resident is not copied over the bus at the next step; what does not fit goes into a buffer of the layer's own, which the product reads
  // and no later layer's staging overwrites (the layers of a block are applied after all of them were written).
  const auto stage = [&](std::span<const std::byte> bytes, std::optional<host::Buffer>& own, std::optional<std::size_t>& cached) -> Status {
    Result<BufferRef> resident = q6k_cache_stage(bytes);
    if (!resident) return Status(std::move(resident).take_error());
    if (resident.value().buffer != nullptr) {
      cached = q6k_cache_find(bytes);
      return {};
    }
    cached.reset();
    if (!own || own->size_bytes() < bytes.size()) {
      Result<host::Buffer> made = ctx->allocate(std::max<std::uint64_t>(bytes.size(), 16));
      if (!made) return Status(std::move(made).take_error());
      own.emplace(std::move(made).value());
    }
    return ctx->upload(*own, 0, bytes);
  };
  LinearDevice::Fp4& fp4 = device.fp4;
  fp4.active = false;  // not usable until both runs are in place
  if (Status s = stage(std::as_bytes(w.packed), fp4.codes, fp4.codes_cache); !s.ok()) return fail(std::move(s));
  if (Status s = stage(std::as_bytes(w.scales), fp4.scales, fp4.scales_cache); !s.ok()) return fail(std::move(s));
  fp4.scalar = static_cast<double>(w.tensor_scale);
  fp4.active = true;
  return {};
}

BlockOptions::WeightDecode StageOps::weight_decode_choice() const {
  // Where a layer is decoded: the option, else the diagnostic environment variable, else the device where it can be (read again at every
  // reload, so a test can change it between two).
  using Choice = BlockOptions::WeightDecode;
  Choice choice = options.weight_decode;
  if (choice == Choice::Auto) {
    if (const char* text = std::getenv("ZETHUS_WEIGHT_DECODE"); text != nullptr) {
      const std::string_view named(text);
      if (named == "host") choice = Choice::Host;
      if (named == "device") choice = Choice::Device;
    }
  }
  return choice;
}

Status StageOps::reload_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                              const std::function<Result<QuantizedLinear>()>& quantized,
                              const std::function<Result<EncodedLinear>()>& encoded, WeightDecodeCounts& counts) {
  using Choice = BlockOptions::WeightDecode;
  const Choice choice = weight_decode_choice();

  if (device.int8) {
    // A W8A8 layer is the checkpoint's int8 rows as they are: nothing is decoded, wherever the weight decode says the layers are decoded, and a source
    // that has no rows for it now is an error (the layer was made from rows, and its buffers hold nothing a decoded weight could replace).
    Result<QuantizedLinear> rows = quantized();
    if (!rows) {
      Error e = std::move(rows).take_error();
      e.message = what + ": the layer runs W8A8 and its source gives no int8 rows for it: " + e.message;
      return e;
    }
    if (Status s = refill_int8_layer(device, what, rows.value(), want_out, want_in); !s.ok()) return s;
    ++counts.device_layers;
    return {};
  }

  if (choice != Choice::Host) {
    // The int8 rows as the checkpoint stores them go up and DEQUANT_INT8 forms the weight on the device. Unsupported (a layer that is not
    // int8, a source with nothing but decoded values, a backend without the operation) falls through to the host decode below.
    Result<QuantizedLinear> rows = quantized();
    const bool rows_read = rows.ok();
    Status placed = rows_read ? refill_quantized_layer(device, what, rows.value(), want_out, want_in) : Status(std::move(rows).take_error());
    if (placed.ok()) {
      ++counts.device_layers;
      return {};
    }
    Error why = std::move(placed).take_error();
    if (why.code != Errc::Unsupported) {
      if (!rows_read) why.message = what + ": " + why.message;  // refill_quantized_layer names the layer itself
      return why;
    }
    if (choice == Choice::Device) {
      why.message = strf("%s cannot be decoded on the device, and the weight decode is set to the device (ZETHUS_WEIGHT_DECODE=device or "
                         "BlockOptions::weight_decode): %s",
                         what.c_str(), why.message.c_str());
      return why;
    }
  }

  Result<EncodedLinear> layer = encoded();
  if (!layer) {
    Error e = std::move(layer).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  if (Status s = refill_encoded_layer(device, what, layer.value(), want_out, want_in); !s.ok()) return s;
  ++counts.host_layers;
  return {};
}

Status StageOps::reload_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                              const std::function<Result<BlockQuantLinear>()>& blockquant,
                              const std::function<Result<QuantizedLinear>()>& quantized,
                              const std::function<Result<EncodedLinear>()>& encoded, WeightDecodeCounts& counts) {
  using Choice = BlockOptions::WeightDecode;
  const Choice choice = weight_decode_choice();

  if (choice != Choice::Host) {
    // The Q6_K blocks as the GGUF file stores them go up and DEQUANT_Q6_K forms the weight on the device. Unsupported (a
    // layer that is not Q6_K, a source with nothing but decoded values, a backend without the operation) falls through to
    // the int8 and host ways of the other reload_layer.
    Result<BlockQuantLinear> blocks = blockquant();
    const bool blocks_read = blocks.ok();
    Status placed = blocks_read ? refill_blockquant_layer(device, what, blocks.value(), want_out, want_in)
                                : Status(std::move(blocks).take_error());
    if (placed.ok()) {
      ++counts.device_layers;
      return {};
    }
    Error why = std::move(placed).take_error();
    if (why.code != Errc::Unsupported) {
      if (!blocks_read) why.message = what + ": " + why.message;  // refill_blockquant_layer names the layer itself
      return why;
    }
    if (choice == Choice::Device) {
      // The device was asked for: the int8 way below is the same choice, and its own device error names the layer if it
      // cannot be decoded either; a layer neither way can decode is reload_layer's error to give.
      return reload_layer(device, what, want_out, want_in, quantized, encoded, counts);
    }
  }

  return reload_layer(device, what, want_out, want_in, quantized, encoded, counts);
}

// ------------------------------------------------------------------------------------------------------ streaming ahead

Status StageOps::probe_device_decode() {
  if (device_decode != DeviceDecode::Unknown) return {};

  // 16 rows of 16: the width is a loop; what is asked is whether the backend takes the operation for this type. The scratch is not initialised
  // (the conformance suites hold what it computes).
  constexpr std::uint64_t kRows = 16, kCols = 16;
  const auto make = [this](std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); };
  Result<host::Buffer> q = make(kRows * kCols), scale = make(kRows * kAuxBytes), out = make(kRows * kCols * act_bytes());
  for (const Result<host::Buffer>* buffer : {&q, &scale, &out}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }
  zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_INT8, act, kRows, kCols);
  d.aux_dtype = code(kAux);
  if (Status ran = run_op(d, {{&q.value(), 0}, {&scale.value(), 0}, {&out.value(), 0}}); ran.ok()) {
    device_decode = DeviceDecode::Yes;
  } else if (ran.error().code == Errc::Unsupported) {
    device_decode = DeviceDecode::No;
  } else {
    return ran;
  }
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Result<host::Buffer> StageOps::allocate_standby(std::uint64_t bytes, BankUse use) {
  const std::uint64_t wanted = std::max<std::uint64_t>(bytes, 16);
  return standby_pool != nullptr ? standby_pool->carve(wanted, use) : ctx->allocate(wanted);
}

Status StageOps::prefetch_vector(std::optional<host::Buffer>& standby, const host::Buffer& like, DType type, std::span<const float> values,
                                 std::uint64_t after_mark) {
  if (!standby) {
    // the vectors a block swaps in (the biases, the norm weights): the block's own work reads them after the mark, so they are the slot's private pieces
    Result<host::Buffer> made = allocate_standby(like.size_bytes(), BankUse::Private);
    if (!made) return std::move(made).take_error();
    standby.emplace(std::move(made).value());
  }
  return upload_into_async(*standby, type, values, after_mark);
}

Status StageOps::probe_q6k_decode() {
  if (q6k_decode != DeviceDecode::Unknown) return {};
  Result<host::Buffer> blocks = ctx->allocate(16 * 210);
  if (!blocks) return Status(std::move(blocks).take_error());
  Result<host::Buffer> out = ctx->allocate(16 * 256 * act_bytes());
  if (!out) return Status(std::move(out).take_error());
  const zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_Q6_K, act, 16, 256);
  const Status ran = run_op(d, {{&blocks.value(), 0}, {&out.value(), 0}});
  // A probe that cannot run yet says nothing about the device: only Unsupported settles No, and only a run settles Yes.
  if (ran.ok()) {
    q6k_decode = DeviceDecode::Yes;
    return ctx->synchronize();
  }
  if (ran.error().code == Errc::Unsupported) q6k_decode = DeviceDecode::No;
  return {};
}

Status StageOps::prefetch_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                                const std::function<Result<BlockQuantLinear>()>& blockquant,
                                const std::function<Result<QuantizedLinear>()>& quantized,
                                const std::function<Result<EncodedLinear>()>& encoded, std::uint64_t after_mark) {
  using Choice = BlockOptions::WeightDecode;
  const Choice choice = weight_decode_choice();

  if (choice != Choice::Host && q6k_decode != DeviceDecode::No) {
    // The Q6_K blocks go up as they are — 210 bytes per 256 weights, the same bytes a resident copy would hold — and
    // DEQUANT_Q6_K forms the weight at the activation.
    Result<BlockQuantLinear> blocks = blockquant();
    const bool blocks_read = blocks.ok();
    Status staged = blocks_read ? check_blockquant_shape(what, blocks.value(), want_out, want_in)
                                : Status(std::move(blocks).take_error());
    if (staged.ok() && device.group != 0) {
      staged = make_error(Errc::InvalidArgument,
                          strf("%s: the weight buffer is rotated at group %u but the layer replaces it whole", what.c_str(), device.group));
    }
    if (staged.ok()) {
      const BlockQuantLinear& w = blocks.value();
      LinearDevice::Standby& s = device.standby;
      Result<std::optional<std::size_t>> resident = q6k_cache_stage_async(w.blocks, after_mark);
      if (!resident) {
        Error e = std::move(resident).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (resident.value().has_value()) {
        // Resident (or on its way there behind the same mark): nothing else goes up, and the activation decodes
        // from the cache copy.
        s.blocks_cache = resident.value();
        s.kind = LinearDevice::Standby::Kind::BlockQuant;
        if (device.bias) {
          if (Status up = prefetch_vector(s.bias, *device.bias, kAux, w.bias, after_mark); !up.ok()) {
            Error e = std::move(up).take_error();
            e.message = what + ": " + e.message;
            return e;
          }
          if (device.bias_act) {
            if (Status up = prefetch_vector(s.bias_act, *device.bias_act, act, w.bias, after_mark); !up.ok()) {
              Error e = std::move(up).take_error();
              e.message = what + ": " + e.message;
              return e;
            }
          }
        }
        return {};
      }
      s.blocks_cache.reset();
      if (!s.blocks || s.blocks->size_bytes() < w.blocks.size()) {
        Result<host::Buffer> made = allocate_standby(w.blocks.size(), BankUse::Private);  // the bank does not keep a Q6_K layer: gone with its slot
        if (!made) {
          Error e = std::move(made).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
        s.blocks.emplace(std::move(made).value());
      }
      if (Status up = ctx->upload_async(*s.blocks, 0, w.blocks, after_mark); !up.ok()) {
        Error e = std::move(up).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      s.kind = LinearDevice::Standby::Kind::BlockQuant;
      if (device.bias) {
        if (Status up = prefetch_vector(s.bias, *device.bias, kAux, w.bias, after_mark); !up.ok()) {
          Error e = std::move(up).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
        if (device.bias_act) {
          if (Status up = prefetch_vector(s.bias_act, *device.bias_act, act, w.bias, after_mark); !up.ok()) {
            Error e = std::move(up).take_error();
            e.message = what + ": " + e.message;
            return e;
          }
        }
      }
      return {};
    }
    Error why = std::move(staged).take_error();
    if (why.code != Errc::Unsupported) {
      if (!blocks_read) why.message = what + ": " + why.message;  // check_blockquant_shape names the layer itself
      return why;
    }
    // Nothing to stage this way (a layer that is not Q6_K, a source with nothing but decoded values): the int8 and
    // encoded ways below.
  }

  return prefetch_layer(device, what, want_out, want_in, quantized, encoded, after_mark);
}

Status StageOps::prefetch_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                               const std::function<Result<QuantizedLinear>()>& quantized,
                               const std::function<Result<EncodedLinear>()>& encoded, std::uint64_t after_mark) {
  using Choice = BlockOptions::WeightDecode;
  const Choice choice = weight_decode_choice();
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  // the biases go the same way whichever way the weight does
  const auto queue_biases = [&](const std::vector<float>& bias) -> Status {
    if (!device.bias) return {};
    if (Status s = prefetch_vector(device.standby.bias, *device.bias, kAux, bias, after_mark); !s.ok()) return s;
    if (device.bias_act) return prefetch_vector(device.standby.bias_act, *device.bias_act, act, bias, after_mark);
    return {};
  };

  if (device.int8) {
    // A W8A8 layer waits as the int8 rows and the scales its product reads: the activation swaps them in, nothing is decoded (so the rows are a private
    // piece of a bank slot, read by the block's own work after the mark, not shared pieces read once by a DEQUANT). The source must still have rows.
    Result<QuantizedLinear> rows = quantized();
    if (!rows) {
      Error e = std::move(rows).take_error();
      e.message = what + ": the layer runs W8A8 and its source gives no int8 rows for it: " + e.message;
      return e;
    }
    const QuantizedLinear& w = rows.value();
    if (Status s = check_int8_layer(what, w, want_out, want_in); !s.ok()) return s;
    if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, !w.bias.empty()); !s.ok()) return s;
    LinearDevice::Standby& standby = device.standby;
    if (!standby.weight) {
      Result<host::Buffer> made = allocate_standby(w.q.size(), BankUse::Private);
      if (!made) return fail(Status(std::move(made).take_error()));
      standby.weight.emplace(std::move(made).value());
    }
    if (!standby.scale) {
      Result<host::Buffer> made = allocate_standby(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, BankUse::Private);
      if (!made) return fail(Status(std::move(made).take_error()));
      standby.scale.emplace(std::move(made).value());
    }
    if (Status s = ctx->upload_async(*standby.weight, 0, std::as_bytes(w.q), after_mark); !s.ok()) return fail(std::move(s));
    if (Status s = ctx->upload_async(*standby.scale, 0, std::as_bytes(std::span<const float>(w.scale)), after_mark); !s.ok()) return fail(std::move(s));
    if (Status s = queue_biases(w.bias); !s.ok()) return fail(std::move(s));
    standby.kind = LinearDevice::Standby::Kind::Int8;
    return {};
  }

  if (choice != Choice::Host && device_decode != DeviceDecode::No) {
    // The int8 rows as the checkpoint stores them: they go up as they are and the activation forms the weight on the device. Unsupported (a layer
    // that is not int8, a source with nothing but decoded values) falls through to the weight itself below.
    Result<QuantizedLinear> rows = quantized();
    if (rows.ok()) {
      const QuantizedLinear& w = rows.value();
      if (Status s = check_quantized_shape(what, w, want_out, want_in); !s.ok()) return s;
      if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, !w.bias.empty()); !s.ok()) return s;
      LinearDevice::Standby& standby = device.standby;
      if (!standby.q) {
        // the int8 rows and their scales are read once, by the DEQUANT_INT8 the activation queues before the mark: shared pieces
        Result<host::Buffer> made = allocate_standby(w.q.size(), BankUse::Shared);
        if (!made) return fail(Status(std::move(made).take_error()));
        standby.q.emplace(std::move(made).value());
      }
      if (!standby.scale) {
        Result<host::Buffer> made = allocate_standby(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, BankUse::Shared);
        if (!made) return fail(Status(std::move(made).take_error()));
        standby.scale.emplace(std::move(made).value());
      }
      if (Status s = ctx->upload_async(*standby.q, 0, std::as_bytes(w.q), after_mark); !s.ok()) return fail(std::move(s));
      if (Status s = ctx->upload_async(*standby.scale, 0, std::as_bytes(std::span<const float>(w.scale)), after_mark); !s.ok()) {
        return fail(std::move(s));
      }
      if (Status s = queue_biases(w.bias); !s.ok()) return fail(std::move(s));
      standby.kind = LinearDevice::Standby::Kind::Quantized;
      return {};
    }
    Error why = std::move(rows).take_error();
    if (why.code != Errc::Unsupported) {
      why.message = what + ": " + why.message;
      return why;
    }
    if (choice == Choice::Device) {
      why.message = strf("%s cannot be decoded on the device, and the weight decode is set to the device (ZETHUS_WEIGHT_DECODE=device or "
                         "BlockOptions::weight_decode): %s",
                         what.c_str(), why.message.c_str());
      return why;
    }
  }

  // The weight as it is to be held (a float layer of the checkpoint, which goes up from the mapping, or the host's decode): into a buffer of
  // the layer's own size, which the activation swaps with the layer's.
  Result<EncodedLinear> layer = encoded();
  if (!layer) {
    Error e = std::move(layer).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  const EncodedLinear& w = layer.value();
  if (Status s = check_encoded_layer(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, !w.bias.empty()); !s.ok()) return s;
  LinearDevice::Standby& standby = device.standby;
  if (!standby.weight) {
    // an encoded weight is swapped into the layer by the activation and read by the block's own work: a private piece
    Result<host::Buffer> made = allocate_standby(device.weight.size_bytes(), BankUse::Private);
    if (!made) return fail(Status(std::move(made).take_error()));
    standby.weight.emplace(std::move(made).value());
  }
  if (Status s = ctx->upload_async(*standby.weight, 0, w.weight_data(), after_mark); !s.ok()) return fail(std::move(s));
  if (Status s = queue_biases(w.bias); !s.ok()) return fail(std::move(s));
  standby.kind = LinearDevice::Standby::Kind::Encoded;
  return {};
}

Status StageOps::prefetch_nvfp4_layer(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out,
                                      std::uint32_t want_in, std::uint64_t after_mark, bool as_fp4, std::optional<std::uint64_t> arena_mark) {
  if (as_fp4) {
    if (fp4_support != Fp4Support::Yes) {
      return make_error(Errc::Unsupported, "the backend has no QUANT_NVFP4 and GEMM_NVFP4 for this stage's activation type");
    }
    if (!fp4_shape_ok(w.out_features, w.in_features, w.out_features)) {
      return make_error(Errc::Unsupported, strf("%s is [%u, %u], which the 4-bit product does not take (columns a multiple of 64, rows a multiple of 16)",
                                                what.c_str(), w.out_features, w.in_features));
    }
  } else if (nvfp4_decode == DeviceDecode::No) {
    return make_error(Errc::Unsupported, "the backend has no DEQUANT_NVFP4 for this stage's activation type");
  }
  if (!w.bias.empty() || device.bias) {
    return make_error(Errc::Unsupported, what + ": an NVFP4 layer with a bias is reloaded in place; it is not streamed ahead");
  }
  if (Status s = check_nvfp4_shape(what, w, want_out, want_in); !s.ok()) return s;
  if (Status s = check_target(device, what, w.out_features, w.in_features, 0, false); !s.ok()) return s;
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  LinearDevice::Standby& standby = device.standby;

  // One of the two byte runs: into the resident cache where it fits (the upload rides behind the same mark, and a run already there costs nothing),
  // else into the standby buffer of the layer, which the first prefetch makes and a larger layer replaces. The buffer is read by the DEQUANT_NVFP4
  // of the activation, so the mark the caller gives is the one taken after that activation (see the declaration).
  const auto stage = [&](std::span<const std::byte> bytes, std::optional<host::Buffer>& buffer, std::optional<std::size_t>& cached) -> Status {
    Result<std::optional<std::size_t>> resident = q6k_cache_stage_async(bytes, arena_mark.value_or(after_mark));
    if (!resident) return Status(std::move(resident).take_error());
    if (resident.value().has_value()) {
      cached = resident.value();
      return {};
    }
    cached.reset();
    if (!buffer || buffer->size_bytes() < bytes.size()) {
      Result<host::Buffer> made = allocate_standby(bytes.size(), BankUse::Private);
      if (!made) return Status(std::move(made).take_error());
      buffer.emplace(std::move(made).value());
    }
    return ctx->upload_async(*buffer, 0, bytes, after_mark);
  };
  if (Status s = stage(std::as_bytes(w.packed), standby.nvfp4_codes, standby.nvfp4_codes_cache); !s.ok()) return fail(std::move(s));
  if (Status s = stage(std::as_bytes(w.scales), standby.nvfp4_scales, standby.nvfp4_scales_cache); !s.ok()) return fail(std::move(s));
  standby.nvfp4_scalar = static_cast<double>(w.tensor_scale);
  standby.nvfp4_fp4 = as_fp4;
  standby.kind = LinearDevice::Standby::Kind::Nvfp4;
  return {};
}

Status StageOps::prefetch_w4a8_layer(LinearDevice& device, const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in,
                                     std::uint64_t after_mark) {
  if (w4a8_decode == DeviceDecode::No) {
    return make_error(Errc::Unsupported, "the backend has no DEQUANT_W4A8");
  }
  if (!w.bias.empty() || device.bias) {
    return make_error(Errc::Unsupported, what + ": a W4A8 layer with a bias is reloaded in place; it is not streamed ahead");
  }
  if (Status s = check_w4a8_layer(what, w, want_out, want_in); !s.ok()) return s;
  if (!device.int8 || !device.wscale) {
    return make_error(Errc::InvalidArgument, what + ": the layer it replaces is not a W8A8 layer");
  }
  if (Status s = check_target(device, what, w.out_features, w.in_features, w.rotation_group, false); !s.ok()) return s;
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  LinearDevice::Standby& standby = device.standby;

  // The two large byte runs: into the resident cache where they fit (a run already there costs nothing), else into the layer's standby buffers, which the first prefetch makes and
  // a larger layer replaces. They are read by the DEQUANT_W4A8 of the activation, so the mark the caller gives is the one taken after that activation.
  const auto stage = [&](std::span<const std::byte> bytes, std::optional<host::Buffer>& buffer, std::optional<std::size_t>& cached) -> Status {
    Result<std::optional<std::size_t>> resident =
        w4a8_cache_enabled() ? q6k_cache_stage_async(bytes, after_mark) : Result<std::optional<std::size_t>>(std::optional<std::size_t>{});
    if (!resident) return Status(std::move(resident).take_error());
    if (resident.value().has_value()) {
      cached = resident.value();
      return {};
    }
    cached.reset();
    if (!buffer || buffer->size_bytes() < bytes.size()) {
      Result<host::Buffer> made = allocate_standby(bytes.size(), BankUse::Private);
      if (!made) return Status(std::move(made).take_error());
      buffer.emplace(std::move(made).value());
    }
    return ctx->upload_async(*buffer, 0, bytes, after_mark);
  };
  if (Status s = stage(std::as_bytes(w.packed), standby.w4a8_codes, standby.w4a8_codes_cache); !s.ok()) return fail(std::move(s));
  if (Status s = stage(std::as_bytes(w.scales), standby.w4a8_scales, standby.w4a8_scales_cache); !s.ok()) return fail(std::move(s));
  if (!standby.w4a8_book) {
    Result<host::Buffer> made = allocate_standby(std::max<std::uint64_t>(w4a8::kCodebookSize * kAuxBytes, 16), BankUse::Private);
    if (!made) return fail(Status(std::move(made).take_error()));
    standby.w4a8_book.emplace(std::move(made).value());
  }
  if (!standby.scale) {
    Result<host::Buffer> made = allocate_standby(std::max<std::uint64_t>(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, 16), BankUse::Private);
    if (!made) return fail(Status(std::move(made).take_error()));
    standby.scale.emplace(std::move(made).value());
  }
  if (Status s = ctx->upload_async(*standby.w4a8_book, 0, std::as_bytes(std::span<const float>(w.codebook)), after_mark); !s.ok()) return fail(std::move(s));
  if (Status s = ctx->upload_async(*standby.scale, 0, std::as_bytes(std::span<const float>(w.channel_scale)), after_mark); !s.ok()) return fail(std::move(s));
  standby.kind = LinearDevice::Standby::Kind::W4a8;
  return {};
}

Status StageOps::activate_layer(LinearDevice& device, const std::string& what, WeightDecodeCounts& counts, bool keep) {
  LinearDevice::Standby& standby = device.standby;
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  if (keep && standby.kind == LinearDevice::Standby::Kind::BlockQuant) {
    return make_error(Errc::Internal, what + ": a layer waiting as Q6_K blocks cannot be kept by the resident bank");
  }
  if (keep && standby.kind == LinearDevice::Standby::Kind::Nvfp4) {
    return make_error(Errc::Internal, what + ": a layer waiting as NVFP4 codes cannot be kept by the resident bank");
  }
  if (keep && standby.kind == LinearDevice::Standby::Kind::W4a8) {
    return make_error(Errc::Internal, what + ": a layer waiting as W4A8 indices cannot be kept by the resident bank");
  }
  device.fp4.active = false;  // whatever the layer was, the set that follows is applied through `weight` unless it is NVFP4 codes kept for the 4-bit product
  // whatever the layer read before, the set that follows decides anew: only the Int8 standby that names resident-cache
  // entries (below) leaves the layer reading the cache
  device.weight_cache.reset();
  device.wscale_cache.reset();
  switch (standby.kind) {
    case LinearDevice::Standby::Kind::None:
      return make_error(Errc::Internal, what + ": the layer was activated and nothing had been prefetched into it");
    case LinearDevice::Standby::Kind::Quantized: {
      zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_INT8, act, device.out, device.in);
      d.aux_dtype = code(kAux);
      if (Status ran = run_op(d, {{&*standby.q, 0}, {&*standby.scale, 0}, {&device.weight, 0}}); !ran.ok()) return fail(std::move(ran));
      device_decode = DeviceDecode::Yes;
      ++counts.device_layers;
      break;
    }
    case LinearDevice::Standby::Kind::BlockQuant: {
      // The standby holds the Q6_K blocks whole (or names their resident copy); the weight the layer decodes into
      // stays the dense buffer it has.
      BufferRef blocks_from{nullptr, 0};
      if (standby.blocks_cache) {
        blocks_from = q6k_cache_ref(*standby.blocks_cache);
      } else if (standby.blocks) {
        blocks_from = BufferRef{&*standby.blocks, 0};
      }
      if (blocks_from.buffer == nullptr) {
        return make_error(Errc::Internal, what + ": the layer was activated and its standby holds no Q6_K blocks");
      }
      const zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_Q6_K, act, device.out, device.in);
      if (Status ran = run_op(d, {blocks_from, {&device.weight, 0}}); !ran.ok()) return fail(std::move(ran));
      standby.blocks_cache.reset();
      q6k_decode = DeviceDecode::Yes;
      ++counts.device_layers;
      break;
    }
    case LinearDevice::Standby::Kind::Nvfp4: {
      if (standby.nvfp4_fp4) {
        // Kept as codes for the 4-bit product: nothing is decoded, the standby's buffers (or the cache entries that name them) become the layer's, and the
        // layer's own go to the standby, to be filled by the prefetch after next once the run that reads them is over (the caller's mark).
        if ((!standby.nvfp4_codes && !standby.nvfp4_codes_cache) || (!standby.nvfp4_scales && !standby.nvfp4_scales_cache)) {
          return make_error(Errc::Internal, what + ": the layer was activated and its standby holds no NVFP4 codes or scales");
        }
        std::swap(device.fp4.codes, standby.nvfp4_codes);
        std::swap(device.fp4.scales, standby.nvfp4_scales);
        device.fp4.codes_cache = standby.nvfp4_codes_cache;
        device.fp4.scales_cache = standby.nvfp4_scales_cache;
        standby.nvfp4_codes_cache.reset();
        standby.nvfp4_scales_cache.reset();
        device.fp4.scalar = standby.nvfp4_scalar;
        device.fp4.active = true;
        standby.nvfp4_fp4 = false;
        ++counts.device_layers;
        ++counts.fp4_layers;
        break;
      }
      // The codes and the block scales sit in the standby buffers or in the resident cache; the weight is formed in the layer's own buffer.
      const auto place = [](const std::optional<host::Buffer>& buffer, const std::optional<std::size_t>& cached, const StageOps& ops) {
        if (cached) return ops.q6k_cache_ref(*cached);
        if (buffer) return BufferRef{&*buffer, 0};
        return BufferRef{nullptr, 0};
      };
      const BufferRef codes = place(standby.nvfp4_codes, standby.nvfp4_codes_cache, *this);
      const BufferRef block_scales = place(standby.nvfp4_scales, standby.nvfp4_scales_cache, *this);
      if (codes.buffer == nullptr || block_scales.buffer == nullptr) {
        return make_error(Errc::Internal, what + ": the layer was activated and its standby holds no NVFP4 codes or scales");
      }
      zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_NVFP4, act, device.out, device.in);
      d.scalar = standby.nvfp4_scalar;
      if (Status ran = run_op(d, {codes, block_scales, {&device.weight, 0}}); !ran.ok()) return fail(std::move(ran));
      standby.nvfp4_codes_cache.reset();
      standby.nvfp4_scales_cache.reset();
      nvfp4_decode = DeviceDecode::Yes;
      ++counts.device_layers;
      break;
    }
    case LinearDevice::Standby::Kind::W4a8: {
      // The indices and the group scales sit in the standby buffers or in the resident cache; the int8 rows are formed in the layer's own buffer, and the row scales the product
      // reads are swapped in (the layer's own become the standby's, to be filled by the prefetch after next).
      if (!device.int8 || !device.wscale || !standby.scale || !standby.w4a8_book) {
        return make_error(Errc::Internal, what + ": a W4A8 standby was activated on a layer that is not a W8A8 layer, or one of its buffers is missing");
      }
      const auto place = [](const std::optional<host::Buffer>& buffer, const std::optional<std::size_t>& cached, const StageOps& ops) {
        if (cached) return ops.q6k_cache_ref(*cached);
        if (buffer) return BufferRef{&*buffer, 0};
        return BufferRef{nullptr, 0};
      };
      const BufferRef codes = place(standby.w4a8_codes, standby.w4a8_codes_cache, *this);
      const BufferRef group_scales = place(standby.w4a8_scales, standby.w4a8_scales_cache, *this);
      if (codes.buffer == nullptr || group_scales.buffer == nullptr) {
        return make_error(Errc::Internal, what + ": the layer was activated and its standby holds no W4A8 indices or scales");
      }
      zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_W4A8, DType::I8, device.out, device.in);
      d.aux_dtype = code(kAux);
      if (Status ran = run_op(d, {codes, group_scales, {&*standby.w4a8_book, 0}, {&device.weight, 0}}); !ran.ok()) return fail(std::move(ran));
      std::swap(*device.wscale, *standby.scale);
      standby.w4a8_codes_cache.reset();
      standby.w4a8_scales_cache.reset();
      w4a8_decode = DeviceDecode::Yes;
      ++counts.device_layers;
      break;
    }
    case LinearDevice::Standby::Kind::Encoded:
      std::swap(device.weight, *standby.weight);
      ++counts.host_layers;
      break;
    case LinearDevice::Standby::Kind::Int8:
      // The rows and their scales are what the layer's product reads: they are swapped in, and no operation is queued (nothing is decoded).
      // When the standby names resident-cache entries the entries move onto the layer instead (the ones the layer named go back to the
      // standby, where the next prefetch overwrites them), and the buffers stay what they were.
      if (standby.weight_cache && standby.wscale_cache) {
        if (!device.int8) {
          return make_error(Errc::Internal, what + ": a W8A8 standby was activated on a layer that is not a W8A8 layer");
        }
        std::swap(device.weight_cache, standby.weight_cache);
        std::swap(device.wscale_cache, standby.wscale_cache);
        ++counts.device_layers;
        break;
      }
      if (!device.int8 || !device.wscale || !standby.weight || !standby.scale) {
        return make_error(Errc::Internal, what + ": a W8A8 standby was activated on a layer that is not a W8A8 layer, or one of its buffers is missing");
      }
      std::swap(device.weight, *standby.weight);
      std::swap(*device.wscale, *standby.scale);
      ++counts.device_layers;
      break;
  }
  if (device.bias) device.bias.swap(standby.bias);
  if (device.bias_act) device.bias_act.swap(standby.bias_act);
  // the adapters the layer carries from here on are the ones prefetched for it (the set it carried until now is the next one's buffers)
  device.branches.swap(standby.branches);
  if (!keep) standby.kind = LinearDevice::Standby::Kind::None;
  return {};
}

void StageOps::deactivate_layer(LinearDevice& device) {
  LinearDevice::Standby& standby = device.standby;
  // the swaps of a kept activation, in the other direction: the set's buffers come back, the layer's own go where they were. A kept Int8
  // activation that reads the resident cache moves its entries back instead, and one whose entries are gone (the standby was restaged
  // through the buffers) leaves the layer on its own buffers.
  if (standby.kind == LinearDevice::Standby::Kind::Int8 && standby.weight_cache && standby.wscale_cache) {
    std::swap(device.weight_cache, standby.weight_cache);
    std::swap(device.wscale_cache, standby.wscale_cache);
  } else {
    device.weight_cache.reset();
    device.wscale_cache.reset();
  }
  if (standby.kind == LinearDevice::Standby::Kind::Encoded) std::swap(device.weight, *standby.weight);
  if (standby.kind == LinearDevice::Standby::Kind::Int8 && device.wscale && standby.weight && standby.scale) {
    std::swap(device.weight, *standby.weight);
    std::swap(*device.wscale, *standby.scale);
  }
  if (device.bias) device.bias.swap(standby.bias);
  if (device.bias_act) device.bias_act.swap(standby.bias_act);
  device.branches.swap(standby.branches);
}

std::uint64_t StageOps::standby_bytes(const LinearDevice::Standby& standby) noexcept {
  std::uint64_t bytes = 0;
  for (const std::optional<host::Buffer>* buffer : {&standby.q, &standby.scale, &standby.weight, &standby.blocks, &standby.nvfp4_codes,
                                                         &standby.nvfp4_scales, &standby.w4a8_codes, &standby.w4a8_scales, &standby.w4a8_book, &standby.bias,
                                                         &standby.bias_act}) {
    if (*buffer) bytes += (*buffer)->size_bytes();
  }
  for (const LinearDevice::Branch& branch : standby.branches) {
    if (branch.a) bytes += branch.a->size_bytes();
    if (branch.b) bytes += branch.b->size_bytes();
  }
  return bytes;
}

bool StageOps::standby_keepable(const LinearDevice::Standby& standby) noexcept {
  return standby.kind == LinearDevice::Standby::Kind::Quantized || standby.kind == LinearDevice::Standby::Kind::Encoded ||
         standby.kind == LinearDevice::Standby::Kind::Int8;
}

Result<LinearDevice> StageOps::upload_encoded_layer(const std::string& what, const EncodedLinear& w, std::uint32_t want_out,
                                                    std::uint32_t want_in) {
  if (Status s = check_encoded_layer(what, w, want_out, want_in); !s.ok()) return std::move(s).take_error();

  Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(w.weight_bytes, 16));
  if (!weight) {
    Error e = std::move(weight).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  if (Status s = ctx->upload(weight.value(), 0, w.weight_data()); !s.ok()) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, w.out_features, w.in_features, w.rotation_group};
  if (Status s = attach_bias(device, what, w.bias); !s.ok()) return std::move(s).take_error();
  return device;
}

// ------------------------------------------------------------------------------------------------------ W8A8

Status StageOps::probe_int8() {
  if (int8_support != Int8Support::Unknown) return {};
  int8_support = Int8Support::No;
  if (act != DType::BF16) return {};

  // One group of 256 and a product of 16 x 16 x 256: the smallest shapes every int8 GEMM implementation accepts. The scratch is not
  // initialised; what is asked is what the backend accepts (the conformance suites hold what it computes).
  constexpr std::uint64_t kGroup = 256, kRows = 16, kOut = 16;
  const auto make = [this](std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); };
  Result<host::Buffer> x = make(kRows * kGroup * 2), q = make(kRows * kGroup), scale = make(kRows * kAuxBytes), w = make(kOut * kGroup),
                       wscale = make(kOut * kAuxBytes), sums = make(kRows * kOut * 4), out = make(kRows * kOut * 2);
  for (const Result<host::Buffer>* buffer : {&x, &q, &scale, &w, &wscale, &sums, &out}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }

  zethus_op_desc rotate = op_desc(ZETHUS_OP_ROTATE_QUANT_INT8, act, kRows, kGroup);
  rotate.aux_dtype = code(kAux);
  rotate.scalar = static_cast<double>(kGroup);
  if (!run_op(rotate, {{&x.value(), 0}, {&q.value(), 0}, {&scale.value(), 0}}).ok()) return {};
  zethus_op_desc dequant = op_desc(ZETHUS_OP_DEQUANT_ACC, act, kRows, kOut);
  dequant.aux_dtype = code(kAux);
  if (!run_op(dequant, {{&sums.value(), 0}, {&scale.value(), 0}, {&wscale.value(), 0}, {&out.value(), 0}}).ok()) return {};

  GemmShape g;
  g.m = static_cast<std::int64_t>(kRows);
  g.n = static_cast<std::int64_t>(kOut);
  g.k = static_cast<std::int64_t>(kGroup);
  g.trans_b = true;
  g.a = g.b = DType::I8;
  g.c = DType::I32;
  g.compute = DType::I32;
  g.lda = g.ldb = static_cast<std::int64_t>(kGroup);
  g.ldc = static_cast<std::int64_t>(kOut);
  std::vector<std::string> candidates;
  if (!options.int8_gemm_implementation.empty()) {
    candidates.push_back(options.int8_gemm_implementation);
  } else if (const char* named = std::getenv("ZETHUS_H3_INT8_GEMM"); named != nullptr && *named != '\0') {
    candidates.emplace_back(named);
  } else {
    candidates = {"hipblas_gemm_ex", "rocblas_gemm_ex", ""};
  }
  for (const std::string& name : candidates) {
    if (detail::run_gemm(*ctx, name, g, {&q.value(), 0}, {&w.value(), 0}, {&sums.value(), 0}).ok()) {
      int8_gemm = name;
      int8_support = Int8Support::Yes;
      break;
    }
  }
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Status StageOps::ensure_quant(std::uint64_t rows, std::uint64_t cols) {
  const std::uint64_t need = std::max<std::uint64_t>(rows * cols, 16);
  const std::uint64_t scale_need = std::max<std::uint64_t>(rows * kAuxBytes, 16);
  if (qact && qscale && qact_bytes >= need && qscale_bytes >= scale_need) return {};
  rotation.valid = false;
  if (!qact || qact_bytes < need) {
    Result<host::Buffer> buffer = ctx->allocate(need);
    if (!buffer) return std::move(buffer).take_error();
    qact.emplace(std::move(buffer).value());
    qact_bytes = need;
  }
  if (!qscale || qscale_bytes < scale_need) {
    Result<host::Buffer> buffer = ctx->allocate(scale_need);
    if (!buffer) return std::move(buffer).take_error();
    qscale.emplace(std::move(buffer).value());
    qscale_bytes = scale_need;
  }
  return {};
}

Status StageOps::ensure_acc(std::uint64_t elements) {
  const std::uint64_t need = std::max<std::uint64_t>(elements * 4, 16);
  if (acc && acc_bytes >= need) return {};
  Result<host::Buffer> buffer = ctx->allocate(need);
  if (!buffer) return std::move(buffer).take_error();
  acc.emplace(std::move(buffer).value());
  acc_bytes = need;
  return {};
}

Status StageOps::ensure_acc2(std::uint64_t elements) {
  const std::uint64_t need = std::max<std::uint64_t>(elements * 4, 16);
  if (acc2 && acc2_bytes >= need) return {};
  Result<host::Buffer> buffer = ctx->allocate(need);
  if (!buffer) return std::move(buffer).take_error();
  acc2.emplace(std::move(buffer).value());
  acc2_bytes = need;
  return {};
}

Result<bool> StageOps::decide_ltx_int8_layers() {
  using Mode = BlockOptions::Int8Linear;
  Mode mode = options.int8_linear;
  if (mode == Mode::Auto) {
    if (const char* text = std::getenv("ZETHUS_LTX_LINEAR"); text != nullptr) {
      const std::string_view named(text);
      if (named == "w8a8") mode = Mode::W8A8;
      if (named == "w8a16") mode = Mode::W8A16;
    }
  }
  // Auto is W8A8 on an NVIDIA device and the reference path (W8A16, the decoded weight's numerics the other backends were qualified with) everywhere else.
  // What Auto picks it quietly gives up where the stage cannot do it; what was asked for by name is an error there.
  bool from_auto = false;
  if (mode == Mode::Auto && auto_takes_w8a8()) {
    mode = Mode::W8A8;
    from_auto = true;
  }
  if (mode != Mode::W8A8) return false;
  if (act != DType::BF16) {
    if (from_auto) return false;
    return make_error(Errc::Unsupported, strf("%s: W8A8 layers need bfloat16 activations, not %s", label, dtype_name(act)));
  }
  if (Status s = probe_int8(); !s.ok()) return std::move(s).take_error();
  if (int8_support != Int8Support::Yes) {
    if (from_auto) return false;
    return make_error(Errc::Unsupported, strf("%s: W8A8 layers were asked for, and the backend has no ROTATE_QUANT_INT8, DEQUANT_ACC or I8 x I8 -> I32 GEMM "
                                              "for this device", label));
  }
  int8_bias_allowed = true;  // the LTX layers have biases: each is added to the dequantized rows after DEQUANT_ACC
  // Rows per product chunk: the int32 sums of one chunk are what the GEMM leaves for DEQUANT_ACC, so a chunk that the cache holds saves the trip to memory
  // and the scratch is a chunk, not the sequence (a feed-forward layer of a 6656-token run is 436 MB of sums whole, 64 MB in chunks of 1024 rows).
  int8_chunk_rows = 1024;
  if (const char* text = std::getenv("ZETHUS_LTX_INT8_CHUNK_ROWS"); text != nullptr && *text != '\0') int8_chunk_rows = std::strtoull(text, nullptr, 10);
  return true;
}

Result<LinearDevice> StageOps::upload_stage_layer(const std::string& what, bool int8_layers, std::uint32_t want_out, std::uint32_t want_in,
                                                  const std::function<Result<QuantizedLinear>()>& quantized,
                                                  const std::function<Result<EncodedLinear>()>& encoded) {
  if (int8_layers) {
    // the int8 rows as the checkpoint stores them, uploaded as they are; a layer the source or the operations cannot take is held as it always was
    Result<QuantizedLinear> rows = quantized();
    if (rows) {
      Result<LinearDevice> made = upload_int8_layer(what, rows.value(), want_out, want_in);
      if (made) {
        g_stage_layers_int8_rows.fetch_add(1, std::memory_order_relaxed);
        return made;
      }
      Error why = std::move(made).take_error();  // upload_int8_layer names the layer
      if (why.code != Errc::Unsupported) return why;
    } else if (rows.error().code != Errc::Unsupported) {
      Error e = std::move(rows).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
  }
  Result<EncodedLinear> layer = encoded();
  if (!layer) {
    Error e = std::move(layer).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  Result<LinearDevice> held = upload_encoded_layer(what, layer.value(), want_out, want_in);
  if (held) g_stage_layers_decoded.fetch_add(1, std::memory_order_relaxed);
  return held;
}

Status StageOps::ensure_int8_scratch(std::uint64_t input_elements, std::uint64_t input_rows, std::uint64_t product_rows, std::uint64_t product_cols) {
  const std::uint64_t rows = std::max<std::uint64_t>(input_rows, 1);
  if (Status s = ensure_quant(rows, (input_elements + rows - 1) / rows); !s.ok()) return s;
  const std::uint64_t chunk = int8_chunk_rows == 0 ? product_rows : std::min(product_rows, int8_chunk_rows);
  return ensure_acc(chunk * product_cols);
}

Status StageOps::check_int8_layer(const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in) const {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                  w.in_features, want_out, want_in));
  }
  const std::uint64_t elements = static_cast<std::uint64_t>(w.out_features) * w.in_features;
  const std::uint64_t stored = w.packed_int4 ? elements / 2 : elements;  // convrot_w4a4: two signed 4-bit values a byte
  if (w.q.size() != stored || w.scale.size() != w.out_features) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu quantized weights and %llu scales, expected %llu and %u", what.c_str(),
                                                  static_cast<unsigned long long>(w.q.size()),
                                                  static_cast<unsigned long long>(w.scale.size()),
                                                  static_cast<unsigned long long>(stored), w.out_features));
  }
  if (!w.bias.empty()) {
    if (!int8_bias_allowed) {
      return make_error(Errc::Unsupported, strf("%s has a bias, and a W8A8 layer has none unless the block was made to add it (BlockOptions::int8_bias)", what.c_str()));
    }
    if (w.bias.size() != w.out_features) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(), static_cast<unsigned long long>(w.bias.size()), w.out_features));
    }
  }
  if (w.rotation_group != 0 && w.rotation_group != 256) {
    return make_error(Errc::Unsupported, strf("%s has ConvRot group %u, the W8A8 operations are identity (0) or 256", what.c_str(), w.rotation_group));
  }
  if (w.rotation_group == 256 && w.in_features % w.rotation_group != 0) {
    return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(),
                                                  w.in_features, w.rotation_group));
  }
  return {};
}

// The signed 4-bit values of a convrot_w4a4 layer's packed rows: two a byte, low nibble first, sign-extended (the same
// product the reader's host decode forms).
static void unpack_int4_rows(const std::int8_t* packed, std::uint64_t rows, std::uint64_t cols, std::int8_t* out) {
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint8_t* src = reinterpret_cast<const std::uint8_t*>(packed) + r * (cols / 2);
    std::int8_t* dst = out + r * cols;
    for (std::uint64_t c = 0; c < cols / 2; ++c) {
      const std::uint8_t byte = src[c];
      int lo = byte & 0x0F, hi = (byte >> 4) & 0x0F;
      if (lo >= 8) lo -= 16;
      if (hi >= 8) hi -= 16;
      dst[2 * c] = static_cast<std::int8_t>(lo);
      dst[2 * c + 1] = static_cast<std::int8_t>(hi);
    }
  }
}

Result<LinearDevice> StageOps::upload_int8_layer(const std::string& what, const QuantizedLinear& w, std::uint32_t want_out,
                                                 std::uint32_t want_in) {
  if (Status s = check_int8_layer(what, w, want_out, want_in); !s.ok()) return std::move(s).take_error();
  const auto fail = [&what](Error e) {
    e.message = what + ": " + e.message;
    return e;
  };
  if (w.packed_int4) {
    // a convrot_w4a4 layer: the rows are unpacked once here, into the layer's own buffer (the refill stages the later
    // blocks' rows through the resident cache)
    const std::uint64_t elements = static_cast<std::uint64_t>(w.out_features) * w.in_features;
    std::unique_ptr<std::int8_t[]> rows(new std::int8_t[static_cast<std::size_t>(elements)]);
    unpack_int4_rows(reinterpret_cast<const std::int8_t*>(w.q.data()), w.out_features, w.in_features, rows.get());
    Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(elements, 16));
    if (!weight) return fail(std::move(weight).take_error());
    if (Status s = ctx->upload(weight.value(), 0, std::as_bytes(std::span<const std::int8_t>(rows.get(), static_cast<std::size_t>(elements)))); !s.ok()) {
      return fail(std::move(s).take_error());
    }
    Result<host::Buffer> scales = ctx->allocate(std::max<std::uint64_t>(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, 16));
    if (!scales) return fail(std::move(scales).take_error());
    if (Status s = ctx->upload(scales.value(), 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s).take_error());
    LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, w.out_features, w.in_features, w.rotation_group};
    device.wscale.emplace(std::move(scales).value());
    device.int8 = true;
    if (Status s = attach_bias(device, what, w.bias); !s.ok()) return std::move(s).take_error();
    return device;
  }
  Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(w.q.size(), 16));
  if (!weight) return fail(std::move(weight).take_error());
  if (Status s = ctx->upload(weight.value(), 0, std::as_bytes(w.q)); !s.ok()) return fail(std::move(s).take_error());
  Result<host::Buffer> scales = ctx->allocate(std::max<std::uint64_t>(static_cast<std::uint64_t>(w.out_features) * kAuxBytes, 16));
  if (!scales) return fail(std::move(scales).take_error());
  if (Status s = ctx->upload(scales.value(), 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s).take_error());
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, w.out_features, w.in_features, w.rotation_group};
  device.wscale.emplace(std::move(scales).value());
  device.int8 = true;
  if (Status s = attach_bias(device, what, w.bias); !s.ok()) return std::move(s).take_error();
  return device;
}

Status StageOps::refill_int8_layer(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out,
                                   std::uint32_t want_in) {
  if (Status s = check_int8_layer(what, w, want_out, want_in); !s.ok()) return s;
  if (!device.int8 || (!device.wscale && !device.wscale_cache) || device.out != w.out_features || device.in != w.in_features ||
      device.group != w.rotation_group) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u] with ConvRot group %u, the W8A8 buffers it replaces hold [%u, %u] with group %u%s", what.c_str(),
                                                  w.out_features, w.in_features, w.rotation_group, device.out, device.in, device.group,
                                                  device.int8 ? "" : " (the layer is not a W8A8 layer)"));
  }
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  if (w.bias.empty() == device.bias.has_value()) {
    return make_error(Errc::InvalidArgument, strf("%s %s, the layer it replaces %s", what.c_str(), w.bias.empty() ? "has no bias" : "has a bias",
                                                  device.bias.has_value() ? "has one" : "has none"));
  }
  // the bias rides every refill the same way, resident rows or streamed ones
  const auto finish_bias = [&]() -> Status {
    if (device.bias) {
      if (Status s = upload_into(*device.bias, kAux, w.bias); !s.ok()) return fail(std::move(s));
      if (device.bias_act) {
        if (Status s = upload_into(*device.bias_act, act, w.bias); !s.ok()) return fail(std::move(s));
      }
    }
    return {};
  };
  // The rows and their scales join the resident cache where the budget holds them: once in, every later pass of the
  // same block reads them there and the block is never copied over the bus again. A packed int4 layer (convrot_w4a4)
  // has no stable host view to find its rows by - the unpacked copy is indexed instead, by the packed view, which the
  // mapped file keeps at one address for the whole run - and the first pass unpacks it into a host scratch and stages
  // without a find (the scratch is reused by the next layer, so its bytes are no identity). What does not fit goes
  // into the layer's own buffers as before, the unpacked bytes for a packed layer. The fields move together, after
  // both stages have succeeded, so a refusal leaves the layer whole.
  if (!int8_rows_cache_enabled()) {
    // the resident cache's reads are not trusted for the W8A8 rows until the open read-side question is settled: the
    // rows and their scales go into the layer's own buffers, as every job ran before the cache reached this path
    const std::uint64_t count = static_cast<std::uint64_t>(w.out_features) * w.in_features;
    std::span<const std::byte> rows_bytes = std::as_bytes(w.q);
    if (w.packed_int4) {
      // the packed rows are unpacked here (the scratch holds them; the upload is synchronous)
      if (nibble_scratch_.size() < count) nibble_scratch_.resize(static_cast<std::size_t>(count));
      unpack_int4_rows(reinterpret_cast<const std::int8_t*>(w.q.data()), w.out_features, w.in_features, nibble_scratch_.data());
      rows_bytes = std::as_bytes(std::span<const std::int8_t>(nibble_scratch_.data(), static_cast<std::size_t>(count)));
    }
    if (Status s = ctx->upload(device.weight, 0, rows_bytes); !s.ok()) return fail(std::move(s));
    if (device.wscale) {
      if (Status s = ctx->upload(*device.wscale, 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s));
    }
    if (Status s = finish_bias(); !s.ok()) return s;
    return {};
  }
  const std::uint64_t elements = static_cast<std::uint64_t>(w.out_features) * w.in_features;
  std::span<const std::byte> rows_bytes;
  bool skip_find = false;
  std::pair<const void*, std::uint64_t> nibble_key{nullptr, 0};
  std::shared_ptr<std::vector<std::int8_t>>* host_keep = nullptr;  // set when a packed layer's rows may need the host copy
  if (w.packed_int4) {
    // the index answers first: the unpack costs about a hundred milliseconds a layer, and a resident layer must not
    // pay it again (the mapped file's view is the key, so the index is the whole identity)
    nibble_key = std::make_pair(reinterpret_cast<const void*>(w.q.data()), static_cast<std::uint64_t>(w.q.size()));
    if (const auto resident = nibble_rows_.find(nibble_key); resident != nibble_rows_.end()) {
      Result<std::optional<std::size_t>> scales = q6k_cache_stage_index(std::as_bytes(std::span<const float>(w.scale)));
      if (!scales) return fail(std::move(scales).take_error());
      device.weight_cache = resident->second;
      device.wscale_cache = scales.value();
      if (scales.value().has_value()) return {};
      device.weight_cache.reset();
      device.wscale_cache.reset();
      // the rows are resident; the scales streamed, and the layer's own scale buffer takes them
      if (device.wscale) {
        if (Status s = ctx->upload(*device.wscale, 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s));
      }
      if (Status s = finish_bias(); !s.ok()) return s;
      return {};
    }
    if (const auto held = nibble_host_.find(nibble_key); held != nibble_host_.end()) {
      // unpacked once already, for a pass whose budget had no room: the host copy stands, the bytes go up as they are
      rows_bytes = std::as_bytes(std::span<const std::int8_t>(held->second->data(), static_cast<std::size_t>(elements)));
      skip_find = true;
    } else {
      if (nibble_scratch_.size() < elements) nibble_scratch_.resize(static_cast<std::size_t>(elements));
      unpack_int4_rows(reinterpret_cast<const std::int8_t*>(w.q.data()), w.out_features, w.in_features, nibble_scratch_.data());
      rows_bytes = std::as_bytes(std::span<const std::int8_t>(nibble_scratch_.data(), static_cast<std::size_t>(elements)));
      skip_find = true;
      host_keep = &nibble_host_[nibble_key];  // filled below, when the stage leaves the rows nothing to point at
    }
  } else {
    rows_bytes = std::as_bytes(w.q);
  }
  {
    if (!int8_rows_cache_enabled()) {
      // the resident cache's reads are not trusted for the int8 rows until the open read-side question is settled;
      // the rows stream through the layer's own buffers, as every job ran before the cache reached this path
      device.weight_cache.reset();
      device.wscale_cache.reset();
      if (Status s = ctx->upload(device.weight, 0, rows_bytes); !s.ok()) return fail(std::move(s));
      if (device.wscale) {
        if (Status s = ctx->upload(*device.wscale, 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s));
      }
      if (Status s = finish_bias(); !s.ok()) return s;
      return {};
    }
    if (skip_find && !int8_rows_cache_enabled()) skip_find = false;  // unreachable while the gate above returns
    Result<std::optional<std::size_t>> rows = q6k_cache_stage_index(rows_bytes, !skip_find);
    if (!rows) return fail(std::move(rows).take_error());
    Result<std::optional<std::size_t>> scales = int8_scales_cache_enabled()
                                                    ? q6k_cache_stage_index(std::as_bytes(std::span<const float>(w.scale)))
                                                    : Result<std::optional<std::size_t>>(std::optional<std::size_t>{});
    if (!scales) return fail(std::move(scales).take_error());
    if (q6k_stats_enabled() && !q8_refill_reported) {
      q8_refill_reported = true;
      std::fprintf(stderr, "[q6k] %s: first int8 refill '%s' rows %llu MB -> cache %d, scales -> cache %d, used %llu MB\n", label,
                   what.c_str(), static_cast<unsigned long long>(rows_bytes.size() >> 20), rows.value().has_value() ? 1 : 0,
                   scales.value().has_value() ? 1 : 0, static_cast<unsigned long long>(q6k_cache_used >> 20));
    }
    if (rows.value().has_value() && scales.value().has_value()) {
      if (w.packed_int4) {
        nibble_rows_.emplace(nibble_key, *rows.value());
        if (host_keep != nullptr) host_keep->reset();  // resident: the host copy would only be dead weight
      }
      device.weight_cache = rows.value();
      device.wscale_cache = scales.value();
      if (q6k_stats_enabled() && q8_verify_count < 6 && rows_bytes.size() >= 16) {
        // one read-back: the first staged rows entry is downloaded and compared against the host bytes, so a wrong
        // product can be pinned to what the slab holds (an upload that wrote nothing) or to what reads it
        ++q8_verify_count;
        const BufferRef staged = q6k_cache_ref(*rows.value());
        const std::uint64_t head = std::min<std::uint64_t>(rows_bytes.size(), 4u << 20);
        const std::uint64_t tail_at = rows_bytes.size() >= (8u << 20) ? rows_bytes.size() - (4u << 20) : 0;
        const std::uint64_t tail = rows_bytes.size() - tail_at;
        std::vector<std::byte> back(static_cast<std::size_t>(std::max(head, tail)));
        const auto compare = [&](std::uint64_t at, std::uint64_t n) {
          if (Status s = ctx->download(*staged.buffer, staged.offset_bytes + at, std::span<std::byte>(back.data(), static_cast<std::size_t>(n))); !s.ok()) {
            std::fprintf(stderr, "[q6k] verify: download refused (%s)\n", s.error().message.c_str());
            return;
          }
          std::size_t mismatches = 0, first_at = 0;
          const std::byte* a = rows_bytes.data() + at;
          for (std::uint64_t i = 0; i < n; ++i) {
            if (back[static_cast<std::size_t>(i)] != a[i]) {
              if (mismatches == 0) first_at = i;
              ++mismatches;
            }
          }
          std::fprintf(stderr, "[q6k] verify: slab %.1f MB entry offset %llu +%llu: %zu mismatching bytes (first at %llu)\n",
                       static_cast<double>(staged.buffer->size_bytes()) / (1024.0 * 1024.0),
                       static_cast<unsigned long long>(staged.offset_bytes), static_cast<unsigned long long>(at), mismatches,
                       static_cast<unsigned long long>(first_at));
        };
        compare(0, head);
        if (tail_at != 0) compare(tail_at, tail);
      }
      return {};  // both resident: the own buffers stay what they were
    }
    if (w.packed_int4 && host_keep != nullptr && (host_keep->get() == nullptr || (*host_keep)->size() < elements)) {
      *host_keep = std::make_shared<std::vector<std::int8_t>>(nibble_scratch_.begin(), nibble_scratch_.end());
    }
    if (w.packed_int4 && q6k_stats_enabled() && !q8_pack_stream_reported) {
      q8_pack_stream_reported = true;
      std::fprintf(stderr, "[q6k] %s: packed int4 rows past the budget stream unpacked from the layer's own buffers\n", label);
    }
    device.weight_cache.reset();
    device.wscale_cache.reset();
  }
  // the own buffers: the unpacked rows for a packed layer (the scratch holds them; the upload is synchronous), the
  // checkpoint's bytes otherwise
  if (Status s = ctx->upload(device.weight, 0, rows_bytes); !s.ok()) return fail(std::move(s));
  if (device.wscale) {
    if (Status s = ctx->upload(*device.wscale, 0, std::as_bytes(std::span<const float>(w.scale))); !s.ok()) return fail(std::move(s));
  }
  if (Status s = finish_bias(); !s.ok()) return s;
  return {};
}

Result<LinearDevice> StageOps::allocate_int8_like(const LinearDevice& like, const std::string& what) {
  if (!like.int8 || !like.wscale) return make_error(Errc::Internal, what + ": allocate_int8_like was asked for the shape of a layer that is not a W8A8 layer");
  if (like.bias) return make_error(Errc::Unsupported, what + ": a W8A8 layer with a bias is reloaded in place; it has no standby set to stream ahead into");
  const auto fail = [&what](Error e) {
    e.message = what + ": " + e.message;
    return e;
  };
  Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(like.weight.size_bytes(), 16));
  if (!weight) return fail(std::move(weight).take_error());
  Result<host::Buffer> scales = ctx->allocate(std::max<std::uint64_t>(like.wscale->size_bytes(), 16));
  if (!scales) return fail(std::move(scales).take_error());
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, like.out, like.in, like.group};
  device.wscale.emplace(std::move(scales).value());
  device.int8 = true;
  return device;
}

Status StageOps::refill_int8_layer_async(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out,
                                         std::uint32_t want_in, std::uint64_t after_mark) {
  if (Status s = check_int8_stream(what, w, device, want_out, want_in); !s.ok()) return s;
  const auto fail = [&what](Status s) {
    Error e = std::move(s).take_error();
    e.message = what + ": " + e.message;
    return e;
  };
  // The rows and their scales join the resident cache where the budget holds them, the upload queued after the same
  // mark the buffers would have had (the reads of the product come after the activation, which comes after the mark):
  // the standby names the entries, and the activation moves them onto the layer. What does not fit goes into the
  // standby's buffers as before. The fields move together, after both stages have succeeded.
  const bool rows_cacheable = int8_rows_cache_enabled();  // the diagnostic can keep the rows streaming
  static const bool async_cache = [] {
    const char* gate = std::getenv("ZETHUS_INT8_ASYNC_CACHE");
    return gate != nullptr && gate[0] == '1';
  }();
  if (async_cache) {
    Result<std::optional<std::size_t>> rows = rows_cacheable ? q6k_cache_stage_async(std::as_bytes(w.q), after_mark)
                                                             : Result<std::optional<std::size_t>>(std::optional<std::size_t>{});
    if (!rows) return fail(std::move(rows).take_error());
    // the scales ride the standby buffers here, whatever the diagnostic says: their host span is a heap vector the
    // reader made for this refill, and an upload queued on the copy stream must not read it after the refill returns
    Result<std::optional<std::size_t>> scales = Result<std::optional<std::size_t>>(std::optional<std::size_t>{});
    if (!scales) return fail(std::move(scales).take_error());
    if (q6k_stats_enabled() && !q8_refill_reported) {
      q8_refill_reported = true;
      std::fprintf(stderr, "[q6k] %s: first int8 prefetch '%s' rows %llu MB -> cache %d, scales -> cache %d, used %llu MB\n", label,
                   what.c_str(), static_cast<unsigned long long>(w.q.size() >> 20), rows.value().has_value() ? 1 : 0,
                   scales.value().has_value() ? 1 : 0, static_cast<unsigned long long>(q6k_cache_used >> 20));
    }
    if (rows.value().has_value() && scales.value().has_value()) {
      device.weight_cache = rows.value();
      device.wscale_cache = scales.value();
      return {};
    }
  }
  if (Status s = ctx->upload_async(device.weight, 0, std::as_bytes(w.q), after_mark); !s.ok()) return fail(std::move(s));
  if (Status s = ctx->upload_async(*device.wscale, 0, std::as_bytes(std::span<const float>(w.scale)), after_mark); !s.ok()) return fail(std::move(s));
  return {};
}

Status StageOps::check_int8_stream(const std::string& what, const QuantizedLinear& w, const LinearDevice& device, std::uint32_t want_out,
                                   std::uint32_t want_in) const {
  if (w.packed_int4) {
    // a convrot_w4a4 layer: its rows are unpacked into the shared scratch at the refill, and the
    // scratch does not live until the queued upload runs; the block streams in place instead (the sync refill)
    return make_error(Errc::Unsupported, what + ": a packed int4 layer streams in place; it is not staged ahead");
  }
  if (Status s = check_int8_layer(what, w, want_out, want_in); !s.ok()) return s;
  if (!w.bias.empty() || device.bias) {
    return make_error(Errc::Unsupported, what + ": a W8A8 layer with a bias is reloaded in place; it is not streamed ahead");
  }
  if (!device.int8 || !device.wscale || device.out != w.out_features || device.in != w.in_features || device.group != w.rotation_group) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u] with ConvRot group %u, the W8A8 buffers it replaces hold [%u, %u] with group %u%s", what.c_str(),
                                                  w.out_features, w.in_features, w.rotation_group, device.out, device.in, device.group,
                                                  device.int8 ? "" : " (the layer is not a W8A8 layer)"));
  }
  return {};
}

Status StageOps::upload_into_async(const host::Buffer& dst, DType type, std::span<const float> values, std::uint64_t after_mark) {
  const std::vector<std::byte> bytes = encode(type, values);
  return ctx->upload_async(dst, 0, bytes, after_mark);
}

Status StageOps::int8_product(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0,
                              std::uint64_t part_rows, const BufferRef& dst, DType dst_type) {
  if (!layer.int8 || (!layer.wscale && !layer.wscale_cache)) return make_error(Errc::Internal, "int8_product was asked of a layer that is not a W8A8 layer");
  if (!acc || !qscale) return make_error(Errc::Internal, "the W8A8 scratch (the int32 sums, the row scales) does not exist");
  if (part_row0 + part_rows > layer.out) {
    return make_error(Errc::Internal, strf("int8_product: rows %llu to %llu of a layer of %u", static_cast<unsigned long long>(part_row0),
                                           static_cast<unsigned long long>(part_row0 + part_rows), layer.out));
  }
  const std::uint64_t chunk = int8_chunk_rows == 0 ? rows : std::min(rows, int8_chunk_rows);
  if (acc_bytes < chunk * part_rows * 4) {
    return make_error(Errc::Internal, strf("the int32 scratch holds %llu sums, a chunk of %llu rows by %llu needs %llu", static_cast<unsigned long long>(acc_bytes / 4),
                                           static_cast<unsigned long long>(chunk), static_cast<unsigned long long>(part_rows),
                                           static_cast<unsigned long long>(chunk * part_rows)));
  }
  const std::uint64_t out_bytes = dtype_size(dst_type);
  const BufferRef wscale = int8_wscale_ref(layer);
  for (std::uint64_t r0 = 0; r0 < rows; r0 += chunk) {
    const std::uint64_t n = std::min(chunk, rows - r0);
    if (Status s = int8_sums(layer, input, r0, n, part_row0, part_rows, *acc); !s.ok()) return s;
    zethus_op_desc d = op_desc(ZETHUS_OP_DEQUANT_ACC, dst_type, n, part_rows);
    d.aux_dtype = code(kAux);
    if (Status s = run_op(d, {{&*acc, 0},
                              {&*qscale, r0 * kAuxBytes},
                              {wscale.buffer, wscale.offset_bytes + part_row0 * kAuxBytes},
                              {dst.buffer, dst.offset_bytes + r0 * part_rows * out_bytes}});
        !s.ok()) {
      return s;
    }
    if (layer.bias) {
      // The layer's bias (the slice of this part's rows) joins the dequantized rows in place: a second rounding in a narrow type, where the
      // fused dequantization has one. A layer without a bias skips this: the DiT's layers have none, the LTX stages' have (int8_bias_allowed).
      const BufferRef rows_out{dst.buffer, dst.offset_bytes + r0 * part_rows * out_bytes};
      zethus_op_desc add = op_desc(ZETHUS_OP_BIAS_ADD, dst_type, n, part_rows);
      add.aux_dtype = code(kAux);
      if (Status s = run_op(add, {rows_out, rows_out, {&*layer.bias, part_row0 * kAuxBytes}}); !s.ok()) return s;
    }
  }
  return {};
}

Status StageOps::int8_sums(const LinearDevice& layer, const BufferRef& input, std::uint64_t r0, std::uint64_t n, std::uint64_t part_row0,
                           std::uint64_t part_rows, const host::Buffer& sums) {
  const std::uint64_t in = layer.in;
  const BufferRef rows = int8_rows_ref(layer);
  GemmShape g;
  g.m = static_cast<std::int64_t>(n);
  g.n = static_cast<std::int64_t>(part_rows);
  g.k = static_cast<std::int64_t>(in);
  g.trans_b = true;
  g.a = g.b = DType::I8;
  g.c = DType::I32;
  g.compute = DType::I32;
  g.lda = g.ldb = static_cast<std::int64_t>(in);
  g.ldc = static_cast<std::int64_t>(part_rows);
  return detail::run_gemm(*ctx, int8_gemm, g, {input.buffer, input.offset_bytes + r0 * in}, {rows.buffer, rows.offset_bytes + part_row0 * in}, {&sums, 0});
}

Status StageOps::swiglu_acc(const BufferRef& gate_sums, const BufferRef& value_sums, const BufferRef& row_scale, const BufferRef& gate_scale,
                            const BufferRef& value_scale, const BufferRef& out, std::uint64_t rows, std::uint64_t cols) {
  rotation.valid = false;  // `out` may be a buffer whose rotation is cached
  zethus_op_desc d = op_desc(ZETHUS_OP_SWIGLU_ACC, act, rows, cols);
  d.aux_dtype = code(kAux);
  return run_op(d, {gate_sums, value_sums, row_scale, gate_scale, value_scale, out});
}

Status StageOps::probe_swiglu() {
  if (swiglu_support != SwigluSupport::Unknown) return {};
  swiglu_support = SwigluSupport::No;
  if (act != DType::F32 && act != DType::BF16) return {};

  // 16 rows of 16 columns: the width is a loop; what is asked is whether the backend takes the operation for this type. The scratch is not
  // initialised (the conformance suites hold what it computes).
  constexpr std::uint64_t kRows = 16, kCols = 16;
  const auto make = [this](std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); };
  Result<host::Buffer> gate = make(kRows * kCols * 4), value = make(kRows * kCols * 4), row = make(kRows * kAuxBytes),
                       gate_scale = make(kCols * kAuxBytes), value_scale = make(kCols * kAuxBytes), out = make(kRows * kCols * act_bytes());
  for (const Result<host::Buffer>* buffer : {&gate, &value, &row, &gate_scale, &value_scale, &out}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }
  if (swiglu_acc({&gate.value(), 0}, {&value.value(), 0}, {&row.value(), 0}, {&gate_scale.value(), 0}, {&value_scale.value(), 0}, {&out.value(), 0},
                 kRows, kCols)
          .ok()) {
    swiglu_support = SwigluSupport::Yes;
  }
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Status StageOps::convert_rows(const BufferRef& src, DType from, const BufferRef& dst, DType to, std::uint64_t rows, std::uint64_t cols,
                              const BufferRef* factor, const BufferRef* shift) {
  if ((factor == nullptr) != (shift == nullptr)) {
    return make_error(Errc::Internal, "convert_rows was given a factor without a shift, or a shift without a factor");
  }
  rotation.valid = false;  // `dst` may be a buffer whose rotation is cached
  zethus_op_desc d = op_desc(ZETHUS_OP_CONVERT_ROWS, to, rows, cols);
  d.aux_dtype = code(from);
  if (factor == nullptr) return run_op(d, {src, dst});
  d.flags = ZETHUS_CONVERT_AFFINE;
  return run_op(d, {src, dst, *factor, *shift});
}

Status StageOps::probe_convert_rows() {
  if (convert_support != ConvertSupport::Unknown) return {};
  convert_support = ConvertSupport::No;
  if (act != DType::F32 && act != DType::BF16) return {};

  // 16 rows of 16 columns: the width is a loop; what is asked is whether the backend takes the operation for these types. The scratch is not
  // initialised (the conformance suites hold what it computes).
  constexpr std::uint64_t kRows = 16, kCols = 16;
  const auto make = [this](std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); };
  Result<host::Buffer> narrow = make(kRows * kCols * act_bytes()), wide = make(kRows * kCols * sizeof(float)), factor = make(kCols * kAuxBytes),
                       shift = make(kCols * kAuxBytes);
  for (const Result<host::Buffer>* buffer : {&narrow, &wide, &factor, &shift}) {
    if (!*buffer) return Status(Error(buffer->error()));
  }
  const BufferRef narrow_ref{&narrow.value(), 0}, wide_ref{&wide.value(), 0}, factor_ref{&factor.value(), 0}, shift_ref{&shift.value(), 0};
  // the embeddings (float32 to the activation type), then the heads' rows (the activation type to float32: plain, and with the affine step)
  if (convert_rows(wide_ref, DType::F32, narrow_ref, act, kRows, kCols).ok() && convert_rows(narrow_ref, act, wide_ref, DType::F32, kRows, kCols).ok() &&
      convert_rows(narrow_ref, act, wide_ref, DType::F32, kRows, kCols, &factor_ref, &shift_ref).ok()) {
    convert_support = ConvertSupport::Yes;
  }
  // the probe's work is queued on the stream and reads the scratch about to go
  return ctx->synchronize();
}

Status StageOps::int8_swiglu(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t ffn, const BufferRef& dst) {
  if (!layer.int8 || !layer.wscale) return make_error(Errc::Internal, "int8_swiglu was asked of a layer that is not a W8A8 layer");
  if (layer.bias) return make_error(Errc::Internal, "int8_swiglu was asked of a layer with a bias: SWIGLU_ACC has none to add before the activation");
  if (!acc || !acc2 || !qscale) return make_error(Errc::Internal, "the W8A8 scratch (the two int32 sums, the row scales) does not exist");
  if (layer.out != 2 * ffn) {
    return make_error(Errc::Internal, strf("int8_swiglu: a layer of %u rows is not a gate and a value half of %llu", layer.out,
                                           static_cast<unsigned long long>(ffn)));
  }
  const std::uint64_t chunk = int8_chunk_rows == 0 ? rows : std::min(rows, int8_chunk_rows);
  if (acc_bytes < chunk * ffn * 4 || acc2_bytes < chunk * ffn * 4) {
    return make_error(Errc::Internal, strf("the int32 scratches hold %llu and %llu sums, a chunk of %llu rows by %llu needs %llu",
                                           static_cast<unsigned long long>(acc_bytes / 4), static_cast<unsigned long long>(acc2_bytes / 4),
                                           static_cast<unsigned long long>(chunk), static_cast<unsigned long long>(ffn),
                                           static_cast<unsigned long long>(chunk * ffn)));
  }
  const std::uint64_t out_bytes = act_bytes();
  for (std::uint64_t r0 = 0; r0 < rows; r0 += chunk) {
    const std::uint64_t n = std::min(chunk, rows - r0);
    if (Status s = int8_sums(layer, input, r0, n, 0, ffn, *acc); !s.ok()) return s;
    if (Status s = int8_sums(layer, input, r0, n, ffn, ffn, *acc2); !s.ok()) return s;
    if (Status s = swiglu_acc({&*acc, 0}, {&*acc2, 0}, {&*qscale, r0 * kAuxBytes}, {&*layer.wscale, 0}, {&*layer.wscale, ffn * kAuxBytes},
                              {dst.buffer, dst.offset_bytes + r0 * ffn * out_bytes}, n, ffn);
        !s.ok()) {
      return s;
    }
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------ capture

Status StageOps::take(std::vector<BlockStage>& sink, const std::string& name, const host::Buffer& buffer, std::uint64_t elements, DType type) {
  if (Status s = ctx->synchronize(); !s.ok()) return s;
  std::vector<std::byte> bytes(static_cast<std::size_t>(elements * dtype_size(type)));
  if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return s;
  sink.push_back({name, decode(type, bytes)});
  return {};
}

Status StageOps::take_heads_as_tokens(std::vector<BlockStage>& sink, const std::string& name, const host::Buffer& buffer, std::uint64_t tokens) {
  if (Status s = ctx->synchronize(); !s.ok()) return s;
  const std::uint64_t h_count = heads, d = head_dim;
  std::vector<std::byte> bytes(static_cast<std::size_t>(h_count * tokens * d * dtype_size(act)));
  if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return s;
  const std::vector<float> head_major = decode(act, bytes);
  std::vector<float> token_major(head_major.size());
  for (std::uint64_t h = 0; h < h_count; ++h) {
    for (std::uint64_t t = 0; t < tokens; ++t) {
      std::memcpy(token_major.data() + (t * h_count + h) * d, head_major.data() + (h * tokens + t) * d, d * sizeof(float));
    }
  }
  sink.push_back({name, std::move(token_major)});
  return {};
}

// ---------------------------------------------------------------------------------------------------- attention

Status StageOps::ensure_attention(AttentionScratch& scratch, std::uint64_t q_tokens, std::uint64_t key_tokens) {
  if (scratch.qlin && scratch.q_tokens == q_tokens && scratch.key_tokens == key_tokens) return {};
  rotation.valid = false;
  AttentionScratch fresh;
  fresh.q_tokens = q_tokens;
  fresh.key_tokens = key_tokens;

  const std::uint64_t a = act_bytes();
  const std::uint64_t T = q_tokens, key_max = key_tokens;
  const std::uint64_t in = inner(), H = heads, d = head_dim;
  // The scores of the largest piece any attention with `key_max` keys or fewer makes. Not the piece of `key_max` keys itself: a block's
  // self-attention has T keys and its text cross-attention has the (shorter) context's, and with fewer keys a piece has more rows, so the
  // piece of the shorter attention is the larger once T is past what the budget holds (3500 video tokens against 1024 text tokens: 2048 rows
  // of 1024 scores, not the 599 rows of 3500 the longer attention takes). Every piece is the budget or less, or one row where a row alone is
  // more; and when all T rows fit in one piece the buffer is those T rows of key_max keys.
  fresh.score_elements = std::min(H * T * key_max, std::max<std::uint64_t>(options.score_budget_elements, H * key_max));
  struct Item {
    std::optional<host::Buffer>* slot;
    std::uint64_t bytes;
  };
  const Item items[] = {
      {&fresh.qlin, T * in * a},
      {&fresh.klin, key_max * in * a},
      {&fresh.vlin, key_max * in * a},
      {&fresh.qh, H * T * d * a},
      {&fresh.kh, H * key_max * d * a},
      {&fresh.vh, H * key_max * d * a},
      {&fresh.gate, T * H * kAuxBytes},
      {&fresh.ctxh, H * T * d * a},
      {&fresh.core, T * in * a},
  };
  for (const Item& item : items) {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(item.bytes, 16));
    if (!buffer) return std::move(buffer).take_error();
    item.slot->emplace(std::move(buffer).value());
  }
  // The buffers of the form the stage runs: the fused one's (a transposed copy of the values for the operation's ABI) or the dense one's (the score matrix of
  // the largest piece and, for a narrow activation type, the probabilities). A call that takes the other form makes its own on first use, once (a capture
  // reads the probabilities: it runs the dense form on a stage that otherwise runs the fused one).
  Result<bool> fused = use_flash(false);
  if (!fused) return std::move(fused).take_error();
  if (Status s = fused.value() ? ensure_flash_scratch(fresh) : ensure_dense_scores(fresh); !s.ok()) return s;
  scratch = std::move(fresh);
  return {};
}

BlockOptions::AttentionKernel StageOps::attention_kernel_choice() const {
  using Choice = BlockOptions::AttentionKernel;
  Choice choice = options.attention_kernel;
  if (choice == Choice::Auto) {
    if (const char* text = std::getenv("ZETHUS_LTX_ATTENTION"); text != nullptr) {
      const std::string_view named(text);
      if (named == "dense") choice = Choice::Dense;
      if (named == "flash") choice = Choice::Flash;
    }
  }
  return choice;
}

bool StageOps::probe_flash() {
  if (flash_support != FlashSupport::Unknown) return flash_support == FlashSupport::Yes;
  flash_support = FlashSupport::No;
  if (act != DType::BF16 || (head_dim != 128 && head_dim != 64)) return false;
  // Two sequences of one head each of a few rows: what the plugin limits is the head's width and the geometry's form, and the number of rows is a loop.
  zethus_op_desc d = op_desc(ZETHUS_OP_FLASH_ATTN, DType::BF16, 16, 0);
  d.heads = 1;
  d.head_dim = head_dim;
  d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(head_dim));
  d.attn_batch = 2;
  d.attn_key_rows = 16;
  if (ctx->op_check(d).ok()) flash_support = FlashSupport::Yes;
  return flash_support == FlashSupport::Yes;
}

bool StageOps::auto_takes_flash() {
  if (flash_auto_device == FlashSupport::Unknown) {
    flash_auto_device = FlashSupport::No;
    const Result<host::DeviceInfo> info = ctx->info();
    if (info && architecture_takes_fast_ltx_by_default(info->architecture)) flash_auto_device = FlashSupport::Yes;
  }
  return flash_auto_device == FlashSupport::Yes;
}

// ZETHUS_LTX_ATTENTION=flash_if_able: the fused form on a device whose Auto is the dense form, for the stages whose head width the backend takes (the
// video stream's 128), and the dense form for the stages it does not (heads of 64 on a plugin that has no such kernel) instead of the error that
// "flash" gives. The option wins over the variable, as it does for the other two names. A diagnostic knob, read at every attention, like the others.
bool StageOps::flash_if_able_requested() const {
  if (options.attention_kernel != BlockOptions::AttentionKernel::Auto) return false;
  const char* text = std::getenv("ZETHUS_LTX_ATTENTION");
  return text != nullptr && std::string_view(text) == "flash_if_able";
}

bool StageOps::auto_takes_w8a8() {
  if (w8a8_auto_device == FlashSupport::Unknown) {
    w8a8_auto_device = FlashSupport::No;
    const Result<host::DeviceInfo> info = ctx->info();
    if (info && architecture_takes_w8a8_by_default(info->architecture)) w8a8_auto_device = FlashSupport::Yes;
  }
  return w8a8_auto_device == FlashSupport::Yes;
}

Result<bool> StageOps::use_flash(bool capture) {
  const BlockOptions::AttentionKernel choice = attention_kernel_choice();
  if (choice == BlockOptions::AttentionKernel::Dense) return false;
  if (capture) return false;  // the capture reads the probabilities: only the dense form has them
  if (choice == BlockOptions::AttentionKernel::Auto && !auto_takes_flash() && !flash_if_able_requested()) return false;
  if (probe_flash()) return true;
  if (choice == BlockOptions::AttentionKernel::Flash) {
    return make_error(Errc::Unsupported,
                      strf("%s: the fused attention was asked for, and the backend has no FLASH_ATTN for %s activations and heads of %u channels", label,
                           dtype_name(act), head_dim));
  }
  return false;
}

Status StageOps::ensure_dense_scores(AttentionScratch& scratch) {
  if (scratch.scores && (act == DType::F32 || scratch.probs)) return {};
  Result<host::Buffer> scores = ctx->allocate(std::max<std::uint64_t>(scratch.score_elements * sizeof(float), 16));
  if (!scores) return std::move(scores).take_error();
  std::optional<host::Buffer> probs;
  if (act != DType::F32) {
    // The probabilities, in the type the product with the values reads.
    Result<host::Buffer> narrow = ctx->allocate(std::max<std::uint64_t>(scratch.score_elements * act_bytes(), 16));
    if (!narrow) return std::move(narrow).take_error();
    probs.emplace(std::move(narrow).value());
  }
  scratch.scores.emplace(std::move(scores).value());
  scratch.probs = std::move(probs);
  return {};
}

Status StageOps::ensure_flash_scratch(AttentionScratch& scratch) {
  if (scratch.vt) return {};
  // vt_scratch of the ABI: [sequences, heads of a sequence, head_dim, keys rounded up to 64], bfloat16. A head-major tensor is `heads` sequences of one
  // head each. (The CUDA plugin reads V where it lies and never touches this buffer; the ABI asks every caller for one that is large enough.)
  const std::uint64_t keys = (scratch.key_tokens + 63) / 64 * 64;
  Result<host::Buffer> vt = ctx->allocate(std::max<std::uint64_t>(std::uint64_t{heads} * head_dim * keys * sizeof(std::uint16_t), 16));
  if (!vt) return std::move(vt).take_error();
  scratch.vt.emplace(std::move(vt).value());
  return {};
}

// softmax(q k^T / sqrt(d)) v for every head at once: FLASH_ATTN over `heads` sequences of one head of `head_dim` channels each, which is the layout the head-major
// q, k and v are already in ([heads, tokens, head_dim], sequence h starting at row h * tokens). The context comes out head-major too.
Status StageOps::flash_attention(AttentionScratch& s, std::uint64_t T, std::uint64_t Tk) {
  if (Status made = ensure_flash_scratch(s); !made.ok()) return made;
  zethus_op_desc d = op_desc(ZETHUS_OP_FLASH_ATTN, DType::BF16, T, 0);
  d.heads = 1;
  d.head_dim = head_dim;
  // exp2 instead of exp: the scale carries log2(e), computed in double and rounded to float32 once by the ABI
  d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(head_dim));
  d.attn_batch = heads;
  d.attn_key_rows = static_cast<std::int64_t>(Tk);
  return run_op(d, {{&*s.qh, 0}, {&*s.kh, 0}, {&*s.vh, 0}, {&*s.ctxh, 0}, {&*s.vt, 0}});
}

// The dense form of the attention: scores, softmax and values a piece of query rows at a time, from the head-major q, k and v into the head-major
// context. The only form that can report the probabilities (`capture`).
Status StageOps::dense_attention(const AttentionPlan& p, AttentionScratch& s, std::vector<BlockStage>* capture) {
  const std::uint64_t T = p.q_tokens, Tk = p.key_tokens;
  const std::uint64_t H = heads, d = head_dim;
  const std::uint64_t a = act_bytes();
  const auto named = [&](const char* base) { return std::string(base) + p.tag; };
  ZB_TRY("attention scratch", ensure_dense_scores(s));

  // scores, softmax and values, a block of query rows at a time. The scores are float32 and are never rounded to the activation type: the
  // engine's attention (a fused kernel, or its reference form) accumulates q.k in float32 and runs the softmax on those; only the
  // probabilities, once they exist, are stored in the activation type for the product with the values. Rounding the scores to bfloat16
  // first shifts every probability by up to 2^-9 of the score's size, which at attention logits of a few tens is a few percent.
  const bool narrow = act != DType::F32;
  const host::Buffer& probability_buffer = narrow ? *s.probs : *s.scores;
  const std::uint64_t rows_per_piece = score_rows(T, Tk);
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  std::vector<float> probs;
  if (capture) probs.resize(static_cast<std::size_t>(H * T * Tk));
  for (std::uint64_t q0 = 0; q0 < T; q0 += rows_per_piece) {
    const std::uint64_t rows = std::min(rows_per_piece, T - q0);

    GemmShape scores;
    scores.m = static_cast<std::int64_t>(rows);
    scores.n = static_cast<std::int64_t>(Tk);
    scores.k = static_cast<std::int64_t>(d);
    scores.batch = static_cast<std::int64_t>(H);
    scores.trans_b = true;
    scores.a = scores.b = act;
    scores.c = DType::F32;
    scores.lda = scores.ldb = static_cast<std::int64_t>(d);
    scores.ldc = static_cast<std::int64_t>(Tk);
    scores.stride_a = static_cast<std::int64_t>(T * d);
    scores.stride_b = static_cast<std::int64_t>(Tk * d);
    scores.stride_c = static_cast<std::int64_t>(rows * Tk);
    scores.alpha = scale;
    ZB_TRY("attention scores", gemm(scores, {&*s.qh, q0 * d * a}, {&*s.kh, 0}, {&*s.scores, 0}));

    zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, Tk);
    if (narrow) {
      softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
      softmax.aux_dtype = code(act);
      ZB_TRY("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&probability_buffer, 0}}));
    } else {
      ZB_TRY("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));
    }

    if (capture) {
      ZB_TRY("capture probabilities", ctx->synchronize());
      std::vector<std::byte> bytes(static_cast<std::size_t>(H * rows * Tk * a));
      ZB_TRY("capture probabilities", ctx->download(probability_buffer, 0, bytes));
      const std::vector<float> piece = decode(act, bytes);
      for (std::uint64_t h = 0; h < H; ++h) {
        std::memcpy(probs.data() + (h * T + q0) * Tk, piece.data() + h * rows * Tk, rows * Tk * sizeof(float));
      }
    }

    GemmShape values;
    values.m = static_cast<std::int64_t>(rows);
    values.n = static_cast<std::int64_t>(d);
    values.k = static_cast<std::int64_t>(Tk);
    values.batch = static_cast<std::int64_t>(H);
    values.a = values.b = values.c = act;
    values.lda = static_cast<std::int64_t>(Tk);
    values.ldb = static_cast<std::int64_t>(d);
    values.ldc = static_cast<std::int64_t>(d);
    values.stride_a = static_cast<std::int64_t>(rows * Tk);
    values.stride_b = static_cast<std::int64_t>(Tk * d);
    values.stride_c = static_cast<std::int64_t>(T * d);
    ZB_TRY("attention values", gemm(values, {&probability_buffer, 0}, {&*s.vh, 0}, {&*s.ctxh, q0 * d * a}));
  }
  if (capture) capture->push_back({named("probs"), std::move(probs)});
  return {};
}

Status StageOps::attention(const AttentionPlan& p, AttentionScratch& s, std::vector<BlockStage>* capture) {
  const std::uint64_t T = p.q_tokens, Tk = p.key_tokens;
  const std::uint64_t in = inner(), H = heads;
  const bool rotated = p.q_cos != nullptr && p.q_sin != nullptr;
  const auto named = [&](const char* base) { return std::string(base) + p.tag; };
  const LinearDevice& lq = *p.q;
  const LinearDevice& lk = *p.k;
  const LinearDevice& lv = *p.v;
  const LinearDevice& lo = *p.out;
  const LinearDevice& lg = *p.gate;

  // projections
  ZB_TRY("query projection", linear(lq, *p.q_input, T, *s.qlin, act));
  if (capture) ZB_TRY("capture query projection", take(*capture, named("q_proj"), *s.qlin, T * in, act));
  ZB_TRY("key projection", linear(lk, *p.kv_input, Tk, *s.klin, act));
  if (capture) ZB_TRY("capture key projection", take(*capture, named("k_proj"), *s.klin, Tk * in, act));
  ZB_TRY("value projection", linear(lv, *p.kv_input, Tk, *s.vlin, act));
  if (capture) ZB_TRY("capture value projection", take(*capture, named("v_proj"), *s.vlin, Tk * in, act));
  ZB_TRY("gate projection", linear(lg, *p.q_input, T, *s.gate, kAux));
  if (capture) ZB_TRY("capture gate logits", take(*capture, named("gate_logits"), *s.gate, T * H, kAux));

  // q and k: RMS over every head with a learned weight, then RoPE (where the plan has tables)
  ZB_TRY("query norm", rms_weighted(*s.qlin, T, in, *p.q_norm));
  if (capture) ZB_TRY("capture query norm", take(*capture, named("qn"), *s.qlin, T * in, act));
  ZB_TRY("key norm", rms_weighted(*s.klin, Tk, in, *p.k_norm));
  if (capture) ZB_TRY("capture key norm", take(*capture, named("kn"), *s.klin, Tk * in, act));
  ZB_TRY("query heads", heads_split(*s.qlin, *s.qh, T, p.q_cos, p.q_sin));
  ZB_TRY("key heads", heads_split(*s.klin, *s.kh, Tk, p.k_cos, p.k_sin));
  ZB_TRY("value heads", heads_split(*s.vlin, *s.vh, Tk, nullptr, nullptr));
  if (capture && rotated) {
    ZB_TRY("capture rotated query", take_heads_as_tokens(*capture, named("qr"), *s.qh, T));
    ZB_TRY("capture rotated key", take_heads_as_tokens(*capture, named("kr"), *s.kh, Tk));
  }

  // softmax(q k^T / sqrt(d)) v for every head, into the head-major context: the fused operation where the stage runs it, else the dense form
  Result<bool> fused = use_flash(capture != nullptr);
  if (!fused) return stage_error("attention", std::move(fused).take_error());
  if (fused.value()) {
    ZB_TRY("attention", flash_attention(s, T, Tk));
  } else {
    ZB_TRY("attention", dense_attention(p, s, capture));
  }

  // heads side by side, each scaled by 2 * sigmoid(gate logit), then the output projection
  ZB_TRY("heads merge", heads_merge_gated(*s.ctxh, *s.core, T, *s.gate));
  if (capture) ZB_TRY("capture merged heads", take(*capture, named("core"), *s.core, T * in, act));
  ZB_TRY("output projection", linear(lo, *s.core, T, *p.result, act));
  if (capture) ZB_TRY("capture attention output", take(*capture, named("a"), *p.result, T * lo.out, act));
  return {};
}

#undef ZB_TRY

}  // namespace zethus::ltx25::detail

namespace zethus::ltx25 {

// The devices whose Auto is the fast form of the LTX stages (W8A8 linears here, the fused attention in StageOps::auto_takes_flash): an NVIDIA part (sm_<major><minor>)
// and the Radeon RX 9070 XT (gfx1201, whose RDNA4 kernels the owner asked to be the default: M1-021, M1-022). One list for both choices, because both were judged on a
// device together. The 7900 XTX (gfx1100) and every other backend keep the reference numerics they were qualified with.
bool architecture_takes_fast_ltx_by_default(std::string_view architecture) noexcept {
  return architecture.starts_with("sm_") || architecture == "gfx1201";
}

bool architecture_takes_w8a8_by_default(std::string_view architecture) noexcept { return architecture_takes_fast_ltx_by_default(architecture); }

StageLayerCounts stage_layer_counts() noexcept {
  StageLayerCounts counts;
  counts.int8_rows = detail::g_stage_layers_int8_rows.load(std::memory_order_relaxed);
  counts.decoded = detail::g_stage_layers_decoded.load(std::memory_order_relaxed);
  return counts;
}

}  // namespace zethus::ltx25
