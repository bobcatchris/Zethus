#include "ltx25_dense.hpp"

#include "ltx25_weight_load.hpp"  // Z-820 O2: weight_block_elements() and ask_weights()

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25::detail {

void silu(std::vector<float>& values) {
  for (float& x : values) x = x / (1.0F + std::exp(-x));
}

Result<host::Buffer> upload_values(host::Context& ctx, DType type, std::span<const float> values) {
  Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(values.size() * dtype_size(type), 16));
  if (!buffer) return std::move(buffer).take_error();
  const std::vector<std::byte> bytes = encode(type, values);
  if (Status s = ctx.upload(buffer.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
  return buffer;
}

Result<std::vector<float>> run_dense(host::Context& ctx, const std::string& gemm_implementation, DType act, const Dense& layer,
                                     std::span<const float> input, std::uint64_t rows) {
  if (input.size() != rows * layer.in) {
    return make_error(Errc::Internal, strf("a layer of %u inputs was given %zu values for %llu rows", layer.in, input.size(),
                                           static_cast<unsigned long long>(rows)));
  }
  Result<host::Buffer> src = upload_values(ctx, act, input);
  if (!src) return std::move(src).take_error();
  const std::uint64_t out_bytes = rows * layer.out * dtype_size(act);
  Result<host::Buffer> dst = ctx.allocate(std::max<std::uint64_t>(out_bytes, 16));
  if (!dst) return std::move(dst).take_error();

  GemmShape g;
  g.m = static_cast<std::int64_t>(rows);
  g.n = layer.out;
  g.k = layer.in;
  g.trans_b = true;
  g.a = g.b = g.c = act;
  g.lda = g.ldb = layer.in;
  g.ldc = layer.out;
  if (act != DType::F32) {
    // A narrow product with a bias: the bias is summed in before the one rounding, as the engine's fused product does it.
    if (!layer.bias_act) return make_error(Errc::Internal, "a narrow head layer was uploaded without its bias in the activation type");
    Result<host::Buffer> ones = upload_values(ctx, act, std::vector<float>(static_cast<std::size_t>(rows), 1.0F));
    if (!ones) return std::move(ones).take_error();
    if (Status s = run_biased_gemm(ctx, gemm_implementation, g, {&src.value(), 0}, {&*layer.weight, 0}, {&dst.value(), 0}, ones.value(), *layer.bias_act);
        !s.ok()) {
      return std::move(s).take_error();
    }
  } else {
    if (Status s = run_gemm(ctx, gemm_implementation, g, {&src.value(), 0}, {&*layer.weight, 0}, {&dst.value(), 0}); !s.ok()) {
      return std::move(s).take_error();
    }
    if (layer.bias) {
      zethus_op_desc d = op_desc(ZETHUS_OP_BIAS_ADD, act, rows, layer.out);
      d.aux_dtype = code(kAux);
      const host::BufferRef refs[] = {{&dst.value(), 0}, {&dst.value(), 0}, {&*layer.bias, 0}};
      if (Status s = ctx.op(d, refs); !s.ok()) return std::move(s).take_error();
    }
  }
  // the adapters beside the layer, added to the finished product from the input as it came (the head's layers run once a pass: the scratch is
  // made here)
  if (!layer.branches.empty()) {
    std::optional<host::Buffer> scratch;
    if (Status s = add_device_branches(ctx, gemm_implementation, act, layer.branches, layer.in, layer.out, src.value(), rows, dst.value(), act,
                                       scratch);
        !s.ok()) {
      return std::move(s).take_error();
    }
  }
  if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
  std::vector<std::byte> bytes(static_cast<std::size_t>(out_bytes));
  if (Status s = ctx.download(dst.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
  return decode(act, bytes);
}

Result<Dense> upload_dense_encoded(host::Context& ctx, DType act, const std::string& what, const EncodedLinear& e,
                                   std::uint64_t want_out, std::uint64_t want_in, const std::function<bool()>* cancel,
                                   const char* site) {
  if (e.storage != act) {
    return make_error(Errc::Unsupported, strf("%s is stored as %s, not the activation's %s: there is no direct upload for it",
                                              what.c_str(), dtype_name(e.storage), dtype_name(act)));
  }
  if (e.rotation_group != 0) {
    return make_error(Errc::Unsupported, strf("%s carries a ConvRot rotation; the model's head layers are plain floating-point layers", what.c_str()));
  }
  const std::uint64_t element_bytes = dtype_size(e.storage);
  if (e.weight_data().size() != want_out * want_in * element_bytes) {
    return make_error(Errc::InvalidArgument, strf("%s holds %llu weight bytes, expected %llu", what.c_str(),
                                                  static_cast<unsigned long long>(e.weight_data().size()),
                                                  static_cast<unsigned long long>(want_out * want_in * element_bytes)));
  }
  if (e.bias.size() != want_out) {
    return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %llu (every head layer has a bias)", what.c_str(),
                                                  static_cast<unsigned long long>(e.bias.size()),
                                                  static_cast<unsigned long long>(want_out)));
  }
  // the weight, straight from the mapping, a block at a time: no float32 staging copy, the cancel asked between blocks
  Result<host::Buffer> weight = ctx.allocate(std::max<std::uint64_t>(e.weight_data().size(), 16));
  if (!weight) {
    Error err = std::move(weight).take_error();
    err.message = what + ": " + err.message;
    return err;
  }
  const std::span<const std::byte> bytes = e.weight_data();
  const std::uint64_t block = std::max<std::uint64_t>(weight_block_elements(), 1) * element_bytes;
  for (std::uint64_t at = 0; at < bytes.size(); at += block) {
    if (at != 0) {
      if (Status s = ask_weights(cancel, site); !s.ok()) return std::move(s).take_error();
    }
    const std::uint64_t count = std::min<std::uint64_t>(block, bytes.size() - at);
    if (Status s = ctx.upload(weight.value(), at, bytes.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(count)));
        !s.ok()) {
      Error err = std::move(s).take_error();
      err.message = what + ": " + err.message;
      return err;
    }
  }
  // the bias in the type the product is stored in: a narrow product sums it in before the one rounding; a float32 one adds it after.
  Result<host::Buffer> bias = upload_values(ctx, act != DType::F32 ? act : kAux, e.bias);
  if (!bias) {
    Error err = std::move(bias).take_error();
    err.message = what + " bias: " + err.message;
    return err;
  }
  Dense dense;
  dense.weight.emplace(std::move(weight).value());
  if (act != DType::F32) {
    dense.bias_act.emplace(std::move(bias).value());
  } else {
    dense.bias.emplace(std::move(bias).value());
  }
  dense.out = static_cast<std::uint32_t>(want_out);
  dense.in = static_cast<std::uint32_t>(want_in);
  return dense;
}

Result<Dense> upload_dense(host::Context& ctx, DType act, const std::string& what, const LinearWeights& w, std::uint64_t want_out,
                           std::uint64_t want_in) {
  if (w.out_features != want_out || w.in_features != want_in) {
    return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the model's dimensions need [%llu, %llu]", what.c_str(), w.out_features,
                                                  w.in_features, static_cast<unsigned long long>(want_out),
                                                  static_cast<unsigned long long>(want_in)));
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
  Result<host::Buffer> weight = upload_values(ctx, act, w.weight);
  if (!weight) {
    Error e = std::move(weight).take_error();
    e.message = what + ": " + e.message;
    return e;
  }
  // The bias in the type the product is stored in: a narrow product sums it in before the one rounding; a float32 one adds it after.
  Result<host::Buffer> bias = upload_values(ctx, act != DType::F32 ? act : kAux, w.bias);
  if (!bias) {
    Error e = std::move(bias).take_error();
    e.message = what + " bias: " + e.message;
    return e;
  }
  Dense dense;
  dense.weight.emplace(std::move(weight).value());
  if (act != DType::F32) {
    dense.bias_act.emplace(std::move(bias).value());
  } else {
    dense.bias.emplace(std::move(bias).value());
  }
  dense.out = w.out_features;
  dense.in = w.in_features;
  return dense;
}

Status attach_dense_branches(host::Context& ctx, DType act, const std::string& what, Dense& layer, std::span<const LowRankFactors> factors) {
  return fill_device_branches(ctx, act, layer.branches, what, layer.out, layer.in, factors, false, 0);
}

}  // namespace zethus::ltx25::detail
