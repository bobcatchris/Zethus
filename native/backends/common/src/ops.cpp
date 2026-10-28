#include "zethus/backend/ops.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <utility>

#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

Error invalid(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

Result<DType> dtype_from_code(const char* field, std::int32_t code) {
  if (code < static_cast<std::int32_t>(DType::F32) || code > static_cast<std::int32_t>(DType::F8E5M2)) {
    return invalid(strf("op: %s is not a known dtype code (got %d)", field, code));
  }
  return static_cast<DType>(code);
}

constexpr std::uint32_t kRowNormFlags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE |
                                        ZETHUS_ROWNORM_SHIFT | ZETHUS_ROWNORM_SCALE_PLUS_ONE;

std::uint32_t defined_flags(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return kRowNormFlags;
    case OpKind::HeadsSplit: return ZETHUS_HEADS_SPLIT_ROPE;
    case OpKind::HeadsMerge: return ZETHUS_HEADS_MERGE_GATE;
    case OpKind::SoftmaxRows: return ZETHUS_SOFTMAX_OUTPUT_AUX;
    default: return 0;
  }
}

bool uses_heads(OpKind kind) noexcept { return kind == OpKind::HeadsSplit || kind == OpKind::HeadsMerge; }
}  // namespace

bool op_uses_aux(OpKind kind, std::uint32_t flags) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return (flags & (ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SHIFT)) != 0;
    case OpKind::BiasAdd:
    case OpKind::GatedResidual: return true;
    case OpKind::HeadsSplit: return (flags & ZETHUS_HEADS_SPLIT_ROPE) != 0;
    case OpKind::HeadsMerge: return (flags & ZETHUS_HEADS_MERGE_GATE) != 0;
    case OpKind::SoftmaxRows: return (flags & ZETHUS_SOFTMAX_OUTPUT_AUX) != 0;  // aux_dtype is the type of y
    case OpKind::GeluTanh: return false;
  }
  return false;
}

namespace {

// A float32 the descriptor's double stands for. A double that is finite but beyond float32's range is
// rejected rather than turned into an infinity.
Result<float> to_float32(const char* field, double value) {
  if (!std::isfinite(value)) return invalid(strf("op: %s must be finite", field));
  const float narrowed = static_cast<float>(value);
  if (!std::isfinite(narrowed)) return invalid(strf("op: %s = %g does not fit in float32", field, value));
  return narrowed;
}

Result<OpBuffer> buffer(const char* name, DType type, std::initializer_list<std::int64_t> dims, bool written,
                        int in_place_with) {
  std::uint64_t elements = 1;
  for (std::int64_t dim : dims) {
    const auto d = checked::to_u64(dim);
    const auto next = d ? checked::mul(elements, *d) : std::nullopt;
    if (!next) return invalid(strf("op: the extent of %s overflows 64 bits", name));
    elements = *next;
  }
  const auto bytes = checked::mul(elements, static_cast<std::uint64_t>(dtype_size(type)));
  if (!bytes) return invalid(strf("op: the byte extent of %s overflows 64 bits", name));
  OpBuffer out;
  out.name = name;
  out.type = type;
  out.elements = elements;
  out.bytes = *bytes;
  out.written = written;
  out.in_place_with = in_place_with;
  return out;
}

}  // namespace

const char* op_kind_name(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return "ROW_NORM";
    case OpKind::BiasAdd: return "BIAS_ADD";
    case OpKind::GeluTanh: return "GELU_TANH";
    case OpKind::SoftmaxRows: return "SOFTMAX_ROWS";
    case OpKind::HeadsSplit: return "HEADS_SPLIT";
    case OpKind::HeadsMerge: return "HEADS_MERGE";
    case OpKind::GatedResidual: return "GATED_RESIDUAL";
  }
  return "unknown";
}

Result<OpProblem> validate_op_desc(const zethus_op_desc* desc) {
  if (desc == nullptr) return invalid("op: the descriptor is null");
  if (desc->struct_size < sizeof(zethus_op_desc)) {
    return invalid(strf("op: descriptor struct_size %u is smaller than the 1.1 layout (%zu bytes)",
                        static_cast<unsigned>(desc->struct_size), sizeof(zethus_op_desc)));
  }
  if (desc->reserved != 0) return invalid(strf("op: reserved must be 0 (got %d)", static_cast<int>(desc->reserved)));
  if (desc->kind <= ZETHUS_OP_INVALID) return invalid(strf("op: kind must be set (got %d)", static_cast<int>(desc->kind)));
  if (desc->kind > ZETHUS_OP_GATED_RESIDUAL) {
    return make_error(Errc::Unsupported, strf("op: kind %d is not an operation this backend knows", static_cast<int>(desc->kind)));
  }

  OpProblem p;
  p.kind = static_cast<OpKind>(desc->kind);
  const char* kind_name = op_kind_name(p.kind);

  if ((desc->flags & ~defined_flags(p.kind)) != 0) {
    return invalid(strf("op: %s does not define flag bits 0x%x (got flags 0x%x)", kind_name,
                        static_cast<unsigned>(desc->flags & ~defined_flags(p.kind)), static_cast<unsigned>(desc->flags)));
  }
  p.flags = desc->flags;

  auto dtype = dtype_from_code("dtype", desc->dtype);
  if (!dtype) return std::move(dtype).take_error();
  p.dtype = dtype.value();
  if (op_uses_aux(p.kind, p.flags)) {
    auto aux = dtype_from_code("aux_dtype", desc->aux_dtype);
    if (!aux) return std::move(aux).take_error();
    p.aux_dtype = aux.value();
  } else if (desc->aux_dtype != ZETHUS_DTYPE_INVALID) {
    return invalid(strf("op: %s with these flags takes no vectors or tables, so aux_dtype must be 0 (got %d)", kind_name,
                        static_cast<int>(desc->aux_dtype)));
  }

  // Extents: the ones the operation uses are at least 1, the others are 0.
  const bool heads_op = uses_heads(p.kind);
  const struct {
    const char* name;
    std::int64_t value;
    bool used;
  } extents[] = {{"rows", desc->rows, true},
                 {"cols", desc->cols, !heads_op},
                 {"heads", desc->heads, heads_op},
                 {"head_dim", desc->head_dim, heads_op}};
  for (const auto& e : extents) {
    if (e.used && e.value < 1) {
      return invalid(strf("op: %s needs %s of at least 1 (got %lld); a zero-sized operation is rejected", kind_name, e.name,
                          static_cast<long long>(e.value)));
    }
    if (!e.used && e.value != 0) {
      return invalid(strf("op: %s does not use %s, it must be 0 (got %lld)", kind_name, e.name, static_cast<long long>(e.value)));
    }
  }
  p.rows = desc->rows;
  p.cols = desc->cols;
  p.heads = desc->heads;
  p.head_dim = desc->head_dim;

  // Kind specific rules.
  const bool wants_eps = p.kind == OpKind::RowNorm && p.has(ZETHUS_ROWNORM_RMS);
  const bool wants_scalar = p.kind == OpKind::HeadsMerge && p.has(ZETHUS_HEADS_MERGE_GATE);
  if (p.kind == OpKind::RowNorm) {
    if (p.flags == 0) return invalid("op: ROW_NORM with no flag would be a copy; it is rejected");
    if (p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE) && !p.has(ZETHUS_ROWNORM_SCALE)) {
      return invalid("op: ROW_NORM SCALE_PLUS_ONE needs SCALE");
    }
  }
  if (p.kind == OpKind::HeadsSplit && p.has(ZETHUS_HEADS_SPLIT_ROPE) && p.head_dim % 2 != 0) {
    return invalid(strf("op: HEADS_SPLIT with ROPE_SPLIT needs an even head_dim (got %lld)", static_cast<long long>(p.head_dim)));
  }

  if (wants_eps) {
    auto eps = to_float32("eps", desc->eps);
    if (!eps) return std::move(eps).take_error();
    if (eps.value() < 0.0f) return invalid(strf("op: eps must be >= 0 (got %g)", desc->eps));
    p.eps = eps.value();
  } else if (desc->eps != 0.0) {
    return invalid(strf("op: %s without RMS does not use eps, it must be 0 (got %g)", kind_name, desc->eps));
  }
  if (wants_scalar) {
    auto scalar = to_float32("scalar", desc->scalar);
    if (!scalar) return std::move(scalar).take_error();
    p.scalar = scalar.value();
  } else if (desc->scalar != 0.0) {
    return invalid(strf("op: %s without a gate does not use scalar, it must be 0 (got %g)", kind_name, desc->scalar));
  }
  return p;
}

Result<std::vector<OpBuffer>> op_buffers(const OpProblem& p) {
  std::vector<OpBuffer> out;
  out.reserve(ZETHUS_OP_MAX_BUFFERS);
  auto add = [&](Result<OpBuffer> b) -> Status {
    if (!b) return std::move(b).take_error();
    out.push_back(b.value());
    return {};
  };
  const std::int64_t rows = p.rows, cols = p.cols, heads = p.heads, d = p.head_dim;
  switch (p.kind) {
    case OpKind::RowNorm: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_ROWNORM_WEIGHT)) {
        if (Status s = add(buffer("weight", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      if (p.has(ZETHUS_ROWNORM_SCALE)) {
        if (Status s = add(buffer("scale", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      if (p.has(ZETHUS_ROWNORM_SHIFT)) {
        if (Status s = add(buffer("shift", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::BiasAdd: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("bias", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::GeluTanh: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::SoftmaxRows: {
      // With OUTPUT_AUX y has the type aux_dtype; it can only be x (the same range) when the two types are the same.
      const DType y_type = p.has(ZETHUS_SOFTMAX_OUTPUT_AUX) ? p.aux_dtype : p.dtype;
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", y_type, {rows, cols}, true, y_type == p.dtype ? 0 : -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::HeadsSplit: {
      if (Status s = add(buffer("x", p.dtype, {rows, heads, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {heads, rows, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_HEADS_SPLIT_ROPE)) {
        if (Status s = add(buffer("cos", p.aux_dtype, {heads, rows, d / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
        if (Status s = add(buffer("sin", p.aux_dtype, {heads, rows, d / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::HeadsMerge: {
      if (Status s = add(buffer("x", p.dtype, {heads, rows, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, heads, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_HEADS_MERGE_GATE)) {
        if (Status s = add(buffer("gate", p.aux_dtype, {rows, heads}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::GatedResidual: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("a", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("gate", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
  }
  return out;
}

std::string describe_op(const OpProblem& p) {
  std::string flags;
  auto note = [&](bool on, const char* text) {
    if (!on) return;
    if (!flags.empty()) flags += '|';
    flags += text;
  };
  switch (p.kind) {
    case OpKind::RowNorm:
      note(p.has(ZETHUS_ROWNORM_RMS), "RMS");
      note(p.has(ZETHUS_ROWNORM_WEIGHT), "WEIGHT");
      note(p.has(ZETHUS_ROWNORM_SCALE), "SCALE");
      note(p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE), "SCALE_PLUS_ONE");
      note(p.has(ZETHUS_ROWNORM_SHIFT), "SHIFT");
      break;
    case OpKind::HeadsSplit: note(p.has(ZETHUS_HEADS_SPLIT_ROPE), "ROPE_SPLIT"); break;
    case OpKind::HeadsMerge: note(p.has(ZETHUS_HEADS_MERGE_GATE), "GATE"); break;
    case OpKind::SoftmaxRows: note(p.has(ZETHUS_SOFTMAX_OUTPUT_AUX), "OUTPUT_AUX"); break;
    default: break;
  }
  std::string text = strf("%s %s", op_kind_name(p.kind), dtype_name(p.dtype));
  if (op_uses_aux(p.kind, p.flags)) text += strf(" (aux %s)", dtype_name(p.aux_dtype));
  if (uses_heads(p.kind)) {
    text += strf(" tokens=%lld heads=%lld head_dim=%lld", static_cast<long long>(p.rows), static_cast<long long>(p.heads),
                 static_cast<long long>(p.head_dim));
  } else {
    text += strf(" rows=%lld cols=%lld", static_cast<long long>(p.rows), static_cast<long long>(p.cols));
  }
  if (!flags.empty()) text += " flags=" + flags;
  return text;
}

std::uint64_t op_max_elements(const std::vector<OpBuffer>& buffers) noexcept {
  std::uint64_t most = 0;
  for (const OpBuffer& b : buffers) most = std::max(most, b.elements);
  return most;
}

}  // namespace zethus::backend
