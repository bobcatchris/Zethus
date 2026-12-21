// ROTATE_QUANT_INT8 and DEQUANT_ACC (ABI 1.9) on the host: the descriptor rules, the buffer lists, and the arithmetic the host reference
// defines, which is the arithmetic of the engine's int8 layers (QLinearInt8ConvRot on a gfx1100 card: the rotate-and-quantize kernel of
// comfy_kitchen, then the Argon int8 product with its dequantizing epilogue). None of it touches a plugin, a device or a vendor library, so
// every build runs it. The cards' kernels are held to this reference by hip_w8a8_test.
//
// What is held:
//   * the descriptors say what the operations are (kinds 25 and 26, the 1.1 fields, scalar = the rotation group), and a request that is not
//     what the kernels compute is Unsupported, not malformed;
//   * the buffer lists name the operands with the extents the header gives them;
//   * the rotation is the matrix product kron(h4, h4, h4, h4) / 16 of the header, rounded to bf16: held to a float64 product against the
//     explicitly built matrix (the reference adds in four butterfly stages, the test sums 256 terms), exactly for the inputs whose float32
//     sums are exact, and within the rounding of a float32 sum for random ones; a one-hot row rotates to a row of +-1/16;
//   * the scale and the quantization are the definition: scale = max(amax, 1e-10) * (1/127), q = rint(r * 127 * (1/amax)) with ties to even,
//     a row of zeros has the scale 1e-10/127 and quantizes to zeros, a group's rotation does not depend on the groups beside it;
//   * against the quantizer the engine ran (native/tests/data/h3_w8a8_golden.safetensors, written from the Python engine's own kernel on the
//     card before that engine was deleted, 2026-12-20): the reference's scale for rows of the three widths FastH3 uses (5376, 7168, 14336) agrees on every
//     row, and its q on all but about one value in ten thousand, which sit at exact rounding ties (see that test);
//   * DEQUANT_ACC is (float32(acc) * row_scale) * col_scale rounded once to the result's type, held to the bit against the same product
//     written again and against the engine's Argon epilogue (the golden holds a 128 x 128 x 1024 product and the bf16 it returned).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 9u, "ROTATE_QUANT_INT8 and DEQUANT_ACC are ABI 1.9 operations");

namespace {

// xorshift64*: the same numbers on every platform and compiler.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  // Uniform in [-1, 1).
  float unit() { return static_cast<float>(static_cast<double>(next() >> 11) / 4503599627370496.0 - 1.0); }
  // A standard normal (Box-Muller; the values only need to be spread like a model's activations).
  float normal() {
    const double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }

 private:
  std::uint64_t state_;
};

constexpr int kH4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};

// R[i][j] of the header: the product of h4 over the four base-4 digits of i and j, over 16.
double rotation_entry(int i, int j) {
  double value = 1.0;
  for (int digit = 0; digit < 4; ++digit) value *= kH4[(i >> (2 * digit)) & 3][(j >> (2 * digit)) & 3];
  return value / 16.0;
}

// One row rotated the long way: a float64 sum of 256 products per value, and the rounding of that to bf16 (through float32, which is
// exact for the values the tests that call this with exact sums use, and the one rounding the header describes for the others).
std::vector<std::uint16_t> rotate_row_exact(const std::vector<std::uint16_t>& x) {
  static const std::vector<double> matrix = [] {
    std::vector<double> m(256 * 256);
    for (int i = 0; i < 256; ++i) {
      for (int j = 0; j < 256; ++j) m[static_cast<std::size_t>(i * 256 + j)] = rotation_entry(i, j);
    }
    return m;
  }();
  std::vector<std::uint16_t> out(x.size());
  for (std::size_t g = 0; g < x.size(); g += 256) {
    for (int j = 0; j < 256; ++j) {
      double sum = 0.0;
      for (int i = 0; i < 256; ++i) sum += static_cast<double>(bf16_to_f32(x[g + static_cast<std::size_t>(i)])) * matrix[static_cast<std::size_t>(i * 256 + j)];
      out[g + static_cast<std::size_t>(j)] = f32_to_bf16(static_cast<float>(sum));
    }
  }
  return out;
}

// scale and q of the header from the rotated row: the definition, written again with the floats of the header.
struct Quantized {
  float scale{0.0f};
  std::vector<std::int8_t> q;
};

Quantized quantize_row(const std::vector<std::uint16_t>& rotated) {
  float amax = 1e-10f;
  bool non_finite = false;
  for (std::uint16_t bits : rotated) {
    const float val = bf16_to_f32(bits);
    if (!std::isfinite(val)) non_finite = true;
    else amax = std::max(amax, std::fabs(val));
  }
  Quantized out;
  out.q.assign(rotated.size(), 0);
  if (non_finite) {
    out.scale = std::numeric_limits<float>::quiet_NaN();
    return out;
  }
  out.scale = amax * (1.0f / 127.0f);
  const float inverse = 127.0f * (1.0f / amax);
  for (std::size_t c = 0; c < rotated.size(); ++c) {
    const float rounded = std::nearbyint(bf16_to_f32(rotated[c]) * inverse);
    out.q[c] = static_cast<std::int8_t>(std::min(std::max(rounded, -128.0f), 127.0f));
  }
  return out;
}

zethus_op_desc rotate_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_ROTATE_QUANT_INT8;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  d.scalar = 256.0;
  return d;
}

zethus_op_desc acc_desc(std::int64_t rows, std::int64_t cols, zethus_dtype out = ZETHUS_DTYPE_BF16) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_ACC;
  d.dtype = out;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  return d;
}

// Validates the descriptor, checks the operand count against its buffer list and runs the host reference.
Status run_host(const zethus_op_desc& d, const std::vector<void*>& pointers) {
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), pointers.size());
  OpOperands operands;
  operands.count = pointers.size();
  for (std::size_t i = 0; i < pointers.size(); ++i) operands.ptr[i] = pointers[i];
  return host_op_run(p.value(), operands);
}

struct RotateResult {
  std::vector<std::int8_t> q;
  std::vector<float> scale;
};

RotateResult run_rotate(const std::vector<std::uint16_t>& x, std::int64_t rows, std::int64_t cols, double scalar = 256.0) {
  RotateResult out;
  out.q.assign(static_cast<std::size_t>(rows * cols), 0x55);
  out.scale.assign(static_cast<std::size_t>(rows), -1.0f);
  zethus_op_desc desc = rotate_desc(rows, cols);
  desc.scalar = scalar;
  ZT_REQUIRE_OK(run_host(desc, {const_cast<std::uint16_t*>(x.data()), out.q.data(), out.scale.data()}));
  return out;
}

std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

std::filesystem::path data_file(const char* name) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / name; }

// The tensors of the committed golden, by name.
class Golden {
 public:
  Golden() {
    Result<SafetensorsFile> file = SafetensorsFile::open(data_file("h3_w8a8_golden.safetensors"));
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
  }
  template <class T>
  std::vector<T> read(const std::string& name, DType want, std::vector<std::int64_t>* shape = nullptr) const {
    const TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    if (info->dtype != want) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' has another type than the test reads");
    Result<std::span<const std::byte>> data = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(data);
    std::vector<T> out(static_cast<std::size_t>(info->element_count));
    ZT_REQUIRE_EQ(data.value().size(), out.size() * sizeof(T));
    std::memcpy(out.data(), data.value().data(), data.value().size());
    if (shape != nullptr) {
      const std::span<const std::uint64_t> dims = info->shape();
      shape->assign(dims.begin(), dims.end());
    }
    return out;
  }

 private:
  std::optional<SafetensorsFile> file_;
};

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptors

ZT_TEST(w8a8_ops, kinds_25_and_26_follow_dequant_int8) {
  ZT_CHECK_EQ(static_cast<int>(ZETHUS_OP_ROTATE_QUANT_INT8), 25);
  ZT_CHECK_EQ(static_cast<int>(ZETHUS_OP_DEQUANT_ACC), 26);
  ZT_CHECK_EQ(static_cast<int>(OpKind::RotateQuantInt8), static_cast<int>(OpKind::DequantInt8) + 1);
  ZT_CHECK_EQ(static_cast<int>(OpKind::DequantAcc), static_cast<int>(OpKind::RotateQuantInt8) + 1);
  ZT_CHECK_EQ(std::string(op_kind_name(OpKind::RotateQuantInt8)), std::string("ROTATE_QUANT_INT8"));
  ZT_CHECK_EQ(std::string(op_kind_name(OpKind::DequantAcc)), std::string("DEQUANT_ACC"));
  ZT_CHECK(op_uses_aux(OpKind::RotateQuantInt8, 0));
  ZT_CHECK(op_uses_aux(OpKind::DequantAcc, 0));
  ZT_CHECK(!op_is_attention(OpKind::RotateQuantInt8) && !op_is_veda_tiles(OpKind::DequantAcc));
}

ZT_TEST(w8a8_ops, a_good_rotate_descriptor_becomes_a_problem_with_three_buffers) {
  const zethus_op_desc d = rotate_desc(5, 768);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::RotateQuantInt8);
  ZT_CHECK(p.value().dtype == DType::BF16);
  ZT_CHECK(p.value().aux_dtype == DType::F32);
  ZT_CHECK_EQ(p.value().rows, 5);
  ZT_CHECK_EQ(p.value().cols, 768);
  ZT_CHECK_EQ(p.value().scalar, 256.0f);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 3u);
  const char* names[] = {"x", "q", "scale"};
  const DType types[] = {DType::BF16, DType::I8, DType::F32};
  const std::uint64_t elements[] = {5u * 768u, 5u * 768u, 5u};
  const std::uint64_t bytes[] = {5u * 768u * 2u, 5u * 768u, 5u * 4u};
  for (std::size_t i = 0; i < 3; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, bytes[i]);
    ZT_CHECK_EQ(b.value()[i].written, i != 0);
    ZT_CHECK_EQ(b.value()[i].in_place_with, -1);
  }
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("ROTATE_QUANT_INT8") != std::string::npos);
  ZT_CHECK(text.find("cols=768") != std::string::npos);
  ZT_CHECK(text.find("group=256") != std::string::npos);
}

ZT_TEST(w8a8_ops, scalar_zero_quantizes_identity_rows_without_rotation) {
  for (const std::int64_t cols : {std::int64_t{37}, std::int64_t{300}, std::int64_t{3072}}) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(3 * cols));
    for (std::size_t i = 0; i < x.size(); ++i) {
      const int signed_value = static_cast<int>(i % 23) - 11;
      x[i] = f32_to_bf16(static_cast<float>(signed_value) * (i % 5 == 0 ? 0.001F : 0.75F));
    }
    // Non-finite values poison only their own row; the valid rows before and after stay exact.
    x[static_cast<std::size_t>(cols + 5)] = 0x7FC0;
    const RotateResult got = run_rotate(x, 3, cols, 0.0);
    for (std::int64_t r = 0; r < 3; ++r) {
      const std::vector<std::uint16_t> row(x.begin() + r * cols, x.begin() + (r + 1) * cols);
      const Quantized want = quantize_row(row);
      ZT_CHECK_EQ(bits_of(got.scale[static_cast<std::size_t>(r)]), bits_of(want.scale));
      ZT_CHECK_EQ(std::memcmp(got.q.data() + r * cols, want.q.data(), static_cast<std::size_t>(cols)), 0);
    }
  }
  const std::vector<std::uint16_t> zeros(37, 0);
  const RotateResult empty = run_rotate(zeros, 1, 37, 0.0);
  ZT_CHECK_EQ(bits_of(empty.scale[0]), bits_of(1e-10F * (1.0F / 127.0F)));
  for (const std::int8_t q : empty.q) ZT_CHECK_EQ(static_cast<int>(q), 0);

  zethus_op_desc bad = rotate_desc(1, 300);
  bad.scalar = 128.0;
  ZT_CHECK_ERR(validate_op_desc(&bad), Errc::Unsupported);
  bad.scalar = 256.0;
  ZT_CHECK_ERR(validate_op_desc(&bad), Errc::InvalidArgument);
}

ZT_TEST(w8a8_ops, a_good_dequant_acc_descriptor_becomes_a_problem_with_four_buffers) {
  const zethus_op_desc d = acc_desc(7, 96);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::DequantAcc);
  ZT_CHECK(p.value().dtype == DType::BF16);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 4u);
  const char* names[] = {"acc", "row_scale", "col_scale", "out"};
  const DType types[] = {DType::I32, DType::F32, DType::F32, DType::BF16};
  const std::uint64_t elements[] = {7u * 96u, 7u, 96u, 7u * 96u};
  const std::uint64_t sizes[] = {4u, 4u, 4u, 2u};
  for (std::size_t i = 0; i < 4; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * sizes[i]);
    ZT_CHECK_EQ(b.value()[i].written, i == 3);
    ZT_CHECK_EQ(b.value()[i].in_place_with, -1);
  }
  for (const zethus_dtype out : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16}) {
    const zethus_op_desc typed = acc_desc(2, 4, out);
    ZT_CHECK_OK(validate_op_desc(&typed));
  }
}

ZT_TEST(w8a8_ops, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64}) {
    zethus_op_desc d = rotate_desc(2, 256);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "ROTATE_QUANT_INT8");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64}) {
    zethus_op_desc d = rotate_desc(2, 256);
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "F32");
    d = acc_desc(2, 4);
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "F32");
  }
  zethus_op_desc identity = rotate_desc(2, 37);
  identity.scalar = 0.0;
  ZT_CHECK_OK(validate_op_desc(&identity));
  for (const double group : {64.0, 128.0, 512.0, 255.0}) {
    zethus_op_desc d = rotate_desc(2, 512);
    d.scalar = group;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "scalar");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32}) {
    const zethus_op_desc typed = acc_desc(2, 4, type);
    ZT_CHECK_ERR_MSG(validate_op_desc(&typed), Errc::Unsupported, "DEQUANT_ACC");
  }
}

ZT_TEST(w8a8_ops, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, zethus_op_desc d, auto edit) {
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  const zethus_op_desc rotate = rotate_desc(2, 512), acc = acc_desc(2, 4);
  bad("rotate: a flag", "flag", rotate, [](zethus_op_desc& d) { d.flags = 1; });
  bad("rotate: no aux_dtype", "aux_dtype", rotate, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("rotate: no rows", "rows", rotate, [](zethus_op_desc& d) { d.rows = 0; });
  bad("rotate: no cols", "cols", rotate, [](zethus_op_desc& d) { d.cols = 0; });
  bad("rotate: part of a group", "multiple of 256", rotate, [](zethus_op_desc& d) { d.cols = 300; });
  bad("rotate: 255 columns", "multiple of 256", rotate, [](zethus_op_desc& d) { d.cols = 255; });
  bad("rotate: heads", "heads", rotate, [](zethus_op_desc& d) { d.heads = 1; });
  bad("rotate: head_dim", "head_dim", rotate, [](zethus_op_desc& d) { d.head_dim = 128; });
  bad("rotate: eps", "eps", rotate, [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("rotate: a NaN group", "scalar", rotate, [](zethus_op_desc& d) { d.scalar = std::numeric_limits<double>::quiet_NaN(); });
  bad("rotate: a reserved field", "reserved", rotate, [](zethus_op_desc& d) { d.reserved = 1; });
  bad("rotate: a 1.2 geometry field", "geometry", rotate, [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("rotate: an attention field", "attention", rotate, [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad("rotate: a Veda field", "Veda", rotate, [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad("acc: a flag", "flag", acc, [](zethus_op_desc& d) { d.flags = 1; });
  bad("acc: no aux_dtype", "aux_dtype", acc, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("acc: no rows", "rows", acc, [](zethus_op_desc& d) { d.rows = 0; });
  bad("acc: no cols", "cols", acc, [](zethus_op_desc& d) { d.cols = 0; });
  bad("acc: heads", "heads", acc, [](zethus_op_desc& d) { d.heads = 1; });
  bad("acc: eps", "eps", acc, [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("acc: a scalar", "scalar", acc, [](zethus_op_desc& d) { d.scalar = 256.0; });
  bad("acc: a 1.2 geometry field", "geometry", acc, [](zethus_op_desc& d) { d.channels_in = 4; });

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed.
  for (const zethus_op_desc& wide : {rotate_desc(std::int64_t{1} << 62, 1 << 20), acc_desc(std::int64_t{1} << 62, 1 << 20)}) {
    const auto p = validate_op_desc(&wide);
    ZT_REQUIRE_OK(p);
    ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflow");
  }
}

ZT_TEST(w8a8_ops, a_1_1_sized_descriptor_carries_both_operations) {
  // Both operations read the 1.1 fields (rows, cols, dtype, aux_dtype and, for the rotation, scalar) and nothing else.
  for (zethus_op_desc d : {rotate_desc(2, 256), acc_desc(2, 4)}) {
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    ZT_CHECK_OK(validate_op_desc(&d));
  }
}

// ------------------------------------------------------------------------------------------- the rotation

ZT_TEST(w8a8_ops, a_one_hot_row_rotates_to_a_column_of_the_matrix) {
  // x = e_i: r[j] = R[i][j] = +-1/16 for every j, so amax = 1/16, scale = (1/16) * (1/127), and every q is +-127 with the sign of R[i][j].
  const std::int64_t cols = 512;
  std::vector<std::uint16_t> x(static_cast<std::size_t>(3 * cols), 0);
  const int hot[3] = {0, 37, 255};
  for (int r = 0; r < 3; ++r) {
    x[static_cast<std::size_t>(r * cols + hot[r])] = 0x3F80;      // 1.0 in the first group
    x[static_cast<std::size_t>(r * cols + 256 + hot[r])] = 0xBF80;  // -1.0 in the second
  }
  const RotateResult got = run_rotate(x, 3, cols);
  for (int r = 0; r < 3; ++r) {
    ZT_CHECK_EQ(bits_of(got.scale[static_cast<std::size_t>(r)]), bits_of((1.0f / 16.0f) * (1.0f / 127.0f)));
    int wrong = 0;
    for (int j = 0; j < 256; ++j) {
      const int sign = rotation_entry(hot[r], j) > 0 ? 1 : -1;
      if (got.q[static_cast<std::size_t>(r * cols + j)] != 127 * sign) ++wrong;
      if (got.q[static_cast<std::size_t>(r * cols + 256 + j)] != -127 * sign) ++wrong;
    }
    ZT_CHECK_EQ(wrong, 0);
  }
}

ZT_TEST(w8a8_ops, a_row_of_zeros_has_the_floor_scale_and_quantizes_to_zeros) {
  std::vector<std::uint16_t> x(static_cast<std::size_t>(2 * 256), 0);
  const RotateResult got = run_rotate(x, 2, 256);
  for (const float scale : got.scale) ZT_CHECK_EQ(bits_of(scale), bits_of(1e-10f * (1.0f / 127.0f)));
  for (const std::int8_t q : got.q) ZT_CHECK_EQ(static_cast<int>(q), 0);
}

ZT_TEST(w8a8_ops, inputs_whose_float32_sums_are_exact_give_the_matrix_product_bit_for_bit) {
  // Integers in [-8, 8]: every partial sum is an integer below 2^24 whatever the association, so the reference's butterflies and the test's
  // 256-term float64 sum are the same number, and what they differ in is only the rounding to bf16 (8 significant bits: sums of up to 2048
  // over 16 are rounded, on ties to even).
  Rng rng(7);
  const std::int64_t rows = 6, cols = 768;
  std::vector<std::uint16_t> x(static_cast<std::size_t>(rows * cols));
  for (std::uint16_t& v : x) v = f32_to_bf16(static_cast<float>(static_cast<int>(rng.unit() * 8.5f)));
  const RotateResult got = run_rotate(x, rows, cols);
  std::size_t wrong_q = 0, wrong_scale = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::vector<std::uint16_t> row(x.begin() + r * cols, x.begin() + (r + 1) * cols);
    const Quantized want = quantize_row(rotate_row_exact(row));
    if (bits_of(got.scale[static_cast<std::size_t>(r)]) != bits_of(want.scale)) ++wrong_scale;
    for (std::int64_t c = 0; c < cols; ++c) {
      if (got.q[static_cast<std::size_t>(r * cols + c)] != want.q[static_cast<std::size_t>(c)]) ++wrong_q;
    }
  }
  ZT_CHECK_EQ(wrong_scale, 0u);
  ZT_CHECK_EQ(wrong_q, 0u);
}

ZT_TEST(w8a8_ops, random_activations_agree_with_the_float64_product_but_for_float32_rounding) {
  // Normal values: the reference's float32 butterflies and the float64 sum differ in the last bits of the sum, and only an element whose
  // exact value lies within those bits of a bf16 rounding boundary rounds differently: a handful in a hundred thousand, one bf16 step.
  Rng rng(11);
  const std::int64_t rows = 8, cols = 1024;
  std::vector<std::uint16_t> x(static_cast<std::size_t>(rows * cols));
  for (std::uint16_t& v : x) v = f32_to_bf16(rng.normal());
  const RotateResult got = run_rotate(x, rows, cols);
  std::size_t flipped = 0, off_by_more = 0, scales_differ = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::vector<std::uint16_t> row(x.begin() + r * cols, x.begin() + (r + 1) * cols);
    const Quantized want = quantize_row(rotate_row_exact(row));
    if (bits_of(got.scale[static_cast<std::size_t>(r)]) != bits_of(want.scale)) ++scales_differ;
    for (std::int64_t c = 0; c < cols; ++c) {
      const int delta = got.q[static_cast<std::size_t>(r * cols + c)] - want.q[static_cast<std::size_t>(c)];
      if (delta != 0) ++flipped;
      if (std::abs(delta) > 1) ++off_by_more;
    }
  }
  std::printf("    [w8a8_ops] %zu of %lld q values and %zu of %lld scales differ from the float64 product\n", flipped, static_cast<long long>(rows * cols),
              scales_differ, static_cast<long long>(rows));
  ZT_CHECK_EQ(off_by_more, 0u);
  ZT_CHECK(flipped <= static_cast<std::size_t>(rows * cols / 500));
  ZT_CHECK(scales_differ <= 1u);
}

ZT_TEST(w8a8_ops, a_row_and_a_group_do_not_depend_on_their_neighbours) {
  Rng rng(13);
  const std::int64_t cols = 768;
  std::vector<std::uint16_t> x(static_cast<std::size_t>(4 * cols));
  for (std::uint16_t& v : x) v = f32_to_bf16(rng.normal());
  const RotateResult together = run_rotate(x, 4, cols);
  // each row alone
  for (std::int64_t r = 0; r < 4; ++r) {
    const std::vector<std::uint16_t> row(x.begin() + r * cols, x.begin() + (r + 1) * cols);
    const RotateResult alone = run_rotate(row, 1, cols);
    ZT_CHECK_EQ(bits_of(alone.scale[0]), bits_of(together.scale[static_cast<std::size_t>(r)]));
    ZT_CHECK_EQ(std::memcmp(alone.q.data(), together.q.data() + r * cols, static_cast<std::size_t>(cols)), 0);
  }
  // the rotation of a group is its own: zeroing the other groups leaves the group's values as they were relative to a common scale; with
  // all the energy in the first group the second group's q values are the rotation of its own inputs under the same scale only if the
  // groups were independent, which the one-hot test above holds; here, the same first group in two rows with different tails
  std::vector<std::uint16_t> a(static_cast<std::size_t>(2 * cols));
  for (std::int64_t c = 0; c < 256; ++c) a[static_cast<std::size_t>(c)] = a[static_cast<std::size_t>(cols + c)] = f32_to_bf16(rng.normal() * 4.0f);
  for (std::int64_t c = 256; c < cols; ++c) {
    a[static_cast<std::size_t>(c)] = f32_to_bf16(rng.normal() * 0.01f);
    a[static_cast<std::size_t>(cols + c)] = f32_to_bf16(rng.normal() * 0.02f);
  }
  const RotateResult pair = run_rotate(a, 2, cols);
  // the tails are far too small to set the maximum, so the two rows share their scale, and their first groups quantize identically
  ZT_CHECK_EQ(bits_of(pair.scale[0]), bits_of(pair.scale[1]));
  ZT_CHECK_EQ(std::memcmp(pair.q.data(), pair.q.data() + cols, 256), 0);
}

// ------------------------------------------------------------------------- the engine's quantizer (golden)

ZT_TEST(w8a8_ops, the_engines_rotate_quantize_kernel_agrees_with_the_reference_but_at_exact_rounding_ties) {
  // The scales agree on every row. The int8 values agree on all but about one in ten thousand, and what differs is by one step, at an element
  // whose scaled value is exactly k + 0.5 (a rotated value that is (2k + 1) / 254 of the row's maximum, half of it for one): which side the
  // engine's float32 product falls on there is its own arithmetic. None of 192 butterfly associations (24 stage orders, 8 ways of forming the
  // four-term sums) changes the count, no single float32 multiplier within ten ulps of 127 / amax reproduces every row, and neither do the
  // divisions r / (amax / 127), r / (amax * (1 / 127)) and (r / amax) * 127; the reference's 127 * (1 / amax) agrees with the engine most often.
  const Golden golden;
  std::size_t total = 0, differ = 0, off_by_more = 0, scales_differ = 0, rows_total = 0;
  for (const std::int64_t width : {std::int64_t{5376}, std::int64_t{7168}, std::int64_t{14336}}) {
    std::vector<std::int64_t> shape;
    const std::vector<std::uint16_t> x = golden.read<std::uint16_t>("x_" + std::to_string(width), DType::BF16, &shape);
    const std::vector<std::int8_t> q = golden.read<std::int8_t>("q_" + std::to_string(width), DType::I8);
    const std::vector<float> scale = golden.read<float>("xs_" + std::to_string(width), DType::F32);
    ZT_REQUIRE_EQ(shape.size(), 2u);
    ZT_REQUIRE_EQ(shape[1], width);
    const std::int64_t rows = shape[0];
    const RotateResult got = run_rotate(x, rows, width);
    std::size_t width_differ = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      if (bits_of(got.scale[static_cast<std::size_t>(r)]) != bits_of(scale[static_cast<std::size_t>(r)])) ++scales_differ;
      for (std::int64_t c = 0; c < width; ++c) {
        const int delta = got.q[static_cast<std::size_t>(r * width + c)] - q[static_cast<std::size_t>(r * width + c)];
        if (delta != 0) ++width_differ;
        if (std::abs(delta) > 1) ++off_by_more;
      }
    }
    std::printf("    [w8a8_ops] width %lld: %zu of %lld q values differ from the engine's kernel\n", static_cast<long long>(width), width_differ,
                static_cast<long long>(rows * width));
    differ += width_differ;
    total += static_cast<std::size_t>(rows * width);
    rows_total += static_cast<std::size_t>(rows);
  }
  std::printf("    [w8a8_ops] %zu of %zu rows have another scale than the engine's kernel's\n", scales_differ, rows_total);
  ZT_CHECK_EQ(off_by_more, 0u);
  ZT_CHECK(differ * 1000 <= total);  // fewer than one in a thousand
  ZT_CHECK(scales_differ == 0u);
}

// --------------------------------------------------------------------------------------------- DEQUANT_ACC

namespace {

// The definition written again: two float32 products, in order, with nothing allowed to fuse them.
float scaled(std::int32_t acc, float row_scale, float col_scale) {
  volatile float first = static_cast<float>(acc) * row_scale;
  volatile float second = first * col_scale;
  return second;
}

std::vector<std::uint16_t> run_dequant_bf16(const std::vector<std::int32_t>& acc, const std::vector<float>& row_scale, const std::vector<float>& col_scale,
                                            std::int64_t rows, std::int64_t cols) {
  std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * cols), 0xC0DE);
  ZT_REQUIRE_OK(run_host(acc_desc(rows, cols),
                         {const_cast<std::int32_t*>(acc.data()), const_cast<float*>(row_scale.data()), const_cast<float*>(col_scale.data()), out.data()}));
  return out;
}

}  // namespace

ZT_TEST(w8a8_ops, dequant_acc_is_two_float32_products_and_one_rounding) {
  Rng rng(17);
  const std::int64_t rows = 37, cols = 129;
  std::vector<std::int32_t> acc(static_cast<std::size_t>(rows * cols));
  std::vector<float> rs(static_cast<std::size_t>(rows)), cs(static_cast<std::size_t>(cols));
  for (std::int32_t& a : acc) a = static_cast<std::int32_t>(rng.unit() * 2.0e8f);  // up to the int32 sums of a K = 14336 product
  for (float& s : rs) s = (rng.unit() + 1.01f) * 1e-4f;
  for (float& s : cs) s = (rng.unit() + 1.01f) * 3e-3f;
  const std::vector<std::uint16_t> got = run_dequant_bf16(acc, rs, cs, rows, cols);
  std::size_t wrong = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r * cols + c);
      if (got[i] != f32_to_bf16(scaled(acc[i], rs[static_cast<std::size_t>(r)], cs[static_cast<std::size_t>(c)]))) ++wrong;
    }
  }
  ZT_CHECK_EQ(wrong, 0u);

  // the same product in F32: the two products themselves, to the bit, and the order matters (the other grouping differs somewhere)
  std::vector<float> f32out(acc.size(), -1.0f);
  ZT_REQUIRE_OK(run_host(acc_desc(rows, cols, ZETHUS_DTYPE_F32), {acc.data(), rs.data(), cs.data(), f32out.data()}));
  std::size_t wrong_f32 = 0, other_grouping = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r * cols + c);
      const float want = scaled(acc[i], rs[static_cast<std::size_t>(r)], cs[static_cast<std::size_t>(c)]);
      if (bits_of(f32out[i]) != bits_of(want)) ++wrong_f32;
      volatile float other = static_cast<float>(acc[i]) * (rs[static_cast<std::size_t>(r)] * cs[static_cast<std::size_t>(c)]);
      if (bits_of(other) != bits_of(want)) ++other_grouping;
    }
  }
  ZT_CHECK_EQ(wrong_f32, 0u);
  std::printf("    [w8a8_ops] %zu of %zu products differ between (acc * row) * col and acc * (row * col)\n", other_grouping, acc.size());
  ZT_CHECK(other_grouping >= 1u);
}

ZT_TEST(w8a8_ops, the_conversion_of_a_large_accumulator_is_to_nearest_even) {
  // Past 2^24 an int32 is not a float32: 2^24 + 1 is a tie between 2^24 and 2^24 + 2, which goes to the even one, 2^24; 2^24 + 3 goes to 2^24 + 4.
  const std::vector<std::int32_t> acc = {16777217, 16777219, -16777217, -16777219, 2147483647, -2147483647 - 1, 16777216, 7};
  const std::vector<float> rs = {1.0f}, cs = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  std::vector<float> out(acc.size(), 0.0f);
  ZT_REQUIRE_OK(run_host(acc_desc(1, 8, ZETHUS_DTYPE_F32), {const_cast<std::int32_t*>(acc.data()), const_cast<float*>(rs.data()), const_cast<float*>(cs.data()), out.data()}));
  const float want[] = {16777216.0f, 16777220.0f, -16777216.0f, -16777220.0f, 2147483648.0f, -2147483648.0f, 16777216.0f, 7.0f};
  for (std::size_t i = 0; i < 8; ++i) ZT_CHECK_EQ(bits_of(out[i]), bits_of(want[i]));
}

ZT_TEST(w8a8_ops, dequant_acc_rows_do_not_depend_on_the_rows_beside_them) {
  Rng rng(19);
  const std::int64_t rows = 9, cols = 40;
  std::vector<std::int32_t> acc(static_cast<std::size_t>(rows * cols));
  std::vector<float> rs(static_cast<std::size_t>(rows)), cs(static_cast<std::size_t>(cols));
  for (std::int32_t& a : acc) a = static_cast<std::int32_t>(rng.unit() * 1.0e6f);
  for (float& s : rs) s = rng.unit() * 1e-3f;
  for (float& s : cs) s = rng.unit() * 1e-2f;
  const std::vector<std::uint16_t> whole = run_dequant_bf16(acc, rs, cs, rows, cols);
  // rows 2..6 as a call of their own: the buffers offset by whole rows
  const std::vector<std::int32_t> part_acc(acc.begin() + 2 * cols, acc.begin() + 7 * cols);
  const std::vector<float> part_rs(rs.begin() + 2, rs.begin() + 7);
  const std::vector<std::uint16_t> part = run_dequant_bf16(part_acc, part_rs, cs, 5, cols);
  ZT_CHECK_EQ(std::memcmp(part.data(), whole.data() + 2 * cols, part.size() * sizeof(std::uint16_t)), 0);
  // columns 10..29 as a call of their own: the product is split by columns of the weight, with an accumulator of its own
  std::vector<std::int32_t> col_acc(static_cast<std::size_t>(rows * 20));
  for (std::int64_t r = 0; r < rows; ++r) std::copy_n(acc.begin() + r * cols + 10, 20, col_acc.begin() + r * 20);
  const std::vector<float> col_cs(cs.begin() + 10, cs.begin() + 30);
  const std::vector<std::uint16_t> columns = run_dequant_bf16(col_acc, rs, col_cs, rows, 20);
  for (std::int64_t r = 0; r < rows; ++r) ZT_CHECK_EQ(std::memcmp(columns.data() + r * 20, whole.data() + r * cols + 10, 20 * sizeof(std::uint16_t)), 0);
}

ZT_TEST(w8a8_ops, the_engines_int8_product_is_the_int32_sum_and_this_epilogue_bit_for_bit) {
  // The golden holds a product of 128 x 1024 and 128 x 1024 int8 matrices as the engine's Argon kernel computed it (exact int32 sums, then
  // its epilogue), with the two scale vectors. The sums are formed here the plain way.
  const Golden golden;
  const std::int64_t m = 128, n = 128, k = 1024;
  const std::vector<std::int8_t> a = golden.read<std::int8_t>("gemm_q", DType::I8);
  const std::vector<std::int8_t> w = golden.read<std::int8_t>("gemm_w", DType::I8);
  const std::vector<float> xs = golden.read<float>("gemm_xs", DType::F32);
  const std::vector<float> ws = golden.read<float>("gemm_ws", DType::F32);
  const std::vector<std::uint16_t> want = golden.read<std::uint16_t>("gemm_out", DType::BF16);
  ZT_REQUIRE_EQ(a.size(), static_cast<std::size_t>(m * k));
  ZT_REQUIRE_EQ(w.size(), static_cast<std::size_t>(n * k));
  std::vector<std::int32_t> acc(static_cast<std::size_t>(m * n));
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      std::int32_t sum = 0;
      for (std::int64_t p = 0; p < k; ++p) sum += static_cast<std::int32_t>(a[static_cast<std::size_t>(i * k + p)]) * static_cast<std::int32_t>(w[static_cast<std::size_t>(j * k + p)]);
      acc[static_cast<std::size_t>(i * n + j)] = sum;
    }
  }
  const std::vector<std::uint16_t> got = run_dequant_bf16(acc, xs, ws, m, n);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < got.size(); ++i) wrong += got[i] != want[i] ? 1u : 0u;
  ZT_CHECK_EQ(wrong, 0u);
}

// --------------------------------------------------------------------------------------------- R-NF CONFORMANCE

namespace {

int sign0(int i) {
  constexpr int c[4] = {1, 1, 1, -1};
  int s = 1;
  for (int k = 0; k < 4; ++k) s *= c[(i >> (2 * k)) & 3];
  return s;
}

}  // namespace

ZT_TEST(w8a8_ops, r_nf_nan_and_infinity_conformance_rows) {
  // Row 1a: 2 rows x 256 cols; Row 0 has x[5] = NaN, Row 1 is clean.
  {
    std::vector<std::uint16_t> x(2 * 256, 0x3F80);  // 1.0f
    x[5] = 0x7FC0;  // quiet NaN in bf16
    const RotateResult got = run_rotate(x, 2, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
    // Row 1 clean and unaffected
    ZT_CHECK(!std::isnan(got.scale[1]));
    ZT_CHECK(got.scale[1] > 0.0f);
    const RotateResult solo1 = run_rotate(std::vector<std::uint16_t>(x.begin() + 256, x.end()), 1, 256);
    ZT_CHECK_EQ(bits_of(got.scale[1]), bits_of(solo1.scale[0]));
    ZT_CHECK_EQ(std::memcmp(got.q.data() + 256, solo1.q.data(), 256), 0);
  }

  // Row 1b: 1 row x 512 cols; NaN in group 0 only (x[5] = NaN), group 1 clean.
  // Both groups must get q = 0 and scale = NaN.
  {
    std::vector<std::uint16_t> x(512, 0x3F80);
    x[5] = 0x7FC0;
    const RotateResult got = run_rotate(x, 1, 512);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 512; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 2a: 2 rows x 256 cols; Row 0 clean, Row 1 has +inf (x[256 + 9] = 0x7F80).
  {
    std::vector<std::uint16_t> x(2 * 256, 0x3F80);
    x[256 + 9] = 0x7F80;  // +inf in bf16
    const RotateResult got = run_rotate(x, 2, 256);
    ZT_CHECK(!std::isnan(got.scale[0]));
    ZT_CHECK(std::isnan(got.scale[1]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[256 + c]), 0);
  }

  // Row 2b: 1 row x 256 cols; +inf and -inf in one group.
  {
    std::vector<std::uint16_t> x(256, 0x3F80);
    x[5] = 0x7F80;   // +inf
    x[9] = 0xFF80;   // -inf
    const RotateResult got = run_rotate(x, 1, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 2c: 1 row x 512 cols; group 0 clean, +inf in group 1 only (x[300] = +inf).
  {
    std::vector<std::uint16_t> x(512, 0x3F80);
    x[300] = 0x7F80;
    const RotateResult got = run_rotate(x, 1, 512);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 512; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 3: Control with 5 rows: [clean A, NaN row, clean B, +inf row, clean C].
  {
    Rng rng(42);
    std::vector<std::uint16_t> x(5 * 256);
    for (std::uint16_t& v : x) v = f32_to_bf16(rng.normal());
    x[1 * 256 + 17] = 0x7FC0;
    x[3 * 256 + 42] = 0x7F80;
    const RotateResult got = run_rotate(x, 5, 256);
    ZT_CHECK(std::isnan(got.scale[1]));
    ZT_CHECK(std::isnan(got.scale[3]));
    for (int c = 0; c < 256; ++c) {
      ZT_CHECK_EQ(static_cast<int>(got.q[1 * 256 + c]), 0);
      ZT_CHECK_EQ(static_cast<int>(got.q[3 * 256 + c]), 0);
    }
    for (int r : {0, 2, 4}) {
      const RotateResult solo = run_rotate(std::vector<std::uint16_t>(x.begin() + r * 256, x.begin() + (r + 1) * 256), 1, 256);
      ZT_CHECK_EQ(bits_of(got.scale[r]), bits_of(solo.scale[0]));
      ZT_CHECK_EQ(std::memcmp(got.q.data() + r * 256, solo.q.data(), 256), 0);
    }
  }

  // Row 5: Finite-x overflow row: |x| = 1.495e36 with sign0 pattern (intermediate sums overflow 3.4e38).
  {
    std::vector<std::uint16_t> x(256);
    for (int i = 0; i < 256; ++i) {
      x[i] = f32_to_bf16(1.495e36f * static_cast<float>(sign0(i)));
    }
    const RotateResult got = run_rotate(x, 1, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }
}

ZT_TEST(w8a8_ops, dequant_acc_nan_scale_conformance) {
  // DEQUANT_ACC with NaN row scale produces NaN across all columns in F32, BF16, and F16.
  const std::uint32_t nan_bits[] = {0x7FC00000u, 0xFFC00000u, 0x7F800001u};
  for (std::uint32_t nb : nan_bits) {
    float nan_scale;
    std::memcpy(&nan_scale, &nb, sizeof nan_scale);
    const std::vector<float> rs = {nan_scale};
    for (const float cs_val : {1.0f, 0.0f, std::numeric_limits<float>::infinity()}) {
      const std::vector<float> cs = {cs_val, cs_val, cs_val, cs_val};
      for (const std::int32_t acc_val : {0, 7}) {
        const std::vector<std::int32_t> acc = {acc_val, acc_val, acc_val, acc_val};
        // F32 output
        {
          std::vector<float> out(4, 0.0f);
          ZT_REQUIRE_OK(run_host(acc_desc(1, 4, ZETHUS_DTYPE_F32), {const_cast<std::int32_t*>(acc.data()), const_cast<float*>(rs.data()), const_cast<float*>(cs.data()), out.data()}));
          for (int i = 0; i < 4; ++i) ZT_CHECK(std::isnan(out[i]));
        }
        // BF16 output
        {
          std::vector<std::uint16_t> out(4, 0);
          ZT_REQUIRE_OK(run_host(acc_desc(1, 4, ZETHUS_DTYPE_BF16), {const_cast<std::int32_t*>(acc.data()), const_cast<float*>(rs.data()), const_cast<float*>(cs.data()), out.data()}));
          for (int i = 0; i < 4; ++i) ZT_CHECK(std::isnan(bf16_to_f32(out[i])));
        }
        // F16 output
        {
          std::vector<std::uint16_t> out(4, 0);
          ZT_REQUIRE_OK(run_host(acc_desc(1, 4, ZETHUS_DTYPE_F16), {const_cast<std::int32_t*>(acc.data()), const_cast<float*>(rs.data()), const_cast<float*>(cs.data()), out.data()}));
          for (int i = 0; i < 4; ++i) ZT_CHECK(std::isnan(f16_to_f32(out[i])));
        }
      }
    }
  }
}
