// DEQUANT_Q6_K (ABI 1.15) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference
// defines. None of it touches a plugin, a device or a vendor library, so every build runs it. The card's kernel is held
// to the same definition by hip_dequant_q6_k_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 31, the 1.1 fields: rows x cols with cols a multiple of 256, dtype
//     the result's type in F32, BF16 or F16, no aux type, no flags), and a request that is not what the kernels compute
//     is Unsupported, not malformed;
//   * the buffer list names the operands with the extents the header gives them (the Q6_K blocks as bytes, 210 per 256
//     columns of a row), and nothing is in place;
//   * the result is the ggml definition written again as a per-position oracle (which byte, which nibble, which scale
//     each output reads), over deterministic pseudo-random blocks, for every result type;
//   * and a call over some of the rows gives exactly those rows of a call over all of them.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 15u, "DEQUANT_Q6_K is an ABI 1.15 operation");
static_assert(ZETHUS_OP_DEQUANT_Q6_K == 31, "DEQUANT_Q6_K is kind 31");

namespace {

zethus_op_desc q6k_desc(std::int64_t rows, std::int64_t cols, DType to) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_Q6_K;
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = rows;
  d.cols = cols;
  return d;
}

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

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

// One block of deterministic pseudo-random payload with a caller-chosen scale word and scales.
void make_block(std::uint8_t* block, float d_value, std::uint32_t seed) {
  XorShift rng{seed};
  for (int i = 0; i < 192; ++i) block[i] = static_cast<std::uint8_t>(rng.next());
  for (int i = 0; i < 16; ++i) block[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(i * 5 - 37));
  const std::uint16_t d = f32_to_f16(d_value);
  block[208] = static_cast<std::uint8_t>(d & 0xff);
  block[209] = static_cast<std::uint8_t>(d >> 8);
}

// The ggml definition, per output position: which byte, nibble and scale it reads.
float oracle_at(const std::uint8_t* block, int position) {
  const int half = position / 128;
  const int r = position % 128;
  const int section = r / 32;
  const int l = r % 32;
  const std::uint8_t* ql = block + half * 64;
  const std::uint8_t* qh = block + 128 + half * 32;
  const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192 + half * 8);
  const std::uint8_t ql_byte = ql[l + ((section == 1 || section == 3) ? 32 : 0)];
  const int nibble = section >= 2 ? (ql_byte >> 4) : (ql_byte & 0x0f);
  const int high = (qh[l] >> (section * 2)) & 0x03;
  const int q = nibble | (high << 4);
  std::uint16_t d_bits;
  std::memcpy(&d_bits, block + 208, 2);
  const float d = f16_to_f32(d_bits);
  return (d * static_cast<float>(sc[(l / 16) + section * 2])) * static_cast<float>(q - 32);
}

}  // namespace

ZT_TEST(dequant_q6_k, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  for (const DType to : {DType::F32, DType::BF16, DType::F16}) {
    const zethus_op_desc d = q6k_desc(6, 512, to);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    ZT_CHECK(p.value().kind == OpKind::DequantQ6K);
    ZT_CHECK(p.value().dtype == to);
    ZT_CHECK_EQ(p.value().rows, 6);
    ZT_CHECK_EQ(p.value().cols, 512);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 2u);
    ZT_CHECK_EQ(std::string(b.value()[0].name), "blocks");
    ZT_CHECK(b.value()[0].type == DType::U8);
    ZT_CHECK_EQ(b.value()[0].elements, 6u * 2u * 210u);
    ZT_CHECK_EQ(b.value()[0].bytes, 6u * 2u * 210u);
    ZT_CHECK_EQ(b.value()[0].written, false);
    ZT_CHECK_EQ(std::string(b.value()[1].name), "out");
    ZT_CHECK(b.value()[1].type == to);
    ZT_CHECK_EQ(b.value()[1].elements, 6u * 512u);
    ZT_CHECK_EQ(b.value()[1].bytes, 6u * 512u * dtype_size(to));
    ZT_CHECK_EQ(b.value()[1].written, true);
    ZT_CHECK_EQ(b.value()[1].in_place_with, -1);
    const std::string text = describe_op(p.value());
    ZT_CHECK(text.find("DEQUANT_Q6_K") != std::string::npos);
    ZT_CHECK(text.find("rows=6") != std::string::npos);
    ZT_CHECK(text.find("cols=512") != std::string::npos);
  }
}

ZT_TEST(dequant_q6_k, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_U8}) {
    zethus_op_desc d = q6k_desc(2, 256, DType::F32);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "DEQUANT_Q6_K");
  }
  // The kind past Q6_K_GEMV_SPLIT (49, ABI 1.26) is not assigned yet.
  zethus_op_desc d = q6k_desc(2, 256, DType::F32);
  d.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "not an operation this backend knows");
}

ZT_TEST(dequant_q6_k, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = q6k_desc(2, 256, DType::BF16);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__,
                         std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("an undefined flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("an aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_F32; });
  bad("no dtype", "dtype", [](zethus_op_desc& d) { d.dtype = ZETHUS_DTYPE_INVALID; });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("no cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("cols not whole blocks", "256", [](zethus_op_desc& d) { d.cols = 384; });
  bad("heads", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad("head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("an eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a scalar", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
}

ZT_TEST(dequant_q6_k, a_1_1_sized_descriptor_carries_the_operation) {
  zethus_op_desc d = q6k_desc(2, 256, DType::BF16);
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

ZT_TEST(dequant_q6_k, the_result_is_the_ggml_definition) {
  constexpr std::int64_t kRows = 3, kCols = 512;
  std::vector<std::uint8_t> blocks(static_cast<std::size_t>(kRows * (kCols / 256) * 210));
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t b = 0; b < kCols / 256; ++b) {
      make_block(blocks.data() + (r * 2 + b) * 210, 0.25f + 0.5f * static_cast<float>(r + b),
                 static_cast<std::uint32_t>(100 + r * 10 + b));
    }
  }
  std::size_t wrong = 0;
  for (const DType to : {DType::F32, DType::BF16, DType::F16}) {
    std::vector<std::byte> out(static_cast<std::size_t>(kRows * kCols) * dtype_size(to), std::byte{0x5a});
    const zethus_op_desc d = q6k_desc(kRows, kCols, to);
    ZT_REQUIRE_OK(run_host(d, {blocks.data(), out.data()}));
    for (std::int64_t r = 0; r < kRows; ++r) {
      for (std::int64_t c = 0; c < kCols; ++c) {
        const std::uint8_t* block = blocks.data() + (r * 2 + c / 256) * 210;
        const float want_f32 = oracle_at(block, static_cast<int>(c % 256));
        std::uint32_t got_bits = 0;
        if (to == DType::F32) {
          float v;
          std::memcpy(&v, out.data() + (r * kCols + c) * 4, 4);
          std::memcpy(&got_bits, &v, 4);
          std::uint32_t want_bits;
          std::memcpy(&want_bits, &want_f32, 4);
          if (got_bits != want_bits) ++wrong;
        } else if (to == DType::BF16) {
          std::uint16_t v;
          std::memcpy(&v, out.data() + (r * kCols + c) * 2, 2);
          if (v != f32_to_bf16(want_f32)) ++wrong;
        } else {
          std::uint16_t v;
          std::memcpy(&v, out.data() + (r * kCols + c) * 2, 2);
          if (v != f32_to_f16(want_f32)) ++wrong;
        }
      }
    }
  }
  std::printf("    [dequant_q6_k] %lld values against the ggml definition: %zu words differ\n",
              static_cast<long long>(3 * kRows * kCols), wrong);
  ZT_CHECK_EQ(wrong, 0u);
}

ZT_TEST(dequant_q6_k, a_call_over_some_rows_gives_exactly_those_rows) {
  constexpr std::int64_t kRows = 4, kCols = 256;
  std::vector<std::uint8_t> blocks(static_cast<std::size_t>(kRows * 210));
  for (std::int64_t r = 0; r < kRows; ++r) make_block(blocks.data() + r * 210, 1.0f, static_cast<std::uint32_t>(7 + r));
  std::vector<float> whole(static_cast<std::size_t>(kRows * kCols), -1.0f);
  ZT_REQUIRE_OK(run_host(q6k_desc(kRows, kCols, DType::F32), {blocks.data(), whole.data()}));
  // Rows 1..2 alone, from pointers offset by whole rows.
  std::vector<float> part(2 * kCols, -1.0f);
  ZT_REQUIRE_OK(run_host(q6k_desc(2, kCols, DType::F32), {blocks.data() + 210, part.data()}));
  for (std::size_t i = 0; i < part.size(); ++i) ZT_CHECK_EQ(part[i], whole[256 + i]);
}
