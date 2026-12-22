// ABI 1.26 batch operations, host side: the descriptor rules and the host references themselves
// (run_q4_k_gemm / run_q6_k_gemm / run_silu_mul in backends/common). CPU only, no plugin, no lease.
//
// The GEMMs are the batch form of the 1.24/1.25 matvecs, so the binding property the enhance will lean
// on is that a batch of one IS the matvec, to the bit (both host references decode with the same
// gguf dequantizer and accumulate the same way), and that splitting a batch across calls gives the
// same rows as one call. SILU_MUL is the MLP gate the Prompt+ stage will run in place over its
// gate projection.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

constexpr std::uint64_t kQ4BlockBytes = 144;
constexpr std::uint64_t kQ6BlockBytes = 210;
constexpr std::uint64_t kBlockElements = 256;

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

std::vector<std::byte> make_blocks(std::int64_t rows, std::int64_t cols, std::uint32_t seed, std::uint64_t block_bytes) {
  std::vector<std::byte> blocks(static_cast<std::size_t>(rows * (cols / kBlockElements) * block_bytes));
  XorShift rng{seed | 1u};
  auto* raw = reinterpret_cast<std::uint8_t*>(blocks.data());
  const std::int64_t count = rows * (cols / kBlockElements);
  for (std::int64_t i = 0; i < count; ++i) {
    std::uint8_t* block = raw + static_cast<std::size_t>(i * block_bytes);
    if (block_bytes == kQ4BlockBytes) {
      const std::uint16_t d = f32_to_f16(0.013f + 0.002f * static_cast<float>(i % 17));
      const std::uint16_t mn = f32_to_f16(0.004f + 0.001f * static_cast<float>(i % 11));
      block[0] = static_cast<std::uint8_t>(d & 0xff);
      block[1] = static_cast<std::uint8_t>(d >> 8);
      block[2] = static_cast<std::uint8_t>(mn & 0xff);
      block[3] = static_cast<std::uint8_t>(mn >> 8);
      for (int k = 4; k < 144; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
    } else {
      const std::uint16_t d = f32_to_f16(0.0021f + 0.0004f * static_cast<float>(i % 17));
      for (int k = 0; k < 208; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
      block[208] = static_cast<std::uint8_t>(d & 0xff);
      block[209] = static_cast<std::uint8_t>(d >> 8);
    }
  }
  return blocks;
}

std::vector<float> make_batch(std::int64_t batch, std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed | 1u};
  std::vector<float> x(static_cast<std::size_t>(batch * cols));
  for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  return x;
}

zethus_op_desc desc(std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t batch) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = rows;
  d.cols = cols;
  d.heads = batch;
  return d;
}

void host_run(const zethus_op_desc& d, void* blocks, void* x, void* out) {
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  backend::OpOperands operands;
  operands.count = 3;
  operands.ptr[0] = blocks;
  operands.ptr[1] = x;
  operands.ptr[2] = out;
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
}

}  // namespace

ZT_TEST(gemm_batch_host, a_batch_of_one_is_the_matvec_to_the_bit) {
  const struct {
    std::int32_t kind;
    std::uint64_t block_bytes;
  } cases[] = {{ZETHUS_OP_Q4_K_GEMM, kQ4BlockBytes}, {ZETHUS_OP_Q6_K_GEMM, kQ6BlockBytes}};
  for (const auto& c : cases) {
    const std::int64_t rows = 40, cols = 512;
    const std::vector<std::byte> blocks = make_blocks(rows, cols, 1234, c.block_bytes);
    const std::vector<float> x = make_batch(1, cols, 987);
    std::vector<float> gemm(static_cast<std::size_t>(rows), 0.0f);
    zethus_op_desc v = desc(c.kind == ZETHUS_OP_Q4_K_GEMM ? ZETHUS_OP_Q4_K_GEMV : ZETHUS_OP_Q6_K_GEMV, rows, cols, 0);
    host_run(v, const_cast<std::byte*>(blocks.data()), const_cast<float*>(x.data()), gemm.data());
    std::vector<float> want(static_cast<std::size_t>(rows), 0.0f);
    host_run(desc(c.kind, rows, cols, 1), const_cast<std::byte*>(blocks.data()), const_cast<float*>(x.data()), want.data());
    for (std::int64_t r = 0; r < rows; ++r) ZT_CHECK(std::memcmp(&gemm[r], &want[r], sizeof(float)) == 0);
  }
}

ZT_TEST(gemm_batch_host, batch_rows_are_independent) {
  const std::int64_t rows = 32, cols = 1024, batch = 5;
  const std::vector<std::byte> blocks = make_blocks(rows, cols, 555, kQ4BlockBytes);
  const std::vector<float> x = make_batch(batch, cols, 556);
  std::vector<float> all(static_cast<std::size_t>(batch * rows));
  host_run(desc(ZETHUS_OP_Q4_K_GEMM, rows, cols, batch), const_cast<std::byte*>(blocks.data()),
           const_cast<float*>(x.data()), all.data());
  for (std::int64_t t = 0; t < batch; ++t) {
    std::vector<float> one(static_cast<std::size_t>(rows));
    host_run(desc(ZETHUS_OP_Q4_K_GEMM, rows, cols, 1), const_cast<std::byte*>(blocks.data()),
             const_cast<float*>(x.data() + t * cols), one.data());
    for (std::int64_t r = 0; r < rows; ++r)
      ZT_CHECK(std::memcmp(&one[r], &all[static_cast<std::size_t>(t * rows + r)], sizeof(float)) == 0);
  }
}

ZT_TEST(gemm_batch_host, silu_mul_is_the_gate_product) {
  const std::int64_t n = 1024;
  std::vector<float> a(static_cast<std::size_t>(n)), b(static_cast<std::size_t>(n)), out(static_cast<std::size_t>(n));
  XorShift rng{4242};
  for (std::int64_t i = 0; i < n; ++i) {
    a[static_cast<std::size_t>(i)] = (static_cast<float>(rng.next() % 16001u) - 8000.0f) / 1000.0f;
    b[static_cast<std::size_t>(i)] = (static_cast<float>(rng.next() % 4001u) - 2000.0f) / 500.0f;
  }
  zethus_op_desc d = desc(ZETHUS_OP_SILU_MUL, 8, n / 8, 0);
  host_run(d, a.data(), b.data(), out.data());
  for (std::int64_t i = 0; i < n; ++i) {
    const float g = a[static_cast<std::size_t>(i)];
    const float want = (g * (1.0f / (1.0f + std::exp(-g)))) * b[static_cast<std::size_t>(i)];
    ZT_CHECK(std::abs(out[static_cast<std::size_t>(i)] - want) <= 1e-6f * (1.0f + std::abs(want)));
  }
  // in place over a, as the MLP stage will run it
  host_run(d, a.data(), b.data(), a.data());
  for (std::int64_t i = 0; i < n; ++i) ZT_CHECK(out[static_cast<std::size_t>(i)] == a[static_cast<std::size_t>(i)]);
}

ZT_TEST(gemm_batch_host, the_descriptor_rules_hold) {
  {  // F32 only: another type is well formed but not the kernels'.
    zethus_op_desc d = desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 2);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::Unsupported);
  }
  {  // cols that is not a whole number of blocks, and a batch of zero, are malformed
    zethus_op_desc d = desc(ZETHUS_OP_Q4_K_GEMM, 4, 255, 2);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
    d = desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // head_dim is not the batch: the GEMMs have no head dimension
    zethus_op_desc d = desc(ZETHUS_OP_Q6_K_GEMM, 4, 512, 2);
    d.head_dim = 1;
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // heads is the batch for the GEMMs and unused for the matvecs
    zethus_op_desc d = desc(ZETHUS_OP_Q4_K_GEMV, 4, 256, 0);
    d.heads = 2;
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // SILU_MUL: rows x cols of F32, nothing else
    zethus_op_desc d = desc(ZETHUS_OP_SILU_MUL, 2, 8, 0);
    d.dtype = static_cast<zethus_dtype>(DType::F16);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::Unsupported);
  }
  zethus_op_desc ok4 = desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 2);
  zethus_op_desc ok6 = desc(ZETHUS_OP_Q6_K_GEMM, 4, 512, 2);
  zethus_op_desc okm = desc(ZETHUS_OP_SILU_MUL, 2, 8, 0);
  ZT_CHECK_OK(backend::validate_op_desc(&ok4));
  ZT_CHECK_OK(backend::validate_op_desc(&ok6));
  ZT_CHECK_OK(backend::validate_op_desc(&okm));
}

zethus_op_desc qwen(std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t heads, std::int64_t dim,
                    double eps, double scalar = 0.0) {
  zethus_op_desc d = desc(kind, rows, cols, heads);
  d.head_dim = dim;
  d.eps = eps;
  d.scalar = scalar;  // ABI 1.27: the attention kinds take the position in a buffer; scalar must be 0
  return d;
}

ZT_TEST(gemm_batch_host, qwen_stage_descriptor_rules) {
  {  // non-F32 is well formed but not the kernels'
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_GDN_CONV, 3, 8192, 0, 128, 1e-6, 0.0);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::Unsupported);
  }
  {  // an append past the arena capacity is malformed: p0 + T - 1 >= cols
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_ATTN_PREP, 3, 4, 16, 256, 1e-6, 3.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // query heads must group four to a key head
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_ATTN_CORE, 3, 64, 14, 256, 0.0, 0.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // GDN value heads must pair into key heads
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_GDN_HEADS, 3, 0, 31, 128, 1e-5, 0.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // scalar is unused by every fused stage kind since 1.27 (the position rides in a buffer)
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_ATTN_PREP, 3, 64, 16, 256, 1e-6, 5.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
  {  // GDN_CONV keeps heads at zero, GDN_HEADS keeps cols at zero
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_GDN_CONV, 3, 8192, 4, 128, 1e-6, 0.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
    d = qwen(ZETHUS_OP_QWEN_GDN_HEADS, 3, 8192, 32, 128, 1e-5, 0.0);
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
  }
    {  // ABI 1.29: the MROPE flag belongs to QWEN_ATTN_PREP alone, and an undefined bit is rejected
    zethus_op_desc d = qwen(ZETHUS_OP_QWEN_ATTN_PREP, 3, 64, 16, 256, 1e-6);
    d.flags = ZETHUS_QWEN_ATTN_MROPE;
    ZT_CHECK_OK(backend::validate_op_desc(&d));
    d.flags = 1u << 1;
    ZT_CHECK_ERR(backend::validate_op_desc(&d), Errc::InvalidArgument);
    zethus_op_desc c = qwen(ZETHUS_OP_QWEN_ATTN_CORE, 1, 64, 16, 256, 0.0);
    c.flags = ZETHUS_QWEN_ATTN_MROPE;
    ZT_CHECK_ERR(backend::validate_op_desc(&c), Errc::InvalidArgument);
  }
  zethus_op_desc okc = qwen(ZETHUS_OP_QWEN_GDN_CONV, 3, 8192, 0, 128, 1e-6, 0.0);
  zethus_op_desc okh = qwen(ZETHUS_OP_QWEN_GDN_HEADS, 3, 0, 32, 128, 1e-5, 0.0);
  zethus_op_desc okp = qwen(ZETHUS_OP_QWEN_ATTN_PREP, 3, 64, 16, 256, 1e-6);
  zethus_op_desc oko = qwen(ZETHUS_OP_QWEN_ATTN_CORE, 1, 64, 16, 256, 0.0);
  ZT_CHECK_OK(backend::validate_op_desc(&okc));
  ZT_CHECK_OK(backend::validate_op_desc(&okh));
  ZT_CHECK_OK(backend::validate_op_desc(&okp));
  ZT_CHECK_OK(backend::validate_op_desc(&oko));
}

// ABI 1.29: QWEN_ATTN_PREP with ZETHUS_QWEN_ATTN_MROPE turns each partial-RoPE pair i by the position of its axis
// (interleaved mrope, mrope_section [11, 11, 10]: H on i % 3 == 1, W on i % 3 == 2, T otherwise) read from the row's
// (t, h, w) triple after the call's first KV row, while the KV rows stay the first KV row + t.
ZT_TEST(gemm_batch_host, qwen_attn_prep_mrope_turns_each_pair_by_its_axis) {
  XorShift rng{7331};
  const std::int64_t heads = 16, dim = 256, kv = heads / 4, cap = 64, T = 2, p0 = 9;
  const std::size_t qg_n = static_cast<std::size_t>(T * heads * dim * 2), kn = static_cast<std::size_t>(T * kv * dim);
  std::vector<float> qg(qg_n), k(kn), v(kn), qk_w(dim * 2, 1.0f);
  for (auto& x : qg) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : k) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : v) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  const std::size_t cache_n = static_cast<std::size_t>(cap * kv * dim);
  // Row 0 is a text row (its triple equals the linear position); row 1 an image-style row: t = h = 9, w = 10.
  const std::uint32_t triple[2][3] = {{9, 9, 9}, {9, 9, 10}};

  zethus_op_desc d = qwen(ZETHUS_OP_QWEN_ATTN_PREP, T, cap, heads, dim, 1e-6);
  d.flags = ZETHUS_QWEN_ATTN_MROPE;
  std::vector<float> posv = {static_cast<float>(p0), 0.0f};
  for (int t = 0; t < 2; ++t) for (int a = 0; a < 3; ++a) posv.push_back(static_cast<float>(triple[t][a]));
  std::vector<float> qg_m = qg, k_m = k, kc_m(cache_n, 0.0f), vc_m(cache_n, 0.0f);
  std::vector<void*> ptrs = {qg_m.data(), k_m.data(), v.data(), qk_w.data(), kc_m.data(), vc_m.data(), posv.data()};
  const auto prob = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(prob);
  backend::OpOperands ops;
  ops.count = static_cast<std::uint32_t>(ptrs.size());
  for (std::size_t i = 0; i < ptrs.size(); ++i) ops.ptr[i] = ptrs[i];
  ZT_REQUIRE_OK(backend::host_op_run(prob.value(), ops));

  // The expectation, computed here: RMS norm (weights 1), then pair i turned by its axis's position.
  bool ok = true;
  for (std::int64_t t = 0; t < T; ++t) {
    for (std::int64_t h = 0; h < heads; ++h) {  // the q halves
      const float* raw = qg.data() + static_cast<std::size_t>((t * heads + h) * dim * 2);
      std::vector<float> x(raw, raw + dim);
      double ss = 0.0;
      for (float a : x) ss += static_cast<double>(a) * a;
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + 1e-6));
      for (auto& a : x) a *= inv;
      for (int i = 0; i < 32; ++i) {
        const std::uint32_t axis = i % 3 == 1 ? 1u : (i % 3 == 2 ? 2u : 0u);
        const double freq = static_cast<double>(triple[t][axis]) / std::pow(1.0e7, static_cast<double>(2 * i) / 64.0);
        const float c = static_cast<float>(std::cos(freq)), s = static_cast<float>(std::sin(freq));
        const float a = x[static_cast<std::size_t>(i)], b = x[static_cast<std::size_t>(i + 32)];
        const float* got = qg_m.data() + static_cast<std::size_t>((t * heads + h) * dim * 2);
        const float w0 = a * c - b * s, w1 = b * c + a * s;
        if (std::fabs(got[i] - w0) > 1e-4f * (1.0f + std::fabs(w0))) ok = false;
        if (std::fabs(got[i + 32] - w1) > 1e-4f * (1.0f + std::fabs(w1))) ok = false;
      }
      // the gate half never moves
      if (qg_m[static_cast<std::size_t>((t * heads + h) * dim * 2) + 256] != raw[256]) ok = false;
    }
    for (std::int64_t h = 0; h < kv; ++h) {  // the KV arena rows are the first KV row + t, and carry the roped k
      const float* raw = k.data() + static_cast<std::size_t>((t * kv + h) * dim);
      std::vector<float> x(raw, raw + dim);
      double ss = 0.0;
      for (float a : x) ss += static_cast<double>(a) * a;
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + 1e-6));
      for (auto& a : x) a *= inv;
      const float* slot = kc_m.data() + static_cast<std::size_t>(((p0 + t) * kv + h) * dim);
      for (int i = 0; i < 32; ++i) {
        const std::uint32_t axis = i % 3 == 1 ? 1u : (i % 3 == 2 ? 2u : 0u);
        const double freq = static_cast<double>(triple[t][axis]) / std::pow(1.0e7, static_cast<double>(2 * i) / 64.0);
        const float c = static_cast<float>(std::cos(freq)), s = static_cast<float>(std::sin(freq));
        const float a = x[static_cast<std::size_t>(i)], b = x[static_cast<std::size_t>(i + 32)];
        const float w0 = a * c - b * s, w1 = b * c + a * s;
        if (std::fabs(slot[i] - w0) > 1e-4f * (1.0f + std::fabs(w0))) ok = false;
        if (std::fabs(slot[i + 32] - w1) > 1e-4f * (1.0f + std::fabs(w1))) ok = false;
      }
    }
  }
  ZT_CHECK(ok);
  // Without the flag the same call turns every pair by the linear position p0 + t: row 1's H pair (i = 1, pos 10) differs
  // from the mrope row's (h = 9) - so the flag is what changed the result, and the flagless path is the old one.
  std::vector<float> qg_p = qg, k_p = k, kc_p(cache_n, 0.0f), vc_p(cache_n, 0.0f);
  zethus_op_desc plain = qwen(ZETHUS_OP_QWEN_ATTN_PREP, T, cap, heads, dim, 1e-6);
  std::vector<void*> ptrs_p = {qg_p.data(), k_p.data(), v.data(), qk_w.data(), kc_p.data(), vc_p.data(), posv.data()};
  const auto prob_p = backend::validate_op_desc(&plain);
  ZT_REQUIRE_OK(prob_p);
  backend::OpOperands ops_p;
  ops_p.count = static_cast<std::uint32_t>(ptrs_p.size());
  for (std::size_t i = 0; i < ptrs_p.size(); ++i) ops_p.ptr[i] = ptrs_p[i];
  ZT_REQUIRE_OK(backend::host_op_run(prob_p.value(), ops_p));
  bool row1_differs = false;
  for (std::int64_t h = 0; h < heads && !row1_differs; ++h) {
    const std::size_t base = static_cast<std::size_t>((1 * heads + h) * dim * 2);
    if (std::fabs(qg_p[base + 1] - qg_m[base + 1]) > 1e-6f) row1_differs = true;
  }
  ZT_CHECK(row1_differs);
}
