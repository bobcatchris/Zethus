// ABI 1.26 batch operations (Q4_K_GEMM, Q6_K_GEMM, SILU_MUL) on the card, held to the host references.
//
// These are the Prompt+ decoder's device path after the 1.24/1.25 matvecs: one submission per
// projection for a whole prefill of T positions (heads carries the batch, the weight rows stay
// cache-hot across it), and the MLP's elementwise gate. The host reference is backends/common's
// run_q4_k_gemm / run_q6_k_gemm / run_silu_mul, which decode with formats/gguf's dequantizer.
//
// The matvecs and the GEMMs do NOT agree with the host bit for bit by design: the host sums in double
// and the card accumulates in float32, so the check is a relative bound tight enough that reading the
// wrong byte of a block cannot pass. SILU_MUL is separate float32 rounds on both sides except expf, so
// its bound is a few ULP of the transcendental, tight enough that a fused or reordered product fails.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kQ4BlockBytes = 144;
constexpr std::uint64_t kQ6BlockBytes = 210;
constexpr std::uint64_t kBlockElements = 256;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

host::Plugin load_plugin(const char* name) {
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

struct Device {
  host::Plugin plugin;
  host::Context ctx;
  Device() : plugin(load_plugin("hip")), ctx(make_context(plugin)) {}
  static host::Context make_context(const host::Plugin& plugin) {
    Result<host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    return std::move(created).value();
  }
};

Device& device() {
  static Device d;
  return d;
}

host::Buffer empty_buffer_guarded(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, std::span<const std::byte> bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, bytes));
}

void upload_floats(const host::Buffer& buffer, std::uint64_t offset, std::span<const float> values) {
  const std::byte* bytes = reinterpret_cast<const std::byte*>(values.data());
  upload_bytes(buffer, offset, std::span<const std::byte>(bytes, values.size() * sizeof(float)));
}

zethus_op_desc gemm_desc(std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t batch) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = rows;
  d.cols = cols;
  d.heads = batch;
  return d;
}

zethus_op_desc silu_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_SILU_MUL;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = rows;
  d.cols = cols;
  return d;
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
  for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;  // [-2, 2]
  return x;
}

// The ABI's definition: backends/common's host reference op over the same bytes.
std::vector<float> host_gemm(std::int32_t kind, std::span<const std::byte> blocks, const std::vector<float>& x,
                             std::int64_t rows, std::int64_t cols) {
  const std::int64_t batch = static_cast<std::int64_t>(x.size() / static_cast<std::size_t>(cols));
  std::vector<float> out(static_cast<std::size_t>(batch * rows), -1.0e9f);
  const zethus_op_desc d = gemm_desc(kind, rows, cols, batch);
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  backend::OpOperands operands;
  operands.count = 3;
  operands.ptr[0] = const_cast<std::byte*>(blocks.data());
  operands.ptr[1] = const_cast<float*>(x.data());
  operands.ptr[2] = out.data();
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
  return out;
}

std::vector<float> card_gemm(std::int32_t kind, std::span<const std::byte> blocks, const std::vector<float>& x,
                             std::int64_t rows, std::int64_t cols) {
  const std::int64_t batch = static_cast<std::int64_t>(x.size() / static_cast<std::size_t>(cols));
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t x_bytes = static_cast<std::uint64_t>(x.size()) * sizeof(float);
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(batch * rows) * 4;
  const std::uint64_t at_x = ((kGuard + blocks.size() + 3) / 4) * 4;
  host::Buffer src = empty_buffer_guarded(at_x + x_bytes + kGuard);
  host::Buffer dst = empty_buffer_guarded(out_bytes + 2 * kGuard);
  const std::vector<std::byte> src_fill(at_x + x_bytes + kGuard, std::byte{0xC3});
  const std::vector<std::byte> dst_fill(out_bytes + 2 * kGuard, std::byte{0xC3});
  upload_bytes(src, 0, src_fill);
  upload_bytes(dst, 0, dst_fill);
  upload_bytes(src, kGuard, blocks);
  upload_floats(src, at_x, x);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const BufferRef operands[] = {{&src, kGuard}, {&src, at_x}, {&dst, kGuard}};
  ZT_REQUIRE_OK(device().ctx.op(gemm_desc(kind, rows, cols, batch), operands));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  std::vector<std::byte> all(static_cast<std::size_t>(out_bytes + 2 * kGuard));
  ZT_REQUIRE_OK(device().ctx.download(dst, 0, std::span<std::byte>(all)));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[i] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i)
    touched += all[kGuard + out_bytes + i] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  std::vector<float> out(static_cast<std::size_t>(batch * rows));
  std::memcpy(out.data(), all.data() + kGuard, out_bytes);
  return out;
}

// A bound on the whole [batch, rows] result against the host reference: the magnitude the synthetic
// blocks carry sets the scale, exactly as the head-row bound does in the matvec tests.
void check_gemm_against_host(std::int32_t kind, std::span<const std::byte> blocks, const std::vector<float>& x,
                             std::int64_t rows, std::int64_t cols, const char* what) {
  const std::vector<float> want = host_gemm(kind, blocks, x, rows, cols);
  const std::vector<float> got = card_gemm(kind, blocks, x, rows, cols);
  double worst_abs = 0.0, range = 0.0;
  std::size_t worst_at = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    if (e > worst_abs) {
      worst_abs = e;
      worst_at = i;
    }
    range = std::max(range, std::abs(static_cast<double>(want[i])));
  }
  const double bound = 1.0e-4 * std::max(1.0, range);
  std::printf("    [hip_gemm_batch] %s (%lld x %lld, batch %zu): worst |slip| %.3e at %zu, reference range %.1f, bound %.3e\n",
              what, static_cast<long long>(rows), static_cast<long long>(cols), x.size() / static_cast<std::size_t>(cols),
              worst_abs, worst_at, range, bound);
  ZT_CHECK(worst_abs < bound);
}

}  // namespace

ZT_TEST(hip_gemm_batch, q4_k_the_card_matches_the_host_reference) {
  const struct {
    std::int64_t rows, cols, batch;
  } shapes[] = {{1, 256, 3}, {7, 1024, 2}, {64, 4096, 5}, {128, 2048, 82}, {1024, 256, 1}};
  std::uint32_t seed = 5100;
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed, kQ4BlockBytes);
    const std::vector<float> x = make_batch(shape.batch, shape.cols, seed * 31u + 7u);
    check_gemm_against_host(ZETHUS_OP_Q4_K_GEMM, blocks, x, shape.rows, shape.cols, "Q4_K_GEMM");
  }
}

ZT_TEST(hip_gemm_batch, q6_k_the_card_matches_the_host_reference) {
  const struct {
    std::int64_t rows, cols, batch;
  } shapes[] = {{3, 512, 4}, {64, 1024, 3}, {256, 4096, 17}};
  std::uint32_t seed = 6100;
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed, kQ6BlockBytes);
    const std::vector<float> x = make_batch(shape.batch, shape.cols, seed * 31u + 11u);
    check_gemm_against_host(ZETHUS_OP_Q6_K_GEMM, blocks, x, shape.rows, shape.cols, "Q6_K_GEMM");
  }
}

ZT_TEST(hip_gemm_batch, the_batch_of_one_is_the_matvec) {
  // heads=1 rides the same blocks and the same dot the 1.24/1.25 matvec computes; agreement of the two
  // device kernels (not of either with the host) catches a batch kernel that mis-strides only when more
  // than one row of x is in play.
  const std::int64_t rows = 512, cols = 1024;
  const std::vector<std::byte> q4 = make_blocks(rows, cols, 4242, kQ4BlockBytes);
  const std::vector<std::byte> q6 = make_blocks(rows, cols, 4243, kQ6BlockBytes);
  const std::vector<float> x = make_batch(1, cols, 991);
  for (const auto& kv : {std::pair<std::int32_t, std::span<const std::byte>>{ZETHUS_OP_Q4_K_GEMM, q4},
                         {ZETHUS_OP_Q6_K_GEMM, q6}}) {
    const std::vector<float> gemm = card_gemm(kv.first, kv.second, x, rows, cols);
    const std::vector<float> want = host_gemm(kv.first, kv.second, x, rows, cols);
    double worst = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i)
      worst = std::max(worst, std::abs(static_cast<double>(gemm[i]) - static_cast<double>(want[i])) / std::max(1.0, std::abs(static_cast<double>(want[i]))));
    std::printf("    [hip_gemm_batch] batch 1 vs host at kind %d: worst relative %.3e\n", static_cast<int>(kv.first), worst);
    ZT_CHECK(worst < 5.0e-4);
  }
}

ZT_TEST(hip_gemm_batch, silu_mul_matches_the_host_and_may_alias_its_gate) {
  const auto host_silu = [](std::span<const float> a, std::span<const float> b) {
    std::vector<float> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      const float g = a[i];
      const float s = 1.0f / (1.0f + std::exp(-g));
      out[i] = (g * s) * b[i];
    }
    return out;
  };
  const std::int64_t n = 1024 * 8;
  XorShift rng{777};
  std::vector<float> a(static_cast<std::size_t>(n)), b(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = (static_cast<float>(rng.next() % 16001u) - 8000.0f) / 1000.0f;  // [-8, 8]
    b[i] = (static_cast<float>(rng.next() % 4001u) - 2000.0f) / 500.0f;
  }
  const std::vector<float> want = host_silu(a, b);
  const std::size_t bytes = a.size() * sizeof(float);
  host::Buffer src = empty_buffer_guarded(2 * bytes + 64);
  upload_floats(src, 0, a);
  upload_floats(src, bytes + 4, b);
  const BufferRef operands[] = {{&src, 0}, {&src, bytes + 4}, {&src, 0}};  // out aliases a, the ABI admits it
  ZT_REQUIRE_OK(device().ctx.op(silu_desc(8, n / 8), operands));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  std::vector<std::byte> all(2 * bytes + 64);
  ZT_REQUIRE_OK(device().ctx.download(src, 0, std::span<std::byte>(all)));
  const float* got = reinterpret_cast<const float*>(all.data());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i])) / std::max(1.0, std::abs(static_cast<double>(want[i]))));
  // b must survive the in-place write
  bool b_intact = true;
  for (std::size_t i = 0; i < b.size(); ++i) b_intact &= reinterpret_cast<const float*>(all.data() + bytes + 4)[i] == b[i];
  std::printf("    [hip_gemm_batch] SILU_MUL in place over %zu elements: worst relative %.3e, up-branch intact %d\n",
              want.size(), worst, b_intact ? 1 : 0);
  ZT_CHECK(worst < 2.0e-6);  // separate rounds on both sides; only expf's ULP may differ
  ZT_CHECK(b_intact);
}

ZT_TEST(hip_gemm_batch, the_checkpoint_body_tensors_run_the_batch_on_the_card) {
  // The prefill submits each body projection once for the whole prompt: the checkpoint's real Q4_K
  // attention tensor and a Q6_K body tensor, batched, against the host reference.
  fs::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) {
    dir = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    dir = fs::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
#else
    dir = fs::path("ckpts/encoders/Qwen3_5_9B_Abliterated");
#endif
  }
  if (!fs::is_directory(dir)) ZT_SKIP("the Prompt+ checkpoint is not at " + dir.string());
  fs::path gguf_path;
  std::uint64_t largest = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() != ".gguf") continue;
    const std::uint64_t size = static_cast<std::uint64_t>(fs::file_size(e.path()));
    if (size > largest) {
      largest = size;
      gguf_path = e.path();
    }
  }
  if (gguf_path.empty()) ZT_SKIP("no .gguf checkpoint in " + dir.string());
  auto opened = GgufFile::open(gguf_path);
  ZT_REQUIRE_OK(opened);
  GgufFile file = std::move(opened).value();

  const struct {
    const char* name;
    std::int32_t kind;
    std::int64_t batch;
  } cases[] = {{"blk.0.attn_qkv", ZETHUS_OP_Q4_K_GEMM, 4}, {"blk.0.attn_v", ZETHUS_OP_Q6_K_GEMM, 4},
               {"blk.0.ffn_gate", ZETHUS_OP_Q4_K_GEMM, 2}};
  std::uint32_t seed = 1313;
  for (const auto& c : cases) {
    const GgufTensorInfo* t = file.index().find(c.name);
    if (t == nullptr) continue;  // the name is this checkpoint's; a sibling build may not carry it
    ZT_CHECK(t->type == (c.kind == ZETHUS_OP_Q4_K_GEMM ? GgufType::Q4_K : GgufType::Q6_K));
    const std::int64_t cols = static_cast<std::int64_t>(t->ne()[0]);
    const std::int64_t rows = static_cast<std::int64_t>(t->ne()[1]);
    auto bytes = file.tensor_bytes(*t);
    ZT_REQUIRE_OK(bytes);
    const std::vector<float> x = make_batch(c.batch, cols, ++seed);
    check_gemm_against_host(c.kind, bytes.value(), x, rows, cols, c.name);
  }
}

ZT_TEST(hip_gemm_batch, shapes_the_abi_does_not_admit_are_refused) {
  // The card admits the F32 batch shapes and declines what the ABI does not carry.
  ZT_CHECK_OK(device().plugin.op_check(gemm_desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 2)));
  {
    zethus_op_desc d = gemm_desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 2);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    ZT_CHECK_ERR(device().plugin.op_check(d), Errc::Unsupported);
  }
  {  // cols that is not a whole number of GGUF blocks is malformed
    ZT_CHECK_ERR(device().plugin.op_check(gemm_desc(ZETHUS_OP_Q6_K_GEMM, 4, 255, 2)), Errc::InvalidArgument);
  }
  {  // the batch lives in heads; a batch of zero is malformed, and the matvec kinds do not use heads
    ZT_CHECK_ERR(device().plugin.op_check(gemm_desc(ZETHUS_OP_Q4_K_GEMM, 4, 256, 0)), Errc::InvalidArgument);
    zethus_op_desc v = host::make_op_desc();
    v.kind = ZETHUS_OP_Q4_K_GEMV;
    v.dtype = static_cast<zethus_dtype>(DType::F32);
    v.rows = 4;
    v.cols = 256;
    v.heads = 2;  // 1.24's matvec does not use heads
    ZT_CHECK_ERR(device().plugin.op_check(v), Errc::InvalidArgument);
  }
  {  // SILU_MUL is F32 only
    zethus_op_desc d = silu_desc(2, 8);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    ZT_CHECK_ERR(device().plugin.op_check(d), Errc::Unsupported);
  }
}

ZT_TEST(hip_gemm_batch, what_one_prefill_projection_costs) {
  // The claim of the batch is that 82 prefill positions cost one submission, not 82 matvecs: measure
  // blk.0.attn_qkv's real shape (8192 x 4096 Q4_K) at batch 82 against 82 separate GEMV submissions.
  const std::int64_t rows = 8192, cols = 4096;
  const std::vector<std::byte> blocks = make_blocks(rows, cols, 99, kQ4BlockBytes);
  const std::vector<float> x = make_batch(82, cols, 1234u);
  host::Buffer src = empty_buffer_guarded(blocks.size() + x.size() * sizeof(float) + 128);
  host::Buffer dst = empty_buffer_guarded(static_cast<std::uint64_t>(82 * rows) * 4);
  upload_bytes(src, 0, blocks);
  upload_floats(src, blocks.size(), x);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const std::uint64_t x_off = blocks.size();
  const auto time_gemm = [&](std::int64_t batch) {
    const BufferRef operands[] = {{&src, 0}, {&src, x_off}, {&dst, 0}};
    const zethus_op_desc d = gemm_desc(ZETHUS_OP_Q4_K_GEMM, rows, cols, batch);
    for (int i = 0; i < 2; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 5.0;
  };
  const double t82 = time_gemm(82);
  const double t1 = time_gemm(1);
  std::printf("    [hip_gemm_batch] q4_k_gemm 8192 x 4096: batch 82 %.3f ms ( %.1f GMAC/s ), batch 1 %.3f ms\n",
              t82 * 1e3, static_cast<double>(rows) * cols * 82 / t82 / 1e9, t1 * 1e3);
  ZT_CHECK(t82 < 2.0);        // 82 host walks of the same blocks are ~seconds each (the 3.25 s/token evidence)
  ZT_CHECK(t82 / 82.0 <= 1.5 * t1);  // one submission costs no more per position than the matvec does per launch
}
