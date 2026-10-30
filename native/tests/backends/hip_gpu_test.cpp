// The device half of the HIP plugin's conformance run: the shared device cases on the real GPU, through
// rocBLAS and through hipBLAS, plus checks that only a real device can answer.
//
// This binary creates HIP contexts, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it
// exits 77 and CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1,
// which takes the lease, exports the variable and releases the lease afterwards.
//
// It uses the vendor libraries the HIP SDK installed (HIP_PATH, or ZETHUS_BACKEND_DLL_DIRS); the static
// test is the one that pins the search path at an empty directory, not this one.
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "async_upload_conformance.hpp"
#include "gemm_conformance_cases.hpp"
#include "ops_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin hip_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

bool starts_with(const std::string& text, const char* prefix) { return text.rfind(prefix, 0) == 0; }

}  // namespace

// ---------------------------------------------------------------------------------------- the shared suite

#define ZT_HIP_DEVICE_CASE(name)                                                                   \
  ZT_TEST(hip_device, name) {                                                                      \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_DEVICE_CASES(ZT_HIP_DEVICE_CASE)

// The ABI 1.1 operations on the device: every operation, every storage type combination, the shapes of one LTX 2.5
// block, buffer offsets and the aliasing and extent guards, against the suite's own float64 oracle.
#define ZT_HIP_OP_DEVICE_CASE(name)                                                                \
  ZT_TEST(hip_device_ops, name) {                                                                  \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_OP_DEVICE_CASES(ZT_HIP_OP_DEVICE_CASE)

// ABI 1.10, uploads that overlap the compute: the rules around them and the data movement of the copy stream and the staging ring
// (a single call of 72 MiB goes through a 64 MiB ring).
#define ZT_HIP_ASYNC_DEVICE_CASE(name)                                                             \
  ZT_TEST(hip_device_async, name) {                                                                \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_ASYNC_DEVICE_CASES(ZT_HIP_ASYNC_DEVICE_CASE)

// ----------------------------------------------------------------------------------------- the real device

ZT_TEST(hip_device, reports_the_real_device_and_the_libraries_behind_it) {
  Fixture f = Fixture::make(hip_plugin(), true);
  const auto info = f.ctx().info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK(!info.value().device_name.empty());
  ZT_CHECK(starts_with(info.value().architecture, "gfx"));
  ZT_CHECK(info.value().total_memory_bytes > 0);
  ZT_CHECK(info.value().free_memory_bytes <= info.value().total_memory_bytes);
  ZT_CHECK(!info.value().runtime_version.empty());
  ZT_CHECK(info.value().runtime_version != "unknown");
  // The libraries are reported as they answer, not as the plugin was built.
  ZT_CHECK(info.value().library_versions.find("rocblas ") != std::string::npos);
  ZT_CHECK(info.value().library_versions.find("hipblas") != std::string::npos);
  ZT_CHECK(info.value().library_versions.find("unavailable") == std::string::npos);
}

ZT_TEST(hip_device, larger_products_agree_with_the_oracle_through_every_implementation) {
  // Several tiles in every direction, none of the sizes a power of two, a batch, padded leading
  // dimensions and strides, and B transposed (the linear-layer layout). All sizes are multiples of four so
  // an int8 failure here is a wrong result and not a vendor alignment rule.
  Fixture f = Fixture::make(hip_plugin(), true);
  std::uint64_t seed = 9000;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    Spec s = spec_for(lc.combo);
    s.impl = lc.impl;
    s.m = 160;
    s.n = 192;
    s.k = 224;
    s.tb = true;
    s.pad_ld = 8;
    s.batch = 2;
    s.pad_stride = 16;
    s.seed = ++seed;
    typical_scalars(s);
    check_spec(f, s, lc.impl.c_str());
  }
}

ZT_TEST(hip_device, the_two_libraries_give_the_same_answers) {
  // The same operands through each implementation by name; both are checked against the oracle, which
  // makes them agree with each other to the output type's tolerance.
  Fixture f = Fixture::make(hip_plugin(), true);
  ZT_REQUIRE_EQ(f.impls.size(), 2u);
  const zethus_gemm_type_combo combo = {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F32};
  for (const host::GemmImplementation& impl : f.impls) {
    ZT_REQUIRE(lists_combo(impl, combo));
    Spec s = spec_for(combo);
    s.impl = impl.name;
    s.m = 96;
    s.n = 80;
    s.k = 64;
    s.seed = 777;  // identical data for both
    typical_scalars(s);
    check_spec(f, s, impl.name.c_str());
  }
}

// The operations and the attention live in different code objects. A context that had run an operation looked every later
// kernel up in the operation image, so the fused attention failed with "the device image for gfx1100 has no kernel named
// 'zethus_flash_v_transpose_bf16'". The H3 block, the first job to run an operation and an attention on one context, found it;
// every earlier test used a fresh context per operation. This runs ADD, then FLASH_ATTN, then ADD again on one context.
//
// The attention's numbers are exact: q and k are zero, so every key gets the same weight (1/128, exact in float32), and v is
// the constant 0.5, so each output is 128 * (1/128 * 0.5) = 0.5 whatever the order of the sums.
ZT_TEST(hip_device, an_operation_then_an_attention_then_an_operation_share_one_context) {
  Fixture f = Fixture::make(hip_plugin(), true);
  host::Context& ctx = f.ctx();
  const auto bytes_of = [](const auto& values) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(values[0]));
  };

  constexpr std::uint64_t kRows = 4, kCols = 8, kCount = kRows * kCols;
  std::vector<float> a(kCount), b(kCount);
  for (std::uint64_t i = 0; i < kCount; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = static_cast<float>(2 * i + 1);
  }
  auto a_buf = ctx.allocate(kCount * sizeof(float));
  ZT_REQUIRE_OK(a_buf);
  auto b_buf = ctx.allocate(kCount * sizeof(float));
  ZT_REQUIRE_OK(b_buf);
  auto y_buf = ctx.allocate(kCount * sizeof(float));
  ZT_REQUIRE_OK(y_buf);
  ZT_REQUIRE_OK(ctx.upload(a_buf.value(), 0, bytes_of(a)));
  ZT_REQUIRE_OK(ctx.upload(b_buf.value(), 0, bytes_of(b)));
  zethus_op_desc add = host::make_op_desc();
  add.kind = ZETHUS_OP_ADD;
  add.dtype = ZETHUS_DTYPE_F32;
  add.rows = static_cast<std::int64_t>(kRows);
  add.cols = static_cast<std::int64_t>(kCols);
  const host::BufferRef add_refs[] = {{&a_buf.value(), 0}, {&b_buf.value(), 0}, {&y_buf.value(), 0}};
  const auto run_add_and_check = [&](const char* when) {
    ZT_REQUIRE_OK(ctx.op(add, add_refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<float> y(kCount, -1.0f);
    ZT_REQUIRE_OK(ctx.download(y_buf.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(y.data()), y.size() * sizeof(float))));
    for (std::uint64_t i = 0; i < kCount; ++i) {
      if (y[i] != a[i] + b[i]) {
        ::zt::record_failure(__FILE__, __LINE__,
                             std::string("ADD ") + when + ": element " + std::to_string(i) + " is " + std::to_string(y[i]) +
                                 ", expected " + std::to_string(a[i] + b[i]));
      }
    }
  };
  run_add_and_check("before the attention");

  // One sequence, one head, 128 query rows, 128 key rows, bf16: q = k = 0 (0x0000), v = 0.5 (0x3F00).
  constexpr std::uint64_t kAttnRows = 128, kAttnHeadDim = 128, kAttnElements = kAttnRows * kAttnHeadDim;
  const std::vector<std::uint16_t> zeros(kAttnElements, 0x0000), halves(kAttnElements, 0x3F00);
  auto q = ctx.allocate(kAttnElements * 2);
  ZT_REQUIRE_OK(q);
  auto k = ctx.allocate(kAttnElements * 2);
  ZT_REQUIRE_OK(k);
  auto v = ctx.allocate(kAttnElements * 2);
  ZT_REQUIRE_OK(v);
  auto out = ctx.allocate(kAttnElements * 2);
  ZT_REQUIRE_OK(out);
  auto v_t = ctx.allocate(kAttnElements * 2);  // the V^T scratch: batch * heads * 128 * the key rows rounded up to 64
  ZT_REQUIRE_OK(v_t);
  ZT_REQUIRE_OK(ctx.upload(q.value(), 0, bytes_of(zeros)));
  ZT_REQUIRE_OK(ctx.upload(k.value(), 0, bytes_of(zeros)));
  ZT_REQUIRE_OK(ctx.upload(v.value(), 0, bytes_of(halves)));
  zethus_op_desc flash = host::make_op_desc();
  flash.kind = ZETHUS_OP_FLASH_ATTN;
  flash.dtype = ZETHUS_DTYPE_BF16;
  flash.rows = static_cast<std::int64_t>(kAttnRows);
  flash.heads = 1;
  flash.head_dim = static_cast<std::int64_t>(kAttnHeadDim);
  flash.scalar = 1.4426950408889634 / 11.313708498984761;  // log2(e) / sqrt(128), the ordinary softmax scale
  flash.attn_batch = 1;
  flash.attn_key_rows = static_cast<std::int64_t>(kAttnRows);
  flash.attn_row_stride = static_cast<std::int64_t>(kAttnHeadDim);
  flash.attn_head_group = 0;
  const host::BufferRef flash_refs[] = {{&q.value(), 0}, {&k.value(), 0}, {&v.value(), 0}, {&out.value(), 0}, {&v_t.value(), 0}};
  ZT_REQUIRE_OK(ctx.op(flash, flash_refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> got(kAttnElements, 0xFFFF);
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 2)));
  std::uint64_t wrong = 0;
  for (const std::uint16_t value : got) wrong += value != 0x3F00 ? 1u : 0u;
  ZT_CHECK_EQ(wrong, 0u);

  run_add_and_check("after the attention");
}
