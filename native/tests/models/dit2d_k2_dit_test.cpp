// Stage B3-B: the native Krea 2 DiT forward smoke test (docs/NATIVE_DIT2D_PLAN.md).
//
// Builds the K2DiT from the real Krea 2 checkpoint (ckpts/krea/KreaNoct_V4_int8_convrot.safetensors):
// the DiT-level pieces (first, txtfusion, txtmlp, tmlp/tproj, last) and ONE of the 28 native K2
// blocks, then runs one forward on the mock backend and checks the output is shaped, finite and
// non-zero. One block keeps the test inside a host-sized pretend device (a K2 block's layers are
// about 2 GB as float32 on the mock); the test asks for the prefix, not a re-tuned layout.
//
// This is a structure/shape/wiring test, not a numerical one: the K2 interleaved 3-axis rope and
// the attention mask are not ported yet (documented in the plan), so the values are not the
// worker's.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/dit2d_k2_dit.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;

const std::filesystem::path kK2Checkpoint = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
const std::filesystem::path kQuantoCheckpoint = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "krea" / "Krea2Turbo_quanto_bf16_int8.safetensors";

// The mock device size is read when a context is made; the DiT-level pieces plus one block
// need a few GB.
struct MockDevice {
  MockDevice() {
#ifdef _WIN32
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "8192");
#else
    (void)setenv("ZETHUS_MOCK_MEMORY_MB", "8192", 1);
#endif
  }
};

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

ZT_TEST(dit2d_k2_dit, run_finite_on_the_mock_backend) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);
  ZT_REQUIRE_EQ(dit.value().block_count(), 1u);

  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64, 0.01F);
  std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  Result<std::vector<float>> out = dit.value().run(img, context, 0.5);
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().size(), static_cast<std::size_t>(T) * 64);

  double norm = 0.0;
  bool finite = true;
  for (const float v : out.value()) {
    if (!std::isfinite(v)) finite = false;
    norm += static_cast<double>(v) * v;
  }
  ZT_CHECK(finite);
  ZT_CHECK(norm > 0.0);
}

ZT_TEST(dit2d_k2_dit, run_twice_with_streaming_blocks_matches_fresh_model) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();

  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img1(static_cast<std::size_t>(T) * 64, 0.01F);
  std::vector<float> img2(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img2.size(); ++i) img2[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);

  std::vector<float> got_reused;
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/2);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img1, context, 0.8));
    Result<std::vector<float>> out2 = dit.value().run(img2, context, 0.4);
    ZT_REQUIRE_OK(out2);
    got_reused = std::move(out2).value();
  }

  Result<K2DiT> fresh = K2DiT::create(ctx, file.value(), /*block_count=*/2);
  ZT_REQUIRE_OK(fresh);
  Result<std::vector<float>> expected = fresh.value().run(img2, context, 0.4);
  ZT_REQUIRE_OK(expected);

  ZT_REQUIRE_EQ(got_reused.size(), expected.value().size());
  double max_diff = 0.0;
  for (std::size_t i = 0; i < got_reused.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(static_cast<double>(got_reused[i]) - expected.value()[i]));
  }
  ZT_CHECK(max_diff < 1e-4);
}

ZT_TEST(dit2d_k2_dit, block_weights_retain_int8_storage) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);
  const double block_mib = static_cast<double>(ctx.allocation_stats().live_bytes) / (1024.0 * 1024.0);
  // One block is ~469 MiB as INT8, versus ~1.83 GiB after the F32 dequantization path.
  ZT_CHECK(block_mib < 768.0);
}

ZT_TEST(dit2d_k2_dit, quanto_block_weights_retain_int8_storage) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQuantoCheckpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);
  const double block_mib = static_cast<double>(ctx.allocation_stats().live_bytes) / (1024.0 * 1024.0);
  // rotation_group=0 means no rotation, not W8A16. The same ~469 MiB INT8 payload must remain compressed.
  ZT_CHECK(block_mib < 768.0);
}

ZT_TEST(dit2d_k2_dit, reuses_device_scratch_when_text_changes) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);

  constexpr std::uint32_t T = 4, L = 3;
  std::vector<float> img(static_cast<std::size_t>(T) * 64, 0.01F);
  std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  ZT_REQUIRE_OK(dit.value().run(img, context, 0.5));
  std::fill(context.begin(), context.end(), 0.02F);

  const std::uint64_t before = ctx.allocation_stats().allocations;
  Result<std::vector<float>> out = dit.value().run(img, context, 0.5);
  ZT_REQUIRE_OK(out);
  const std::uint64_t allocations = ctx.allocation_stats().allocations - before;
  // Weights and text scratch are resident after run one. Only the small host-interface time/image
  // projections may make temporary buffers; text fusion, txtmlp and the final layer must reuse theirs.
  ZT_CHECK(allocations <= 32u);

  // Growing L replaces the text path, but must not empty the final layer's resident buffers.
  std::vector<float> longer_context(static_cast<std::size_t>(5) * 12 * 2560, 0.03F);
  Result<std::vector<float>> longer = dit.value().run(img, longer_context, 0.5);
  ZT_REQUIRE_OK(longer);
  ZT_REQUIRE_EQ(longer.value().size(), static_cast<std::size_t>(T) * 64);

  // L=40 needs more refiner scores but fewer sequence rows than the layerwise chunks. Those growing
  // score requirements must not shrink sequence_capacity and force another allocation on the next run.
  std::vector<float> medium_context(static_cast<std::size_t>(40) * 12 * 2560, 0.04F);
  ZT_REQUIRE_OK(dit.value().run(img, medium_context, 0.5));
  std::fill(medium_context.begin(), medium_context.end(), 0.05F);
  const std::uint64_t medium_before = ctx.allocation_stats().allocations;
  ZT_REQUIRE_OK(dit.value().run(img, medium_context, 0.5));
  ZT_CHECK(ctx.allocation_stats().allocations - medium_before <= 32u);
}

// Conditioning tokens (edit/style/pose): the same image run with and without a conditioning
// frame must differ (the tokens attend), a mismatched span count is refused, and the plain
// run's output shape is unchanged.
ZT_TEST(dit2d_k2_dit, conditioning_tokens_change_the_velocity_and_refuse_mismatch) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);

  constexpr std::uint32_t T = 4, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.01F * (static_cast<float>(i % 7) - 3.0F);
  std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);

  Result<std::vector<float>> plain = dit.value().run(img, context, 0.5, 2, 2);
  ZT_REQUIRE_OK(plain);

  std::vector<float> cond(static_cast<std::size_t>(2) * 64, 0.05F);  // one 1x2 frame
  const std::vector<CondSpan> spans{CondSpan{1, 2}};
  Result<std::vector<float>> conditioned = dit.value().run(img, context, 0.5, 2, 2, cond, spans);
  ZT_REQUIRE_OK(conditioned);
  ZT_REQUIRE_EQ(conditioned.value().size(), static_cast<std::size_t>(T) * 64);
  double diff = 0.0;
  for (std::size_t i = 0; i < plain.value().size(); ++i) {
    const double d = plain.value()[i] - conditioned.value()[i];
    diff += d * d;
  }
  ZT_CHECK(diff > 0.0);

  // A span count that disagrees with the token count is refused by name.
  Result<std::vector<float>> bad =
      dit.value().run(img, context, 0.5, 2, 2, cond, std::vector<CondSpan>{CondSpan{2, 2}});
  ZT_CHECK(!bad);
}

// An environment variable of the process for the length of a scope (an empty value removes it).
class ProcessVariable {
 public:
  ProcessVariable(const char* name, const char* value) : name_(name) { set(value); }
  ~ProcessVariable() { set(""); }
  ProcessVariable(const ProcessVariable&) = delete;
  ProcessVariable& operator=(const ProcessVariable&) = delete;

 private:
  void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value);
#else
    if (*value == '\0') {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value, 1);
    }
#endif
  }
  const char* name_;
};

// The Krea 2 blocks take the diagnostic's choice (BlockOptions::VectorUpload::Auto) only for a job without adapters: with adapters the
// verified separate path stays.
ZT_TEST(dit2d_k2_dit, the_vectors_way_up_is_left_to_the_diagnostic_only_without_adapters) {
  ZT_CHECK(krea_vector_upload(nullptr) == h3::BlockOptions::VectorUpload::Auto);
  const models::AdapterStack stack;
  ZT_CHECK(krea_vector_upload(&stack) == h3::BlockOptions::VectorUpload::Separate);
}

// Without the knob a K2 DiT's block uploads its four vectors as four uploads (the verified path); with ZETHUS_VECTOR_PACK=packed, once, as
// one range of 50,176 bytes with no padding.
ZT_TEST(dit2d_k2_dit, the_blocks_vectors_are_packed_only_when_the_knob_says_so) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  {
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    ZT_CHECK_EQ(dit.value().vector_stats().uploads, std::uint64_t{4});
    ZT_CHECK_EQ(dit.value().vector_stats().payload_bytes, std::uint64_t{50176});
    ZT_CHECK_EQ(dit.value().vector_stats().pack_buffer_bytes, std::uint64_t{0});
  }
  const ProcessVariable knob("ZETHUS_VECTOR_PACK", "packed");
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
  ZT_REQUIRE_OK(dit);
  ZT_CHECK_EQ(dit.value().vector_stats().uploads, std::uint64_t{1});
  ZT_CHECK_EQ(dit.value().vector_stats().payload_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(dit.value().vector_stats().pad_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(dit.value().vector_stats().pack_buffer_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(dit.value().vector_stats().staging_allocations, std::uint64_t{1});
}
