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
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "adapter_fixture.hpp"
#include "h3_reference.hpp"
#include "zethus/core/dit2d_k2_dit.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;
using zt::adapter_fixture::Tensor;
using zt::adapter_fixture::write_safetensors;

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

// What a three-block DiT did over two steps, by its own account.
struct TailLedger {
  std::vector<float> out;
  std::uint32_t resident{0}, streamed{0};
  Residency residency{Residency::Full};
  std::uint64_t prefetches{0}, reloads{0};
};

// The device budget under which K2DiT::create holds `resident` of three blocks: what came before the block on the device (a one-block
// model's live bytes less its one set), and that many sets and half of one more, so the fit (the floor of the division) is `resident`.
// A budget and not resident_budget_mb, which the pipeline treats as a floor.
std::uint64_t budget_holding(std::uint32_t resident) {
  host::Context probe = mock_context();
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  Result<K2DiT> dit = K2DiT::create(probe, file.value(), 1);
  ZT_REQUIRE_OK(dit);
  const std::uint64_t set = dit.value().resident_weight_bytes();
  ZT_REQUIRE(set > 0);
  return probe.allocation_stats().live_bytes - set + set * resident + set / 2;
}

// The tail of a DiT that is not all resident streams through one set of buffers, reloaded in place after a wait for the run that read
// it, and the device waits for the upload. With ZETHUS_TAIL_PREFETCH=1 (a diagnostic: off until a device receipt has shown the gain) and
// no adapters, every streamed block after the first of a step is staged ahead instead: its weights are queued on the copy stream as soon
// as the run before it is queued, into the set the block before that read (H3Block::prefetch behind the mark taken after that run, the H3
// transformer's sequence), and switched in by the fence. Whatever the residency - all three blocks resident (full), two resident and the
// third streamed through the second's set (partial), or the born set alone streaming the other two (streaming) - the two ways give the
// same bits, and the DiT says which residency it has and what its tail did. The first step loads its first streamed block the original
// way; from the second step on every streamed block is staged ahead, the step's first one behind the last pinned block's run. Nothing is
// staged across a step.
ZT_TEST(dit2d_k2_dit, the_tail_streams_ahead_of_its_run_and_is_the_serial_tail_bit_for_bit) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);

  const auto two_steps = [&](std::uint64_t budget) {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, budget);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8));  // a step before: the tail has been through once
    Result<std::vector<float>> out = dit.value().run(img, context, 0.4);
    ZT_REQUIRE_OK(out);
    TailLedger ledger;
    ledger.out = std::move(out).value();
    ledger.resident = dit.value().resident_block_count();
    ledger.streamed = dit.value().streamed_block_count();
    ledger.residency = dit.value().residency();
    ledger.prefetches = dit.value().tail_prefetch_count();
    ledger.reloads = dit.value().tail_reload_count();
    return ledger;
  };

  struct Case {
    const char* name;
    std::uint64_t budget;
    Residency residency;
    std::uint32_t streamed;
    std::uint64_t serial_reloads, ahead_prefetches, ahead_reloads;
  };
  const std::uint64_t full = budget_holding(3), two = budget_holding(2);
  const Case cases[] = {
      {"full", full, Residency::Full, 0, 0, 0, 0},
      {"partial", two, Residency::Partial, 2, 3, 3, 0},
      {"streaming", 0, Residency::Streaming, 3, 5, 4, 1},
  };
  for (const Case& c : cases) {
    TailLedger serial, ahead;
    {
      const ProcessVariable off("ZETHUS_TAIL_PREFETCH", "");
      serial = two_steps(c.budget);
    }
    {
      const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
      ahead = two_steps(c.budget);
    }
    ZT_REQUIRE(serial.residency == c.residency);
    ZT_REQUIRE_EQ(serial.streamed, c.streamed);
    ZT_REQUIRE(ahead.residency == c.residency);
    ZT_REQUIRE_EQ(ahead.resident, serial.resident);
    ZT_REQUIRE_EQ(serial.prefetches, std::uint64_t{0});
    ZT_REQUIRE_EQ(serial.reloads, c.serial_reloads);
    ZT_REQUIRE_EQ(ahead.prefetches, c.ahead_prefetches);
    ZT_REQUIRE_EQ(ahead.reloads, c.ahead_reloads);
    if (ahead.out != serial.out) {
      zt::record_failure(__FILE__, __LINE__, strf("%s residency: the tail staged ahead is not the serial tail (%zu against %zu values)",
                                                  c.name, ahead.out.size(), serial.out.size()));
    }
  }
}

// The tail is staged ahead only where there is a tail. With three of four blocks resident (two pinned and two streamed through the third's
// set), a step stages its two streamed blocks and nothing else: the first run stages the second behind the first's run, and from the second
// step on the first goes up behind the last pinned block's run. A pinned block is on the card already. The first form of the staging asked
// only whether the next block was the one in the streaming slot, so it staged every pinned block too: four hundred and thirty-one staged
// blocks for an eight-step guided job on the card whose tail was three (2026-12-21), each one a block's weights copied for nothing.
ZT_TEST(dit2d_k2_dit, only_the_streamed_blocks_are_staged_ahead_never_a_pinned_one) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  const std::uint64_t three = budget_holding(3);  // three of four blocks resident: two pinned, two streamed

  const auto two_steps = [&]() {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 4, nullptr, three);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8));  // a step before: the tail has been through once
    Result<std::vector<float>> out = dit.value().run(img, context, 0.4);
    ZT_REQUIRE_OK(out);
    TailLedger ledger;
    ledger.out = std::move(out).value();
    ledger.resident = dit.value().resident_block_count();
    ledger.streamed = dit.value().streamed_block_count();
    ledger.prefetches = dit.value().tail_prefetch_count();
    ledger.reloads = dit.value().tail_reload_count();
    return ledger;
  };
  TailLedger serial, ahead;
  {
    const ProcessVariable off("ZETHUS_TAIL_PREFETCH", "");
    serial = two_steps();
  }
  {
    const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
    ahead = two_steps();
  }
  ZT_REQUIRE_EQ(ahead.resident, std::uint32_t{3});
  ZT_REQUIRE_EQ(ahead.streamed, std::uint32_t{2});
  ZT_CHECK_EQ(serial.resident, ahead.resident);
  ZT_CHECK_EQ(serial.streamed, ahead.streamed);
  ZT_CHECK_EQ(serial.prefetches, std::uint64_t{0});
  ZT_CHECK_EQ(serial.reloads, std::uint64_t{3});  // two streamed blocks over two steps, the first load not a reload
  ZT_CHECK_EQ(ahead.prefetches, std::uint64_t{3});  // one behind the first streamed block's run, then two a step
  ZT_CHECK_EQ(ahead.reloads, std::uint64_t{0});
  if (ahead.out != serial.out) {
    zt::record_failure(__FILE__, __LINE__, "three of four resident: the tail staged ahead is not the serial tail");
  }
}

// The second set the tail streams ahead into is one block more on the card, and it is taken only from what the device has free when
// the first prefetch would make it (the born set's layers and vectors measured, not a share of the bank's budget). A card that holds the
// model and its working set but not a second set keeps the serial tail from the first step on, without asking again: the model is whole
// and the steps are the serial steps.
ZT_TEST(dit2d_k2_dit, a_tail_with_no_room_for_the_second_set_keeps_the_serial_way) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 7) - 3.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  const std::uint64_t two = budget_holding(2);

  std::uint64_t model_bytes = 0, working_set = 0, second_set = 0;
  {
    host::Context roomy = mock_context();
    Result<K2DiT> dit = K2DiT::create(roomy, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    model_bytes = roomy.allocation_stats().live_bytes;
    second_set = dit.value().standby_bytes();
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8));
    working_set = roomy.allocation_stats().live_bytes - model_bytes;
  }
  ZT_REQUIRE(second_set > 0);

  std::vector<float> serial;
  {
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8));
    Result<std::vector<float>> out = dit.value().run(img, context, 0.4);
    ZT_REQUIRE_OK(out);
    serial = std::move(out).value();
    ZT_REQUIRE_EQ(dit.value().tail_prefetch_count(), std::uint64_t{0});
    ZT_REQUIRE_EQ(dit.value().tail_reload_count(), std::uint64_t{3});
  }
  // a device that holds the model, its working set and a quarter of a second set
  const std::uint64_t mib = (model_bytes + working_set + second_set / 4 + (1ull << 20) - 1) >> 20;
  const std::string size = std::to_string(mib);
  std::vector<float> tight;
  {
    const ProcessVariable small("ZETHUS_MOCK_MEMORY_MB", size.c_str());
    const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8));
    Result<std::vector<float>> out = dit.value().run(img, context, 0.4);
    ZT_REQUIRE_OK(out);
    tight = std::move(out).value();
    ZT_REQUIRE(dit.value().residency() == Residency::Partial);
    ZT_REQUIRE_EQ(dit.value().tail_prefetch_count(), std::uint64_t{0});
    ZT_REQUIRE_EQ(dit.value().tail_reload_count(), std::uint64_t{3});
  }
  ZT_REQUIRE(tight == serial);
}

// A step whose staged copy the device refuses ends with nothing left for the next one: the copy in flight is waited for and what it
// wrote is forgotten, so the next step never switches to a half-staged set, and it is the step of a model that did not stream ahead.
// (The mock refuses the seventh asynchronous upload after the knob is new: the first asynchronous uploads of a run are a prefetch's
// copies, and the synchronous ones around them are not counted.)
ZT_TEST(dit2d_k2_dit, a_refused_tail_copy_ends_the_step_with_nothing_staged_and_the_next_step_is_whole) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  const std::uint64_t two = budget_holding(2);

  std::vector<float> after;
  {
    const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    {
      const ProcessVariable fault("ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT", "7");
      Result<std::vector<float>> failed = dit.value().run(img, context, 0.8);
      ZT_REQUIRE(!failed);
      ZT_CHECK(failed.error().message.find("injected upload failure") != std::string::npos);
      ZT_CHECK(!dit.value().has_tail_prefetch());
    }
    Result<std::vector<float>> out = dit.value().run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    after = std::move(out).value();
  }
  std::vector<float> serial;
  {
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    Result<std::vector<float>> out = dit.value().run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    serial = std::move(out).value();
  }
  ZT_REQUIRE(after == serial);
}

// A step whose activation's fence the device refuses ends the same way: the staged block is not left behind for the next step, which is
// the step of a model that did not stream ahead. (The mock refuses the first fence of the process, the first activation's: no other
// fence comes before it.)
ZT_TEST(dit2d_k2_dit, a_refused_fence_leaves_nothing_staged_and_the_next_step_is_whole) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  const std::uint64_t two = budget_holding(2);

  std::vector<float> after;
  {
    const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    {
      const ProcessVariable fault("ZETHUS_MOCK_FENCE_FAIL_AT", "1");
      Result<std::vector<float>> failed = dit.value().run(img, context, 0.8);
      ZT_REQUIRE(!failed);
      ZT_CHECK(failed.error().message.find("injected fence failure") != std::string::npos);
      ZT_CHECK(!dit.value().has_tail_prefetch());  // the block that was staged for the activation is not left behind
    }
    Result<std::vector<float>> out = dit.value().run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    after = std::move(out).value();
  }
  std::vector<float> serial;
  {
    host::Context ctx = mock_context();
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, two);
    ZT_REQUIRE_OK(dit);
    Result<std::vector<float>> out = dit.value().run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    serial = std::move(out).value();
  }
  ZT_REQUIRE(after == serial);
}

// A LoRA on a text-fusion linear follows the DiT across its transient releases. The adapters are folded into the layer's device
// weight; release_transient (every caching job's end, dit2d_pipeline.cpp) lets that weight go, and the next run uploads the base
// again, which has to take the fold again - or a warm job's text fusion runs without its LoRA. Signed: the cold run is not the run
// without the adapter, and the warm run is the cold run bit for bit, as is a run that let its prompt weights go mid-job. The text
// differs from token to token and layer to layer: one value everywhere makes every query and key of the layerwise attention the same.
ZT_TEST(dit2d_k2_dit, a_warm_run_folds_the_text_fusion_adapters_onto_the_base_it_uploads_again) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  const std::string module = "txtfusion.layerwise_blocks.0.attn.wq";
  const TensorInfo* w = file.value().index().find(module + ".weight");
  ZT_REQUIRE(w != nullptr);
  Tensor a{module + ".lora_A.weight", "F32", {2, w->dims[1]}, std::vector<std::uint8_t>(2 * w->dims[1] * 4)};
  Tensor b{module + ".lora_B.weight", "F32", {w->dims[0], 2}, std::vector<std::uint8_t>(w->dims[0] * 2 * 4)};
  for (std::size_t i = 0; i < a.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 13) - 6);
    std::memcpy(a.bytes.data() + i * 4, &v, 4);
  }
  for (std::size_t i = 0; i < b.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 11) - 5);
    std::memcpy(b.bytes.data() + i * 4, &v, 4);
  }
  const std::filesystem::path lora = write_safetensors(zt::scratch_dir() / "dit2d_k2_txtfusion_lora.safetensors", {a, b});
  models::AdapterRequest request{"txtfusion", lora, 1.0, 2, 0.0};
  Result<models::AdapterStack> stack = models::AdapterStack::open("krea_noct", kK2Checkpoint.parent_path(), {&request, 1});
  ZT_REQUIRE_OK(stack);
  ZT_REQUIRE_EQ(stack.value().layers(module).size(), std::size_t{1});

  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560);
  for (std::size_t i = 0; i < context.size(); ++i) context[i] = 0.02F * static_cast<float>(static_cast<int>(i % 11) - 5);
  std::vector<float> plain;
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    Result<std::vector<float>> out = dit.value().run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    plain = std::move(out).value();
  }
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1, &stack.value());
  ZT_REQUIRE_OK(dit);
  Result<std::vector<float>> cold = dit.value().run(img, context, 0.8);
  ZT_REQUIRE_OK(cold);
  dit.value().release_transient();  // what a caching job's end does
  Result<std::vector<float>> warm = dit.value().run(img, context, 0.8);
  ZT_REQUIRE_OK(warm);
  ZT_REQUIRE(cold.value() != plain);  // signed: the adapter is in the cold run
  if (warm.value() != cold.value()) {
    zt::record_failure(__FILE__, __LINE__, "the warm run's text fusion lost its adapters: the base went up without the fold");
  }
  dit.value().release_transient();
  dit.value().free_prompt_weights_after_encode(true);  // and a job that lets its prompt weights go mid-job uploads them again too
  Result<std::vector<float>> freed = dit.value().run(img, context, 0.8);
  ZT_REQUIRE_OK(freed);
  if (freed.value() != cold.value()) {
    zt::record_failure(__FILE__, __LINE__, "the run after the prompt weights were let go lost its adapters");
  }
}

// The text fusion runs once per context a model is given, not once per step. Without CFG that is once; with CFG the two legs
// alternate every step, and one slot encoded each of them again on every step. Two are kept and a third replaces the oldest. The
// values are those of models that had seen one context only.
ZT_TEST(dit2d_k2_dit, the_text_fusion_prepares_a_context_once_and_keeps_two_for_cfg) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 2, L = 2;
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const auto text = [](int period, int shift) {
    std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560);
    for (std::size_t i = 0; i < context.size(); ++i) context[i] = 0.02F * static_cast<float>(static_cast<int>(i % period) - shift);
    return context;
  };
  const std::vector<float> a = text(11, 5), b = text(13, 6), c = text(7, 3);
  const auto run = [&](K2DiT& dit, const std::vector<float>& context) {
    Result<std::vector<float>> out = dit.run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    return std::move(out).value();
  };
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    (void)run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{1});
    (void)run(dit.value(), a);
    (void)run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{1});  // without CFG, once
  }
  std::vector<float> a1, b1;
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    a1 = run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{1});
    b1 = run(dit.value(), b);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{2});
    const std::vector<float> a2 = run(dit.value(), a);
    const std::vector<float> b2 = run(dit.value(), b);
    if (dit.value().text_encode_count() != std::uint64_t{2}) {  // two legs, two prepares, however many steps
      zt::record_failure(__FILE__, __LINE__, "the alternating legs were prepared again on a later step");
    }
    ZT_REQUIRE(a2 == a1);
    ZT_REQUIRE(b2 == b1);
    (void)run(dit.value(), c);  // a third context: the oldest goes
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{3});
    (void)run(dit.value(), c);
    (void)run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{4});
    (void)run(dit.value(), a);
    (void)run(dit.value(), c);
    (void)run(dit.value(), c);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{4});
  }
  for (const int which : {0, 1}) {
    Result<K2DiT> fresh = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(fresh);
    const std::vector<float> one = run(fresh.value(), which == 0 ? a : b);
    ZT_REQUIRE(one == (which == 0 ? a1 : b1));
  }
}

// With CFG the prompt-only weights wait for both preparations: the second leg still needs them. They are let go after the second
// context is prepared, not the first, and a job's preparations are its own across a transient release. The legs may differ in
// length; a repeated prompt is one context, prepared once and let go after.
ZT_TEST(dit2d_k2_dit, with_cfg_the_prompt_weights_wait_for_both_preparations) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  std::vector<float> img(static_cast<std::size_t>(2) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const auto text = [](std::uint32_t tokens, int period, int shift) {
    std::vector<float> context(static_cast<std::size_t>(tokens) * 12 * 2560);
    for (std::size_t i = 0; i < context.size(); ++i) context[i] = 0.02F * static_cast<float>(static_cast<int>(i % period) - shift);
    return context;
  };
  const std::vector<float> a = text(2, 11, 5), b = text(3, 13, 6);  // unequal lengths
  const auto run = [&](K2DiT& dit, const std::vector<float>& context) {
    Result<std::vector<float>> out = dit.run(img, context, 0.8);
    ZT_REQUIRE_OK(out);
    return std::move(out).value();
  };
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    dit.value().free_prompt_weights_after_encode(true, 2);
    (void)run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{1});
    const std::uint64_t live_after_a = ctx.allocation_stats().live_bytes;
    (void)run(dit.value(), b);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{2});
    const std::uint64_t live_after_b = ctx.allocation_stats().live_bytes;
    if (!(live_after_b < live_after_a)) {  // the prompt-only weights are gone, and the longer step's buffers are the smaller part
      zt::record_failure(__FILE__, __LINE__, "the prompt-only weights stayed on the card after both preparations");
    }
    (void)run(dit.value(), a);
    (void)run(dit.value(), b);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{2});
    dit.value().release_transient();  // a warm job prepares its own
    (void)run(dit.value(), b);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{3});
  }
  {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
    ZT_REQUIRE_OK(dit);
    dit.value().free_prompt_weights_after_encode(true, 1);  // a repeated prompt: the pipeline asks for one context
    (void)run(dit.value(), a);
    const std::uint64_t live_after_first = ctx.allocation_stats().live_bytes;
    (void)run(dit.value(), a);
    (void)run(dit.value(), a);
    ZT_REQUIRE_EQ(dit.value().text_encode_count(), std::uint64_t{1});
    ZT_REQUIRE(ctx.allocation_stats().live_bytes <= live_after_first);
  }
}

// The stream the blocks read is assembled on the card: [text, ordered references, image]. The `first` projection writes the
// reference latents and the image patches into their own rows of the stream buffer, and nothing of them comes back to the host. What
// a step copies is read from the mock's own counters. The outputs are held to the figures of the stream as it was packed on the host
// (the implementation before this one), loosely: another compiler's rounding moves them in the fourth digit or later, and a row in
// the wrong place moves them by whole percents (each way of misplacing one was tried).
ZT_TEST(dit2d_k2_dit, the_projected_rows_stay_on_the_card_in_the_order_text_references_image) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1);
  ZT_REQUIRE_OK(dit);
  const auto patterned = [](std::size_t n, float scale, int period) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = scale * static_cast<float>(static_cast<int>(i % period) - period / 2);
    return v;
  };
  const auto cat = [](std::initializer_list<const std::vector<float>*> parts) {
    std::size_t n = 0;
    for (const std::vector<float>* p : parts) n += p->size();
    std::vector<float> out(n);
    std::size_t at = 0;
    for (const std::vector<float>* p : parts) {
      std::memcpy(out.data() + at, p->data(), p->size() * sizeof(float));
      at += p->size();
    }
    return out;
  };
  const std::vector<float> context = patterned(static_cast<std::size_t>(2) * 12 * 2560, 0.02F, 11);
  const std::vector<float> img = patterned(static_cast<std::size_t>(6) * 64, 0.03F, 7);      // six patches
  const std::vector<float> small = patterned(static_cast<std::size_t>(2) * 64, -0.05F, 5);   // a 1x2 reference
  const std::vector<float> tall = patterned(static_cast<std::size_t>(3) * 64, 0.04F, 9);     // a 3x1 reference
  const std::vector<float> one = patterned(static_cast<std::size_t>(1) * 64, 0.06F, 4);
  const std::vector<float> wide = patterned(static_cast<std::size_t>(4) * 64, -0.03F, 6);
  const std::vector<float> three = patterned(static_cast<std::size_t>(3) * 64, 0.02F, 8);
  struct Case {
    const char* name;
    std::uint32_t gh, gw;
    std::vector<float> cond;
    std::vector<CondSpan> spans;
    double t;
    double mean, rms, abs;  // the host-packed stream's figures
  };
  const std::vector<Case> cases{
      {"a 3x2 picture", 3, 2, {}, {}, 0.8, 0.12116, 0.696587, 0.558067},
      {"a 2x3 picture", 2, 3, {}, {}, 0.6, 0.377991, 1.32581, 1.07309},
      {"a 1x2 reference, then a 3x1 one", 3, 2, cat({&small, &tall}), {CondSpan{1, 2}, CondSpan{3, 1}}, 0.8,
       0.118038, 0.676357, 0.538948},
      {"the 3x1 reference, then the 1x2 one", 3, 2, cat({&tall, &small}), {CondSpan{3, 1}, CondSpan{1, 2}}, 0.8,
       0.116944, 0.673686, 0.539449},
      {"a 2x2 reference, then a 1x1 one", 2, 3, cat({&wide, &one}), {CondSpan{2, 2}, CondSpan{1, 1}}, 0.5, 0.53892, 1.70051, 1.38163},
      {"three references, 1x1, 3x1 and 1x3", 3, 2, cat({&one, &tall, &three}), {CondSpan{1, 1}, CondSpan{3, 1}, CondSpan{1, 3}},
       0.7, 0.260755, 0.993305, 0.803402},
      {"no reference, after them (a shorter stream than the buffer holds)", 3, 2, {}, {}, 0.9,
       0.0695801, 0.53733, 0.433533},
      {"a 2x2 reference, after them", 2, 3, cat({&wide}), {CondSpan{2, 2}}, 0.3, 1.05249, 2.96342, 2.42336},
  };
  std::vector<std::vector<float>> outs;
  for (const Case& c : cases) {
    Result<std::vector<float>> out = dit.value().run(img, context, c.t, c.gh, c.gw, c.cond, c.spans);
    if (!out) {
      zt::record_failure(__FILE__, __LINE__, (std::string(c.name) + ": " + out.error().message).c_str());
      outs.emplace_back();
      continue;
    }
    double sum = 0.0, sq = 0.0, ab = 0.0;
    for (float v : out.value()) {
      sum += v;
      sq += static_cast<double>(v) * v;
      ab += std::abs(static_cast<double>(v));
    }
    const double n = static_cast<double>(out.value().size());
    const double mean = sum / n, rms = std::sqrt(sq / n), abs = ab / n;
    if (std::abs(mean - c.mean) > 2e-3 * c.rms || std::abs(rms - c.rms) > 2e-3 * c.rms || std::abs(abs - c.abs) > 2e-3 * c.rms) {
      zt::record_failure(__FILE__, __LINE__,
                         (std::string(c.name) + ": mean " + std::to_string(mean) + " (was " + std::to_string(c.mean) + "), rms " +
                          std::to_string(rms) + " (was " + std::to_string(c.rms) + "), mean absolute " + std::to_string(abs) +
                          " (was " + std::to_string(c.abs) + ")")
                             .c_str());
    }
    outs.push_back(std::move(out).value());
  }
  const auto distance = [&](std::size_t a, std::size_t b) {  // how far a is from b, in b's own size
    if (outs[a].size() != outs[b].size() || outs[a].empty()) return 0.0;
    double d = 0.0, s = 0.0;
    for (std::size_t i = 0; i < outs[a].size(); ++i) {
      d += (outs[a][i] - outs[b][i]) * (outs[a][i] - outs[b][i]);
      s += static_cast<double>(outs[b][i]) * outs[b][i];
    }
    return std::sqrt(d / s);
  };
  // The references keep their order, and each of them counts: the same two the other way round is another stream and so another
  // velocity, and a picture with a reference is not the one without.
  ZT_REQUIRE_EQ(outs.size(), cases.size());
  ZT_CHECK(distance(2, 3) > 0.001);
  ZT_CHECK(distance(2, 0) > 0.001);
  ZT_CHECK(distance(4, 1) > 0.001);

  // What a warm step copies, from the mock's own counters: sixteen patches (a 4x4 picture) and, in the second shape, one 2x4
  // reference. Nothing of the projected rows comes back. A step downloads the same bytes with the reference as without (its rows
  // used to come down with the picture's), what a step brings down beyond its own output is less than the picture's projected rows
  // once, and a reference costs its tokens on the way up, not its rows.
  const std::vector<float> picture = patterned(static_cast<std::size_t>(16) * 64, 0.03F, 7);
  const std::vector<float> reference = patterned(static_cast<std::size_t>(8) * 64, 0.01F, 5);
  const std::vector<CondSpan> reference_spans{CondSpan{2, 4}};
  const std::uint64_t picture_rows = std::uint64_t{16} * 6144 * 4, reference_rows = std::uint64_t{8} * 6144 * 4;
  const std::uint64_t picture_out = std::uint64_t{16} * 64 * 4;  // the velocity, the one thing a step brings back for the picture
  struct Copies {
    std::uint64_t down{0}, up{0};
  };
  const auto warm_step = [&](bool with_reference) {
    const auto step = [&]() {
      return with_reference ? dit.value().run(picture, context, 0.5, 4, 4, reference, reference_spans)
                            : dit.value().run(picture, context, 0.5, 4, 4);
    };
    ZT_REQUIRE_OK(step());  // warm: the buffers exist, the context and the rope are prepared
    const host::CopyStats before = ctx.copy_stats().value();
    ZT_REQUIRE_OK(step());
    const host::CopyStats after = ctx.copy_stats().value();
    Copies c;
    c.down = after.download_bytes - before.download_bytes;
    c.up = after.sync_upload_bytes - before.sync_upload_bytes + (after.bytes - before.bytes);
    return c;
  };
  const Copies plain = warm_step(false);
  const Copies with_reference = warm_step(true);
  const Copies plain_again = warm_step(false);  // over the larger buffer the reference's shape left
  if (plain_again.down != plain.down || plain_again.up != plain.up) {
    zt::record_failure(__FILE__, __LINE__, "a step after a reference copies other bytes than the same step before one");
  }
  if (with_reference.down != plain.down) {
    zt::record_failure(__FILE__, __LINE__, ("a step with a reference downloads " + std::to_string(with_reference.down) +
                                            " bytes and one without " + std::to_string(plain.down) +
                                            ": the reference's rows still come back")
                                               .c_str());
  }
  if (!(plain.down - picture_out < picture_rows)) {
    zt::record_failure(__FILE__, __LINE__, ("a step brings down " + std::to_string(plain.down) + " bytes for an output of " +
                                            std::to_string(picture_out) + ": more than the picture's " +
                                            std::to_string(picture_rows) + " bytes of projected rows once")
                                               .c_str());
  }
  if (!(with_reference.up - plain.up < reference_rows / 16)) {
    zt::record_failure(__FILE__, __LINE__, ("a reference costs " + std::to_string(with_reference.up - plain.up) +
                                            " bytes on the way up, more than its tokens")
                                               .c_str());
  }
  // And it says so: the rows it wrote into the stream, once a step.
  const std::uint64_t counted_before = dit.value().projected_row_bytes();
  ZT_REQUIRE_OK(dit.value().run(picture, context, 0.5, 4, 4, reference, reference_spans));
  ZT_REQUIRE_EQ(dit.value().projected_row_bytes() - counted_before, picture_rows + reference_rows);
  const std::uint64_t counted_plain = dit.value().projected_row_bytes();
  ZT_REQUIRE_OK(dit.value().run(picture, context, 0.5, 4, 4));
  ZT_REQUIRE_EQ(dit.value().projected_row_bytes() - counted_plain, picture_rows);
}

// A CFG step's two legs, block-major (handoff Section 4, item 5, K2DiT::run_pair): every block is loaded once and runs both legs on
// their own stream, length and rope, where leg-major (run, then run) loads every streamed block once a leg. With two of three blocks
// resident (a tail through the second's set) and with the born set alone, both ways give the same bits, leg for leg, with legs of
// different lengths, and each context is prepared once either way. The DiT's own ledger says what was saved over two steps: two
// streamed blocks reloaded 7 times leg-major and 3 times block-major (the born set counts once either way), and three streamed blocks
// 11 against 5. (A DiT with every block resident has nothing to reload either way, and the pipeline never asks it to: that rule has its
// own case in the pipeline suite.) The traversal is off unless the knob says so (a diagnostic: no default before a device receipt).
ZT_TEST(dit2d_k2_dit, cfg_legs_block_major_load_each_streamed_block_once_a_step_and_are_the_leg_major_bits) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kK2Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 2, L = 2, Ln = 3;  // the negative leg is longer: its stream and its rope are its own
  constexpr std::uint32_t gh = 1, gw = 2;        // a 1x2 grid: the real rope, a table per length
  std::vector<float> img(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < img.size(); ++i) img[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  const std::vector<float> context(static_cast<std::size_t>(L) * 12 * 2560, 0.01F);
  std::vector<float> negative(static_cast<std::size_t>(Ln) * 12 * 2560, -0.01F);
  for (std::size_t i = 0; i < negative.size(); i += 97) negative[i] = 0.02F;

  struct Ledger {
    std::vector<float> positive, negative;
    std::uint32_t streamed{0};
    std::uint64_t reloads{0}, prefetches{0}, encodes{0}, block_major_steps{0};
    bool knob{false};
  };
  const auto read = [&](const K2DiT& dit, Ledger& l) {
    l.streamed = dit.streamed_block_count();
    l.reloads = dit.tail_reload_count();
    l.prefetches = dit.tail_prefetch_count();
    l.encodes = dit.text_encode_count();
    l.block_major_steps = dit.block_major_step_count();
    l.knob = dit.cfg_block_major();
  };
  // leg-major: run, then run, twice (what a CFG step was)
  const auto leg_major = [&](std::uint64_t budget) {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, budget);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(img, context, 0.8, gh, gw));
    ZT_REQUIRE_OK(dit.value().run(img, negative, 0.8, gh, gw));
    Result<std::vector<float>> p = dit.value().run(img, context, 0.4, gh, gw);
    ZT_REQUIRE_OK(p);
    Result<std::vector<float>> n = dit.value().run(img, negative, 0.4, gh, gw);
    ZT_REQUIRE_OK(n);
    Ledger l;
    l.positive = std::move(p).value();
    l.negative = std::move(n).value();
    read(dit.value(), l);
    return l;
  };
  // block-major: each step's two legs through the blocks together
  const auto block_major = [&](std::uint64_t budget) {
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 3, nullptr, budget);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run_pair(img, context, negative, 0.8, gh, gw));
    Result<K2DiT::CfgStep> second = dit.value().run_pair(img, context, negative, 0.4, gh, gw);
    ZT_REQUIRE_OK(second);
    Ledger l;
    l.positive = std::move(second->positive);
    l.negative = std::move(second->negative);
    read(dit.value(), l);
    return l;
  };

  struct Case {
    const char* name;
    std::uint64_t budget;
    std::uint32_t streamed;
    std::uint64_t leg_reloads, block_reloads;
  };
  const std::uint64_t two = budget_holding(2);
  const Case cases[] = {
      {"partial", two, 2, 7, 3},
      {"streaming", 0, 3, 11, 5},
  };
  for (const Case& c : cases) {
    const Ledger legs = leg_major(c.budget);
    const Ledger blocks = block_major(c.budget);
    ZT_REQUIRE_EQ(legs.streamed, c.streamed);
    ZT_CHECK_EQ(blocks.streamed, legs.streamed);
    ZT_CHECK_EQ(legs.reloads, c.leg_reloads);
    ZT_CHECK_EQ(blocks.reloads, c.block_reloads);
    ZT_CHECK_EQ(legs.encodes, std::uint64_t{2});  // each context once, both ways
    ZT_CHECK_EQ(blocks.encodes, std::uint64_t{2});
    ZT_CHECK_EQ(legs.block_major_steps, std::uint64_t{0});
    ZT_CHECK_EQ(blocks.block_major_steps, std::uint64_t{2});
    ZT_CHECK(!legs.knob && !blocks.knob);  // off unless the knob says so
    ZT_CHECK_EQ(legs.prefetches, std::uint64_t{0});
    ZT_CHECK_EQ(blocks.prefetches, std::uint64_t{0});
    if (blocks.positive != legs.positive || blocks.negative != legs.negative) {
      zt::record_failure(__FILE__, __LINE__,
                         strf("%s residency: the block-major legs are not the leg-major ones (%zu against %zu values, %zu against %zu)",
                              c.name, blocks.positive.size(), legs.positive.size(), blocks.negative.size(), legs.negative.size()));
    }
  }

  // The two rope slots: when both hold other lengths' tables and neither leg of this step holds one, a leg's table is never made
  // into the slot the other leg of the step has just taken. The pair that follows two other lengths is what a fresh DiT gives.
  {
    const std::vector<float> other4(static_cast<std::size_t>(4) * 12 * 2560, 0.03F);
    const std::vector<float> other5(static_cast<std::size_t>(5) * 12 * 2560, -0.03F);
    Result<K2DiT> primed = K2DiT::create(ctx, file.value(), 1, nullptr, 0);
    ZT_REQUIRE_OK(primed);
    ZT_REQUIRE_OK(primed.value().run_pair(img, other4, other5, 0.8, gh, gw));  // both slots hold other lengths now
    Result<K2DiT::CfgStep> after = primed.value().run_pair(img, context, negative, 0.4, gh, gw);
    ZT_REQUIRE_OK(after);
    Result<K2DiT> fresh = K2DiT::create(ctx, file.value(), 1, nullptr, 0);
    ZT_REQUIRE_OK(fresh);
    Result<K2DiT::CfgStep> plain = fresh.value().run_pair(img, context, negative, 0.4, gh, gw);
    ZT_REQUIRE_OK(plain);
    if (after->positive != plain->positive || after->negative != plain->negative) {
      zt::record_failure(__FILE__, __LINE__, "after two other lengths, a CFG step's legs are not a fresh DiT's");
    }
  }

  // the knob is read when the DiT is made: "1" and nothing else
  {
    const ProcessVariable on("ZETHUS_CFG_BLOCK_MAJOR", "1");
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1, nullptr, 0);
    ZT_REQUIRE_OK(dit);
    ZT_CHECK(dit.value().cfg_block_major());
    ZT_CHECK_EQ(dit.value().streamed_block_count(), 1u);
  }
  {
    const ProcessVariable other("ZETHUS_CFG_BLOCK_MAJOR", "true");
    Result<K2DiT> dit = K2DiT::create(ctx, file.value(), 1, nullptr, 0);
    ZT_REQUIRE_OK(dit);
    ZT_CHECK(!dit.value().cfg_block_major());
  }
}
