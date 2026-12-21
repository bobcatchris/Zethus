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
