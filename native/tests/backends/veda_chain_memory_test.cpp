// Z-242: does the tile-order chain give its buffers back? A host-side check of the one defect class Z-241 showed lives in
// this project - memory that is never returned - measured where it is visible without a card or an ABI addition: the host
// wrapper's own allocation bookkeeping (`Context::allocation_stats`, added for this row).
//
// What it proves, and what it cannot. It proves that a chain of runs over the same plan allocates nothing per run and leaves
// the live total exactly where it started, and that a chain that allocates a set per iteration returns to baseline with the
// high-water mark settling rather than climbing. It **cannot** see memory a plugin plans for itself (a kernel's private
// arena, a plan's device scratch): that needs a counter in the plugin's ABI, which is a protocol change and not this row's
// to make. The distinction is stated here because a growth test that quietly measures only the wrapper is worse than none.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::host::AllocationStats;
using zethus::host::Buffer;
using zethus::host::Context;
using zethus::host::Plugin;

constexpr std::int64_t kFeatures = 384;  // mean | maximum | minimum of 128 channels
constexpr std::int64_t kHeadDim = 128;

std::string plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return env;
  return ZETHUS_BIN_DIR;
}

zethus::Result<Plugin> load_mock_plugin() { return Plugin::load(zethus::host::plugin_path(plugin_dir(), "mock")); }

// The predictor's scores as a job runs them: `heads` heads over `tiles` pooled feature tiles, F32 in and out.
zethus_op_desc scores_desc(std::int64_t heads, std::int64_t tiles) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_TILE_SCORES;
  d.dtype = ZETHUS_DTYPE_F32;
  d.cols = kFeatures;
  d.heads = heads;
  d.head_dim = kHeadDim;
  d.scalar = 64.0;  // the group the features are pooled in
  d.veda_video_tiles = tiles;
  return d;
}

// One buffer per operand the plan names, at the size it names: the caller's side of a chain, owned by the test.
struct Chain {
  std::vector<Buffer> buffers;
  std::vector<zethus::host::BufferRef> refs;
};

zethus::Result<Chain> allocate_chain(Context& ctx, const zethus::backend::OpProblem& problem) {
  auto wanted = zethus::backend::op_buffers(problem);
  if (!wanted) return std::move(wanted).take_error();
  Chain chain;
  for (const zethus::backend::OpBuffer& spec : wanted.value()) {
    auto buffer = ctx.allocate(spec.bytes == 0 ? 8 : spec.bytes);
    if (!buffer) return std::move(buffer).take_error();
    chain.buffers.push_back(std::move(buffer.value()));
  }
  chain.refs.resize(chain.buffers.size());
  for (std::size_t i = 0; i < chain.buffers.size(); ++i) chain.refs[i] = zethus::host::BufferRef{&chain.buffers[i], 0};
  return chain;
}

AllocationStats stats(Context& ctx) { return ctx.allocation_stats(); }

}  // namespace

ZT_TEST(veda_chain_memory, a_chain_of_runs_over_the_same_plan_allocates_nothing_per_run) {
  zethus::Result<Plugin> plugin = load_mock_plugin();
  if (!plugin) ZT_SKIP(std::string("the mock plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const zethus_op_desc desc = scores_desc(3, 5);
  auto problem = zethus::backend::validate_op_desc(&desc);
  ZT_REQUIRE_OK(problem);
  auto chain = allocate_chain(ctx, problem.value());
  ZT_REQUIRE_OK(chain);

  const AllocationStats after_setup = stats(ctx);
  ZT_CHECK(after_setup.live_buffers > 0);
  std::printf("    [chain] %zu buffers staged, %llu bytes live\n", chain.value().buffers.size(),
              static_cast<unsigned long long>(after_setup.live_bytes));

  // Five hundred runs through the plugin, the same buffers every time.
  constexpr int kRuns = 500;
  for (int i = 0; i < kRuns; ++i) {
    const zethus::Status status = ctx.op(desc, chain.value().refs);
    if (!status.ok()) {
      zt::fatal(__FILE__, __LINE__, std::string("run ") + std::to_string(i) + " of the staged chain failed: " + status.error().message);
    }
  }
  const AllocationStats after_runs = stats(ctx);
  // A run over a plan that is already staged must not allocate through the wrapper at all: the plan owns its scratch on the
  // caller's side, and anything else allocated per call and not freed is exactly the defect this row hunts.
  ZT_CHECK_EQ(after_runs.allocations, after_setup.allocations);
  ZT_CHECK_EQ(after_runs.live_bytes, after_setup.live_bytes);
  ZT_CHECK_EQ(after_runs.live_buffers, after_setup.live_buffers);
  std::printf("    [chain] %d runs: allocations %llu (was %llu), live %llu B (was %llu B)\n", kRuns,
              static_cast<unsigned long long>(after_runs.allocations),
              static_cast<unsigned long long>(after_setup.allocations),
              static_cast<unsigned long long>(after_runs.live_bytes),
              static_cast<unsigned long long>(after_setup.live_bytes));
}

ZT_TEST(veda_chain_memory, a_chain_that_stages_per_iteration_returns_to_baseline_without_climbing) {
  zethus::Result<Plugin> plugin = load_mock_plugin();
  if (!plugin) ZT_SKIP(std::string("the mock plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const zethus_op_desc desc = scores_desc(3, 5);
  auto problem = zethus::backend::validate_op_desc(&desc);
  ZT_REQUIRE_OK(problem);

  const AllocationStats baseline = stats(ctx);
  ZT_CHECK_EQ(baseline.live_bytes, 0u);

  // Stage, run, release - the pattern a chain uses when it takes a fresh plan per call. The high-water mark must settle: the
  // peak after a thousand iterations must equal the peak after a hundred, because every iteration's footprint is the same.
  constexpr int kIterations = 1000;
  constexpr int kWarm = 100;
  std::uint64_t warm_peak = 0;
  for (int i = 0; i < kIterations; ++i) {
    {
      auto chain = allocate_chain(ctx, problem.value());
      if (!chain) {
        zt::fatal(__FILE__, __LINE__, std::string("iteration ") + std::to_string(i) + ": " + chain.error().message);
      }
      const zethus::Status status = ctx.op(desc, chain.value().refs);
      if (!status.ok()) {
        zt::fatal(__FILE__, __LINE__, std::string("run ") + std::to_string(i) + ": " + status.error().message);
      }
    }  // the chain's buffers go with it, and so does everything they held
    if (i + 1 == kWarm) warm_peak = stats(ctx).peak_live_bytes;
  }

  const AllocationStats after = stats(ctx);
  ZT_CHECK_EQ(after.live_bytes, 0u);   // nothing is still held after the last one was released
  ZT_CHECK_EQ(after.live_buffers, 0u);
  ZT_CHECK_EQ(after.allocations, after.frees);  // every allocation was matched by a release
  ZT_CHECK_EQ(after.peak_live_bytes, warm_peak);  // the high-water mark did not climb past the warm-up's
  std::printf("    [chain] %d stage/run/release iterations: live %llu B, peak %llu B (warm-up peak %llu B), %llu allocations "
              "%llu frees\n",
              kIterations, static_cast<unsigned long long>(after.live_bytes),
              static_cast<unsigned long long>(after.peak_live_bytes), static_cast<unsigned long long>(warm_peak),
              static_cast<unsigned long long>(after.allocations), static_cast<unsigned long long>(after.frees));
}
