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
constexpr std::int64_t kTile = 128;  // rows a tile slot covers (the scatter's own constant)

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

// The per-region selection the VSA route runs on the scores: `heads` heads over `tiles` candidate tiles, F32 scores and
// I32 tables.
zethus_op_desc select_desc(std::int64_t heads, std::int64_t tiles, std::int64_t video) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_VSA_SELECT;
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.heads = heads;
  d.cols = tiles;
  d.veda_video_tiles = video;
  return d;
}

// The coarse branch's gated write-back: `rows` rows of `heads` heads at 128 channels, BF16, with the I32 permutation.
zethus_op_desc gated_desc(std::int64_t rows, std::int64_t heads, std::int64_t head_first, std::int64_t slots,
                          std::int64_t row_stride, std::int64_t out_stride) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_SCATTER_GATED;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = rows;
  d.heads = heads;
  d.head_dim = kHeadDim;
  d.veda_head_first = head_first;
  d.veda_tile_slots = slots;
  d.veda_row_stride = row_stride;
  d.veda_out_stride = out_stride;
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

// The cases below judge the counters by their absolute values. The two chain cases above compare two snapshots of the same counter, so a counter that never
// moves (the live bytes, the high-water mark, the explicit free() path) passes them: QA's mutants H2, H3, H9, H12 and H13 of Z-242 survived exactly that.
ZT_TEST(veda_chain_memory, the_counters_count_every_allocation_and_every_release_of_both_kinds) {
  zethus::Result<Plugin> plugin = load_mock_plugin();
  if (!plugin) ZT_SKIP(std::string("the mock plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const AllocationStats start = ctx.allocation_stats();
  ZT_CHECK_EQ(start.allocations, 0u);
  ZT_CHECK_EQ(start.frees, 0u);
  ZT_CHECK_EQ(start.live_bytes, 0u);
  ZT_CHECK_EQ(start.live_buffers, 0u);
  ZT_CHECK_EQ(start.peak_live_bytes, 0u);
  ZT_CHECK_EQ(start.peak_live_buffers, 0u);

  {
    auto a = ctx.allocate(1024);
    auto b = ctx.allocate(4096);
    if (!a || !b) zt::fatal(__FILE__, __LINE__, "allocate failed");
    const AllocationStats two = ctx.allocation_stats();
    ZT_CHECK_EQ(two.allocations, 2u);
    ZT_CHECK_EQ(two.frees, 0u);
    ZT_CHECK_EQ(two.live_bytes, 5120u);
    ZT_CHECK_EQ(two.live_buffers, 2u);
    ZT_CHECK_EQ(two.peak_live_bytes, 5120u);
    ZT_CHECK_EQ(two.peak_live_buffers, 2u);

    // An explicit free() is one release, and the destructor of the emptied buffer must not count it a second time.
    ZT_CHECK(a.value().free().ok());
    const AllocationStats one = ctx.allocation_stats();
    ZT_CHECK_EQ(one.frees, 1u);
    ZT_CHECK_EQ(one.live_bytes, 4096u);
    ZT_CHECK_EQ(one.live_buffers, 1u);
    ZT_CHECK_EQ(one.peak_live_bytes, 5120u);  // a high-water mark does not come back down
    ZT_CHECK_EQ(one.peak_live_buffers, 2u);
  }  // a's destructor finds it already freed; b's counts the one release

  const AllocationStats end = ctx.allocation_stats();
  ZT_CHECK_EQ(end.allocations, 2u);
  ZT_CHECK_EQ(end.frees, 2u);
  ZT_CHECK_EQ(end.live_bytes, 0u);
  ZT_CHECK_EQ(end.live_buffers, 0u);
  ZT_CHECK_EQ(end.peak_live_bytes, 5120u);
  ZT_CHECK_EQ(end.peak_live_buffers, 2u);
}

ZT_TEST(veda_chain_memory, overwriting_a_live_buffer_by_move_assignment_counts_the_release) {
  zethus::Result<Plugin> plugin = load_mock_plugin();
  if (!plugin) ZT_SKIP(std::string("the mock plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();
  auto a = ctx.allocate(1024);
  auto b = ctx.allocate(2048);
  if (!a || !b) zt::fatal(__FILE__, __LINE__, "allocate failed");
  a.value() = std::move(b.value());  // the old 1024-byte buffer is freed here
  const AllocationStats s = ctx.allocation_stats();
  ZT_CHECK_EQ(s.live_buffers, 1u);
  ZT_CHECK_EQ(s.live_bytes, 2048u);
  ZT_CHECK_EQ(s.frees, 1u);
}

ZT_TEST(veda_chain_memory, a_chain_of_runs_over_the_same_plan_allocates_nothing_per_run) {
  zethus::Result<Plugin> plugin = load_mock_plugin();
  if (!plugin) ZT_SKIP(std::string("the mock plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  // The three plans of one VSA layer - the predictor's scores, the region selection, the gated write-back - staged once, the
  // way the route stages them, and then the whole chain run hundreds of times.
  struct Plan {
    const char* name;
    zethus_op_desc desc;
  };
  const Plan plans[] = {
      {"tile scores", scores_desc(3, 5)},
      {"vsa select", select_desc(2, 6, 6)},
      {"scatter gated", gated_desc(4, 2, 0, 2 * kTile, 2 * kHeadDim, 2 * kHeadDim)},
  };
  std::vector<std::pair<zethus_op_desc, Chain>> staged;
  for (const Plan& plan : plans) {
    auto problem = zethus::backend::validate_op_desc(&plan.desc);
    if (!problem) {
      zt::fatal(__FILE__, __LINE__, std::string(plan.name) + " is not a valid descriptor: " + problem.error().message);
    }
    auto chain = allocate_chain(ctx, problem.value());
    if (!chain) {
      zt::fatal(__FILE__, __LINE__, std::string(plan.name) + " could not be staged: " + chain.error().message);
    }
    staged.emplace_back(plan.desc, std::move(chain.value()));
  }

  const AllocationStats after_setup = stats(ctx);
  ZT_CHECK(after_setup.live_buffers > 0);
  std::size_t buffers_staged = 0;
  for (const auto& entry : staged) buffers_staged += entry.second.buffers.size();
  std::printf("    [chain] %zu plans, %zu buffers staged, %llu bytes live\n", staged.size(), buffers_staged,
              static_cast<unsigned long long>(after_setup.live_bytes));

  // Two hundred rounds of the whole chain over the buffers staged once.
  constexpr int kRounds = 200;
  for (int round = 0; round < kRounds; ++round) {
    for (const auto& entry : staged) {
      const zethus::Status status = ctx.op(entry.first, entry.second.refs);
      if (!status.ok()) {
        zt::fatal(__FILE__, __LINE__, std::string("round ") + std::to_string(round) + " of the staged chain failed: " + status.error().message);
      }
    }
  }
  const AllocationStats after_runs = stats(ctx);
  // A run over a plan that is already staged must not allocate through the wrapper at all: the plan owns its scratch on the
  // caller's side, and anything else allocated per call and not freed is exactly the defect this row hunts.
  ZT_CHECK_EQ(after_runs.allocations, after_setup.allocations);
  ZT_CHECK_EQ(after_runs.live_bytes, after_setup.live_bytes);
  ZT_CHECK_EQ(after_runs.live_buffers, after_setup.live_buffers);
  std::printf("    [chain] %d rounds of %zu plans: allocations %llu (was %llu), live %llu B (was %llu B)\n", kRounds, staged.size(),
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

  const zethus_op_desc descs[] = {scores_desc(3, 5), select_desc(2, 6, 6), gated_desc(4, 2, 0, 2 * kTile, 2 * kHeadDim, 2 * kHeadDim)};
  std::vector<zethus::backend::OpProblem> problems;
  for (const zethus_op_desc& desc : descs) {
    auto problem = zethus::backend::validate_op_desc(&desc);
    if (!problem) zt::fatal(__FILE__, __LINE__, std::string("a plan is not a valid descriptor: ") + problem.error().message);
    problems.push_back(problem.value());
  }

  const AllocationStats baseline = stats(ctx);
  ZT_CHECK_EQ(baseline.live_bytes, 0u);

  // Stage, run, release - the pattern a chain uses when it takes a fresh plan per call. The high-water mark must settle: the
  // peak after a thousand iterations must equal the peak after a hundred, because every iteration's footprint is the same.
  constexpr int kIterations = 1000;
  constexpr int kWarm = 100;
  std::uint64_t warm_peak = 0;
  for (int i = 0; i < kIterations; ++i) {
    {
      for (std::size_t p = 0; p < problems.size(); ++p) {
        auto chain = allocate_chain(ctx, problems[p]);
        if (!chain) {
          zt::fatal(__FILE__, __LINE__, std::string("iteration ") + std::to_string(i) + " could not stage a plan");
        }
        const zethus::Status status = ctx.op(descs[p], chain.value().refs);
        if (!status.ok()) {
          zt::fatal(__FILE__, __LINE__, std::string("iteration ") + std::to_string(i) + ": " + status.error().message);
        }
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
