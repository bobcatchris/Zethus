// Z-242, the device half of the counter: the HIP plugin's own count of the device memory it holds, held to the same conformance
// cases the mock runs (ABI 1.16, `memory_counter_conformance.hpp`) and then to the property the row exists for - a chain of
// tile-order runs that stages and releases leaves the device's live total exactly where it started, with the high-water mark
// settling instead of climbing.
//
// The host half of this row (`veda_chain_memory_test`) measures the host wrapper's own books. This one reads the plugin's, which
// also holds what the plugin allocates for itself and keeps between calls - the difference the ABI counter was ruled in for.
#include "gemm_conformance_cases.hpp"
#include "memory_counter_conformance.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

namespace {

using zethus::host::Context;
using zethus::host::Plugin;

std::string plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return env;
  return ZETHUS_BIN_DIR;
}

zethus::Result<Plugin> hip_plugin() { return Plugin::load(zethus::host::plugin_path(plugin_dir(), "hip")); }

constexpr std::int64_t kFeatures = 384;
constexpr std::int64_t kHeadDim = 128;
constexpr std::int64_t kTile = 128;

zethus_op_desc scores_desc(std::int64_t heads, std::int64_t tiles) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_TILE_SCORES;
  d.dtype = ZETHUS_DTYPE_F32;
  d.cols = kFeatures;
  d.heads = heads;
  d.head_dim = kHeadDim;
  d.scalar = 64.0;
  d.veda_video_tiles = tiles;
  return d;
}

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

zethus_op_desc gated_desc(std::int64_t rows, std::int64_t heads) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_SCATTER_GATED;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = rows;
  d.heads = heads;
  d.head_dim = kHeadDim;
  d.veda_head_first = 0;
  d.veda_tile_slots = 2 * kTile;
  d.veda_row_stride = 2 * kHeadDim;
  d.veda_out_stride = 2 * kHeadDim;
  return d;
}

struct Chain {
  std::vector<zethus::host::Buffer> buffers;
  std::vector<zethus::host::BufferRef> refs;
};

// Stage one plan: one buffer per operand, at the size the plan names.
zethus::Result<Chain> stage(Context& ctx, const zethus::backend::OpProblem& problem) {
  auto wanted = zethus::backend::op_buffers(problem);
  if (!wanted) return std::move(wanted).take_error();
  Chain chain;
  for (const zethus::backend::OpBuffer& spec : wanted.value()) {
    auto buffer = ctx.allocate(spec.bytes == 0 ? 8 : spec.bytes);
    if (!buffer) return std::move(buffer).take_error();
    chain.buffers.push_back(std::move(buffer.value()));
  }
  chain.refs.resize(chain.buffers.size());
  for (std::size_t i = 0; i < chain.buffers.size(); ++i) {
    chain.refs[i] = zethus::host::BufferRef{&chain.buffers[i], 0};
  }
  return chain;
}

}  // namespace

// The shared ABI 1.16 cases, against the device plugin this time: the entry and the flag in the table, the argument rules, an
// honest answer, and counters that follow the allocations. The mock runs these on a machine with no card; the HIP plugin is
// the backend they were written for. The static case needs no context, the device cases create one.
#define ZT_HIP_MEMORY_STATIC_CASE(name)                                                     \
  ZT_TEST(hip_memory_static, name) {                                                        \
    zethus::Result<Plugin> plugin = hip_plugin();                                           \
    if (!plugin) ZT_SKIP(std::string("the hip plugin is not built here: ") + plugin.error().message); \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(std::move(plugin.value()), false); \
    ::zethus::conformance::name(f);                                                         \
  }

#define ZT_HIP_MEMORY_DEVICE_CASE(name)                                                     \
  ZT_TEST(hip_memory_device, name) {                                                        \
    zethus::Result<Plugin> plugin = hip_plugin();                                           \
    if (!plugin) ZT_SKIP(std::string("the hip plugin is not built here: ") + plugin.error().message); \
    zethus::Result<Context> probe = plugin.value().create_context(0);                       \
    if (!probe) ZT_SKIP(std::string("no context: ") + probe.error().message);               \
    (void)probe;                                                                            \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(std::move(plugin.value()), true); \
    ::zethus::conformance::name(f);                                                         \
  }

ZT_CONFORMANCE_MEMORY_STATIC_CASES(ZT_HIP_MEMORY_STATIC_CASE)
ZT_CONFORMANCE_MEMORY_DEVICE_CASES(ZT_HIP_MEMORY_DEVICE_CASE)

ZT_TEST(hip_memory, a_chain_of_runs_leaves_the_devices_live_total_where_it_started) {
  zethus::Result<Plugin> plugin = hip_plugin();
  if (!plugin) ZT_SKIP(std::string("the hip plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const auto described = plugin.value().describe();
  ZT_REQUIRE_OK(described);
  if (!described.value().memory_counters) {
    ZT_SKIP("this hip plugin does not answer the device-memory counter (ABI before 1.16, or the HIP half not built in)");
  }

  auto memory = ctx.device_memory();
  ZT_REQUIRE_OK(memory);
  ZT_CHECK_EQ(memory.value().live_bytes, 0u);  // a fresh context holds nothing
  ZT_CHECK_EQ(memory.value().allocations, 0u);

  // The three plans of one VSA layer, staged once.
  const zethus_op_desc descs[] = {scores_desc(3, 5), select_desc(2, 6, 6), gated_desc(4, 2)};
  std::vector<std::pair<zethus_op_desc, Chain>> staged;
  for (const zethus_op_desc& desc : descs) {
    auto problem = zethus::backend::validate_op_desc(&desc);
    if (!problem) zt::fatal(__FILE__, __LINE__, std::string("a plan is not valid: ") + problem.error().message);
    auto chain = stage(ctx, problem.value());
    if (!chain) zt::fatal(__FILE__, __LINE__, std::string("a plan could not be staged: ") + chain.error().message);
    staged.emplace_back(desc, std::move(chain.value()));
  }

  auto after_staging = ctx.device_memory();
  ZT_REQUIRE_OK(after_staging);
  ZT_CHECK(after_staging.value().live_bytes > 0);
  ZT_CHECK(after_staging.value().allocations > 0);
  std::printf("    [device-memory] staged %zu plans: live %llu B, peak %llu B, %llu allocations\n", staged.size(),
              static_cast<unsigned long long>(after_staging.value().live_bytes),
              static_cast<unsigned long long>(after_staging.value().peak_bytes),
              static_cast<unsigned long long>(after_staging.value().allocations));

  // Which plan allocates per call, if any: ten calls of each alone, and the counter's delta. The device path is allowed to
  // take a temporary for the length of a call - what a leak test must hold it to is that the temporary goes back and the peak
  // stops climbing, not that no temporary exists. The first run of this case asserted "no allocations per round" and the
  // device answered 200 allocations / 200 frees with the live total unchanged: the assertion was wrong, the counter was right.
  constexpr int kPerPlanCalls = 10;
  for (const auto& entry : staged) {
    const auto before = ctx.device_memory();
    ZT_REQUIRE_OK(before);
    for (int i = 0; i < kPerPlanCalls; ++i) {
      if (const zethus::Status status = ctx.op(entry.first, entry.second.refs); !status.ok()) {
        zt::fatal(__FILE__, __LINE__, std::string("a per-plan call failed: ") + status.error().message);
      }
    }
    const auto after = ctx.device_memory();
    ZT_REQUIRE_OK(after);
    // The plan's kind is what identifies it in the output: kind 23 is TILE_SCORES, 29 VSA_SELECT, 19 SCATTER_GATED.
    std::printf("    [device-memory] kind %d: %d calls -> %llu allocations, %llu frees, live delta %lld B\n",
                static_cast<int>(entry.first.kind), kPerPlanCalls,
                static_cast<unsigned long long>(after.value().allocations - before.value().allocations),
                static_cast<unsigned long long>(after.value().frees - before.value().frees),
                static_cast<long long>(after.value().live_bytes) - static_cast<long long>(before.value().live_bytes));
  }

  // Two hundred rounds over the whole chain: whatever a call takes, it gives back, and the live total does not grow.
  const auto before_rounds = ctx.device_memory();
  ZT_REQUIRE_OK(before_rounds);
  constexpr int kRounds = 200;
  std::uint64_t warm_peak = 0;
  for (int round = 0; round < kRounds; ++round) {
    for (const auto& entry : staged) {
      if (const zethus::Status status = ctx.op(entry.first, entry.second.refs); !status.ok()) {
        zt::fatal(__FILE__, __LINE__, std::string("round ") + std::to_string(round) + ": " + status.error().message);
      }
    }
    if (round == 49) {
      const auto warm = ctx.device_memory();
      ZT_REQUIRE_OK(warm);
      warm_peak = warm.value().peak_bytes;
    }
  }
  const auto after_runs = ctx.device_memory();
  ZT_REQUIRE_OK(after_runs);
  // The property the row exists for: the live total does not grow, and every allocation the rounds made was released.
  ZT_CHECK_EQ(after_runs.value().live_bytes, before_rounds.value().live_bytes);
  const std::uint64_t allocations_added = after_runs.value().allocations - before_rounds.value().allocations;
  const std::uint64_t frees_added = after_runs.value().frees - before_rounds.value().frees;
  ZT_CHECK_EQ(allocations_added, frees_added);
  // And the high-water mark settles: the peak after two hundred rounds is the one after fifty.
  ZT_CHECK(warm_peak > 0);
  ZT_CHECK_EQ(after_runs.value().peak_bytes, warm_peak);

  // Release the chain: the device's live total returns to where it started, and the peak stays where it reached.
  const std::uint64_t peak_before_release = after_runs.value().peak_bytes;
  staged.clear();
  const auto after_release = ctx.device_memory();
  ZT_REQUIRE_OK(after_release);
  ZT_CHECK_EQ(after_release.value().live_bytes, 0u);
  ZT_CHECK_EQ(after_release.value().allocations, after_release.value().frees);
  ZT_CHECK_EQ(after_release.value().peak_bytes, peak_before_release);  // a high-water mark does not come down
  std::printf("    [device-memory] %d rounds of %zu plans, then released: live %llu B, peak %llu B, %llu allocations = %llu frees\n",
              kRounds, sizeof(descs) / sizeof(descs[0]), static_cast<unsigned long long>(after_release.value().live_bytes),
              static_cast<unsigned long long>(after_release.value().peak_bytes),
              static_cast<unsigned long long>(after_release.value().allocations),
              static_cast<unsigned long long>(after_release.value().frees));
}
