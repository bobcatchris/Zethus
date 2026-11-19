// ABI 1.16, the device half of the counter for the CUDA plugin: its own count of the device memory it holds, held to the same conformance
// cases the mock runs (`memory_counter_conformance.hpp`: the entry and the flag in the table, the argument rules, an honest answer, counters
// that follow the allocations) and then to the property the row exists for - a chain of operation runs that stages and releases leaves the
// device's live total exactly where it started, with the high-water mark settling instead of climbing.
//
// Port of hip_memory_counter_test.cpp. The shared cases and the property are the same; the chain is made of operations the CUDA plugin has
// (ROW_NORM in both of its kernels, GELU_TANH, VSA_SELECT) where the HIP one ran its tile-order operations, which the CUDA plugin does not have
// yet. What the counter does NOT hold, and the ABI header says so: cuBLAS workspaces inside a GEMM call, the driver's own per-context memory,
// and pinned host memory; so the live total here is lower than what nvidia-smi shows for the process by about a context's worth.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1 (the device cases; the static case needs no context).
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

zethus::Result<Plugin> cuda_plugin() { return Plugin::load(zethus::host::plugin_path(plugin_dir(), "cuda")); }

zethus_op_desc norm_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_ROW_NORM;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_BF16;
  d.rows = rows;
  d.cols = cols;
  d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
  d.eps = 1e-6;
  return d;
}

zethus_op_desc gelu_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_GELU_TANH;
  d.dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  return d;
}

zethus_op_desc select_desc(std::int64_t heads, std::int64_t tiles, std::int64_t video) {
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_VSA_SELECT;
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.heads = heads;
  d.cols = tiles;
  d.veda_video_tiles = video;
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

// The shared ABI 1.16 cases against the CUDA plugin: the static case needs no context, the device cases create one.
#define ZT_CUDA_MEMORY_STATIC_CASE(name)                                                    \
  ZT_TEST(cuda_memory_static, name) {                                                       \
    zethus::Result<Plugin> plugin = cuda_plugin();                                          \
    if (!plugin) ZT_SKIP(std::string("the cuda plugin is not built here: ") + plugin.error().message); \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(std::move(plugin.value()), false); \
    ::zethus::conformance::name(f);                                                         \
  }

#define ZT_CUDA_MEMORY_DEVICE_CASE(name)                                                    \
  ZT_TEST(cuda_memory_device, name) {                                                       \
    zethus::Result<Plugin> plugin = cuda_plugin();                                          \
    if (!plugin) ZT_SKIP(std::string("the cuda plugin is not built here: ") + plugin.error().message); \
    zethus::Result<Context> probe = plugin.value().create_context(0);                       \
    if (!probe) ZT_SKIP(std::string("no context: ") + probe.error().message);               \
    (void)probe;                                                                            \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(std::move(plugin.value()), true); \
    ::zethus::conformance::name(f);                                                         \
  }

ZT_CONFORMANCE_MEMORY_STATIC_CASES(ZT_CUDA_MEMORY_STATIC_CASE)
ZT_CONFORMANCE_MEMORY_DEVICE_CASES(ZT_CUDA_MEMORY_DEVICE_CASE)

ZT_TEST(cuda_memory, a_chain_of_runs_leaves_the_devices_live_total_where_it_started) {
  zethus::Result<Plugin> plugin = cuda_plugin();
  if (!plugin) ZT_SKIP(std::string("the cuda plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const auto described = plugin.value().describe();
  ZT_REQUIRE_OK(described);
  ZT_CHECK(described.value().memory_counters);  // the CUDA plugin counts: the flag and the answer are one claim

  auto memory = ctx.device_memory();
  ZT_REQUIRE_OK(memory);
  ZT_CHECK_EQ(memory.value().live_bytes, 0u);  // a fresh context holds nothing
  ZT_CHECK_EQ(memory.value().allocations, 0u);

  // Four plans staged once: the wave-a-row norm (256 columns), the block-a-row norm (1024), a GELU, and a VSA selection.
  const zethus_op_desc descs[] = {norm_desc(512, 256), norm_desc(512, 1024), gelu_desc(256, 512), select_desc(2, 6, 6)};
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

  // Which plan allocates per call, if any: ten calls of each alone, and the counter's delta. The CUDA operation runner takes no scratch, so the
  // expectation is none, and the delta is printed as well as asserted: a plan that started to take a temporary would show here by name.
  constexpr int kPerPlanCalls = 10;
  for (const auto& entry : staged) {
    const auto before = ctx.device_memory();
    ZT_REQUIRE_OK(before);
    for (int i = 0; i < kPerPlanCalls; ++i) {
      if (const zethus::Status status = ctx.op(entry.first, entry.second.refs); !status.ok()) {
        zt::fatal(__FILE__, __LINE__, std::string("a per-plan call failed: ") + status.error().message);
      }
    }
    ZT_REQUIRE_OK(ctx.synchronize());
    const auto after = ctx.device_memory();
    ZT_REQUIRE_OK(after);
    std::printf("    [device-memory] kind %d: %d calls -> %llu allocations, %llu frees, live delta %lld B\n",
                static_cast<int>(entry.first.kind), kPerPlanCalls,
                static_cast<unsigned long long>(after.value().allocations - before.value().allocations),
                static_cast<unsigned long long>(after.value().frees - before.value().frees),
                static_cast<long long>(after.value().live_bytes) - static_cast<long long>(before.value().live_bytes));
    ZT_CHECK_EQ(after.value().live_bytes, before.value().live_bytes);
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
  ZT_REQUIRE_OK(ctx.synchronize());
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
