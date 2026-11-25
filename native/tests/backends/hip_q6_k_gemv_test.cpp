// Q6_K_GEMV (ABI 1.25) on the card, held to the host reference: one output row per dot of a dense
// vector with a Q6_K weight row whose 210-byte blocks stay in VRAM.
//
// This is the op Prompt+ (qwen9b) runs for its output head: the GGUF ships the 32 transformer layers
// as Q4_K_M but the 248k-vocab lm head as Q6_K, so a device path that stops at Q4_K leaves the head
// reading 857 MB of mmap per token on the host. The host reference (backends/common's run_q6_k_gemv,
// which decodes with formats/gguf's dequantizer) is the definition the ABI holds every backend to.
//
// The two do NOT agree bit for bit by design: the host sums in double and the card accumulates in
// float32, so the check is a relative bound on the difference, loose enough for an accumulation
// order and tight enough that reading the wrong byte of a 210-byte block cannot pass.
//
// What is run: the same blocks and vector through both paths at block, layer and head shapes; the
// BF16 result the card does not carry, refused as Unsupported at op_check; the block stride at an
// odd offset with guard bytes around the result; and what one head matvec costs, printed so the
// enhance path has a number to compare against.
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

constexpr std::uint64_t kBlockBytes = 210;  // 128 ql, 64 qh, 16 int8 scales, 2 fp16 d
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

zethus_op_desc gemv_desc(std::int64_t rows, std::int64_t cols, DType to, std::int32_t kind = ZETHUS_OP_Q6_K_GEMV) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(to);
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

// Blocks whose scale, ql and qh bytes all vary, so a kernel that reads the wrong byte of a block
// cannot be rescued by a zero elsewhere in the row. The scales are int8 here (they may be negative),
// which the random fill already gives.
std::vector<std::byte> make_blocks(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  std::vector<std::byte> blocks(static_cast<std::size_t>(rows * (cols / kBlockElements) * kBlockBytes));
  XorShift rng{seed | 1u};
  auto* raw = reinterpret_cast<std::uint8_t*>(blocks.data());
  const std::int64_t count = rows * (cols / kBlockElements);
  for (std::int64_t i = 0; i < count; ++i) {
    std::uint8_t* block = raw + static_cast<std::size_t>(i * kBlockBytes);
    const std::uint16_t d = f32_to_f16(0.0021f + 0.0004f * static_cast<float>(i % 17));
    block[208] = static_cast<std::uint8_t>(d & 0xff);
    block[209] = static_cast<std::uint8_t>(d >> 8);
    for (int k = 0; k < 208; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
  }
  return blocks;
}

std::vector<float> make_vector(std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed | 1u};
  std::vector<float> x(static_cast<std::size_t>(cols));
  for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;  // [-2, 2]
  return x;
}

// The ABI's definition: backends/common's host reference op over the same bytes.
std::vector<float> host_result(std::span<const std::byte> blocks, const std::vector<float>& x, std::int64_t rows,
                               std::int64_t cols) {
  std::vector<float> out(static_cast<std::size_t>(rows), -1.0e9f);
  const zethus_op_desc d = gemv_desc(rows, cols, DType::F32);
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

std::vector<float> run_card(std::int64_t rows, std::int64_t cols, std::span<const std::byte> blocks,
                            const std::vector<float>& x, std::uint64_t at_blocks = 0, std::uint64_t at_out = 0,
                            std::int32_t kind = ZETHUS_OP_Q6_K_GEMV) {
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(rows) * 4;
  const std::uint64_t x_bytes = static_cast<std::uint64_t>(x.size()) * sizeof(float);
  // The blocks sit where the caller asked (they are bytes, so any offset is legal); the F32 vector
  // behind them must land on a 4-byte boundary for the ABI's operand rule.
  const std::uint64_t at_x = ((kGuard + at_blocks + blocks.size() + 3) / 4) * 4;
  host::Buffer src = empty_buffer_guarded(at_x + x_bytes + 2 * kGuard);
  host::Buffer dst = empty_buffer_guarded(out_bytes + at_out + 2 * kGuard);
  // The guard fill lives to the end of the function: an upload may stage the host pointer and copy
  // it later, so a temporary that dies here hands the device whatever the allocator reused.
  const std::vector<std::byte> src_fill(at_x + x_bytes + 2 * kGuard, std::byte{0xC3});
  const std::vector<std::byte> dst_fill(out_bytes + at_out + 2 * kGuard, std::byte{0xC3});
  upload_bytes(src, 0, src_fill);
  upload_bytes(dst, 0, dst_fill);
  upload_bytes(src, kGuard + at_blocks, blocks);
  upload_floats(src, at_x, x);
  ZT_REQUIRE_OK(device().ctx.synchronize());  // the operands are staged before the op is queued
  const BufferRef operands[] = {
      {&src, kGuard + at_blocks},
      {&src, at_x},
      {&dst, kGuard + at_out},
  };
  ZT_REQUIRE_OK(device().ctx.op(gemv_desc(rows, cols, DType::F32, kind), operands));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  std::vector<std::byte> all(static_cast<std::size_t>(out_bytes + at_out + 2 * kGuard));
  ZT_REQUIRE_OK(device().ctx.download(dst, 0, std::span<std::byte>(all)));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at_out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i)
    touched += all[static_cast<std::size_t>(kGuard + at_out + out_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  std::vector<float> out(static_cast<std::size_t>(rows));
  std::memcpy(out.data(), all.data() + kGuard + at_out, out_bytes);
  return out;
}

// Reports the worst relative miss, so a failure names the shape and the size of the error.
double worst_relative_miss(const std::vector<float>& got, const std::vector<float>& want, std::int64_t rows,
                           std::size_t& first_bad) {
  double worst = 0.0;
  first_bad = static_cast<std::size_t>(-1);
  for (std::int64_t r = 0; r < rows; ++r) {
    const float g = got[static_cast<std::size_t>(r)];
    const float w = want[static_cast<std::size_t>(r)];
    const double scale = std::max<double>(1.0, std::abs(static_cast<double>(w)));
    const double rel = std::abs(static_cast<double>(g) - static_cast<double>(w)) / scale;
    if (rel > worst) {
      worst = rel;
      first_bad = static_cast<std::size_t>(r);
    }
  }
  return worst;
}

}  // namespace

ZT_TEST(hip_q6_k_gemv, the_card_matches_the_host_reference) {
  // cols >= 512 is what makes a multi-block row: a kernel that walks the ql and qh bytes with the wrong
  // stride inside a 210-byte block still passes at one block per row and fails here.
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 256}, {1, 512}, {3, 1024}, {7, 2048}, {64, 4096}, {2048, 256}, {1024, 2048}};
  std::uint32_t seed = 9100;
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed);
    const std::vector<float> x = make_vector(shape.cols, seed * 31u + 7u);
    const std::vector<float> want = host_result(blocks, x, shape.rows, shape.cols);
    const std::vector<float> got = run_card(shape.rows, shape.cols, blocks, x);
    std::size_t first_bad = 0;
    const double worst = worst_relative_miss(got, want, shape.rows, first_bad);
    std::printf("    [hip_q6_k_gemv] rows=%lld cols=%lld: worst relative miss %.3e at row %zu\n",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), worst, first_bad);
    ZT_CHECK(worst < 5.0e-4);  // float32 accumulation against the host's double, not a licence to read other bytes
  }
}

ZT_TEST(hip_q6_k_gemv, the_split_form_matches_the_host_reference) {
  // The warp-per-four-rows split kernel against the same host reference: row counts that leave a
  // partial last quad (rows % 4 = 1, 2, 3) and a multi-wave row (48 blocks) are the shapes the
  // four-row walk and its dead-row guards must carry.
  const struct { std::int64_t rows, cols; } shapes[] = {
      {1, 256}, {3, 1024}, {6, 2048}, {7, 4096}, {33, 12288}, {64, 4096}, {2048, 256}};
  std::uint32_t seed = 7700;
  for (const auto& shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed);
    std::vector<float> x(static_cast<std::size_t>(shape.cols));
    XorShift rng{seed * 31u | 1u};
    for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
    const std::vector<float> want = host_result(blocks, x, shape.rows, shape.cols);
    const std::vector<float> got = run_card(shape.rows, shape.cols, blocks, x, 0, 0, ZETHUS_OP_Q6_K_GEMV_SPLIT);
    std::size_t first_bad = 0;
    const double worst = worst_relative_miss(got, want, shape.rows, first_bad);
    std::printf("    [hip_q6_k_gemv] split rows=%lld cols=%lld: worst relative miss %.3e\n",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), worst);
    ZT_CHECK(worst < 2.0e-3);
  }
}

ZT_TEST(hip_q6_k_gemv, the_whole_head_matches_the_host_reference) {
  // Prompt+ runs the head at its real 248320 x 4096 (834 MB of blocks, 993 KB of logits), a shape none of
  // the accuracy cases above reaches. A kernel that is right at 64 rows and wrong once the row index, the
  // buffer offset, or the launch grid passes a boundary is exactly what the enhance would ship as noise:
  // the logits for most of the vocabulary would come from the wrong bytes, and every sampled token would
  // be a coin flip. The host reference is the same dequantizer the GGUF reader uses, so this is the
  // coherence the enhance depends on, not a restatement of the kernel by itself.
  const std::int64_t rows = 248320, cols = 4096;
  const std::vector<std::byte> blocks = make_blocks(rows, cols, 20261124u);
  const std::vector<float> x = make_vector(cols, 4711u);
  const std::vector<float> want = host_result(blocks, x, rows, cols);
  const std::vector<float> got = run_card(rows, cols, blocks, x);
  // The synthetic blocks give weights an arbitrary dynamic range, so the head's outputs run from a
  // cancelled ~0.15 to ~1305, and a float32 accumulator over 4096 terms drifts by a part in ~2e5 of the
  // magnitude it carried. A bound fixed in absolute or "relative to 1.0" terms therefore fails on rows the
  // kernel got right. The honest bound is a fraction of the reference's own range: it is three orders
  // below the ~1.0 a mis-read scale byte or nibble moves an output by, so a wrong byte still fails here
  // while accumulation order does not.
  double worst_abs = 0.0;
  std::size_t worst_row = 0;
  double range = 0.0;
  for (std::size_t r = 0; r < want.size(); ++r) {
    const double e = std::abs(static_cast<double>(got[r]) - static_cast<double>(want[r]));
    if (e > worst_abs) {
      worst_abs = e;
      worst_row = r;
    }
    range = std::max(range, std::abs(static_cast<double>(want[r])));
  }
  const double bound = 1.0e-5 * std::max(1.0, range);
  const auto top = [](const std::vector<float>& v) {
    std::vector<std::pair<float, std::size_t>> ranked(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) ranked[i] = {v[i], i};
    std::partial_sort(ranked.begin(), ranked.begin() + 5, ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    ranked.resize(5);
    return ranked;
  };
  const auto want5 = top(want), got5 = top(got);
  std::size_t shared = 0;
  for (const auto& w : want5)
    for (const auto& g : got5) shared += w.second == g.second ? 1u : 0u;
  std::size_t first_bad = 0;
  const double worst_rel = worst_relative_miss(got, want, rows, first_bad);
  std::printf("    [hip_q6_k_gemv] whole head %lld x %lld: worst |slip| %.3e at row %zu (card %.4f, host %.4f), "
              "reference range %.1f, bound %.3e, worst relative %.3e, top1 %zu vs %zu, top5 shared %zu\n",
              static_cast<long long>(rows), static_cast<long long>(cols), worst_abs, worst_row,
              got[worst_row], want[worst_row], range, bound, worst_rel, got5.front().second,
              want5.front().second, shared);
  ZT_CHECK_EQ(got5.front().second, want5.front().second);
  ZT_CHECK(shared >= 4);
  ZT_CHECK(worst_abs < bound);
}

ZT_TEST(hip_q6_k_gemv, the_checkpoint_tensors_match_the_host_matmul) {
  // Synthetic blocks pass at every shape, yet the enhance went to noise on the run the Q6_K tensors moved to
  // the card, so what decides the feature is the checkpoint's own bytes: output.weight and the Q6_K body
  // tensors as the GGUF actually stores them, with their real d, scales and row/col split.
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

  std::vector<const GgufTensorInfo*> targets;
  if (const GgufTensorInfo* head = file.index().find("output.weight")) targets.push_back(head);
  for (const GgufTensorInfo& t : file.index().tensors) {
    if (targets.size() >= 3) break;
    if (t.type != GgufType::Q6_K || t.rank != 2 || t.name == "output.weight") continue;
    if (std::any_of(targets.begin(), targets.end(),
                    [&](const GgufTensorInfo* other) { return other->name == t.name; }))
      continue;
    targets.push_back(&t);
  }
  ZT_REQUIRE(!targets.empty());

  std::uint32_t seed = 4242;
  for (const GgufTensorInfo* t : targets) {
    const std::int64_t cols = static_cast<std::int64_t>(t->ne()[0]);
    const std::int64_t rows = static_cast<std::int64_t>(t->ne()[1]);
    auto bytes = file.tensor_bytes(*t);
    ZT_REQUIRE_OK(bytes);
    const std::vector<float> x = make_vector(cols, ++seed);
    const std::vector<float> want = host_result(bytes.value(), x, rows, cols);
    const std::vector<float> got = run_card(rows, cols, bytes.value(), x);

    // The enhancer consumes the decision, not the bits: a float32 dot of 4096 terms legitimately misses a
    // near-zero logit by ~1e-3 against the host's double accumulator, while a wrong byte moves the sampled
    // token long before it produces a 1e-2 slip.
    const auto top = [](const std::vector<float>& v) {
      std::vector<std::pair<float, std::size_t>> ranked(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) ranked[i] = {v[i], i};
      std::partial_sort(ranked.begin(), ranked.begin() + 5, ranked.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      ranked.resize(5);
      return ranked;
    };
    const auto want5 = top(want);
    const auto got5 = top(got);
    std::size_t shared = 0;
    for (const auto& w : want5)
      for (const auto& g : got5) shared += w.second == g.second ? 1u : 0u;
    double worst_abs = 0.0;
    std::size_t worst_row = 0, over = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      const double e = std::abs(static_cast<double>(got[static_cast<std::size_t>(r)]) -
                                static_cast<double>(want[static_cast<std::size_t>(r)]));
      if (e > worst_abs) {
        worst_abs = e;
        worst_row = static_cast<std::size_t>(r);
      }
      over += e > 1.0e-2 ? 1u : 0u;
    }
    std::printf("    [hip_q6_k_gemv] %s (%lld x %lld, checkpoint bytes): top1 %zu vs %zu, top5 shared %zu, "
                "worst |slip| %.3e at row %zu, rows over 1e-2: %zu\n",
                t->name.c_str(), static_cast<long long>(rows), static_cast<long long>(cols), got5.front().second,
                want5.front().second, shared, worst_abs, worst_row, over);
    ZT_CHECK_EQ(got5.front().second, want5.front().second);
    ZT_CHECK(shared >= 4);
    ZT_CHECK(worst_abs < 5.0e-2);
  }
}

ZT_TEST(hip_q6_k_gemv, a_unit_vector_selects_the_column) {
  // x = e_c makes the row's single output the weight of column c, so a wrong nibble-or-high-bit-to-column
  // mapping shows up as the column it landed in rather than as a small numeric drift. Q6_K spreads one
  // column across two byte ranges (ql and qh), so both halves are probed.
  const std::int64_t rows = 2, cols = 512;
  const std::vector<std::byte> blocks = make_blocks(rows, cols, 731);
  const std::int64_t checked[] = {0, 1, 15, 16, 31, 32, 63, 64, 96, 127, 128, 129, 143, 144, 159, 160, 191, 255,
                                  256, 257, 288, 319, 320, 383, 384, 447, 448, 511};
  for (const std::int64_t c : checked) {
    std::vector<float> x(static_cast<std::size_t>(cols), 0.0f);
    x[static_cast<std::size_t>(c)] = 1.0f;
    const std::vector<float> want = host_result(blocks, x, rows, cols);
    const std::vector<float> got = run_card(rows, cols, blocks, x);
    for (std::int64_t r = 0; r < rows; ++r) {
      const double w = want[static_cast<std::size_t>(r)];
      const double g = got[static_cast<std::size_t>(r)];
      if (std::abs(g - w) > 1.0e-6 * (1.0 + std::abs(w))) {
        std::printf("    [hip_q6_k_gemv] column %lld, row %lld: card %.6f, host reference %.6f\n",
                    static_cast<long long>(c), static_cast<long long>(r), g, w);
      }
      ZT_CHECK(std::abs(g - w) <= 1.0e-6 * (1.0 + std::abs(w)));
    }
  }
}

ZT_TEST(hip_q6_k_gemv, odd_block_offset_and_guards) {
  // The blocks are bytes, so an odd offset is legal; the F32 operands must sit on a 4-byte boundary
  // (the ABI's operand rule), so the result carries a whole-number offset with guard bytes around it.
  const std::vector<std::byte> blocks = make_blocks(5, 1024, 6243);
  const std::vector<float> x = make_vector(1024, 1191u);
  const std::vector<float> want = host_result(blocks, x, 5, 1024);
  const std::vector<float> got = run_card(5, 1024, blocks, x, /*at_blocks=*/1, /*at_out=*/4);
  std::size_t first_bad = 0;
  const double worst = worst_relative_miss(got, want, 5, first_bad);
  std::printf("    [hip_q6_k_gemv] odd offsets: worst relative miss %.3e at row %zu (got %.4f, host %.4f)\n", worst,
              first_bad, got[first_bad], want[first_bad]);
  ZT_CHECK(worst < 5.0e-4);
}

ZT_TEST(hip_q6_k_gemv, the_bf16_result_is_unsupported_on_the_card) {
  // The ABI admits F32 and BF16; the card carries one kernel, named for F32, so it declines BF16.
  ZT_CHECK_ERR(device().plugin.op_check(gemv_desc(2, 256, DType::BF16)), Errc::Unsupported);
  ZT_CHECK_OK(device().plugin.op_check(gemv_desc(2, 256, DType::F32)));
}

ZT_TEST(hip_q6_k_gemv, what_the_output_head_costs) {
  // The head is 248320 rows of 4096 columns (857 MB of Q6_K blocks). One eighths of its rows fits the
  // fixture's host buffer comfortably, so the line prints that fraction measured and the whole head
  // scaled by eight: the end-to-end enhance is the number that settles what one token costs.
  const struct {
    std::int64_t rows, cols;
    int scale;
    const char* what;
  } shapes[] = {{2048, 4096, 1, "one attention-width matvec"},
                {31040, 4096, 8, "an eighth of the Prompt+ head"},
                {248320, 4096, 1, "the whole Prompt+ head"}};
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, 99);
    const std::vector<float> x = make_vector(shape.cols, 1234u);
    host::Buffer src = empty_buffer_guarded(blocks.size() + x.size() * sizeof(float) + 128);
    host::Buffer dst = empty_buffer_guarded(static_cast<std::uint64_t>(shape.rows) * 4);
    upload_bytes(src, 0, blocks);
    upload_floats(src, blocks.size(), x);
    const BufferRef operands[] = {{&src, 0}, {&src, blocks.size()}, {&dst, 0}};
    const zethus_op_desc d = gemv_desc(shape.rows, shape.cols, DType::F32);
    constexpr int kWarmup = 2;
    constexpr int kRuns = 10;
    for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    const double macs = static_cast<double>(shape.rows) * shape.cols;
    std::printf("    [hip_q6_k_gemv] %lld x %lld (%s): %.3f ms, %.1f GMAC/s, %.1f MB of blocks read",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), shape.what, seconds * 1e3,
                macs / seconds / 1e9, static_cast<double>(blocks.size()) / 1e6);
    if (shape.scale > 1) {
      std::printf(" -> whole head extrapolated %.3f ms", seconds * shape.scale * 1e3);
    }
    std::printf("\n");
    ZT_CHECK(seconds < 1.0);  // a CPU scalar path is seconds per row-block here; the card must not be that slow
  }
}
