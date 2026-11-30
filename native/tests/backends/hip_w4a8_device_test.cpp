// The W4A8 device decode on the card (Z-823 build half): the kernel in the plugin's own code object, reached
// through the dispatch table, held against the repository's goldens BYTE FOR BYTE.
//
// The CPU half (native/tests/backends/hip_w4a8_test.cpp, registered in native/tests/CMakeLists.txt) proves the
// reference rule against the same goldens on any machine. This file is the other half: it runs the kernel. It is
// registered in native/backends/hip/CMakeLists.txt, beside hip_veda_test, because it links zethus_hip_impl and
// needs the plugin's code object - and it gates on the GPU lease exactly as hip_veda_test does:
//
//   - without ZETHUS_GPU_LEASE_HELD=1 every case SKIPS (ZT_SKIP), it never passes vacuously; so the target is
//     safe to land and run in CI before any card window, and it can never claim a device result it did not take.
//
// What is judged, and why equality rather than a tolerance:
//
//   1. every case of native/tests/data/w4a8_golden.json (and w4a8_nan_scale.json): the device's decoded int8 rows
//      must equal the golden's `int8_b64` EXACTLY. The decode is integer rounding on purpose - the ties-to-even
//      rule is done in integer arithmetic so no float flag can move it - so "byte for byte" is a real claim and
//      a tolerance would hide exactly the bug this row exists to catch.
//   2. the dispatch chain loads the kernel a name, not a string that drifted: the call goes through
//      w4a8_decode_entry() (symbol + plan + code object), the plugin's rule for its other kernels; an image built
//      for the wrong architecture fails by name in the runner's check, not by a wrong number.
//   3. the three bit-exactness traps are in the goldens themselves (qkv_cut and fc2_cut are real layer cuts,
//      `ties` is the ties-to-even case, `saturation` the clamp case, `random` a spread) so the golden set covers
//      the traps on the device, not only in the CPU reference.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/hip/dispatch.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus_w4a8_args.h"
#include "zt_test.hpp"

namespace {

namespace fs = std::filesystem;
using zethus::hip::HipContext;
using zethus::hip::HipW4A8Runner;
using zethus::hip::W4A8DecodeProblem;

// The plugin's rule (hip_veda_test's own): the lease is what lets a test take the card, and it is read every run.
bool lease_held() { return zt::gpu_lease_held(); }

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
}

fs::path golden_path(const char* name) { return fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / name; }

// One case as the kernel needs it: the three operands, the shape, and the bytes the host decoder produced.
struct Golden {
  std::string name;
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::vector<std::uint8_t> packed;    // the int4 weights, two per byte
  std::vector<std::uint8_t> scales;    // one E4M3 scale per group of 16 columns
  std::vector<float> codebook;         // the 16 floats a 4-bit code spells
  std::vector<std::int8_t> expected;   // the host decoder's output, byte for byte
};

std::vector<std::uint8_t> bytes_of(const zethus::json::Value& c, const char* key) {
  const zethus::json::Value* found = c.find(key);
  if (found == nullptr) zt::fatal(__FILE__, __LINE__, std::string("a golden case has no '") + key + "'");
  zethus::Result<std::vector<std::uint8_t>> out = zethus::base64_decode(found->as_string());
  ZT_REQUIRE_OK(out);
  return std::move(out).value();
}

Golden case_of(const zethus::json::Value& c) {
  Golden g;
  g.name = c.find("name")->as_string();
  g.rows = static_cast<std::uint32_t>(c.find("rows")->as_number().u64);
  g.cols = static_cast<std::uint32_t>(c.find("cols")->as_number().u64);
  const std::vector<std::uint8_t> codebook = bytes_of(c, "codebook_b64");
  ZT_REQUIRE_EQ(codebook.size(), 64u);  // 16 floats of 4 bytes
  g.codebook.resize(16);
  std::memcpy(g.codebook.data(), codebook.data(), codebook.size());
  g.packed = bytes_of(c, "packed_b64");
  g.scales = bytes_of(c, "scales_b64");
  // the two goldens name the expected bytes differently (the same reason the CPU half reads both keys)
  const char* key = c.find("int8_b64") != nullptr ? "int8_b64" : "host_int8_b64";
  const std::vector<std::uint8_t> expected = bytes_of(c, key);
  g.expected.resize(expected.size());
  std::memcpy(g.expected.data(), expected.data(), expected.size());
  return g;
}

// Both shapes of the file: {"cases": [...]} and one case object at the top level (w4a8_nan_scale.json).
std::vector<Golden> load_golden(const char* name) {
  const fs::path path = golden_path(name);
  if (!fs::is_regular_file(path)) ZT_SKIP("the golden " + path.string() + " is absent");
  const std::string text = read_text(path);
  zethus::Result<zethus::json::Value> doc = zethus::json::parse(text);
  ZT_REQUIRE_OK(doc);
  std::vector<Golden> out;
  const zethus::json::Value* cases = doc->find("cases");
  if (cases != nullptr && cases->is_array()) {
    for (const zethus::json::Value& c : cases->as_array()) out.push_back(case_of(c));
  } else {
    out.push_back(case_of(*doc));
  }
  ZT_REQUIRE(!out.empty());
  return out;
}

// A device buffer with the plugin's own allocation, released on scope exit - the pattern hip_veda_test uses, so the
// test measures the same allocator a real job does.
class DeviceBuffer {
 public:
  DeviceBuffer(HipContext& ctx, std::uint64_t bytes) : ctx_(&ctx), bytes_(bytes) {
    zethus::Result<void*> allocated = ctx.allocate(bytes);
    ZT_REQUIRE_OK(allocated);
    pointer_ = allocated.value();
  }
  ~DeviceBuffer() {
    if (pointer_ != nullptr) (void)ctx_->release(pointer_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const noexcept { return pointer_; }
  std::uint64_t bytes() const noexcept { return bytes_; }

 private:
  HipContext* ctx_;
  std::uint64_t bytes_;
  void* pointer_{nullptr};
};

// Runs one golden through the dispatch entry on the card and returns the int8 the device produced.
std::vector<std::int8_t> decode_on_device(HipContext& ctx, const Golden& g) {
  // The 16-entry codebook is an operand of the kernel (16 floats); it goes up as the header's rule expects.
  DeviceBuffer d_packed(ctx, g.packed.size());
  DeviceBuffer d_scales(ctx, g.scales.size());
  DeviceBuffer d_codebook(ctx, g.codebook.size() * sizeof(float));
  DeviceBuffer d_out(ctx, static_cast<std::uint64_t>(g.rows) * g.cols);
  ZT_REQUIRE_OK(ctx.upload(d_packed.get(), g.packed.data(), g.packed.size()));
  ZT_REQUIRE_OK(ctx.upload(d_scales.get(), g.scales.data(), g.scales.size()));
  ZT_REQUIRE_OK(ctx.upload(d_codebook.get(), g.codebook.data(), g.codebook.size() * sizeof(float)));

  W4A8DecodeProblem problem;
  problem.packed = d_packed.get();
  problem.scales = d_scales.get();
  problem.codebook = d_codebook.get();
  problem.out = d_out.get();
  problem.out_features = g.rows;
  problem.in_features = g.cols;
  problem.row_begin = 0;
  problem.row_end = g.rows;

  // The entry's own validation first (it runs without a launch), then the dispatch through the table: the symbol
  // and the grid come from zethus_w4a8_args.h, so this exercises the build half, not a copy of it.
  ZT_REQUIRE_OK(HipW4A8Runner::check(problem));
  HipW4A8Runner runner;
  ZT_REQUIRE_OK(runner.decode(ctx, problem));
  ZT_REQUIRE_OK(ctx.synchronize());

  std::vector<std::uint8_t> raw(static_cast<std::size_t>(g.rows) * g.cols);
  ZT_REQUIRE_OK(ctx.download(raw.data(), d_out.get(), raw.size()));
  std::vector<std::int8_t> result(raw.size());
  std::memcpy(result.data(), raw.data(), raw.size());
  return result;
}

// The comparison every case uses: the first differing byte, by index, so a failure names the element and not a count.
bool same_bytes(const std::vector<std::int8_t>& got, const std::vector<std::int8_t>& want, std::string& detail) {
  if (got.size() != want.size()) {
    detail = "the device returned " + std::to_string(got.size()) + " bytes, the golden holds " + std::to_string(want.size());
    return false;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      const std::size_t row = i / (got.size() / std::max<std::size_t>(1, 1));
      detail = "byte " + std::to_string(i) + " (row " + std::to_string(row) + "): device " + std::to_string(got[i]) +
               ", golden " + std::to_string(want[i]);
      return false;
    }
  }
  detail = std::to_string(got.size()) + " bytes equal";
  return true;
}

}  // namespace

// ------------------------------------------------------------------------------------------------- CPU: the entry
ZT_TEST(w4a8_dispatch, the_entry_names_the_kernel_the_args_header_declares_and_one_plan_per_row) {
  const zethus::hip::DispatchEntry& entry = zethus::hip::w4a8_decode_entry();
  ZT_CHECK_EQ(std::string(entry.kernel), std::string(zethus::w4a8::kDecodeKernel));
  const zethus::w4a8::LaunchPlan plan = entry.plan(64);
  ZT_CHECK_EQ(plan.blocks_x, 64u);  // one block per output row: the header's rule, asserted on the card's build
  ZT_CHECK(plan.threads > 0);
  const std::span<const zethus::hip::DispatchEntry> table = zethus::hip::hip_dispatch_table();
  ZT_CHECK_EQ(table.size(), 2u);
}

// ------------------------------------------------------------------------------------------------- the card
ZT_TEST(w4a8_device, the_kernel_reproduces_every_golden_case_of_the_host_decoder_byte_for_byte) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  int cases = 0;
  for (const Golden& g : load_golden("w4a8_golden.json")) {
    const std::vector<std::int8_t> got = decode_on_device(ctx, g);
    std::string detail;
    ZT_CHECK_EQ(g.expected.size(), static_cast<std::size_t>(g.rows) * g.cols);
    ZT_CHECK(same_bytes(got, g.expected, detail));
    if (!same_bytes(got, g.expected, detail)) zt::fatal(__FILE__, __LINE__, g.name + ": " + detail);
    ++cases;
  }
  ZT_CHECK(cases >= 5);  // the five named cases of the committed golden
}

ZT_TEST(w4a8_device, the_nan_scale_case_zeroes_its_group_of_sixteen_on_the_device) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  for (const Golden& g : load_golden("w4a8_nan_scale.json")) {
    const std::vector<std::int8_t> got = decode_on_device(ctx, g);
    std::string detail;
    ZT_CHECK(same_bytes(got, g.expected, detail));
    if (!same_bytes(got, g.expected, detail)) zt::fatal(__FILE__, __LINE__, g.name + ": " + detail);
  }
}