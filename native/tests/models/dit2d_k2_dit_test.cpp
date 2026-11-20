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
