// HIP port of cuda_dequant_nvfp4_test.cpp: the same cases, held to the same definitions, against the HIP plugin. The test drives the plugin
// through the C ABI only, so what changed from the CUDA file is the plugin it loads and the names; nothing was loosened. A failure here is
// the HIP kernel or its launch (gfx1201), not the case.
//
// DEQUANT_NVFP4 (ABI 1.18) on the card, held to the host reference bit for bit, and timed at the shapes an Eros block streams.
//
// The operation decodes the packed E2M1 codes and the swizzled E4M3 block scales of an NVFP4 weight into the dense bf16 (or float32) matrix the
// GEMMs read, on the device, so the weight crosses PCIe as about 0.53 bytes per value instead of 2 and the host does no decode. The host
// reference (formats/nvfp4's decode, run through the host op) is the definition the ABI holds every backend to, so the card must return its bytes
// exactly: value(code) * block scale, then times the tensor scale in float32, one rounding to the output type, no fused multiply-add.
//
// What is run: deterministic pseudo-random codes and scales at tile-sized, ragged and Eros-layer shapes for both result types the card carries;
// the layers cut from a real file (the golden cases) and, when the checkpoint is here, three whole real layers read through the core's own
// reader; tensors at odd offsets with guard bytes around the result; a call over the rows of a tile row; the F16 result the card does not
// carry, refused as Unsupported at op_check; and the cost of decoding one Eros block's layers, printed as bytes moved per second.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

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

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, std::span<const std::byte> bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, bytes));
}

std::vector<std::byte> download_bytes(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<std::byte> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::span<std::byte>(out)));
  return out;
}

zethus_op_desc nvfp4_desc(std::int64_t rows, std::int64_t cols, DType to, float tensor_scale) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_DEQUANT_NVFP4;
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = rows;
  d.cols = cols;
  d.scalar = static_cast<double>(tensor_scale);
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

struct Layer {
  std::int64_t rows{0}, cols{0};
  float tensor_scale{1.0f};
  std::vector<std::uint8_t> packed, scales;
};

// Deterministic codes and block scales; a scale byte is any E4M3 byte but the format's NaN (the bits of a NaN result are the backend's).
Layer make_layer(std::int64_t rows, std::int64_t cols, std::uint32_t seed, float tensor_scale) {
  Layer layer;
  layer.rows = rows;
  layer.cols = cols;
  layer.tensor_scale = tensor_scale;
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  layer.packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  layer.scales.resize(static_cast<std::size_t>(nvfp4::scale_storage_bytes(static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols))));
  for (std::uint8_t& b : layer.scales) {
    std::uint8_t v = static_cast<std::uint8_t>(rng.next());
    if ((v & 0x7f) == 0x7f) v = static_cast<std::uint8_t>(v & 0x80);
    b = v;
  }
  return layer;
}

// The host reference's bytes for the same layer.
std::vector<std::byte> host_result(const Layer& layer, DType to, std::uint32_t row_begin = 0, std::uint32_t row_end = 0) {
  nvfp4::Layer view;
  view.out_features = static_cast<std::uint32_t>(layer.rows);
  view.in_features = static_cast<std::uint32_t>(layer.cols);
  view.packed = layer.packed;
  view.scales = layer.scales;
  view.tensor_scale = layer.tensor_scale;
  if (row_end == 0) row_end = view.out_features;
  const std::size_t elements = static_cast<std::size_t>(row_end - row_begin) * view.in_features;
  std::vector<std::byte> out(elements * dtype_size(to));
  ZT_REQUIRE_OK(nvfp4::decode_rows(view, row_begin, row_end, to == DType::F32 ? nvfp4::Output::F32 : nvfp4::Output::BF16, out.data()));
  return out;
}

std::vector<std::byte> run_card(const Layer& layer, DType to, std::uint64_t at_packed = 0, std::uint64_t at_scales = 0, std::uint64_t at_out = 0) {
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(layer.rows * layer.cols) * dtype_size(to);
  host::Buffer codes = empty_buffer(layer.packed.size() + at_packed + 2 * kGuard);
  host::Buffer blocks = empty_buffer(layer.scales.size() + at_scales + 2 * kGuard);
  host::Buffer dst = empty_buffer(out_bytes + at_out + 2 * kGuard);
  upload_bytes(codes, 0, std::vector<std::byte>(layer.packed.size() + at_packed + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(blocks, 0, std::vector<std::byte>(layer.scales.size() + at_scales + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(dst, 0, std::vector<std::byte>(out_bytes + at_out + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(codes, kGuard + at_packed, std::as_bytes(std::span<const std::uint8_t>(layer.packed)));
  upload_bytes(blocks, kGuard + at_scales, std::as_bytes(std::span<const std::uint8_t>(layer.scales)));
  const BufferRef operands[] = {{&codes, kGuard + at_packed}, {&blocks, kGuard + at_scales}, {&dst, kGuard + at_out}};
  ZT_REQUIRE_OK(device().ctx.op(nvfp4_desc(layer.rows, layer.cols, to, layer.tensor_scale), operands));
  const std::vector<std::byte> all = download_bytes(dst, 0, static_cast<std::size_t>(out_bytes + at_out + 2 * kGuard));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at_out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[static_cast<std::size_t>(kGuard + at_out + out_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  return std::vector<std::byte>(all.begin() + static_cast<std::ptrdiff_t>(kGuard + at_out),
                                all.begin() + static_cast<std::ptrdiff_t>(kGuard + at_out + out_bytes));
}

// Compares the card with the host for one layer and one type; names the first differing byte.
void check_layer(const char* what, const Layer& layer, DType to) {
  const std::vector<std::byte> got = run_card(layer, to);
  const std::vector<std::byte> want = host_result(layer, to);
  std::size_t first = 0;
  while (first < want.size() && got[first] == want[first]) ++first;
  if (first < want.size()) {
    std::printf("    [hip_dequant_nvfp4] %s rows=%lld cols=%lld dtype=%s: first differing byte at %zu of %zu\n", what, static_cast<long long>(layer.rows),
                static_cast<long long>(layer.cols), dtype_name(to), first, want.size());
  }
  ZT_CHECK_EQ(first, want.size());
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

ZT_TEST(hip_dequant_nvfp4, the_card_matches_the_host_reference_to_the_bit) {
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 16}, {5, 64}, {128, 64}, {129, 80}, {200, 192}, {256, 128}, {3, 1024}, {640, 5376}};
  std::uint32_t seed = 7000;
  for (const auto shape : shapes) {
    const Layer layer = make_layer(shape.rows, shape.cols, ++seed, 0.0123f);
    for (const DType to : {DType::F32, DType::BF16}) check_layer("pseudo-random", layer, to);
  }
}

ZT_TEST(hip_dequant_nvfp4, the_tensor_scale_reaches_the_kernel) {
  // The same codes and scales under four tensor scales (a power of two, a value that needs its own rounding, one, a tiny one) give four
  // different results, each the host's.
  for (const float scale : {0.5f, 0.0123f, 1.0f, 1e-7f}) check_layer("tensor scale", make_layer(130, 80, 31, scale), DType::BF16);
}

ZT_TEST(hip_dequant_nvfp4, layers_cut_from_a_real_file_decode_like_the_host_and_the_python_reference) {
  const fs::path path = fs::path(ZETHUS_REPO_ROOT_DIR) / "native/tests/data/nvfp4_golden.json";
  const std::string text = read_text(path);
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  std::size_t checked = 0;
  for (const json::Value& c : cases->as_array()) {
    Layer layer;
    layer.rows = static_cast<std::int64_t>(c.find("rows")->as_number().u64);
    layer.cols = static_cast<std::int64_t>(c.find("cols")->as_number().u64);
    const std::uint32_t bits = static_cast<std::uint32_t>(c.find("tensor_scale_bits")->as_number().u64);
    std::memcpy(&layer.tensor_scale, &bits, 4);
    Result<std::vector<std::uint8_t>> packed = base64_decode(c.find("packed_b64")->as_string());
    Result<std::vector<std::uint8_t>> scales = base64_decode(c.find("scales_b64")->as_string());
    Result<std::vector<std::uint8_t>> want = base64_decode(c.find("bf16_b64")->as_string());
    ZT_REQUIRE_OK(packed);
    ZT_REQUIRE_OK(scales);
    ZT_REQUIRE_OK(want);
    layer.packed = std::move(packed).value();
    layer.scales = std::move(scales).value();
    // The card against the Python reference's own bf16 bytes: the strongest statement the golden file allows.
    const std::vector<std::byte> got = run_card(layer, DType::BF16);
    ZT_REQUIRE_EQ(got.size(), want->size());
    ZT_CHECK(std::memcmp(got.data(), want->data(), got.size()) == 0);
    ++checked;
  }
  ZT_CHECK(checked >= 3u);
}

ZT_TEST(hip_dequant_nvfp4, whole_layers_of_the_real_eros_checkpoint_read_by_the_core_decode_like_the_host) {
  const char* env = std::getenv("ZETHUS_NVFP4_REAL_FILE");
  const fs::path path = env != nullptr ? fs::path(env)
                                       : fs::path("/home/chris/wan22/ComfyUI_windows_portable/ComfyUI/models/unet/10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors");
  if (!fs::exists(path)) ZT_SKIP("the Eros NVFP4 checkpoint is not here");
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  for (const char* stem : {"blocks.0.attn.qkv_proj", "blocks.7.mlp.fc1", "blocks.30.mlp.fc2"}) {
    Result<ltx25::Nvfp4Linear> view = ltx25::read_linear_nvfp4(file.value(), stem);
    ZT_REQUIRE_OK(view);
    Layer layer;
    layer.rows = view->out_features;
    layer.cols = view->in_features;
    layer.tensor_scale = view->tensor_scale;
    layer.packed.assign(view->packed.begin(), view->packed.end());
    layer.scales.assign(view->scales.begin(), view->scales.end());
    check_layer(stem, layer, DType::BF16);
  }
}

ZT_TEST(hip_dequant_nvfp4, odd_offsets_and_guards) {
  const Layer layer = make_layer(130, 80, 4242, 0.37f);
  const std::vector<std::byte> got = run_card(layer, DType::BF16, /*at_packed=*/1, /*at_scales=*/3, /*at_out=*/2);
  ZT_CHECK(got == host_result(layer, DType::BF16));
  const std::vector<std::byte> got32 = run_card(layer, DType::F32, 1, 3, 4);
  ZT_CHECK(got32 == host_result(layer, DType::F32));
}

ZT_TEST(hip_dequant_nvfp4, a_call_over_a_tile_row_gives_exactly_those_rows) {
  const Layer whole = make_layer(256, 128, 17, 0.8f);
  // The second tile row alone: rows 128..255, packed offset by 128 rows, scales by one tile row (two tiles of 512 bytes).
  Layer part;
  part.rows = 128;
  part.cols = 128;
  part.tensor_scale = whole.tensor_scale;
  part.packed.assign(whole.packed.begin() + 128 * 64, whole.packed.end());
  part.scales.assign(whole.scales.begin() + 2 * 512, whole.scales.end());
  const std::vector<std::byte> got = run_card(part, DType::BF16);
  ZT_CHECK(got == host_result(whole, DType::BF16, 128, 256));
}

ZT_TEST(hip_dequant_nvfp4, the_f16_result_is_unsupported_on_the_card) {
  // The ABI lets a backend decline a type its kernels do not carry; the card carries F32 and BF16.
  const auto answer = device().plugin.op_check(nvfp4_desc(2, 64, DType::F16, 1.0f));
  ZT_CHECK_ERR(answer, Errc::Unsupported);
  ZT_CHECK_OK(device().plugin.op_check(nvfp4_desc(2, 64, DType::BF16, 1.0f)));
  ZT_CHECK_OK(device().plugin.op_check(nvfp4_desc(2, 64, DType::F32, 1.0f)));
}

ZT_TEST(hip_dequant_nvfp4, what_decoding_an_eros_layer_costs) {
  // The widest Eros layers: the qkv projection (16128 x 5376) and the feed-forward in (21504 x 5376), bf16 out. The bytes moved are the codes and
  // the block scales in and the dense matrix out.
  for (const auto& shape : {std::pair<std::int64_t, std::int64_t>{16128, 5376}, {21504, 5376}}) {
    const Layer layer = make_layer(shape.first, shape.second, 99, 0.01f);
    host::Buffer codes = empty_buffer(layer.packed.size());
    host::Buffer blocks = empty_buffer(layer.scales.size());
    host::Buffer dst = empty_buffer(static_cast<std::uint64_t>(shape.first * shape.second) * 2);
    upload_bytes(codes, 0, std::as_bytes(std::span<const std::uint8_t>(layer.packed)));
    upload_bytes(blocks, 0, std::as_bytes(std::span<const std::uint8_t>(layer.scales)));
    const BufferRef operands[] = {{&codes, 0}, {&blocks, 0}, {&dst, 0}};
    const zethus_op_desc d = nvfp4_desc(shape.first, shape.second, DType::BF16, layer.tensor_scale);
    constexpr int kWarmup = 3;
    constexpr int kRuns = 20;
    for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    const double moved = static_cast<double>(layer.packed.size() + layer.scales.size()) + static_cast<double>(shape.first * shape.second) * 2.0;
    const double gbps = moved / seconds / 1e9;
    std::printf("    [hip_dequant_nvfp4] %lld x %lld bf16: %.3f ms a decode, %.1f GB/s (codes and scales in + dense out)\n",
                static_cast<long long>(shape.first), static_cast<long long>(shape.second), seconds * 1e3, gbps);
    ZT_CHECK(gbps > 50.0);  // a sanity floor, not the qualification number
  }
}
